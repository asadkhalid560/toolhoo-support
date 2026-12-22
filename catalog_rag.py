"""Narrow the product catalog to what one question needs.

Sending the whole catalog (every category, brand, filter and filter value) to Gemini on
every question stops working once the catalog has thousands of entries. Instead:

  1. Categories and brands are indexed in Chroma (name + filter labels, embedded once).
     A question picks the few categories/brands it is about: shared words first, then
     embedding similarity, which also handles synonyms and Roman Urdu.
  2. For the chosen categories only, each filter keeps just the values the question
     needs: every value of a small filter (Tool Material, Point Style...), and for a big
     one (253 diameters) only the values that match a number or word in the question.
  3. Word-like filter values (materials, point styles...) are embedded too, so a synonym
     or Roman Urdu word still finds them. Sizes are matched by number instead.
  4. The result has the same shape as the /catalog response, so the router prompt does
     not change. If no product holds the requested number, the filter says so in a
     "note", which lets the router keep the requested value instead of swapping in a
     nearby size.

Values come from /chatbot/filters (the values products really have, with counts). If the
API has no such endpoint, they are split out of /catalog's value lists instead.
"""

import hashlib
import logging
import re
import threading
from fractions import Fraction
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import (
    CATALOG_COLLECTION,
    CATALOG_DB,
    CATALOG_MAX_BRANDS,
    CATALOG_MAX_CATEGORIES,
    CATALOG_MAX_VALUES,
    CATALOG_SMALL_FIELD,
)
from gemini import get_embeddings

log = logging.getLogger("toolhoo.catalog_rag")

_lock = threading.Lock()
_synced_digest = ""

FILTER_MATCH_MAX = 0.30   # cosine distance of the best filter value must be below this
FILTER_MATCH_BAND = 0.04  # other values within this distance of the best are kept

_STOP = {"the", "and", "for", "with", "ke", "ka", "ki", "hai", "hain", "mein", "se", "ko", "me",
         "show", "kya", "aur", "price", "stock", "size"}
# Digits glued to a name ("YG-1", "M6") are part of that name, not a size.
_NUM = re.compile(r"(?<![A-Za-z0-9.-])(\d+\s*/\s*\d+|\d+(?:\.\d+)?)(?:\s*(?:mm|inch|in)\b)?(?![A-Za-z0-9]|\.\d)")


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------

def _tokens(text: str, min_len: int = 2) -> set[str]:
    out = set()
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) >= min_len and tok not in _STOP:
            out.add(tok[:-1] if len(tok) > 3 and tok.endswith("s") else tok)  # drills -> drill
    return out


def _numbers(text: str) -> list[float]:
    nums = []
    for m in _NUM.findall(text):  # the one capture group = the number itself
        if "/" in m:
            top, bottom = (int(x) for x in m.split("/"))
            if bottom:
                nums.append(top / bottom)
        else:
            nums.append(float(m))
    return nums


def _first_number(value: str) -> float | None:
    nums = _numbers(value)
    return nums[0] if nums else None


# --------------------------------------------------------------------------
# Index of categories and brands
# --------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _store() -> Chroma:
    return Chroma(
        collection_name=CATALOG_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(CATALOG_DB),
        collection_metadata={"hnsw:space": "cosine"},
    )


def _documents(catalog: dict, rows: list[dict] | None) -> tuple[list[Document], list[str]]:
    labels: dict[int, list[str]] = {}
    for field in catalog.get("fields", []):
        labels.setdefault(field["term_id"], []).append(field["label"])
    docs, ids = [], []
    for cat in catalog.get("categories", []):
        text = f"Category: {cat['name']}. Filters: {', '.join(labels.get(cat['id'], []))}"
        docs.append(Document(page_content=text, metadata={"kind": "category", "id": int(cat["id"])}))
        ids.append(hashlib.sha1(f"category\n{cat['id']}\n{text}".encode()).hexdigest())
    for brand in catalog.get("brands", []):
        text = f"Brand: {brand['name']}"
        docs.append(Document(page_content=text, metadata={"kind": "brand", "id": int(brand["id"])}))
        ids.append(hashlib.sha1(f"brand\n{brand['id']}\n{text}".encode()).hexdigest())
    category_names = {c["id"]: c["name"] for c in catalog.get("categories", [])}
    for row in rows or []:
        # Sizes ("3.00 mm", "1/8\"") are matched by number in code: embeddings put 3 and 30
        # close together. Only values made of words (materials, point styles...) are embedded.
        if re.search(r"\d", str(row["value"])):
            continue
        text = (f"{row['label']}: {row['value']} "
                f"(category: {category_names.get(row['category_id'], row['category_id'])})")
        docs.append(Document(page_content=text, metadata={
            "kind": "filter", "id": int(row["field_id"]), "value": str(row["value"])}))
        ids.append(hashlib.sha1(f"filter\n{row['category_id']}\n{row['field_id']}\n{text}".encode()).hexdigest())
    return docs, ids


def sync(catalog: dict, rows: list[dict] | None = None) -> dict:
    """Make the Chroma collection match the catalog. Unchanged entries are not re-embedded."""
    global _synced_digest
    docs, ids = _documents(catalog, rows)
    digest = hashlib.sha1("".join(sorted(ids)).encode()).hexdigest()
    with _lock:
        if digest == _synced_digest:
            return {"added": 0, "deleted": 0, "total": len(ids)}
        store = _store()
        existing = set(store.get()["ids"])
        stale = list(existing - set(ids))
        if stale:
            store.delete(ids=stale)
        new = [(d, i) for d, i in zip(docs, ids) if i not in existing]
        if new:
            store.add_documents([d for d, _ in new], ids=[i for _, i in new])
        _synced_digest = digest
        return {"added": len(new), "deleted": len(stale), "total": len(ids)}


def _pick(kind: str, items: list[dict], tokens: set[str], text: str, limit: int) -> list[dict]:
    """Entries of one kind the question is about: shared words first, then similarity."""
    chosen: list[dict] = []
    for item in items:
        if _tokens(item["name"]) & tokens:
            chosen.append(item)
    by_id = {int(i["id"]): i for i in items}
    try:
        hits = _store().similarity_search_with_score(text, k=limit, filter={"kind": kind})
        for doc, _ in hits:
            item = by_id.get(int(doc.metadata["id"]))
            if item is not None and item not in chosen:
                chosen.append(item)
    except Exception as exc:  # embedding quota / network: shared words still work
        log.warning("Catalog similarity search failed (%s), using shared words only: %s", kind, exc)
    if not chosen and kind == "category":
        chosen = items[:limit]  # nothing to go on: keep a few rather than none
    return chosen


# --------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------

def _rows_by_field(catalog: dict, rows: list[dict] | None) -> dict[int, list[tuple[str, int | None]]]:
    """field_id -> [(value, product count or None)] from /filters, else from /catalog."""
    out: dict[int, list[tuple[str, int | None]]] = {}
    if rows:
        for row in rows:
            out.setdefault(int(row["field_id"]), []).append(
                (str(row["value"]), int(row["products"]) if row.get("products") is not None else None))
        return out
    for field in catalog.get("fields", []):
        out[int(field["id"])] = [(v.strip(), None) for v in field["value"].split(",") if v.strip()]
    return out


def _similar_values(text: str, rows: list[dict] | None) -> dict[int, set[str]]:
    """field_id -> word-like values whose embedding is close to the question."""
    if not rows:
        return {}
    try:
        hits = _store().similarity_search_with_score(text, k=5, filter={"kind": "filter"})
    except Exception as exc:  # embedding quota / network: word and number matching still work
        log.warning("Filter-value similarity search failed: %s", exc)
        return {}
    out: dict[int, set[str]] = {}
    # Distances sit close together (0.25 for a real match, 0.45 for "hello"): keep a value
    # only if the best one is clearly a match and this one is about as close as the best.
    if not hits or min(score for _, score in hits) > FILTER_MATCH_MAX:
        return out
    best = min(score for _, score in hits)
    for doc, score in hits:
        if score > best + FILTER_MATCH_BAND:
            continue
        out.setdefault(int(doc.metadata["id"]), set()).add(doc.metadata["value"])
    return out


def _matching_values(values: list[str], tokens: set[str], numbers: list[float]) -> list[str]:
    hit = []
    for value in values:
        number = _first_number(value)
        by_number = number is not None and any(abs(number - n) < 1e-6 for n in numbers)
        by_word = any(len(t) >= 3 and not t.isdigit() and t in tokens for t in _tokens(value))
        if by_number or by_word:
            hit.append(value)
    return hit


def _narrow_field(field: dict, options: list[tuple[str, int | None]], tokens: set[str],
                  numbers: list[float], similar: set[str]) -> dict:
    values = [v for v, _ in options]
    entry = {"id": field["id"], "term_id": field["term_id"], "label": field["label"]}
    if len(values) <= CATALOG_SMALL_FIELD:
        entry["value"] = ",".join(values)
        return entry
    hit = _matching_values(values, tokens, numbers)
    hit += [v for v in values if v in similar and v not in hit]
    entry["value"] = ",".join(hit[:CATALOG_MAX_VALUES])
    if not hit:
        entry["examples"] = values[:3]  # shows the format when nothing matched
    return entry


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def narrow_catalog(question: str, history: list | None, catalog: dict,
                   rows: list[dict] | None = None) -> dict:
    """A catalog (same shape as /chatbot/catalog) holding only what this question needs."""
    rows = rows or None
    sync(catalog, rows)
    # A short follow-up ("inme se jo stock mein hain") only makes sense with the last question.
    previous = next((m["content"] for m in reversed(history or []) if m.get("role") == "user"), "")
    text = f"{previous} {question}".strip()
    tokens, numbers = _tokens(text), _numbers(text)

    categories = _pick("category", catalog.get("categories", []), tokens, text, CATALOG_MAX_CATEGORIES)
    brands = _pick("brand", catalog.get("brands", []), tokens, text, CATALOG_MAX_BRANDS)
    category_ids = {c["id"] for c in categories}

    options = _rows_by_field(catalog, rows)
    similar = _similar_values(text, rows)
    fields = [
        _narrow_field(f, options.get(int(f["id"]), []), tokens, numbers, similar.get(int(f["id"]), set()))
        for f in catalog.get("fields", [])
        if f["term_id"] in category_ids
    ]
    # A number in the question that matches no size value anywhere: tell the router, so it
    # keeps the requested value instead of swapping in a nearby size.
    sizes = [f for f in fields if f["label"].lower().startswith("dia")]
    if numbers and sizes and not any(f["value"] for f in sizes):
        wanted = ", ".join(f"{n:g}" for n in numbers)
        for f in sizes:
            f["note"] = f"No stored value equals the requested number ({wanted}); keep the requested value."
    return {
        "product_count": catalog.get("product_count"),
        "categories": categories,
        "brands": brands,
        "fields": fields,
    }
