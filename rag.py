"""RAG pipeline: knowledge base (Chroma) + retrieval/routing + answer generation.

Everything the chatbot needs for retrieval lives in this one file:

    1. Knowledge base   sync_knowledge(), retrieve_knowledge()   knowledge/*.md -> Chroma (knowledge_db/)
    2. Retrieval        retrieve()   the router (products.py) picks one of three branches:
                                       products  -> product API
                                       knowledge -> retrieve_knowledge()  (policies, know-how)
                                       direct    -> greeting / off-topic, ready-made reply
    3. Generation       answer(), answer_stream()   Gemini answers from the retrieved context
"""

import hashlib
import json
import threading
from dataclasses import dataclass
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    KNOWLEDGE_COLLECTION,
    KNOWLEDGE_DB,
    KNOWLEDGE_DIR,
    KNOWLEDGE_MAX_CHUNKS,
    KNOWLEDGE_MIN_SIMILARITY,
    KNOWLEDGE_SCORE_BAND,
    RERANK_CANDIDATES,
    RERANK_ENABLED,
    SYSTEM_PROMPT,
    TOP_K,
)
from gemini import get_embeddings, get_llm
from reranker import rerank

# Marker source: the reply is already final, so no second model call is needed.
DIRECT_SOURCE = "direct"
HISTORY_TURNS = 6

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT + "\n\nCONTEXT:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)


@dataclass
class Source:
    """One piece of context handed to the generator (and shown to the user as a source)."""
    n: int
    source: str
    chunk: int
    similarity: float
    text: str


# --------------------------------------------------------------------------
# 1. Knowledge base (Chroma): store policies and buying know-how
#
# The index is built from ./knowledge on first use and kept in sync afterwards:
# chunk ids are content hashes, so unchanged text is never re-embedded, edited
# text is replaced and removed text is deleted. A fresh deploy (empty Chroma
# folder) therefore rebuilds itself automatically.
# --------------------------------------------------------------------------

_knowledge_lock = threading.Lock()
_knowledge_synced = False


@dataclass
class Chunk:
    source: str
    chunk: int
    similarity: float
    text: str


@lru_cache(maxsize=1)
def _knowledge_store() -> Chroma:
    return Chroma(
        collection_name=KNOWLEDGE_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(KNOWLEDGE_DB),
        collection_metadata={"hnsw:space": "cosine"},
    )


def _load_knowledge_chunks() -> tuple[list[Document], list[str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n\n", "\n", ". ", " ", ""],
    )
    docs: list[Document] = []
    ids: list[str] = []
    for path in sorted(KNOWLEDGE_DIR.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8-sig").strip()
        if not text:
            continue
        for i, piece in enumerate(splitter.split_text(text)):
            docs.append(Document(page_content=piece, metadata={"source": path.name, "chunk": i}))
            ids.append(hashlib.sha1(f"{path.name}\n{piece}".encode("utf-8")).hexdigest())
    return docs, ids


def sync_knowledge() -> dict:
    """Bring the Chroma collection in line with ./knowledge. Safe to call repeatedly."""
    global _knowledge_synced
    with _knowledge_lock:
        store = _knowledge_store()
        docs, ids = _load_knowledge_chunks()
        existing = set(store.get()["ids"])
        wanted = set(ids)

        stale = list(existing - wanted)
        if stale:
            store.delete(ids=stale)

        new = [(d, i) for d, i in zip(docs, ids) if i not in existing]
        if new:
            store.add_documents([d for d, _ in new], ids=[i for _, i in new])
        _knowledge_synced = True
        return {"added": len(new), "deleted": len(stale), "total": len(wanted)}


def retrieve_knowledge(question: str, k: int = KNOWLEDGE_MAX_CHUNKS) -> list[Chunk]:
    """Best knowledge chunks for a question.

    Reranker on (RERANK_ENABLED): Chroma returns RERANK_CANDIDATES chunks, Gemini keeps
    the best k (reranker.py). Reranker off: only chunks close to the top score are kept.
    """
    if not _knowledge_synced:
        sync_knowledge()
    store = _knowledge_store()
    if store._collection.count() == 0:
        return []
    results = store.similarity_search_with_score(
        question, k=max(RERANK_CANDIDATES, k) if RERANK_ENABLED else k)
    best = max((1.0 - float(d) for _, d in results), default=0.0)
    chunks = []
    for doc, dist in results:
        similarity = 1.0 - float(dist)
        in_band = RERANK_ENABLED or similarity >= best - KNOWLEDGE_SCORE_BAND
        if similarity >= KNOWLEDGE_MIN_SIMILARITY and in_band:
            meta = doc.metadata or {}
            chunks.append(Chunk(
                source=meta.get("source", "unknown"),
                chunk=int(meta.get("chunk", 0) or 0),
                similarity=similarity,
                text=doc.page_content,
            ))
    return rerank(question, chunks, top_n=k) if RERANK_ENABLED else chunks


# --------------------------------------------------------------------------
# 2. Retrieval: route the question, then fetch its context
# --------------------------------------------------------------------------

def backend_status() -> dict:
    from products import get_catalog, get_filter_rows
    # force=True: this runs at start-up and on "Reload index", so it also refreshes the caches.
    catalog = get_catalog(force=True)
    try:
        filter_values = len(get_filter_rows(force=True))
    except Exception:  # /filters is optional: the catalog still works without it
        filter_values = None
    return {
        "source": "Local MySQL / Laravel API",
        "count": catalog["product_count"],
        "categories": len(catalog.get("categories", [])),
        "brands": len(catalog.get("brands", [])),
        "filter_values": filter_values,
    }


def retrieve(question: str, top_k: int = TOP_K, history: list[dict] | None = None) -> list[Source]:
    """Route the question (products.py), then return the context for the chosen branch."""
    from products import route_question  # imported here: products.py imports this module

    routed = route_question(question, history, limit=top_k)
    if routed["kind"] == "direct":
        return [Source(n=0, source=DIRECT_SOURCE, chunk=0, similarity=1.0, text=routed["reply"])]
    if routed["kind"] == "knowledge":
        return [Source(n=i, source=c["source"], chunk=c["chunk"],
                       similarity=c["similarity"], text=c["text"])
                for i, c in enumerate(routed["chunks"], start=1)]
    return [Source(n=1, source="Local MySQL / Laravel API", chunk=0,
                   similarity=1.0, text=json.dumps(routed["result"], ensure_ascii=False))]


# --------------------------------------------------------------------------
# 3. Context & answer generation
# --------------------------------------------------------------------------

def _format_history(history: list[dict]) -> list:
    """To iska matlab hai Gemini ko previous 6 conversation turns (maximum 12 messages) diye jayenge.."""
    messages = []
    for msg in history[-HISTORY_TURNS * 2:]:
        text = msg.get("content", "")
        if msg.get("role") == "assistant":
            messages.append(AIMessage(content=text))
        else:
            messages.append(HumanMessage(content=text))
    return messages


def is_direct(sources: list[Source]) -> bool:
    return len(sources) == 1 and sources[0].source == DIRECT_SOURCE


def visible_sources(sources: list[Source]) -> list[Source]:
    """Sources worth showing to the user (a direct reply has none)."""
    return [] if is_direct(sources) else sources


def answer(question: str, history: list[dict] | None = None) -> tuple[str, list[Source]]:
    # 1. Retrieve the context for this question
    sources = retrieve(question, history=history)
    if is_direct(sources):
        return sources[0].text, []

    # 2. Convert retrieved documents into a text context
    if sources:
        context = "\n\n".join(f"[{s.n}] (from {s.source})\n{s.text}" for s in sources)
    else:
        context = "(no matching documentation was found)"
    # 3. Connect prompt template with Gemini model
    chain = ANSWER_PROMPT | get_llm()

    # 4. Execute the chain using inputs
    #Lekin RAG mein prompt template useful hai, kyunki aapko retrieved context, question aur conversation history ko structured format mein provide karna hota hai.
    response = chain.invoke(
        {
            "context": context,
            "question": question,
            "chat_history": _format_history(history or []),
        }
    )

    # 5. Return generated answer and retrieved sources
    return _response_text(response.content), sources


def _response_text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str) or isinstance(block, dict)
    )


def answer_stream(question: str, sources: list[Source], history: list[dict] | None = None):
    if is_direct(sources):
        yield sources[0].text
        return
    context = "\n\n".join(
        f"[{s.n}] (from {s.source})\n{s.text}" for s in sources
    ) or "(no matching documentation was found)"
    chain = ANSWER_PROMPT | get_llm()
    for chunk in chain.stream({
        "context": context,
        "question": question,
        "chat_history": _format_history(history or []),
    }):
        text = _response_text(chunk.content)
        if text:
            yield text

# --------------------------------------------------------------------------
# Terminal CLI
# --------------------------------------------------------------------------

if __name__ == "__main__":
    chat_history: list[dict] = []
    print("Support bot ready. Press Ctrl+C to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue

        bot_reply, used_sources = answer(user_input, chat_history)
        print(f"\nBot: {bot_reply}")

        if used_sources:
            print("Sources: " + ", ".join(f"[{s.n}] {s.source}" for s in used_sources))
        print()

        chat_history.extend([
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": bot_reply},
        ])
