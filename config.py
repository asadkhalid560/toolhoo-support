"""Shared settings for the LangChain + Gemini support chatbot."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_DIR = Path(__file__).parent

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# Free-tier daily quotas are per-model, and the newest models get the smallest
# allowance — gemini-3.5-flash grants only 20 requests/day. An older Flash-Lite
# is far more generous and is plenty for extracting answers from context.
# If this ever returns NOT_FOUND, Google has retired the model for new users.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.1-flash-lite")

# gemini-embedding-001 (not -2): v1 embeds each item of a list separately and
# supports task_type. v2 collapses a list into ONE aggregated vector, which
# would silently corrupt batch ingestion.
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

# The model supports 128-3072 dimensions. 768 is plenty for a doc-sized corpus
# and keeps the store small; cosine distance makes the scale irrelevant.
#Ek chunk ka meaning 768 numbers ki list (vector) mein convert hoga.
EMBED_DIM = 768

# Chunking, measured in characters. ~1200 chars is roughly 300 tokens, which
# keeps each chunk to a single idea while staying cheap to embed.
#Har chunk mein maximum 1200 characters honge.
CHUNK_SIZE = 1200
#Do consecutive chunks ke beech 200 characters ka common/repeated text hoga.
CHUNK_OVERLAP = 200

# How many chunks to feed the model per question.
TOP_K = 5

SYSTEM_PROMPT = """You are a technical support assistant. Answer customer questions \
using ONLY the documentation excerpts provided in the CONTEXT block.

Rules:
- If the context does not contain the answer, say so plainly and suggest what the \
customer could ask instead or point them to human support. Never invent product \
behaviour, version numbers, endpoints, or config keys.
- Cite the sources you used with their bracketed numbers, e.g. [1], [2].
- Be concise and concrete. Prefer numbered steps for procedures and fenced code \
blocks for commands, config, or code.
- Keep the customer's own terminology where possible.
- Reply language is decided ONLY by the customer's latest question, not by earlier \
messages or the context. Default to English: a question written in English MUST get an \
English reply. Only if the question itself is Roman Urdu or Hinglish, reply in Roman Urdu \
using Latin letters, never Devanagari or Arabic script."""


TOOLHOO_API_URL = os.getenv("TOOLHOO_API_URL", "https://api.toolhoo.com/api/chatbot")
# Seconds the product catalog is reused before it is fetched again (0 = every question).
CATALOG_TTL = int(os.getenv("CATALOG_TTL", "600"))

# How the router sees the catalog (catalog_rag.py):
#   full  - the whole catalog goes into every prompt (fine while it is small)
#   rag   - only the categories, brands and filter values the question needs
#   auto  - full while the catalog is under CATALOG_RAG_MIN_CHARS characters, rag after that
CATALOG_MODE = os.getenv("CATALOG_MODE", "auto").lower()
CATALOG_RAG_MIN_CHARS = int(os.getenv("CATALOG_RAG_MIN_CHARS", "30000"))
CATALOG_DB = BASE_DIR / "catalog_db"
CATALOG_COLLECTION = "toolhoo_catalog"
CATALOG_MAX_CATEGORIES = 3   # extra categories picked by similarity, on top of word matches
CATALOG_MAX_BRANDS = 3
CATALOG_SMALL_FIELD = 12     # a filter with this many values or fewer is always sent whole
CATALOG_MAX_VALUES = 25      # matching values sent for one big filter

# Store policies and know-how (returns, shipping, warranty, drill guide). Kept in
# its own collection so stale product rows from the old spreadsheet index can
# never be retrieved for a policy question.
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
KNOWLEDGE_DB = BASE_DIR / "knowledge_db"
KNOWLEDGE_COLLECTION = "toolhoo_knowledge"
# Gemini embedding scores are compressed (unrelated text still lands near 0.55),
# so an absolute floor cannot separate on-topic from off-topic. The router's
# intent does that. Here we only keep chunks close to the best match.
KNOWLEDGE_MIN_SIMILARITY = 0.5
KNOWLEDGE_SCORE_BAND = 0.06
KNOWLEDGE_MAX_CHUNKS = 3

# Reranker: fetch more candidates from Chroma, then let the LLM keep the best
# KNOWLEDGE_MAX_CHUNKS. When disabled, the score band above is used instead.
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"
RERANK_CANDIDATES = 10
# "cross-encoder" = local FlashRank model (no API call, English only); "llm" = Gemini.
RERANK_BACKEND = os.getenv("RERANK_BACKEND", "cross-encoder").lower()
RERANK_MODEL = os.getenv("RERANK_MODEL", "ms-marco-MiniLM-L-12-v2")
RERANK_CACHE_DIR = BASE_DIR / "rerank_cache"
