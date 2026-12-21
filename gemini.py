"""LangChain wrappers for Gemini chat and embeddings."""

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from config import CHAT_MODEL, EMBED_DIM, EMBED_MODEL, GEMINI_API_KEY

# The free tier has a low requests-per-minute ceiling, so ingest in modest batches.
EMBED_BATCH = 32
# Chat calls: fail fast instead of retrying for minutes. With 8 retries a rate-limited
# or overloaded Gemini kept one question hanging for over a minute.
MAX_RETRIES = 2
CHAT_TIMEOUT = 30  # seconds per request


class MissingKey(RuntimeError):
    pass


def require_key() -> str:
    if not GEMINI_API_KEY:
        raise MissingKey(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add a key "
            "from https://aistudio.google.com/apikey"
        )
    return GEMINI_API_KEY


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Document embed uses RETRIEVAL_DOCUMENT; queries use RETRIEVAL_QUERY."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL,
        google_api_key=require_key(),
        output_dimensionality=EMBED_DIM,
    )


def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=require_key(),
        temperature=0.2,  # Support answers should be repeatable, not creative.
        max_retries=MAX_RETRIES,
        timeout=CHAT_TIMEOUT,
    )


def friendly_error(exc: Exception) -> str:
    """Short message for the chat window; the raw error stays in the server log."""
    text = f"{type(exc).__name__} {exc}".lower()
    if isinstance(exc, MissingKey):
        return str(exc)
    if any(w in text for w in ("429", "resource_exhausted", "quota", "rate limit")):
        return "The assistant has hit its usage limit right now. Please try again in a minute."
    if any(w in text for w in ("timeout", "timed out", "503", "unavailable", "overloaded", "deadline")):
        return "The assistant is busy right now. Please try again in a moment."
    return f"Sorry, the request failed: {exc}"
