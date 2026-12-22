"""Streamlit UI for the technical support chatbot."""

import logging

import streamlit as st

from config import CHAT_MODEL, TOP_K
from gemini import MissingKey, friendly_error
from rag import answer_stream, backend_status, retrieve, sync_knowledge, visible_sources

log = logging.getLogger("toolhoo.app")  # errors show up in Streamlit Cloud's Manage app logs

st.set_page_config(page_title="Technical Support Assistant", page_icon="🛠️")
st.title("🛠️ Technical Support Assistant")


@st.cache_resource
def load_backend_v2():  # new name: a server that stays up must not reuse the older cached dict
    """Built once per server process, not on every rerun."""
    return backend_status()


try:
    collection = load_backend_v2()
except MissingKey as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error(f"Could not start the backend: {exc}")
    st.stop()

doc_count = collection["count"]

with st.sidebar:
    st.subheader("Catalog")
    st.metric("Products online", doc_count)
    categories, brands = collection.get("categories"), collection.get("brands")
    parts = []
    if categories is not None:
        parts.append(f"{categories} {'category' if categories == 1 else 'categories'}")
    if brands is not None:
        parts.append(f"{brands} {'brand' if brands == 1 else 'brands'}")
    if collection.get("filter_values") is not None:
        parts.append(f"{collection['filter_values']} filter values in use")
    details = " · ".join(parts)
    if details:
        st.caption(details)
    st.caption(f"Model: `{CHAT_MODEL}` · top-{TOP_K} retrieval")
    st.markdown(
        "Products are fetched live from the store API for every question. "
        "Only the categories, brands and filter values a question needs are sent to the model."
    )
    if st.button("Reload index", type="primary"):
        sync_knowledge()
        load_backend_v2.clear()
        st.rerun()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if doc_count == 0:
    st.warning(
        "No available records were found in the selected backend."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources: list[dict]) -> None:
    with st.expander("Sources"):
        for s in sources:
            st.markdown(f"**[{s['n']}] {s['source']}** — match {s['score']:.0%}")
            st.caption(s["preview"])


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

# Ready-made questions: shown while the chat is empty, one click sends the question.
EXAMPLE_QUESTIONS = [
    "Which drill sizes do you have?",
    "What is the return time of an order?",
]

clicked = None
if not st.session_state.messages:
    st.caption("Try one of these:")
    for column, example in zip(st.columns(len(EXAMPLE_QUESTIONS)), EXAMPLE_QUESTIONS):
        if column.button(example, key=f"example-{example}", use_container_width=True):
            clicked = example

if prompt := (st.chat_input("Ask a technical question...") or clicked):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Only plain role/content pairs go to the model, and not the live turn.
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        rendered: list[dict] = []
        try:
            with st.spinner("Searching the docs..."):
                sources = retrieve(prompt, history=history)
            rendered = [
                {
                    "n": s.n,
                    "source": s.source,
                    "score": s.similarity,
                    "preview": s.text[:300] + ("..." if len(s.text) > 300 else ""),
                }
                for s in visible_sources(sources)
            ]
            response = st.write_stream(answer_stream(prompt, sources, history))
        except Exception as exc:
            log.exception("Chat request failed for %r", prompt)
            response = friendly_error(exc)
            st.error(response)
            with st.expander("Technical details"):
                st.code(f"{type(exc).__name__}: {exc}"[:1500])

        if rendered:
            show_sources(rendered)

    st.session_state.messages.append(
        {"role": "assistant", "content": response, "sources": rendered}
    )
