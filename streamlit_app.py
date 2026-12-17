"""Streamlit version of the Airline Q&A app, for Streamlit Community Cloud.

Uses the same pipeline as app.py: the store is rebuilt from the Excel file when
the app starts (once per server process), and questions are matched with the
all-MiniLM-L6-v2 model shipped in models/, so nothing is downloaded.

Run locally (this computer only, no usage statistics sent):
    streamlit run streamlit_app.py --server.address 127.0.0.1
"""

import re
import threading

import streamlit as st

from app import DATA_FILE, MAX_QUESTION_LEN, NOT_FOUND, THRESHOLD, TOP_K
from vector_store import build_store, search

st.set_page_config(page_title="Airline Q&A", page_icon="✈️", layout="centered")

_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|~$])")


def md_escape(text: str) -> str:
    """Escape characters Streamlit would treat as Markdown or LaTeX (e.g. '$')."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


@st.cache_resource(show_spinner="Building the search index from the Excel file...")
def init_store() -> int:
    """Rebuild the vector store once per server process; shared by all visitors."""
    return build_store(DATA_FILE)


@st.cache_resource
def search_lock() -> threading.Lock:
    """One search at a time across all visitor sessions."""
    return threading.Lock()


count = init_store()

st.title("✈️ Airline Q&A")
st.caption(f"Ask about bookings, baggage, check-in and more. Searching {count} answer passages.")

with st.form("ask"):
    question = st.text_input(
        "Your question",
        max_chars=MAX_QUESTION_LEN,
        placeholder="e.g. How much does extra baggage cost?",
    )
    submitted = st.form_submit_button("Ask", type="primary")

question = question.strip()
if submitted and not question:
    st.info("Type a question first.")
elif submitted:
    with search_lock():
        hits = search(question, top_k=TOP_K)
    best = hits[0] if hits else None

    st.subheader("Answer")
    if best is None or best["score"] < THRESHOLD:
        st.warning(NOT_FOUND)
    else:
        st.success(md_escape(best["text"]))

    if hits:
        st.subheader(f"Top {len(hits)} matches")
        for rank, hit in enumerate(hits, start=1):
            with st.container(border=True):
                st.markdown(f"**{rank}. {md_escape(hit['title'])}**  \nScore {hit['score']:.3f}")
                st.markdown(md_escape(hit["text"]))
