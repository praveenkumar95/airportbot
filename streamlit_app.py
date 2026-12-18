"""Streamlit version of the Airline Q&A app, for Streamlit Community Cloud.

Uses the same pipeline as app.py: the store is rebuilt from the Excel file when
the app starts (once per server process), and questions are answered with the
local models shipped in models/ (see qa.py), so nothing is downloaded.

Run locally (this computer only, no usage statistics sent):
    streamlit run streamlit_app.py --server.address 127.0.0.1
"""

import re
import threading

import streamlit as st

import llm_fallback
from app import DATA_FILE, MAX_QUESTION_LEN
from qa import NOT_FOUND, answer_question
from vector_store import build_store

SESSION_LLM_LIMIT = 10  # OpenAI answers per visitor session; the FAQ itself is unlimited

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


def openai_key() -> str | None:
    """Key from Streamlit secrets (Community Cloud), else environment or .env (local)."""
    try:
        key = st.secrets.get("OPENAI_API_KEY")
    except Exception:  # no secrets file
        key = None
    return key or llm_fallback.setting("OPENAI_API_KEY")


count = init_store()
api_key = openai_key()
fallback_on = llm_fallback.enabled(api_key)

st.title("✈️ Airline Q&A")
st.caption(
    f"Ask about bookings, baggage, check-in and more. Searching {count} answers."
    + (" Questions the FAQ cannot answer are sent to OpenAI." if fallback_on else "")
)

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
    used = st.session_state.get("llm_calls", 0)
    allow_llm = fallback_on and used < SESSION_LLM_LIMIT
    result = answer_question(question, use_llm=allow_llm, api_key=api_key, lock=search_lock())
    if result["status"] == "llm":
        st.session_state["llm_calls"] = used + 1
    hits = result["matches"]

    def show_answer(hit: dict) -> None:
        # The matched question is shown as a heading, so replies like "Yes. ..." keep their context.
        with st.container(border=True):
            st.markdown(f"#### {md_escape(hit['title'])}")
            st.markdown(md_escape(hit["text"]))

    st.subheader("Answer")
    if result["status"] == "sorry":
        st.warning(NOT_FOUND)
        if fallback_on and not allow_llm:
            st.caption(f"The limit of {SESSION_LLM_LIMIT} AI answers for this session has been reached.")
        elif result.get("llm_error"):
            st.caption("The AI fallback is unavailable right now.")
    elif result["status"] == "llm":
        with st.container(border=True):
            st.markdown("#### AI answer")
            st.markdown(md_escape(result["answers"][0]["text"]))
            st.caption("Not found in the SkyNova FAQ, so this answer was written by OpenAI and may be inaccurate.")
    elif result["status"] == "choose":
        st.markdown("**Did you mean...**")
        for hit in result["answers"]:
            show_answer(hit)
    else:
        show_answer(result["answers"][0])

    if hits:
        st.subheader(f"Top {len(hits)} matches")
        for rank, hit in enumerate(hits, start=1):
            with st.container(border=True):
                st.markdown(f"**{rank}. {md_escape(hit['title'])}**  \nSimilarity {hit['score']:.3f}")
                st.markdown(md_escape(hit["text"]))
