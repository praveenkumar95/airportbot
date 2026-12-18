"""Turn a question into what the app shows: one answer, a choice of two, or "Sorry".

Shared by app.py (http.server), streamlit_app.py, check_offline.py and test_questions.py.

How it works:
1. Ranking: vector_store.search ranks the answers by their best-matching indexed
   phrasing (workbook question, 8 paraphrases, question + answer), using the
   all-MiniLM-L6-v2 embeddings. "score" is that cosine similarity.
2. Rejection: the cross-encoder reranker (ms-marco-MiniLM-L-6-v2) reads the
   question together with the top answer and gives a relevance logit, roughly
   -11 (unrelated) to +11. Below THRESHOLD the app says "Sorry".
3. Close calls: if the top two answers' similarities are within MARGIN, both are
   shown ("Did you mean...").
4. Fallback: questions rejected in step 2 go to OpenAI (llm_fallback.py), if a key
   is configured. Everything the FAQ answers stays local and uses no tokens.

Why this design: on the tuning sets (workbook, reworded and off-topic questions;
never heldout.py) it showed the right answer for 98 of 101 in-scope questions.
Letting the reranker or BM25 keyword search reorder the answers did worse (96-97).

THRESHOLD -6.6: every correct tuning answer scored -6.51 or higher; the off-topic
question just below scored -6.75. Raising it rejects more off-topic questions
only above -4, at the cost of 2-7 correct answers.
MARGIN 0.06: at most about 10% of tuning questions get two answers.
"""

from contextlib import nullcontext

from reranker import get_reranker
from vector_store import search

THRESHOLD = -6.6
MARGIN = 0.06
TOP_K = 3
NOT_FOUND = "Sorry, I couldn't find that in the airline data."


def find(question: str, top_k: int = TOP_K) -> list[dict]:
    """Ranked answers for the question; the top one also gets a reranker "relevance"."""
    hits = search(question, top_k=top_k) if question.strip() else []
    if hits:
        top = hits[0]
        hits[0]["relevance"] = float(get_reranker().score(question, [f"{top['title']} {top['text']}"])[0])
    return hits


def decide(hits: list[dict]) -> dict:
    """Apply THRESHOLD and MARGIN to hits from find().

    Returns a dict with:
      status:  "answer" (one answer), "choose" (two close answers) or "sorry"
      answers: the hits to show as answers (1 or 2; empty for "sorry")
      matches: the top TOP_K hits, for the "Top matches" list
    """
    matches = hits[:TOP_K]
    if not hits or hits[0]["relevance"] < THRESHOLD:
        return {"status": "sorry", "answers": [], "matches": matches}
    if len(hits) > 1 and hits[0]["score"] - hits[1]["score"] < MARGIN:
        return {"status": "choose", "answers": hits[:2], "matches": matches}
    return {"status": "answer", "answers": hits[:1], "matches": matches}


def answer_question(question: str, use_llm: bool = True, api_key: str | None = None, lock=None) -> dict:
    """Decide what to show for a question (see decide).

    If the local pipeline says "sorry" and use_llm is true, the question goes to
    the OpenAI fallback (llm_fallback.py) with the top FAQ matches as reference.
    Then status is "llm" and answers holds one entry with source "openai".
    If the fallback is off or fails, the result stays "sorry" and llm_error says why.
    lock, if given, is held only during the local search, not the OpenAI call.
    """
    with lock or nullcontext():
        result = decide(find(question))
    if result["status"] != "sorry" or not use_llm or not question.strip():
        return result

    import llm_fallback  # imported only when needed

    if not llm_fallback.enabled(api_key):
        return result
    try:
        text = llm_fallback.ask(question, result["matches"], api_key=api_key)
    except llm_fallback.FallbackUnavailable as exc:
        return {**result, "llm_error": str(exc)}
    return {**result, "status": "llm", "answers": [{"text": text, "source": "openai"}]}
