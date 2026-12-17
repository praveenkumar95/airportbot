"""Test retrieval with the questions and expected answers from the Excel file.

Each row's Question is sent to search(); the test passes if the top result comes
from the same row (same ID). Off-topic questions are also run: they should
score below THRESHOLD. The script then suggests a THRESHOLD value and SYNONYMS
entries that would fix failures.

Usage:
    python test_questions.py
"""

import math
import textwrap

import embeddings
from app import THRESHOLD
from embeddings import STOPWORDS, LocalEmbedder, stem, tokenize
from load_airline_qa import load_qa_data
from vector_store import EMBEDDER_PATH, build_store, search

# Questions that are not in the airline data: their best score counts as a wrong score.
OFF_TOPIC = [
    "How do I open a bank account?",
    "What is the interest rate on my savings account?",
    "I want to withdraw my salary",
    "What is the weather in Paris?",
    "Who won the football match?",
    "How do I reset my email password?",
]

WIDTH = 100


def short(text: str, n: int = 90) -> str:
    return textwrap.shorten(text, n, placeholder="...")


def run_dataset_tests(df) -> list[dict]:
    """Search every Excel question and compare the top section with the expected ID."""
    results = []
    for row in df.itertuples(index=False):
        hits = search(row.Question, top_k=1)
        top = hits[0] if hits else None
        results.append({
            "id": row.ID,
            "question": row.Question,
            "expected_answer": row.Answer,
            "top_section": top["section_id"] if top else None,
            "top_title": top["title"] if top else None,
            "score": top["score"] if top else 0.0,
            "passed": top is not None and top["section_id"] == row.ID,
        })
    return results


def run_off_topic_tests() -> list[dict]:
    results = []
    for q in OFF_TOPIC:
        hits = search(q, top_k=1)
        top = hits[0] if hits else None
        results.append({
            "question": q,
            "top_section": top["section_id"] if top else None,
            "top_title": top["title"] if top else None,
            "score": top["score"] if top else 0.0,
        })
    return results


def print_dataset_results(results: list[dict]) -> None:
    print("=" * WIDTH)
    print("DATASET QUESTIONS (pass = top result comes from the expected section)")
    print("=" * WIDTH)
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['id']}  score {r['score']:.3f}  top section: {r['top_section']}")
        print(f"   Q:        {r['question']}")
        print(f"   Expected: {short(r['expected_answer'])}")
        if not r["passed"]:
            print(f"   Got:      {r['top_section']} - {r['top_title']}")
        print()


def print_off_topic_results(results: list[dict], threshold: float) -> None:
    print("=" * WIDTH)
    print(f"OFF-TOPIC QUESTIONS (pass = best score below current THRESHOLD {threshold:.2f})")
    print("=" * WIDTH)
    for r in results:
        status = "PASS" if r["score"] < threshold else "FAIL"
        got = f"{r['top_section']} - {r['top_title']}" if r["top_section"] else "no match"
        print(f"[{status}] score {r['score']:.3f}  {r['question']}")
        print(f"   Top: {got}\n")


def suggest_threshold(correct: list[float], wrong: list[float]) -> None:
    print("=" * WIDTH)
    print("THRESHOLD SUGGESTION")
    print("=" * WIDTH)
    if not correct:
        print("No correct matches, so there is nothing to base a threshold on.\n")
        return
    lowest_correct = min(correct)
    highest_wrong = max(wrong) if wrong else 0.0
    print(f"Lowest correct score: {lowest_correct:.3f}")
    print(f"Highest wrong score:  {highest_wrong:.3f}  "
          "(failed dataset questions and off-topic questions)")

    if highest_wrong < lowest_correct:
        suggestion = math.floor((lowest_correct + highest_wrong) / 2 * 100) / 100
        print(f"Suggested THRESHOLD = {suggestion:.2f}  "
              "(midpoint: accepts every correct match and rejects every wrong one)\n")
        return

    # Scores overlap: no value separates them, so pick the one that gets the most right.
    candidates = sorted({round(s, 2) for s in correct + wrong} | {round(s + 0.01, 2) for s in correct + wrong})
    best = max(
        candidates,
        key=lambda t: (sum(s >= t for s in correct) + sum(s < t for s in wrong), -t),
    )
    kept = sum(s >= best for s in correct)
    rejected = sum(s < best for s in wrong)
    print("The scores overlap, so no threshold separates them cleanly.")
    print(f"Suggested THRESHOLD = {best:.2f}  (best trade-off: keeps {kept}/{len(correct)} "
          f"correct answers, rejects {rejected}/{len(wrong)} wrong ones)\n")


def suggest_synonyms(failures: list[dict], df, embedder: LocalEmbedder) -> None:
    """For each failure, map question words missing from the data to key words of the expected answer.

    Each suggestion is tried out by adding it to SYNONYMS temporarily and searching again.
    """
    print("=" * WIDTH)
    print("SYNONYMS SUGGESTIONS")
    print("=" * WIDTH)
    if not failures:
        print("No failures: nothing to fix.\n")
        return

    answers = dict(zip(df["ID"], df["Answer"]))
    fixes = {}
    for f in failures:
        raw_words = [w for w in embeddings._NON_WORD.sub(" ", f["question"].lower()).split()
                     if w not in STOPWORDS and w not in embeddings.SYNONYMS]
        unknown = [w for w in dict.fromkeys(raw_words) if stem(w) not in embedder.vocab]

        # Key words of the expected answer that the question does not already contain,
        # ranked by IDF (rarest first); keep the word as written in the answer.
        query_terms = set(tokenize(f["question"], apply_synonyms=True))
        answer_words = {}
        for w in embeddings._NON_WORD.sub(" ", answers[f["id"]].lower()).split():
            t = stem(w)
            if w not in STOPWORDS and t in embedder.vocab and t not in query_terms and not w.isdigit():
                answer_words.setdefault(t, w)
        ranked = sorted(answer_words, key=lambda t: -embedder.idf[embedder.vocab[t]])
        target = " ".join(answer_words[t] for t in ranked[:2])

        print(f"{f['id']}: {f['question']}")
        if not unknown:
            print("   Every word of this question is already in the data; the answer wins on other words.")
            print("   A synonym will not help here: consider embedding each row's question with its answer.\n")
            continue
        if not target:
            print(f"   Unknown words {unknown}, but no distinctive answer words to map them to.\n")
            continue

        print(f"   Words not in the data: {unknown}")
        for word in unknown:
            embeddings.SYNONYMS[word] = target
            try:
                hits = search(f["question"], top_k=1)
            finally:
                del embeddings.SYNONYMS[word]
            fixed = bool(hits) and hits[0]["section_id"] == f["id"]
            new_score = hits[0]["score"] if hits else 0.0
            print(f'   Try: "{word}": "{target}",   -> '
                  f"{'FIXES it' if fixed else 'does not fix it'} (new top score {new_score:.3f})")
            if fixed:
                fixes[word] = target
        print()

    if fixes:
        print("Candidate SYNONYMS entries (each fixed its own question). Review before adding:")
        print("prefer real synonyms of the word; skip general words such as 'happens' or 'know',")
        print("which would pull unrelated questions toward this one answer.")
        for k, v in fixes.items():
            print(f'    "{k}": "{v}",')
        print()


def main() -> None:
    build_store()
    embedder = LocalEmbedder.load(EMBEDDER_PATH)
    df = load_qa_data()

    dataset = run_dataset_tests(df)
    off_topic = run_off_topic_tests()

    print_dataset_results(dataset)
    print_off_topic_results(off_topic, THRESHOLD)

    passed = sum(r["passed"] for r in dataset)
    below = sum(r["passed"] and r["score"] < THRESHOLD for r in dataset)
    print("=" * WIDTH)
    print("SUMMARY")
    print("=" * WIDTH)
    print(f"Dataset questions: {passed}/{len(dataset)} passed, {len(dataset) - passed} failed")
    print(f"Correct matches below current THRESHOLD {THRESHOLD:.2f} (the app would say 'Sorry'): {below}")
    print(f"Off-topic questions rejected at current THRESHOLD: "
          f"{sum(r['score'] < THRESHOLD for r in off_topic)}/{len(off_topic)}\n")

    correct = [r["score"] for r in dataset if r["passed"]]
    wrong = [r["score"] for r in dataset if not r["passed"]] + [r["score"] for r in off_topic]
    suggest_threshold(correct, wrong)
    suggest_synonyms([r for r in dataset if not r["passed"]], df, embedder)


if __name__ == "__main__":
    main()
