"""Test search quality and suggest THRESHOLD and SYNONYMS values.

Three sets of questions are run through search():
  1. the questions from the Excel file (pass = top result is that row),
  2. reworded questions from paraphrases.py (pass = top result is an expected row),
  3. off-topic questions (pass = best score below THRESHOLD).

The workbook questions are part of the text that is searched, so they are easy;
the reworded questions are the real measure.

Usage:
    python test_questions.py
"""

import re
import textwrap

import embeddings
from app import THRESHOLD
from load_airline_qa import load_qa_data
from paraphrases import OFF_TOPIC, PARAPHRASES
from vector_store import build_store, search

WIDTH = 100
_STOP = set("a an and are be can do does for from get how i if in is it me my of on or the to what "
            "when where which will with you your this that there".split())


def short(text: str, n: int = 90) -> str:
    return textwrap.shorten(text, n, placeholder="...")


def top_hit(question: str) -> dict | None:
    hits = search(question, top_k=1)
    return hits[0] if hits else None


def run_set(name: str, cases: list[tuple[str, tuple[str, ...]]], answers: dict, titles: dict) -> list[dict]:
    """Run (question, expected IDs) cases; print PASS/FAIL with top section and score."""
    print("=" * WIDTH)
    print(name)
    print("=" * WIDTH)
    results = []
    for question, expected in cases:
        hit = top_hit(question)
        passed = hit is not None and hit["section_id"] in expected
        score = hit["score"] if hit else 0.0
        print(f"[{'PASS' if passed else 'FAIL'}] score {score:.3f}  top section: "
              f"{hit['section_id'] if hit else '-'}  expected: {'/'.join(expected)}")
        print(f"   Q:        {question}")
        print(f"   Expected: {short(answers[expected[0]])}")
        if not passed and hit:
            print(f"   Got:      {hit['section_id']} - {titles[hit['section_id']]}")
        results.append({"question": question, "expected": expected, "passed": passed, "score": score})
    print()
    return results


def run_off_topic() -> list[float]:
    print("=" * WIDTH)
    print(f"OFF-TOPIC QUESTIONS (pass = best score below current THRESHOLD {THRESHOLD:.2f})")
    print("=" * WIDTH)
    scores = []
    for q in OFF_TOPIC:
        hit = top_hit(q)
        score = hit["score"] if hit else 0.0
        scores.append(score)
        got = f"{hit['section_id']} - {hit['title']}" if hit else "no match"
        print(f"[{'PASS' if score < THRESHOLD else 'FAIL'}] score {score:.3f}  {q}")
        print(f"   Top: {got}")
    print()
    return scores


def suggest_threshold(correct: list[float], off_topic: list[float]) -> None:
    print("=" * WIDTH)
    print("THRESHOLD SUGGESTION")
    print("=" * WIDTH)
    lowest_correct, highest_wrong = min(correct), max(off_topic)
    print(f"Lowest correct score:   {lowest_correct:.3f}  (passed workbook and reworded questions)")
    print(f"Highest off-topic score: {highest_wrong:.3f}")
    if highest_wrong < lowest_correct:
        mid = round((lowest_correct + highest_wrong) / 2, 2)
        print(f"Suggested THRESHOLD = {mid:.2f}  (midpoint: keeps every correct answer, "
              f"rejects every off-topic question). Current value: {THRESHOLD:.2f}\n")
    else:
        kept = sum(s >= THRESHOLD for s in correct)
        print(f"The scores overlap, so no value separates them. At the current {THRESHOLD:.2f}: "
              f"{kept}/{len(correct)} correct answers kept, "
              f"{sum(s < THRESHOLD for s in off_topic)}/{len(off_topic)} off-topic rejected.\n")
    print("A threshold cannot fix questions whose top result is the wrong row; see SYNONYMS below.\n")


def suggest_synonyms(failures: list[dict], titles: dict) -> None:
    """For each failed question, try mapping one of its words to the expected row's key words."""
    print("=" * WIDTH)
    print("SYNONYMS SUGGESTIONS (each entry is tried out before it is suggested)")
    print("=" * WIDTH)
    if not failures:
        print("No failures: nothing to fix.\n")
        return
    fixes = {}
    for f in failures:
        target_words = [w for w in re.findall(r"[a-z0-9]+", titles[f["expected"][0]].lower()) if w not in _STOP]
        target = " ".join(target_words)
        found = None
        for word in dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", f["question"].lower()) if w not in _STOP):
            if word in embeddings.SYNONYMS:
                continue
            embeddings.SYNONYMS[word] = target
            try:
                hit = top_hit(f["question"])
            finally:
                del embeddings.SYNONYMS[word]
            if hit and hit["section_id"] in f["expected"]:
                found = (word, hit["score"])
                break
        print(f"{f['question']}  (want {f['expected'][0]}: {titles[f['expected'][0]]})")
        if found:
            print(f'   Suggest: "{found[0]}": "{target}",  -> fixes it (score {found[1]:.3f})')
            fixes[found[0]] = target
        else:
            print("   No single-word synonym fixes this one.")
    if fixes:
        print("\nCandidate SYNONYMS entries. Review before adding: a common word mapped to one")
        print("answer pulls unrelated questions toward that answer.")
        for k, v in fixes.items():
            print(f'    "{k}": "{v}",')
    print()


def main() -> None:
    build_store()
    df = load_qa_data()
    answers = dict(zip(df["ID"], df["Answer"]))
    titles = dict(zip(df["ID"], df["Question"]))

    workbook = run_set("WORKBOOK QUESTIONS (pass = top result is the same row)",
                       [(q, (i,)) for i, q in zip(df["ID"], df["Question"])], answers, titles)
    reworded = run_set("REWORDED QUESTIONS (pass = top result is an expected row)",
                       PARAPHRASES, answers, titles)
    off_topic = run_off_topic()

    print("=" * WIDTH)
    print("SUMMARY")
    print("=" * WIDTH)
    for name, res in (("Workbook questions", workbook), ("Reworded questions", reworded)):
        ok = sum(r["passed"] for r in res)
        below = sum(r["passed"] and r["score"] < THRESHOLD for r in res)
        print(f"{name}: {ok}/{len(res)} passed; {below} correct but below THRESHOLD (app would say 'Sorry')")
    print(f"Off-topic questions rejected: {sum(s < THRESHOLD for s in off_topic)}/{len(off_topic)}\n")

    correct = [r["score"] for r in workbook + reworded if r["passed"]]
    suggest_threshold(correct, off_topic)
    suggest_synonyms([r for r in workbook + reworded if not r["passed"]], titles)


if __name__ == "__main__":
    main()
