"""Measure answer quality on four question sets.

  workbook  - the questions from the Excel file (expected: that row)
  reworded  - paraphrases.py: reworded questions (used for tuning)
  heldout   - heldout.py: REPORT ONLY, never used for tuning
  off-topic - paraphrases.OFF_TOPIC: should be rejected ("Sorry")

For in-scope sets it reports:
  top-1 / top-3 / top-10  right answer ranked first / in the first 3 / in the first 10
  shown right             the app shows the right answer (alone or as one of two)
  two shown               "Did you mean..." with two answers (MARGIN)
  wrongly rejected        the app says "Sorry" although the top answer is right
For off-topic it reports how many the app rejects. It then suggests a THRESHOLD
from the tuning sets only (workbook, reworded, off-topic): the lowest reranker
score of a correct answer against the highest off-topic score.

Usage:
    python test_questions.py                  # summary + workbook/reworded failures
    python test_questions.py --show-heldout   # also list held-out failures
"""

import argparse
import textwrap

from heldout import HELDOUT
from load_airline_qa import load_qa_data
from paraphrases import OFF_TOPIC, PARAPHRASES
from qa import MARGIN, THRESHOLD, decide, find
from vector_store import build_store

WIDTH = 100
CANDIDATES = 10  # distinct answers requested per question


def evaluate(cases: list[tuple[str, tuple[str, ...]]]) -> list[dict]:
    rows = []
    for question, expected in cases:
        hits = find(question, top_k=CANDIDATES)
        ids = [h["section_id"] for h in hits]
        shown = decide(hits)
        rows.append({
            "question": question,
            "expected": expected,
            "got": ids[:3],
            "score": hits[0]["relevance"] if hits else float("-inf"),
            "top1": bool(ids) and ids[0] in expected,
            "top3": any(i in expected for i in ids[:3]),
            "top10": any(i in expected for i in ids[:10]),
            "status": shown["status"],
            "shown_right": any(h["section_id"] in expected for h in shown["answers"]),
        })
    return rows


def summarize(name: str, rows: list[dict]) -> str:
    n = len(rows)
    c = lambda key: sum(r[key] for r in rows)  # noqa: E731
    two = sum(r["status"] == "choose" for r in rows)
    wrongly_rejected = sum(r["top1"] and r["status"] == "sorry" for r in rows)
    return (f"{name:9s} top-1 {c('top1'):2d}/{n} ({c('top1') / n:6.1%})  top-3 {c('top3'):2d}/{n} "
            f"({c('top3') / n:6.1%})  top-10 {c('top10'):2d}/{n}  shown right {c('shown_right'):2d}/{n}  "
            f"two shown {two:2d}  wrongly rejected {wrongly_rejected:2d}")


def print_failures(name: str, rows: list[dict], titles: dict) -> None:
    fails = [r for r in rows if not r["top1"]]
    print(f"\n{name}: {len(fails)} top-1 failures")
    for r in fails:
        print(f"  [{'top-3' if r['top3'] else 'MISS '}] {r['question']}")
        print(f"      want {'/'.join(r['expected'])} ({textwrap.shorten(titles[r['expected'][0]], 60)}); "
              f"got {', '.join(r['got'])}  score {r['score']:.3f}  app: {r['status']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--show-heldout", action="store_true", help="list held-out failures (report only)")
    args = parser.parse_args()

    build_store()
    df = load_qa_data()
    titles = dict(zip(df["ID"], df["Question"]))

    workbook = evaluate([(q, (i,)) for i, q in zip(df["ID"], df["Question"])])
    reworded = evaluate(PARAPHRASES)
    heldout = evaluate(HELDOUT)
    off_hits = [find(q, top_k=CANDIDATES) for q in OFF_TOPIC]
    off_scores = [h[0]["relevance"] if h else float("-inf") for h in off_hits]
    off_rejected = sum(decide(h)["status"] == "sorry" for h in off_hits)

    print("=" * WIDTH)
    print(f"RESULTS (THRESHOLD {THRESHOLD}, MARGIN {MARGIN})")
    print("=" * WIDTH)
    print(summarize("workbook", workbook))
    print(summarize("reworded", reworded))
    print(summarize("heldout", heldout))
    print(f"{'off-topic':9s} rejected {off_rejected}/{len(OFF_TOPIC)}   "
          f"top scores: {', '.join(f'{s:.2f}' for s in off_scores)}")

    print_failures("workbook", workbook, titles)
    print_failures("reworded", reworded, titles)
    if args.show_heldout:
        print_failures("heldout (report only)", heldout, titles)

    # Threshold from the tuning sets only (never the held-out set).
    correct = [r["score"] for r in workbook + reworded if r["top1"]]
    print("\n" + "=" * WIDTH)
    print("THRESHOLD (from workbook, reworded and off-topic sets only)")
    print("=" * WIDTH)
    lo = min(correct)
    above = sorted(s for s in off_scores if s >= lo)
    below = max((s for s in off_scores if s < lo), default=float("-inf"))
    print(f"lowest correct score {lo:.3f}; highest off-topic score below it {below:.3f}")
    print(f"suggested THRESHOLD = {(lo + below) / 2:.3f} (keeps every correct tuning answer); current {THRESHOLD}")
    print(f"off-topic questions scoring above every threshold that keeps all correct answers: {len(above)} "
          f"({', '.join(f'{s:.2f}' for s in above)})")


if __name__ == "__main__":
    main()
