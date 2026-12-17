"""Load the Airline Customer Support Q&A dataset from Excel.

Usage:
    python load_airline_qa.py                 # load and print a summary
    python load_airline_qa.py --export-jsonl  # also write airline_qa.jsonl (chat format for LLM fine-tuning)
"""

import argparse
import json
from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent / "Airline_QA_Dataset_for_LLM_Training.xlsx"
QA_SHEET = "QA Dataset"
REQUIRED_COLUMNS = ["ID", "Category", "Question", "Answer"]


def load_qa_data(path: Path = DATA_FILE) -> pd.DataFrame:
    """Read the QA sheet, check its columns, and drop empty or duplicate rows."""
    df = pd.read_excel(path, sheet_name=QA_SHEET)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in '{QA_SHEET}': {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].astype("string").str.strip()

    df = df.dropna(subset=["Question", "Answer"])
    df = df.drop_duplicates(subset=["Question"]).reset_index(drop=True)
    return df


def load_readme(path: Path = DATA_FILE) -> str:
    """Return the 'Read Me' sheet as plain text."""
    df = pd.read_excel(path, sheet_name="Read Me", header=None)
    return "\n".join(str(v) for v in df[0].dropna())


def export_jsonl(df: pd.DataFrame, out_path: Path) -> None:
    """Write each Q&A pair as a chat-format record (one JSON object per line)."""
    with open(out_path, "w", encoding="utf-8") as f:
        for row in df.itertuples(index=False):
            record = {
                "id": row.ID,
                "category": row.Category,
                "messages": [
                    {"role": "user", "content": row.Question},
                    {"role": "assistant", "content": row.Answer},
                ],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the Airline Q&A dataset.")
    parser.add_argument("--file", type=Path, default=DATA_FILE, help="Path to the Excel file")
    parser.add_argument("--export-jsonl", action="store_true", help="Export to airline_qa.jsonl")
    args = parser.parse_args()

    df = load_qa_data(args.file)

    print(f"Loaded {len(df)} Q&A pairs from '{args.file.name}'\n")
    print("Questions by category:")
    print(df["Category"].value_counts().to_string(), "\n")
    print("Sample rows:")
    print(df.head().to_string(index=False, max_colwidth=60))

    if args.export_jsonl:
        out = args.file.with_name("airline_qa.jsonl")
        export_jsonl(df, out)
        print(f"\nExported {len(df)} records to {out}")


if __name__ == "__main__":
    main()
