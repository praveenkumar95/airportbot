"""Split each Q&A section into sentence-boundary chunks with a 1-sentence overlap.

A section is one row of the dataset; its answer text is chunked, and every chunk
carries the row's ID, category and question as metadata.

Usage:
    python chunking.py
"""

import re

from pathlib import Path

from load_airline_qa import DATA_FILE, load_qa_data

CHUNK_SIZE = 200     # maximum characters per chunk
OVERLAP_SENTENCES = 1  # sentences repeated from the end of the previous chunk

# Split after ., ! or ? followed by whitespace and an uppercase letter, digit or quote.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP_SENTENCES) -> list[str]:
    """Group whole sentences into chunks of at most chunk_size characters.

    Each new chunk starts with the last `overlap` sentences of the previous one.
    The overlap is dropped when keeping it would push the chunk past chunk_size.
    A single sentence longer than chunk_size becomes its own chunk.
    """
    chunks: list[str] = []
    current: list[str] = []

    for sentence in split_sentences(text):
        if current and len(" ".join(current + [sentence])) > chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            if current and len(" ".join(current + [sentence])) > chunk_size:
                current = []
        current.append(sentence)

    if current:
        chunks.append(" ".join(current))
    return chunks


def embedding_text(chunk: dict) -> str:
    """Text to embed for a chunk: its section's question followed by the chunk text.

    The question carries the key words people search with (e.g. "wheelchair",
    "Wi-Fi"), which often do not appear in the answer itself.
    """
    return f"{chunk['question']} {chunk['text']}"


def chunk_sections(
    chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP_SENTENCES, path: Path = DATA_FILE
) -> list[dict]:
    """Chunk every section of the dataset and return chunks with metadata."""
    df = load_qa_data(path)
    records = []
    for row in df.itertuples(index=False):
        pieces = chunk_text(row.Answer, chunk_size, overlap)
        for i, piece in enumerate(pieces, start=1):
            records.append({
                "chunk_id": f"{row.ID}-{i}",
                "section_id": row.ID,
                "category": row.Category,
                "question": row.Question,
                "text": piece,
            })
    return records


def main() -> None:
    chunks = chunk_sections()
    print(f"Number of chunks: {len(chunks)}\n")
    for c in chunks:
        print(f"[{c['chunk_id']}] ({c['category']}) {len(c['text'])} chars")
        print(f"Q: {c['question']}")
        print(c["text"])
        print("-" * 80)


if __name__ == "__main__":
    main()
