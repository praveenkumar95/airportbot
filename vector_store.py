"""ChromaDB vector store for the airline Q&A, using LocalEmbedder vectors.

Each answer is indexed several times, all entries carrying the same answer ID:
  - its workbook question and the paraphrases in question_paraphrases.json,
  - one "question + answer" entry.
At query time hits are deduplicated by answer ID, keeping each answer's best score.

ChromaDB never embeds anything itself: every vector comes from LocalEmbedder
(the all-MiniLM-L6-v2 model shipped in models/) and is passed through
embeddings= / query_embeddings=, and collections are opened with
embedding_function=None so the default (model-downloading) function is never used.

Usage:
    python vector_store.py   # rebuild the store and run one test question
"""

import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from embeddings import get_embedder
from load_airline_qa import DATA_FILE, load_qa_data

BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "chroma_db"
PARAPHRASES_FILE = BASE_DIR / "question_paraphrases.json"
COLLECTION_NAME = "airline_data"
COLLECTION_METADATA = {"hnsw:space": "cosine"}


def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(DB_DIR), settings=Settings(anonymized_telemetry=False)
    )


def load_answers(data_file: Path = DATA_FILE) -> list[dict]:
    """One record per answer: id, category, question, answer, paraphrases."""
    paraphrases = json.loads(PARAPHRASES_FILE.read_text(encoding="utf-8"))
    df = load_qa_data(Path(data_file))
    return [
        {
            "id": r.ID,
            "category": r.Category,
            "question": r.Question,
            "answer": r.Answer,
            "paraphrases": paraphrases.get(r.ID, []),
        }
        for r in df.itertuples(index=False)
    ]


def index_entries(answers: list[dict]) -> list[dict]:
    """Every text to embed, each tagged with its answer."""
    entries = []
    for a in answers:
        for k, phrasing in enumerate([a["question"], *a["paraphrases"]]):
            entries.append({"id": f"{a['id']}-q{k}", "text": phrasing, "kind": "question", "answer": a})
        entries.append({"id": f"{a['id']}-qa", "text": f"{a['question']} {a['answer']}", "kind": "qa", "answer": a})
    return entries


def build_store(data_file: Path = DATA_FILE) -> int:
    """Embed every entry and rebuild the collection from scratch.

    The collection is deleted and recreated on every run, so entries removed or
    renumbered in the data never linger, and a change of model (and so of
    vector size) cannot clash with an existing collection.
    Returns the number of answers indexed.
    """
    answers = load_answers(data_file)
    entries = index_entries(answers)
    vectors = get_embedder().embed_many([e["text"] for e in entries])

    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except (NotFoundError, ValueError):
        pass  # first run: nothing to delete

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata=COLLECTION_METADATA,
        embedding_function=None,
    )
    collection.add(
        ids=[e["id"] for e in entries],
        embeddings=vectors.tolist(),
        documents=[e["text"] for e in entries],
        metadatas=[
            {
                "section_id": e["answer"]["id"],
                "title": e["answer"]["question"],
                "answer": e["answer"]["answer"],
                "category": e["answer"]["category"],
                "kind": e["kind"],
            }
            for e in entries
        ],
    )
    return len(answers)


def search(question: str, top_k: int = 3) -> list[dict]:
    """Return the top_k distinct answers most similar to the question, best first.

    Each result has text (the full answer), title (its workbook question),
    score (best cosine similarity among the answer's entries), section_id,
    category and matched (the indexed text that scored best).
    Returns an empty list for an empty question.
    """
    if not question.strip():
        return []
    query_vec = get_embedder().embed(question, is_query=True)
    collection = get_client().get_collection(COLLECTION_NAME, embedding_function=None)
    res = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=collection.count(),  # all entries, so every answer can be ranked
        include=["documents", "metadatas", "distances"],
    )
    best: dict[str, dict] = {}
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        sid = meta["section_id"]
        if sid not in best:  # results come sorted by distance, so the first is the best
            best[sid] = {
                "text": meta["answer"],
                "title": meta["title"],
                "score": 1 - dist,
                "section_id": sid,
                "category": meta["category"],
                "matched": doc,
            }
            if len(best) == top_k:
                break
    return list(best.values())


def main() -> None:
    count = build_store()
    print(f"Indexed {count} answers in '{COLLECTION_NAME}' at {DB_DIR}\n")

    question = "How much does it cost to add extra baggage?"
    print(f"Question: {question}\n")
    for rank, hit in enumerate(search(question), start=1):
        print(f"{rank}. [{hit['score']:.3f}] {hit['title']}  (matched: {hit['matched']!r})")
        print(f"   {hit['text']}\n")


if __name__ == "__main__":
    main()
