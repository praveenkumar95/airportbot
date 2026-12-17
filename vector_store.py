"""ChromaDB vector store for the airline Q&A chunks, using LocalEmbedder vectors.

ChromaDB never embeds anything itself: every vector comes from LocalEmbedder and
is passed through embeddings= / query_embeddings=, and collections are opened with
embedding_function=None so the default (model-downloading) function is never used.

Usage:
    python vector_store.py   # rebuild the store and run one test question
"""

from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from chunking import chunk_sections, embedding_text
from embeddings import LocalEmbedder
from load_airline_qa import DATA_FILE

BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "chroma_db"
EMBEDDER_PATH = BASE_DIR / "embedder.json"
COLLECTION_NAME = "airline_data"
COLLECTION_METADATA = {"hnsw:space": "cosine"}


def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(DB_DIR), settings=Settings(anonymized_telemetry=False)
    )


def build_store(data_file: Path = DATA_FILE) -> int:
    """Chunk the data, fit the embedder, and rebuild the collection from scratch.

    The collection is deleted and recreated on every run: the vector size follows
    the vocabulary, which changes whenever the data file changes, so upserting
    into an existing collection is not safe.
    Returns the number of chunks stored.
    """
    chunks = chunk_sections(path=Path(data_file))
    texts = [c["text"] for c in chunks]          # stored and shown as the answer
    to_embed = [embedding_text(c) for c in chunks]  # question + answer, used for matching

    embedder = LocalEmbedder().fit(to_embed)
    embedder.save(EMBEDDER_PATH)  # search() must embed questions with this same vocabulary
    vectors = embedder.embed_many(to_embed)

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
        ids=[c["chunk_id"] for c in chunks],
        embeddings=vectors.tolist(),
        documents=texts,
        metadatas=[
            {
                "title": c["question"],
                "category": c["category"],
                "section_id": c["section_id"],
            }
            for c in chunks
        ],
    )
    return len(chunks)


def search(question: str, top_k: int = 3) -> list[dict]:
    """Return the top_k chunks most similar to the question.

    Each result has text, title, score (cosine similarity = 1 - distance),
    section_id and category.
    Returns an empty list if no word of the question is in the vocabulary.
    """
    if not EMBEDDER_PATH.exists():
        raise FileNotFoundError(f"{EMBEDDER_PATH.name} not found: run build_store() first.")
    embedder = LocalEmbedder.load(EMBEDDER_PATH)
    query_vec = embedder.embed(question, is_query=True)
    if not query_vec.any():
        return []

    collection = get_client().get_collection(COLLECTION_NAME, embedding_function=None)
    res = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "text": doc,
            "title": meta["title"],
            "score": 1 - dist,
            "section_id": meta["section_id"],
            "category": meta["category"],
        }
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def main() -> None:
    count = build_store()
    print(f"Stored {count} chunks in '{COLLECTION_NAME}' at {DB_DIR}\n")

    question = "How much does it cost to add extra baggage?"
    print(f"Question: {question}\n")
    for rank, hit in enumerate(search(question), start=1):
        print(f"{rank}. [{hit['score']:.3f}] {hit['title']}")
        print(f"   {hit['text']}\n")


if __name__ == "__main__":
    main()
