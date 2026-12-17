"""Local TF-IDF embedder using only numpy and the standard library.

Usage:
    python embeddings.py   # fit on the chunks, save embedder.json, embeddings.npy, chunks.json
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

# Edit freely: maps words a user might type to words used in the data.
# Applied to questions (is_query=True): the mapped word is added alongside the original.
# Keys are matched against the raw lowercase word (before stemming), so list plurals separately.
# A value can hold several words separated by spaces.
SYNONYMS: dict[str, str] = {
    # general
    "close": "hours",
    "shut": "hours",
    "withdraw": "withdrawal",  # banking example: no matching words in the airline data
    "salary": "income",        # banking example: no matching words in the airline data
    "fee": "charge",
    "phone": "contact centre call",
    "helpline": "contact centre call",
    "hotline": "contact centre call",
    # internet
    "wifi": "wi fi",
    "internet": "wi fi",
    # baggage
    "luggage": "baggage",
    "suitcase": "bag baggage",
    "suitcases": "bag baggage",
    "carry": "cabin",
    "hand": "cabin",
    "weight": "weigh kg",
    "kilo": "kg",
    "kilos": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "lost": "report track",
    "missing": "report track",
    # flights and changes
    "plane": "aircraft flight",
    "airplane": "aircraft flight",
    "late": "delay",
    "layover": "connection transfer",
    "connecting": "connection transfer",
    "reschedule": "change rebook",
    "postpone": "change rebook",
    "reimburse": "refund",
    "reimbursement": "refund",
    "paid": "pay",
    "checkin": "check",
    # passengers and assistance
    "wheelchair": "assistance",
    "disabled": "assistance",
    "disability": "assistance",
    "special": "assistance",
    "kid": "child",
    "kids": "child",
    "toddler": "infant",
    "animal": "pet",
    "animals": "pet",
    # onboard and loyalty
    "eat": "meal food",
    "window": "seat",
    "aisle": "seat",
    "points": "miles",
    "flyer": "loyalty miles",
}

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves
""".split())

OUT_DIR = Path(__file__).parent
_NON_WORD = re.compile(r"[^a-z0-9\s]")


def stem(word: str) -> str:
    """Simple suffix stemmer for ing, ed, es, al, ly and s.

    A suffix is removed only if at least 3 characters remain. "es" is removed
    only after s, x, z, ch or sh (boxes -> box); otherwise only the "s" goes
    (changes -> change). A doubled final consonant left by ing/ed on a longer
    word is reduced (cancelled -> cancel, but called -> call), and a final "e" is dropped so that forms such as
    change / changed / changing all become "chang".
    """
    for suffix in ("ing", "ed", "es", "al", "ly", "s"):
        if not word.endswith(suffix) or len(word) - len(suffix) < 3:
            continue
        base = word[: -len(suffix)]
        if suffix == "es" and not base.endswith(("s", "x", "z", "ch", "sh")):
            continue
        if suffix == "s" and word.endswith("ss"):
            continue
        if suffix in ("ing", "ed") and len(base) > 4 and base[-1] == base[-2] and base[-1] not in "aeious":
            base = base[:-1]
        word = base
        break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def tokenize(text: str, apply_synonyms: bool = False) -> list[str]:
    """Lowercase, strip punctuation, optionally map synonyms, drop stopwords, stem."""
    words = _NON_WORD.sub(" ", text.lower()).split()
    if apply_synonyms:
        # Keep the original word and add its mapped data word(s), so a mapping
        # never removes a word that also appears in the data.
        words = [w for word in words for w in [word, *SYNONYMS.get(word, "").lower().split()]]
    return [stem(w) for w in words if w not in STOPWORDS]


class LocalEmbedder:
    """TF-IDF embedder: sublinear TF (1 + log tf), smoothed IDF, L2-normalised."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)

    @property
    def dim(self) -> int:
        return len(self.vocab)

    def fit(self, chunks: list[str]) -> "LocalEmbedder":
        """Build the vocabulary and IDF weights from the chunk texts."""
        docs = [set(tokenize(text)) for text in chunks]
        df = Counter(term for doc in docs for term in doc)
        n = len(docs)
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        self.idf = np.array(
            [math.log((1 + n) / (1 + df[t])) + 1 for t in self.vocab], dtype=np.float32
        )
        return self

    def embed(self, text: str, is_query: bool = False) -> np.ndarray:
        """Return an L2-normalised TF-IDF vector; dot product == cosine similarity.

        Set is_query=True for user questions so SYNONYMS are applied.
        Words not in the vocabulary are ignored; text with no known words gives a zero vector.
        """
        if not self.vocab:
            raise RuntimeError("Embedder is not fitted: call fit() or load() first.")
        vec = np.zeros(self.dim, dtype=np.float32)
        for term, tf in Counter(tokenize(text, apply_synonyms=is_query)).items():
            idx = self.vocab.get(term)
            if idx is not None:
                vec[idx] = (1 + math.log(tf)) * self.idf[idx]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed_many(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Embed several texts into a (len(texts), dim) matrix."""
        return np.vstack([self.embed(t, is_query) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def save(self, path: str | Path) -> None:
        """Store the vocabulary and IDF weights as JSON."""
        data = {"vocab": self.vocab, "idf": [float(x) for x in self.idf]}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LocalEmbedder":
        """Load an embedder saved with save()."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        emb = cls()
        emb.vocab = {term: int(i) for term, i in data["vocab"].items()}
        emb.idf = np.array(data["idf"], dtype=np.float32)
        return emb


def main() -> None:
    from chunking import chunk_sections, embedding_text

    chunks = chunk_sections()
    texts = [embedding_text(c) for c in chunks]

    embedder = LocalEmbedder().fit(texts)
    matrix = embedder.embed_many(texts)

    embedder.save(OUT_DIR / "embedder.json")
    np.save(OUT_DIR / "embeddings.npy", matrix)
    (OUT_DIR / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Chunks embedded: {matrix.shape[0]}")
    print(f"Vector size: {embedder.dim}")


if __name__ == "__main__":
    main()
