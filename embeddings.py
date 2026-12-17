"""Local sentence embedder: the all-MiniLM-L6-v2 model in ONNX format.

Runs on this machine with onnxruntime and tokenizers (both already required by
chromadb); no torch. The model is loaded from models/all-MiniLM-L6-v2 in this
repository and its SHA-256 is checked, so nothing is ever downloaded.

The model matches by meaning, not by shared words: "movies" finds the
in-flight entertainment answer and "how to book ticket" finds the booking answer.

Usage:
    python embeddings.py   # embed the chunks, save embeddings.npy and chunks.json
"""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models" / "all-MiniLM-L6-v2"
MODEL_SHA256 = "4f148ba8ae9c2c7fbee4af2b132db8d06c6a6545b47fc83bbb98c3d22b8393e6"
MAX_TOKENS = 256   # the model's maximum input length; longer text is cut off
BATCH_SIZE = 32

# Edit freely: maps words a user might type to words used in the data.
# For questions only (is_query=True): the mapped words are appended to the
# question before embedding. Keys are whole lowercase words; values may hold
# several words. The model already understands most synonyms; these entries
# mainly raise the score of the right answer a little.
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
    "bike": "bicycle",
    "bikes": "bicycle",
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

_WORD = re.compile(r"[a-z0-9]+")


def expand_query(text: str) -> str:
    """Append the SYNONYMS targets of any words in the question."""
    extra = [SYNONYMS[w] for w in _WORD.findall(text.lower()) if w in SYNONYMS]
    return f"{text} {' '.join(extra)}" if extra else text


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class LocalEmbedder:
    """Turns text into L2-normalised 384-number vectors; dot product = cosine similarity."""

    def __init__(self, model_dir: Path = MODEL_DIR, verify: bool = True) -> None:
        model_path = model_dir / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        for p in (model_path, tokenizer_path):
            if not p.exists():
                raise FileNotFoundError(f"Model file missing: {p}")
        if verify and _sha256(model_path) != MODEL_SHA256:
            raise ValueError(f"{model_path} does not match the expected SHA-256; the file may be damaged.")

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.dim = int(self.session.get_outputs()[0].shape[-1])

    def embed_many(self, texts: list[str]) -> np.ndarray:
        """Embed several texts into a (len(texts), dim) float32 matrix."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        parts = []
        for start in range(0, len(texts), BATCH_SIZE):
            encodings = self.tokenizer.encode_batch(texts[start:start + BATCH_SIZE])
            ids = np.array([e.ids for e in encodings], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            type_ids = np.array([e.type_ids for e in encodings], dtype=np.int64)
            hidden = self.session.run(
                ["last_hidden_state"],
                {"input_ids": ids, "attention_mask": mask, "token_type_ids": type_ids},
            )[0]
            # Mean of the token vectors, ignoring padding, as the model was trained.
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
            parts.append(pooled.astype(np.float32))
        return np.vstack(parts)

    def embed(self, text: str, is_query: bool = False) -> np.ndarray:
        """Embed one text into a dim-length vector.

        Set is_query=True for user questions so SYNONYMS are applied.
        """
        return self.embed_many([expand_query(text) if is_query else text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> LocalEmbedder:
    """Load the model once per process and reuse it."""
    return LocalEmbedder()


def main() -> None:
    from chunking import chunk_sections, embedding_text

    chunks = chunk_sections()
    matrix = get_embedder().embed_many([embedding_text(c) for c in chunks])

    np.save(BASE_DIR / "embeddings.npy", matrix)
    (BASE_DIR / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Chunks embedded: {matrix.shape[0]}")
    print(f"Vector size: {matrix.shape[1]}")


if __name__ == "__main__":
    main()
