"""Cross-encoder reranker: ms-marco-MiniLM-L-6-v2 in ONNX format.

Reads the user question and a candidate (stored question + answer) together and
scores how well the candidate answers it. Slower than the embedding search, so
it only rescores the few candidates that search already found.

Runs with onnxruntime and tokenizers, like the embedder; no torch. The model is
loaded from models/ms-marco-MiniLM-L-6-v2 in this repository and its SHA-256 is
checked, so nothing is ever downloaded.

Scores are raw logits: higher is better, roughly -11 (unrelated) to +11 (exact).
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from embeddings import _sha256

MODEL_DIR = Path(__file__).parent / "models" / "ms-marco-MiniLM-L-6-v2"
MODEL_SHA256 = "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a"
MAX_TOKENS = 512


class Reranker:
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

    def score(self, query: str, documents: list[str]) -> np.ndarray:
        """Relevance logit of each document for the query (higher = more relevant)."""
        if not documents:
            return np.zeros(0, dtype=np.float32)
        encodings = self.tokenizer.encode_batch([(query, d) for d in documents])
        feed = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        return self.session.run(["logits"], feed)[0][:, 0]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    """Load the model once per process and reuse it."""
    return Reranker()
