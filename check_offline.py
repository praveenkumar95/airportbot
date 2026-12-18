"""Check that the whole pipeline runs with no network access.

Replaces socket.socket.connect (and connect_ex) with versions that refuse any
address other than 127.0.0.1, BEFORE any project or library module is imported,
then runs load -> chunk -> embed -> store -> search. Prints "OFFLINE OK" only if
every step works and nothing tried to reach the network.

Limit: this blocks Python sockets only. Code inside compiled extensions that
opens its own sockets (for example ChromaDB's Rust core) is not covered; for a
full guarantee, also run it with the network adapter turned off.

Usage:
    python check_offline.py
"""

import socket
import sys

ALLOWED_HOST = "127.0.0.1"
blocked_attempts: list[str] = []

_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


class NetworkBlockedError(OSError):
    pass


def _check(address) -> None:
    host = address[0] if isinstance(address, tuple) else address
    if host != ALLOWED_HOST:
        blocked_attempts.append(repr(address))
        raise NetworkBlockedError(f"Network access blocked: tried to connect to {address!r}")


def _guarded_connect(self, address):
    _check(address)
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    _check(address)
    return _real_connect_ex(self, address)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex

# This check covers the local pipeline only; the optional OpenAI fallback
# (llm_fallback.py) is the one part that needs the network, so it is turned off.
import os  # noqa: E402

os.environ["RAG_ONLY"] = "1"

# Imports come after the patch so nothing can open a connection while loading.
from embeddings import get_embedder  # noqa: E402
from load_airline_qa import load_qa_data  # noqa: E402
from qa import answer_question  # noqa: E402
from vector_store import build_store, index_entries, load_answers  # noqa: E402

TEST_QUESTION = "How much does it cost to add extra baggage?"
OFF_TOPIC_QUESTION = "What is the capital of Australia?"


def step(name: str, func):
    """Run one pipeline step, printing its result; stop with a FAIL on any error."""
    try:
        result = func()
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        print("\nOFFLINE CHECK FAILED")
        sys.exit(1)
    return result


def main() -> None:
    # 0. Prove the block works: an outside connection must be refused.
    try:
        socket.create_connection(("93.184.216.34", 80), timeout=2)
        print("[FAIL] block self-test: an outside connection was not blocked")
        sys.exit(1)
    except NetworkBlockedError:
        print("[ OK ] block self-test: outside connections are refused")
        blocked_attempts.clear()

    df = step("load", load_qa_data)
    print(f"[ OK ] load: {len(df)} Q&A rows")

    entries = step("index", lambda: index_entries(load_answers()))
    print(f"[ OK ] index: {len(entries)} entries (questions, paraphrases, question+answer)")

    matrix = step("embed", lambda: get_embedder().embed_many([e["text"] for e in entries]))
    print(f"[ OK ] embed: {matrix.shape[0]} vectors of size {matrix.shape[1]} (local all-MiniLM-L6-v2 model)")

    stored = step("store", build_store)
    print(f"[ OK ] store: {stored} answers written to ChromaDB")

    result = step("search + rerank", lambda: answer_question(TEST_QUESTION))
    if not result["answers"]:
        print(f"[FAIL] search + rerank: no answer for {TEST_QUESTION!r}")
        sys.exit(1)
    top = result["matches"][0]
    print(f"[ OK ] search + rerank: top match {top['section_id']} (similarity {top['score']:.3f}, "
          f"reranker {top['relevance']:.2f}) for {TEST_QUESTION!r}")

    off = step("off-topic", lambda: answer_question(OFF_TOPIC_QUESTION))
    if off["status"] != "sorry":
        print(f"[FAIL] off-topic: expected 'sorry' for {OFF_TOPIC_QUESTION!r}, got {off['status']!r}")
        sys.exit(1)
    print(f"[ OK ] off-topic: 'sorry' for {OFF_TOPIC_QUESTION!r} (OpenAI fallback off, no network used)")

    # A library may catch a refused connection and carry on silently; treat that as a failure too.
    if blocked_attempts:
        print("\n[FAIL] the pipeline tried to reach the network (blocked):")
        for a in blocked_attempts:
            print(f"   {a}")
        print("\nOFFLINE CHECK FAILED")
        sys.exit(1)

    print("\nOFFLINE OK")


if __name__ == "__main__":
    main()
