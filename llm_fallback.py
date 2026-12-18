"""OpenAI fallback for questions the local RAG pipeline cannot answer.

Only questions that qa.decide() rejects ("Sorry") reach OpenAI; everything the
FAQ answers stays local and costs nothing. To keep token use low:
  - the prompt is short, and carries only the top CONTEXT_PASSAGES FAQ entries,
  - replies are capped at MAX_OUTPUT_TOKENS,
  - repeated questions are answered from an in-memory cache,
  - at most DAILY_LIMIT calls per day per server process (plus a per-session
    limit in streamlit_app.py), so a public link cannot run up a large bill.

Configuration (environment variables, a local .env file, or Streamlit secrets):
  OPENAI_API_KEY      required to enable the fallback; without it the app is RAG-only
  OPENAI_MODEL        default gpt-4o-mini
  OPENAI_DAILY_LIMIT  default 200
  RAG_ONLY=1          turn the fallback off even if a key is set

Questions sent here leave this computer and go to OpenAI.
"""

import datetime
import logging
import os
import re
import threading
from pathlib import Path

DEFAULT_MODEL = "gpt-4o-mini"
MAX_OUTPUT_TOKENS = 250
CONTEXT_PASSAGES = 3
CACHE_SIZE = 500
ENV_FILE = Path(__file__).parent / ".env"

SYSTEM_PROMPT = (
    "You are the customer-support assistant of SkyNova Airways, a fictional airline. "
    "Reference entries from the SkyNova FAQ are given below the question. "
    "If they answer the question, answer from them. "
    "If the question asks about a SkyNova policy, fee or rule that the entries do not cover, "
    "say you do not have that information and suggest contacting the SkyNova 24/7 contact centre; "
    "never invent SkyNova policies, prices or rules. "
    "For general questions not about SkyNova, give a brief, helpful answer. "
    "Reply in plain text, at most 120 words."
)

log = logging.getLogger("llm_fallback")
_lock = threading.Lock()
_cache: dict[str, str] = {}
_usage = {"day": None, "calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_hits": 0}


class FallbackUnavailable(Exception):
    """The fallback cannot be used: no key, turned off, limit reached or API error."""


def _read_env_file() -> dict[str, str]:
    """Minimal .env reader (KEY=VALUE lines) for local runs; values never logged."""
    if not ENV_FILE.exists():
        return {}
    values = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$", line)
        if m and not line.lstrip().startswith("#"):
            values[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return values


def setting(name: str, default: str | None = None) -> str | None:
    """Environment variable first, then the local .env file."""
    return os.environ.get(name) or _read_env_file().get(name) or default


def enabled(api_key: str | None = None) -> bool:
    if (setting("RAG_ONLY") or "").strip() in ("1", "true", "yes"):
        return False
    return bool(api_key or setting("OPENAI_API_KEY"))


def _cache_key(question: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", question.lower()))


def usage() -> dict:
    """Calls, tokens and cache hits so far today (this server process)."""
    with _lock:
        return dict(_usage)


def ask(question: str, context: list[dict], api_key: str | None = None) -> str:
    """Answer the question with OpenAI, using the top FAQ hits as reference.

    Raises FallbackUnavailable when the fallback is off, the daily limit is
    reached, or the API call fails.
    """
    api_key = api_key or setting("OPENAI_API_KEY")
    if not enabled(api_key):
        raise FallbackUnavailable("OpenAI fallback is not configured")

    key = _cache_key(question)
    today = datetime.date.today().isoformat()
    limit = int(setting("OPENAI_DAILY_LIMIT", "200"))
    with _lock:
        if key in _cache:
            _usage["cache_hits"] += 1
            return _cache[key]
        if _usage["day"] != today:
            _usage.update(day=today, calls=0, input_tokens=0, output_tokens=0, cache_hits=0)
        if _usage["calls"] >= limit:
            raise FallbackUnavailable(f"daily limit of {limit} OpenAI calls reached")
        _usage["calls"] += 1  # count before calling, so parallel requests cannot exceed the limit

    reference = "\n".join(
        f"- Q: {h['title']}\n  A: {h['text']}" for h in context[:CONTEXT_PASSAGES]
    ) or "(none)"
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, timeout=20, max_retries=1)
        response = client.chat.completions.create(
            model=setting("OPENAI_MODEL", DEFAULT_MODEL),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {question}\n\nFAQ entries:\n{reference}"},
            ],
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            temperature=0.2,
        )
        text = (response.choices[0].message.content or "").strip()
    except Exception as exc:  # network, auth, model or quota errors
        log.warning("OpenAI fallback failed: %s", type(exc).__name__)
        raise FallbackUnavailable(f"OpenAI request failed ({type(exc).__name__})") from exc
    if not text:
        raise FallbackUnavailable("OpenAI returned an empty answer")

    with _lock:
        if response.usage:
            _usage["input_tokens"] += response.usage.prompt_tokens or 0
            _usage["output_tokens"] += response.usage.completion_tokens or 0
        if len(_cache) >= CACHE_SIZE:
            _cache.pop(next(iter(_cache)))  # drop the oldest entry
        _cache[key] = text
    log.info("OpenAI fallback used: %s", usage())
    return text
