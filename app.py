"""Local web page for asking questions about the airline Q&A data.

Uses only Python's built-in http.server. Binds to 127.0.0.1, so only this
computer can reach it. The page is fully self-contained (inline CSS, no
JavaScript, no external fonts, scripts or styles), and a Content-Security-Policy
header stops the browser from loading anything from elsewhere.

Questions the FAQ cannot answer are sent to OpenAI if OPENAI_API_KEY is set
(environment or .env); see llm_fallback.py. Set RAG_ONLY=1 to keep everything local.

Usage:
    python app.py   then open http://127.0.0.1:3000
"""

import html
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from qa import MARGIN, NOT_FOUND, THRESHOLD, TOP_K, answer_question  # noqa: F401 (re-exported)
from vector_store import build_store

HOST = "127.0.0.1"  # loopback only: not reachable from other computers
PORT = 3000
DATA_FILE = Path(__file__).parent / "Airline_QA_Dataset_for_LLM_Training.xlsx"
MAX_QUESTION_LEN = 500

REQUEST_TIMEOUT = 10  # seconds an idle connection may stay open before it is dropped
_search_lock = threading.Lock()  # one search at a time

CSP ="default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Airline Q&amp;A</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; margin: 0;
         background: #f5f6f8; color: #1d2330; }}
  main {{ max-width: 720px; margin: 40px auto; padding: 0 20px; }}
  h1 {{ font-size: 1.5rem; margin-bottom: 4px; }}
  .sub {{ color: #5b6475; margin-top: 0; }}
  form {{ display: flex; gap: 8px; margin: 24px 0; }}
  input[type=text] {{ flex: 1; padding: 10px 12px; font-size: 1rem; border: 1px solid #c4cad4;
                      border-radius: 6px; }}
  button {{ padding: 10px 20px; font-size: 1rem; border: 0; border-radius: 6px;
           background: #1f5fbf; color: #fff; cursor: pointer; }}
  button:hover {{ background: #184c99; }}
  .card {{ background: #fff; border: 1px solid #dde1e7; border-radius: 8px; padding: 16px 20px;
          margin-bottom: 16px; }}
  .answer {{ font-size: 1.05rem; line-height: 1.5; }}
  .answer h3 {{ font-size: 1.05rem; margin: 0 0 6px; }}
  .answer p {{ margin: 0; }}
  .choose {{ font-weight: 600; margin: 0 0 8px; }}
  .answer p.note {{ margin-top: 8px; color: #5b6475; font-size: 0.85rem; }}
  .none {{ color: #8a3b12; }}
  h2 {{ font-size: 1rem; margin: 0 0 12px; color: #5b6475; }}
  ol {{ margin: 0; padding-left: 20px; }}
  li {{ margin-bottom: 12px; line-height: 1.45; }}
  .title {{ font-weight: 600; }}
  .score {{ font-variant-numeric: tabular-nums; color: #5b6475; font-size: 0.9rem; }}
</style>
</head>
<body>
<main>
  <h1>Airline Q&amp;A</h1>
  <p class="sub">Ask a question about bookings, baggage, check-in and more.</p>
  <form method="get" action="/">
    <input type="text" name="q" value="{question}" placeholder="e.g. How much does extra baggage cost?"
           maxlength="{maxlen}" autofocus required>
    <button type="submit">Ask</button>
  </form>
  {results}
</main>
</body>
</html>
"""


def render_results(question: str) -> str:
    """Return the HTML for the answer(s) and top matches (all text escaped)."""
    if not question:
        return ""
    # The lock covers only the local search, so a slow OpenAI call does not block other requests.
    result = answer_question(question, lock=_search_lock)
    hits = result["matches"]

    def card(hit: dict) -> str:
        # The matched question is shown as a heading, so replies like "Yes. ..." keep their context.
        return (f'<div class="card answer"><h3>{html.escape(hit["title"])}</h3>'
                f'<p>{html.escape(hit["text"])}</p></div>')

    if result["status"] == "sorry":
        answer = f'<div class="card answer none">{html.escape(NOT_FOUND)}</div>'
    elif result["status"] == "llm":
        answer = ('<div class="card answer"><h3>AI answer</h3>'
                  f'<p>{html.escape(result["answers"][0]["text"])}</p>'
                  '<p class="note">Not found in the SkyNova FAQ, so this answer was written by OpenAI '
                  'and may be inaccurate.</p></div>')
    elif result["status"] == "choose":
        answer = '<p class="choose">Did you mean...</p>' + "".join(card(h) for h in result["answers"])
    else:
        answer = card(result["answers"][0])

    if not hits:
        return answer
    items = "".join(
        f'<li><span class="title">{html.escape(h["title"])}</span> '
        f'<span class="score">score {h["score"]:.3f}</span><br>{html.escape(h["text"])}</li>'
        for h in hits
    )
    return f'{answer}<div class="card"><h2>Top {len(hits)} matches</h2><ol>{items}</ol></div>'


class Handler(BaseHTTPRequestHandler):
    # Browsers open spare connections that may never send a request; without a
    # timeout such a connection would tie up its thread forever.
    timeout = REQUEST_TIMEOUT

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path != "/":
            self.send_error(404)
            return
        question = parse_qs(url.query).get("q", [""])[0].strip()[:MAX_QUESTION_LEN]
        try:
            results = render_results(question)
        except Exception as exc:  # show a message instead of dropping the connection
            self.log_error("search failed: %r", exc)
            results = '<div class="card none">Something went wrong while searching. See the server log.</div>'

        body = PAGE.format(
            question=html.escape(question), maxlen=MAX_QUESTION_LEN, results=results
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    if not DATA_FILE.exists():
        raise SystemExit(f"Data file not found: {DATA_FILE}")
    print(f"Rebuilding the store from {DATA_FILE.name} ...")
    count = build_store(DATA_FILE)
    print(f"Indexed {count} answers.")

    # A thread per connection, so one slow or idle browser connection cannot block the others.
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(f"Serving on http://{HOST}:{PORT}  (local only, Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
