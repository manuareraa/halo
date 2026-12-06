"""Tiny local pass-through proxy that paces requests to an OpenAI-compatible API and retries HTTP 429.

Why: OpenRouter limits new accounts to 20 requests/min on some models, and the eval's own client gives up after a
couple of retries, so items were lost to transport errors, not to the model. The proxy only spaces requests
(PROXY_MIN_INTERVAL seconds apart, default 3.3) and retries 429/502/503 with backoff; the request body and the reply are
passed through unchanged. Env: PROXY_UPSTREAM (e.g. https://openrouter.ai/api/v1), PROXY_PORT (8788).
"""

import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ["PROXY_UPSTREAM"].rstrip("/")
PORT = int(os.environ.get("PROXY_PORT", "8788"))
MIN_INTERVAL = float(os.environ.get("PROXY_MIN_INTERVAL", "3.3"))
_lock = threading.Lock()
_next = [0.0]
stats = {"requests": 0, "retries": 0}


def _wait_turn():
    with _lock:
        now = time.monotonic()
        start = max(now, _next[0])
        _next[0] = start + MIN_INTERVAL
    time.sleep(max(0.0, start - time.monotonic()))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _forward(self, method: str):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))) if method == "POST" else None
        path = self.path[3:] if self.path.startswith("/v1") else self.path
        headers = {k: v for k, v in self.headers.items() if k.lower() in ("authorization", "content-type")}
        for attempt in range(12):
            _wait_turn()
            req = urllib.request.Request(UPSTREAM + path, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    code, data = r.status, r.read()
            except urllib.error.HTTPError as e:
                code, data = e.code, e.read()
            except Exception as e:  # noqa: BLE001 - network hiccup: retry
                code, data = 599, repr(e).encode()
            stats["requests"] += 1
            if code in (429, 502, 503, 599) and attempt < 11:
                stats["retries"] += 1
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            break
        self.send_response(code if code != 599 else 502)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")


if __name__ == "__main__":
    import json
    import signal
    import sys

    def _stop(*_):
        with open("/tmp/out/proxy_stats.json", "w") as f:
            json.dump(stats, f)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _stop)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
