"""Presentation UI for assignment 1: every prediction, then its result and plots.

    uv run python ui/server.py            # http://127.0.0.1:8765
    uv run python ui/server.py --port 9000

Content comes from ui/experiments.json. Notes typed in the page are saved to
ui/notes.json on every change. Plots are served from ui/plots/ (made by ui/make_plots.py), then experiments/summary/plots/.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
PLOT_DIRS = (UI_DIR / "plots", UI_DIR.parent / "experiments" / "summary" / "plots")
EXPERIMENTS = UI_DIR / "experiments.json"
NOTES = UI_DIR / "notes.json"
MAX_BODY = 5 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, (UI_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/experiments":
            self._send(200, EXPERIMENTS.read_bytes(), "application/json; charset=utf-8")
        elif path == "/api/notes":
            body = NOTES.read_bytes() if NOTES.exists() else b"{}"
            self._send(200, body, "application/json; charset=utf-8")
        elif path.startswith("/plots/"):
            name = Path(path[len("/plots/"):]).name  # no directory traversal
            file = next((d / name for d in PLOT_DIRS if (d / name).is_file()), None)
            if name.endswith(".png") and file is not None:
                self._send(200, file.read_bytes(), "image/png")
            else:
                self._send(404, b"not found", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")

    def do_PUT(self) -> None:
        if self.path != "/api/notes":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY:
            self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, b"too large", "text/plain")
            return
        try:
            notes = json.loads(self.rfile.read(length))
            assert isinstance(notes, dict)
        except (ValueError, AssertionError):
            self._send(400, b"expected a JSON object", "text/plain")
            return
        fd, tmp = tempfile.mkstemp(dir=UI_DIR, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(notes, f, ensure_ascii=False, indent=1)
        os.replace(tmp, NOTES)  # atomic: a crash never leaves half a file
        self._send(200, b"{}", "application/json")

    def log_message(self, fmt, *args) -> None:
        if not self.path.startswith(("/api/notes", "/plots/")):
            super().log_message(fmt, *args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving on http://{args.host}:{args.port}  (notes -> {NOTES})")
    server.serve_forever()


if __name__ == "__main__":
    main()
