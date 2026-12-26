"""A thinking model must be told not to think, or it returns empty content.

Gaps / not covered: the stub reproduces the empty reply measured from gemma4:e4b-it-q8_0 on
2026-12-22; it does not run a real model.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neural_controller.rlm_distiller import _ollama_chat_json  # noqa: E402


class _ThinkingModel(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = '{"title": "t"}' if body.get("think") is False else ""
        reply = json.dumps({"message": {"content": content}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args: object) -> None:
        pass


def test_thinking_model_returns_content() -> None:
    server = HTTPServer(("127.0.0.1", 0), _ThinkingModel)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        assert json.loads(_ollama_chat_json(url, "gemma4:e4b-it-q8_0", "hi")) == {
            "title": "t"
        }
    finally:
        server.shutdown()
        server.server_close()
