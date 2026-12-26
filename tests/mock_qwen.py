"""Loopback OpenAI fixture, only for tests and scripts/run_regression.py."""

import base64
import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import cv2
import numpy as np

from edge.qwen import Qwen


@contextmanager
def endpoint(respond):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions"
            assert body["model"] == "Qwen3.5-4B"
            assert "Authorization" not in self.headers
            assert not body["stream"]
            parts = body["messages"][0]["content"]
            pictures = [
                cv2.imdecode(
                    np.frombuffer(base64.b64decode(p["image_url"]["url"].split(",")[1]), np.uint8), 1
                )
                for p in parts[:-1]
            ]
            result = respond(body["chat_template_kwargs"]["enable_thinking"], parts[-1]["text"], pictures)
            reply = {
                "choices": [
                    {"message": {"content": json.dumps(result, ensure_ascii=False)}, "finish_reason": "stop"}
                ]
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield Qwen(server.server_port)
        finally:
            server.shutdown()
            worker.join()
