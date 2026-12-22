"""Exercise the installed SDK and the web API over loopback without calling a vendor."""

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from openai import OpenAI

from app import server


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.server.record = (
            self.path,
            json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
        )
        result = {
            "id": "demo",
            "created": 1,
            "model": "deepseek-flash",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "快表没有命中时，页面仍可能在内存中。[1]",
                    },
                }
            ],
        }
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestIntegration(unittest.TestCase):
    def test_web_to_sdk_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
            api = server(Path(directory) / "demo.db", key="local-placeholder")
            for s in (fixture, api):
                threading.Thread(target=s.serve_forever, daemon=True).start()

            def local(**kwargs):
                kwargs["base_url"] = f"http://127.0.0.1:{fixture.server_port}"
                try:
                    import httpx2
                except ImportError:
                    import httpx as httpx2

                return OpenAI(http_client=httpx2.Client(trust_env=False), **kwargs)

            try:
                with patch("openai.OpenAI", side_effect=local):
                    req = Request(
                        f"http://127.0.0.1:{api.server_port}/api/ask",
                        json.dumps(
                            {"q": "TLB 未命中一定缺页吗？", "online": True, "k": 3}
                        ).encode(),
                        headers={"X-TraceQA": "1", "Content-Type": "application/json"},
                    )
                    with urlopen(req, timeout=10) as res:
                        reply = json.load(res)
                self.assertEqual(reply["status"], "generated")
                self.assertIn("[1]", reply["answer"])
                path, body = fixture.record
                self.assertEqual(path, "/chat/completions")
                self.assertEqual(body["model"], "deepseek-flash")
                content = json.loads(body["messages"][1]["content"])
                self.assertEqual(len(content["sources"]), 3)
                self.assertIn("TLB", content["sources"][0]["passage"])
            finally:
                for s in (fixture, api):
                    s.shutdown()
                    s.server_close()
