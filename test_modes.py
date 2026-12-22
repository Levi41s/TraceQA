"""Exercise actual demo queries and inspect the HTTP payload for ungrounded calls."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

try:
    import httpx2
except ImportError:
    import httpx as httpx2
from openai import OpenAI

from app import server
from engine import answer
from library_db import Library
from test_integration import Fixture, ThreadingHTTPServer

CACHE = "Cache的全相联映射是什么"
IO = "IO系统如何划分"


class ModeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "notes.sqlite3"
        self.lib = Library(self.path)

    def ask(self, q, strategy, *responses):
        self.provider = Mock(side_effect=responses)
        return answer(
            self.lib, q, online=True, key="fake", generate=self.provider, strategy=strategy
        )

    def test_strict(self):
        self.assertEqual(self.ask(IO, "strict")["reason"], "weak")
        self.provider.assert_not_called()
        result = self.ask(CACHE, "strict", "INSUFFICIENT")
        self.assertEqual((result["status"], result["calls"]), ("abstain", 1))

    def test_smart_low_score(self):
        r = self.ask(IO, "smart", "模型回答")
        self.provider.assert_called_once_with("fake", IO, [])
        self.assertEqual((r["reason"], r["status"], r["hits"]), ("weak", "model", []))

    def test_smart_model_rejects(self):
        r = self.ask(CACHE, "smart", "INSUFFICIENT", "全相联映射允许放入任意行")
        self.assertEqual(
            (r["calls"], r["status"], r["reason"]), (2, "model", "insufficient")
        )
        self.assertTrue(self.provider.call_args_list[0].args[2])
        self.provider.assert_called_with("fake", CACHE, [])
        saved = self.lib.state()["history"][0]
        self.assertEqual(saved["strategy"], "smart")
        self.assertEqual(saved["hits"], [])

    def test_smart_good_source(self):
        result = self.ask("死锁", "smart", "循环等待 [1]")
        self.assertEqual(result["calls"], 1)
        self.assertEqual(result["status"], "generated")
        self.assertTrue(result["hits"])

    def test_smart_invalid_reference(self):
        r = self.ask(CACHE, "smart", "错误引用 [99]", "无资料回答")
        self.assertEqual(r["reason"], "invalid")
        self.assertFalse(r["hits"])
        self.assertEqual(r["status"], "model")

    def test_direct_never_searches(self):
        with patch.object(self.lib, "index", side_effect=AssertionError):
            r = self.ask(CACHE, "direct", "纯模型回答")
        self.provider.assert_called_once_with("fake", CACHE, [])
        self.assertEqual((r["ms"], r["hits"], r["status"]), (0, [], "model"))

    def test_error_no_leaks_or_retries(self):
        for mode, prompt, status in [
            ("direct", IO, "error"),
            ("smart", IO, "error"),
            ("smart", CACHE, "excerpt"),
        ]:
            r = self.ask(prompt, mode, ConnectionError("private token"))
            self.assertEqual(r["status"], status)
            self.assertNotIn("private token", str(r))
            self.assertEqual(self.provider.call_count, 1)

    def test_opt_in(self):
        for mode in ("direct", "smart", "unknown"):
            with self.assertRaises(ValueError):
                answer(self.lib, IO, online=False, key="dummy", strategy=mode)
        with self.assertRaises(ValueError):
            answer(self.lib, IO, online=True, strategy="direct")

    def test_empty_library(self):
        for d in self.lib.state()["docs"]:
            self.lib.remove(d["id"])
        r = self.ask(CACHE, "smart", "一个答案")
        self.assertEqual(r["reason"], "empty")
        self.provider.assert_called_once_with("fake", CACHE, [])

    def test_direct_http_payload(self):
        fixture = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
        api = server(self.path, key="fake")

        def loopback(**kwargs):
            kwargs["base_url"] = f"http://127.0.0.1:{fixture.server_port}"
            return OpenAI(http_client=httpx2.Client(trust_env=False), **kwargs)

        for s in (fixture, api):
            threading.Thread(target=s.serve_forever, daemon=True).start()
            self.addCleanup(s.server_close)
            self.addCleanup(s.shutdown)
        with patch("openai.OpenAI", side_effect=loopback):
            for strategy in ["smart", "direct"]:
                req = Request(
                    f"http://127.0.0.1:{api.server_port}/api/ask",
                    json.dumps({"q": IO, "online": True, "strategy": strategy}).encode(),
                    headers={"X-TraceQA": "1", "Content-Type": "application/json"},
                )
                with urlopen(req, timeout=10) as response:
                    reply = json.load(response)
                self.assertEqual(reply["status"], "model")
                self.assertEqual(reply["strategy"], strategy)
                messages = fixture.record[1]["messages"]
                self.assertEqual(len(messages), 2)
                self.assertEqual(messages[1], {"role": "user", "content": IO})
                self.assertNotIn("sources", str(messages))
