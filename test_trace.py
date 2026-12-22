import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pymupdf

from app import server
from engine import answer, valid_citations
from library_db import Library, parse, split_text
from retrieval import Index, fuse


class TestQA(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "test.db"
        self.lib = Library(self.path)

    def test_seed(self):
        self.assertEqual(len(self.lib.index().rows), 40)
        self.assertEqual(len(Library(self.path).index().rows), 40)

    def test_deadlock(self):
        for m in ("bm25", "tfidf", "hybrid"):
            x = answer(
                self.lib,
                "多个进程互相占用对方需要的资源，导致所有进程都无法继续执行，这是什么现象？",
                m,
            )
            self.assertIn("死锁", x["answer"])
            self.assertEqual(x["status"], "excerpt")

    def test_empty(self):
        self.assertEqual(Index([]).search("hi"), [])
        self.assertEqual(answer(self.lib, "🪐")["status"], "abstain")

    def test_no_cloud(self):
        def forbidden(*args):
            raise AssertionError()

        r = answer(self.lib, "土星光环", online=True, key="dummy", generate=forbidden)
        self.assertEqual(r["status"], "abstain")
        self.assertFalse(r["warning"])

    def test_refs(self):
        self.assertFalse(valid_citations("a [1][9]", 2))
        self.assertFalse(valid_citations("a", 2))
        self.assertFalse(valid_citations("[0]", 1))
        self.assertTrue(valid_citations("a [1][2]", 2))

    def test_llm(self):
        with patch("openai.OpenAI") as fake:
            create = fake.return_value.__enter__.return_value.chat.completions.create
            create.return_value = Obj(
                choices=[Obj(message=Obj(content="四个必要条件。[1]"))]
            )
            r = answer(self.lib, "死锁", online=True, key="dummy")
            self.assertEqual(r["status"], "generated")
            self.assertIn("循环等待", create.call_args.kwargs["messages"][1]["content"])
            self.assertNotIn("dummy", json.dumps(self.lib.state()))

    def test_invalid_generation(self):
        for s, expected in [
            ("[7]", "excerpt"),
            ("bad", "excerpt"),
            ("INSUFFICIENT", "abstain"),
        ]:
            r = answer(self.lib, "死锁", online=True, key="dummy", generate=lambda *args: s)
            self.assertEqual(r["status"], expected)

    def test_api_failure(self):
        def error(*args):
            raise ConnectionError("secret")

        r = answer(self.lib, "TLB", online=True, key="dummy", generate=error)
        self.assertTrue(r["warning"])
        self.assertNotIn("secret", str(r))
        self.assertEqual(r["status"], "excerpt")

    def test_pdf_pages(self):
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.new_page().insert_text((100, 100), "TraceQA example")
            row = parse("x.pdf", pdf.tobytes())[0]
            self.assertEqual(row["page"], 2)
            self.assertIn("example", row["body"])

    def test_markdown(self):
        rows = parse("x.md", "# 原理\n## 总线\n异步通信\n## CPU\n时钟".encode())
        self.assertEqual([r["title"] for r in rows], ["总线", "CPU"])

    def test_bad_input(self):
        for name, data in [
            ("a.pdf", b"oops"),
            ("a.md", b""),
            ("a.js", b"x"),
            ("x.txt", b"\xff"),
        ]:
            with self.assertRaises(ValueError):
                parse(name, data)

    def test_overlap(self):
        self.assertEqual(list(split_text("abcdefgh", 5, 2)), ["abcde", "defgh"])
        with self.assertRaises(ValueError):
            list(split_text("abcd", 2, 2))

    def test_delete_and_scope(self):
        self.lib.add("X.txt", b"capsule project")
        key = self.lib.state()["docs"][0]["id"]
        self.assertEqual(len(self.lib.index(key).rows), 1)
        with self.assertRaises(ValueError):
            self.lib.add("Y.txt", b"capsule project")
        self.assertIn("capsule", answer(self.lib, "capsule", scope=key)["answer"])
        self.lib.remove(key)
        self.assertEqual(self.lib.state()["history"], [])
        self.assertEqual(len(self.lib.index().rows), 40)

    def test_rrf(self):
        scores = fuse([[0, 1], [1, 2]])
        self.assertGreater(scores[1], scores[0])

    def test_history_limit(self):
        for i in range(35):
            self.lib.save({"hits": [], "q": str(i)})
        self.assertEqual(len(self.lib.state()["history"]), 30)
        self.lib.clear()
        self.assertFalse(self.lib.state()["history"])

    def test_http(self):
        s = server(self.path, key="invisible")
        t = threading.Thread(target=s.serve_forever, daemon=True)
        t.start()
        url = "http://127.0.0.1:%d/" % s.server_port

        def fetch(path, data=None, **kwargs):
            with urlopen(Request(url + path, data, headers=kwargs), timeout=4) as f:
                return f.read()

        try:
            self.assertNotIn(b"invisible", fetch("api/state"))
            for path in (
                "",
                "ui.css",
                "ui.js",
                "logo.svg",
                "api/metrics",
                "api/metrics?set=short",
                "api/csv",
            ):
                self.assertTrue(fetch(path))
            for path in (".env", "../engine.py", "data/library.sqlite3"):
                with self.assertRaises(HTTPError):
                    fetch(path)
            with self.assertRaises(HTTPError):
                fetch("api/clear", b"{}")
            headers = {"X-TraceQA": "1"}
            with self.assertRaises(HTTPError):
                fetch("api/clear", b"{}", Origin="https://invalid.test", **headers)
            fetch(
                "api/upload",
                b"gravity acceleration",
                **headers,
                **{"X-Filename": quote("力学.txt")},
            )
            r = json.loads(fetch("api/ask", b'{"q":"gravity"}', **headers))
            self.assertIn("acceleration", r["answer"])
            fetch(
                "api/remove",
                json.dumps({"id": r["hits"][0]["doc"]}).encode(),
                **headers,
            )
            self.assertEqual(len(json.loads(fetch("api/state"))["docs"]), 4)
        finally:
            s.shutdown()
            s.server_close()
            t.join()


if __name__ == "__main__":
    unittest.main()
