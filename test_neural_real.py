"""Exercise the actual checkpoints without making paid calls."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from engine import answer
from library_db import Library
from neural import cross, encoder


@unittest.skipUnless(os.getenv("TRACEQA_REAL_TESTS") == "1", "use start_neural.py --test")
class RealModels(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.lib = Library(Path(d.name) / "qa.db")

    def test_dimensions_and_exact_search(self):
        index = self.lib.index()
        vec = encoder().encode(index.texts)
        self.assertEqual(vec.shape, (40, 512))
        self.assertTrue(np.allclose(np.linalg.norm(vec, axis=1), 1, atol=1e-5))
        q = "什么是死锁？"
        qvec = encoder().encode(["为这个句子生成表示以用于检索相关文章：" + q])
        dots = vec @ qvec[0]
        actual = index.semantic(q)
        self.assertEqual(len(actual), 30)
        self.assertEqual(max(actual, key=actual.get), int(dots.argmax()))
        for i, score in actual.items():
            self.assertAlmostEqual(score, float(dots[i]), places=4)

    def test_joint_score(self):
        values = cross().predict(
            [("死锁", "进程相互等待资源产生死锁"), ("死锁", "香蕉和苹果")]
        )
        self.assertEqual(values.shape, (2,))
        self.assertGreater(values[0], values[1])

    def test_reranked_question(self):
        q = "多个进程互相占用对方需要的资源，导致所有进程都无法继续执行，这是什么现象？"
        r = answer(self.lib, q, mode="rerank")
        self.assertEqual(r["status"], "excerpt")
        self.assertIn("死锁", r["hits"][0]["title"])
        self.assertTrue(1 <= r["hits"][0]["before"] <= 12)
        self.assertEqual(r["calls"], 0)

    def test_scoped_reindex(self):
        before = self.lib.index()
        self.lib.add("fixture.txt", "新的资料".encode("utf8"))
        after = self.lib.index()
        self.assertIsNot(after, before)
        after.search("资料", "dense")
        self.assertEqual(after.dense.ntotal, 41)
        key = self.lib.state()["docs"][0]["id"]
        self.assertEqual(len(self.lib.index(key).search("资料", "rerank")), 1)
        self.lib.remove(key)
        self.assertEqual(len(self.lib.index().rows), 40)
