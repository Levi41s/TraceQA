"""Validate ranking plumbing independently of downloaded weights and FAISS binaries."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from retrieval import Index


class TestOptional(unittest.TestCase):
    def test_semantic_fusion_and_reranking(self):
        class FakeEncoder:
            def encode(self, texts, **kwargs):
                vectors = [[1, 0], [0, 1]] if len(texts) == 2 else [[0, 1]]
                return np.array(vectors, dtype=np.float32)

        class FakeIP:
            def __init__(self, dim):
                self.dim = dim

            def add(self, data):
                self.data = data

            def search(self, q, k):
                scores = q @ self.data.T
                ids = np.argsort(-scores)[:, :k]
                return np.take_along_axis(scores, ids, axis=1), ids

        def predict(pairs, **kwargs):
            return [-1 if "alpha" in text else 2 for _, text in pairs]

        index = Index([dict(title="A", body="alpha"), dict(title="B", body="beta")])
        with (
            patch.dict("sys.modules", {"faiss": SimpleNamespace(IndexFlatIP=FakeIP)}),
            patch("retrieval.encoder", return_value=FakeEncoder()),
            patch("retrieval.cross", return_value=SimpleNamespace(predict=predict)),
        ):
            self.assertEqual(index.search("alpha", "dense")[0]["title"], "B")
            self.assertEqual(index.search("alpha", "bge")[0]["title"], "A")
            result = index.search("alpha", "rerank")
            self.assertEqual([r["title"] for r in result], ["B", "A"])
            self.assertEqual(result[0]["dense"], 1)
