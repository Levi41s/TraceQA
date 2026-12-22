"""Ranking has no access to query labels, the API key, or the network by default."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

from neural import cross, encoder

STOP = set(
    "什么 怎么 如何 为什么 是否 可以 一个 哪些 一下 请问 的是 是什 为什 么是 有什 么意 意思 时候 进行 有哪 这个 哪个 怎么 怎样 为何 哪种 如果 可能".split()
)


def tokens(text, single=False):
    for word in re.findall(
        r"[a-z0-9]+|[\u3400-\u9fff]+", unicodedata.normalize("NFKC", text).lower()
    ):
        if word.isascii():
            yield word
        else:
            if single:
                yield from word
            for i in range(len(word) - 1):
                pair = word[i : i + 2]
                if pair not in STOP:
                    yield pair


def top(scores, limit):
    return sorted((i for i in scores if scores[i] > 0), key=lambda i: (-scores[i], i))[
        :limit
    ]


def fuse(rankings, k=20):
    result = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            result[i] += 1 / (k + rank)
    return result


class Index:
    def __init__(self, rows):
        self.rows = rows
        self.texts = [r["title"] + "\n" + r["body"] for r in rows]
        self.n = len(rows)
        self.post = defaultdict(list)
        self.lengths = []
        self.dense = None
        for i, text in enumerate(self.texts):
            terms = Counter(tokens(text, True))
            self.lengths.append(sum(v for t, v in terms.items() if self.lexical(t)))
            for t, count in terms.items():
                self.post[t].append((i, count))
        self.avg = max(1, sum(self.lengths) / max(1, self.n))
        self.idf = {
            t: math.log((self.n + 1) / (len(p) + 1)) + 1 for t, p in self.post.items()
        }
        norms = Counter()
        for t, postings in self.post.items():
            for i, tf in postings:
                norms[i] += self.weight(t, tf) ** 2
        self.norm = {i: math.sqrt(v) for i, v in norms.items()}

    @staticmethod
    def lexical(t):
        return len(t) > 1 or t.isascii()

    def weight(self, t, tf):
        return self.idf[t] * (1 + math.log(tf)) * (1 if self.lexical(t) else 0.45)

    def sparse(self, q):
        bm, cos = Counter(), Counter()
        qnorm = 0
        for t, freq in Counter(tokens(q, True)).items():
            p = self.post.get(t)
            if not p:
                continue
            w = self.weight(t, freq)
            qnorm += w * w
            idf = math.log((self.n + 1) / (len(p) + 0.5))
            for i, tf in p:
                cos[i] += w * self.weight(t, tf)
                if self.lexical(t):
                    bm[i] += (
                        idf
                        * tf
                        * 2.5
                        / (tf + 1.5 * (0.25 + 0.75 * self.lengths[i] / self.avg))
                    )
        for i in cos:
            cos[i] /= math.sqrt(qnorm) * self.norm[i]
        return bm, cos

    def semantic(self, q):
        import faiss

        model = encoder()
        if self.dense is None:
            vec = model.encode(
                self.texts,
                normalize_embeddings=True,
                batch_size=16,
                show_progress_bar=False,
            ).astype("float32")
            new_index = faiss.IndexFlatIP(vec.shape[1])
            new_index.add(vec)
            self.dense = new_index
        vec = model.encode(
            ["为这个句子生成表示以用于检索相关文章：" + q], normalize_embeddings=True
        ).astype("float32")
        scores, ids = self.dense.search(vec, min(30, self.n))
        return {int(i): float(s) for i, s in zip(ids[0], scores[0])}

    def search(self, q, mode="hybrid", k=5):
        if not self.n:
            return []
        bm, cos = self.sparse(q)
        dense = self.semantic(q) if mode in ("dense", "bge", "rerank") else {}
        if mode in ("bm25", "tfidf", "dense"):
            scores = {"bm25": bm, "tfidf": cos, "dense": dense}[mode]
        else:
            vector = dense if mode in ("bge", "rerank") else cos
            scores = fuse([top(bm, 30), top(vector, 30)])
        ids = top(scores, max(12, k))
        ranks = {i: j for j, i in enumerate(ids, 1)}
        if mode == "rerank" and ids:
            logits = cross().predict(
                [(q, self.texts[i]) for i in ids], batch_size=4, show_progress_bar=False
            )
            scores = {i: float(v) for i, v in zip(ids, logits)}
            ids.sort(key=lambda i: -scores[i])
        return [
            dict(
                self.rows[i],
                score=round(scores[i], 6),
                before=ranks[i] if mode == "rerank" else None,
                bm=round(bm[i], 4),
                cosine=round(cos[i], 5),
                dense=round(dense.get(i, 0), 5),
            )
            for i in ids[:k]
        ]


def supported(hit, query):
    # A conservative lexical gate for the demo, not a calibrated confidence.
    terms = set(tokens(query))
    common = terms.intersection(tokens(hit["title"] + " " + hit["body"]))
    enough = len(common) >= (2 if len(terms) >= 5 else 1)
    if hit.get("before") is not None:
        # Raw BGE cross-encoder logit, a heuristic relevance gate, not a probability.
        return hit["score"] >= 0.0
    return hit["dense"] >= 0.62 or (enough and hit["cosine"] >= 0.068)
