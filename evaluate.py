"""Rebuild a fixed, synthetic benchmark, independent of the user's SQLite library."""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from library_db import ROOT, parse, samples
from retrieval import Index, supported

BASE = ["bm25", "tfidf", "hybrid"]
EXTRA = ["dense", "bge", "rerank"]


def run(neural=False, directory=None, size=420, overlap=64):
    out = Path(directory or ROOT / "results")
    out.mkdir(exist_ok=True, parents=True)
    rows = [row for name, raw in samples() for row in parse(name, raw, size, overlap)]
    index = Index(rows)
    questions = list(
        csv.reader(
            (ROOT / "questions.tsv").read_text(encoding="utf8").splitlines(),
            delimiter="\t",
        )
    )
    assert all(g == "-" or any(r["title"] == g for r in rows) for _, g, _ in questions)
    summary = {"chunks": len(rows), "size": size, "overlap": overlap, "methods": []}
    if neural:
        from neural import runtime

        summary["runtime"] = runtime()
    detail = []
    for mode in BASE + (EXTRA if neural else []):
        index.search("测试", mode)
        data = []
        for group, gold, q in questions:
            start = time.perf_counter_ns()
            hits = index.search(q, mode)
            ms = (time.perf_counter_ns() - start) / 1e6
            pos = next((i for i, h in enumerate(hits, 1) if h["title"] == gold), 0)
            data.append(
                dict(
                    method=mode,
                    group=group,
                    query=q,
                    gold=gold,
                    rank=pos,
                    accepted=bool(hits and supported(hits[0], q)),
                    ms=round(ms, 4),
                    top_score=hits[0]["score"] if hits else None,
                    top_before=hits[0]["before"] if hits else None,
                    retrieved=" | ".join(h["title"] for h in hits),
                )
            )
        detail.extend(data)
        valid = [r for r in data if r["group"] != "outside"]
        outside = [r for r in data if r["group"] == "outside"]
        avg = statistics.mean

        def recall(k, group=None):
            return avg(
                int(0 < r["rank"] <= k) for r in valid if not group or r["group"] == group
            )

        metrics = dict(
            mode=mode,
            n=len(valid),
            outside=len(outside),
            r1=recall(1),
            r3=recall(3),
            r5=recall(5),
            mrr=avg(1 / r["rank"] if r["rank"] else 0 for r in valid),
            direct=recall(1, "direct"),
            paraphrase=recall(1, "paraphrase"),
            reject=sum(not r["accepted"] for r in outside),
            missed=sum(not r["accepted"] for r in valid),
            median=statistics.median(r["ms"] for r in data),
        )
        print(metrics, flush=True)
        summary["methods"].append(metrics)
    with (out / "details.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=detail[0])
        writer.writeheader()
        writer.writerows(detail)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--neural", action="store_true")
    p.add_argument("--size", type=int, default=420)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    run(
        a.neural,
        a.out or (ROOT / "results/neural" if a.neural else None),
        a.size,
        a.overlap,
    )
