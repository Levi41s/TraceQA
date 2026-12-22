"""Run the neural extension in the active environment with verified weights."""
import os
import runpy
import sys
from pathlib import Path

from weights import fetch

ROOT = Path(__file__).resolve().parent


def configure():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    fetch()


def main():
    os.chdir(ROOT)
    print("TraceQA | Preparing BGE + FAISS + reranker ...", flush=True)
    configure()
    if "--evaluate" in sys.argv:
        from evaluate import run

        run(True, ROOT / "results/neural")
        run(True, ROOT / "results/neural-short", 72, 16)
    elif "--test" in sys.argv:
        import unittest

        os.environ["TRACEQA_REAL_TESTS"] = "1"
        tests = unittest.defaultTestLoader.discover(str(ROOT))
        if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
            raise SystemExit(1)
    else:
        if "--neural" not in sys.argv:
            sys.argv.append("--neural")
        runpy.run_module("app", run_name="__main__")


if __name__ == "__main__":
    main()
