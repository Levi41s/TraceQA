"""Fetch pinned model files from the BAAI ModelScope repos and verify each file."""

import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("TRACEQA_MODELS", ROOT / "models"))
MANIFEST = json.loads((ROOT / "weights.json").read_text(encoding="utf8"))
BLOCK = 16 * 1024**2


def verified(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def download(job):
    model, name, size, start, path = job
    end = min(size, start + BLOCK) - 1
    n = end - start + 1
    if path.is_file() and path.stat().st_size == n:
        return path
    url = f"https://modelscope.cn/models/BAAI/{model}/resolve/master/{name}"
    headers = {"Range": f"bytes={start}-{end}"} if size > BLOCK else {}
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=100) as resp:
                if (
                    headers
                    and resp.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                ):
                    raise OSError("server did not honor the requested range")
                buf = resp.read(n + 1)
            if len(buf) != n:
                raise OSError(f"incomplete response {len(buf)}/{n}")
            path.write_bytes(buf)
            print(model, name, end + 1, "/", size, flush=True)
            return path
        except OSError as exc:
            print("Retry", model, name, start, type(exc).__name__, flush=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def fetch():
    tasks = []
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for model, files in MANIFEST.items():
            folder = ASSETS / model
            folder.mkdir(parents=True, exist_ok=True)
            for name, (size, digest) in files.items():
                target = folder / name
                if verified(target, size, digest):
                    continue
                jobs = [
                    (model, name, size, i, folder / f"{name}.{i}.part")
                    for i in range(0, size, BLOCK)
                ]
                tasks.append(
                    (target, size, digest, [pool.submit(download, j) for j in jobs])
                )
        for target, size, digest, parts in tasks:
            paths = [f.result() for f in parts]
            tmp = target.with_suffix(target.suffix + ".download")
            with tmp.open("wb") as dst:
                for p in paths:
                    with p.open("rb") as src:
                        shutil.copyfileobj(src, dst)
            if not verified(tmp, size, digest):
                tmp.unlink()
                for p in paths:
                    p.unlink()
                raise ValueError(f"SHA-256 mismatch: {target.name}")
            tmp.replace(target)
            print("Verified", target, flush=True)
            for p in paths:
                p.unlink()


if __name__ == "__main__":
    fetch()
