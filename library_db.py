"""Store extracted passages only. Preserve per-page provenance when chunking."""

import hashlib
import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from retrieval import Index

ROOT = Path(__file__).resolve().parent


def split_text(text, size=420, overlap=64):
    if not 0 <= overlap < size:
        raise ValueError("分块参数无效")
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = max(
                text.rfind(c, start + max(overlap + 1, size // 2), end)
                for c in "。！？\n.；"
            )
            if boundary >= 0:
                end = boundary + 1
        part = text[start:end].strip()
        if part:
            yield part
        if end == len(text):
            break
        start = end - overlap


def parse(name, raw, size=420, overlap=64):
    ext = Path(name).suffix.lower()
    pages = []
    if ext == ".pdf":
        import pymupdf

        try:
            with pymupdf.open(stream=raw, filetype="pdf") as pdf:
                if pdf.needs_pass or len(pdf) > 300:
                    raise ValueError("仅支持未加密、最多 300 页的 PDF")
                total = 0
                for page in pdf:
                    text = page.get_text("text", sort=True)
                    total += len(text)
                    if total > 800000:
                        raise ValueError("提取文字超过 80 万字，请拆分文件")
                    pages.append((page.number + 1, text))
        except ValueError:
            raise
        except Exception:
            raise ValueError("无法读取 PDF，请检查文件") from None
    elif ext in (".txt", ".md"):
        pages = [(None, raw.decode("utf-8-sig"))]
    else:
        raise ValueError("支持 PDF、UTF-8 TXT 和 Markdown")
    rows = []
    for page, text in pages:
        text = text.replace("\r\n", "\n").replace("\x00", "")
        title = Path(name).stem if page is None else f"第 {page} 页"
        blocks = re.split(r"(?m)^#{1,6}[ \t]+([^\n]+)\n?", text) if ext == ".md" else [text]
        for i in range(0, len(blocks), 2):
            if i:
                title = blocks[i - 1].strip()[:100]
            for body in split_text(blocks[i].strip(), size, overlap):
                rows.append(
                    dict(name=name, title=title, page=page, body=body, part=len(rows) + 1)
                )
                if len(rows) > 2500:
                    raise ValueError("分块过多，请先拆分文档")
    if not rows:
        raise ValueError("未提取到文字。扫描件请先进行 OCR。")
    return rows


def samples():
    for path in sorted((ROOT / "notes").glob("*.md")):
        yield path.name, path.read_bytes()


class Library:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.lock = threading.RLock()
        self.cache = None
        with self.db() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY,name TEXT UNIQUE,sample INTEGER);
            CREATE TABLE IF NOT EXISTS chunks(doc TEXT REFERENCES docs(id) ON DELETE CASCADE,
                part INTEGER,title TEXT,page INTEGER,body TEXT,PRIMARY KEY(doc,part));
            CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, payload TEXT);
            CREATE TABLE IF NOT EXISTS meta(version INTEGER);
            """)
            fresh = not c.execute("SELECT 1 FROM meta").fetchone()
        if fresh:
            self.reset_samples()
            with self.db() as c:
                c.execute("INSERT INTO meta VALUES(1)")

    @contextmanager
    def db(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA foreign_keys=ON")
            with c:
                yield c
        finally:
            c.close()

    def add(self, name, raw, sample=False):
        name = Path(name.replace("\\", "/")).name.strip()
        if not name or len(name) > 128 or any(ord(c) < 32 for c in name):
            raise ValueError("文件名无效或过长")
        if not sample and name in {n for n, _ in samples()}:
            raise ValueError("该名称为示例保留，请修改文件名")
        key = hashlib.sha256(raw).hexdigest()
        rows = parse(name, raw)
        with self.lock, self.db() as c:
            if c.execute("SELECT 1 FROM docs WHERE id=? OR name=?", (key, name)).fetchone():
                if sample:
                    return
                raise ValueError("文档已存在或文件名重复")
            if c.execute("SELECT count(*) FROM chunks").fetchone()[0] + len(rows) > 10000:
                raise ValueError("本地版最多支持 10000 个片段")
            c.execute("INSERT INTO docs VALUES(?,?,?)", (key, name, int(sample)))
            c.executemany(
                "INSERT INTO chunks VALUES(?,?,?,?,?)",
                [(key, r["part"], r["title"], r["page"], r["body"]) for r in rows],
            )
            self.cache = None

    def reset_samples(self):
        for name, raw in samples():
            self.add(name, raw, True)

    def remove(self, key):
        with self.lock, self.db() as c:
            c.execute("DELETE FROM docs WHERE id=?", (key,))
            c.execute("DELETE FROM history")
            self.cache = None

    def index(self, scope=""):
        with self.lock:
            if self.cache and self.cache[0] == scope:
                return self.cache[1]
            with self.db() as c:
                rows = c.execute(
                    """SELECT doc,part,title,page,body,name FROM chunks JOIN docs ON docs.id=doc
                                     WHERE ?='' OR doc=? ORDER BY name,part""",
                    (scope, scope),
                )
                self.cache = (scope, Index([dict(x) for x in rows]))
                return self.cache[1]

    def state(self):
        with self.db() as c:
            docs = [
                dict(x)
                for x in c.execute("""SELECT id,name,sample,count(*) AS n FROM docs
                JOIN chunks ON doc=id GROUP BY id ORDER BY sample,name""")
            ]
            history = [
                json.loads(x[0])
                for x in c.execute("SELECT payload FROM history ORDER BY id DESC")
            ]
            return dict(docs=docs, history=history)

    def save(self, result):
        with self.lock, self.db() as c:
            if any(
                not c.execute("SELECT 1 FROM docs WHERE id=?", (h["doc"],)).fetchone()
                for h in result["hits"]
            ):
                return
            c.execute(
                "INSERT INTO history(payload) VALUES(?)",
                (json.dumps(result, ensure_ascii=False),),
            )
            c.execute(
                "DELETE FROM history WHERE id NOT IN (SELECT id FROM history ORDER BY id DESC LIMIT 30)"
            )

    def clear(self):
        with self.db() as c:
            c.execute("DELETE FROM history")
