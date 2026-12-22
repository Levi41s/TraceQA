"""Single-user loopback HTTP API. No third-party web server or static file sharing."""

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from engine import answer, read_key
from library_db import ROOT, Library

ASSETS = {
    "/": ("index.html", "text/html"),
    "/ui.css": ("ui.css", "text/css"),
    "/ui.js": ("ui.js", "text/javascript"),
    "/logo.svg": ("logo.svg", "image/svg+xml"),
}
METHODS = ["bm25", "tfidf", "hybrid"]
EXTRA = ["dense", "bge", "rerank"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, payload, code=200, kind="application/json"):
        if not isinstance(payload, bytes):
            payload = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(payload)

    def check(self):
        host = self.headers.get("Host", "")
        if host not in (
            "127.0.0.1:%d" % self.server.server_port,
            "localhost:%d" % self.server.server_port,
        ):
            return False
        return self.headers.get("Origin") in (
            None,
            "http://" + host,
        ) and self.headers.get("Sec-Fetch-Site") in (None, "none", "same-origin")

    def do_GET(self):
        if not self.check():
            return self.send({}, 403)
        path = urlsplit(self.path).path
        if path in ASSETS:
            file, kind = ASSETS[path]
            return self.send((ROOT / "web" / file).read_bytes(), kind=kind)
        if path == "/api/state":
            return self.send(
                dict(
                    **self.server.lib.state(),
                    key=bool(self.server.key),
                    neural=self.server.neural,
                    runtime=self.server.runtime,
                    reports=[
                        v
                        for v in ("neural", "neural-short")
                        if (ROOT / "results" / v / "summary.json").is_file()
                    ],
                )
            )
        if path in ("/api/metrics", "/api/csv"):
            folder = ROOT / "results"
            variant = parse_qs(urlsplit(self.path).query).get("set", ["base"])[0]
            if variant in ("short", "neural", "neural-short"):
                folder = folder / variant
            if not (folder / "summary.json").is_file():
                return self.send({"error": "请先运行本地评测"}, 404)
            if path.endswith("csv"):
                return self.send((folder / "details.csv").read_bytes(), kind="text/csv")
            return self.send((folder / "summary.json").read_bytes())
        self.send({}, 404)

    def do_POST(self):
        if not self.check() or self.headers.get("X-TraceQA") != "1":
            return self.send({}, 403)
        lib = self.server.lib
        try:
            size = int(self.headers.get("Content-Length", -1))
            if not 0 <= size <= 12 * 1024 * 1024:
                raise ValueError("每个文件最大 12 MB")
            raw = self.rfile.read(size)
            if self.path == "/api/upload":
                lib.add(unquote(self.headers.get("X-Filename", "")), raw)
                return self.send({"ok": True})
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("参数无效")
            if self.path == "/api/ask":
                mode = data.get("mode", "hybrid")
                scope = data.get("scope", "")
                k = data.get("k", 5)
                if (
                    mode not in METHODS + (EXTRA if self.server.neural else [])
                    or k not in (1, 3, 5, 8)
                    or type(k) is not int
                    or not isinstance(scope, str)
                ):
                    raise ValueError("检索配置无效")
                with self.server.model_lock:
                    result = answer(
                        lib,
                        data.get("q"),
                        mode,
                        scope,
                        k,
                        data.get("online") is True,
                        self.server.key,
                        strategy=data.get("strategy", "strict"),
                    )
                return self.send(result)
            if self.path == "/api/remove":
                lib.remove(data["id"])
            elif self.path == "/api/restore":
                lib.reset_samples()
            elif self.path == "/api/clear":
                lib.clear()
            else:
                return self.send({}, 404)
            self.send({"ok": True})
        except UnicodeError:
            self.send({"error": "请将文本另存为 UTF-8 编码"}, 400)
        except (ValueError, KeyError, TypeError) as err:
            self.send({"error": str(err)[:120]}, 400)
        except Exception:
            self.send({"error": "处理失败。请检查文档或本地模型是否可用。"}, 500)


def server(path, port=0, key="", neural=False):
    lib = Library(path)
    http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    http.lib = lib
    http.key = key
    http.neural = neural
    http.runtime = None
    if neural:
        from neural import runtime

        http.runtime = runtime()
    http.model_lock = threading.Lock()
    return http


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--neural", action="store_true")
    args = parser.parse_args()
    if args.neural:
        from retrieval import cross, encoder

        print("Loading BGE models...", flush=True)
        encoder()
        cross()
    http = server(ROOT / "data" / "library.sqlite3", args.port, read_key(), args.neural)
    if args.neural:
        print(http.runtime, flush=True)
        http.lib.index().search("预热", "rerank", 1)
    url = f"http://127.0.0.1:{http.server_port}/"
    print(f"TraceQA  {url}   (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http.server_close()
