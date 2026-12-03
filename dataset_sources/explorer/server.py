#!/usr/bin/env python3
"""Serve the built explorer and the complete local SQLite catalog API."""
from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from urllib.parse import parse_qs, unquote, urlparse

EXPLORER_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXPLORER_ROOT.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_sources.explorer_data.build_catalog import query_catalog, read_summary, record_detail

CATALOG_DB = REPO_ROOT / "dataset_sources/work/corpus/explorer/catalog.sqlite"
STATIC_ROOT = EXPLORER_ROOT / "dist"


class Handler(SimpleHTTPRequestHandler):
    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            return self.send_json({"catalog": "ready" if CATALOG_DB.exists() else "missing", "mode": "local_full"})
        if not CATALOG_DB.exists() and parsed.path.startswith("/api/"):
            return self.send_json({"error": "catalog_missing"}, 503)
        if parsed.path == "/api/summary":
            return self.send_json(read_summary(CATALOG_DB))
        if parsed.path == "/api/records":
            query = parse_qs(parsed.query)
            value = lambda key, default="": query.get(key, [default])[0]
            try:
                payload = query_catalog(
                    CATALOG_DB,
                    q=value("q"), source=value("source"), language=value("language"), category=value("category"),
                    limit=min(max(int(value("limit", "40")), 1), 100), offset=max(int(value("offset", "0")), 0),
                )
            except ValueError:
                return self.send_json({"error": "invalid_pagination"}, 400)
            return self.send_json(payload)
        if parsed.path.startswith("/api/records/"):
            record_id = unquote(parsed.path.removeprefix("/api/records/"))
            payload = record_detail(CATALOG_DB, record_id, REPO_ROOT, include_body=True)
            return self.send_json(payload if payload else {"error": "not_found"}, 200 if payload else 404)
        if parsed.path.startswith("/api/"):
            return self.send_json({"error": "not_found"}, 404)
        if parsed.path != "/" and not (STATIC_ROOT / parsed.path.lstrip("/")).exists():
            self.path = "/index.html"
        return super().do_GET()

    def log_message(self, fmt, *args):
        print("explorer", self.address_string(), fmt % args)


def main():
    if not STATIC_ROOT.exists():
        raise SystemExit("dist/ is missing; run npm run sync-data && npm run build")
    host = os.environ.get("CML_EXPLORER_HOST", "127.0.0.1")
    port = int(os.environ.get("CML_EXPLORER_PORT", "8787"))
    server = ThreadingHTTPServer((host, port), partial(Handler, directory=STATIC_ROOT))
    print(f"CML Literary Atlas: http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
