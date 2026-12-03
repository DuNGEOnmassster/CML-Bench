"""Lightweight cloud-control CLI for running CML-Bench corpus audits from Codex Cloud or mobile.

Designed to run cleanly inside memory/disk-constrained cloud environments (such as
ChatGPT Codex Cloud containers or a 1 GiB e2-micro GCP VM) without needing the
30+ GB local production SQLite database.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .worker import ROOT, connect, enqueue, load_config, local_path, process_record, validate_row

LIVE_ATLAS_MANIFEST_URLS = (
    "https://cml-literary-atlas-temp.vercel.app/data/catalog/manifest.json",
    "https://cml-literary-atlas-2026.normanz1.chatgpt.site/data/catalog/manifest.json",
)


def fetch_live_status() -> dict:
    """Fetch live production counts from the public CML Literary Atlas manifest."""
    errors = []
    for url in LIVE_ATLAS_MANIFEST_URLS:
        try:
            res = subprocess.run(
                [
                    "curl", "-fsSL", "--retry", "3", "--http1.1",
                    "--connect-timeout", "15", "--max-time", "30",
                    "-A", "CMLBenchCloudOps/1.0", url,
                ],
                capture_output=True,
                text=True,
                timeout=35,
            )
            if res.returncode != 0 or not res.stdout.startswith("{"):
                raise RuntimeError(res.stderr.strip()[:200] or f"curl_exit={res.returncode}")
            data = json.loads(res.stdout)
            summary = data.get("summary") or {}
            valid_seg = summary.get("valid_segments") or 0
            target = 10_000_000
            return {
                "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_manifest_url": url,
                "audience": data.get("audience"),
                "catalog_total": data.get("total"),
                "validated_research_segments": valid_seg,
                "benchmark_ready_segments": summary.get("benchmark_ready_segments", 0),
                "target_segments": target,
                "remaining_segments": max(0, target - valid_seg),
                "chinese_fulltexts": (data.get("coverage") or {}).get("chinese_fulltexts"),
                "span_occurrences": (data.get("coverage") or {}).get("span_occurrences"),
                "primary_zh": (summary.get("per_language") or {}).get("zh"),
            }
        except Exception as exc:
            errors.append({"url": url, "error": str(exc)})
    return {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "live_unavailable": True, "errors": errors}


def isolated_e2e_manifest(manifest_path: Path, source_id: str, max_sample: int = 50) -> dict:
    """Validate an audited manifest end-to-end inside a temporary SQLite state directory."""
    cfg = load_config()
    policy = cfg["allowed_sources"][source_id]
    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    sample = rows[:max_sample]
    qrows = []
    for entry in sample:
        path = local_path(entry["local_path"])
        qrow = {
            "record_id": entry["id"],
            "source_id": source_id,
            "source_url": entry["source_url"],
            "title": entry["title"],
            "language": entry["language"],
            "kind": entry["worker_category"],
            "text_path": str(path.relative_to(ROOT)),
            "format": "tei_source_span",
            "sha256": entry["file_sha256"],
            "rights_status": "open_corpus_underlying_review_pending",
            "release_ready": False,
            "hash_assurance": "audited_manifest_file_sha256",
            "evidence_urls": policy["evidence_urls"],
            "catalog_id": entry["id"],
            "catalog_rights": entry.get("rights"),
            "snapshot_path": entry.get("snapshot_path"),
            "snapshot_sha256": entry.get("snapshot_sha256"),
            "work_key": entry.get("work_key"),
            "edition": entry.get("edition"),
            "category_basis": entry.get("category_basis"),
            "item_license": entry.get("item_license"),
        }
        validate_row(qrow, cfg)
        qrows.append(qrow)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        qpath = tdir / "queue.jsonl"
        qpath.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in qrows), encoding="utf-8")
        db = connect(tdir / "state")
        enq = enqueue(db, qpath, cfg)
        completed = rejected = 0
        for rec in db.execute("SELECT * FROM records ORDER BY record_id").fetchall():
            process_record(db, rec, cfg)
            st = db.execute("SELECT state FROM records WHERE record_id=?", (rec["record_id"],)).fetchone()[0]
            if st == "complete":
                completed += 1
            else:
                rejected += 1
        cnt = db.execute("SELECT value FROM counters WHERE name='validated_research_segments'").fetchone()[0]
        bmk = db.execute("SELECT value FROM counters WHERE name='benchmark_ready_segments'").fetchone()[0]
        min_c, max_c = db.execute("SELECT MIN(chars), MAX(chars) FROM segments").fetchone()
        db.close()
    return {
        "manifest": str(manifest_path),
        "total_manifest_records": len(rows),
        "e2e_tested": len(sample),
        "enqueued": enq,
        "completed": completed,
        "rejected": rejected,
        "validated_segments": cnt,
        "benchmark_ready_segments": bmk,
        "char_range": [min_c, max_c],
    }


def run_verify() -> int:
    c1 = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "dataset_sources", "-p", "test_*.py"], cwd=ROOT)
    c2 = subprocess.run([sys.executable, "-m", "unittest", "dataset_sources.explorer_data.test_catalog"], cwd=ROOT)
    return 0 if (c1.returncode == 0 and c2.returncode == 0) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Read live Atlas counts and remaining gap to 10M")
    sub.add_parser("verify", help="Run full unit test suite")

    p_sc = sub.add_parser("expand-zh-simplified", help="Acquire & E2E-verify native Simplified Chinese SCP-CN stories")
    p_sc.add_argument("--min-rating", type=int, default=20)
    p_sc.add_argument("--limit", type=int, default=200)
    p_sc.add_argument("--max-api-pages", type=int, default=20)

    p_ws = sub.add_parser("expand-zh-wikisource", help="Acquire & E2E-verify revision-pinned zh.wikisource editions")
    p_ws.add_argument("--slugs", nargs="*")

    args = parser.parse_args()
    if args.cmd == "status":
        print(json.dumps(fetch_live_status(), ensure_ascii=False, indent=2))
        return
    if args.cmd == "verify":
        raise SystemExit(run_verify())
    if args.cmd == "expand-zh-simplified":
        from .scp_cn_fiction import acquire_tales
        acq = acquire_tales(root=ROOT, min_rating=args.min_rating, max_editions=args.limit, max_api_pages=args.max_api_pages)
        e2e = isolated_e2e_manifest(Path(acq["manifest"]), "scp_cn_fiction", max_sample=50)
        print(json.dumps({"acquisition": acq, "isolated_e2e": e2e}, ensure_ascii=False, indent=2))
        return
    if args.cmd == "expand-zh-wikisource":
        from .zh_wikisource_editions import CURATED_WORKS, build_edition, verify as verify_ws, write_file
        targets = args.slugs or list(CURATED_WORKS.keys())
        rows = []
        for slug in targets:
            row = build_edition(ROOT, slug, CURATED_WORKS[slug], fetch=True)
            verify_ws(row, repo_root=ROOT)
            rows.append(row)
        manifest = ROOT / "dataset_sources/work/corpus/manifests/zh-wikisource-drama-fiction.jsonl"
        write_file(manifest, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
        e2e = isolated_e2e_manifest(manifest, "zh_wikisource_editions", max_sample=len(rows))
        print(json.dumps({"editions": len(rows), "isolated_e2e": e2e}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
