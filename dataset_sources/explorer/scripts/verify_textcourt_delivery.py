"""Check the staged Atlas, both anonymous production file sets with --online."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import unicodedata
from urllib.request import urlopen

EXPLORER = Path(__file__).resolve().parents[1]
REPO = EXPLORER.parents[1]
sys.path.insert(0, str(REPO))
from dataset_sources import textcourt as tc
from dataset_sources import worker

STATIC = REPO.parent / "sites/cml-literary-atlas-temp/.vercel/output/static"
BASE = REPO / "dataset_sources/work/textcourt-intake"
SOURCE_MANIFEST = REPO / "dataset_sources/work/corpus/manifests/textcourt-drama.jsonl"
CORPUS = SOURCE_MANIFEST.parent.parent / "explorer"
URLS = ["https://cml-literary-atlas-temp.vercel.app/", "https://cml-literary-atlas-2026.normanz1.chatgpt.site/"]


def freeze():
    pins = tc.reviewed()
    key = worker.sha(json.dumps(pins, sort_keys=True, ensure_ascii=False).encode())[:20]
    result_path = BASE / "batches" / key / "production-result.json"
    if not result_path.exists():
        result_path = BASE / "production-result.json"
    result = json.loads(result_path.read_bytes())
    tc.require({e["script"] for e in result["records"]} == pins.keys() and
               len(result["records"]) == len(pins), "no production result for the current frozen Oxford pins")
    for ed in result["records"]:
        pin = pins[ed["script"]]
        tc.require(all(ed[k] == pin[k] for k in ("xml_sha256", "metadata_sha256", "version_doi")) and
                   ed["record_id"] == tc.edition_id(ed["script"]), "production edition identity")
    return {"key": key, "result": str(result_path), "catalog": str(SOURCE_MANIFEST),
            "qc": str((REPO / result["qc"]).parent)}


def local(info, write=True):
    result = json.loads(Path(info["result"]).read_bytes())
    source_rows = [json.loads(line) for line in SOURCE_MANIFEST.read_text().splitlines() if line.strip()]
    inventory = {r["id"]: r for r in source_rows}
    intake = json.loads((BASE / "checkpoint.json").read_bytes())["items"]
    decision_file = BASE.parent / "textcourt-verification/catalog-only-reasons-current.json"
    holds = json.loads(decision_file.read_bytes())["rows"] if decision_file.exists() else {}
    accepted = {e["record_id"]: e for e in result["records"]}
    metadata = {r["id"] for r in source_rows if r.get("catalog_only")}
    tc.require(len(inventory) == len(source_rows) and accepted.keys() == inventory.keys() - metadata,
               "reviewed public editions versus catalog-only editions")
    discovery = json.loads((BASE / "discovery-index.json").read_bytes())
    listing = (BASE / "repository-items.json").read_bytes()
    entries = discovery["entries"]
    tc.require(worker.sha(listing) == discovery["page1_sha256"] and discovery["page2_empty"] and
               json.loads((BASE / "repository-page2.json").read_bytes()) == [] and
               {e["code"] for e in entries} == intake.keys() and
               len(entries) == len(inventory) == discovery["indexed_editions"] and
               {e["item"] for e in entries} == {e["id"] for e in json.loads(listing)},
               "complete upstream frozen discovery list")
    frozen = {}
    for code, item in intake.items():
        if not item.get("xml_sha256"):
            continue
        article = (BASE / code / "article.json").read_bytes()
        xml = (BASE / code / (code + ".xml")).read_bytes()
        tc.require(worker.sha(article) == item["metadata_sha256"] and worker.sha(xml) == item["xml_sha256"],
                   "intake hashes: " + code)
        figshare = json.loads(article)
        rid = f"textcourt:{code}@{figshare['id']}.v1"
        tc.require(item["version_doi"] == "https://doi.org/" + figshare["doi"] and rid not in frozen, "frozen DOI")
        frozen[rid] = item
    tc.require(frozen.keys() == inventory.keys(), "frozen Oxford catalog coverage")
    scan_manifest = SOURCE_MANIFEST.with_name("wikimedia-facsimile-selected-fiction.jsonl")
    scans = {}
    if scan_manifest.exists():
        for line in scan_manifest.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                tc.require(row["source_id"] == "wikimedia_facsimile" and row["id"] not in scans, "facsimile manifest")
                scans[row["id"]] = row
    ids, checked, only, checked_scans = set(), set(), set(), set()
    texts = spans = links = 0
    qc = Path(info["qc"])
    verified_spans = json.loads((qc / "verified.json").read_bytes())["records"]
    tc.require(verified_spans.keys() == accepted.keys(), "isolated worker edition coverage")
    checksums = {}
    for path in sorted(STATIC.rglob("*")):
        if path.is_file():
            name = path.relative_to(STATIC).as_posix()
            raw = path.read_bytes()
            checksums[name] = worker.sha(raw)
            tc.require(raw == (EXPLORER / "dist" / name).read_bytes(), "staged bytes differ: " + name)
    data = STATIC / "data/catalog"
    manifest = json.loads((data / "manifest.json").read_bytes())
    with sqlite3.connect(f"file:{CORPUS / 'catalog.sqlite'}?mode=ro", uri=True) as db:
        current_total = db.execute("SELECT count(*) FROM records").fetchone()[0]
    live_stats = json.loads((CORPUS / "segment-stats.json").read_bytes())
    tc.require(manifest["complete"] and manifest["audience"] == "public" and
               manifest["summary"]["valid_segments"] == live_stats["validated_research_segments"], "public manifest")

    def read(name, packed=True):
        raw = (data / name).read_bytes()
        tc.require(worker.sha(raw)[:20] == name.split("-")[1].split(".")[0], "asset hash: " + name)
        return json.loads(gzip.decompress(raw) if packed else raw)

    for shard in manifest["shards"]:
        rows = read(shard["file"])
        tc.require(len(rows) == shard["count"], "shard count")
        for row in rows:
            rec = dict(zip(manifest["columns"], row, strict=True))
            rid = rec["id"]
            tc.require(rid not in ids, "duplicate catalog ID")
            ids.add(rid)
            if rec["source_id"] == tc.SOURCE:
                tc.require(rid in inventory, "unexpected Oxford ID: " + rid)
                source, item = inventory[rid], frozen[rid]
                tc.require(rec["file_sha256"] == source["file_sha256"] == item["xml_sha256"] and
                           rec["source_url"] == source["source_url"] == item["version_doi"], "Oxford catalog evidence: " + rid)
                if rid in metadata:
                    note = source["quality_notice"]
                    code = rid.split(":", 1)[1].split("@", 1)[0]
                    decision = holds.get(code, {})
                    if decision.get("sha256") == item["xml_sha256"] and decision.get("source") == item["version_doi"]:
                        note = f"本版暂收书目。逐本复核结果为「{decision['classification']}」。可前往牛津查阅此版原件。"
                    tc.require(not rec["detail_file"] and rec["valid_segment_count"] == 0 and
                               manifest["provider_originals"].get(rid) == source["provider_text_url"] == item["xml_url"] and
                               manifest["quality_notes"].get(rid) == note, "metadata boundary: " + rid)
                    only.add(rid)
                else:
                    tc.require(bool(rec["detail_file"]), "missing approved performance: " + rid)
            if not rec["detail_file"]:
                continue
            detail = read(rec["detail_file"])
            body = detail["body_text"]
            texts += 1
            tc.require(worker.sha(body.encode()) == detail["normalized_body_sha256"], "body hash")
            receipt = read(detail["provenance_url"].removeprefix("/data/catalog/"), False)
            previous = 0
            boundaries = detail.get("unit_starts", [])
            links += len({v[1] for v in detail["validated_spans"]})
            for pos, (ordinal, digest, a, b) in enumerate(detail["validated_spans"]):
                tc.require(ordinal == pos and not any(a < x < b for x in boundaries), "unit boundary or ordinal")
                actual = unicodedata.normalize("NFKC", " ".join(body[a:b].split())).casefold()
                tc.require(previous <= a < b <= len(body) and worker.sha(actual.encode()) == digest, "span hash or offsets")
                previous = b
                spans += 1
            if rec["source_id"] == "wikimedia_facsimile":
                from dataset_sources.wikimedia_facsimile import verify as verify_scan
                tc.require(rid in scans and rec["file_sha256"] == scans[rid]["file_sha256"], "facsimile catalog identity")
                printed = verify_scan(scans[rid], repo_root=REPO)
                keys = ("id", "source_id", "source_url", "pdf_url", "pdf_sha256", "title", "scope",
                        "attribution", "license_url", "changes")
                expected_scan = {key: printed[key] for key in keys}
                expected_scan["pages"] = []
                cursor = 0
                for page, source_range in zip(printed["pages"], detail["source_ranges"], strict=True):
                    end = cursor + len(page["text"])
                    tc.require(body[cursor:end] == page["text"] and
                               source_range == [cursor, end, page["url"], page["folio"], page["section_title"]],
                               "printed page, text or section range: " + rid)
                    member = {key: page[key] for key in ("locator", "section", "section_title", "folio",
                                                        "page_start", "page_end", "url")}
                    expected_scan["pages"].append(dict(member, sha256=worker.sha(page["text"].encode())))
                    cursor = end + 1
                tc.require(cursor == len(body) + 1 and expected_scan == receipt and
                           detail["license_url"] == printed["license_url"] and detail["attribution"] == printed["attribution"]
                           and detail["original_url"] == printed["pdf_url"] and detail["edition_scope"] == printed["scope"] and
                           detail["changes"] == printed["changes"], "printed original, attribution or license: " + rid)
                checked_scans.add(rid)
            if rid in accepted:
                ed = accepted[rid]
                isolated = verified_spans[rid]
                for span, original in zip(detail["validated_spans"], isolated, strict=True):
                    ordinal, digest, start, end = span
                    tc.require((ordinal, digest, end - start) == (original["ordinal"], original["sha256"], original["characters"]),
                               "isolated versus public research segment: " + rid)
                original_bytes = (REPO / ed["receipt"]).read_bytes()
                expected = json.loads(original_bytes)
                tc.require(worker.sha(original_bytes) == inventory[rid]["snapshot_sha256"] and
                           expected["xml_sha256"] == ed["xml_sha256"] and expected["metadata_sha256"] == ed["metadata_sha256"] and
                           expected["normalized_body_sha256"] == detail["normalized_body_sha256"] and
                           expected["edition_scope"] == detail["edition_scope"] == ed["text_scope"] and
                           detail["license_url"] == expected["license_url"] == tc.LICENSE and
                           detail["original_url"] == expected["xml_url"] == frozen[rid]["xml_url"] and
                           detail["attribution"] == expected["credit"] and detail["changes"] == expected["changes"] and
                           all(name in detail["attribution"] for name in expected["contributors"]) and
                           rec["valid_segment_count"] == ed["valid_segments"] == len({v[1] for v in detail["validated_spans"]}),
                           "Oxford edition evidence: " + rid)
                pages = tc.pages((REPO / inventory[rid]["local_path"]).read_bytes(), ed["script"])
                expected_breaks = []
                offset = 0
                layout = tc.reviewed()[ed["script"]].get("layout")
                for src, member, page in zip(detail["source_ranges"], expected["source_members"], pages, strict=True):
                    end = offset + len(page["text"])
                    tc.require(body[offset:end] == page["text"] and worker.sha(page["text"].encode()) == member["sha256"]
                               and page["locator"] == member["locator"], "folio text: " + rid)
                    tc.require(not offset or body[offset - 1] == " ", "folio separator")
                    fields = [offset, end] + [member[k] for k in ("source_url", "folio", "first_lb", "last_lb")]
                    if layout in {"single-folios", "qing-music", "qing-excerpt-units"} or "source_first_lb_n" in member:
                        first = page.get("source_first_lb_n", page.get("source_lb_start"))
                        last = page.get("source_last_lb_n", page.get("source_lb_end"))
                        member.update(source_first_lb_n=first, source_last_lb_n=last)
                        fields.extend((first, last))
                    tc.require(src == fields, "folio URL, printed label or line ordinal: " + rid)
                    if offset and page.get("break_before"):
                        expected_breaks.append(offset)
                    offset = end + 1
                tc.require(offset == len(body) + 1 and expected_breaks == boundaries and receipt == expected,
                           "source receipt, unit boundaries or trailing text: " + rid)
                checked.add(rid)
    tc.require(checked == accepted.keys() and only == metadata and checked_scans == scans.keys() and
               len(ids) == manifest["total"] == current_total and
               texts == manifest["coverage"]["chinese_fulltexts"] and spans == manifest["coverage"]["span_occurrences"] and
               links == manifest["coverage"]["segment_links"], "catalog coverage")
    if write:
        worker.atomic_json(qc / "public-file-sha256.json", checksums)
    verified = dict(at=worker.utc(), catalog_records=len(ids), chinese_reading_editions=texts,
                    all_verified_span_occurrences=spans, verified_textcourt_editions=len(checked),
                    verified_facsimile_editions=len(checked_scans), textcourt_catalog_editions=len(inventory), textcourt_metadata_only=len(only), frozen_batch=info["key"],
                    atlas_static_files=len(checksums), manifest_sha256=checksums["data/catalog/manifest.json"])
    if write:
        worker.atomic_json(qc / "local-delivery.json", verified)
    return checksums, verified


def online(sums, qc):
    results = []
    for base in URLS:
        evidence = {"url": base, "at": worker.utc(), "verified_files": 0}
        try:
            def check(name):
                with urlopen(base + name, timeout=40) as response:
                    actual = hashlib.file_digest(response, "sha256").hexdigest()
                    tc.require(response.status == 200 and actual == sums[name], "remote bytes differ: " + name)
            check("data/catalog/manifest.json")
            with ThreadPoolExecutor(max_workers=6) as pool:
                for _ in pool.map(check, sums):
                    evidence["verified_files"] += 1
            evidence["status"] = "passed"
        except (OSError, ValueError) as exc:
            evidence.update(status="not_verified", error=str(exc))
        results.append(evidence)
    worker.atomic_json(qc / "online-delivery.json", results)
    return all(r["status"] == "passed" for r in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--freeze-info", action="store_true", help="Return paths for the currently admitted freeze.")
    parser.add_argument("--check-only", action="store_true", help="Verify local files without writing QC outputs.")
    args = parser.parse_args()
    if args.check_only and args.online:
        parser.error("--check-only is local")
    info = freeze()
    if args.freeze_info:
        print(json.dumps(info))
        raise SystemExit(0)
    sums, report = local(info, write=not args.check_only)
    print(json.dumps(report))
    if args.online and not online(sums, Path(info["qc"])):
        raise SystemExit(1)
