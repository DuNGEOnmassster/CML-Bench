"""Verify the frozen Harvard deposit and append its 498 literary file citations to the Atlas."""
import argparse
import hashlib
import gzip
import json
import re
import sqlite3
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .explorer_data.build_catalog import HARVARD_FILE_MANIFEST, build_catalog, make_record
from .vierthaler import MARKER, VERSION
from .worker import ROOT, atomic_json, utc

SOURCE = "harvard_dataverse_gdyfag"
DATA = ROOT / "dataset_sources"
WORK = DATA / "work"
BASE = WORK / "open-source-candidate-review/harvard-vierthaler"
MANIFEST = DATA / HARVARD_FILE_MANIFEST
CATALOG = WORK / "corpus/explorer"
RECEIPT = WORK / "harvard-zh-fiction/catalog-delivery"
DATASET = "10.7910/DVN/GDYFAG"
OFFICIAL_SHA = "52037d2fb2fcf102fdad2d3e47e714d3538cbac8ce4e54bdc1072d9aa1445180"
SELECTED_SHA = "33f02a9c466104788adf9d780e27a5121245efa550935bd6b0fd7fcf1a70efcf"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def index(records, key):
    result = {row[key]: row for row in records}
    require(len(result) == len(records), f"Duplicate {key}")
    return result


def identity(url):
    if not isinstance(url, str):
        return None
    value = unquote(url).casefold().strip()
    if value.startswith(("https://", "http://")):
        url = urlsplit(value)
        if url.hostname in {"doi.org", "dx.doi.org"}:
            value = url.path.strip("/")
        elif url.hostname == "dataverse.harvard.edu":
            value = parse_qs(url.query).get("persistentid", [""])[0]
        else:
            return None
    value = value.removeprefix("doi:").strip("/")
    return value if re.fullmatch(r"10\.7910/dvn/gdyfag/[a-z0-9]+", value) else None


def records():
    version_file = BASE / "dataset-1.1.json"
    body_file = BASE / "body-review.jsonl"
    rights_file = BASE / "rights/file-provenance-review.jsonl"
    titles_file = WORK / "harvard-zh-fiction/atlas-title-comparison.json"
    official = version_file.read_bytes()
    require(sha(official) == OFFICIAL_SHA, "Fixed Dataverse v1.1 response changed")
    ver = json.loads(official)["data"]
    require((ver["datasetPersistentId"], ver["versionNumber"], ver["versionMinorNumber"], ver["versionState"]) ==
            ("doi:" + DATASET, 1, 1, "RELEASED"), "Unexpected dataset version")
    files = index([r["dataFile"] for r in ver["files"] if not r["restricted"]], "id")
    bodies = index(lines(body_file), "file_id")
    rights = index(lines(rights_file), "harvard_file_id")
    titles = index(json.loads(titles_file.read_bytes())["records"], "file_id")
    require(len(files) == 906 and files.keys() == bodies.keys() == rights.keys() == titles.keys(), "Deposit inventory mismatch")
    selected = sorted(key for key, row in titles.items() if row.get("fiction_or_drama_candidate"))
    require(len(selected) == 498 and sha("\n".join(map(str, selected)).encode()) == SELECTED_SHA and
            set(selected) == {key for key, b in bodies.items() if b["literary_candidate"]}, "Literary selection changed")
    rows = []
    for key in selected:
        source, review, credit, title = files[key], bodies[key], rights[key], titles[key]
        original = (BASE / "files" / str(key)).read_bytes()
        checksum = {"type":"MD5", "value":hashlib.md5(original).hexdigest()}
        digest = sha(original)
        doi = source["pidURL"]
        require(identity(doi) and doi == review["doi"] == credit["file_doi"] == title["url"] and
                source["persistentId"].casefold() == "doi:" + identity(doi) and source["filename"] == review["filename"] ==
                credit["filename"] == title["filename"] and review["title"] == title["stated_title"] == credit["uploaded_title"] and
                checksum == source["checksum"] == credit["publisher_checksum"] and
                checksum["value"] == review["source_md5"] == title["file_md5"] and len(original) == source["filesize"] ==
                review["bytes"] and digest == review["verified_sha256"] and not review["public_reader_approved"],
                f"Unverified file identity, title, size, rights or digest {key}")
        transcription = original.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        measured = re.sub(r"\s+", "", MARKER.sub("", transcription))
        chars = review["characters_without_markers_or_whitespace"]
        require(len(measured) == chars > 0 and sha(measured.encode()) == review["characters_sha256"]
                and credit["third_party_transcription_global_redistribution"] == "not_established_by_the_checked_source_statements",
                f"Transcription extent or file-level rights evidence differs for {key}")
        note = (f"Harvard Dataverse v1.1 来源文件 {key}（{source['filename']}）。"
                f"来源分类为“{review['deposit_genre']}”。本文件去除分段标记与空白后有 {chars:,} 个字符。"
                + (review.get("known_source_extent") or "与历史底本的对应关系和收录范围待核。")
                + (review.get("explicit_editorial_credit") or "") +
                "本条按来源文件登记。转录版本及其公开再分发依据待核，本站仅展示书目。")
        rows.append(make_record(SOURCE, str(key), title=review["title"], author=review.get("filename_author") or "",
            language="zh", category="stage_play" if review["deposit_genre"] == "Drama" else "prose_fiction",
            unit="Dataverse source file", source_url=doi, catalog_only=True, worker_category=None,
            rights_status="review_required", quality_notice=note, rights="书目信息可查；转录版本与再分发依据待核。",
            file_sha256=digest, bytes=len(original), source_file_id=key, source_filename=source["filename"],
            source_md5=checksum["value"], source_version="1.1", source_genre=review["deposit_genre"],
            transcription_characters=chars, valid_segment_count=0, segment_count_status="catalog_only",
            evidence_urls=["https://doi.org/" + DATASET, VERSION],
            metadata_basis="fixed Dataverse file DOI and publisher checksum; depositor title and genre"))
    require(len({identity(r["source_url"]) for r in rows}) == len(rows), "Duplicate file DOI within approved manifest")
    inputs = {p.name: sha(p.read_bytes()) for p in (version_file, titles_file, rights_file, body_file)}
    return rows, inputs


def catalog_state(rows):
    db = CATALOG / "catalog.sqlite"
    expected = {identity(r["source_url"]): r["id"] for r in rows}
    with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as con:
        total = con.execute("SELECT count(*) FROM records").fetchone()[0]
        existing = {rid: json.loads(raw) for rid, raw in con.execute(
            "SELECT id,record_json FROM records WHERE source_id=?", (SOURCE,))}
        for rid, raw in con.execute("SELECT id,record_json FROM records WHERE instr(lower(record_json),?)>0", (DATASET.lower()+"/",)):
            row = json.loads(raw)
            doi = identity(row.get("source_url")) or identity(row.get("doi"))
            require(doi not in expected or expected[doi] == rid, f"File DOI already cataloged under another ID: {rid}")
    planned = {r["id"]:r for r in rows}
    require(all(planned.get(key) == row for key, row in existing.items()), "Existing Harvard catalog row differs from freeze")
    return total, existing


def verify_public(directory, rows):
    catalog = directory / "data/catalog" if (directory / "data/catalog").is_dir() else directory
    raw = (catalog / "manifest.json").read_bytes()
    public = json.loads(raw)
    require(public.get("complete") and public.get("audience") == "public", "Expected complete public catalog")
    expected = {r["id"]:r for r in rows}
    found = set()
    shards = []
    for shard in (s for s in public["shards"] if s["source"] == SOURCE):
        name = shard["file"]
        require(re.fullmatch(r"catalog-[a-f0-9]{20}\.bin", name), "Unexpected catalog shard filename")
        blob = (catalog / name).read_bytes()
        require(sha(blob)[:20] == name[8:-4], "Published content-address mismatch")
        values = json.loads(gzip.decompress(blob))
        require(len(values) == shard["count"], "Published shard count mismatch")
        for line in values:
            public_row = dict(zip(public["columns"], line, strict=True))
            key = public_row["id"]
            require(key in expected and key not in found, "Unexpected or duplicate published ID: " + key)
            r = expected[key]
            require(all(public_row[field] == r[field] for field in
                        ("source_id", "title", "author", "language", "category", "source_url", "file_sha256")) and
                    not public_row["detail_file"] and public_row["valid_segment_count"] == 0 and
                    public["quality_notes"].get(key) == r["quality_notice"] and
                    public["quality_evidence"].get(key) == r["evidence_urls"] and
                    key not in public.get("provider_originals", {}), "Public metadata or boundary mismatch: " + key)
            found.add(key)
        shards.append(sha(blob))
    require(found == expected.keys(), "Public file coverage incomplete")
    return {"public_manifest_sha256": sha(raw), "public_shard_sha256": shards, "published_file_citations": len(found)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--append", action="store_true", help="Write the verified manifest and append missing catalog rows.")
    parser.add_argument("--verify-public", type=Path, metavar="STATIC_ROOT", help="Check every citation and metadata-only boundary in a static build.")
    args = parser.parse_args()
    rows, inputs = records()
    payload = b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n").encode() for row in rows)
    if MANIFEST.exists():
        require(MANIFEST.read_bytes() == payload, "Canonical manifest differs from verified reconstruction")
    total, prior = catalog_state(rows)
    evidence = dict(source=SOURCE, dataset_version="1.1", file_count=len(rows), input_sha256=inputs,
                    selected_file_ids_sha256=SELECTED_SHA, manifest_sha256=sha(payload),
                    previous_catalog_records=total, previous_source_files=len(prior),
                    public_reading_editions=0, research_segments=0)
    if args.append:
        if not MANIFEST.exists():
            with tempfile.NamedTemporaryFile(dir=MANIFEST.parent, delete=False) as out:
                out.write(payload)
            Path(out.name).replace(MANIFEST)
        # If a prior process stopped after SQLite committed, recompute its derived summary and preview on retry.
        summary_file = CATALOG / "summary.json"
        summary = json.loads(summary_file.read_bytes())
        preview_path = CATALOG / "preview.json"
        preview = json.loads(preview_path.read_bytes()) if preview_path.exists() else {}
        sampled = {r["id"] for r in preview.get("records", []) if r["source_id"] == SOURCE}
        source_count = next((s["count"] for s in summary["catalog_sources"] if s["id"] == SOURCE), 0)
        if len(prior) != len(rows) or source_count != len(rows) or sampled != {r["id"] for r in rows}:
            build_catalog(ROOT, CATALOG, append_editions=rows)
        after, seen = catalog_state(rows)
        require(len(seen) == len(rows) and after == total + len(rows) - len(prior), "Post-append inventory mismatch")
        evidence.update(catalog_records=after, added=len(rows)-len(prior), checked_at=utc())
        RECEIPT.mkdir(parents=True, exist_ok=True)
        name = "append-" + evidence["checked_at"].replace(":", "-") + ".json"
        atomic_json(RECEIPT / name, evidence)
    if args.verify_public:
        evidence.update(verify_public(args.verify_public, rows), checked_at=utc())
        RECEIPT.mkdir(parents=True, exist_ok=True)
        atomic_json(RECEIPT / ("public-" + evidence["public_manifest_sha256"][:20] + ".json"), evidence)
    print(json.dumps(evidence,ensure_ascii=False))


if __name__ == "__main__":
    main()
