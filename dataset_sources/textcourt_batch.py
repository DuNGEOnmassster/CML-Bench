"""Offline one-batch intake. Run python3 -m dataset_sources.textcourt_batch [--production]."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import fcntl
import json
from pathlib import Path
import sqlite3
import tempfile
import unicodedata
from xml.parsers import expat
from xml.etree import ElementTree as ET

from . import textcourt as tc
from . import worker
from .explorer_data.build_catalog import build_catalog, jsonl, make_record
from .worker_bootstrap import bootstrap

ROOT = worker.ROOT
BASE = tc.INTAKE
QC = BASE / "batch-qc"
CATALOG = ROOT / "dataset_sources/work/corpus/explorer"
SITE = ROOT / "dataset_sources/explorer/public/data/catalog"
MANIFEST = CATALOG.parent / "manifests/textcourt-drama.jsonl"
RESULT = BASE / "production-result.json"


def load(path):
    return json.loads(path.read_bytes())


def jsonlines(path, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    if path.exists() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def independent_pages(xml, pin):
    """Independent SAX replay of the source byte stream, including nested milestone tails."""
    pages = {}
    parser = expat.ParserCreate(namespace_separator="|")
    active = False
    folio = None
    line = None

    def start(tag, attrs):
        nonlocal active, folio, line
        tag = tag.split("|")[-1]
        if tag == "body":
            active = True
        if active and tag == "pb":
            folio, line = attrs["n"], None
        if active and tag == "lb":
            line = int(attrs["n"])

    def end(tag):
        nonlocal active
        if tag.endswith("|body"):
            active = False

    def chars(s):
        if active and line is not None and pin["first_lb"] <= line <= pin["last_lb"]:
            pages.setdefault(folio, {}).setdefault(line, []).append(s)

    parser.StartElementHandler, parser.EndElementHandler, parser.CharacterDataHandler = start, end, chars
    parser.Parse(xml, True)
    return {f: "".join(tc.METER.sub("", "".join("".join(parts).split())) for parts in lines.values())
            for f, lines in pages.items()}


def compare(db, row, config):
    code = tc.record_code(row)
    raw = worker.local_path(row["text_path"]).read_bytes()
    pin = tc.reviewed()[code]
    adapter = tc.unit_adapter(pin)
    receipt = tc.verify(row)
    blocks = worker.body_blocks(raw, row)
    if adapter:
        pages = adapter.independent_pages(raw, code, pin)
        tc.require(list(pages) == [b["locator"] for b in blocks], "performance unit locator order")
    else:
        original = independent_pages(raw, pin)
        pages = {b["locator"]: original[p["folio"]] for b, p in zip(blocks, receipt["source_members"], strict=True)}
    previous = (0, 0)
    index = {loc: i for i, loc in enumerate(pages)}
    spans = []
    for ordinal, digest, locator, stored in db.execute("""
        SELECT r.ordinal,r.segment_sha256,r.locator,s.text FROM record_segments r JOIN segments s
        ON s.sha256=r.segment_sha256 WHERE r.record_id=? ORDER BY r.ordinal""", (row["record_id"],)):
        pieces = []
        refs = json.loads(locator)
        tc.require(not any(blocks[index[r["block"]]].get("break_before") for r in refs[1:]),
                   "research span crosses a performance unit boundary")
        for ref in refs:
            page = pages[ref["block"]]
            a, b = ref["start"], ref["end"]
            i = index[ref["block"]]
            tc.require(previous <= (i, a) and 0 <= a < b <= len(page), "overlapping or invalid offsets")
            previous = (i, b)
            pieces.append(page[a:b].strip())
        value = " ".join(pieces)
        normalized = unicodedata.normalize("NFKC", " ".join(value.split())).casefold()
        tc.require(digest == worker.sha(normalized.encode()) and
                   normalized == unicodedata.normalize("NFKC", " ".join(stored.split())).casefold()
                   and config["min_chars"] <= len(value) <= config["max_chars"]
                   and tc.chinese(value) / len(value) > .65, "worker segment/source replay")
        spans.append(dict(ordinal=ordinal, sha256=digest, characters=len(value),
                          chinese_characters=tc.chinese(value), source_offsets=refs))
    tc.require(spans and all(pages[b["locator"]] == b["text"] for b in blocks), "whole-body replay")
    return spans


def import_rows(db, queue, config):
    """Use one writer transaction. No pending row is exposed to the resident worker."""
    inserted = 0
    with db:
        db.execute("BEGIN IMMEDIATE")
        for row in queue:
            worker.validate_row(row, config)
            rid = row["record_id"]
            existing = db.execute("SELECT * FROM records WHERE record_id=?", (rid,)).fetchone()
            if existing:
                tc.require(existing["asset_sha256"] == row["sha256"] and existing["state"] == "complete"
                           and json.loads(existing["metadata"]) == row, "existing worker record differs: " + rid)
                continue
            db.execute("INSERT INTO records(record_id,asset_sha256,metadata,updated_at) VALUES(?,?,?,?)",
                       (rid, row["sha256"], json.dumps(row, ensure_ascii=False), worker.utc()))
            record = db.execute("SELECT * FROM records WHERE record_id=?", (rid,)).fetchone()
            inserted += worker.process_record(db, record, config, within_transaction=True)
            compare(db, row, config)
    return inserted


def corpus_count(db):
    return db.execute("SELECT value FROM counters WHERE name='validated_research_segments'").fetchone()[0]


def preflight(config):
    cp = load(BASE / "checkpoint.json")["items"]
    editions = []
    codes = [r["script"] for r in load(RESULT)["records"]] if RESULT.exists() else list(tc.reviewed())
    for code in codes:
        pin = tc.reviewed()[code]
        item = cp[code]
        expected = "cached_partial_or_unknown_extent" if pin.get("layout") == "qing-excerpt-units" else "cached_pending_editorial_review"
        tc.require(item["status"] == expected
                   and all(item[k] == pin[k] for k in ("xml_sha256", "metadata_sha256", "version_doi")), "intake checkpoint")
        receipt, rec = tc.edition(code)
        worker.atomic_json(worker.local_path(rec["snapshot_path"]), receipt)
        tc.require(item["producer_and_contributors"] == receipt["contributors"]
                   and item["xml_url"] == receipt["xml_url"] and item["physical_source"] == receipt["holdings"],
                   "checkpoint credit or physical source")
        editions.append(rec)
    tc.require(len({r["id"] for r in editions}) == len(editions) == len({r["normalized_body_sha256"] for r in editions}),
               "duplicate edition identity or edition body")
    QC.mkdir(exist_ok=True)
    build_catalog(ROOT, QC / "catalog", append_editions=editions)
    file = QC / "worker-queue.jsonl"
    counts = bootstrap(QC / "catalog/catalog.sqlite", file, config)
    tc.require(counts["queued"] == len(editions) and counts["skipped"] == 0, "worker bootstrap")
    queue = list(jsonl(file))
    tc.require({r["record_id"] for r in queue} == {r["id"] for r in editions}, "isolated catalog contents")
    with closing(worker.connect(QC / "worker")) as db:
        import_rows(db, queue, config)
        size = corpus_count(db)
        spans = {r["record_id"]: compare(db, r, config) for r in queue}
        tc.require(import_rows(db, queue, config) == 0 and size == corpus_count(db), "replay is not idempotent")
        tc.require(size == len({s["sha256"] for rows in spans.values() for s in rows}), "isolated distinct count")
    report = dict(at=worker.utc(), source=tc.SOURCE, isolated_unique=size, rerun_new_segments=0,
                  source_replay="independent XML SAX replay of pinned page and line intervals",
                  min_chars=config["min_chars"], max_chars=config["max_chars"], records=spans)
    worker.atomic_json(QC / "verified.json", report)
    jsonlines(QC / "source-manifest.jsonl", editions)
    return editions, queue, report


def remainder(selected):
    index = load(BASE / "discovery-index.json")["entries"]
    cp = load(BASE / "checkpoint.json")
    families = {c.split("_")[0] for c in selected}
    rows = []
    for entry in index:
        code = entry["code"]
        if code in selected:
            continue
        rec = cp["items"].get(code, {})
        state = rec.get("status", "awaiting_cache")
        if state == "cached_pending_editorial_review":
            if entry["play_family"] in families:
                state = "another_version_of_selected_family"
            elif rec.get("markup_to_review"):
                state = "apparatus_review"
            elif rec.get("transcript_body_nonspace_characters_before_review", 0) < 500:
                state = "below_minimum_before_scope_review"
            else:
                state = "performance_scope_review"
        rows.append(dict(code=code, status=state, version_doi=rec.get("version_doi"), item_url=entry["url"]))
    return dict(checkpoint_at=cp["run_at"], indexed=len(index), remaining=len(rows), contribution=0,
                by_status=dict(Counter(r["status"] for r in rows)), entries=rows)


def metadata_editions(accepted):
    checkpoint = load(BASE / "checkpoint.json")["items"]
    result = []
    groups = {}
    by_code = {}
    for code, item in sorted(checkpoint.items()):
        if not item.get("xml_sha256"):
            continue
        metadata = (BASE / code / "article.json").read_bytes()
        raw = (BASE / code / (code + ".xml")).read_bytes()
        tc.require(worker.sha(metadata) == item["metadata_sha256"] and worker.sha(raw) == item["xml_sha256"],
                   "catalog source hash " + code)
        article = json.loads(metadata)
        root = ET.fromstring(raw)
        body = root.find("t:text/t:body",tc.NS)
        tc.require(body is not None, "catalog XML body " + code)
        normalized = "".join(unicodedata.normalize("NFKC","".join(body.itertext())).split())
        body_hash = worker.sha(normalized.encode())
        groups.setdefault(body_hash, []).append(code)
        if code in accepted:
            continue
        key = f"{code}@{article['id']}.v1"
        tc.require(item["version_doi"] == "https://doi.org/" + article["doi"] and article["group_id"] == 57968,
                   "catalog identifier " + code)
        if item["status"] == "cached_partial_or_unknown_extent":
            reason = "牛津记录本版为选本或收录范围待核。可查来源 XML 及其版本说明。"
        elif item["transcript_body_nonspace_characters_before_review"] < 500:
            reason = "本版较短，本次未取得符合研究长度与范围要求的选段。"
        elif item.get("markup_to_review"):
            reason = "本版带有校改或缺文等标记，本次保留来源，待核可连续引用的表演正文。"
        else:
            reason = "已核实牛津的固定电子版本。本次未将此版本计入研究片段，可前往来源查阅。"
        desc = root.find("t:teiHeader/t:fileDesc", tc.NS)
        authors = [tc.label(n) for n in desc.findall('t:sourceDesc//t:author[@xml:lang="zh"]',tc.NS)]
        result.append(make_record(tc.SOURCE, key, title=item["title"], author=" / ".join(authors), language="zh",
                     category="stage_play", worker_category=None, catalog_only=True, file_sha256=item["xml_sha256"],
                     source_url=item["version_doi"], rights_status="reviewed", valid_segment_count=0,
                     provider_text_url=item["xml_url"],
                     segment_count_status="catalog_only", quality_notice=reason,
                     evidence_urls=[item["item_url"], item["source_url"], item["license_url"]]))
        by_code[code] = result[-1]
    for codes in groups.values():
        if len(codes) > 1:
            for code in codes:
                if code in by_code:
                    others = [other for other in codes if other != code]
                    record = by_code[code]
                    record["quality_notice"] = ("本版与 " + "、".join(others)
                        + " 的 XML 正文在统一字符形式及空白后完全一致。各版本书目及出处分别保留。")
                    record["evidence_urls"].extend(checkpoint[other]["version_doi"] for other in others)
    return result


def production(config, editions, queue, qc):
    state = worker.local_path(config["state_dir"])
    before_file = QC / "production-baseline.json"
    if RESULT.is_file():
        # Replaying a finished batch verifies its pinned IDs without touching later intakes or publication.
        prior = load(RESULT)
        previous = {r["record_id"]: r for r in prior["records"]}
        tc.require(previous.keys() == {r["record_id"] for r in queue}, "saved batch membership differs")
        with closing(sqlite3.connect(f"file:{state / 'segments.sqlite3'}?mode=ro", uri=True)) as db, closing(
                sqlite3.connect(f"file:{CATALOG / 'catalog.sqlite'}?mode=ro", uri=True)) as catalog:
            for row, rec in zip(queue, sorted(editions, key=lambda e: e["id"]), strict=True):
                rid = row["record_id"]
                dbrow = db.execute("SELECT state,asset_sha256 FROM records WHERE record_id=?", (rid,)).fetchone()
                catrow = catalog.execute("SELECT record_json FROM records WHERE id=?", (rid,)).fetchone()
                tc.require(dbrow == ("complete", row["sha256"]) and catrow and json.loads(catrow[0]) == rec
                           and compare(db, row, config) == qc["records"][rid], "saved production result differs")
        print("Reused completed production batch. New writes: 0.", flush=True)
        return prior
    with closing(worker.connect(state)) as db:
        known = {r[0] for r in db.execute("SELECT record_id FROM records WHERE record_id GLOB 'textcourt:*'")}
        wanted = {r["record_id"] for r in queue}
        tc.require(known <= wanted, "concurrent source intake has additional editions")
        old_manifest = [r for r in jsonl(MANIFEST) if not r.get("catalog_only")]
        by_id = {r["id"]: r for r in editions}
        tc.require(all(by_id.get(r["id"]) == r for r in old_manifest), "concurrent source manifest")
        if not before_file.exists():
            public = load(SITE / "manifest.json")
            with closing(sqlite3.connect(f"file:{CATALOG / 'catalog.sqlite'}?mode=ro", uri=True)) as con:
                count = con.execute("SELECT count(*) FROM records").fetchone()[0]
                catalog_source_ids = {r[0] for r in con.execute(
                    "SELECT id FROM records WHERE source_id='textcourt' AND json_extract(record_json,'$.catalog_only') IS NOT 1")}
            tc.require(catalog_source_ids <= wanted, "concurrent catalog additions")
            worker.atomic_json(before_file, dict(validated_research_segments=corpus_count(db), catalog_records=count,
                chinese_reading_editions=public["coverage"]["chinese_fulltexts"], existing_worker_ids=sorted(known),
                existing_catalog_ids=sorted(catalog_source_ids), public_manifest_sha256=worker.sha((SITE / "manifest.json").read_bytes())))
        before = load(before_file)
        import_rows(db, queue, config)
        records = []
        for row in queue:
            rid = row["record_id"]
            spans = compare(db, row, config)
            tc.require(spans == qc["records"][rid], "production replay differs from isolation")
            valid, new = db.execute("SELECT valid_segments,new_segments FROM records WHERE record_id=?", (rid,)).fetchone()
            receipt = tc.verify(row)
            records.append(dict(record_id=rid, script=receipt["script"], title=receipt["title"],
                                version_doi=receipt["version_doi"], xml_sha256=receipt["xml_sha256"],
                                metadata_sha256=receipt["metadata_sha256"], text_scope=receipt["edition_scope"],
                                valid_segments=valid, new_global_segments=0 if rid in before["existing_worker_ids"] else new,
                                receipt=by_id[rid]["snapshot_path"]))
        after_count = corpus_count(db)
        # Publish worker metrics without changing the resident worker's local status file.
        worker.snapshot(db, QC, config, phase="verified_batch", force_publish=True)
    catalog_rows = [*editions, *metadata_editions(tc.reviewed())]
    jsonlines(MANIFEST, catalog_rows)
    summary = build_catalog(ROOT, CATALOG, append_editions=catalog_rows)
    report = load(RESULT) if RESULT.exists() else {}
    report.update(source="Oxford TEXTCOURT", at=worker.utc(), before=before, after={
        "validated_research_segments": after_count, "catalog_records": summary["catalog_records"],
        "chinese_reading_editions": report.get("after", {}).get("chinese_reading_editions")},
        transferred_global_segments=sum(r["new_global_segments"] for r in records),
        records=records, qc=str((QC / "verified.json").relative_to(ROOT)),
        manifest=str(MANIFEST.relative_to(ROOT)), remaining_queue=remainder(set(tc.reviewed())))
    report.setdefault("publication", {"status": "pending_public_export_and_anonymous_checks"})
    worker.atomic_json(RESULT, report)
    return report


def main():
    global QC, RESULT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()
    with (BASE / "batch-import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if RESULT.is_file() and {r["script"] for r in load(RESULT)["records"]} != set(tc.reviewed()):
            pins_hash = worker.sha(json.dumps(tc.reviewed(), sort_keys=True, ensure_ascii=False).encode())
            QC = BASE / "batches" / pins_hash[:20]
            QC.mkdir(exist_ok=True, parents=True)
            RESULT = QC / "production-result.json"
        config = worker.load_config()
        tc.require((config["min_chars"], config["max_chars"]) == (500, 2400), "segmentation limits")
        editions, queue, qc = preflight(config)
        print("Isolated editions:", len(editions), "unique segments:", qc["isolated_unique"], flush=True)
        if args.production:
            report = production(config, editions, queue, qc)
            print("Production:", report["transferred_global_segments"], report["after"])


if __name__ == "__main__":
    main()
