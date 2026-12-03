"""Resumable local source-span processing; research and release counters stay separate.

Run from the repository with ``python -m dataset_sources.worker --help``.
Input assets must already have acquisition evidence and an expected SHA-256.
This worker never invents copyright approval, work identity, or dialogue speakers.
"""

from __future__ import annotations

import argparse
import contextlib
from collections import Counter
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from .common import KINDS, registry
from .parse import parse, tag, xml_root
from .prepare import validate_identity
from .rights import rights_errors
from .standardebooks import verify_and_read as standardebooks_verify_and_read

VERSION = "source-span-v2-opf-spine"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = Path(__file__).with_name("worker.config.json")
STOP = False
LAST_PUBLISH = 0.0


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def local_path(value, root=None):
    root = Path(root or ROOT).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("path_outside_repository")
    return path


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text("utf-8"))
    for name in ("target_segments", "batch_records", "max_asset_bytes", "min_free_bytes",
                 "max_store_bytes", "poll_seconds", "max_attempts", "retry_base_seconds"):
        if not isinstance(config.get(name), int) or config[name] < 1:
            raise ValueError("positive_integer_required:" + name)
    if not 0 < config["min_chars"] <= config["max_chars"] <= 24000:
        raise ValueError("invalid_segment_lengths")
    if config.get("target_metric") != "validated_research_segments":
        raise ValueError("unsupported_target_metric")
    known = registry()
    if not config.get("allowed_sources") or any(s not in known for s in config["allowed_sources"]):
        raise ValueError("unknown_or_empty_source_allowlist")
    for source, policy in config["allowed_sources"].items():
        if known[source]["route"] in {"metadata", "excluded"}:
            raise ValueError("ineligible_source:" + source)
        if not policy.get("evidence_urls") or not policy.get("access_basis"):
            raise ValueError("source_evidence_required:" + source)
        if any(not u.startswith("https://") for u in policy["evidence_urls"]):
            raise ValueError("invalid_source_evidence:" + source)
        if not policy.get("allowed_rights_statuses"):
            raise ValueError("rights_status_allowlist_required:" + source)
    local_path(config["state_dir"])
    return config


def connect(state):
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(state / "segments.sqlite3", timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS records(
          record_id TEXT PRIMARY KEY, asset_sha256 TEXT NOT NULL, metadata TEXT NOT NULL,
          state TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
          next_attempt REAL NOT NULL DEFAULT 0, error TEXT, updated_at TEXT,
          valid_segments INTEGER NOT NULL DEFAULT 0, new_segments INTEGER NOT NULL DEFAULT 0,
          release_ready INTEGER NOT NULL DEFAULT 0);
        CREATE INDEX IF NOT EXISTS records_pending ON records(state,next_attempt);
        CREATE TABLE IF NOT EXISTS segments(
          sha256 TEXT PRIMARY KEY, text TEXT NOT NULL, chars INTEGER NOT NULL,
          release_ready INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS record_segments(
          record_id TEXT NOT NULL REFERENCES records(record_id),
          segment_sha256 TEXT NOT NULL REFERENCES segments(sha256),
          ordinal INTEGER NOT NULL, locator TEXT NOT NULL,
          PRIMARY KEY(record_id,ordinal));
        CREATE INDEX IF NOT EXISTS record_segments_sha ON record_segments(segment_sha256);
        CREATE TABLE IF NOT EXISTS events(
          id INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL, details TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS imports(path TEXT PRIMARY KEY, fingerprint TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS source_segments(source_id TEXT NOT NULL,
          segment_sha256 TEXT NOT NULL, release_ready INTEGER NOT NULL DEFAULT 0,
          PRIMARY KEY(source_id,segment_sha256));
        CREATE TABLE IF NOT EXISTS source_totals(source_id TEXT PRIMARY KEY,
          unique_segments INTEGER NOT NULL DEFAULT 0, benchmark_ready_segments INTEGER NOT NULL DEFAULT 0);
        INSERT OR IGNORE INTO counters VALUES('validated_research_segments',0);
        INSERT OR IGNORE INTO counters VALUES('benchmark_ready_segments',0);
    """)
    if db.execute("PRAGMA user_version").fetchone()[0] == 0:
        db.execute("INSERT OR IGNORE INTO source_segments SELECT json_extract(r.metadata,'$.source_id'),l.segment_sha256,r.release_ready FROM record_segments l JOIN records r ON r.record_id=l.record_id")
        db.execute("INSERT OR REPLACE INTO source_totals SELECT source_id,COUNT(*),SUM(release_ready) FROM source_segments GROUP BY source_id")
        db.execute("PRAGMA user_version=1")
    if db.execute("PRAGMA user_version").fetchone()[0] < 2:
        db.execute("UPDATE records SET valid_segments=(SELECT COUNT(DISTINCT segment_sha256) FROM record_segments WHERE record_id=records.record_id) WHERE state='complete'")
        db.execute("PRAGMA user_version=2")
    db.commit()
    return db


@contextlib.contextmanager
def lock(state):
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    with (state / "worker.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("worker_already_running") from exc
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()))
        stream.flush()
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def event(db, kind, details):
    db.execute("INSERT INTO events(at,kind,details) VALUES(?,?,?)",
               (utc(), kind, json.dumps(details, ensure_ascii=False)))


def validate_row(row, config):
    for field in ("record_id", "source_id", "source_url", "title", "language", "text_path", "format", "sha256", "rights_status"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError("missing_" + field)
    source = row["source_id"]
    if source not in config["allowed_sources"]:
        raise ValueError("source_not_allowlisted")
    policy = config["allowed_sources"][source]
    if row["rights_status"] not in policy["allowed_rights_statuses"]:
        raise ValueError("rights_status_not_allowlisted")
    if row.get("kind") not in KINDS:
        raise ValueError("unreviewed_or_nonliterary_kind")
    if row["format"] not in {"tei", "text", "gutenberg_text", "tei_source_span", "standardebooks_opf_spine"}:
        raise ValueError("unsupported_format")
    if not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
        raise ValueError("expected_sha256_required")
    if not row["source_url"].startswith("https://"):
        raise ValueError("https_provenance_required")
    if source in {"openguji", "gutenberg"}:
        from .openguji_corrections import excluded_record
        if excluded_record(row["record_id"], row["sha256"]):
            raise ValueError("excluded_after_edition_review")
    if source in {"kanripo", "shiqu", "openguji"}:
        if (row["format"] != "tei_source_span" or row.get("release_ready") is not False
                or not re.fullmatch(r"[a-f0-9]{40}", row.get("repo_commit", ""))
                or not re.fullmatch(r"[a-f0-9]{64}", row.get("snapshot_sha256", ""))
                or "https://creativecommons.org/licenses/by-sa/4.0/" not in row.get("item_license", {}).get("targets", [])):
            raise ValueError("licensed_edition_snapshot_required")
        receipt = local_path(row["snapshot_path"]).read_bytes()
        if sha(receipt) != row["snapshot_sha256"]:
            raise ValueError("edition_receipt_hash_mismatch")
        evidence = json.loads(receipt)
        if evidence.get("repo_commit") != row["repo_commit"] or evidence.get("file_sha256") != row["sha256"]:
            raise ValueError("edition_receipt_identity_mismatch")
    if source == "wikimedia_facsimile":
        from .wikimedia_facsimile import verify
        if (row["format"] != "tei_source_span" or row["kind"] != "prose_fiction"
                or row["language"] != "zh" or row.get("release_ready") is not False):
            raise ValueError("facsimile_reviewed_transcription_required")
        verify(row, repo_root=ROOT)
    if source == "textcourt":
        from .textcourt import verify
        if row["format"] != "tei_source_span" or row["kind"] != "stage_play" or row["language"] != "zh":
            raise ValueError("textcourt_stage_play_required")
        verify(row)
    if source == "zh_wikisource_editions":
        from .zh_wikisource_editions import verify as verify_zh_ws
        if row["format"] != "tei_source_span" or row["language"] != "zh" or row.get("release_ready") is not False:
            raise ValueError("zh_wikisource_editions_tei_required")
        verify_zh_ws(row, repo_root=ROOT)
    if source == "scp_cn_fiction":
        from .scp_cn_fiction import verify as verify_scp_cn
        if row["format"] != "tei_source_span" or row["language"] != "zh" or row.get("release_ready") is not False:
            raise ValueError("scp_cn_fiction_tei_required")
        verify_scp_cn(row, repo_root=ROOT)
    if source == "wikisource":
        from .wikisource import RIGHTS
        if (row["format"] != "tei_source_span" or row["rights_status"] != RIGHTS
                or row.get("release_ready") is not False
                or not re.fullmatch(r"[a-f0-9]{64}", row.get("snapshot_sha256", ""))
                or not row.get("snapshot_path")):
            raise ValueError("wikisource_audited_snapshot_required")
        local_path(row["snapshot_path"])
    if row["format"] == "standardebooks_opf_spine":
        if source != "standardebooks" or not re.fullmatch(r"[a-f0-9]{40}", row.get("repo_commit", "")):
            raise ValueError("standardebooks_commit_required")
        if row.get("content_tree_sha256") != row["sha256"]:
            raise ValueError("standardebooks_content_tree_sha256_required")
        if not isinstance(row.get("spine_files"), list) or not row["spine_files"]:
            raise ValueError("standardebooks_spine_manifest_required")
        if not isinstance(row.get("asset_files"), list) or not row["asset_files"]:
            raise ValueError("standardebooks_file_manifest_required")
    local_path(row["text_path"])
    return row


def enqueue(db, queue, config):
    queue = Path(queue).resolve()
    stat = queue.stat()
    fingerprint = f"{stat.st_mtime_ns}:{stat.st_size}"
    existing = db.execute("SELECT fingerprint FROM imports WHERE path=?", (str(queue),)).fetchone()
    if existing and existing[0] == fingerprint:
        return {"inserted": 0, "rejected": 0, "unchanged_queue": True}
    counts = {"inserted": 0, "rejected": 0, "unchanged_queue": False}
    with queue.open(encoding="utf-8") as stream, db:
        db.execute("BEGIN IMMEDIATE")
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = validate_row(json.loads(line), config)
                previous = db.execute("SELECT asset_sha256 FROM records WHERE record_id=?", (row["record_id"],)).fetchone()
                if previous:
                    if previous[0] != row["sha256"]:
                        raise ValueError("changed_asset_requires_new_record_id")
                    continue
                db.execute("INSERT INTO records(record_id,asset_sha256,metadata,updated_at) VALUES(?,?,?,?)",
                           (row["record_id"], row["sha256"], json.dumps(row, ensure_ascii=False), utc()))
                counts["inserted"] += 1
            except (ValueError, TypeError, KeyError) as exc:
                counts["rejected"] += 1
                event(db, "queue_rejected", {"queue": str(queue), "line": number, "reason": str(exc)[:300]})
        db.execute("INSERT OR REPLACE INTO imports VALUES(?,?)", (str(queue), fingerprint))
        event(db, "queue_import", {"queue": str(queue), **counts})
    return counts


def body_blocks(raw, row):
    if row.get("source_id") == "wikimedia_facsimile":
        from .wikimedia_facsimile import verify
        if sha(raw) != (row.get("sha256") or row.get("file_sha256")):
            raise ValueError("facsimile_transcript_digest_mismatch")
        pages = verify(row, repo_root=ROOT)["pages"]
        result = []
        previous_section = None
        for page in pages:
            new_story = page["section"] != previous_section
            if new_story and not page["break_before"]:
                raise ValueError("facsimile_story_boundary_missing")
            result.append({"locator": page["locator"], "text": page["text"], "type": "source_text",
                           "speaker": None, "break_before": page["break_before"]})
            previous_section = page["section"]
        if not result:
            raise ValueError("facsimile_transcription_has_no_verified_pages")
        return result
    if row.get("source_id") == "textcourt":
        from .textcourt import source_blocks
        return source_blocks(raw, row)
    fmt = row["format"]
    if fmt in {"tei", "text"}:
        return parse(raw, fmt, row["kind"])
    if fmt == "gutenberg_text":
        value = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        start = re.search(r"(?im)^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\*\*\*[^\n]*\n", value)
        end = re.search(r"(?im)^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\*\*\*", value)
        if not start or not end or end.start() <= start.end():
            raise ValueError("gutenberg_wrapper_markers_required")
        from .gutenberg_boundaries import decisions, reviewed_blocks
        record_id = row.get("record_id", "")
        decision = decisions().get(record_id)
        if decision:
            return reviewed_blocks(raw, record_id, decision, value, start.end(), end.start())
        value = value[start.end():end.start()]
        # Plain text plays stay source spans; no guessed screenplay attribution.
        return [{"locator": f"body/paragraph[{i}]", "type": "source_text", "speaker": None,
                 "text": " ".join(p.split())} for i, p in enumerate(re.split(r"\n\s*\n", value)) if p.strip()]
    root = xml_root(raw)
    if row.get("unit_xml_id"):
        roots = [e for e in root.iter() if e.get("{http://www.w3.org/XML/1998/namespace}id") == row["unit_xml_id"]]
        if len(roots) != 1:
            raise ValueError("unit_xml_id_missing_or_ambiguous")
        root = roots[0]
    def top_bodies(node):
        found = []
        for child in node:
            t = tag(child)
            if t == "body":
                found.append(child)
            elif t != "floatingText":
                found.extend(top_bodies(child))
        return found

    bodies = top_bodies(root)
    if len(bodies) != 1:
        raise ValueError("exactly_one_body_required")
    output = []
    chapter_sources = Counter(node.get("corresp") for node in bodies[0].iter() if tag(node) == "div") if row["source_id"] in {"shiqu", "openguji", "zh_wikisource_editions"} else {}

    def visit(node, locator):
        # Apparatus is excluded explicitly; nested text is never counted twice.
        if tag(node) in {"note", "castList", "fw", "figure"}:
            return
        if row["source_id"] in {"shiqu", "openguji", "zh_wikisource_editions"} and tag(node) == "div":
            locator = node.get("corresp")
            wiki_revision = re.match(r"^https://zh\.wikisource\.org/w/index\.php\?(?:[^#]*&)?oldid=[1-9]\d*(?:&|$)", locator or "")
            open_guji_commit = (row["source_id"] == "openguji" and locator and
                                locator.startswith(f"https://github.com/open-guji/book-text/blob/{row['repo_commit']}/"))
            if not (wiki_revision or open_guji_commit):
                raise ValueError(row["source_id"] + "_revision_locator_required")
            if chapter_sources[locator] > 1:
                section = node.get("n")
                if not section:
                    raise ValueError("chapter_id_required_for_shared_source_page")
                locator += "#section=" + quote(section, safe="")
        elif row["source_id"] == "scp_cn_fiction" and tag(node) == "div":
            locator = node.get("corresp")
            if not (locator and locator.startswith("https://scp-wiki-cn.wikidot.com/")):
                raise ValueError("scp_cn_fiction_source_locator_required")
        if tag(node) in {"p", "l", "ab", "head", "stage", "speaker"}:
            if row["source_id"] in {"wikisource", "kanripo"}:
                locator = node.get("corresp")
                if not locator:
                    raise ValueError(row["source_id"] + "_source_locator_required")
            value = " ".join("".join(node.itertext()).split())
            if value:
                output.append({"locator": locator, "text": value, "type": "source_text", "speaker": None})
            return
        if node.text and node.text.strip():
            output.append({"locator": locator + "/text()", "text": " ".join(node.text.split()), "type": "source_text", "speaker": None})
        for i, child in enumerate(node):
            visit(child, f"{locator}/{tag(child)}[{i}]")
            if child.tail and child.tail.strip():
                output.append({"locator": f"{locator}/tail[{i}]", "text": " ".join(child.tail.split()), "type": "source_text", "speaker": None})

    visit(bodies[0], "body")
    if not output:
        raise ValueError("empty_body")
    return output


def quality(value, min_chars):
    if len(value) < min_chars:
        return "short_segment"
    if "\ufffd" in value or any(unicodedata.category(c) == "Cc" and c not in "\n\t" for c in value):
        return "invalid_characters"
    visible = [c for c in value if not c.isspace()]
    if not visible or sum(c.isalpha() for c in visible) / len(visible) < 0.55:
        return "low_letter_ratio"
    if len(set(visible)) < 12:
        return "low_character_diversity"
    return None


def segment(blocks, min_chars=500, max_chars=2400):
    """Non-overlapping exact spans of normalized source blocks, no rewriting.

    Long blocks split at a nearby sentence/space boundary. Each span records the
    normalized block locator and offsets; windows never overlap to inflate counts.
    """
    pending, locators, size = [], [], 0
    for block in blocks:
        if pending and block.get("break_before"):
            yield " ".join(pending), locators
            pending, locators, size = [], [], 0
        value = block["text"]
        offset = 0
        while offset < len(value):
            room = max_chars - size - bool(pending)
            if room < min_chars and pending:
                yield " ".join(pending), locators
                pending, locators, size = [], [], 0
                continue
            end = min(len(value), offset + room)
            if end < len(value):
                candidates = list(re.finditer(r"[.!?。！？]\s*|\s+", value[offset:end]))
                boundary = next((m.end() for m in reversed(candidates) if m.end() >= room // 2), None)
                if boundary:
                    end = offset + boundary
            part = value[offset:end].strip()
            if part:
                pending.append(part)
                locators.append({"block": block["locator"], "start": offset, "end": end})
                size += len(part) + (len(pending) > 1)
            offset = end
            if size >= max_chars * 0.8:
                yield " ".join(pending), locators
                pending, locators, size = [], [], 0
    if pending:
        yield " ".join(pending), locators


def rights_identity_approved(row):
    reviewed = dict(row)
    reviewed["rights"] = row.get("rights", {})
    if reviewed["rights"].get("asset_sha256") != row["sha256"]:
        return False
    try:
        validate_identity(reviewed)
    except ValueError:
        return False
    return not rights_errors(reviewed, registry()[row["source_id"]])


def process_record(db, record, config, *, within_transaction=False):
    row = json.loads(record["metadata"])
    path = local_path(row["text_path"])
    if row["source_id"] == "wikisource":
        from .wikisource import verify_row
        blocks = body_blocks(verify_row(row, ROOT, config["max_asset_bytes"]), row)
    elif row["format"] == "standardebooks_opf_spine":
        blocks = standardebooks_verify_and_read(row, ROOT, config["max_asset_bytes"])
    else:
        if not path.is_file() or path.stat().st_size > config["max_asset_bytes"]:
            raise ValueError("missing_or_oversize_asset")
        raw = path.read_bytes()
        if sha(raw) != row["sha256"]:
            raise ValueError("asset_sha256_mismatch")
        blocks = body_blocks(raw, row)
    rights_review_complete = rights_identity_approved(row)
    # Source-span QC cannot certify emotion annotations, canonical work identity,
    # leakage-controlled splits, or benchmark suitability. A separate reviewed
    # benchmark release pipeline owns that decision; this counter remains zero.
    ready = False
    accepted, rejected = [], {}
    for value, locators in segment(blocks, config["min_chars"], config["max_chars"]):
        reason = quality(value, config["min_chars"])
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            fingerprint = sha(unicodedata.normalize("NFKC", " ".join(value.split())).casefold().encode())
            accepted.append((fingerprint, value, locators))
    complete_short_facsimile = (row["source_id"] == "wikimedia_facsimile" and bool(blocks)
                               and set(rejected) == {"short_segment"})
    if not accepted and not complete_short_facsimile:
        raise ValueError("no_quality_segments:" + json.dumps(rejected))
    new = promoted = 0
    if within_transaction and not db.in_transaction:
        raise ValueError("open_transaction_required")
    with contextlib.nullcontext() if within_transaction else db:
        db.execute("INSERT OR IGNORE INTO source_totals(source_id) VALUES(?)", (row["source_id"],))
        for ordinal, (fingerprint, value, locator) in enumerate(accepted):
            prior = db.execute("SELECT release_ready FROM segments WHERE sha256=?", (fingerprint,)).fetchone()
            if not prior:
                db.execute("INSERT INTO segments VALUES(?,?,?,?)", (fingerprint, value, len(value), int(ready)))
                new += 1
                promoted += int(ready)
            elif ready and not prior[0]:
                db.execute("UPDATE segments SET release_ready=1 WHERE sha256=?", (fingerprint,))
                promoted += 1
            db.execute("INSERT INTO record_segments VALUES(?,?,?,?)", (row["record_id"], fingerprint, ordinal, json.dumps(locator)))
            source_prior = db.execute("SELECT release_ready FROM source_segments WHERE source_id=? AND segment_sha256=?", (row["source_id"], fingerprint)).fetchone()
            if not source_prior:
                db.execute("INSERT INTO source_segments VALUES(?,?,?)", (row["source_id"], fingerprint, int(ready)))
                db.execute("UPDATE source_totals SET unique_segments=unique_segments+1,benchmark_ready_segments=benchmark_ready_segments+? WHERE source_id=?", (int(ready), row["source_id"]))
            elif ready and not source_prior[0]:
                db.execute("UPDATE source_segments SET release_ready=1 WHERE source_id=? AND segment_sha256=?", (row["source_id"], fingerprint))
                db.execute("UPDATE source_totals SET benchmark_ready_segments=benchmark_ready_segments+1 WHERE source_id=?", (row["source_id"],))
        db.execute("UPDATE counters SET value=value+? WHERE name='validated_research_segments'", (new,))
        db.execute("UPDATE counters SET value=value+? WHERE name='benchmark_ready_segments'", (promoted,))
        linked = db.execute("SELECT COUNT(DISTINCT segment_sha256) FROM record_segments WHERE record_id=?", (row["record_id"],)).fetchone()[0]
        db.execute("UPDATE records SET state='complete',updated_at=?,valid_segments=?,new_segments=?,release_ready=?,error=NULL WHERE record_id=?",
                   (utc(), linked, new, int(ready), row["record_id"]))
        event(db, "record_complete", {"record_id": row["record_id"], "valid_segments": linked, "new_unique_segments": new, "quality_rejections": rejected, "rights_identity_review_complete": rights_review_complete, "release_ready": ready})
    return new


def language_codes(metadata):
    aliases = {"zho": "zh", "chi": "zh", "eng": "en", "deu": "de", "jpn": "ja"}
    raw = metadata.get("languages") or re.split(r"[;,]", metadata.get("language_raw") or metadata.get("language") or "und")
    if isinstance(raw, str):
        raw = re.split(r"[;,]", raw)
    return list(dict.fromkeys(aliases.get(code, code) for value in raw
                             if (code := value.strip().lower().replace("_", "-").split("-")[0]))) or ["und"]


def snapshot(db, state, config, phase="idle", detail=None, force_publish=False):
    global LAST_PUBLISH
    counts = dict(db.execute("SELECT name,value FROM counters"))
    states = dict(db.execute("SELECT state,COUNT(*) FROM records GROUP BY state"))
    result = {"schema_version": "1.0", "updated_at": utc(), "pid": os.getpid(), "phase": phase,
              "segmentation_version": VERSION, "target_metric": config["target_metric"],
              "target_segments": config["target_segments"], **counts, "records": states,
              "target_reached": counts["validated_research_segments"] >= config["target_segments"],
              "metric_note": "Distinct quality-passed normalized source spans; not unique works, human emotion labels, or benchmark release approval.",
              "detail": detail}
    atomic_json(Path(state) / "status.json", result)
    if config.get("stats_path") and (force_publish or time.monotonic() - LAST_PUBLISH > 30 or phase in {"target_reached", "stopped"}):
        records = {}
        sources = {}
        languages = {}
        for record in db.execute("SELECT record_id,state,valid_segments,new_segments,release_ready,metadata FROM records"):
            metadata = json.loads(record["metadata"])
            record_languages = language_codes(metadata)
            for index, language in enumerate(record_languages):
                totals = languages.setdefault(language, {"records": 0, "processed_records": 0,
                    "valid_segment_links": 0, "unique_segments_first_seen": 0})
                totals["records"] += 1
                if record["state"] == "complete":
                    totals["processed_records"] += 1
                    totals["valid_segment_links"] += record["valid_segments"]
                    if index == 0:
                        totals["unique_segments_first_seen"] += record["new_segments"]
            source = metadata["source_id"]
            aggregate = sources.setdefault(source, {"records": 0, "processed_records": 0, "valid_segment_links": 0, "unique_segments_first_seen": 0, "benchmark_ready_records": 0})
            aggregate["records"] += 1
            if record["state"] == "complete":
                aggregate["processed_records"] += 1
                aggregate["valid_segment_links"] += record["valid_segments"]
                aggregate["unique_segments_first_seen"] += record["new_segments"]
                aggregate["benchmark_ready_records"] += record["release_ready"]
            records[record["record_id"]] = {"state": record["state"]}
            if record["state"] == "complete":
                records[record["record_id"]].update({"valid_segments": record["valid_segments"], "valid_segment_count": record["valid_segments"], "new_unique_segments": record["new_segments"], "benchmark_ready": bool(record["release_ready"]), "benchmark_ready_segments": record["valid_segments"] if record["release_ready"] else 0})
        for source, unique, approved in db.execute("SELECT source_id,unique_segments,benchmark_ready_segments FROM source_totals"):
            sources[source].update({"validated_research_segments": unique, "valid_segment_count": unique, "benchmark_ready_segments": approved})
        atomic_json(local_path(config["stats_path"]), {**result, "target": config["target_segments"], "progress": min(1, counts["validated_research_segments"] / config["target_segments"]), "per_source": sources, "per_language": languages,
            "language_metric_note": "Versions and segment links can belong to multiple languages; never sum links as global unique segments. First-seen contribution is attributed to the primary catalog language only, not a language detector or an independent-work count.", "records": records})
        LAST_PUBLISH = time.monotonic()
    return result


def quota_reason(state, config):
    state = Path(state)
    if shutil.disk_usage(state).free < config["min_free_bytes"]:
        return "minimum_free_disk_reserve"
    used = sum(p.stat().st_size for p in state.glob("segments.sqlite3*"))
    if used >= config["max_store_bytes"]:
        return "maximum_store_bytes"
    return None


def refresh_local_catalog(db, state, config):
    """Local audited inventories only: no network, OCR inclusion, or rights upgrades."""
    refresh = config.get("local_refresh", {})
    if not refresh.get("enabled"):
        return
    marker = Path(state) / "refresh-status.json"
    previous = json.loads(marker.read_text("utf-8")) if marker.exists() else {}
    if time.time() < previous.get("next_attempt", 0):
        return
    from .explorer_data.build_catalog import build_catalog
    from .worker_bootstrap import bootstrap
    try:
        catalog_dir = local_path(refresh["catalog_dir"])
        build_catalog(ROOT, catalog_dir)
        output = local_path(refresh["queue"])
        report = bootstrap(catalog_dir / "catalog.sqlite", output, config)
        enqueue(db, output, config)
        atomic_json(marker, {"updated_at": utc(), "status": "complete", "report": report,
                             "next_attempt": time.time() + refresh.get("interval_seconds", 21600)})
    except (ValueError, OSError, sqlite3.Error) as exc:
        attempts = previous.get("attempts", 0) + 1
        delay = min(86400, config["retry_base_seconds"] * 2 ** min(attempts - 1, 12))
        atomic_json(marker, {"updated_at": utc(), "status": "retry", "error": str(exc)[:500],
                             "attempts": attempts, "next_attempt": time.time() + delay})
        with db:
            event(db, "local_refresh_failed", {"reason": str(exc)[:500], "retry_seconds": delay})


def tick(db, state, config):
    refresh_local_catalog(db, state, config)
    for queue in config.get("queues", []):
        path = local_path(queue)
        if path.exists():
            enqueue(db, path, config)
    total = db.execute("SELECT value FROM counters WHERE name='validated_research_segments'").fetchone()[0]
    if total >= config["target_segments"]:
        return snapshot(db, state, config, "target_reached")
    quota = quota_reason(state, config)
    if quota:
        return snapshot(db, state, config, "quota_paused", quota)
    records = db.execute("SELECT * FROM records WHERE state IN ('pending','retry') AND next_attempt<=? ORDER BY rowid LIMIT ?",
                         (time.time(), config["batch_records"])).fetchall()
    if records:
        snapshot(db, state, config, "processing", {"batch_records": len(records)})
    for record in records:
        if STOP:
            break
        try:
            process_record(db, record, config)
        except (ValueError, OSError, UnicodeError) as exc:
            attempts = record["attempts"] + 1
            # Only transient I/O failures retry; bad assets/metadata need review.
            retry = isinstance(exc, OSError) and attempts < config["max_attempts"]
            state_name = "retry" if retry else "rejected"
            delay = min(86400, config["retry_base_seconds"] * 2 ** min(attempts - 1, 12))
            with db:
                db.execute("UPDATE records SET state=?,attempts=?,next_attempt=?,error=?,updated_at=? WHERE record_id=?",
                           (state_name, attempts, time.time() + delay, str(exc)[:500], utc(), record["record_id"]))
                event(db, "record_failed", {"record_id": record["record_id"], "state": state_name, "reason": str(exc)[:500]})
        total = db.execute("SELECT value FROM counters WHERE name='validated_research_segments'").fetchone()[0]
        if total >= config["target_segments"] or quota_reason(state, config):
            break
    return snapshot(db, state, config, "idle" if records else "waiting_for_candidates")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("once")
    commands.add_parser("run").add_argument("--until-target", action="store_true", help="run already stops successfully at the configured target")
    commands.add_parser("status")
    imp = commands.add_parser("enqueue")
    imp.add_argument("queue")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    state = local_path(config["state_dir"])
    if args.command == "status":
        path = state / "status.json"
        print(path.read_text("utf-8") if path.exists() else json.dumps({"phase": "not_started"}))
        return 0
    if args.command == "enqueue":
        # Queue imports are serialized in SQLite and can run beside the single consumer.
        with contextlib.closing(connect(state)) as db:
            print(json.dumps(enqueue(db, args.queue, config)))
        return 0
    with lock(state), contextlib.closing(connect(state)) as db:
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        while not STOP:
            status = tick(db, state, config)
            print(json.dumps(status, ensure_ascii=False), flush=True)
            if args.command == "once" or status["target_reached"]:
                break
            pending = db.execute("SELECT COUNT(*) FROM records WHERE state='pending' OR (state='retry' AND next_attempt<=?)", (time.time(),)).fetchone()[0]
            delay = 0.2 if pending and status["phase"] != "quota_paused" else config["poll_seconds"]
            deadline = time.monotonic() + delay
            while not STOP and time.monotonic() < deadline:
                time.sleep(min(1, max(0, deadline - time.monotonic())))
        snapshot(db, state, config, "stopped" if STOP else status["phase"], force_publish=True)
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return 0


def stop(_signum, _frame):
    global STOP
    STOP = True


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        print(json.dumps({"phase": "error", "error": str(exc)}), file=sys.stderr)
        raise SystemExit(2)
