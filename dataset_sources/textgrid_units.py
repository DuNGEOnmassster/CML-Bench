"""Materialize explicitly selected TextGrid work units without relaxing asset limits.

The official ZIP, source manifest and author XML are verified before a single
provider-marked TEI unit is serialized. This is XML extraction, never rewriting.
Run from the repository; at most ten explicitly named units per audit batch.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from .parse import xml_root

NS = "{http://www.tei-c.org/ns/1.0}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
SOURCE_URL = "https://textgridlab.org/download/digitale-bibliothek/literatur-nur-texte-2.zip"
EVIDENCE_URL = "https://textgridrep.de/browse/47bv7.0"


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic_write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def extract_unit(root, entry):
    matches = [e for e in root.iter() if e.get(XML_ID) == entry["xml_id"]]
    if len(matches) != 1 or matches[0].tag != NS + "TEI":
        raise ValueError("unit_missing_or_ambiguous")
    work = matches[0]
    header = work.find(NS + "teiHeader")
    if header is None or header.get("n") != "work:yes":
        raise ValueError("provider_work_marker_required")
    title = header.find(f"{NS}fileDesc/{NS}titleStmt/{NS}title")
    if title is None or " ".join("".join(title.itertext()).split()) != entry["title"]:
        raise ValueError("unit_title_mismatch")
    if work.get("n") != entry["collection_path"]:
        raise ValueError("unit_collection_path_mismatch")
    bodies = list(work.iter(NS + "body"))
    if len(bodies) != 1 or len(list(work.iter(NS + "TEI"))) != 1:
        raise ValueError("exactly_one_work_body_required")
    if not any(e.get("target", "").startswith("http://creativecommons.org/licenses/by/3.0/de/")
               for e in header.iter(NS + "ref")):
        raise ValueError("item_license_evidence_required")
    normalized = " ".join("".join(bodies[0].itertext()).split())
    if digest(normalized.encode()) != entry["normalized_body_sha256"]:
        raise ValueError("manifest_body_hash_mismatch")
    unit = copy.deepcopy(work)
    unit.tail = None  # Sibling indentation is outside this work.
    raw = ET.tostring(unit, encoding="utf-8", xml_declaration=True)
    reparsed = xml_root(raw)
    body = reparsed.find(f"{NS}text/{NS}body")
    if body is None or " ".join("".join(body.itertext()).split()) != normalized:
        raise ValueError("serialization_changed_body")
    return raw


def materialize(repo_root, keys):
    from .explorer_data.build_catalog import textgrid_worker_category

    repo_root = Path(repo_root).resolve()
    if not 1 <= len(keys) <= 10 or len(set(keys)) != len(keys):
        raise ValueError("require_one_to_ten_distinct_explicit_unit_keys")
    if shutil.disk_usage(repo_root).free - len(keys) * 30_000_000 < 15_000_000_000:
        raise ValueError("minimum_free_space_required")
    corpus = repo_root / "dataset_sources/work/corpus"
    manifests = corpus / "manifests"
    summary = json.loads((manifests / "textgrid-v2-summary.json").read_text())
    manifest = manifests / "textgrid-v2-works.jsonl"
    manifest_sha = file_sha(manifest)
    archive = corpus / "raw/textgrid/literatur-nur-texte-2.zip"
    if manifest_sha != summary["work_manifest_sha256"] or file_sha(archive) != summary["source_archive_sha256"]:
        raise ValueError("upstream_archive_or_manifest_hash_mismatch")
    entries = {}
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            key = entry["source_member"] + ":" + entry["xml_id"]
            if key in keys:
                if key in entries:
                    raise ValueError("duplicate_manifest_unit")
                entries[key] = entry
    if set(entries) != set(keys):
        raise ValueError("requested_unit_not_in_manifest")
    output = manifests / "textgrid-work-units.jsonl"
    previous = {}
    if output.exists():
        previous = {r["key"]: r for line in output.read_text().splitlines() if (r := json.loads(line))}
    receipts, parents = [], {}
    with zipfile.ZipFile(archive) as source:
        for key in keys:
            entry = entries[key]
            kind = textgrid_worker_category(entry["category_hint"])
            if kind is None:
                raise ValueError("explicit_literary_category_required")
            member = entry["source_member"]
            if member not in parents:
                raw_parent = source.read(member)
                if digest(raw_parent) != entry["source_member_sha256"]:
                    raise ValueError("author_member_hash_mismatch")
                parents[member] = xml_root(raw_parent)
            raw = extract_unit(parents[member], entry)
            if len(raw) > 30_000_000:
                raise ValueError("unit_exceeds_asset_limit")
            path = corpus / "curated/textgrid/work_units" / (digest(key.encode()) + ".xml")
            receipt = {"key": key, "record_id": "textgrid:" + key,
                       "local_path": str(path.relative_to(repo_root)), "sha256": digest(raw), "bytes": len(raw),
                       "xml_id": entry["xml_id"], "title": entry["title"], "author": entry["author"],
                       "language": "de", "kind": kind, "source_url": SOURCE_URL,
                       "source_archive_sha256": summary["source_archive_sha256"],
                       "source_manifest_sha256": manifest_sha,
                       "source_member": member, "source_member_sha256": entry["source_member_sha256"],
                       "normalized_body_sha256": entry["normalized_body_sha256"],
                       "collection_path": entry["collection_path"], "annotation_license": entry["annotation_license"],
                       "rights_status": "open_corpus_underlying_review_pending", "release_ready": False,
                       "evidence_url": EVIDENCE_URL, "extraction_version": "textgrid-exact-tei-unit-v1"}
            if key in previous and previous[key] != receipt:
                raise ValueError("changed_unit_requires_new_version_audit")
            if path.exists() and file_sha(path) != receipt["sha256"]:
                raise ValueError("existing_derivative_hash_mismatch")
            receipts.append((path, raw, receipt))
    # No receipt becomes discoverable until every selected unit has passed.
    for path, raw, receipt in receipts:
        atomic_write(path, raw)
        previous[receipt["key"]] = receipt
    atomic_write(output, "".join(json.dumps(previous[k], ensure_ascii=False, sort_keys=True) + "\n"
                                 for k in sorted(previous)).encode())
    return [receipt for _, _, receipt in receipts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="+", help="Exact source_member:xml_id keys from the audited manifest")
    args = parser.parse_args()
    print(json.dumps(materialize(Path(__file__).resolve().parent.parent, args.keys), ensure_ascii=False))


if __name__ == "__main__":
    main()
