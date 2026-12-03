"""Build a worker queue from audited catalog records in the local corpus.

Only explicitly allowed sources and literary categories enter. No new legal or
canonical-work review is inferred. Existing provider/file hashes are retained;
otherwise a local snapshot hash is explicitly marked as such.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path

from .worker import ROOT, DEFAULT_CONFIG, load_config, local_path, sha, validate_row
from .standardebooks import audit_receipt, load_receipts


def bootstrap(catalog, out, config, limit=None, language=None):
    catalog, out = Path(catalog).resolve(), Path(out).resolve()
    if not catalog.is_file():
        raise ValueError("catalog_missing")
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + f".{os.getpid()}.tmp")
    counts = {"queued": 0, "skipped": 0, "by_source": {}, "reasons": {}}
    db = sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)
    standardebooks_receipts = None
    try:
        with temp.open("w", encoding="utf-8") as stream:
            only_language = " WHERE language = ?" if language else ""
            for (raw,) in db.execute("SELECT record_json FROM records" + only_language + " ORDER BY CASE source_id WHEN 'dracor' THEN 0 WHEN 'eltec' THEN 1 WHEN 'gutenberg' THEN 2 ELSE 3 END,id", (language,) if language else ()):
                entry = json.loads(raw)
                try:
                    source = entry["source_id"]
                    if entry.get("catalog_only"):
                        raise ValueError("catalog_only_pending_or_excluded")
                    if source not in config["allowed_sources"]:
                        raise ValueError("source_not_allowlisted")
                    policy = config["allowed_sources"][source]
                    if entry.get("metadata_basis") != "audited_manifest":
                        raise ValueError("audited_manifest_required")
                    if source == "standardebooks":
                        if standardebooks_receipts is None:
                            receipt_path = ROOT / "dataset_sources/work/corpus/manifests/standardebooks-books.jsonl"
                            if not receipt_path.is_file():
                                raise ValueError("standardebooks_receipt_manifest_missing")
                            standardebooks_receipts = load_receipts(receipt_path)
                        slug = entry["id"].split(":", 1)[-1]
                        receipt = standardebooks_receipts.get(slug)
                        if receipt is None:
                            raise ValueError("standardebooks_receipt_missing")
                        book_dir = local_path(entry["local_path"])
                        audited = audit_receipt(receipt, book_dir)
                        if audited["total_bytes"] > config["max_asset_bytes"]:
                            raise ValueError("missing_or_oversize_asset")
                        metadata = audited["metadata"]
                        source_url = metadata["identifier"][0] if metadata["identifier"] else receipt["remote_url"]
                        row = {
                            "record_id": f"standardebooks:{slug}@{audited['repo_commit'][:12]}",
                            "source_id": source,
                            "source_url": source_url,
                            "title": metadata["title"][0],
                            "language": metadata["language"][0],
                            "kind": "prose_fiction",
                            "text_path": str((book_dir / audited["opf_path"]).relative_to(ROOT)),
                            "format": "standardebooks_opf_spine",
                            "sha256": audited["content_tree_sha256"],
                            "content_tree_sha256": audited["content_tree_sha256"],
                            "snapshot_aggregate_sha256": audited["snapshot_aggregate_sha256"],
                            "opf_sha256": audited["opf_sha256"],
                            "license_sha256": audited["license_sha256"],
                            "asset_files": audited["asset_files"],
                            "spine_files": audited["spine_files"],
                            "repo_commit": audited["repo_commit"],
                            "rights_status": "open_corpus_underlying_review_pending",
                            "release_ready": False,
                            "hash_assurance": "commit_pinned_complete_saved_tree_and_per_file_sha256",
                            "evidence_urls": policy["evidence_urls"],
                            "catalog_id": entry["id"],
                            "catalog_rights": entry.get("rights"),
                            "opf_genres": metadata["genres"],
                            "bodymatter_file_count": audited["bodymatter_file_count"],
                            "rights_review": receipt["rights_review"],
                            "remote_url": receipt["remote_url"],
                        }
                        validate_row(row, config)
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        counts["queued"] += 1
                        counts["by_source"][source] = counts["by_source"].get(source, 0) + 1
                        if limit and counts["queued"] >= limit:
                            break
                        continue
                    kind = entry.get("worker_category") if policy.get("require_worker_category") else entry["category"]
                    if kind not in {"screenplay", "stage_play", "novel", "prose_fiction"}:
                        raise ValueError("nonliterary_or_unclassified")
                    path = local_path(entry["local_path"])
                    if not path.is_file() or path.stat().st_size > config["max_asset_bytes"]:
                        raise ValueError("missing_or_oversize_asset")
                    expected = entry.get("file_sha256")
                    if policy.get("require_manifest_file_sha256") and not expected:
                        raise ValueError("manifest_file_sha256_required")
                    if policy.get("require_unit_xml_id") and not entry.get("xml_id"):
                        raise ValueError("unit_xml_id_required")
                    license_prefix = policy.get("required_item_license_prefix")
                    if license_prefix and not any(target.startswith(license_prefix) for target in (entry.get("item_license") or {}).get("targets", [])):
                        raise ValueError("explicit_item_license_required")
                    assurance = "audited_manifest_file_sha256" if expected else "local_snapshot_after_acquisition_audit"
                    expected = expected or sha(path.read_bytes())
                    status = {"gutenberg": "unreviewed", "soranoha": "public-domain",
                              "wikimedia_facsimile": "public_domain_facsimile_transcription"}.get(source, "open_corpus_underlying_review_pending")
                    row = {"record_id": entry["id"], "source_id": source, "source_url": entry["source_url"],
                           "title": entry["title"], "language": entry["language"], "kind": kind,
                           "text_path": str(path.relative_to(ROOT)), "format": "gutenberg_text" if source == "gutenberg" else "tei_source_span",
                           "sha256": expected, "rights_status": status, "release_ready": False,
                           "hash_assurance": assurance, "evidence_urls": policy["evidence_urls"],
                           "catalog_id": entry["id"], "catalog_rights": entry.get("rights")}
                    if entry.get("xml_id"):
                        row["unit_xml_id"] = entry["xml_id"]
                    for field in ("category_basis", "item_license", "source_variant", "repo_commit", "derivation",
                                  "snapshot_path", "snapshot_sha256", "work_key", "edition", "languages", "language_raw",
                                  "reader_license", "reader_attribution"):
                        if entry.get(field) is not None:
                            row[field] = entry[field]
                    validate_row(row, config)
                    if source == "wikisource":
                        from .wikisource import verify_row
                        verify_row(row, ROOT, config["max_asset_bytes"])
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts["queued"] += 1
                    counts["by_source"][source] = counts["by_source"].get(source, 0) + 1
                    if limit and counts["queued"] >= limit:
                        break
                except (KeyError, ValueError, OSError) as exc:
                    reason = str(exc)
                    counts["skipped"] += 1
                    counts["reasons"][reason] = counts["reasons"].get(reason, 0) + 1
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(out)
    finally:
        db.close()
        temp.unlink(missing_ok=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--catalog", default=str(ROOT / "dataset_sources/work/corpus/explorer/catalog.sqlite"))
    parser.add_argument("--out", default=str(ROOT / "dataset_sources/work/pipeline/queue.jsonl"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--language", help="Limit this queue to a primary catalog language")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    config = load_config(args.config)
    if args.language and any(Path(args.out).resolve() == local_path(q) for q in config["queues"]):
        parser.error("use --out with a separate batch queue for language-filtered imports")
    print(json.dumps(bootstrap(args.catalog, args.out, config, args.limit, args.language), ensure_ascii=False))


if __name__ == "__main__":
    main()
