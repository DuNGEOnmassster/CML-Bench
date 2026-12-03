"""Strict, reproducible Standard Ebooks OPF-spine support.

The source unit is one commit-pinned ebook repository snapshot.  Admission is
deliberately narrower than the full Standard Ebooks catalogue: prose fiction
only, with every linear ``bodymatter`` XHTML item explicitly marked fiction.
Mixed or ambiguous body matter is rejected rather than silently omitted.
"""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath


OPF = "http://www.idpf.org/2007/opf"
DC = "http://purl.org/dc/elements/1.1/"
EPUB = "http://www.idpf.org/2007/ops"
NS = {"opf": OPF, "dc": DC}
NARRATIVE_GENRES = {"Fiction", "Science Fiction", "Fantasy", "Mystery", "Adventure", "Horror"}
EXCLUDED_GENRES = {"Nonfiction", "Philosophy", "Spirituality", "Autobiography", "Memoir", "Travel", "Biography", "Poetry", "Drama"}
EXCLUDED_INLINE_TYPES = {"noteref", "footnote", "rearnote", "endnote", "pagebreak"}
BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "dt", "dd", "td", "th"}


def _tag(node):
    return node.tag.rsplit("}", 1)[-1]


def _safe_xml(raw, label):
    upper = raw.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ValueError("standardebooks_unsafe_xml:" + label)
    try:
        return ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("standardebooks_invalid_xml:" + label) from exc


def _safe_relative(value):
    if not isinstance(value, str) or not value or "?" in value or "#" in value:
        raise ValueError("standardebooks_invalid_relative_path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise ValueError("standardebooks_invalid_relative_path")
    return path.as_posix()


def content_tree_sha256(files):
    """Hash the complete saved source tree, including paths, sizes and hashes."""
    digest = hashlib.sha256(b"standardebooks-content-tree-v1\0")
    for item in sorted(files, key=lambda value: value["path"]):
        digest.update(_safe_relative(item["path"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(item["sha256"].encode("ascii"))
        digest.update(b"\0")
        digest.update(str(item["bytes"]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _opf_metadata(root):
    genres = [(node.text or "").strip() for node in root.findall(".//opf:meta[@property='schema:genre']", NS)]
    values = {}
    for field in ("title", "creator", "language", "identifier", "rights"):
        values[field] = [(node.text or "").strip() for node in root.findall(f".//dc:{field}", NS) if (node.text or "").strip()]
    values["genres"] = genres
    return values


def _text_content(node):
    values = []

    def visit(current):
        types = set(current.get(f"{{{EPUB}}}type", "").split())
        if _tag(current) in {"script", "style", "nav", "aside", "figure"} or types & EXCLUDED_INLINE_TYPES:
            return
        if current.text:
            values.append(current.text)
        for child in current:
            visit(child)
            if child.tail:
                values.append(child.tail)

    visit(node)
    return " ".join("".join(values).split())


def xhtml_blocks(raw, href):
    root = _safe_xml(raw, href)
    bodies = [node for node in root.iter() if _tag(node) == "body"]
    if len(bodies) != 1:
        raise ValueError("standardebooks_exactly_one_body_required")
    body = bodies[0]
    body_types = set(body.get(f"{{{EPUB}}}type", "").split())
    if "bodymatter" not in body_types:
        return body_types, []
    if body_types != {"bodymatter", "z3998:fiction"}:
        raise ValueError("standardebooks_ambiguous_bodymatter:" + ",".join(sorted(body_types)))
    blocks = []

    def visit(node, locator):
        types = set(node.get(f"{{{EPUB}}}type", "").split())
        if _tag(node) in {"script", "style", "nav", "aside", "figure"} or types & EXCLUDED_INLINE_TYPES:
            return
        descendant_blocks = any(_tag(child) in BLOCK_TAGS for child in node.iter() if child is not node)
        if _tag(node) in BLOCK_TAGS and not descendant_blocks:
            value = _text_content(node)
            if value:
                blocks.append({"locator": locator, "text": value, "type": "source_text", "speaker": None})
            return
        for index, child in enumerate(node):
            visit(child, f"{locator}/{_tag(child)}[{index}]")

    visit(body, f"{href}#body")
    if not blocks:
        raise ValueError("standardebooks_empty_bodymatter")
    return body_types, blocks


def audit_receipt(receipt, book_dir, verify_files=True):
    """Return a queue-ready audited edition or raise a stable rejection reason."""
    book_dir = Path(book_dir).resolve()
    if receipt.get("status") != "complete":
        raise ValueError("standardebooks_incomplete_receipt")
    if receipt.get("rights_review") != "believed_us_public_domain_plus_cc0_contributions_jurisdiction_review_required":
        raise ValueError("standardebooks_rights_review_evidence_required")
    commit = receipt.get("head_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("standardebooks_commit_required")
    files = receipt.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("standardebooks_file_manifest_required")
    file_map = {}
    total_bytes = 0
    for item in files:
        path = _safe_relative(item.get("path"))
        if path in file_map:
            raise ValueError("standardebooks_duplicate_manifest_path")
        if not re.fullmatch(r"[a-f0-9]{64}", item.get("sha256", "")):
            raise ValueError("standardebooks_file_sha256_required")
        if not isinstance(item.get("bytes"), int) or item["bytes"] < 0:
            raise ValueError("standardebooks_file_size_required")
        file_map[path] = item
        total_bytes += item["bytes"]
        if verify_files:
            target = (book_dir / path).resolve()
            if not target.is_relative_to(book_dir) or not target.is_file():
                raise ValueError("standardebooks_manifest_file_missing")
            raw = target.read_bytes()
            if len(raw) != item["bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("standardebooks_manifest_file_mismatch")
    if total_bytes != receipt.get("total_bytes"):
        raise ValueError("standardebooks_total_bytes_mismatch")
    opf_rel = "src/epub/content.opf"
    license_rel = "LICENSE.md"
    if opf_rel not in file_map or license_rel not in file_map:
        raise ValueError("standardebooks_opf_or_license_missing")
    if file_map[license_rel]["sha256"] != receipt.get("license_sha256"):
        raise ValueError("standardebooks_license_hash_mismatch")
    opf_path = book_dir / opf_rel
    opf_root = _safe_xml(opf_path.read_bytes(), opf_rel)
    metadata = _opf_metadata(opf_root)
    genres = set(metadata["genres"])
    if not genres & NARRATIVE_GENRES or genres & EXCLUDED_GENRES:
        raise ValueError("standardebooks_non_narrative_genre")
    manifest = {}
    for item in opf_root.findall(".//opf:manifest/opf:item", NS):
        item_id = item.get("id")
        if not item_id or item_id in manifest:
            raise ValueError("standardebooks_invalid_opf_manifest")
        manifest[item_id] = item
    spine_files, all_bodymatter = [], []
    for itemref in opf_root.findall(".//opf:spine/opf:itemref", NS):
        if itemref.get("linear", "yes") == "no":
            continue
        item = manifest.get(itemref.get("idref"))
        if item is None:
            raise ValueError("standardebooks_spine_id_missing")
        if item.get("media-type") != "application/xhtml+xml":
            continue
        href = _safe_relative(item.get("href"))
        saved_rel = (PurePosixPath(opf_rel).parent / href).as_posix()
        saved_rel = _safe_relative(saved_rel)
        if saved_rel not in file_map:
            raise ValueError("standardebooks_spine_file_unmanifested")
        raw = (book_dir / saved_rel).read_bytes()
        body_types, blocks = xhtml_blocks(raw, href)
        if "bodymatter" in body_types:
            all_bodymatter.append(saved_rel)
            spine_files.append({"path": saved_rel, "sha256": file_map[saved_rel]["sha256"],
                                "bytes": file_map[saved_rel]["bytes"], "blocks": blocks})
    if not spine_files:
        raise ValueError("standardebooks_no_fiction_bodymatter")
    if len({item["path"] for item in spine_files}) != len(spine_files):
        raise ValueError("standardebooks_duplicate_spine_file")
    # Receipt metadata and the commit-pinned OPF must agree on core identity.
    receipt_meta = receipt.get("metadata", {})
    for key in ("title", "creator", "language", "identifier", "rights"):
        if metadata[key] != receipt_meta.get(key):
            raise ValueError("standardebooks_receipt_opf_metadata_mismatch:" + key)
    return {
        "repo_commit": commit,
        "content_tree_sha256": content_tree_sha256(files),
        "snapshot_aggregate_sha256": receipt.get("aggregate_sha256"),
        "asset_files": [{"path": _safe_relative(item["path"]), "sha256": item["sha256"], "bytes": item["bytes"]}
                        for item in sorted(files, key=lambda value: value["path"])],
        "total_bytes": total_bytes,
        "opf_path": opf_rel,
        "opf_sha256": file_map[opf_rel]["sha256"],
        "license_sha256": file_map[license_rel]["sha256"],
        "spine_files": [{key: value for key, value in item.items() if key != "blocks"} for item in spine_files],
        "blocks": [block for item in spine_files for block in item["blocks"]],
        "metadata": metadata,
        "bodymatter_file_count": len(all_bodymatter),
    }


def verify_and_read(row, repository_root, max_asset_bytes):
    """Verify the complete saved tree and read only the admitted spine body."""
    opf_path = (Path(repository_root) / row["text_path"]).resolve()
    book_dir = opf_path.parents[2]
    if not opf_path.is_relative_to(Path(repository_root).resolve()):
        raise ValueError("path_outside_repository")
    files = row.get("asset_files")
    if not isinstance(files, list) or not files:
        raise ValueError("standardebooks_file_manifest_required")
    if sum(item.get("bytes", -1) for item in files) > max_asset_bytes:
        raise ValueError("missing_or_oversize_asset")
    for item in files:
        rel = _safe_relative(item.get("path"))
        target = (book_dir / rel).resolve()
        if not target.is_relative_to(book_dir) or not target.is_file():
            raise ValueError("standardebooks_manifest_file_missing")
        raw = target.read_bytes()
        if len(raw) != item.get("bytes") or hashlib.sha256(raw).hexdigest() != item.get("sha256"):
            raise ValueError("standardebooks_manifest_file_mismatch")
    if content_tree_sha256(files) != row["sha256"]:
        raise ValueError("asset_sha256_mismatch")
    opf_root = _safe_xml(opf_path.read_bytes(), row["text_path"])
    manifest = {item.get("id"): item for item in opf_root.findall(".//opf:manifest/opf:item", NS)}
    expected = row.get("spine_files")
    if not isinstance(expected, list) or not expected:
        raise ValueError("standardebooks_spine_manifest_required")
    expected_by_path = {item["path"]: item for item in expected}
    ordered, seen = [], []
    for itemref in opf_root.findall(".//opf:spine/opf:itemref", NS):
        if itemref.get("linear", "yes") == "no":
            continue
        item = manifest.get(itemref.get("idref"))
        if item is None or item.get("media-type") != "application/xhtml+xml":
            continue
        href = _safe_relative(item.get("href"))
        saved_rel = _safe_relative((PurePosixPath("src/epub") / href).as_posix())
        raw = (book_dir / saved_rel).read_bytes()
        body_types, blocks = xhtml_blocks(raw, href)
        if "bodymatter" not in body_types:
            continue
        declared = expected_by_path.get(saved_rel)
        if declared is None or hashlib.sha256(raw).hexdigest() != declared.get("sha256"):
            raise ValueError("standardebooks_spine_changed_or_incomplete")
        seen.append(saved_rel)
        ordered.extend(blocks)
    if seen != [item["path"] for item in expected]:
        raise ValueError("standardebooks_spine_order_mismatch")
    if not ordered:
        raise ValueError("standardebooks_empty_bodymatter")
    return ordered


def load_receipts(path):
    output = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            slug = row.get("full_name", "").split("/")[-1]
            if not slug or slug in output:
                raise ValueError("standardebooks_duplicate_or_missing_receipt")
            output[slug] = row
    return output
