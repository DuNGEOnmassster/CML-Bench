"""Fail-closed bulk acquisition for official literary source files.

Raw downloads, receipts, and manifests are deliberately separate. Nothing here
unpacks or publishes a corpus, clears rights, or treats file/provider-record
counts as deduplicated intellectual works.
"""

from __future__ import annotations

import argparse
import email.utils
import gzip
import hashlib
import http.client
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import unicodedata
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

DEFAULT_OUT = Path("dataset_sources/work/corpus")
USER_AGENT = "CML-Bench-Acquire/2.0 (+https://github.com/DuNGEOnmassster/CML-Bench)"
GUTENBERG_RSYNC = "gutenberg.pglaf.org::gutenberg-epub/"
GUTENBERG_EVIDENCE = "https://www.gutenberg.org/help/mirroring.html"
COMMON_SOURCE = "common_pile_pre1929"
COMMON_FILTERED = "common_pile_pre1929_filtered"
COMMON_RESOLVE = "https://huggingface.co/datasets/"
TEXT_EXTENSIONS = {".htm", ".html", ".md", ".sgm", ".sgml", ".tei", ".txt", ".xml"}
METADATA_NAMES = {"catalog.csv", "catalog.json", "manifest.json", "readme.md", "readme.txt"}

SOURCE_CONFIGS = {
    "soranoha-tei": {
        "source_id": "soranoha",
        "variant": "tei",
        "url": "https://soranoha.org/bulk/soranoha-tei.zip",
        "raw": "soranoha/soranoha-tei.zip",
        "receipt": "soranoha-tei.json",
        "evidence_urls": ["https://soranoha.org/start-here", "https://soranoha.org/rights"],
    },
    "soranoha-plaintext": {
        "source_id": "soranoha",
        "variant": "plaintext",
        "url": "https://soranoha.org/bulk/soranoha-plaintext.zip",
        "raw": "soranoha/soranoha-plaintext.zip",
        "receipt": "soranoha-plaintext.json",
        "evidence_urls": ["https://soranoha.org/start-here", "https://soranoha.org/rights"],
    },
    "tcp-eebo": {
        "source_id": "tcp_eebo",
        "variant": "p4_bulk",
        "url": "https://www.dropbox.com/sh/pfx619wnjdck2lj/AAAeQjd_dv29oPymNoKJWfEYa?dl=1",
        "raw": "tcp/eebo_all.zip",
        "receipt": "tcp-eebo.json",
        "evidence_urls": ["https://www.textpartnership.net/pages/faq.html"],
    },
    "tcp-ecco": {
        "source_id": "tcp_ecco",
        "variant": "bulk",
        "url": "https://www.dropbox.com/sh/inhwjphw682i2gf/AAC8NixNye8Gp0smYBTly2Y9a?dl=1",
        "raw": "tcp/ecco_all.zip",
        "receipt": "tcp-ecco.json",
        "evidence_urls": ["https://www.textpartnership.net/pages/faq.html"],
    },
    "tcp-evans": {
        "source_id": "tcp_evans",
        "variant": "bulk",
        "url": "https://www.dropbox.com/sh/inyy253jvytoxcu/AAAT9nMPo0sa5aXEgs5SC5aGa?dl=1",
        "raw": "tcp/evans.zip",
        "receipt": "tcp-evans.json",
        "evidence_urls": ["https://www.textpartnership.net/pages/faq.html"],
    },
}
SOURCE_GROUPS = {"soranoha": ["soranoha-tei", "soranoha-plaintext"]}
COMMON_VARIANTS = {
    COMMON_SOURCE: {
        "source_id": COMMON_SOURCE,
        "asset_variant": "raw",
        "tier": "bronze",
        "repository": "common-pile/pre_1929_books",
        "tree_path": "data/documents",
        "path_pattern": r"data/documents/[^/]+\.jsonl\.gz",
        "provider_reported_ocr_volumes_approx": 137_127,
        "known_snapshot": {
            "repo_commit": "a158135b4765f01d321b5cbe1ff90ebbd354b00f",
            "shard_count": 77,
            "planned_bytes": 25_264_836_981,
            "shards_sha256": "f1ed6ecdae87e08296ba57b150ac39ade4782787b2992929b8552d62ed91042f",
        },
        "quality_note": (
            "All-genre OCR volumes, not 137,127 novels or deduplicated works; genre, OCR "
            "quality, edition identity, and jurisdiction-specific rights still require review."
        ),
    },
    COMMON_FILTERED: {
        "source_id": COMMON_SOURCE,
        "asset_variant": "filtered_deduplicated",
        "tier": "bronze",
        "repository": "common-pile/pre_1929_books_filtered",
        "tree_path": "",
        "path_pattern": r"public_library_1929_dolma-[^/]+\.json\.gz",
        "provider_reported_document_records": 124_898,
        "known_commit_on_2026_11_06": "23f9d96dbb1db3324bbc9fbfe1f8299cc799c4d1",
        "known_snapshot": {
            "repo_commit": "23f9d96dbb1db3324bbc9fbfe1f8299cc799c4d1",
            "shard_count": 26,
            "planned_bytes": 16_585_048_111,
            "shards_sha256": "69287eaa21342ece927699b932adcbb86701a805205f633f099eeec45b2432f9",
        },
        "quality_note": (
            "Filtered/deduplicated all-discipline OCR records, not 124,898 novels; genre, OCR "
            "quality, edition identity, and license-metadata/right status still require review."
        ),
    },
}
COMMON_EVIDENCE = ["https://arxiv.org/abs/2506.05209"]


class ResumeSafetyError(ValueError):
    """A partial response cannot safely be appended; preserve it for inspection."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path, chunk_size=1024 * 1024):
    value = hashlib.sha256()
    path = Path(path)
    _reject_symlink_leaf(path, "hash input")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        while chunk := stream.read(chunk_size):
            value.update(chunk)
    return value.hexdigest()


def object_sha256(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_leaf(path, "atomic JSON target")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        _reject_symlink_leaf(path, "atomic JSON target")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_json(path):
    path = Path(path)
    _reject_symlink_leaf(path, "JSON input")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
        return json.load(stream)


def _reject_symlink_leaf(path, label="path"):
    path = Path(path)
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError(f"symlink {label} is not allowed: {path}")
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"non-regular {label} is not allowed: {path}")


def _open_part(path, mode):
    """Open a resumable part without following a pre-existing symlink."""

    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    if mode == "wb":
        flags |= os.O_TRUNC
    elif mode == "ab":
        flags |= os.O_APPEND
    else:
        raise ValueError(f"unsupported part mode: {mode}")
    descriptor = os.open(path, flags, 0o666)
    return os.fdopen(descriptor, mode)


def raw_root(out):
    return Path(out) / "raw"


def receipts_root(out):
    return Path(out) / "receipts"


def manifests_root(out):
    return Path(out) / "manifests"


def confined_output_path(out, *relative_parts):
    """Return a path below resolved ``out`` while rejecting symlink components.

    This is a local fail-closed guard for plan-controlled writes.  The caller
    still validates the lexical relative path before passing its components.
    """

    root = Path(out).resolve()
    target = root.joinpath(*relative_parts)
    try:
        relative = target.relative_to(root)
    except ValueError as exc:
        raise ValueError("output path escapes the acquisition root") from exc
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"symlink component in acquisition output path: {cursor}")
    try:
        target.resolve(strict=False).relative_to(root)
    except ValueError as exc:
        raise ValueError("resolved output path escapes the acquisition root") from exc
    return target


def source_paths(out, name):
    config = SOURCE_CONFIGS[name]
    return raw_root(out) / config["raw"], receipts_root(out) / config["receipt"]


def _validator(headers):
    etag = headers.get("ETag")
    if etag and not etag.strip().startswith("W/"):
        return {"header": "ETag", "value": etag}
    modified = headers.get("Last-Modified")
    if modified:
        return {"header": "Last-Modified", "value": modified}
    return None


def _content_range(value):
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value or "")
    if not match:
        raise ResumeSafetyError("missing or malformed Content-Range on resumed response")
    start, end, total = map(int, match.groups())
    if end < start or end >= total:
        raise ResumeSafetyError("invalid Content-Range bounds")
    return start, end, total


def _retry_delay(error, attempt):
    retry_after = getattr(error, "headers", {}).get("Retry-After") if error else None
    if retry_after:
        try:
            return min(300.0, max(0.0, float(retry_after)))
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(retry_after)
                return min(300.0, max(0.0, when.timestamp() - time.time()))
            except (TypeError, ValueError):
                pass
    return min(60.0, float(2 ** (attempt - 1)))


def _attempt_error(state_path, part, url, attempt, exc):
    _reject_symlink_leaf(state_path, "download state")
    _reject_symlink_leaf(part, "download part")
    if state_path.exists():
        state = load_json(state_path)
    else:
        state = {
            "schema_version": "1.0",
            "request_url": url,
            "validator": None,
            "expected_total": None,
            "attempts": [],
        }
    state.setdefault("attempts", []).append(
        {"attempt": attempt, "at": utc_now(), "status": "error", "error": str(exc)[:1000]}
    )
    state["part_bytes"] = part.stat().st_size if part.exists() else 0
    write_json_atomic(state_path, state)


def download_http(
    url,
    destination,
    *,
    receipt=None,
    provenance=None,
    timeout=60,
    opener=None,
    chunk_size=1024 * 1024,
    max_attempts=5,
    sleep=time.sleep,
):
    """Download with validator-bound Range retries and durable part metadata."""

    destination = Path(destination)
    receipt = Path(receipt or (str(destination) + ".receipt.json"))
    part = Path(str(destination) + ".part")
    state_path = Path(str(part) + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    for path, label in (
        (destination, "download destination"),
        (receipt, "download receipt"),
        (part, "download part"),
        (state_path, "download state"),
    ):
        _reject_symlink_leaf(path, label)
    client = opener or urllib.request.build_opener()

    if destination.exists():
        if not receipt.exists():
            raise ValueError(f"existing file has no receipt: {destination}")
        record = load_json(receipt)
        provenance_matches = all(
            record.get(key) == value for key, value in (provenance or {}).items()
        )
        if (
            record.get("request_url") != url
            or not provenance_matches
            or record.get("bytes") != destination.stat().st_size
            or record.get("sha256") != sha256_file(destination)
        ):
            raise ValueError(f"existing file differs from receipt: {destination}")
        return record
    if not 1 <= max_attempts <= 20:
        raise ValueError("max_attempts must be 1-20")

    final = None
    for attempt in range(1, max_attempts + 1):
        _reject_symlink_leaf(part, "download part")
        _reject_symlink_leaf(state_path, "download state")
        offset = part.stat().st_size if part.exists() else 0
        state = load_json(state_path) if state_path.exists() else None
        if offset:
            if not state:
                unsafe = ResumeSafetyError(f"partial file lacks metadata; preserved at {part}")
                _attempt_error(state_path, part, url, attempt, unsafe)
                raise unsafe
            if state.get("request_url") != url:
                unsafe = ResumeSafetyError("partial request URL differs; refusing to append")
                _attempt_error(state_path, part, url, attempt, unsafe)
                raise unsafe
            saved_validator = state.get("validator")
            if not saved_validator or not saved_validator.get("value"):
                unsafe = ResumeSafetyError("partial has no safe validator; refusing to append")
                _attempt_error(state_path, part, url, attempt, unsafe)
                raise unsafe
        else:
            saved_validator = None

        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/zip,application/gzip,application/octet-stream",
        }
        if offset:
            headers["Range"] = f"bytes={offset}-"
            headers["If-Range"] = saved_validator["value"]
        request = urllib.request.Request(url, headers=headers)
        try:
            response = client.open(request, timeout=timeout)
            with response:
                status_code = getattr(response, "status", response.getcode())
                response_headers = {str(k): str(v) for k, v in response.headers.items()}
                current_validator = _validator(response.headers)
                content_length = response.headers.get("Content-Length")
                content_length = int(content_length) if content_length is not None else None

                if offset and status_code == 206:
                    if not current_validator or current_validator != saved_validator:
                        raise ResumeSafetyError("resume validator missing or changed; refusing append")
                    start, end, total = _content_range(response.headers.get("Content-Range"))
                    if start != offset:
                        raise ResumeSafetyError("Content-Range does not start at local part size")
                    if state.get("expected_total") not in {None, total}:
                        raise ResumeSafetyError("Content-Range total changed")
                    if content_length is not None and content_length != end - start + 1:
                        raise ResumeSafetyError("Content-Length disagrees with Content-Range")
                    mode, expected_total = "ab", total
                elif status_code == 200:
                    mode, offset = "wb", 0  # ignored Range/failed If-Range: replace, never append
                    expected_total = content_length
                else:
                    raise OSError(f"unexpected HTTP status {status_code}")

                attempts = list((state or {}).get("attempts", []))
                durable = {
                    "schema_version": "1.0",
                    "request_url": url,
                    "validator": current_validator,
                    "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"),
                    "expected_total": expected_total,
                    "attempts": attempts,
                }
                if mode == "wb":
                    # Truncate before replacing validator state. A crash on either side leaves
                    # an empty part (safe full restart), never old bytes bound to a new validator.
                    with _open_part(part, "wb") as reset_stream:
                        reset_stream.flush()
                        os.fsync(reset_stream.fileno())
                    mode = "ab"
                write_json_atomic(state_path, durable)
                received = 0
                _reject_symlink_leaf(part, "download part")
                with _open_part(part, mode) as stream:
                    while True:
                        try:
                            chunk = response.read(chunk_size)
                        except http.client.IncompleteRead as exc:
                            if exc.partial:
                                stream.write(exc.partial)
                                received += len(exc.partial)
                            raise OSError(f"incomplete HTTP body: {exc}") from exc
                        if not chunk:
                            break
                        stream.write(chunk)
                        received += len(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
                if content_length is not None and received != content_length:
                    raise OSError(
                        f"incomplete response: expected {content_length} bytes, received {received}"
                    )
                total_bytes = part.stat().st_size
                if expected_total is not None and total_bytes != expected_total:
                    raise OSError(
                        f"incomplete file: expected {expected_total} bytes, have {total_bytes}"
                    )
                attempts.append(
                    {"attempt": attempt, "at": utc_now(), "status": "complete", "bytes": received}
                )
                final = {
                    "schema_version": "1.0",
                    "method": "http",
                    "request_url": url,
                    "final_url": response.geturl(),
                    "completed_at": utc_now(),
                    "response_headers": response_headers,
                    "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"),
                    "expected_total": expected_total,
                    "bytes": total_bytes,
                    "sha256": sha256_file(part),
                    "attempts": attempts,
                    **(provenance or {}),
                }
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset and state and offset == state.get("expected_total"):
                returned_validator = _validator(exc.headers)
                range_match = re.fullmatch(
                    r"bytes \*/(\d+)", exc.headers.get("Content-Range", "")
                )
                if returned_validator != saved_validator or not range_match or int(
                    range_match.group(1)
                ) != offset:
                    unsafe = ResumeSafetyError(
                        "HTTP 416 did not prove validator and complete remote length"
                    )
                    _attempt_error(state_path, part, url, attempt, unsafe)
                    raise unsafe from exc
                attempts = list(state.get("attempts", []))
                attempts.append(
                    {"attempt": attempt, "at": utc_now(), "status": "complete_via_416"}
                )
                final = {
                    "schema_version": "1.0",
                    "method": "http",
                    "request_url": url,
                    "final_url": exc.geturl(),
                    "completed_at": utc_now(),
                    "response_headers": {str(k): str(v) for k, v in exc.headers.items()},
                    "etag": exc.headers.get("ETag"),
                    "last_modified": exc.headers.get("Last-Modified"),
                    "expected_total": offset,
                    "bytes": offset,
                    "sha256": sha256_file(part),
                    "attempts": attempts,
                    **(provenance or {}),
                }
                break
            _attempt_error(state_path, part, url, attempt, exc)
            if attempt == max_attempts:
                raise
            sleep(_retry_delay(exc, attempt))
            continue
        except ResumeSafetyError as exc:
            _attempt_error(state_path, part, url, attempt, exc)
            raise
        except (OSError, ValueError, urllib.error.URLError) as exc:
            _attempt_error(state_path, part, url, attempt, exc)
            if attempt == max_attempts:
                raise
            sleep(_retry_delay(exc, attempt))
            continue
        break

    if final is None:
        raise OSError("download ended without a final receipt")
    _reject_symlink_leaf(part, "download part")
    _reject_symlink_leaf(destination, "download destination")
    _reject_symlink_leaf(receipt, "download receipt")
    _reject_symlink_leaf(state_path, "download state")
    os.replace(part, destination)
    write_json_atomic(receipt, final)
    state_path.unlink(missing_ok=True)
    return final


def _safe_member_name(name):
    normalized = name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if not normalized or normalized.startswith("/") or path.is_absolute():
        raise ValueError(f"unsafe absolute ZIP member: {name!r}")
    if ".." in path.parts or re.match(r"^[A-Za-z]:", normalized):
        raise ValueError(f"unsafe ZIP member path: {name!r}")
    return path.as_posix()


def _member_type(info):
    mode = info.external_attr >> 16
    kind = stat.S_IFMT(mode)
    if kind in {0, stat.S_IFREG}:
        return "file"
    if kind == stat.S_IFDIR or info.is_dir():
        return "directory"
    if kind == stat.S_IFLNK:
        return "symlink"
    return "special"


def inspect_zip(
    archive,
    inventory_path=None,
    *,
    max_members=250_000,
    max_total_uncompressed=2 * 1024**4,
    max_member_uncompressed=64 * 1024**3,
    max_compression_ratio=500.0,
    crc_budget=None,
    allow_root_sentinel=False,
):
    """Bound central-directory sizes, then stream every member through CRC/EOF."""

    archive = Path(archive)
    crc_budget = max_total_uncompressed if crc_budget is None else crc_budget
    rows, seen, extensions, audit_warnings = [], set(), Counter(), []
    total_uncompressed = 0
    try:
        with zipfile.ZipFile(archive) as bundle:
            infos = bundle.infolist()
            if len(infos) > max_members:
                raise ValueError("ZIP member count exceeds configured limit")
            for info in infos:
                if info.filename == "/":
                    if not (
                        allow_root_sentinel
                        and info.is_dir()
                        and info.file_size == 0
                        and not (info.flag_bits & 0x1)
                    ):
                        raise ValueError("unsafe ZIP root member: '/'")
                    warning = "ignored provider root-directory sentinel '/'; never extract this member"
                    audit_warnings.append(warning)
                    rows.append(
                        {
                            "archive": archive.name,
                            "member": "/",
                            "extension": "",
                            "is_directory": True,
                            "compressed_bytes": info.compress_size,
                            "uncompressed_bytes": 0,
                            "crc32": f"{info.CRC:08x}",
                            "suspected_work_file": False,
                            "ignored_unsafe_directory": True,
                            "warning": warning,
                        }
                    )
                    continue
                canonical = _safe_member_name(info.filename)
                if canonical in seen:
                    raise ValueError(f"duplicate ZIP member: {canonical}")
                seen.add(canonical)
                kind = _member_type(info)
                if kind in {"symlink", "special"}:
                    raise ValueError(f"ZIP {kind} member rejected: {canonical}")
                if info.flag_bits & 0x1:
                    raise ValueError(f"encrypted ZIP member: {canonical}")
                if info.file_size > max_member_uncompressed:
                    raise ValueError(f"ZIP member exceeds size limit: {canonical}")
                total_uncompressed += info.file_size
                if total_uncompressed > max_total_uncompressed:
                    raise ValueError("ZIP total expanded bytes exceed configured limit")
                ratio = info.file_size / max(1, info.compress_size)
                if info.file_size and ratio > max_compression_ratio:
                    raise ValueError(f"ZIP compression ratio exceeds limit: {canonical}")
                is_directory = kind == "directory"
                suffix = Path(canonical).suffix.lower() if not is_directory else ""
                if not is_directory:
                    extensions[suffix or "[no extension]"] += 1
                likely = (
                    not is_directory
                    and suffix in TEXT_EXTENSIONS
                    and Path(canonical).name.lower() not in METADATA_NAMES
                )
                rows.append(
                    {
                        "archive": archive.name,
                        "member": canonical,
                        "extension": suffix,
                        "is_directory": is_directory,
                        "compressed_bytes": info.compress_size,
                        "uncompressed_bytes": info.file_size,
                        "crc32": f"{info.CRC:08x}",
                        "suspected_work_file": likely,
                    }
                )

            checked = 0
            for info, row in zip(infos, rows):
                if row["is_directory"]:
                    continue
                with bundle.open(info) as stream:
                    while chunk := stream.read(1024 * 1024):
                        checked += len(chunk)
                        if checked > crc_budget:
                            raise ValueError("ZIP CRC read budget exceeded")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"invalid ZIP or CRC failure: {archive}") from exc

    if inventory_path is not None:
        inventory_path = Path(inventory_path)
        inventory_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(str(inventory_path) + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(temporary, inventory_path)
    return {
        "archive": str(archive),
        "members": len(rows),
        "files": sum(not row["is_directory"] for row in rows),
        "total_uncompressed_bytes": total_uncompressed,
        "crc_bytes_read": checked,
        "by_extension": dict(sorted(extensions.items())),
        "suspected_work_file_count": sum(row["suspected_work_file"] for row in rows),
        "count_semantics": "text-like archive members; not deduplicated works",
        "warnings": audit_warnings,
        "nested_archives": [
            row["member"]
            for row in rows
            if not row["is_directory"] and row["extension"] == ".zip"
        ],
        "nested_archive_semantics": (
            "Outer-member CRC/size was checked, but nested ZIP contents are not counted or marked "
            "audited by this inventory; inventory each inner archive separately before intake."
        ),
    }


def inspect_nested_zip(outer_archive, member, inventory_path=None, **zip_limits):
    """Materialize one named inner ZIP to a bounded temp file and audit it separately."""

    outer_archive = Path(outer_archive)
    max_bytes = zip_limits.get("max_member_uncompressed", 64 * 1024**3)
    with zipfile.ZipFile(outer_archive) as outer:
        matches = [info for info in outer.infolist() if info.filename == member]
        if len(matches) != 1:
            raise ValueError("nested ZIP member must exist exactly once")
        info = matches[0]
        _safe_member_name(info.filename)
        if (
            Path(info.filename).suffix.lower() != ".zip"
            or info.is_dir()
            or _member_type(info) != "file"
        ):
            raise ValueError("requested nested member is not a ZIP file")
        if info.flag_bits & 0x1 or info.file_size > max_bytes:
            raise ValueError("nested ZIP is encrypted or exceeds configured size")
        if info.file_size / max(1, info.compress_size) > zip_limits.get(
            "max_compression_ratio", 500.0
        ):
            raise ValueError("nested ZIP outer compression ratio exceeds limit")
        with tempfile.TemporaryDirectory(prefix="cml-nested-zip-") as temporary_dir:
            temporary = Path(temporary_dir) / "nested.zip"
            copied = 0
            with outer.open(info) as source, temporary.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    copied += len(chunk)
                    if copied > max_bytes:
                        raise ValueError("nested ZIP copy exceeded configured size")
                    output.write(chunk)
            result = inspect_zip(temporary, inventory_path, **zip_limits)
    result.update(
        {
            "outer_archive": str(outer_archive),
            "nested_member": member,
            "archive": f"{outer_archive.name}!/{member}",
            "nested_archive_semantics": (
                "This inner ZIP was independently bounded and CRC-read; its text-like member "
                "count is still not a deduplicated-work count."
            ),
        }
    )
    return result


def verify_file(path, receipt):
    path, receipt = Path(path), Path(receipt)
    if not path.is_file() or not receipt.is_file():
        raise FileNotFoundError(f"file or receipt missing: {path}")
    record = load_json(receipt)
    if record.get("bytes") != path.stat().st_size:
        raise ValueError(f"size mismatch for {path}")
    actual = sha256_file(path)
    if record.get("sha256") != actual:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": actual}


def verify_archive(out, source, **zip_limits):
    archive, receipt = source_paths(out, source)
    result = verify_file(archive, receipt)
    if source in {"tcp-ecco", "tcp-evans"}:
        zip_limits.setdefault("allow_root_sentinel", True)
    result["zip"] = inspect_zip(archive, **zip_limits)
    return result


def gutenberg_ids(candidates, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    ids = set()
    with Path(candidates).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{candidates}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{candidates}:{number}: candidate must be an object")
            if row.get("source_id") != "gutenberg":
                continue
            values = [row.get("source_record_id")]
            candidate_id = row.get("candidate_id")
            if isinstance(candidate_id, str) and candidate_id.startswith("gutenberg:"):
                values.append(candidate_id.split(":", 1)[1])
            for value in values:
                if isinstance(value, int) and value > 0:
                    ids.add(value)
                    break
                if isinstance(value, str) and re.fullmatch(r"[1-9]\d*", value):
                    ids.add(int(value))
                    break
    ordered = sorted(ids)
    return ordered[:limit] if limit else ordered


def write_gutenberg_transfer_files(ids, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files_from = directory / "gutenberg-directories.txt"
    filters = directory / "gutenberg-filter.rules"
    files_from.write_text("".join(f"{value}/\n" for value in ids), encoding="utf-8")
    rules = []
    for value in ids:
        rules.extend(
            [f"+ /{value}/\n", f"+ /{value}/pg{value}.txt\n", f"+ /{value}/pg{value}.txt.utf8\n"]
        )
    rules.append("- *\n")
    filters.write_text("".join(rules), encoding="utf-8")
    return files_from, filters


def _run_result_code(result):
    return result if isinstance(result, int) else result.returncode


def fetch_gutenberg(candidates, out, *, limit=None, runner=subprocess.run):
    ids = gutenberg_ids(candidates, limit=limit)
    if not ids:
        raise ValueError("no Gutenberg IDs found")
    if runner is subprocess.run and shutil.which("rsync") is None:
        raise RuntimeError("rsync is required")
    raw = raw_root(out) / "gutenberg"
    raw.mkdir(parents=True, exist_ok=True)
    files_from, filters = write_gutenberg_transfer_files(ids, manifests_root(out))
    stage_parent = raw_root(out) / ".gutenberg-staging"
    stage_parent.mkdir(parents=True, exist_ok=True)
    rows, fetched, missing = [], [], []
    with tempfile.TemporaryDirectory(prefix="run-", dir=stage_parent) as stage_name:
        stage = Path(stage_name)
        command = [
            "rsync",
            "--archive",
            "--recursive",
            "--partial",
            "--partial-dir=.rsync-partial",
            "--timeout=600",
            f"--files-from={files_from.resolve()}",
            f"--filter=merge {filters.resolve()}",
            GUTENBERG_RSYNC,
            str(stage),
        ]
        result = runner(command, check=False)
        code = _run_result_code(result)
        if code not in {0, 23}:
            raise subprocess.CalledProcessError(code, command)

        for value in ids:
            found = []
            for suffix in (".txt", ".txt.utf8"):
                staged = stage / str(value) / f"pg{value}{suffix}"
                if staged.is_file():
                    path = raw / str(value) / staged.name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged, path)
                    relative = path.relative_to(raw).as_posix()
                    rows.append(
                        {
                            "gutenberg_id": value,
                            "path": relative,
                            "bytes": path.stat().st_size,
                            "sha256": sha256_file(path),
                        }
                    )
                    found.append(relative)
            (fetched if found else missing).append(value)
    manifest = manifests_root(out) / "gutenberg-files.jsonl"
    temporary = Path(str(manifest) + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, manifest)
    receipt = {
        "schema_version": "1.0",
        "source_id": "gutenberg",
        "method": "official_rsync",
        "rsync_source": GUTENBERG_RSYNC,
        "evidence_urls": [GUTENBERG_EVIDENCE],
        "rsync_exit_code": code,
        "status": "complete" if code == 0 and not missing else "partial",
        "completed_at": utc_now(),
        "requested_ids": ids,
        "fetched_ids": fetched,
        "missing_ids": missing,
        "file_manifest": str(manifest.relative_to(out)),
        "file_manifest_sha256": sha256_file(manifest),
        "count_semantics": "Gutenberg provider IDs/files; not deduplicated works",
        "release_ready": False,
    }
    write_json_atomic(receipts_root(out) / "gutenberg.json", receipt)
    return receipt


def _jsonl_manifest(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON") from exc
    return rows


def verify_gutenberg(out, *, hash_files=True):
    record = load_json(receipts_root(out) / "gutenberg.json")
    manifest = Path(out) / record["file_manifest"]
    if sha256_file(manifest) != record.get("file_manifest_sha256"):
        raise ValueError("Gutenberg file manifest hash mismatch")
    rows = _jsonl_manifest(manifest)
    ids_in_manifest, errors, seen_paths = set(), [], set()
    for row in rows:
        if not re.fullmatch(
            rf"{row.get('gutenberg_id')}/pg{row.get('gutenberg_id')}\.txt(?:\.utf8)?",
            str(row.get("path", "")),
        ):
            errors.append(f"invalid manifest path: {row.get('path')}")
            continue
        if row["path"] in seen_paths:
            errors.append(f"duplicate manifest path: {row['path']}")
            continue
        seen_paths.add(row["path"])
        path = raw_root(out) / "gutenberg" / row["path"]
        ids_in_manifest.add(row["gutenberg_id"])
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            errors.append(f"missing/size mismatch: {row['path']}")
        elif hash_files and sha256_file(path) != row["sha256"]:
            errors.append(f"hash mismatch: {row['path']}")
    requested = set(record["requested_ids"])
    if ids_in_manifest != set(record["fetched_ids"]):
        errors.append("fetched_ids disagree with file manifest")
    if requested != set(record["fetched_ids"]) | set(record["missing_ids"]):
        errors.append("requested IDs do not partition into fetched/missing")
    expected_status = (
        "complete"
        if record.get("rsync_exit_code") == 0 and not record.get("missing_ids")
        else "partial"
    )
    if record.get("status") != expected_status:
        errors.append("receipt status disagrees with rsync result/missing IDs")
    if errors:
        raise ValueError("; ".join(errors))
    return {
        "source_id": "gutenberg",
        "status": record["status"],
        "requested_ids": len(requested),
        "fetched_ids": len(record["fetched_ids"]),
        "missing_ids": len(record["missing_ids"]),
        "files": len(rows),
    }


def _hf_open_json(client, url, timeout):
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    response = client.open(request, timeout=timeout)
    with response:
        if getattr(response, "status", response.getcode()) != 200:
            raise OSError(f"Hugging Face API returned HTTP {response.status}")
        raw = response.read(10_000_001)
        if len(raw) > 10_000_000:
            raise ValueError("Hugging Face API response exceeds 10 MB")
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid Hugging Face API JSON") from exc
        return data, dict(response.headers.items()), response.geturl()


def _next_link(value):
    for part in (value or "").split(","):
        match = re.match(r'\s*<([^>]+)>;\s*rel="?next"?', part)
        if match:
            return match.group(1)
    return None


def _validate_hf_api_url(url, expected_path, label):
    """Require an HTTPS Hugging Face API URL at one exact repository path."""

    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid Hugging Face {label} URL") from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname != "huggingface.co"
        or parsed.username is not None
        or parsed.password is not None
        or port not in {None, 443}
        or parsed.fragment
        or parsed.path != expected_path
        or urllib.parse.unquote(parsed.path) != expected_path
    ):
        raise ValueError(f"Hugging Face {label} escaped its pinned API path")


def _filesystem_path_key(path):
    """Conservative key for names that alias on common case-insensitive filesystems."""

    return unicodedata.normalize("NFC", path).casefold()


def _known_snapshot_matches(plan, config):
    known = config.get("known_snapshot")
    if not isinstance(known, dict) or plan.get("repo_commit") != known.get("repo_commit"):
        return False
    return (
        len(plan.get("shards", [])) == known.get("shard_count")
        and plan.get("planned_bytes") == known.get("planned_bytes")
        and object_sha256(plan.get("shards", [])) == known.get("shards_sha256")
    )


def _common_coverage(plan):
    snapshot_complete = plan.get("snapshot_complete")
    if snapshot_complete is False:
        return "selected_sample"
    if snapshot_complete is not True:
        return "legacy_plan_unknown"
    config = COMMON_VARIANTS[plan["cli_source"]]
    return (
        "known_pinned_snapshot"
        if _known_snapshot_matches(plan, config)
        else "provider_enumeration_claim_unattested"
    )


def _common_aggregate_status(plan):
    coverage = _common_coverage(plan)
    return {
        "known_pinned_snapshot": "complete",
        "selected_sample": "sample_complete",
        "legacy_plan_unknown": "coverage_unknown_complete",
        "provider_enumeration_claim_unattested": "enumeration_claim_unattested",
    }[coverage]


def discover_common_pile(*, source=COMMON_SOURCE, timeout=60, opener=None, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    config = COMMON_VARIANTS[source]
    repo_name = config["repository"]
    api = "https://huggingface.co/api/datasets/" + repo_name
    api_path = "/api/datasets/" + repo_name
    client = opener or urllib.request.build_opener()
    repo, _, repo_final_url = _hf_open_json(client, api, timeout)
    _validate_hf_api_url(repo_final_url, api_path, "repository response")
    commit = repo.get("sha") if isinstance(repo, dict) else None
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Hugging Face repository API did not provide a full commit SHA")
    tree_suffix = "/" + config["tree_path"] if config["tree_path"] else ""
    tree_path = f"{api_path}/tree/{commit}{tree_suffix}"
    # Expanded tree rows expose the LFS object SHA-256.  The ordinary 40-hex
    # ``oid`` is only the Git blob for the LFS pointer and must never be used
    # as a checksum for the downloaded shard bytes.
    url = f"{api}/tree/{commit}{tree_suffix}?recursive=true&expand=true"
    items, visited = [], set()
    while url:
        if url in visited:
            raise ValueError("Hugging Face pagination cycle")
        visited.add(url)
        _validate_hf_api_url(url, tree_path, "tree request")
        page, headers, final_url = _hf_open_json(client, url, timeout)
        _validate_hf_api_url(final_url, tree_path, "tree response")
        if not isinstance(page, list):
            raise ValueError("Hugging Face tree page is not an array")
        header_commit = headers.get("x-repo-commit") or headers.get("X-Repo-Commit")
        if header_commit and header_commit != commit:
            raise ValueError("Hugging Face tree response commit changed")
        items.extend(page)
        url = _next_link(headers.get("Link") or headers.get("link"))

    shards, shard_path_keys = {}, set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("invalid Hugging Face tree item")
        path = item.get("path")
        if not isinstance(path, str) or not re.fullmatch(config["path_pattern"], path):
            continue
        if (
            path != unicodedata.normalize("NFC", path)
            or any(ord(character) < 32 or ord(character) == 127 for character in path)
        ):
            raise ValueError(f"non-canonical shard path: {path!r}")
        if item.get("type", "file") not in {"file", "blob"}:
            continue
        size = item.get("size")
        if not isinstance(size, int) or size < 0:
            raise ValueError(f"invalid shard size: {path}")
        git_blob_oid = item.get("oid")
        if git_blob_oid is not None and not (
            isinstance(git_blob_oid, str) and re.fullmatch(r"[0-9a-f]{40}", git_blob_oid)
        ):
            raise ValueError(f"invalid Git blob OID: {path}")
        lfs = item.get("lfs")
        lfs_sha256 = None
        if lfs is not None:
            if not isinstance(lfs, dict):
                raise ValueError(f"invalid LFS metadata: {path}")
            lfs_sha256 = lfs.get("oid")
            if not isinstance(lfs_sha256, str) or not re.fullmatch(
                r"[0-9a-f]{64}", lfs_sha256
            ):
                raise ValueError(f"invalid LFS SHA-256: {path}")
            if lfs.get("size") != size:
                raise ValueError(f"LFS/tree size mismatch: {path}")
        elif size > 10_000_000:
            raise ValueError(f"large shard lacks expanded LFS SHA-256: {path}")
        collision_key = _filesystem_path_key(path)
        if collision_key in shard_path_keys:
            raise ValueError(f"duplicate shard: {path}")
        shard_path_keys.add(collision_key)
        shards[path] = {
            "path": path,
            "bytes": size,
            "git_blob_oid": git_blob_oid,
            "lfs_sha256": lfs_sha256,
            "url": (
                COMMON_RESOLVE
                + repo_name
                + "/resolve/"
                + commit
                + "/"
                + urllib.parse.quote(path, safe="/")
            ),
        }
    ordered = [shards[path] for path in sorted(shards)]
    available_shard_count = len(ordered)
    if limit is not None:
        ordered = ordered[:limit]
    if not ordered:
        raise ValueError("no Common Pile document shards found")
    plan = {
        "schema_version": "1.0",
        **config,
        "cli_source": source,
        "evidence_urls": [f"https://huggingface.co/datasets/{repo_name}", *COMMON_EVIDENCE],
        "repo_commit": commit,
        "generated_at": utc_now(),
        "shards": ordered,
        "shard_count": len(ordered),
        "available_shard_count": available_shard_count,
        "selection_limit": limit,
        "snapshot_complete": len(ordered) == available_shard_count,
        "planned_bytes": sum(item["bytes"] for item in ordered),
        "count_semantics": "provider shards/OCR volume records; not novels or deduplicated works",
        "release_ready": False,
    }
    plan["plan_sha256"] = object_sha256(plan)
    return plan


def validate_common_plan(plan):
    claimed = plan.get("plan_sha256")
    body = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if claimed != object_sha256(body):
        raise ValueError("Common Pile plan hash mismatch")
    commit = plan.get("repo_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("invalid pinned Common Pile commit")
    repo_name = plan.get("repository")
    source = plan.get("cli_source")
    if source not in COMMON_VARIANTS or repo_name != COMMON_VARIANTS[source]["repository"]:
        raise ValueError("unknown Common Pile plan variant/repository")
    config = COMMON_VARIANTS[source]
    if (
        plan.get("source_id") != config["source_id"]
        or plan.get("asset_variant") != config["asset_variant"]
    ):
        raise ValueError("Common Pile plan source/variant metadata is inconsistent")
    prefix = COMMON_RESOLVE + repo_name + "/resolve/" + commit + "/"
    shards = plan.get("shards", [])
    if not isinstance(shards, list) or not shards:
        raise ValueError("Common Pile plan has no shard list")
    if not all(isinstance(shard, dict) for shard in shards):
        raise ValueError("invalid Common Pile shard entry")
    paths = [shard.get("path") for shard in shards]
    if not all(isinstance(path, str) for path in paths):
        raise ValueError("invalid Common Pile shard path")
    if any(
        path != unicodedata.normalize("NFC", path)
        or any(ord(character) < 32 or ord(character) == 127 for character in path)
        for path in paths
    ):
        raise ValueError("invalid non-canonical Common Pile shard path")
    filesystem_keys = [_filesystem_path_key(path) for path in paths]
    shard_count = plan.get("shard_count")
    if (
        not isinstance(shard_count, int)
        or isinstance(shard_count, bool)
        or len(filesystem_keys) != len(set(filesystem_keys))
        or shard_count != len(shards)
    ):
        raise ValueError("Common Pile plan shard count/paths are inconsistent")
    sizes = [shard.get("bytes") for shard in shards]
    if not all(isinstance(size, int) and not isinstance(size, bool) and size >= 0 for size in sizes):
        raise ValueError("invalid Common Pile shard size")
    planned_bytes = plan.get("planned_bytes")
    if (
        not isinstance(planned_bytes, int)
        or isinstance(planned_bytes, bool)
        or planned_bytes != sum(sizes)
    ):
        raise ValueError("Common Pile planned byte total is inconsistent")
    coverage_fields = {
        "available_shard_count",
        "selection_limit",
        "snapshot_complete",
    }
    present_coverage_fields = coverage_fields & set(plan)
    if present_coverage_fields and present_coverage_fields != coverage_fields:
        raise ValueError("Common Pile plan has incomplete coverage metadata")
    if present_coverage_fields:
        available = plan["available_shard_count"]
        selection_limit = plan["selection_limit"]
        snapshot_complete = plan["snapshot_complete"]
        available_valid = (
            isinstance(available, int)
            and not isinstance(available, bool)
            and available >= len(shards)
        )
        selection_valid = selection_limit is None or (
            isinstance(selection_limit, int)
            and not isinstance(selection_limit, bool)
            and selection_limit >= 1
        )
        expected_selected = None
        if available_valid and selection_valid:
            expected_selected = (
                available
                if selection_limit is None
                else min(available, selection_limit)
            )
        if (
            not available_valid
            or not isinstance(snapshot_complete, bool)
            or not selection_valid
            or len(shards) != expected_selected
            or snapshot_complete != (len(shards) == available)
        ):
            raise ValueError("invalid Common Pile plan coverage metadata")
        if (
            snapshot_complete
            and commit == config.get("known_snapshot", {}).get("repo_commit")
            and not _known_snapshot_matches(plan, config)
        ):
            raise ValueError("known Common Pile snapshot fingerprint mismatch")
    for shard in shards:
        path = shard.get("path")
        if not isinstance(path, str) or "\\" in path:
            raise ValueError("invalid Common Pile shard path")
        relative = PurePosixPath(path)
        if (
            not path
            or relative.is_absolute()
            or path != relative.as_posix()
            or any(part in {"", ".", ".."} for part in relative.parts)
            or not re.fullmatch(config["path_pattern"], path)
        ):
            raise ValueError("invalid Common Pile shard path")
        expected_url = prefix + urllib.parse.quote(path, safe="/")
        if shard.get("url") != expected_url:
            raise ValueError("Common Pile shard URL is not exactly bound to its path/commit")
        git_blob_oid = shard.get("git_blob_oid")
        if git_blob_oid is not None and not (
            isinstance(git_blob_oid, str) and re.fullmatch(r"[0-9a-f]{40}", git_blob_oid)
        ):
            raise ValueError("invalid Common Pile Git blob OID")
        lfs_sha256 = shard.get("lfs_sha256")
        if lfs_sha256 is not None and not (
            isinstance(lfs_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", lfs_sha256)
        ):
            raise ValueError("invalid Common Pile LFS SHA-256")
        if shard.get("bytes", 0) > 10_000_000 and lfs_sha256 is None:
            raise ValueError("large Common Pile shard lacks LFS SHA-256")
    return plan


def fetch_common_pile(
    out, *, source=COMMON_SOURCE, timeout=60, limit=None, opener=None, sleep=time.sleep
):
    output_root = Path(out).resolve()
    plan_path = confined_output_path(output_root, "manifests", f"{source}.plan.json")
    if plan_path.exists():
        plan = validate_common_plan(load_json(plan_path))
        if limit is not None and len(plan["shards"]) > limit:
            raise ValueError("existing plan exceeds --limit; use a new output root")
    else:
        plan = discover_common_pile(source=source, timeout=timeout, opener=opener, limit=limit)
        write_json_atomic(plan_path, plan)
    results = []
    for shard in plan["shards"]:
        relative = PurePosixPath(shard["path"])
        destination = confined_output_path(output_root, "raw", source, *relative.parts)
        receipt = confined_output_path(
            output_root, "receipts", source, relative.name + ".json"
        )
        record = download_http(
            shard["url"],
            destination,
            receipt=receipt,
            provenance={
                "source_id": COMMON_SOURCE,
                "asset_variant": plan["asset_variant"],
                "repo_commit": plan["repo_commit"],
                "lfs_sha256": shard.get("lfs_sha256"),
            },
            timeout=timeout,
            opener=opener,
            sleep=sleep,
        )
        if record["bytes"] != shard["bytes"]:
            raise ValueError(f"tree size mismatch: {shard['path']}")
        if shard.get("lfs_sha256") and record["sha256"] != shard["lfs_sha256"]:
            raise ValueError(f"LFS SHA-256 mismatch: {shard['path']}")
        results.append(
            {"path": shard["path"], "receipt": str(receipt.relative_to(output_root))}
        )
    aggregate_status = _common_aggregate_status(plan)
    coverage = _common_coverage(plan)
    aggregate = {
        "schema_version": "1.0",
        "source_id": COMMON_SOURCE,
        "cli_source": source,
        "asset_variant": plan["asset_variant"],
        "status": aggregate_status,
        "coverage": coverage,
        "repo_commit": plan["repo_commit"],
        "plan": str(plan_path.relative_to(output_root)),
        "plan_sha256": plan["plan_sha256"],
        "completed_at": utc_now(),
        "shards": results,
        "quality_note": plan["quality_note"],
        "release_ready": False,
    }
    aggregate_path = confined_output_path(output_root, "receipts", f"{source}.json")
    write_json_atomic(aggregate_path, aggregate)
    return aggregate


def verify_gzip_jsonl(path):
    records = 0
    try:
        with gzip.open(path, "rb") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"{path}: invalid JSONL record {number}") from exc
                if not isinstance(value, dict):
                    raise ValueError(f"{path}: JSONL record {number} is not an object")
                records += 1
    except (EOFError, gzip.BadGzipFile, OSError) as exc:
        raise ValueError(f"gzip CRC/EOF failure: {path}") from exc
    return records


def verify_common_pile(out, *, source=COMMON_SOURCE, deep=True):
    output_root = Path(out).resolve()
    plan_path = confined_output_path(output_root, "manifests", f"{source}.plan.json")
    aggregate_path = confined_output_path(output_root, "receipts", f"{source}.json")
    plan, aggregate = validate_common_plan(load_json(plan_path)), load_json(aggregate_path)
    if aggregate.get("plan_sha256") != plan["plan_sha256"] or aggregate.get("repo_commit") != plan[
        "repo_commit"
    ]:
        raise ValueError("Common Pile aggregate receipt does not bind the plan/commit")
    expected_status = _common_aggregate_status(plan)
    if aggregate.get("status", expected_status) != expected_status:
        raise ValueError("Common Pile aggregate status disagrees with plan coverage")
    expected = {item["path"] for item in plan["shards"]}
    actual_root = confined_output_path(output_root, "raw", source)
    actual = {
        path.relative_to(actual_root).as_posix()
        for path in actual_root.rglob("*.gz")
        if path.is_file()
    }
    if actual != expected:
        raise ValueError("Common Pile disk shard set differs from pinned plan")
    partials = [path for path in actual_root.rglob("*.part")] if actual_root.exists() else []
    if partials:
        raise ValueError("Common Pile has leftover partial shard files")
    if {item["path"] for item in aggregate.get("shards", [])} != expected:
        raise ValueError("Common Pile aggregate shard set differs from plan")
    records = 0
    for shard in plan["shards"]:
        path = confined_output_path(
            output_root, "raw", source, *PurePosixPath(shard["path"]).parts
        )
        receipt = confined_output_path(
            output_root,
            "receipts",
            source,
            Path(shard["path"]).name + ".json",
        )
        verify_file(path, receipt)
        shard_receipt = load_json(receipt)
        if (
            shard_receipt.get("repo_commit") != plan["repo_commit"]
            or shard_receipt.get("source_id") != COMMON_SOURCE
            or shard_receipt.get("asset_variant") != plan["asset_variant"]
        ):
            raise ValueError(f"Common Pile shard receipt provenance mismatch: {shard['path']}")
        if path.stat().st_size != shard["bytes"]:
            raise ValueError(f"Common Pile tree size mismatch: {shard['path']}")
        if shard.get("lfs_sha256") and shard_receipt.get("sha256") != shard["lfs_sha256"]:
            raise ValueError(f"Common Pile LFS SHA-256 mismatch: {shard['path']}")
        if deep:
            records += verify_gzip_jsonl(path)
    return {
        "source_id": COMMON_SOURCE,
        "repo_commit": plan["repo_commit"],
        "shards": len(expected),
        "jsonl_records": records if deep else None,
        "cli_source": source,
        "coverage": _common_coverage(plan),
        "quality_note": plan["quality_note"],
    }


def common_pile_status(out, source):
    output_root = Path(out).resolve()
    plan_path = confined_output_path(output_root, "manifests", f"{source}.plan.json")
    aggregate_path = confined_output_path(output_root, "receipts", f"{source}.json")
    root = confined_output_path(output_root, "raw", source)
    if not plan_path.is_file():
        partials = (
            sorted(path.relative_to(root).as_posix() for path in root.rglob("*.part"))
            if root.exists()
            else []
        )
        return {
            "source_id": COMMON_SOURCE,
            "cli_source": source,
            "state": "unplanned_partial" if partials else "not_planned",
            "partial_shards": len(partials),
            "partial_paths": partials,
        }
    plan = validate_common_plan(load_json(plan_path))
    expected = {item["path"] for item in plan["shards"]}
    actual = (
        {
            path.relative_to(root).as_posix()
            for path in root.rglob("*.gz")
            if path.is_file() and not path.name.endswith(".part")
        }
        if root.exists()
        else set()
    )
    per_file_receipts = set()
    for item in plan["shards"]:
        receipt_path = confined_output_path(
            output_root, "receipts", source, Path(item["path"]).name + ".json"
        )
        disk_path = confined_output_path(
            output_root, "raw", source, *PurePosixPath(item["path"]).parts
        )
        if (
            receipt_path.is_file()
            and disk_path.is_file()
            and not receipt_path.is_symlink()
            and not disk_path.is_symlink()
        ):
            receipt = load_json(receipt_path)
            if (
                receipt.get("bytes") == disk_path.stat().st_size == item["bytes"]
                and receipt.get("repo_commit") == plan["repo_commit"]
                and receipt.get("asset_variant") == plan["asset_variant"]
            ):
                per_file_receipts.add(item["path"])
    partials = (
        [path.relative_to(root).as_posix() for path in root.rglob("*.part")]
        if root.exists()
        else []
    )
    aggregate_ok = False
    if aggregate_path.is_file():
        aggregate = load_json(aggregate_path)
        aggregate_ok = (
            aggregate.get("plan_sha256") == plan["plan_sha256"]
            and aggregate.get("repo_commit") == plan["repo_commit"]
            and {item.get("path") for item in aggregate.get("shards", [])} == expected
        )
    complete = actual == expected and per_file_receipts == expected and aggregate_ok and not partials
    return {
        "source_id": COMMON_SOURCE,
        "cli_source": source,
        "asset_variant": plan["asset_variant"],
        "state": "present_unverified" if complete else "partial_or_inconsistent",
        "integrity_verified": False,
        "planned_shards": len(expected),
        "disk_shards": len(actual & expected),
        "extra_disk_shards": sorted(actual - expected),
        "per_file_receipts": len(per_file_receipts),
        "partial_shards": len(partials),
        "partial_paths": sorted(partials),
        "aggregate_receipt_consistent": aggregate_ok,
        "coverage": _common_coverage(plan),
        "repo_commit": plan["repo_commit"],
        "quality_note": plan["quality_note"],
    }


def parse_curl_headers(path):
    blocks, current = [], []
    for raw in Path(path).read_text(encoding="iso-8859-1").splitlines():
        if raw.startswith("HTTP/"):
            if current:
                blocks.append(current)
            current = [raw]
        elif current:
            current.append(raw)
    if current:
        blocks.append(current)
    if not blocks:
        raise ValueError("headers file contains no HTTP response block")
    headers = {}
    for line in blocks[-1][1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    return blocks[-1][0], headers


def adopt_existing(out, source, headers_file):
    config = SOURCE_CONFIGS[source]
    path, receipt = source_paths(out, source)
    if not path.is_file():
        raise FileNotFoundError(path)
    status_line, headers = parse_curl_headers(headers_file)
    status_match = re.fullmatch(r"HTTP/\S+\s+(\d{3})(?:\s+.*)?", status_line.strip())
    if not status_match:
        raise ValueError("adopted headers have a malformed HTTP status line")
    status_code = int(status_match.group(1))
    if status_code != 200:
        raise ValueError(f"cannot adopt non-success HTTP response: {status_code}")
    content_length = headers.get("content-length")
    if content_length is not None and int(content_length) != path.stat().st_size:
        raise ValueError("adopted file size differs from Content-Length")
    record = {
        "schema_version": "1.0",
        "method": "adopted_existing_http",
        "source_id": config["source_id"],
        "variant": config["variant"],
        "request_url": config["url"],
        "final_url": None,
        "retrieved_at": None,
        "adopted_at": utc_now(),
        "status_line": status_line,
        "status_code": status_code,
        "response_headers": headers,
        "etag": headers.get("etag"),
        "last_modified": headers.get("last-modified"),
        "expected_total": int(content_length) if content_length else None,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "headers_file": str(Path(headers_file)),
        "headers_file_sha256": sha256_file(headers_file),
        "evidence_urls": config["evidence_urls"],
        "release_ready": False,
    }
    write_json_atomic(receipt, record)
    return record


def expand_sources(values, *, default=None):
    values = values or default or []
    result = []
    for value in values:
        for source in SOURCE_GROUPS.get(value, [value]):
            if source not in result:
                result.append(source)
    return result


def source_status(out, source):
    path, receipt = source_paths(out, source)
    part = Path(str(path) + ".part")
    if path.is_file() and receipt.is_file():
        record = load_json(receipt)
        state = "fetched" if record.get("bytes") == path.stat().st_size else "inconsistent"
        size = path.stat().st_size
    elif part.is_file():
        state, size = "partial", part.stat().st_size
    elif path.exists() or receipt.exists():
        state, size = "inconsistent", path.stat().st_size if path.exists() else None
    else:
        state, size = "not_started", None
    return {
        "source": source,
        "source_id": SOURCE_CONFIGS[source]["source_id"],
        "state": state,
        "bytes": size,
    }


def plan(out, sources):
    rows = []
    for source in sources:
        if source in SOURCE_CONFIGS:
            path, receipt = source_paths(out, source)
            rows.append(
                {
                    "source": source,
                    **SOURCE_CONFIGS[source],
                    "destination": str(path),
                    "receipt_path": str(receipt),
                    "method": "validator-bound resumable HTTP",
                }
            )
        elif source == "gutenberg":
            rows.append(
                {
                    "source": source,
                    "method": "official rsync",
                    "raw": "gutenberg",
                    "evidence_urls": [GUTENBERG_EVIDENCE],
                }
            )
        elif source in COMMON_VARIANTS:
            config = COMMON_VARIANTS[source]
            rows.append(
                {
                    "source": source,
                    **config,
                    "evidence_urls": [
                        f"https://huggingface.co/datasets/{config['repository']}",
                        *COMMON_EVIDENCE,
                    ],
                    "method": "commit-pinned HF tree + HTTP",
                }
            )
    return {
        "output": str(out),
        "layout": {"raw": "raw/", "receipts": "receipts/", "manifests": "manifests/"},
        "sources": rows,
        "automatic_unpack": False,
        "automatic_publish": False,
        "release_ready": False,
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    commands = parser.add_subparsers(dest="command", required=True)
    source_choices = [*SOURCE_CONFIGS, *SOURCE_GROUPS, "gutenberg", *COMMON_VARIANTS]

    plan_parser = commands.add_parser("plan")
    plan_parser.add_argument("--source", action="append", choices=source_choices)
    plan_parser.add_argument("--limit", type=int)
    plan_parser.add_argument("--timeout", type=int, default=60)

    fetch_parser = commands.add_parser("fetch")
    fetch_parser.add_argument("--source", action="append", choices=source_choices, required=True)
    fetch_parser.add_argument("--candidates")
    fetch_parser.add_argument("--limit", type=int)
    fetch_parser.add_argument("--timeout", type=int, default=60)

    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("--source", action="append", choices=source_choices)
    verify_parser.add_argument("--shallow", action="store_true")

    inventory_parser = commands.add_parser("inventory")
    inventory_parser.add_argument(
        "--source", action="append", choices=[*SOURCE_CONFIGS, *SOURCE_GROUPS]
    )
    inventory_parser.add_argument("--max-members", type=int, default=250_000)
    inventory_parser.add_argument("--max-total-bytes", type=int, default=2 * 1024**4)
    inventory_parser.add_argument("--max-member-bytes", type=int, default=64 * 1024**3)
    inventory_parser.add_argument("--max-ratio", type=float, default=500.0)
    inventory_parser.add_argument("--crc-budget", type=int, default=2 * 1024**4)
    inventory_parser.add_argument(
        "--nested-member",
        action="append",
        help="exact inner .zip member to audit separately; requires one --source",
    )

    status_parser = commands.add_parser("status")
    status_parser.add_argument("--source", action="append", choices=source_choices)

    adopt_parser = commands.add_parser("adopt")
    adopt_parser.add_argument("--source", choices=list(SOURCE_CONFIGS), required=True)
    adopt_parser.add_argument("--headers", required=True)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    out = Path(args.out)
    if hasattr(args, "limit") and args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if hasattr(args, "timeout") and not 1 <= args.timeout <= 3600:
        parser.error("--timeout must be 1-3600 seconds")
    try:
        if args.command == "plan":
            selected = expand_sources(
                args.source, default=[*SOURCE_CONFIGS, "gutenberg", COMMON_FILTERED]
            )
            result = plan(out, selected)
            common_selected = [item for item in selected if item in COMMON_VARIANTS]
            if common_selected:
                result["common_pile_discovery"] = []
                for source in common_selected:
                    common = discover_common_pile(
                        source=source, timeout=args.timeout, limit=args.limit
                    )
                    write_json_atomic(manifests_root(out) / f"{source}.plan.json", common)
                    result["common_pile_discovery"].append(common)
        elif args.command == "fetch":
            selected = expand_sources(args.source)
            result = []
            for source in selected:
                if source in SOURCE_CONFIGS:
                    config = SOURCE_CONFIGS[source]
                    path, receipt = source_paths(out, source)
                    result.append(
                        download_http(
                            config["url"],
                            path,
                            receipt=receipt,
                            provenance={
                                "source_id": config["source_id"],
                                "variant": config["variant"],
                                "evidence_urls": config["evidence_urls"],
                            },
                            timeout=args.timeout,
                        )
                    )
                elif source == "gutenberg":
                    if not args.candidates:
                        parser.error("--candidates is required for Gutenberg")
                    result.append(fetch_gutenberg(args.candidates, out, limit=args.limit))
                else:
                    result.append(
                        fetch_common_pile(
                            out, source=source, timeout=args.timeout, limit=args.limit
                        )
                    )
        elif args.command == "verify":
            selected = expand_sources(
                args.source, default=[*SOURCE_CONFIGS, "gutenberg", COMMON_FILTERED]
            )
            result = []
            for source in selected:
                if source in SOURCE_CONFIGS:
                    result.append(verify_archive(out, source))
                elif source == "gutenberg":
                    result.append(verify_gutenberg(out, hash_files=not args.shallow))
                else:
                    result.append(
                        verify_common_pile(out, source=source, deep=not args.shallow)
                    )
        elif args.command == "inventory":
            selected = expand_sources(args.source, default=list(SOURCE_CONFIGS))
            if args.nested_member and len(selected) != 1:
                parser.error("--nested-member requires exactly one expanded --source")
            result = []
            for source in selected:
                archive, _ = source_paths(out, source)
                limits = {
                    "max_members": args.max_members,
                    "max_total_uncompressed": args.max_total_bytes,
                    "max_member_uncompressed": args.max_member_bytes,
                    "max_compression_ratio": args.max_ratio,
                    "crc_budget": args.crc_budget,
                    "allow_root_sentinel": source in {"tcp-ecco", "tcp-evans"},
                }
                result.append(
                    inspect_zip(
                        archive,
                        manifests_root(out) / f"{source}.inventory.jsonl",
                        **limits,
                    )
                )
                for number, member in enumerate(args.nested_member or [], 1):
                    result.append(
                        inspect_nested_zip(
                            archive,
                            member,
                            manifests_root(out) / f"{source}.nested-{number}.inventory.jsonl",
                            **limits,
                        )
                    )
        elif args.command == "adopt":
            result = adopt_existing(out, args.source, args.headers)
        else:
            selected = expand_sources(
                args.source, default=[*SOURCE_CONFIGS, "gutenberg", COMMON_FILTERED]
            )
            result = []
            for source in selected:
                if source in SOURCE_CONFIGS:
                    result.append(source_status(out, source))
                elif source == "gutenberg":
                    try:
                        result.append(verify_gutenberg(out, hash_files=False))
                    except (OSError, ValueError, KeyError) as exc:
                        result.append(
                            {"source_id": "gutenberg", "state": "incomplete", "error": str(exc)}
                        )
                else:
                    try:
                        result.append(common_pile_status(out, source))
                    except (OSError, ValueError, KeyError) as exc:
                        result.append(
                            {
                                "source_id": COMMON_SOURCE,
                                "cli_source": source,
                                "state": "inconsistent",
                                "error": str(exc),
                            }
                        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
