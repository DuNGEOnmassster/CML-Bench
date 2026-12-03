"""Audit the fixed Vierthaler deposit and resume verified files using Dataverse's bundle API."""

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from .kanripo import ROOT, sha, write_file

VERSION = "https://dataverse.harvard.edu/api/datasets/:persistentId/versions/1.1?persistentId=doi:10.7910/DVN/GDYFAG"
CASES = {
    2795461: "廣東坊刊本，二卷八回，為《鴛鴦針》前二卷。此版本單位不可與四卷全書混計。",
}
MARKER = re.compile(r"(?m)^\s*~~~START\|([^\n\r|]+)\|START~~~[ \t]*$")
SOURCE_NOTICE = re.compile(
    r"(?:https?://[^\s<>]{5,115}|Project Gutenberg|古腾堡|版[權权]所有|版[權权]归|版[權权]歸|不得[转轉]載|禁止[转轉][載载]|仅供[^\n。]{0,15}(?:学习|研究)|僅供[^\n。]{0,15}(?:學習|研究)|[錄录]入[者制製人员人員：:]|電子版[製制]作|电子版[制製]作|掃校[：:]|扫校[：:]|製作[單单]位|制作单位|排校[：:])",
    re.I,
)
MODERN_APPARATUS = re.compile(
    r"(?m)^[\s　]*(?:版本[：:]|作者[：:]|[內内]容[：:]|前言\s*$|出版[說说]明|校[點点][說说]明|整理[說说]明|[編编]者按|[點点]校[說说]明|校[錄录][說说]明|底本[：:])"
)
HEADING = re.compile(
    r"(?m)^\s*(?:[第卷][ 　]*[〇零一二三四五六七八九十百千壹貳參肆伍陸柒捌玖拾\d]+[ 　]*[回卷折出節则則篇][^\r\n]{0,65})[ 　]*$"
)


def check(raw, item):
    if len(raw) != item["filesize"] or hashlib.md5(raw).hexdigest() != item["checksum"]["value"]:
        raise ValueError("Mismatched deposit file " + str(item["id"]))


def download_missing(files, directory):
    """One official bundle at a time. Valid files from complete bundles persist across retries."""
    missing = [r for r in files if not (directory / str(r["id"])).is_file()]
    pending = []
    total = 0
    for item in [*missing, None]:
        if pending and (not item or len(pending) >= 20 or total + item["filesize"] > 5_000_000):
            ids = ",".join(str(entry["id"]) for entry in pending)
            url = "https://dataverse.harvard.edu/api/access/datafiles/" + ids
            req = urllib.request.Request(
                url, headers={"User-Agent": "CML-Literary-Atlas/1.0 (humanities corpus intake)"}
            )
            limit = sum(entry["filesize"] for entry in pending) + 2_000_000
            if shutil.which('curl'):
                for attempt in range(3):
                    result = subprocess.run(['curl', '--silent', '--show-error', '--location', '--fail',
                                             '--proto', '=https', '--proto-redir', '=https', '--max-time', '120',
                                             '--max-filesize', str(limit), '--user-agent', req.get_header('User-agent'), url],
                                            capture_output=True)
                    if result.returncode not in {6, 7, 18, 28, 35, 52, 55, 56} or attempt == 2:
                        break
                    time.sleep(2 ** (attempt+1))
                if result.returncode:
                    raise OSError(result.stderr.decode(errors='replace').strip()[:220])
                payload = result.stdout
            else:
                with urllib.request.urlopen(req, timeout=120) as response:
                    payload = response.read(limit)
            with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
                for entry in pending:
                    raw = bundle.read(entry["filename"])
                    check(raw, entry)
                    write_file(directory / str(entry["id"]), raw)
            print(f"Verified {len(pending)} files, last ID {pending[-1]['id']}", flush=True)
            pending = []
            total = 0
            time.sleep(3)
        if item:
            pending.append(item)
            total += item["filesize"]


def inspect(raw, item):
    check(raw, item)
    try:
        value = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return {"verified_sha256": sha(raw), "text_state": "unsupported_encoding"}
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    boundaries = list(MARKER.finditer(value))
    notices = list(SOURCE_NOTICE.finditer(value))
    notes = list(MODERN_APPARATUS.finditer(value))
    stripped = MARKER.sub("", value)
    canonical = re.sub(r"\s+", "", stripped)
    return {
        "verified_sha256": sha(raw),
        "text_state": "source_available",
        "characters_without_markers_or_whitespace": len(canonical),
        "characters_sha256": sha(canonical.encode()),
        "replacement_characters": value.count("\ufffd"),
        "marker_count": len(boundaries),
        "marker_names": [m.group(1) for m in boundaries],
        "separate_chapter_heading_candidates": len(HEADING.findall(stripped)),
        "possible_modern_apparatus": [
            {"position": m.start(), "label": m.group().strip()} for m in notes
        ],
        "possible_embedded_source_or_rights_notices": [
            {"position": m.start(), "label": m.group()} for m in notices
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument(
        "--fetch-candidates",
        action="store_true",
        help="Resume missing literary candidates via official small bundles",
    )
    args = ap.parse_args()
    work = args.root / "dataset_sources/work"
    base = work / "open-source-candidate-review/harvard-vierthaler"
    base.mkdir(parents=True, exist_ok=True)
    metadata = base / "dataset-1.1.json"
    if not metadata.exists():
        with urllib.request.urlopen(VERSION, timeout=60) as response:
            write_file(metadata, response.read())
    version = json.loads(metadata.read_bytes())["data"]
    if (
        version["datasetPersistentId"],
        version["versionNumber"],
        version["versionMinorNumber"],
        version["versionState"],
        version["license"]["rightsIdentifier"],
    ) != ("doi:10.7910/DVN/GDYFAG", 1, 1, "RELEASED", "CC0-1.0"):
        raise ValueError("Unexpected Harvard dataset version or deposit license")
    native = {
        entry["dataFile"]["id"]: entry["dataFile"]
        for entry in version["files"]
        if not entry["restricted"]
    }
    if len(native) != 906:
        raise ValueError("Expected 906 public file entries")
    provenance = {
        r["harvard_file_id"]: r
        for line in (base / "rights/file-provenance-review.jsonl").read_text().splitlines()
        if (r := json.loads(line))
    }
    discovered = {
        r["file_id"]: r
        for r in json.loads((work / "harvard-zh-fiction/atlas-title-comparison.json").read_text())[
            "records"
        ]
    }
    if set(native) != set(provenance) or set(native) != set(discovered):
        raise ValueError("Source and deposited inventory disagree")
    storage = base / "files"
    storage.mkdir(exist_ok=True)
    fetch_error = None
    if args.fetch_candidates:
        try:
            download_missing(
                [v for k, v in native.items() if discovered[k].get("fiction_or_drama_candidate")],
                storage,
            )
        except (OSError, zipfile.BadZipFile, KeyError) as exc:
            fetch_error = str(exc)
    results = []
    counts = Counter()
    by_content = {}
    for key, item in native.items():
        attrs = discovered[key]
        rights = provenance[key]
        candidate = bool(attrs.get("fiction_or_drama_candidate"))
        row = {
            "file_id": key,
            "doi": item["pidURL"],
            "filename": item["filename"],
            "source_md5": item["checksum"]["value"],
            "bytes": item["filesize"],
            "literary_candidate": candidate,
            "title": attrs.get("stated_title"),
            "filename_author": attrs.get("filename_attributed_author"),
            "filename_period": attrs.get("filename_period"),
            "deposit_genre": attrs.get("deposit_genre"),
            "historical_catalog_title_evidence": rights.get("historical_catalog_title_evidence"),
            "collection_license": "CC0-1.0",
            "datacite_file_rights": rights["datacite_file_rights"],
            "redistribution_basis": "Original third-party transcription and any contemporary editorial contributions require independent source evidence.",
            "public_reader_approved": False,
        }
        if key == 2795643:
            row["explicit_editorial_credit"] = (
                "近代校點署褚家偉、掃校署江中魚；檔案附現代說明，未查到兩人的公開再許可。"
            )
        if key in CASES:
            row["known_source_extent"] = CASES[key]
        path = storage / str(key)
        if path.is_file():
            row.update(inspect(path.read_bytes(), item))
            counts["verified_source_files"] += 1
            if candidate:
                counts["verified_literary_candidates"] += 1
                if row.get("replacement_characters"):
                    counts["literary_files_with_replacement_characters"] += 1
                    counts["replacement_characters_in_literary_files"] += row[
                        "replacement_characters"
                    ]
                if row.get("text_state") == "unsupported_encoding":
                    counts["literary_files_with_unsupported_encoding"] += 1
            if row.get("characters_sha256") and candidate:
                by_content.setdefault(row["characters_sha256"], []).append(key)
        else:
            row["text_state"] = "not_downloaded"
        if candidate:
            counts["literary_candidates"] += 1
            for source_key, stat in (
                (
                    "possible_embedded_source_or_rights_notices",
                    "literary_files_with_possible_source_notices",
                ),
                ("possible_modern_apparatus", "literary_files_with_possible_modern_apparatus"),
            ):
                if row.get(source_key):
                    counts[stat] += 1
        results.append(row)
    for row in results:
        if row.get("characters_sha256") in by_content:
            row["matching_complete_deposit_texts"] = [
                k for k in by_content[row["characters_sha256"]] if k != row["file_id"]
            ]
    counts["exact_duplicate_literary_files_after_removing_record_markers_and_whitespace"] = sum(
        len(group) - 1 for group in by_content.values()
    )
    write_file(
        base / "body-review.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results).encode(),
    )
    summary = {
        "source": VERSION,
        "version": "1.1",
        "published_files": len(native),
        "counts": dict(counts),
        "directly_cleared_harvard_editions": 0,
        "directly_cleared_basis": "Harvard and Dataverse file-level evidence alone do not establish worldwide grants from the contributors of the upstream transcription.",
        "chapter_measure": "The depositor's START fields can be physical chunks inside a historical chapter. Marker counts do not establish complete chapter or work counts.",
        "rights_reference": "rights/rights-audit.json",
        "manifest": "body-review.jsonl",
    }
    prior_fetch = base / "last-bundle-attempt.json"
    if args.fetch_candidates:
        write_file(
            prior_fetch,
            json.dumps(
                {
                    "checked_at_epoch": time.time(),
                    "status": fetch_error or "complete",
                    "verified_literary_candidates": counts["verified_literary_candidates"],
                },
                indent=2,
            ).encode(),
        )
    if prior_fetch.exists():
        summary["last_bundle_attempt"] = json.loads(prior_fetch.read_bytes())
    write_file(
        base / "body-review-summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2).encode(),
    )
    print(json.dumps(summary["counts"]), flush=True)
    if fetch_error:
        raise SystemExit(fetch_error)


if __name__ == "__main__":
    main()
