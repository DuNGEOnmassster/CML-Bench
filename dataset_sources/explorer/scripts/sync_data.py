#!/usr/bin/env python3
"""Export a complete catalog with reading editions appropriate to its audience."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import unicodedata
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public/data"
COLUMNS = ("id", "source_id", "title", "author", "language", "category", "valid_segment_count",
           "independent_source_count", "rights_status", "source_url", "file_sha256", "detail_file")
FIRST_ID = {"private": "gutenberg:27166", "public": "kanripo:KR3l0099@18ae4dc1b566"}
OPEN_LICENSES = {
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC-BY-SA-3.0": "https://creativecommons.org/licenses/by-sa/3.0/",
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_packed(directory, prefix, value):
    data = gzip.compress(compact(value), compresslevel=6, mtime=0)
    name = f"{prefix}-{digest(data)[:20]}.bin"
    (directory / name).write_bytes(data)
    return name


def find_repo():
    for ancestor in (ROOT, *ROOT.parents):
        for path in (ancestor, ancestor / "repository"):
            if (path / "dataset_sources/work/corpus/explorer/catalog.sqlite").is_file():
                return path
    raise SystemExit("The production catalog and its dataset_sources module must be present to sync data.")


def safe_url(value):
    return value if isinstance(value, str) and value.startswith(("https://", "http://")) else ""


def verified_chapter(chapter, commit):
    url = chapter.get("source_url", "")
    if not re.fullmatch(r"[a-f0-9]{64}", chapter.get("sha256", "")):
        return False
    if re.fullmatch(r"https://zh\.wikisource\.org/w/index\.php\?title=[^&#]+&oldid=\d+", url):
        return True
    path = chapter.get("file", "")
    return (re.fullmatch(r"(?:Book|Work)/[\w/-]+/\d+\.md", path)
            and re.fullmatch(r"[a-f0-9]{40}", chapter.get("git_blob", ""))
            and url == f"https://github.com/open-guji/book-text/blob/{commit}/{path}")


def export(repo, directory, audience):
    sys.path.insert(0, str(repo))
    from dataset_sources.explorer_data.build_catalog import (
        LITERARY_EDITION_MANIFESTS, edition_manifest_path, emotion_excerpts, jsonl, merge_segment_counts, normalized,
        read_body, read_json, read_summary, segment_stats,
    )
    from dataset_sources.worker import body_blocks, quality, segment

    base = repo / "dataset_sources/work/corpus/explorer"
    db_path = base / "catalog.sqlite"
    con = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    con.execute("BEGIN")
    pipeline = repo / "dataset_sources/work/pipeline/segments.sqlite3"
    worker = sqlite3.connect(f"{pipeline.as_uri()}?mode=ro", uri=True)
    worker.execute("BEGIN")
    config = json.loads((repo / "dataset_sources/worker.config.json").read_text())
    summary = read_summary(db_path)
    stats = segment_stats(db_path)
    workers = stats["records"]
    reviewed_exclusions = read_json(repo / "dataset_sources/openguji-exclusions.json", {})
    reviewed_exclusions.update(read_json(repo / "dataset_sources/gutenberg-exclusions.json", {}))
    gutenberg_ranges = read_json(repo / "dataset_sources/gutenberg-body-ranges.json", {})
    oxford_holds = read_json(repo / "dataset_sources/work/textcourt-verification/catalog-only-reasons-current.json", {}).get("rows", {})
    extents = read_json(repo / "dataset_sources/work/open-source-candidate-review/openguji-edition-extents.json", {})
    source_manifests = {}
    reviewed_scopes = {}
    for name, filenames in LITERARY_EDITION_MANIFESTS.items():
        source_manifests[name] = editions = {}
        for filename in filenames:
            for item in jsonl(edition_manifest_path(repo, filename)):
                if item["source_id"] != name or item["id"] in editions:
                    raise ValueError(f"Inconsistent or duplicate edition in {filename}: {item['id']}")
                editions[item["id"]] = item["file_sha256"]
                if filename.endswith(("-reviewed-fiction.jsonl", "-final-fiction.jsonl")) and item.get("source_scope"):
                    reviewed_scopes[item["id"]] = item["source_scope"]
    # Never transfer local machine paths or arbitrary worker diagnostic strings.
    for source in summary["sources"]:
        for key in ("raw_path", "manifest", "local_path"):
            source.pop(key, None)
    for key in ("pid", "detail"):
        summary.get("segment_pipeline", {}).pop(key, None)
    previews = (json.loads((base / "preview-details.json").read_text())["records"]
                if audience == "private" else {})
    approval = repo / "dataset_sources/reports/gutenberg-zh-dashboard-rights-2026-12-02.json"
    pg_assessments = json.loads(approval.read_text())["records"]
    private_pg = pg_assessments if audience == "private" else {}
    audits = {}
    for report in sorted((repo / "dataset_sources/reports").glob("chinese-inventory-audit*.json")):
        for item in json.loads(report.read_text()).get("records", []):
            audits[item["record_id"]] = {k: item[k] for k in ("reviewed_category", "decision", "rights_review") if k in item}
    cross_sources = dict(con.execute("""SELECT body_hash,COUNT(DISTINCT source_id) FROM records
        WHERE body_hash IS NOT NULL GROUP BY body_hash HAVING COUNT(DISTINCT source_id)>1"""))
    manifest = {"columns": COLUMNS, "shards": [], "complete": True, "audience": audience, "quality_notes": {},
                "quality_evidence": {}, "edition_scopes": {}, "provider_originals": {}}
    counts, body_counts = Counter(), Counter()
    first = None
    rows = []
    group = None

    def flush():
        if not rows:
            return
        src, lang = group
        manifest["shards"].append({
            "file": write_packed(directory, "catalog", rows), "count": len(rows), "source": src,
            "language": lang, "categories": dict(Counter(r[5] for r in rows)),
            "first": rows[0][0], "last": rows[-1][0],
        })
        rows.clear()

    def chinese_detail(rec):
        license_url = OPEN_LICENSES.get(rec.get("atlas_license"))
        cleared = (license_url and license_url in rec.get("item_license", {}).get("targets", [])
                   and rec.get("attribution") and rec.get("changes") and rec.get("repo_commit")
                   and rec.get("source_url") and rec["source_id"] in {"kanripo", "shiqu", "openguji"})
        oxford = None
        facsimile = None
        zh_ws = None
        scp_cn = None
        if rec["source_id"] == "wikimedia_facsimile":
            from dataset_sources.wikimedia_facsimile import verify
            facsimile = verify(rec, repo_root=repo)
            license_url = safe_url(facsimile["license_url"])
            cleared = bool(license_url and facsimile["id"] == rec["id"] and facsimile["attribution"]
                           and facsimile["pages"] and facsimile["scope"])
        if rec["source_id"] == "textcourt":
            from dataset_sources.textcourt import verify
            oxford = verify(rec)
            cleared = license_url == oxford["license_url"]
        if rec["source_id"] == "zh_wikisource_editions":
            from dataset_sources.zh_wikisource_editions import verify as verify_zh_ws
            zh_ws = verify_zh_ws(rec, repo_root=repo)
            cleared = bool(license_url and license_url in rec.get("item_license", {}).get("targets", [])
                           and rec.get("attribution") and rec.get("changes") and rec.get("source_url"))
        if rec["source_id"] == "scp_cn_fiction":
            from dataset_sources.scp_cn_fiction import verify as verify_scp_cn
            scp_cn = verify_scp_cn(rec, repo_root=repo)
            cleared = bool(license_url and license_url in rec.get("item_license", {}).get("targets", [])
                           and rec.get("attribution") and rec.get("changes") and rec.get("source_url"))
        if audience == "public" and not cleared:
            return None
        pg = private_pg.get(rec["id"], {})
        if rec["source_id"] == "gutenberg" and not (
            pg.get("display_allowed") and pg.get("asset_sha256") == rec.get("file_sha256")
            and pg.get("source_url") == rec.get("source_url")
        ):
            return None
        path = (repo / rec["local_path"]).resolve()
        if not path.is_relative_to(repo) or not path.is_file():
            raise ValueError("Chinese source path unavailable: " + rec["id"])
        raw = path.read_bytes()
        if digest(raw) != rec["file_sha256"]:
            raise ValueError("Chinese source hash changed: " + rec["id"])
        meta = worker.execute("SELECT metadata,state,error FROM records WHERE record_id=?", (rec["id"],)).fetchone()
        state = workers.get(rec["id"], {}).get("state")
        if not meta:
            return None
        if state != meta[1]:
            raise ValueError("Worker snapshot is behind the database: " + rec["id"])
        reading_only = cleared and state == "rejected" and (meta[2] or "").startswith("no_quality_segments:")
        source = json.loads(meta[0])
        if source["sha256"] != rec["file_sha256"]:
            raise ValueError("Worker edition differs: " + rec["id"])
        if state != "complete" and not reading_only:
            if cleared and (state in {"pending", "processing", "retry"} or meta[2] == "asset_sha256_mismatch"):
                raise ValueError("Incomplete worker verification for " + rec["id"])
            return None
        detail = {"rights": rec.get("rights"), "edition_audit": audits.get(rec["id"]), "release_ready": False}
        if reading_only:
            detail["reading_only_note"] = "本版原文已通过来源及授权核查。此版暂无通过研究片段质量检查的段落。"
        elif facsimile and state == "complete" and not rec.get("valid_segment_count"):
            detail["reading_only_note"] = "各篇均可按影印原页对读。单篇正文不足 500 字符，本版计入 0 个有效研究片段。"
        if rec["source_id"] == "gutenberg":
            text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
            a = re.search(r"(?im)^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\*\*\*[^\n]*\n", text)
            b = re.search(r"(?im)^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\*\*\*", text)
            if not a or not b or b.start() <= a.end() or "1.E.8." not in text[b.end():]:
                return None
            # Keep original attribution, usage terms and each edition's complete license accessible.
            license_data = (text[:a.start()] + "\n\n" + text[b.start():]).encode()
            license_file = f"notice-{digest(license_data)[:20]}.txt"
            (directory / license_file).write_bytes(license_data)
            detail["license_url"] = f"/data/catalog/{license_file}"
            original_file = f"original-{rec['file_sha256']}.txt"
            (directory / original_file).write_bytes(raw)
            detail.update(original_url=f"/data/catalog/{original_file}", attribution=pg.get("credits"),
                          atlas_license="Project Gutenberg License", usage_notice=text[:a.start()].strip(),
                          changes="閱讀版規範化空白，正本保留提供方格式和完整通知。")
        elif facsimile and cleared:
            evidence = {k: facsimile[k] for k in ("id", "source_id", "source_url", "pdf_url", "pdf_sha256",
                         "title", "scope", "attribution", "license_url", "changes")}
            evidence["pages"] = []
            for page in facsimile["pages"]:
                entry = {k: page[k] for k in ("locator", "section", "section_title", "folio", "page_start", "page_end", "url")}
                entry["sha256"] = digest(page["text"].encode())
                evidence["pages"].append(entry)
            raw_receipt = compact(evidence)
            receipt_file = f"provenance-{digest(raw_receipt)[:20]}.json"
            (directory / receipt_file).write_bytes(raw_receipt)
            detail.update(license_url=license_url, atlas_license="公共领域（底本与影印）", attribution=facsimile["attribution"],
                          changes=facsimile["changes"], edition_scope=facsimile["scope"],
                          original_url=facsimile["pdf_url"], provenance_url=f"/data/catalog/{receipt_file}")
        elif oxford:
            if state != "complete":
                raise ValueError("TEXTCOURT production verification missing: " + rec["id"])
            from dataset_sources import textcourt
            code = oxford["script"]
            if textcourt.reviewed()[code].get("layout") in {"single-folios", "qing-music", "qing-excerpt-units"}:
                folios = textcourt.pages(raw, code)
                for page, member in zip(folios, oxford["source_members"], strict=True):
                    if page["locator"] != member["locator"] or digest(page["text"].encode()) != member["sha256"]:
                        raise ValueError("Oxford source label belongs to another page: " + code)
                    member["source_first_lb_n"] = page.get("source_first_lb_n", page.get("source_lb_start"))
                    member["source_last_lb_n"] = page.get("source_last_lb_n", page.get("source_lb_end"))
            evidence = compact(oxford)
            receipt_file = f"provenance-{digest(evidence)[:20]}.json"
            (directory / receipt_file).write_bytes(evidence)
            detail.update(license_url=license_url, atlas_license=rec["atlas_license"],
                          attribution=oxford["credit"], changes=oxford["changes"],
                          edition_scope=oxford["edition_scope"], edition=oxford["script"],
                          bibliographic_url=oxford["item_url"], original_url=oxford["xml_url"],
                          provenance_url=f"/data/catalog/{receipt_file}")
        elif scp_cn and cleared:
            changes_text = rec["changes"] + " 網頁閱讀版規範化空白，選段按此正文的 Unicode 字符定位。"
            evidence = {k: scp_cn[k] for k in ("source_url", "author", "rating", "tags", "created_at",
                        "script_metrics", "raw_sha256", "file_sha256", "characters", "paragraphs") if k in scp_cn}
            evidence["license_url"] = license_url
            evidence["credit"] = rec["attribution"]
            evidence["changes"] = changes_text
            evidence["license_evidence"] = [safe_url(url) for url in rec["item_license"].get("evidence_urls", [])]
            receipt_file = f"provenance-{digest(compact(evidence))[:20]}.json"
            (directory / receipt_file).write_bytes(compact(evidence))
            detail.update(license_url=license_url, atlas_license=rec["atlas_license"],
                          attribution=rec["attribution"], edition=rec.get("edition"),
                          changes=changes_text,
                          edition_scope=f"SCP-CN 原创简体中文故事（社区评分 {scp_cn.get('rating', 0)}，{scp_cn.get('paragraphs', 0)} 段）",
                          edition_review="已核对 CC BY-SA 3.0 协议、原作者署名与原生简体字形（未做繁简转换）。",
                          provenance_url=f"/data/catalog/{receipt_file}")
        elif zh_ws and cleared:
            changes_text = rec["changes"] + " 網頁閱讀版規範化空白，選段按此正文的 Unicode 字符定位。"
            evidence = {k: zh_ws[k] for k in ("source_url", "index_revid", "index_raw_sha256",
                        "source_tree_sha256", "catalog_scope", "source_members", "credit",
                        "file_sha256", "characters") if k in zh_ws}
            evidence["license_url"] = license_url
            evidence["credit"] = rec["attribution"]
            evidence["changes"] = changes_text
            evidence["license_evidence"] = [safe_url(url) for url in rec["item_license"].get("evidence_urls", [])]
            receipt_file = f"provenance-{digest(compact(evidence))[:20]}.json"
            (directory / receipt_file).write_bytes(compact(evidence))
            detail.update(license_url=license_url, atlas_license=rec["atlas_license"],
                          attribution=rec["attribution"], edition=rec.get("edition"),
                          changes=changes_text,
                          edition_scope=f"本版收录 {len(zh_ws['source_members'])} 个固定修订节/回（{zh_ws.get('catalog_scope', '')}）",
                          edition_review="已核对中文维基文库固定修订版（oldid）与公版原作身份；具体纸本底本校勘待人工复核。",
                          provenance_url=f"/data/catalog/{receipt_file}")
        elif cleared:
            detail.update(license_url=license_url, atlas_license=rec["atlas_license"],
                          attribution=rec["attribution"], edition=rec.get("edition"), repo_commit=rec["repo_commit"],
                          changes=rec["changes"] + " 網頁閱讀版規範化空白，選段按此正文的 Unicode 字符定位。")
            receipt_data = (repo / rec["snapshot_path"]).read_bytes()
            if digest(receipt_data) != rec["snapshot_sha256"]:
                raise ValueError("Source receipt changed: " + rec["id"])
            receipt = json.loads(receipt_data)
            if receipt["file_sha256"] != rec["file_sha256"] or receipt["repo_commit"] != rec["repo_commit"]:
                raise ValueError("Source receipt applies to a different edition: " + rec["id"])
            evidence = {k: receipt[k] for k in ("repo_commit", "source_url", "edition", "source_members", "credit",
                        "changes", "file_sha256", "known_issues") if k in receipt}
            evidence["license_url"] = license_url
            evidence["credit"] = rec["attribution"]
            evidence["changes"] = detail["changes"]
            evidence["license_evidence"] = [safe_url(url) for url in rec["item_license"].get("evidence_urls", [])]
            if rec["source_id"] == "openguji":
                members = receipt.get("chapters", [])
                if (not members or not any(f"/blob/{rec['repo_commit']}/" in url for url in evidence["license_evidence"])
                    or any(not verified_chapter(chapter, rec["repo_commit"]) for chapter in members)):
                    raise ValueError("Missing pinned chapter or license evidence: " + rec["id"])
                evidence["source_members"] = members
                evidence["edition_note"] = receipt.get("edition_note")
                detail["edition_review"] = "各章已核对固定电子来源，具体纸本底本及原作完整性待人工校勘。"
                if rec["id"] in reviewed_scopes:
                    detail["source_review"] = evidence["source_review"] = reviewed_scopes[rec["id"]]
                included = sum(chapter.get("characters", 1) > 0 for chapter in members)
                detail["edition_scope"] = (f"本版收录 {len(members)} 个来源章节" if included == len(members)
                                           else f"本版核对 {len(members)} 个来源文件，其中 {included} 个收有正文")
                if rec.get("bibliographic_source"):
                    evidence["bibliographic_source"] = safe_url(rec["bibliographic_source"])
                    evidence["bibliographic_sha256"] = rec["bibliographic_sha256"]
                    detail["bibliographic_url"] = evidence["bibliographic_source"]
                    if rec.get("bibliographic_measure"):
                        detail["bibliographic_measure"] = rec["bibliographic_measure"]
                        evidence["bibliographic_measure"] = detail["bibliographic_measure"]
                if len(members) == 1:
                    title = parse_qs(urlparse(members[0]["source_url"]).query).get("title", [""])[0]
                    if "/" in title:
                        detail["edition_scope"] += f"（{title.rsplit('/', 1)[1]}）"
            elif rec["source_id"] == "shiqu":
                detail["edition_scope"] = f"本版收录 {len(evidence['source_members'])} 个来源章节文件"
                detail["edition_review"] = "各章来源列明网络转录的收录范围。具体纸本底本及原作完整性待考。"
            elif rec["source_id"] == "kanripo":
                detail["edition_scope"] = f"本版收录 {len(evidence['source_members'])} 个来源卷文件"
                if rec["id"] in reviewed_scopes:
                    detail["edition_scope"] = detail["source_review"] = evidence["source_review"] = reviewed_scopes[rec["id"]]
            receipt_file = f"provenance-{digest(compact(evidence))[:20]}.json"
            (directory / receipt_file).write_bytes(compact(evidence))
            detail["provenance_url"] = f"/data/catalog/{receipt_file}"
        else:
            return None
        blocks = body_blocks(raw, source)
        body = " ".join(x["text"] for x in blocks)
        positions = []
        numbered = []
        boundaries = []
        source_ranges = []
        cursor = 0
        for block in blocks:
            # One fixed Wiki revision can contain several chapters, each starting at p[0].
            # Keep the occurrence in reading order even when upstream locator names repeat.
            numbered.append({"locator": len(positions), "text": block["text"],
                             "break_before": block.get("break_before", False)})
            if cursor and block.get("break_before"):
                boundaries.append(cursor)
            positions.append((cursor, block["text"]))
            if oxford:
                member = oxford["source_members"][len(positions) - 1]
                if member["locator"] != block["locator"] or member["sha256"] != digest(block["text"].encode()):
                    raise ValueError("Oxford folio mismatch: " + rec["id"])
                source_ranges.append([cursor, cursor + len(block["text"]), member["source_url"],
                                      member["folio"], member["first_lb"], member["last_lb"]])
                if "source_first_lb_n" in member:
                    source_ranges[-1].extend((member["source_first_lb_n"], member["source_last_lb_n"]))
            elif facsimile:
                page = facsimile["pages"][len(positions) - 1]
                if page["locator"] != block["locator"] or page["text"] != block["text"] or not safe_url(page["url"]):
                    raise ValueError("Facsimile source page does not match the worker block: " + rec["id"])
                source_ranges.append([cursor, cursor + len(block["text"]), page["url"],
                                      page["folio"], page["section_title"]])
            elif cleared:
                # The worker may disambiguate repeated wiki revisions with a local
                # section marker. The web link must point to the cited upstream page.
                link = safe_url(re.sub(r"(?:#section=[^/]+)?/p\[\d+\]$", "", block["locator"]))
                if link:
                    end = cursor + len(block["text"])
                    if source_ranges and source_ranges[-1][2] == link:
                        source_ranges[-1][1] = end
                    else:
                        source_ranges.append([cursor, end, link])
            cursor += len(block["text"]) + 1
        spans = []
        stored = worker.execute(
            "SELECT ordinal,segment_sha256,locator FROM record_segments WHERE record_id=? ORDER BY ordinal", (rec["id"],))
        replay = ((text, loc) for text, loc in segment(numbered, config["min_chars"], config["max_chars"])
                  if not quality(text, config["min_chars"]))
        for (ordinal, key, locator), (source_text, locators) in zip(stored, replay, strict=True):
            source_locators = [dict(loc, block=blocks[loc["block"]]["locator"]) for loc in locators]
            if source_locators != json.loads(locator):
                raise ValueError(f"Worker locator mismatch for {rec['id']} segment {ordinal}")
            pieces = []
            for loc in locators:
                base_offset, block = positions[loc["block"]]
                fragment = block[loc["start"]:loc["end"]]
                part = fragment.strip()
                if part:
                    start = base_offset + loc["start"] + len(fragment) - len(fragment.lstrip())
                    pieces.append((start, start + len(part), part))
            start, end = pieces[0][0], pieces[-1][1]
            value = body[start:end]
            exact = " ".join(x[2] for x in pieces)
            if exact != source_text or digest(unicodedata.normalize("NFKC", normalized(exact)).casefold().encode()) != key:
                raise ValueError(f"Worker fingerprint mismatch for {rec['id']} segment {ordinal}")
            if value != exact:
                raise ValueError(f"Noncontiguous display offsets for {rec['id']} segment {ordinal}")
            spans.append([ordinal, key, start, end])
        if len({span[1] for span in spans}) != (rec["valid_segment_count"] or 0):
            raise ValueError("Worker and catalog segment counts differ: " + rec["id"])
        excerpts = []
        if facsimile:
            for start, stop in zip([0, *boundaries], [*boundaries, len(body)], strict=True):
                text = body[start:stop].rstrip()
                if text:
                    excerpts.append({"start": start, "end": start + len(text), "text": text,
                                     "method": "按影印本篇章界线选录"})
            detail["unit_starts"] = boundaries
        elif boundaries:
            for start, end in zip([0, *boundaries], [*boundaries, len(body)]):
                for item in emotion_excerpts(body[start:end].rstrip(), rec["language"]):
                    item["start"] += start
                    item["end"] += start
                    excerpts.append(item)
            excerpts.sort(key=lambda x: -x.get("score", 0))
            excerpts = sorted(excerpts[:6], key=lambda x: x["start"])
            detail["unit_starts"] = boundaries
        else:
            excerpts = emotion_excerpts(body, rec["language"])
        detail.update(body_text=body, normalized_body_sha256=digest(body.encode()),
                      excerpts=excerpts, validated_spans=spans,
                      source_ranges=source_ranges)
        return detail

    inventory = con.execute("""SELECT record_json,body_hash FROM records ORDER BY
        CASE WHEN language='zh' THEN 0 ELSE 1 END,source_id,language,id""")
    for encoded, body_hash in inventory:
        rec = json.loads(encoded)
        src, lang = rec["source_id"], rec["language"]
        if src in source_manifests and source_manifests[src].pop(rec["id"], None) != rec["file_sha256"]:
            raise ValueError("Production catalog differs from the collected edition: " + rec["id"])
        if group != (src, lang) or len(rows) == 2400:
            flush()
            group = (src, lang)
        merge_segment_counts(rec, stats)
        excluded = reviewed_exclusions.get(rec["id"])
        if excluded:
            if (not rec.get("catalog_only") or rec.get("file_sha256") != excluded["expected_file_sha256"]
                    or rec["category"] != excluded["category"] or rec.get("valid_segment_count") != 0
                    or worker.execute("SELECT 1 FROM record_segments WHERE record_id=? LIMIT 1", (rec["id"],)).fetchone()):
                raise ValueError("Rebuild catalog and worker totals after the edition review: " + rec["id"])
            manifest["quality_notes"][rec["id"]] = excluded["reason"]
            manifest["quality_evidence"][rec["id"]] = [u for u in excluded["evidence_urls"] if safe_url(u)]
        elif rec.get("catalog_only") and rec.get("quality_notice"):
            manifest["quality_notes"][rec["id"]] = rec["quality_notice"]
            manifest["quality_evidence"][rec["id"]] = [u for u in rec.get("evidence_urls", []) if safe_url(u)]
            if rec["source_id"] == "textcourt" and re.fullmatch(
                    r"https://ndownloader\.figshare\.com/files/[0-9]+", rec.get("provider_text_url", "")):
                manifest["provider_originals"][rec["id"]] = rec["provider_text_url"]
                code = rec["id"].split(":", 1)[1].split("@", 1)[0]
                decision = oxford_holds.get(code, {})
                if decision.get("sha256") == rec["file_sha256"] and decision.get("source") == rec["source_url"]:
                    manifest["quality_notes"][rec["id"]] = f"本版暂收书目。逐本复核结果为「{decision['classification']}」。可前往牛津查阅此版原件。"
        elif rec["id"] in gutenberg_ranges:
            decision = gutenberg_ranges[rec["id"]]
            if rec["file_sha256"] != decision["expected_file_sha256"]:
                raise ValueError("Reviewed Gutenberg boundaries refer to another edition: " + rec["id"])
            manifest["quality_notes"][rec["id"]] = decision["reason"]
        rec["source_url"] = safe_url(rec.get("source_url"))
        rec["independent_source_count"] = cross_sources.get(body_hash, 1)
        detail = None
        if not rec.get("catalog_only") and "zh" in rec.get("languages", []):
            detail = chinese_detail(rec)
        if detail and rec["id"] in extents:
            extent = extents[rec["id"]]
            if extent["expected_file_sha256"] != rec["file_sha256"]:
                raise ValueError("Reviewed scope belongs to another electronic edition: " + rec["id"])
            manifest["edition_scopes"][rec["id"]] = {"note": extent["edition_scope"],
                    "source": safe_url(extent.get("bibliographic_source")), "measure": extent.get("cataloged_measure")}
        if detail and detail.get("body_text"):
            body_counts[lang] += 1
            counts["span_occurrences"] += len(detail["validated_spans"])
            counts["segment_links"] += rec["valid_segment_count"] or 0
        elif rec["id"] in previews and "zh" not in rec.get("languages", []):
            old = previews[rec["id"]]
            excerpts = old.get("excerpts") or []
            if excerpts:
                try:
                    body = normalized(read_body(rec, repo))
                except (OSError, ValueError, SyntaxError):
                    body = ""
                excerpts = [dict(ex) for ex in excerpts if body[ex["start"]:ex["end"]] == ex["text"]]
                for ex in excerpts:
                    pos = max(0, ex["start"] - 220)
                    ex.update(context_start=pos, context_text=body[pos:ex["end"] + 220])
            if excerpts:
                detail = {"excerpts": excerpts, "rights": rec.get("rights"),
                          "normalized_body_sha256": digest(body.encode())}
        if detail:
            rec["detail_file"] = write_packed(directory, "edition", detail)
            counts["reader_editions"] += 1
        values = [rec.get(k) for k in COLUMNS]
        if rec["id"] == FIRST_ID[audience] or (first is None and detail and detail.get("body_text")):
            first = dict(zip(COLUMNS, values))
        rows.append(values)
    flush()
    total = sum(s["count"] for s in manifest["shards"])
    if total != summary["catalog_records"]:
        raise ValueError("Catalog and summary counts disagree; sync again after catalog refresh.")
    if any(source_manifests.values()):
        raise ValueError("Collected editions are missing from the production catalog.")
    if audience == "public" and not body_counts:
        raise ValueError("Public export has no eligible Chinese full texts. Previous snapshot retained.")
    known = {s["source_id"] for s in summary["sources"]}
    for item in summary["catalog_sources"]:
        if item["id"] not in known and item["id"] not in {"tcp_ecco", "tcp_evans"}:
            summary["sources"].append({"source_id": item["id"], "label": item["id"],
                                       "catalog_records": item["count"], "valid_segments":
                                       stats.get("per_source", {}).get(item["id"], {}).get("validated_research_segments")})
    summary["source_count"] = len(summary["sources"])
    summary["online_chinese_fulltexts"] = sum(body_counts.values())
    manifest.update(total=total, initialRecord=first, summary=summary, coverage={
        **counts, "chinese_fulltexts": sum(body_counts.values()), "fulltext_by_primary_language": body_counts,
    })
    (directory / "manifest.json").write_bytes(compact(manifest))
    con.close()
    worker.close()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audience", choices=("public", "private"), default="public")
    args = parser.parse_args()
    repo = find_repo()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        directory = Path(tmp)
        result = export(repo, directory, args.audience)
        out = PUBLIC / "catalog"
        out.mkdir(exist_ok=True)
        # Immutable content first. Switch the complete manifest only after successful verification.
        files = {path.name for path in directory.iterdir()}
        for path in directory.iterdir():
            if path.name != "manifest.json":
                path.replace(out / path.name)
        (directory / "manifest.json").replace(out / "manifest.json")
        for path in out.iterdir():
            if path.name not in files and path.name.startswith(("edition-", "catalog-", "notice-", "original-", "provenance-")):
                path.unlink()
    # The old sample-only UI copied source paths into its public previews.
    for base in (PUBLIC, ROOT / "src/generated"):
        for name in ("preview.json", "preview-details.json", "summary.json", "segment-stats.json"):
            (base / name).unlink(missing_ok=True)
    print(json.dumps({"audience": args.audience, "catalog_records": result["total"],
                      "shards": len(result["shards"]), **result["coverage"]}))


if __name__ == "__main__":
    main()
