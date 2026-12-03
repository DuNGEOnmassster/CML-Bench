"""Acquire and build source-linked TEI for native Simplified Chinese original stories
from the SCP Foundation Chinese Branch (scp-wiki-cn.wikidot.com) via the Crom GraphQL API.

License: CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/).
Only natively Simplified Chinese original fiction tales (tags: 原创 + 故事, excluding
non-narrative hubs, guides, meta/joke/art/adult/unfinished pages) with explicit author
attribution are admitted. No Traditional-to-Simplified conversion is ever performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

from .explorer_data.build_catalog import make_record

ROOT = Path(__file__).resolve().parent.parent
CROM_API = "https://api.crom.avn.sh/graphql"
LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"
LICENSE_EVIDENCE = "https://scp-wiki-cn.wikidot.com/licensing-guide"
USER_AGENT = "CMLBenchResearchCorpus/1.0 (CC-BY-SA-3.0 audited literary archive)"
CHANGES = (
    "依 SCP 基金會中文分部（CC BY-SA 3.0）原頁純文本移除站內導覽條、摺疊開關提示與著作資訊框，"
    "不作繁簡轉換、不改寫正文，保留原作者署名與來源連結並整理為 TEI。"
)

EXCLUDED_TAGS = {
    "搞笑", "中心", "中心页", "指导", "文章", "艺术作品", "竞赛", "组件",
    "作者", "成人内容", "补充材料", "主题版式", "管理", "散文", "诗歌",
    "待删除", "重写中", "翻译", "档案", "互动性", "合作", "设定",
}

# High-frequency distinctive Simplified vs Traditional character sets (read-only script detection; never converts text).
SIMP_CHARS = set("这为国说时来个们发后里对开过关点样经现动还进学体从无着种实给问机面头应长电处事当产将两义书买乱争于亚亲仅仓仪价众优会伟传伤伦伪伫伯伴伸似位低住体何余佛作你佣佩佳使例供依侠侦侧侨侮侯侵便促俄俊俗保信修俯俱俳俸俺俾倍倒候借倦伦")
TRAD_CHARS = set("這為國說時來個們發後裡對開過關點樣經現動還進學體從無著種實給問機面頭應長電處事當產將兩義書買亂爭於亞親僅倉儀價眾優會偉傳傷倫偽佇伯伴伸似位低住體何餘佛作你傭佩佳使例供依俠偵側僑侮侯侵便促俄俊俗保信修俯俱俳俸俺俾倍倒候借倦倫")
# Keep strictly disjoint distinctive pairs
_DISTINCT_SIMP = set("这为国说时来个们发后里对开过关点样经现动还进学体从无着种实给问机面头应长电处当产将两义书买乱争于亚亲仅仓仪价众优会伟传伤伦伪侨侦侧")
_DISTINCT_TRAD = set("這為國說時來個們發後裡對開過關點樣經現動還進學體從無著種實給問機面頭應長電處當產將兩義書買亂爭於亞親僅倉儀價眾優會偉傳傷倫偽僑偵側")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def is_native_simplified_chinese(text: str) -> tuple[bool, dict]:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    simp = sum(1 for ch in text if ch in _DISTINCT_SIMP)
    trad = sum(1 for ch in text if ch in _DISTINCT_TRAD)
    total_distinct = simp + trad
    ratio = (simp / total_distinct) if total_distinct > 0 else 0.0
    ok = cjk >= 800 and total_distinct >= 20 and ratio >= 0.85
    return ok, {"cjk_chars": cjk, "simp_hits": simp, "trad_hits": trad, "simp_ratio": round(ratio, 4)}


def clean_wikidot_text(raw_text: str) -> list[str]:
    """Remove Wikidot UI chrome (collapsible labels, info-bar headers, prev/next nav footers)."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove leading credit/info bar block if present before main narrative
    text = re.sub(r"^\s*著作信息[\s\S]{0,600}?(?:更多作品|返回|X\s*\n)", "\n", text)
    lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t\u00a0]+", " ", raw_line).strip()
        if not line:
            continue
        # Skip Wikidot UI toggles and series navigation bars
        if re.match(r"^[+＋–\-]\s*(show|hide|展开|折叠|隐藏|显示|打开|关闭)\b", line, re.I):
            continue
        if re.match(r"^[«‹<].*\|.*[>›»]$", line):
            continue
        if line in {"著作信息", "X", "评分:", "展开", "折叠", "隐藏", "显示"}:
            continue
        if re.match(r"^(?:作者|发布时间|原作者|译者|配图|图片来源|版权信息)[:：]", line) and len(line) < 120:
            continue
        if re.search(r"\{[a-zA-Z0-9_-]+:[^}]+\}", line) and ("margin:" in line or "font-size:" in line or "background:" in line):
            continue
        lines.append(line)
    # Trim trailing series nav or author notes if pure nav
    while lines and (lines[-1].startswith("«") or lines[-1].endswith("»") or "上一篇" in lines[-1] and "下一篇" in lines[-1] and len(lines[-1]) < 80):
        lines.pop()
    return lines


def crom_request(query: str, retries: int = 4) -> dict:
    payload = json.dumps({"query": query})
    last_err = None
    for attempt in range(retries):
        res = subprocess.run(
            [
                "curl", "-fsSL", "--connect-timeout", "15", "--max-time", "45",
                "-X", "POST", CROM_API,
                "-H", "Content-Type: application/json",
                "-H", f"User-Agent: {USER_AGENT}",
                "-d", payload,
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.startswith("{"):
            data = json.loads(res.stdout)
            if "errors" not in data:
                return data
            last_err = str(data["errors"][:2])
        else:
            last_err = res.stderr[:200] or f"exit={res.returncode}"
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Crom GraphQL request failed: {last_err}")


def canonical_https_url(url: str) -> tuple[str, str]:
    parsed = urlparse(url)
    slug = parsed.path.strip("/").lower()
    if not slug or not re.fullmatch(r"[a-z0-9][a-z0-9:_-]*", slug):
        raise ValueError(f"invalid_scp_slug:{url}")
    return f"https://scp-wiki-cn.wikidot.com/{slug}", slug.replace(":", "__")


def extract_author(node: dict) -> str:
    attrs = node.get("attributions") or []
    names = [
        (a.get("user") or {}).get("name", "").strip()
        for a in attrs
        if a.get("type") in {"AUTHOR", "REWRITE"} and (a.get("user") or {}).get("name")
    ]
    if not names:
        creator = ((node.get("wikidotInfo") or {}).get("createdBy") or {}).get("name", "").strip()
        if creator:
            names = [creator]
    return " / ".join(dict.fromkeys(names))


def derive_edition(root: Path, snapshot: dict) -> dict:
    folder = root / "dataset_sources/work/corpus/curated/scp_cn_fiction"
    slug = snapshot["slug"]
    title = snapshot["title"]
    author = snapshot["author"]
    url = snapshot["source_url"]
    paragraphs = snapshot["paragraphs"]
    raw_sha = snapshot["raw_sha256"]
    if not paragraphs or not author or not url.startswith("https://scp-wiki-cn.wikidot.com/"):
        raise ValueError(f"incomplete_scp_snapshot:{slug}")

    credit = (
        f"{author}，《{title}》，出自 SCP 基金會中文分部（{url}）。"
        f"依 CC BY-SA 3.0 授權發布。"
    )
    tei = ET.Element("TEI", xmlns="http://www.tei-c.org/ns/1.0")
    desc = ET.SubElement(ET.SubElement(tei, "teiHeader"), "fileDesc")
    titles = ET.SubElement(desc, "titleStmt")
    ET.SubElement(titles, "title").text = title
    ET.SubElement(titles, "author").text = author
    avail = ET.SubElement(ET.SubElement(desc, "publicationStmt"), "availability")
    ET.SubElement(avail, "licence", target=LICENSE).text = credit + " " + CHANGES
    ET.SubElement(ET.SubElement(desc, "sourceDesc"), "p").text = url
    body = ET.SubElement(ET.SubElement(tei, "text"), "body")
    div = ET.SubElement(body, "div", n="tale", corresp=url, label=title)
    total_chars = 0
    for p_text in paragraphs:
        ET.SubElement(div, "p").text = p_text
        total_chars += len(p_text)

    derived = ET.tostring(tei, encoding="utf-8", xml_declaration=True)
    derived_sha = sha(derived)
    out = folder / "tei" / f"{slug}-{raw_sha[:12]}.xml"
    write_file(out, derived)

    receipt = {
        "schema_version": "1.0",
        "source_id": "scp_cn_fiction",
        "slug": slug,
        "title": title,
        "author": author,
        "source_url": url,
        "rating": snapshot["rating"],
        "tags": snapshot["tags"],
        "created_at": snapshot["created_at"],
        "script_metrics": snapshot["script_metrics"],
        "raw_sha256": raw_sha,
        "rights_evidence": [LICENSE, LICENSE_EVIDENCE, url],
        "credit": credit,
        "changes": CHANGES,
        "file_sha256": derived_sha,
        "characters": total_chars,
        "paragraphs": len(paragraphs),
    }
    receipt_path = folder / "receipts" / (out.stem + ".json")
    receipt_bytes = json.dumps(receipt, ensure_ascii=False, indent=2).encode("utf-8")
    receipt_sha = sha(receipt_bytes)
    write_file(receipt_path, receipt_bytes)

    return make_record(
        "scp_cn_fiction",
        f"{slug}@{raw_sha[:12]}",
        title=title,
        author=author,
        language="zh-Hans",
        category="prose_fiction",
        worker_category="prose_fiction",
        source_url=url,
        bytes=len(derived),
        file_sha256=derived_sha,
        local_path=str(out.relative_to(root)),
        edition=f"SCP-CN 原创故事（评分 {snapshot['rating']}，原生简体中文）",
        work_key=slug,
        snapshot_path=str(receipt_path.relative_to(root)),
        snapshot_sha256=receipt_sha,
        quality_tier="community_rated_cc_by_sa_3_original",
        category_basis=f"SCP-CN original Simplified Chinese tale (rating={snapshot['rating']}, tags={','.join(snapshot['tags'][:6])})",
        item_license={
            "targets": [LICENSE],
            "statements": [credit, CHANGES],
            "evidence_urls": [url, LICENSE_EVIDENCE],
        },
        rights=credit + " CC BY-SA 3.0 " + LICENSE + " " + CHANGES,
        atlas_license="CC-BY-SA-3.0",
        attribution=credit,
        changes=CHANGES,
        reader_license=LICENSE,
        reader_attribution=credit,
        unit="provider edition",
        release_ready=False,
    )


def verify(row: dict, repo_root: Path = ROOT) -> dict:
    """Offline verification of receipt hash, file hash, CC BY-SA 3.0 license, and attribution."""
    if row.get("release_ready") is not False:
        raise ValueError("scp_cn_fiction_release_ready_must_be_false")
    if LICENSE not in (row.get("item_license") or {}).get("targets", []):
        raise ValueError("scp_cn_fiction_license_required")
    snap_sha = row.get("snapshot_sha256", "")
    snap_path = row.get("snapshot_path", "")
    if not re.fullmatch(r"[a-f0-9]{64}", snap_sha) or not snap_path:
        raise ValueError("scp_cn_fiction_receipt_required")
    full_snap = (repo_root / snap_path).resolve()
    if not full_snap.is_relative_to(repo_root.resolve()) or not full_snap.is_file():
        raise ValueError("scp_cn_fiction_receipt_missing")
    raw = full_snap.read_bytes()
    if sha(raw) != snap_sha:
        raise ValueError("scp_cn_fiction_receipt_hash_mismatch")
    evidence = json.loads(raw.decode("utf-8"))
    expected_sha = row.get("sha256") or row.get("file_sha256")
    if evidence.get("file_sha256") != expected_sha:
        raise ValueError("scp_cn_fiction_file_hash_mismatch")
    if not evidence.get("author") or not evidence.get("source_url", "").startswith("https://scp-wiki-cn.wikidot.com/"):
        raise ValueError("scp_cn_fiction_provenance_required")
    return evidence


def acquire_tales(
    root: Path = ROOT,
    min_rating: int = 20,
    max_editions: int = 800,
    max_api_pages: int = 35,
) -> dict:
    folder = root / "dataset_sources/work/corpus/curated/scp_cn_fiction"
    snap_dir = folder / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    seen_slugs: set[str] = set()
    skipped: dict[str, int] = {}

    def bump(reason: str):
        skipped[reason] = skipped.get(reason, 0) + 1

    cursor = None
    api_pages = 0
    while api_pages < max_api_pages and len(rows) < max_editions:
        after = f', after: "{cursor}"' if cursor else ""
        q = f"""
        {{
          pages(
            filter: {{
              url: {{ startsWith: "http://scp-wiki-cn.wikidot.com/" }}
              wikidotInfo: {{ tags: {{ eq: "故事" }}, rating: {{ gte: {min_rating} }} }}
            }}
            first: 50{after}
            sort: {{ key: RATING, order: DESC }}
          ) {{
            edges {{
              node {{
                url
                wikidotInfo {{ title rating tags createdAt createdBy {{ name }} textContent }}
                attributions {{ type user {{ name }} }}
              }}
            }}
            pageInfo {{ hasNextPage endCursor }}
          }}
        }}
        """
        data = crom_request(q)["data"]["pages"]
        api_pages += 1
        for edge in data["edges"]:
            if len(rows) >= max_editions:
                break
            node = edge["node"]
            wi = node.get("wikidotInfo") or {}
            tags = list(wi.get("tags") or [])
            tag_set = set(tags)
            if "原创" not in tag_set:
                bump("not_original_cn")
                continue
            if tag_set & EXCLUDED_TAGS:
                bump("excluded_tag")
                continue
            try:
                https_url, slug = canonical_https_url(node["url"])
            except ValueError:
                bump("invalid_url")
                continue
            if slug in seen_slugs:
                continue
            author = extract_author(node)
            if not author:
                bump("missing_author")
                continue
            raw_text = (wi.get("textContent") or "").strip()
            if len(raw_text) < 800:
                bump("short_raw_text")
                continue
            paragraphs = clean_wikidot_text(raw_text)
            cleaned_joined = "\n".join(paragraphs)
            ok_simp, metrics = is_native_simplified_chinese(cleaned_joined)
            if not ok_simp:
                bump("not_native_simplified_or_short")
                continue
            raw_bytes = json.dumps(node, ensure_ascii=False, sort_keys=True).encode("utf-8")
            snap = {
                "schema_version": "1.0",
                "slug": slug,
                "title": (wi.get("title") or slug).strip(),
                "author": author,
                "source_url": https_url,
                "rating": int(wi.get("rating") or 0),
                "tags": sorted(tag_set),
                "created_at": wi.get("createdAt") or "",
                "script_metrics": metrics,
                "raw_sha256": sha(raw_bytes),
                "paragraphs": paragraphs,
            }
            write_file(snap_dir / f"{slug}.json", json.dumps(snap, ensure_ascii=False, indent=2).encode("utf-8"))
            rec = derive_edition(root, snap)
            verify(rec, repo_root=root)
            rows.append(rec)
            seen_slugs.add(slug)
        print(f"Page {api_pages:2d}: collected={len(rows):4d}, skipped={skipped}", flush=True)
        if not data["pageInfo"]["hasNextPage"]:
            break
        cursor = data["pageInfo"]["endCursor"]

    manifest = root / "dataset_sources/work/corpus/manifests/scp-cn-simplified-fiction.jsonl"
    rows.sort(key=lambda r: r["id"])
    write_file(manifest, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    summary = {
        "editions": len(rows),
        "api_pages": api_pages,
        "min_rating": min_rating,
        "total_tei_bytes": sum(r["bytes"] for r in rows),
        "skipped": skipped,
        "manifest": str(manifest),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--min-rating", type=int, default=20)
    parser.add_argument("--limit", type=int, default=800)
    parser.add_argument("--max-api-pages", type=int, default=40)
    args = parser.parse_args()
    acquire_tales(
        root=args.root.resolve(),
        min_rating=args.min_rating,
        max_editions=args.limit,
        max_api_pages=args.max_api_pages,
    )


if __name__ == "__main__":
    main()
