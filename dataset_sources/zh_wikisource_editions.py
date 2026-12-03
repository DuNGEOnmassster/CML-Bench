"""Acquire and build source-linked TEI from revision-pinned zh.wikisource editions.

Covers audited globally public-domain Chinese stage plays (Yuan zaju, Ming/Qing chuanqi)
and novels/prose fiction (premodern and authors deceased <= 1955) under CC BY-SA 4.0.
Each page is pinned to its MediaWiki revision id (`oldid`), saved with its SHA-256 receipt,
and deterministically transformed into TEI XML with per-section source locators.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path

from .explorer_data.build_catalog import make_record

ROOT = Path(__file__).resolve().parent.parent
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
API_URL = "https://zh.wikisource.org/w/api.php"
USER_AGENT = "CMLBenchResearchCorpus/1.0 (https://github.com/textcreationpartnership; polite audited archive)"
CHANGES = (
    "依中文維基文庫固定修訂版（oldid）移除頁首導覽、目錄框、編輯按鈕與分類標籤，"
    "保留電子底本原字形與折齣回目結構，整理為 TEI 並逐節附原頁修訂連結。"
)

# Audited Batch 1: globally public-domain originals (premodern or author deceased <= 1955)
# with CC BY-SA 4.0 zh.wikisource transcription layer.
# Each entry: slug -> (wikisource_title, author, dynasty_or_death, kind, mode, scope)
# mode: "single" (single full-text page) or "toc_subpages" (index page listing subpages)
CURATED_WORKS: dict[str, tuple[str, str, str, str, str, str]] = {
    # --- Yuan Zaju Stage Plays (元雜劇, 全球公版原作) ---
    "zhangxie-zhuangyuan": ("張協狀元", "九山書會（宋元）", "宋元", "stage_play", "single", "宋元南戲全本（永樂大典本系統）"),
    "jiangsangshen": ("降桑椹蔡順奉母", "劉唐卿（元）", "元", "stage_play", "single", "元雜劇全本"),
    "hulaoguan-sanzhan-lubu": ("虎牢關三戰呂布", "鄭光祖（元）", "元", "stage_play", "single", "元雜劇全本"),
    "fengxue-yuqiaoji": ("朱太守風雪漁樵記", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "peidu-huandai": ("山神廟裴度還帶", "關漢卿（元）", "元", "stage_play", "single", "元雜劇全本"),
    "liuhong-jiabi": ("施仁義劉弘嫁婢", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "taohuanv-zhougong": ("桃花女破法嫁周公", "王曄（元）", "元", "stage_play", "single", "元雜劇全本"),
    "zoumeixiang": ("㑳梅香騙翰林風月", "鄭光祖（元）", "元", "stage_play", "single", "元雜劇全本"),
    "pangjuan-malingdao": ("龐涓夜走馬陵道", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "lianhuanji": ("錦雲堂暗定連環計", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "yiqiao-jinlv": ("張子房圯橋進履", "李文蔚（元）", "元", "stage_play", "single", "元雜劇全本"),
    "wuhouyan": ("劉夫人慶賞五侯宴", "關漢卿（元）", "元", "stage_play", "single", "元雜劇全本"),
    "zhaoshi-guer": ("冤報冤趙氏孤兒", "紀君祥（元）", "元", "stage_play", "single", "元雜劇全本（楔子及五折）"),
    "dongtanglao": ("東堂老勸破家子弟", "秦簡夫（元）", "元", "stage_play", "single", "元雜劇全本"),
    "kanqiannu": ("看錢奴買冤家債主", "鄭廷玉（元）", "元", "stage_play", "single", "元雜劇全本"),
    "huilanji": ("包待制智賺灰欄記", "李潛夫（元）", "元", "stage_play", "single", "元雜劇全本"),
    "hehanshan": ("相國寺公孫合汗衫", "張國賓（元）", "元", "stage_play", "single", "元雜劇全本"),
    "gejiang-douzhi": ("兩軍師隔江鬥智", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "chenzhou-tiaomi": ("包待制陳州糶米", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "mianchihui": ("保成公徑赴澠池會", "高文秀（元）", "元", "stage_play", "single", "元雜劇全本"),
    "fengyulan": ("馮玉蘭夜月泣江舟", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "renziji": ("布袋和尚忍字記", "鄭廷玉（元）", "元", "stage_play", "single", "元雜劇全本"),
    "huanghelou": ("劉玄德醉走黃鶴樓", "朱凱（元）", "元", "stage_play", "single", "元雜劇全本"),
    "wuyuan-chuixiao": ("說鱄諸伍員吹簫", "李壽卿（元）", "元", "stage_play", "single", "元雜劇全本"),
    "luzhailang": ("包待制智斬魯齋郎", "關漢卿（元）", "元", "stage_play", "single", "元雜劇全本"),
    "hudie-meng": ("包待制三勘蝴蝶夢", "關漢卿（元）", "元", "stage_play", "single", "元雜劇全本"),
    "houtinghua": ("包待制智勘後庭花", "鄭廷玉（元）", "元", "stage_play", "single", "元雜劇全本"),
    "shengjinge": ("包待制智賺生金閣", "武漢臣（元）", "元", "stage_play", "single", "元雜劇全本"),
    "hetong-wenzi": ("包龍圖智賺合同文字", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "hutoupai": ("便宜行事虎頭牌", "李直夫（元）", "元", "stage_play", "single", "元雜劇全本"),
    "dongsuqin": ("凍蘇秦衣錦還鄉", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "wuru-taoyuan": ("劉晨阮肇誤入桃源", "王子一（元）", "元", "stage_play", "single", "元雜劇全本"),
    "xiangyanghui": ("劉玄德獨赴襄陽會", "高文秀（元）", "元", "stage_play", "single", "元雜劇全本"),
    "jingde-bufolao": ("功臣宴敬德不伏老", "楊梓（元）", "元", "stage_play", "single", "元雜劇全本"),
    "dujiaoniu": ("劉千病打獨角牛", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    "suomojing": ("二郎神醉射鎖魔鏡", "佚名（元）", "元", "stage_play", "single", "元雜劇全本"),
    # --- Ming Chuanqi Stage Plays (六十種曲, 全球公版原作) ---
    "sanyuanji": ("三元記", "沈受先（明）", "明", "stage_play", "toc_subpages", "明代傳奇《六十種曲》本（按齣收錄）"),
    "bayiji": ("八義記", "徐元（明）", "明", "stage_play", "toc_subpages", "明代傳奇《六十種曲》本（按齣收錄）"),
    "qianjinji": ("千金記", "沈采（明）", "明", "stage_play", "toc_subpages", "明代傳奇《六十種曲》本（按齣收錄）"),
    "sixiji": ("四喜記", "謝讜（明）", "明", "stage_play", "toc_subpages", "明代傳奇《六十種曲》本（按齣收錄）"),
    "shihouji": ("獅吼記", "汪廷訥（明）", "明", "stage_play", "toc_subpages", "明代傳奇《六十種曲》本（按齣收錄）"),
    # --- Globally Public-Domain Chinese Novels (明清及 1955 年前逝世作家) ---
    "wudaishi-yanyi": ("五代史演義", "蔡東藩（1877–1945）", "民國（卒於1945）", "novel", "toc_subpages", "蔡東藩《歷朝通俗演義》五代史演義（全六十回）"),
    "yuanshi-yanyi": ("元史演義", "蔡東藩（1877–1945）", "民國（卒於1945）", "novel", "toc_subpages", "蔡東藩《歷朝通俗演義》元史演義（全六十回）"),
    "hulanhe-zhuan": ("呼蘭河傳", "蕭紅（1911–1942）", "民國（卒於1942）", "novel", "toc_subpages", "現代長篇小說（作者卒於1942年，全球公版）"),
    "shengsichang": ("生死場", "蕭紅（1911–1942）", "民國（卒於1942）", "novel", "toc_subpages", "現代中長篇小說（作者卒於1942年，全球公版）"),
    "beiyouji": ("北遊記", "余象斗（明）", "明", "novel", "toc_subpages", "明代神魔章回小說（四遊記之一）"),
    "yingliezhuan": ("英烈傳", "郭勳等（明）", "明", "novel", "toc_subpages", "明代歷史演義長篇小說"),
}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def oldid_url(title: str, revid: int) -> str:
    quoted = urllib.parse.quote(title.replace(" ", "_"), safe="/:@")
    return f"https://zh.wikisource.org/w/index.php?title={quoted}&oldid={revid}"


def api_get_bytes(params: dict[str, str], retries: int = 4) -> bytes:
    params = dict(params)
    params["format"] = "json"
    url = API_URL + "?" + urllib.parse.urlencode(params)
    last_err = None
    for attempt in range(retries):
        res = subprocess.run(
            ["curl", "-fsSL", "--connect-timeout", "15", "--max-time", "45", "-A", USER_AGENT, url],
            capture_output=True,
        )
        if res.returncode == 0 and res.stdout.startswith(b"{"):
            return res.stdout
        last_err = res.stderr.decode("utf-8", "ignore") or f"exit={res.returncode}"
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Wikisource API request failed for {params.get('page') or params.get('titles')}: {last_err}")


class CleanWikisourceHTML(HTMLParser):
    """Strip MediaWiki chrome, headers, footers, TOC, refs, and edit markers; preserve original text."""

    SKIP_CLASSES = {
        "ws-header", "headerContainer", "headertemplate", "ws-noexport", "noprint",
        "navbox", "toc", "mw-editsection", "reference", "mw-empty-elt", "printfooter",
        "catlinks", "licenseContainer", "footertemplate", "ws-footer", "mw-references-wrap",
        "references", "error", "ambox", "ombox", "mbox-small", "sisterproject",
    }
    SKIP_TAGS = {"style", "script", "table", "sup", "noscript"}
    BLOCK_TAGS = {"p", "h2", "h3", "h4", "dd", "li", "div", "blockquote"}
    VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.blocks: list[tuple[str, str]] = []
        self.cur: list[str] = []
        self.in_heading = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        if tag in self.VOID_TAGS:
            if self.skip_depth == 0 and tag == "br":
                self.cur.append("\n")
            return
        if self.skip_depth > 0:
            self.skip_depth += 1
            return
        ad = dict(attrs)
        cls = set((ad.get("class") or "").split())
        eid = ad.get("id") or ""
        if tag in self.SKIP_TAGS or (cls & self.SKIP_CLASSES) or eid in {"headerContainer", "toc"}:
            self.skip_depth = 1
            return
        if tag in self.BLOCK_TAGS:
            self._flush()
            if tag in {"h2", "h3", "h4"}:
                self.in_heading = True

    def handle_endtag(self, tag: str):
        if tag in self.VOID_TAGS:
            return
        if self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if tag in self.BLOCK_TAGS:
            self._flush()
            if tag in {"h2", "h3", "h4"}:
                self.in_heading = False

    def handle_data(self, data: str):
        if self.skip_depth == 0:
            self.cur.append(data)

    def _flush(self):
        txt = "".join(self.cur)
        self.cur = []
        for line in txt.splitlines():
            line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
            if line and line not in {"[编辑]", "[編輯]", "目錄", "目录"}:
                self.blocks.append(("head" if self.in_heading else "p", line))

    def finish(self) -> list[tuple[str, str]]:
        self._flush()
        return self.blocks


def extract_clean_blocks(html: str) -> list[tuple[str, str]]:
    parser = CleanWikisourceHTML()
    parser.feed(html)
    return parser.finish()


def parse_toc_subpages(root_title: str, wikitext: str) -> list[tuple[str, str]]:
    """Extract ordered subpage links from a zh.wikisource index page's wikitext."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    # Strip header template before reading TOC links to avoid prev/next links outside TOC
    body = re.sub(r"\{\{[Hh]eader\b.*?\}\}", "", wikitext, count=1, flags=re.S)
    for m in re.finditer(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]", body):
        raw_target = m.group(1).strip()
        label = (m.group(2) or "").strip()
        if raw_target.startswith("/"):
            target = root_title + raw_target.rstrip("/")
        elif raw_target.startswith(root_title + "/"):
            target = raw_target.rstrip("/")
        else:
            continue
        # Skip non-body meta pages (author bio, prefaces only if empty? keep prefaces if narrative, skip 說明/凡例/校記)
        sub_name = target[len(root_title) + 1 :]
        if not sub_name or sub_name in seen:
            continue
        if any(skip in sub_name for skip in ("校記", "校勘", "注釋", "版權", "說明")):
            continue
        seen.add(sub_name)
        found.append((target, label or sub_name))
    return found


def split_single_page_sections(blocks: list[tuple[str, str]], default_title: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    cur_label = default_title
    cur_paras: list[str] = []
    for btype, text in blocks:
        if btype == "head":
            if cur_paras:
                sections.append((cur_label, cur_paras))
                cur_paras = []
            cur_label = text
        else:
            cur_paras.append(text)
    if cur_paras:
        sections.append((cur_label, cur_paras))
    return sections


def fetch_page_parse(title: str) -> dict:
    raw = api_get_bytes({
        "action": "parse",
        "page": title,
        "prop": "text|revid|displaytitle",
        "disableeditsection": "1",
    })
    parsed = json.loads(raw)
    if "error" in parsed or "parse" not in parsed:
        raise ValueError(f"parse_failed:{title}:{parsed.get('error')}")
    p = parsed["parse"]
    revid = int(p["revid"])
    html = p["text"]["*"]
    blocks = extract_clean_blocks(html)
    return {
        "title": p.get("title") or title,
        "revid": revid,
        "source_url": oldid_url(p.get("title") or title, revid),
        "raw_sha256": sha(raw),
        "html_sha256": sha(html.encode("utf-8")),
        "blocks": blocks,
    }


def fetch_index_wikitext(title: str) -> tuple[int, str, bytes]:
    raw = api_get_bytes({
        "action": "query",
        "prop": "revisions",
        "titles": title,
        "rvprop": "ids|content",
        "rvslots": "main",
    })
    data = json.loads(raw)
    page = next(iter(data["query"]["pages"].values()))
    if "missing" in page or not page.get("revisions"):
        raise ValueError(f"missing_index_page:{title}")
    rev = page["revisions"][0]
    revid = int(rev["revid"])
    wikitext = rev["slots"]["main"]["*"]
    return revid, wikitext, raw


def build_edition(root: Path, slug: str, spec: tuple[str, str, str, str, str, str], fetch: bool = True) -> dict:
    ws_title, author, era, kind, mode, scope = spec
    folder = root / "dataset_sources/work/corpus/curated/zh_wikisource_editions"
    snap_path = folder / "snapshots" / f"{slug}.json"

    if snap_path.is_file() and not fetch:
        snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    elif snap_path.is_file():
        snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    else:
        if mode == "single":
            page = fetch_page_parse(ws_title)
            sections_data = [
                {
                    "id": f"sec-{i:03d}",
                    "label": label,
                    "title": page["title"],
                    "revid": page["revid"],
                    "source_url": page["source_url"],
                    "sha256": page["raw_sha256"],
                    "paragraphs": paras,
                }
                for i, (label, paras) in enumerate(split_single_page_sections(page["blocks"], ws_title), 1)
            ]
            snapshot = {
                "schema_version": "1.0",
                "slug": slug,
                "title": ws_title,
                "author": author,
                "era": era,
                "kind": kind,
                "mode": mode,
                "scope": scope,
                "index_revid": page["revid"],
                "index_source_url": page["source_url"],
                "index_raw_sha256": page["raw_sha256"],
                "sections": sections_data,
            }
        elif mode == "toc_subpages":
            idx_revid, wikitext, idx_raw = fetch_index_wikitext(ws_title)
            subpages = parse_toc_subpages(ws_title, wikitext)
            if not subpages:
                raise ValueError(f"no_toc_subpages:{ws_title}")
            # Fetch subpages politely with small worker pool
            with ThreadPoolExecutor(max_workers=4) as pool:
                fetched = list(pool.map(lambda pair: (pair[1], fetch_page_parse(pair[0])), subpages))
            sections_data = []
            for i, (label, pg) in enumerate(fetched, 1):
                paras = [txt for _, txt in pg["blocks"]]
                if not paras:
                    continue
                sections_data.append(
                    {
                        "id": f"ch-{i:03d}",
                        "label": label,
                        "title": pg["title"],
                        "revid": pg["revid"],
                        "source_url": pg["source_url"],
                        "sha256": pg["raw_sha256"],
                        "paragraphs": paras,
                    }
                )
            if not sections_data:
                raise ValueError(f"empty_toc_work:{ws_title}")
            snapshot = {
                "schema_version": "1.0",
                "slug": slug,
                "title": ws_title,
                "author": author,
                "era": era,
                "kind": kind,
                "mode": mode,
                "scope": scope,
                "index_revid": idx_revid,
                "index_source_url": oldid_url(ws_title, idx_revid),
                "index_raw_sha256": sha(idx_raw),
                "sections": sections_data,
            }
        else:
            raise ValueError(f"unsupported_mode:{mode}")
        write_file(snap_path, json.dumps(snapshot, ensure_ascii=False, indent=2).encode("utf-8"))

    return derive_from_snapshot(root, snapshot)


def derive_from_snapshot(root: Path, snapshot: dict) -> dict:
    folder = root / "dataset_sources/work/corpus/curated/zh_wikisource_editions"
    slug = snapshot["slug"]
    title = snapshot["title"]
    author = snapshot["author"]
    kind = snapshot["kind"]
    scope = snapshot["scope"]
    index_url = snapshot["index_source_url"]
    sections = snapshot["sections"]
    if not sections:
        raise ValueError(f"empty_sections:{slug}")

    tree_fingerprint = sha(
        "\n".join(f"{s['id']}\t{s['revid']}\t{s['sha256']}" for s in sections).encode("utf-8")
    )
    credit = (
        f"{author}，《{title}》（{scope}）。原作屬公有領域；"
        f"電子轉錄與校勘：中文維基文庫貢獻者（固定修訂版 {index_url}）。"
    )

    tei = ET.Element("TEI", xmlns="http://www.tei-c.org/ns/1.0")
    desc = ET.SubElement(ET.SubElement(tei, "teiHeader"), "fileDesc")
    titles = ET.SubElement(desc, "titleStmt")
    ET.SubElement(titles, "title").text = title
    ET.SubElement(titles, "author").text = author
    avail = ET.SubElement(ET.SubElement(desc, "publicationStmt"), "availability")
    ET.SubElement(avail, "licence", target=LICENSE).text = credit + " CC BY-SA 4.0。" + CHANGES
    ET.SubElement(ET.SubElement(desc, "sourceDesc"), "p").text = index_url
    body = ET.SubElement(ET.SubElement(tei, "text"), "body")

    source_members = []
    total_chars = 0
    for s in sections:
        url = s["source_url"]
        if not re.match(r"^https://zh\.wikisource\.org/w/index\.php\?title=[^&#]+&oldid=[1-9]\d*$", url):
            raise ValueError(f"unpinned_section_url:{slug}:{s['id']}:{url}")
        d = ET.SubElement(body, "div", n=s["id"], corresp=url, label=s["label"])
        for p_text in s["paragraphs"]:
            ET.SubElement(d, "p").text = p_text
            total_chars += len(p_text)
        source_members.append(
            {
                "id": s["id"],
                "label": s["label"],
                "title": s["title"],
                "revid": s["revid"],
                "source_url": url,
                "sha256": s["sha256"],
            }
        )

    derived = ET.tostring(tei, encoding="utf-8", xml_declaration=True)
    derived_sha = sha(derived)
    out = folder / "tei" / f"{slug}-{tree_fingerprint[:12]}.xml"
    write_file(out, derived)

    receipt = {
        "schema_version": "1.0",
        "source_id": "zh_wikisource_editions",
        "slug": slug,
        "title": title,
        "author": author,
        "era": snapshot["era"],
        "kind": kind,
        "source_url": index_url,
        "index_revid": snapshot["index_revid"],
        "index_raw_sha256": snapshot["index_raw_sha256"],
        "source_tree_sha256": tree_fingerprint,
        "rights_evidence": [
            "https://zh.wikisource.org/wiki/Wikisource:版权信息",
            LICENSE,
            index_url,
        ],
        "credit": credit,
        "changes": CHANGES,
        "catalog_scope": scope,
        "sections": len(sections),
        "source_members": source_members,
        "file_sha256": derived_sha,
        "characters": total_chars,
    }
    receipt_path = folder / "receipts" / (out.stem + ".json")
    receipt_bytes = json.dumps(receipt, ensure_ascii=False, indent=2).encode("utf-8")
    receipt_sha = sha(receipt_bytes)
    write_file(receipt_path, receipt_bytes)

    return make_record(
        "zh_wikisource_editions",
        f"{slug}@{tree_fingerprint[:12]}",
        title=title,
        author=author,
        language="zh",
        category=kind,
        worker_category=kind,
        source_url=index_url,
        bytes=len(derived),
        file_sha256=derived_sha,
        local_path=str(out.relative_to(root)),
        edition=scope,
        work_key=slug,
        snapshot_path=str(receipt_path.relative_to(root)),
        snapshot_sha256=receipt_sha,
        quality_tier="revision_pinned_wikisource_edition",
        category_basis=f"Audited globally PD Chinese {kind} ({snapshot['era']}) from revision-pinned zh.wikisource",
        item_license={
            "targets": [LICENSE],
            "statements": [credit, CHANGES],
            "evidence_urls": [index_url, "https://zh.wikisource.org/wiki/Wikisource:版权信息"],
        },
        rights=credit + " CC BY-SA 4.0 " + LICENSE + " " + CHANGES,
        atlas_license="CC-BY-SA-4.0",
        attribution=credit,
        changes=CHANGES,
        reader_license=LICENSE,
        reader_attribution=credit,
        unit="provider edition",
        release_ready=False,
    )


def verify(row: dict, repo_root: Path = ROOT) -> dict:
    """Offline verification of receipt hash, file hash, CC BY-SA 4.0 license, and pinned oldids."""
    if row.get("release_ready") is not False:
        raise ValueError("zh_wikisource_editions_release_ready_must_be_false")
    if LICENSE not in (row.get("item_license") or {}).get("targets", []):
        raise ValueError("zh_wikisource_editions_license_required")
    snap_sha = row.get("snapshot_sha256", "")
    snap_path = row.get("snapshot_path", "")
    if not re.fullmatch(r"[a-f0-9]{64}", snap_sha) or not snap_path:
        raise ValueError("zh_wikisource_editions_receipt_required")
    full_snap = (repo_root / snap_path).resolve()
    if not full_snap.is_relative_to(repo_root.resolve()) or not full_snap.is_file():
        raise ValueError("zh_wikisource_editions_receipt_missing")
    raw = full_snap.read_bytes()
    if sha(raw) != snap_sha:
        raise ValueError("zh_wikisource_editions_receipt_hash_mismatch")
    evidence = json.loads(raw.decode("utf-8"))
    expected_sha = row.get("sha256") or row.get("file_sha256")
    if evidence.get("file_sha256") != expected_sha:
        raise ValueError("zh_wikisource_editions_file_hash_mismatch")
    if not evidence.get("source_members"):
        raise ValueError("zh_wikisource_editions_members_required")
    for m in evidence["source_members"]:
        if not re.fullmatch(r"[a-f0-9]{64}", m.get("sha256", "")):
            raise ValueError("zh_wikisource_editions_member_sha_required")
        if not re.match(r"^https://zh\.wikisource\.org/w/index\.php\?title=[^&#]+&oldid=[1-9]\d*$", m.get("source_url", "")):
            raise ValueError("zh_wikisource_editions_member_oldid_required")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--slugs", nargs="*", help="Optional subset of slugs from CURATED_WORKS")
    parser.add_argument("--no-fetch", action="store_true", help="Rebuild TEI/manifest offline from saved snapshots")
    args = parser.parse_args()
    root = args.root.resolve()
    targets = args.slugs or list(CURATED_WORKS.keys())
    rows = []
    failures = []
    for slug in targets:
        if slug not in CURATED_WORKS:
            raise SystemExit(f"Unknown slug: {slug}")
        try:
            row = build_edition(root, slug, CURATED_WORKS[slug], fetch=not args.no_fetch)
            verify(row, repo_root=root)
            rows.append(row)
            print(f"OK {slug:28s} | {row['category']:10s} | {row['bytes']:9,d}B | {row['title']}", flush=True)
        except Exception as exc:
            failures.append({"slug": slug, "title": CURATED_WORKS[slug][0], "error": str(exc)})
            print(f"FAIL {slug:26s} | {exc}", flush=True)
    manifest = root / "dataset_sources/work/corpus/manifests/zh-wikisource-drama-fiction.jsonl"
    write_file(manifest, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    summary = {
        "editions": len(rows),
        "failed": len(failures),
        "failures": failures,
        "total_bytes": sum(r["bytes"] for r in rows),
        "manifest": str(manifest),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
