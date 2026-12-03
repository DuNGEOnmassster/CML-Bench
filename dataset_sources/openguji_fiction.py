"""Publish source-linked TEI for identified Chinese fiction from pinned OpenGuji editions."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

from .explorer_data.build_catalog import make_record
from .kanripo import LICENSE, ROOT, sha, write_file
from .openguji_inventory import COMMIT, ORIGIN, git

NOVELS = set(
    """
七劍十三俠 世無匹 九命奇冤 九尾龜 二刻醒世恆言 二十年目睹之怪現狀 五色石 五鳳吟 人中畫 仙俠五花劍 何典
儒林外史 兒女英雄傳 冷眼觀 合浦珠 品花寶鑒 善惡圖全傳 夢中緣 大明正德皇游江南傳 大漢三合明珠寶劍全傳 天豹圖
女仙外史 女開科傳 好逑傳 娛目醒心編 孽海花 官場現形記 定情人 宜春香質 小五義 嶺南逸史 巧聯珠 常言道
平山冷燕 幻中遊 弁而釵 彭公案 後三國石珠演義 後西遊記 快士傳 快心編傳奇 恨海 情夢柝 文明小史 斬鬼傳
新石頭記 李公案 東漢演義 東遊記 林蘭香 梅蘭佳話 歧路燈 歸蓮夢 永慶昇平前傳 永慶昇平後傳
海上塵天影 海上花列傳 海國春秋 海遊記 清風閘 濟公全傳 炎涼岸 燈月緣 玉嬌梨 玉燕姻緣全傳 玉蟾記
珍珠舶 瑤華傳 生花夢 畫圖緣 癡人福 發財秘訣 瞎騙奇聞 粉妝樓 紅樓圓夢 紅樓夢影 終須夢 綠野仙蹤
綺樓重夢 繪芳錄 續兒女英雄傳 續小五義 續紅樓夢 聽月樓 肉蒲團 花神三妙傳 草木春秋演義 蕩寇志 蘭花夢
蜃樓志 蝴蝶媒 蟫史 補紅樓夢 覺世名言十二樓 說呼全傳 說岳全傳 賽花鈴 走馬春秋 連城璧 都是幻 鄰女語
醒世姻緣傳 醒名花 醒夢駢言 醒風流 野叟曝言 金石緣 金蓮仙史 金雲翹傳 鋒劍春秋 錦繡衣 錦香亭 鏡花緣
鐵冠圖全傳 隔簾花影 雅觀樓 雨花香 雪月梅 雷峰塔奇傳 青樓夢 風月夢 風月鑑 飛花艷想 飛花詠 飛跎全傳 飛龍全傳 駐春園
鬼谷四友志 西遊補 紅樓夢補 續西遊記 紅樓復夢 後紅樓夢 東西晉演義 大宋中興通俗演義 三遂平妖傳
包公案 韓湘子全傳 英雲夢傳 鐵花仙史 嘉靖本三國志通俗演義 黃繡球 金瓶梅
水滸後傳 紅樓夢（程甲本） 西遊記 紅樓夢（程乙本） 三國演義
""".split()
)
COLLECTIONS = set(
    "豆棚閒話 醒世恆言 初刻拍案驚奇 二刻拍案驚奇 石點頭 歡喜冤家 鴛鴦針 聊齋志異 警世通言 喻世明言 搜神記 搜神後記".split()
)
PLAYS = set(
    "牡丹亭 桃花扇 西廂記 南柯記 玉簪記 琵琶記 長生殿 繡襦記 邯鄲記 紫釵記 浣紗記 嬌紅記 竇娥冤 漢宮秋 荊釵記 拜月亭 風箏誤".split()
)
CHANGES = "按固定版本整理為 TEI，保留電子底本字形與卷次，移除資料格式標題；逐章附原頁修訂連結。"
WEB = f"https://github.com/open-guji/book-text/tree/{COMMIT}/"


# Concordance confirmed against the opening, chapter headings and the source edition.
# Several bibliographic homonyms denote different works, so these decisions are tied
# to a specific article revision and describe the material actually transcribed.
REVIEWED = {
    "吳江雪": (2606606, "prose_fiction", "", "僅第一回。書目著錄四卷二十回。"),
    "鶯鶯傳": (2589341, "prose_fiction", "元稹（唐）", "唐人傳奇，張生故事。一篇。"),
    "蕉葉帕": (2311857, "prose_fiction", "", "僅第一回。書目著錄四卷十六回。"),
    "新編五代史平話": (
        2258859,
        "prose_fiction",
        "",
        "宋元講史平話；電子本僅輯七節，原書分梁唐晉漢周五史。",
    ),
    "逸史": (
        2632572,
        "prose_fiction",
        "盧肇（唐）",
        "唐人志怪。收《說郛》序及現存輯文，原序稱四十五條。與書目中的清人同名疑目分開。",
    ),
    "五美緣": (2605421, "novel", "", "收序及第一至八十回。"),
    "月明和尚度柳翠": (
        831262,
        "stage_play",
        "李壽卿（元）",
        "元雜劇。收楔子及四折；與同名話本分開。",
    ),
    "大宋宣和遺事": (2581902, "prose_fiction", "", "宋元講史平話雜錄。收元亨利貞四集。"),
    "碧玉樓": (2598567, "prose_fiction", "", "收序及六卷，書目著錄六卷十八回。"),
    "金蘭筏": (2391610, "prose_fiction", "", "僅第一回。書目著錄四卷二十回。"),
    "杏花天": (1995560, "novel", "", "收第一至十四回。書目著錄四卷十四回。"),
}


# The original bibliography cohort is an immutable acquisition receipt. The
# admissible subset is the only bibliography manifest used in the active catalog.
BIBLIOGRAPHY_EXCLUSIONS = json.loads(
    Path(__file__).with_name("openguji-exclusions.json").read_text()
)


# Match these deposited titles to independently licensed Wikisource editions.
DATAVERSE_DISCOVERY = {
    "庚巳編": (
        "b06b50f774f654a35a2df9bc57ba3a32d381563d",
        "https://doi.org/10.7910/DVN/GDYFAG/DM7NIJ",
        "陸粲（明）",
        "明人志怪筆記。從十卷中選錄有情節的異聞，原篇題保留；未收條目及理由見來源憑證。",
    ),
    "再生緣": (
        "590e0065377f7e9b268b5789c9b870c5bf3787d8",
        "https://doi.org/10.7910/DVN/GDYFAG/DUXEAZ",
        "陳端生（清）撰、梁德繩續、侯芝編",
        "清代彈詞小說，據來源索引收序及八十回；第二十三與二十四回來源稱合併，僅有說明的第二十四回頁不計正文。第六十九、七十一、七十七、八十回僅保留歷史原作。",
    ),
}
# Number of leading editorial paragraphs, followed by the SHA-256 of the paragraphs
# joined with two LF characters. These four separate 20th-century quotations are
# removed from the pinned edition before producing any public reading copy.
ZAISHENG_COMMENTARY = {
    "070": (7, "5f8a4d1c2e0ce12ccbf7f905a3194a1dc521b9be5fe389c2cd9155d35aad0555"),
    "072": (1, "30980ca782be02b58c735ec8941bf384ca00129adc702cffadc6131fd0cfb05f"),
    "078": (2, "e5b94b16e94978e6bff52adb97066c6255b1287de9be05ce7e704211d63af760"),
    "081": (1, "36b34bd995a31d818659d1c977e7be66d4f7bccb07f5831574d64cf3b0eb3181"),
}


GENGSI_NON_NARRATIVE = {
    **dict.fromkeys("靈芝 劍池 侍女峰 隕石".split(), "物產、地貌與自然現象記錄"),
    **dict.fromkeys("豬犬生兒 婦人生須 雄雞卵 產異 人痾 牛禍".split(), "生理、畸產及邸報見聞"),
    "火災": "彙錄各地災異邸報",
    "說妖": "關於五通神祭祀傳統及禁令的議論",
    "人妖公案": "轉錄都察院案牘、公文與諭旨",
    "義象行": "引錄林氏詠史詩",
}


def gengsi_entries(raw):
    sections = re.split(r"(?m)^## ([^\n]+)\n", raw.decode("utf-8-sig").replace("\r\n", "\n"))
    if len(sections) < 5 or sections[0].strip() or sections[2].strip():
        raise Refusal("unexpected_volume_layout")
    parts, entries = [], []
    for title, body in zip(sections[3::2], sections[4::2], strict=True):
        paragraphs = [v.strip() for v in re.split(r"\n\s*\n", body) if v.strip()]
        if not title or not paragraphs or "##" in body:
            raise Refusal("unexpected_entry_boundary")
        entry = {"title": title, "body_sha256": sha(body.strip().encode())}
        if title in GENGSI_NON_NARRATIVE:
            entry["excluded_reason"] = GENGSI_NON_NARRATIVE[title]
        else:
            parts.extend([title, *paragraphs])
        entries.append(entry)
    return parts, entries


class Refusal(ValueError):
    """An edition cannot be admitted as a complete reading text."""


def ensure_objects(repo, hashes):
    req = ("\n".join(hashes) + "\n").encode()
    check = git(
        repo, "cat-file", "--batch-check=%(objecttype)", data=req, offline=True
    ).splitlines()
    missing = [h for h, k in zip(hashes, check, strict=True) if k != b"blob"]
    if missing:
        git(
            repo,
            "-c",
            "fetch.negotiationAlgorithm=noop",
            "fetch",
            "--no-write-fetch-head",
            "--no-tags",
            "--no-auto-maintenance",
            "--filter=blob:none",
            "--recurse-submodules=no",
            "--stdin",
            "origin",
            data=("\n".join(missing) + "\n").encode(),
        )


def read_objects(repo, hashes):
    data = git(repo, "cat-file", "--batch", data=("\n".join(hashes) + "\n").encode(), offline=True)
    result = {}
    offset = 0
    for h in hashes:
        end = data.index(b"\n", offset)
        oid, kind, length = data[offset:end].decode().split()
        if oid != h or kind != "blob":
            raise ValueError("Invalid pinned blob " + h)
        result[h] = data[end + 1 : end + 1 + int(length)]
        offset = end + int(length) + 2
    return result


def fixed(title, revision):
    return "https://zh.wikisource.org/w/index.php?" + urlencode({"title": title, "oldid": revision})


def chapter(raw, item):
    value = raw.decode("utf-8-sig").replace("\r\n", "\n").strip()
    lines = value.splitlines()
    if not lines:
        raise Refusal("empty_or_stub")
    if lines[0].startswith("## "):
        text = "\n".join(lines[1:]).strip()
    else:
        if len(value) != item.get("md_len"):
            raise Refusal("unverified_headerless_text")
        text = value
    if not text or re.search(
        r"本[頁页]尚未校[對对]|此[頁页]尚未校[對对]|頁面仍未建立|此章未錄入", text
    ):
        raise Refusal("empty_or_stub")
    if re.search(r"<[/!?A-Za-z]|\{\{|\}\}|\[\[|!\[|\]\(https?:|^\s*\|.*\|\s*$", text, re.M):
        raise Refusal("unsupported_markup")
    if "\ufffd" in text or "\x00" in text:
        raise Refusal("invalid_plaintext")
    return [s.strip() for s in re.split(r"\n\s*\n", text) if s.strip()]


def derive(root, r, index, objects, tree, kind, *, body_only=False):
    title = r["source_title_hint"]
    omissions = (
        ZAISHENG_COMMENTARY
        if title == "再生緣" and r["index_blob"] == DATAVERSE_DISCOVERY[title][0]
        else {}
    )
    changes = CHANGES + (
        "刪去四回卷首引述的二十世紀評論，原件及刪節範圍見來源憑證。" if omissions else ""
    )
    selected_entries = title == "庚巳編" and r["index_blob"] == DATAVERSE_DISCOVERY[title][0]
    if body_only:
        if not omissions:
            raise Refusal("unreviewed_body_only_edition")
        changes += "排除侯芝序，只保留彈詞敘事正文。"
    if selected_entries:
        changes += "以原篇題切分，除去 Markdown 層級符號及純物候記錄、案牘、議論、引詩等；篇別取捨見來源憑證。"
    source = index.get("source") or {}
    chapters = index.get("chapters") or []
    if (
        source.get("license") != "CC BY-SA 4.0"
        or source.get("name") != "維基文庫"
        or source.get("url") != r["source_url"]
        or source.get("page_title", title) != title
    ):
        raise Refusal("source_identity")
    if len(chapters) != r["chapters_total"] or [c.get("n") for c in chapters] != list(
        range(1, len(chapters) + 1)
    ):
        raise Refusal("missing_chapters")
    tei = ET.Element("TEI", xmlns="http://www.tei-c.org/ns/1.0")
    desc = ET.SubElement(ET.SubElement(tei, "teiHeader"), "fileDesc")
    ts = ET.SubElement(desc, "titleStmt")
    ET.SubElement(ts, "title").text = title
    avail = ET.SubElement(ET.SubElement(desc, "publicationStmt"), "availability")
    main = fixed(title, source["revid"]) if source.get("revid") else source["url"]
    edition_source = WEB + r["folder"]
    index_url = edition_source.replace("/tree/", "/blob/") + "index.json"
    credit = f"《{title}》：中文維基文庫各章貢獻者、開源古籍。原作者署名及各章編輯歷史見固定原頁索引 {index_url}"
    ET.SubElement(avail, "licence", target=LICENSE).text = credit + " CC BY-SA 4.0。" + changes
    ET.SubElement(ET.SubElement(desc, "sourceDesc"), "p").text = main
    body = ET.SubElement(ET.SubElement(tei, "text"), "body")
    sources = []
    characters = 0
    for c in chapters:
        name = str(c.get("file", ""))
        if not re.fullmatch(r"\d+", name) or not c.get("page_title"):
            raise Refusal("source_identity")
        path = r["folder"] + name + ".md"
        h = tree[path]
        raw = objects[h]
        parts = chapter(raw, c)
        removed = {}
        if selected_entries:
            parts, entry_review = gengsi_entries(raw)
            removed["entry_review"] = entry_review
        if body_only and name == "001":
            if (
                c["title"] != "序"
                or sha(raw) != "817a4c961d80585936d73aa7f55fbea24e44f66a73b5327389a89ccd9efa8f17"
            ):
                raise Refusal("preface_identity_changed")
            parts = []
            removed["omitted_reason"] = "侯芝序，非彈詞敘事正文。"
        if omissions and name == "025":
            if sha(
                raw
            ) != "7c6bab09a51f386b37b136b062a33f799516d64291255cbd430a9d465b818bf4" or parts != [
                "（二十三、二十四原出处未分开，此处合并）"
            ]:
                raise Refusal("merged_section_metadata_changed")
            parts = []
            removed["omitted_reason"] = "來源頁僅提示原出處第二十三、二十四回合併，無獨立正文。"
        if name in omissions:
            n, digest = omissions[name]
            if sha("\n\n".join(parts[:n]).encode()) != digest or not parts[n].startswith("詩曰："):
                raise Refusal("editorial_omission_boundary_changed")
            removed = {"omitted_leading_paragraphs": n, "omitted_text_sha256": digest}
            parts = parts[n:]
        size = sum(map(len, parts))
        if (
            size < 180
            and parts
            and not (kind == "stage_play" and size >= 50 and re.search("[【〔（]", parts[0]))
            and not re.search(
                r"序|跋|凡例|目[錄录]|題[詞辭]|小引|例言|自[敘叙]|弁言|楔子",
                c["page_title"] + c.get("title", "") + parts[0][:10],
            )
            and not (size >= 70 and re.search("[，。；！？].*[，。；！？]", "".join(parts)))
        ):
            raise Refusal("short_or_stub_chapter")
        upstream = (
            fixed(c["page_title"], c["revid"])
            if c.get("revid")
            else "https://zh.wikisource.org/w/index.php?" + urlencode({"title": c["page_title"]})
        )
        url = (
            upstream
            if c.get("revid")
            else f"https://github.com/open-guji/book-text/blob/{COMMIT}/{path}"
        )
        if parts:
            div = ET.SubElement(body, "div", n=name, corresp=url)
            for part in parts:
                ET.SubElement(div, "p").text = part
        sources.append(
            {
                "file": path,
                "sha256": sha(raw),
                "git_blob": h,
                "source_url": url,
                **({"wikisource_url": upstream} if upstream != url else {}),
                "characters": size,
                **removed,
            }
        )
        characters += size
    if selected_entries:
        audited_entries = [item for volume in sources for item in volume["entry_review"]]
        if len(audited_entries) != 168 or {
            item["title"] for item in audited_entries if "excluded_reason" in item
        } != set(GENGSI_NON_NARRATIVE):
            raise Refusal("entry_selection_changed")
    if characters < 500:
        raise Refusal("weak_narrative")
    asset = ET.tostring(tei, encoding="utf-8", xml_declaration=True)
    key = (
        r["work_id"]
        + "-"
        + r["key"]
        + (
            "-body"
            if body_only
            else "-historical-text"
            if omissions
            else "-narratives"
            if selected_entries
            else ""
        )
        + "@"
        + r["index_blob"][:12]
    )
    base = root / "dataset_sources/work/corpus/curated/openguji"
    out = base / "tei" / (key + ".xml")
    receipt_path = base / "receipts" / (key + ".json")
    receipt = {
        "repo_commit": COMMIT,
        "manifest_sha256": r["manifest_sha256"],
        "index_blob": r["index_blob"],
        "chapters": sources,
        "source_url": main,
        "edition_note": index.get("edition_note"),
        "characters": characters,
        "file_sha256": sha(asset),
    }
    rec = json.dumps(receipt, ensure_ascii=False, indent=2).encode()
    for destination, content in ((out, asset), (receipt_path, rec)):
        if destination.exists():
            if destination.read_bytes() != content:
                raise RuntimeError(
                    f"Existing edition differs at {destination}; allocate a new edition ID"
                )
        else:
            write_file(destination, content)
    return make_record(
        "openguji",
        key,
        title=title,
        language="zh",
        category=kind,
        worker_category=kind,
        source_url=main,
        local_path=str(out.relative_to(root)),
        bytes=len(asset),
        file_sha256=sha(asset),
        repo_commit=COMMIT,
        edition=f"{index.get('version_label') or title}（來源實收{len(chapters)}章）",
        work_key=r["work_id"],
        snapshot_path=str(receipt_path.relative_to(root)),
        snapshot_sha256=sha(rec),
        quality_tier="revision_pinned_transcription",
        source_scope=f"Upstream electronic edition supplies {len(chapters)} chapters; full historical-work completeness unverified.",
        category_basis="Identified Chinese fiction or drama title",
        item_license={
            "targets": [LICENSE],
            "statements": [credit, changes],
            "evidence_urls": [main, index_url, "https://www.openguji.com/about"],
        },
        atlas_license="CC-BY-SA-4.0",
        attribution=credit,
        changes=changes,
        rights=credit + " CC BY-SA 4.0 " + LICENSE + " " + changes,
        reader_license=LICENSE,
        reader_attribution=credit,
        unit="provider edition",
        release_ready=False,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument(
        "--bibliography",
        action="store_true",
        help="Build the additional editions substantiated by the bibliography after verifying the primary manifest",
    )
    ap.add_argument(
        "--reviewed", action="store_true", help="Build the individually matched edition supplement"
    )
    ap.add_argument(
        "--dataverse-discovery",
        action="store_true",
        help="Independently sourced open texts identified from the Harvard titles",
    )
    ap.add_argument(
        "--dataverse-body",
        action="store_true",
        help="Build the separately identified narrative-only reading text without prefatory matter",
    )
    args = ap.parse_args()
    if sum((args.reviewed, args.bibliography, args.dataverse_discovery, args.dataverse_body)) > 1:
        ap.error("Select a single supplement")
    supplement = (
        args.bibliography or args.reviewed or args.dataverse_discovery or args.dataverse_body
    )
    root = args.root.resolve()
    review = root / "dataset_sources/work/open-source-candidate-review"
    repo = review / "open-guji.git"
    if git(repo, "remote", "get-url", "origin").decode().strip().removesuffix(
        ".git"
    ) != ORIGIN.removesuffix(".git"):
        raise ValueError("Unexpected repository")
    manifests = root / "dataset_sources/work/corpus/manifests"
    already = {
        parse_qs(urlparse(json.loads(line)["source_url"]).query)["title"][0]
        for line in (manifests / "shiqu-fiction.jsonl").read_text().splitlines()
    }
    entries = [
        json.loads(line) for line in (review / "openguji-editions.jsonl").read_text().splitlines()
    ]
    kinds = {
        **dict.fromkeys(NOVELS, "prose_fiction"),
        **dict.fromkeys(
            "九尾龜 女仙外史 水滸後傳 東西晉演義 西遊補 彭公案 續紅樓夢 後三國石珠演義 野叟曝言 醒世姻緣傳 歧路燈 小五義 續小五義 兒女英雄傳 大宋中興通俗演義 綠野仙蹤 新石頭記 金瓶梅 紅樓夢（程甲本）".split(),
            "novel",
        ),
        **dict.fromkeys(COLLECTIONS, "prose_fiction"),
        **dict.fromkeys(PLAYS, "stage_play"),
    }
    base = manifests / "openguji-fiction.jsonl"
    frozen = set()
    evidence = {}
    bibliography = {}
    if supplement:
        if (
            not base.is_file()
            or sha(base.read_bytes())
            != "dd2c9557416f82a50496deef8a518497f42831681d2b3ee02261455075f5291f"
        ):
            raise ValueError(
                "Build and verify the primary OpenGuji manifest before adding the bibliography"
            )
        frozen = {json.loads(line)["id"] for line in base.read_text().splitlines()}
        evidence_file = review / "openguji-novel-bibliography-candidates.jsonl"
        evidence = {
            data["folder"]: data
            for line in evidence_file.read_text().splitlines()
            if (data := json.loads(line)).get("indexed_genre") == "孫楷第《中國通俗小說書目》著錄"
            and any(source.get("source") == "中國通俗小說書目" for source in data["sources"])
        }
        bibliography = {
            data["id"]: data
            for line in (review / "bibliographic-index/works.jsonl").read_text().splitlines()
            if (data := json.loads(line)).get("id")
        }
        for row in entries:
            proof = evidence.get(row["folder"])
            if not proof or proof["manifest_blob"] != row["manifest_blob"]:
                continue
            historical = proof.get("period") in {"ming", "qing", "sui-tang", "song", "yuan", "jin"}
            if not historical:
                description = " ".join(record.get("summary", "") for record in proof["sources"])
                historical = bool(
                    re.search(
                        "明刊|清刊|嘉慶|萬曆|道光|清抄|同治|乾隆|康熙|光緒|宣統|雍正|崇禎|明刻|清刻|嘉靖|明人|清人|清.{0,2}撰|明.{0,2}撰",
                        description,
                    )
                )
            if historical:
                kinds.setdefault(row["source_title_hint"], "prose_fiction")
    if args.reviewed:
        earlier = manifests / "openguji-bibliography-fiction.jsonl"
        frozen.update(json.loads(line)["id"] for line in earlier.read_text().splitlines())
        kinds = {title: details[1] for title, details in REVIEWED.items()}
    if args.dataverse_discovery:
        kinds = dict.fromkeys(DATAVERSE_DISCOVERY, "prose_fiction")
    if args.dataverse_body:
        kinds = {"再生緣": "prose_fiction"}
    selected = [
        r
        for r in entries
        if r["source_title_hint"] in kinds
        and r["source_title_hint"] not in already
        and (r["source"], r["kind"], r["quality"], r["license"])
        == ("wikisource", "transcription", "source", "CC BY-SA 4.0")
        and r["index_present"]
        and r["declared_chapter_files_present"]
    ]
    tree = {}
    for item in git(repo, "ls-tree", "-rz", COMMIT).split(b"\x00"):
        if item:
            meta, name = item.split(b"\t", 1)
            tree[name.decode()] = meta.split()[2].decode()
    folders = {r["folder"] for r in selected}
    members = list(
        dict.fromkeys(
            h
            for name, h in tree.items()
            if name.rpartition("/")[0] + "/" in folders
            and (name.endswith(".md") or name.endswith("/index.json"))
        )
    )
    print(f"{len(selected)} candidate editions, {len(members)} source blobs", flush=True)
    batches = [members[i : i + 100] for i in range(0, len(members), 100)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda group: ensure_objects(repo, group), batches))
    rows = []
    rejected = []
    seen = set()
    for r in selected:
        idx = json.loads(read_objects(repo, [r["index_blob"]])[r["index_blob"]])
        hs = [
            tree.get(r["folder"] + str(c.get("file", "")) + ".md")
            for c in idx.get("chapters") or []
        ]
        try:
            if not hs or not all(hs):
                raise Refusal("missing_chapters")
            if tuple(hs) in seen:
                raise Refusal("duplicate_body")
            row = derive(
                root,
                r,
                idx,
                read_objects(repo, hs),
                tree,
                kinds[r["source_title_hint"]],
                body_only=args.dataverse_body,
            )
            if supplement and row["id"] in frozen:
                seen.add(tuple(hs))
                continue
            if supplement:
                metadata = bibliography.get(r["work_id"], {})
                credits = [
                    credit["name"] + "（" + credit["role"] + "）"
                    for credit in metadata.get("authors", [])
                    if credit.get("name") and credit.get("role")
                ]
                if credits:
                    row["author"] = " / ".join(dict.fromkeys(credits))
                if metadata.get("_source_url"):
                    row["bibliographic_source"] = metadata["_source_url"]
                    row["bibliographic_sha256"] = metadata["_sha256"]
                measure = metadata.get("measure_info")
                if measure:
                    row["edition"] += f"；書目著錄：{measure}"
                    row["bibliographic_measure"] = measure
                row["source_chapters"] = len(idx["chapters"])
                if r["folder"] in evidence:
                    row["category_basis"] = (
                        "孫楷第《中國通俗小說書目》著錄："
                        + evidence[r["folder"]]["upstream_metadata"]
                    )
            if args.reviewed:
                revision, _, author, scope = REVIEWED[r["source_title_hint"]]
                if idx["source"].get("revid") != revision:
                    raise Refusal("unexpected_source_revision")
                row["source_scope"] = scope
                row["edition"] = idx.get("version_label", "") + "（" + scope + "）"
                if r["source_title_hint"] in {"鶯鶯傳", "逸史", "月明和尚度柳翠"}:
                    row["category_basis"] = scope + " " + row["source_url"]
                    row.pop("bibliographic_measure", None)
                    row.pop("bibliographic_source", None)
                    row.pop("bibliographic_sha256", None)
                if author:
                    row["author"] = author
            if args.dataverse_discovery or args.dataverse_body:
                blob, clue, author, scope = DATAVERSE_DISCOVERY[r["source_title_hint"]]
                if r["index_blob"] != blob:
                    raise Refusal("unexpected_source_edition")
                if args.dataverse_body:
                    scope = scope.replace("收序及八十回", "收八十回並除去侯芝序")
                row.update(
                    author=author,
                    discovery_url=clue,
                    source_scope=scope,
                    edition=scope,
                    category_basis=scope + " " + row["source_url"],
                )
            seen.add(tuple(hs))
            rows.append(row)
        except Refusal as reason:
            rejected.append({"title": r["source_title_hint"], "reason": str(reason)})
    suffix = "-edition-reviewed" if args.reviewed else "-bibliography" if args.bibliography else ""
    if args.dataverse_discovery:
        suffix = "-dataverse-reviewed"
    if args.dataverse_body:
        suffix = "-dataverse-body"
    destination = manifests / f"openguji{suffix}-fiction.jsonl"
    proposed = {r["id"]: json.dumps(r, ensure_ascii=False) + "\n" for r in rows}
    if len(proposed) != len(rows):
        raise ValueError("Duplicate OpenGuji edition ID")
    if destination.exists():
        existing = destination.read_text().splitlines(keepends=True)
        for line in existing:
            identifier = json.loads(line)["id"]
            if proposed.pop(identifier, None) != line:
                raise ValueError(f"Frozen record differs or is missing: {identifier}")
        if proposed and not supplement:
            raise ValueError("Allocate a separate supplement for new records")
        content = ("".join(existing) + "".join(proposed.values())).encode()
    else:
        content = "".join(proposed.values()).encode()
    if (
        not supplement
        and sha(content) != "dd2c9557416f82a50496deef8a518497f42831681d2b3ee02261455075f5291f"
    ):
        raise ValueError("Frozen primary OpenGuji manifest SHA-256 differs")
    if not destination.exists() or destination.read_bytes() != content:
        write_file(destination, content)
    if args.bibliography:
        admissible = manifests / "openguji-bibliography-admitted-fiction.jsonl"
        lines = content.decode().splitlines(keepends=True)
        for line in lines:
            entry = json.loads(line)
            denial = BIBLIOGRAPHY_EXCLUSIONS.get(entry["id"])
            if denial and denial["expected_file_sha256"] != entry["file_sha256"]:
                raise ValueError(f"Rejected edition text identity changed: {entry['id']}")
        active = "".join(
            line for line in lines if json.loads(line)["id"] not in BIBLIOGRAPHY_EXCLUSIONS
        ).encode()
        if admissible.exists() and not active.startswith(admissible.read_bytes()):
            raise ValueError(
                "A published bibliography edition changed; make a versioned correction"
            )
        if not admissible.exists() or active != admissible.read_bytes():
            write_file(admissible, active)
    write_file(
        review / f"openguji{suffix}-literary-audit.json",
        json.dumps(
            {
                "commit": COMMIT,
                "selected": len(selected),
                "accepted": len(rows),
                "rejections": rejected,
            },
            ensure_ascii=False,
            indent=2,
        ).encode(),
    )
    print(len(rows), "accepted", Counter(r["reason"] for r in rejected), flush=True)


if __name__ == "__main__":
    main()
