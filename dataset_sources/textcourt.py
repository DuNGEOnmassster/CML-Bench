"""Read the reviewed, version-pinned Oxford TEXTCOURT XML from the intake cache."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from xml.etree import ElementTree as ET

from .explorer_data.build_catalog import make_record
from .worker import ROOT, local_path, sha

SOURCE = "textcourt"
INTAKE = ROOT / "dataset_sources/work/textcourt-intake"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
COLLECTION = "https://portal.sds.ox.ac.uk/Textcourt_Drama_Scripts"
NS = {"t": "http://www.tei-c.org/ns/1.0", "xml": "http://www.w3.org/XML/1998/namespace"}
XMLNS = "{" + NS["t"] + "}"
CHANGES = ("按牛津 TEI 页行提取本版演出正文，保留异体字、曲牌、唱白与科介。"
           "省略正文前题录、序文、排版空白及单列的韵句符号，按原页合行。阅读文本沿用 CC BY-SA 4.0。")
METER = re.compile(r"[{｛](?:韻|句|讀|疊|叠|格)[}｝]")
TAGS = {"body", "div1", "p", "lb", "pb", "persName", "objectName", "placeName",
        "date", "lg", "head", "l", "stage"}


def require(ok, message):
    if not ok:
        raise ValueError("TEXTCOURT: " + message)


@lru_cache(maxsize=1)
def reviewed():
    return json.loads(Path(__file__).with_name("textcourt-reviewed.json").read_bytes())


def label(node):
    return " ".join(" ".join(node.itertext()).split())


def chinese(value):
    return sum(unicodedata.name(c, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))
               for c in value)


def unit_adapter(pin):
    layout = pin.get("layout")
    if layout == "ming-units":
        from . import textcourt_ming
        return textcourt_ming
    if layout == "qing-acts":
        from . import textcourt_qing_acts
        return textcourt_qing_acts
    if layout == "qing-excerpt-units":
        from . import textcourt_qing_excerpts
        return textcourt_qing_excerpts
    if layout == "qing-music":
        from . import textcourt_qing_music
        return textcourt_qing_music
    if layout == "single-folios":
        from . import textcourt_single_folios
        return textcourt_single_folios
    require(layout is None, "unsupported edition layout")
    return None


def pages(raw, code):
    """Walk mixed content once. pb/lb can occur inside names or stage directions."""
    pin = reviewed()[code]
    adapter = unit_adapter(pin)
    if adapter:
        return adapter.pages(raw, code, pin)
    require(sha(raw) == pin["xml_sha256"], "XML digest " + code)
    root = ET.fromstring(raw)
    require(root.tag == XMLNS + "TEI", "TEI namespace")
    bodies = root.findall("t:text/t:body", NS)
    require(len(bodies) == 1 and [e.tag for e in bodies[0]] == [XMLNS + "div1"]
            and [e.tag for e in bodies[0][0]] == [XMLNS + "p"], "single performance unit")
    number = 0
    page = None
    lines = []
    folios = []
    current = None

    def append(value):
        value = "".join((value or "").split()).strip("\ufeff")
        if not value:
            return
        if current is None:
            require(number < pin["first_lb"], "unlocated text inside performance")
        else:
            current.append(value)

    def visit(node):
        nonlocal number, page, current
        tag = node.tag.removeprefix(XMLNS)
        require(tag in TAGS and node.get("{%s}lang" % NS["xml"], "zh") == "zh", "unreviewed markup " + tag)
        if tag == "head":
            require(node.get("type") == "qupai", "non-musical heading")
        if tag == "pb":
            page = node.get("n", "")
            require(re.fullmatch(r"[0-9]+[ab]?", page) and page not in folios, "folio order/identity")
            folios.append(page)
            current = None
        elif tag == "lb":
            number += 1
            require(page and node.get("n") == str(number), "line order/identity")
            current = []
            lines.append((page, number, current))
        append(node.text)
        for child in node:
            visit(child)
            append(child.tail)

    visit(bodies[0])
    require(number == pin["last_lb"], "unreviewed final line")
    output = []
    for page, n, fragments in lines:
        if n < pin["first_lb"]:
            continue
        value = METER.sub("", "".join(fragments))
        # 唱 is a source performance cue. Hold other ambiguous brace annotations.
        check = value.replace("{唱}", "").replace("｛唱｝", "")
        require(not re.search(r"[{}｛｝A-Za-z\ufffd\ufeff]", check), f"apparatus or Latin text {page}/{n}")
        if not output or output[-1]["folio"] != page:
            output.append({"folio": page, "first_lb": n, "last_lb": n, "text": ""})
        output[-1]["text"] += value
        output[-1]["last_lb"] = n
    require(output and all(p["text"] for p in output), "empty performance folio")
    for pg in output:
        pg["locator"] = f"{pin['version_doi']} | TEI pb={pg['folio']} lb={pg['first_lb']}-{pg['last_lb']}"
    return output


def record_code(row):
    key = row.get("record_id") or row["id"]
    code = key.removeprefix("textcourt:").split("@")[0]
    require(code in reviewed() and key == edition_id(code), "unreviewed record identity")
    return code


def edition_id(code):
    return f"textcourt:{code}@{reviewed()[code]['version_doi'].rsplit('.', 2)[-2]}.v1"


def source_blocks(raw, row):
    return [{"type": "source_text", "speaker": None, "text": p["text"], "locator": p["locator"]}
            | ({"break_before": True} if p.get("break_before") else {})
            for p in pages(raw, record_code(row))]


def edition(code):
    pin = reviewed()[code]
    folder = INTAKE / code
    xml = folder / (code + ".xml")
    metadata = (folder / "article.json").read_bytes()
    require(sha(metadata) == pin["metadata_sha256"], "article digest " + code)
    article = json.loads(metadata)
    raw = xml.read_bytes()
    folios = pages(raw, code)
    body = " ".join(p["text"] for p in folios)
    require(len(body) >= 500 and chinese(body) / len(body) >= .65, "Chinese text quality")
    doi = pin["version_doi"]
    item_id = article["id"]
    require(article["group_id"] == 57968 and article["version"] == 1
            and doi == f"https://doi.org/10.25446/oxford.{item_id}.v1" == "https://doi.org/" + article["doi"]
            and code in article["title"] and article["license"]["url"] == LICENSE, "Oxford version or license")
    entry = article["url_public_html"]
    upstream = f"https://textcourt.ames.ox.ac.uk/database/scripts/{code}/"
    require(entry.startswith("https://portal.sds.ox.ac.uk/articles/") and entry.endswith(f"/{item_id}/1")
            and upstream.rstrip("/") in [u.rstrip("/") for u in article["references"]], "version sources")
    [file] = [f for f in article["files"] if f["name"].lower().endswith(".xml") and
              (f["name"][:-4] == code or f["name"][:-4].endswith(" " + code))]
    require(file["computed_md5"] == hashlib.md5(raw).hexdigest() and len(raw) == file["size"]
            and file["download_url"] == f"https://ndownloader.figshare.com/files/{file['id']}", "Oxford XML file")
    doc = ET.fromstring(raw)
    desc = doc.find("t:teiHeader/t:fileDesc", NS)

    def values(path):
        return [label(e) for e in desc.findall(path, NS)]

    require(values('t:titleStmt/t:title[@type="script"][@subtype="code"]') == [code]
            and values("t:extent") == [pin["source_extent"] if pin.get("layout") == "qing-excerpt-units" else "Complete"]
            and desc.find(f't:publicationStmt/t:availability/t:licence[@target="{LICENSE}"]', NS) is not None,
            "TEI identity, extent or license")
    [title] = values('t:titleStmt/t:title[@type="script"][@xml:lang="zh"]')
    authors = values('t:sourceDesc//t:author[@xml:lang="zh"]')
    credits = values("t:editionStmt/t:respStmt")
    holdings = values('t:notesStmt/t:note[@type="holding"]//t:title[@xml:lang="zh"]')
    dates = values("t:sourceDesc//t:date")
    [publisher] = values("t:publicationStmt/t:publisher")
    dynasty = "Ming Dynasty" if pin.get("layout") == "ming-units" else "Qing Dynasty"
    require(authors and holdings and dynasty in dates and len(credits) >= 2
            and any("TEXTCOURT" in c for c in credits), "source and attribution")
    credit = f"《{title}》 {code}，TEXTCOURT digital edition。{publisher}。 " + " · ".join(credits)
    first, last = folios[0], folios[-1]
    scope = (f"牛津标记此剧本版本为 Complete。演出正文自原页 {first['folio']} 第 {first['first_lb']} 行"
             f"至原页 {last['folio']} 第 {last['last_lb']} 行。底本：" + "、".join(holdings) + "。")
    changes = CHANGES
    category = "Reviewed Qing court performance script, complete Oxford edition"
    adapter = unit_adapter(pin)
    if adapter:
        unit_scope = adapter.ming_scope if dynasty == "Ming Dynasty" else adapter.scope
        scope = unit_scope(pin, folios) + " 底本：" + "、".join(holdings) + "。"
        changes = adapter.changes(pin) if dynasty == "Ming Dynasty" else adapter.CHANGES
        category = "Reviewed historical court drama, individually verified performance units"
    scans = {f["name"]: f["download_url"] for f in article["files"] if f["name"].lower().endswith((".jpg", ".jpeg"))}
    scan_stems = {}
    for name, url in scans.items():
        stem = Path(name).stem
        scan_stems[stem] = None if stem in scan_stems else url

    def scan_url(facs):
        name = Path(facs or "").name
        if name in scans:
            return scans[name]
        if name.lower().endswith((".jpg", ".jpeg")):
            return scan_stems.get(Path(name).stem)
        return None

    facs = {e.get("n"): scan_url(e.get("facs")) for e in doc.findall(".//t:body//t:pb", NS)}
    members = [{**{k: p[k] for k in ("folio", "first_lb", "last_lb", "locator", "pb_ordinal",
                                      "source_pb_n", "source_lb_start", "source_lb_end") if k in p},
                "characters": len(p["text"]), "sha256": sha(p["text"].encode()),
                "source_url": scan_url(p.get("source_facs"))
                              or facs.get(p["folio"]) or file["download_url"]} for p in folios]
    receipt = dict(record_id=edition_id(code), script=code, version_doi=doi, item_url=entry,
                   xml_url=file["download_url"], script_url=upstream, collection_url=COLLECTION,
                   metadata_url=f"https://api.figshare.com/v2/articles/{item_id}/versions/1",
                   xml_sha256=sha(raw), xml_md5=file["computed_md5"], metadata_sha256=sha(metadata),
                   title=title, authors=authors, contributors=credits, publisher=publisher, historical_date=dates,
                   repository_authors=[a["full_name"] for a in article["authors"]], holdings=holdings,
                   holding_links=[e.get("target") for e in desc.findall('t:notesStmt/t:note[@type="link"]//t:ref', NS)],
                   source_members=members, license_url=LICENSE, credit=credit, changes=changes,
                   edition_scope=scope, normalized_body_sha256=sha(body.encode()))
    return receipt, make_record(SOURCE, edition_id(code).split(":", 1)[1], title=title, author=" / ".join(authors),
            language="zh", category="stage_play", worker_category="stage_play", source_url=doi,
            file_sha256=sha(raw), local_path=str(xml.relative_to(ROOT)), bytes=len(raw),
            snapshot_path=str((INTAKE / "receipts" / (code + ".json")).relative_to(ROOT)),
            snapshot_sha256=sha(receipt_bytes(receipt)), edition=code, normalized_body_sha256=sha(body.encode()),
            work_key=code.split("_")[0], quality_tier="version_pinned_scholarly_transcription",
            category_basis=category,
            item_license={"targets": [LICENSE], "evidence_urls": [doi, entry, upstream], "statements": credits},
            atlas_license="CC-BY-SA-4.0", attribution=credit, changes=changes, rights_status="reviewed",
            rights=credit + " " + LICENSE, source_scope=scope, release_ready=False)


def receipt_bytes(receipt):
    return (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode()


def verify(row):
    code = record_code(row)
    receipt, rec = edition(code)
    require(row["snapshot_path"] == rec["snapshot_path"]
            and local_path(rec["snapshot_path"]).read_bytes() == receipt_bytes(receipt)
            and row["snapshot_sha256"] == rec["snapshot_sha256"]
            and (row.get("sha256") or row.get("file_sha256")) == rec["file_sha256"]
            and (row.get("text_path") or row.get("local_path")) == rec["local_path"]
            and row["source_id"] == SOURCE and row["source_url"] == rec["source_url"]
            and row["item_license"] == rec["item_license"] and row.get("release_ready") is False,
            "receipt mismatch for " + code)
    if "id" in row:
        require(all(row.get(k) == rec[k] for k in ("attribution", "changes", "atlas_license", "source_scope",
                    "edition", "title", "author", "language", "category")), "catalog attribution or scope")
    return receipt
