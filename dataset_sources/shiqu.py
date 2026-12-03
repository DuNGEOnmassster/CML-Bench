"""Rebuild source-linked TEI from Shiqu's pinned Wikisource HTML and chapter parsers.

Supply its checkout at the pinned commit or the same verified files under
work/corpus/curated/shiqu/<commit prefix>, with Node 24+ and htmlparser2@10.0.0
installed there. No upstream app, scripts, model, or generation service is run.
"""

import argparse
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from .explorer_data.build_catalog import make_record
from .kanripo import LICENSE, ROOT, sha, write_file

COMMIT = "59f9e4b4fc64933c46367ff82f4636fac3fff923"
UPSTREAM = f"https://github.com/yysun/shiqu/blob/{COMMIT}/data/library/"
PINNED = {
    "data/library/catalog.json": "86e7635b142d78366fb604ca09ce298404c819d15545baace8ad7937b051f809",
    "data/library/licenses/CC-BY-SA-4.0.txt": "28a9529c7d0bb4dc51f4bf5c116a3d16ef247a052f7591466768ddf563fd1cf5",
    "data/library/source-notices.md": "42a09f6c2669740c18dbd043c6f56b8a6c912eeb747a0fe865b09ae50eec5a73",
    "server/local-book-html.ts": "4e004a0424dfb77e92946931b1da7ca700de9e9b0316af41cc06c6e4790505bc",
    "server/local-book-licensed.ts": "f0719194a39fa1f6d8875f3bfff56ef8173ad554baf6f86361915cab661c33d9",
    "server/local-book-parsers.ts": "5fa96ac5e0cb5d0f23a286a6a3d27600a7dbd1f7fb23f3e0e79e4016729d2839",
    "server/local-book-wiki-stories.ts": "0d9020d0184c01673243f8cf69b9028c180a52f5ac660f85a6b1b6e450cf82d6",
    "server/local-source-quality.ts": "b426bc2a609ab5ce94bde1b11a696e8c53c56770087d3983052932f283831db3",
}
# The snapshot also includes history, geography and philosophy. Select actual fiction editions.
BOOKS = {
    "liaozhai": "liaozhai",
    "西游记": "xiyou",
    "三国演义": "sanguo",
    "红楼梦": "honglou",
    "水浒传": "shuihu",
    "儒林外史": "rulin",
    "三侠五义": "sanxia",
    "隋唐演义": "suitang",
    "封神演义": "fengshen",
    "喻世明言": "yushi",
    "警世通言": "jingshi",
    "醒世恒言": "xingshi",
    "初刻拍案惊奇": "chuke",
    "二刻拍案惊奇": "erke",
    "说岳全传": "shuoyue",
    "镜花缘": "jinghua",
}
STORY_COLLECTIONS = {"liaozhai", "喻世明言", "警世通言", "醒世恒言", "初刻拍案惊奇", "二刻拍案惊奇"}
CHANGES = (
    "依固定網頁原件分離正文和介面，保留電子底本字形與篇卷次序；整理為 TEI，逐章附原頁修訂連結。"
)


def fetch_file(snapshot, name, expected):
    target = (snapshot / name).resolve()
    if not target.is_relative_to(snapshot):
        raise ValueError("Source path escapes snapshot")
    if target.is_file() and sha(target.read_bytes()) == expected:
        return
    source = f"https://raw.githubusercontent.com/yysun/shiqu/{COMMIT}/" + quote(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        for _ in range(3):
            result = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "90",
                    "--output",
                    str(pending),
                    source,
                ],
                capture_output=True,
            )
            if result.returncode == 0 and sha(pending.read_bytes()) == expected:
                pending.replace(target)
                return
        raise ValueError("Download or SHA verification failed: " + name)
    finally:
        pending.unlink(missing_ok=True)


def fetch_snapshot(snapshot):
    for name, expected in PINNED.items():
        fetch_file(snapshot, name, expected)
    entries = json.loads((snapshot / "data/library/catalog.json").read_text())["books"]
    files = [
        ("data/library/" + e["originalFile"] + "/" + item["file"], item["sha256"])
        for e in entries
        if e["id"] in BOOKS
        for item in e["originalFiles"]
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda pair: fetch_file(snapshot, *pair), files))
    if not (snapshot / "node_modules/htmlparser2").is_dir():
        subprocess.run(
            [
                "npm",
                "install",
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                "--no-save",
                "--prefix",
                str(snapshot),
                "htmlparser2@10.0.0",
            ],
            check=True,
        )


def derive(root, snapshot, entry):
    source = entry["source"]
    if source.get("license") != "CC-BY-SA-4.0" or source.get("licenseUrl") != LICENSE:
        raise ValueError("Missing transcription license")
    originals = entry["originalFiles"]
    tree_hash = sha("\n".join(row["file"] + "\t" + row["sha256"] for row in originals).encode())
    if tree_hash != source["sha256"]:
        raise ValueError("Source tree fingerprint mismatch")
    wrapper = Path(__file__).with_name("shiqu_reader.mjs")
    output = subprocess.check_output(
        [
            "node",
            "--permission",
            f"--allow-fs-read={snapshot}",
            f"--allow-fs-read={wrapper}",
            str(wrapper),
            str(snapshot),
            entry["id"],
        ],
        timeout=180,
    )
    sections = json.loads(output)
    if not sections or len({s["id"] for s in sections}) != len(sections):
        raise ValueError("Invalid sections")
    title, author, identifier = entry["title"], entry["author"], BOOKS[entry["id"]]
    fixed_index = next(i["sourceUrl"] for i in originals if i["file"] == "index.html")
    credit = (
        f"{author}，《{title}》。電子轉錄：中文維基文庫各章貢獻者。"
        f"原頁版本與署名歷史索引：{UPSTREAM}catalog.json 。快照整理：Shiqu。"
    )
    tei = ET.Element("TEI", xmlns="http://www.tei-c.org/ns/1.0")
    desc = ET.SubElement(ET.SubElement(tei, "teiHeader"), "fileDesc")
    titles = ET.SubElement(desc, "titleStmt")
    ET.SubElement(titles, "title").text = title
    ET.SubElement(titles, "author").text = author
    avail = ET.SubElement(ET.SubElement(desc, "publicationStmt"), "availability")
    ET.SubElement(avail, "licence", target=LICENSE).text = credit + " CC BY-SA 4.0。" + CHANGES
    ET.SubElement(ET.SubElement(desc, "sourceDesc"), "p").text = fixed_index
    body = ET.SubElement(ET.SubElement(tei, "text"), "body")
    source_urls = {i["sourceUrl"] for i in originals}
    for s in sections:
        if s["url"] not in source_urls or not re.match(
            r"https://zh\.wikisource\.org/w/index\.php\?.*oldid=\d+", s["url"]
        ):
            raise ValueError("Unpinned section: " + s["id"])
        d = ET.SubElement(body, "div", n=s["id"], corresp=s["url"], label=s["title"])
        for value in s["text"]:
            ET.SubElement(d, "p").text = value
    derived = ET.tostring(tei, encoding="utf-8", xml_declaration=True)
    folder = root / "dataset_sources/work/corpus/curated/shiqu"
    out = folder / "tei" / f"{identifier}-{tree_hash[:12]}.xml"
    write_file(out, derived)
    receipt = {
        "repo_commit": COMMIT,
        "source_url": fixed_index,
        "source_tree_sha256": tree_hash,
        "rights_evidence": [
            UPSTREAM + "source-notices.md",
            "https://zh.wikisource.org/wiki/Wikisource:版權信息",
        ],
        "credit": credit,
        "changes": CHANGES,
        "catalog_scope": entry["scope"],
        "known_issues": entry.get("knownIssues"),
        "source_members": originals,
        "sections": len(sections),
        "file_sha256": sha(derived),
        "characters": sum(len(p) for s in sections for p in s["text"]),
    }
    receipt_path = folder / "receipts" / (out.stem + ".json")
    data = json.dumps(receipt, ensure_ascii=False, indent=2).encode()
    write_file(receipt_path, data)
    kind = "prose_fiction" if entry["id"] in STORY_COLLECTIONS else "novel"
    return make_record(
        "shiqu",
        identifier + "@" + tree_hash[:12],
        title=title,
        author=author,
        language="zh",
        category=kind,
        worker_category=kind,
        source_url=fixed_index,
        bytes=len(derived),
        file_sha256=sha(derived),
        local_path=str(out.relative_to(root)),
        repo_commit=COMMIT,
        edition=entry["scope"],
        work_key=identifier,
        snapshot_path=str(receipt_path.relative_to(root)),
        snapshot_sha256=sha(data),
        quality_tier="revision_pinned_transcription",
        category_basis=entry["genre"],
        item_license={
            "targets": [LICENSE],
            "statements": [credit, CHANGES],
            "evidence_urls": [fixed_index, UPSTREAM + "source-notices.md"],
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="acquire and verify missing original files and parser dependency",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    corpus = root / "dataset_sources/work/corpus"
    snapshot = (args.checkout or corpus / "curated/shiqu" / COMMIT[:12]).resolve()
    if args.fetch:
        fetch_snapshot(snapshot)
    for name, expected in PINNED.items():
        if sha((snapshot / name).read_bytes()) != expected:
            raise ValueError("Upstream snapshot mismatch for " + name)
    entries = {
        e["id"]: e
        for e in json.loads((snapshot / "data/library/catalog.json").read_text())["books"]
    }
    rows = [derive(root, snapshot, entries[key]) for key in BOOKS]
    manifest = corpus / "manifests/shiqu-fiction.jsonl"
    write_file(manifest, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    print(f"{len(rows)} editions, {sum(r['bytes'] for r in rows):,} TEI bytes, {manifest}")


if __name__ == "__main__":
    main()
