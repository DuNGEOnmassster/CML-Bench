"""Build source-linked TEI from selected, pinned Kanripo Wenyuan Ge fiction editions."""

import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from .explorer_data.build_catalog import make_record

ROOT = Path(__file__).resolve().parents[1]
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
CATALOG = "https://github.com/kanripo/KR-Catalog/blob/781711923e2ce6f82f6dacfb8576cd80774b7ec0/KR/KR3l.txt"
# The author is the edition attribution. A directory in 小說家類 alone does not establish fiction.
# Number of transcribed narrative volumes in this edition, excluding its editorial preface.
EDITIONS = {
    "KR3l0095": ("漢武故事", "佚名（舊題班固）", 1, "e233f5cabe5945aed88c0ea1acfae51b8a0ddf43"),
    "KR3l0097": ("洞冥記", "郭憲", 4, "def3ebd9b8a7357f86acd11ea661f35e946ad590"),
    "KR3l0098": ("拾遺記", "王嘉", 10, "e9f4fd6b96ff7197083462e20d2b390f467dfa4c"),
    "KR3l0099": ("搜神記", "干寶", 20, "18ae4dc1b5667ed8b2cce08b0fe074d7b8184119"),
    "KR3l0100": ("搜神後記", "舊題陶潛", 10, "4bb92a0b7ad2cd4b1babdbcc3df74c9e6a2a7712"),
    "KR3l0101": ("異苑", "劉敬叔", 10, "42aeebea64c13b3c733f9d454d0ba18e29bc1ea1"),
    "KR3l0102": ("續齊諧記", "吳均", 1, "e727c30cc6c4df860abcebe1f27b6f1f9ab2a23b"),
    "KR3l0103": ("還冤志", "顏之推", 1, "4a9805bbca314b7d59aa6dee2e3e2622b8abb375"),
    "KR3l0104": ("集異記", "薛用弱", 1, "9a248d4fedaafe856059f23e2688dfc67d715a9f"),
    "KR3l0107": ("前定錄", "鍾輅", 2, "55d13ebb1c84e9c441c751685e5a8435e5d48a24"),
    "KR3l0110": ("宣室志", "張讀", 11, "81ccda45fea05665ef21e7b0f090adbdb899e29e"),
    "KR3l0112": ("甘澤謠", "袁郊", 1, "c43b66368b1cdf870c782b6d3aecc2ed6f9e456e"),
    "KR3l0114": ("稽神錄", "徐鉉", 6, "f528335d8c1d5edfc026b281c62c56c8e5517e56"),
    "KR3l0115": ("江淮異人錄", "吳淑", 2, "b3cab5338d2ab8f4184eb2bd830c21c22547b08d"),
    "KR3l0118": ("太平廣記", "李昉等", 500, "daffb3e5eb6140fbeb0299253e6a25a481c1c660"),
    "KR3l0121": ("睽車志", "郭彖", 6, "e8f797b53c4c068bc0428490f4b5885c9e82b86d"),
    "KR3l0122": ("夷堅志", "洪邁", 50, "50e38629a1a4a18cc3fe751d38b06e891cf61b13"),
}
# These fixed files combine a catalogue preface, one book, and sometimes an appendix.
# Boundaries are inclusive original-file line numbers, verified against the pinned book.
SINGLE_FILE_LINES = {"KR3l0095": (92, 250), "KR3l0103": (45, 417), "KR3l0112": (43, 433)}
CHANGES = "去除版面行尾符、頁標、提要及卷首目錄，合併行排並加入 TEI 篇卷和原頁定位。保留原有異體字、缺字與原始外字代碼。"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def get_git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def checked_text(repo, commit, name):
    # git show reads the exact pinned blob independently of any working tree edit.
    return get_git(repo, "show", f"{commit}:{name}")


def volume_blocks(raw, key, name):
    lines = raw.decode("utf-8").splitlines()
    if "#+PROPERTY: ID " + key not in lines or "#+PROPERTY: BASEEDITION WYG" not in [
        line.rstrip() for line in lines
    ]:
        raise ValueError(f"unexpected source edition in {name}")
    if not any(line.startswith("#+PROPERTY: JUAN ") for line in lines):
        raise ValueError(f"missing volume header in {name}")
    page = None
    content = []
    for number, line in enumerate(lines, 1):
        if (line.startswith("#") and page is None) or line.startswith("#+PROPERTY: JUAN "):
            continue
        marker = re.fullmatch(
            r"<pb:(" + re.escape(name[:-4].replace("_", "_WYG_")) + r"-\d+[ab])>¶?", line
        )
        if marker:
            page = marker[1]
            continue
        value = line.removesuffix("¶")
        if not value.strip():
            continue
        if page is None or "<" in value or ">" in value or "#" in value or "¶" in value:
            raise ValueError(f"unrecognized markup {name}:{number}: {value[:40]}")
        content.append((number, page, value))
    if key in SINGLE_FILE_LINES:
        first, last = SINGLE_FILE_LINES[key]
        content = [item for item in content if first <= item[0] <= last]
    else:
        if not content[0][2].strip().startswith(("欽定四庫全書", "欽定四庫金書")):
            raise ValueError(f"unrecognized volume start in {name}")
        # The 太平廣記 contents header and table have shallower indentation than the
        # first story title. Keep titles in the narrative body, once per story.
        if key == "KR3l0118":
            start = next(i for i, row in enumerate(content) if re.match(r"^　{4}\S", row[2]))
        else:
            start = 2
            if "撰" in content[start][2] and re.match(r"^　{5,}", content[start][2]):
                start += 1
        # 江淮異人錄 ends in narrative. The other selected volumes explicitly repeat a colophon.
        end = len(content) if key == "KR3l0115" else len(content) - 1
        content = content[start:end]
    if not content:
        raise ValueError("empty text " + name)
    grouped = []
    for number, page, value in content:
        if not grouped or grouped[-1][0] != page:
            grouped.append([page, number, number, []])
        grouped[-1][2] = number
        grouped[-1][3].append(value.strip())
    return [(page, first, last, "".join(parts)) for page, first, last, parts in grouped]


def edition(root, key, fetch=False):
    title, author, count, commit = EDITIONS[key]
    corpus = root / "dataset_sources/work/corpus"
    local = corpus / "curated/kanripo"
    repo = local / key
    repo_url = f"https://github.com/kanripo/{key}"
    if fetch:
        if not repo.exists():
            repo.mkdir(parents=True)
        if not (repo / ".git").is_dir():
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
        exists = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "-e", commit + "^{commit}"], capture_output=True
        )
        if exists.returncode:
            get_git(repo, "fetch", "-q", "--depth=1", repo_url + ".git", commit)
    if get_git(repo, "rev-parse", "--verify", commit + "^{commit}").decode().strip() != commit:
        raise ValueError("missing pinned commit for " + key)
    index = checked_text(repo, commit, "Readme.org")
    files = re.findall(rb"\[\[file:(KR3l\d{4}_\d{3}\.txt)::", index)
    first = 0 if key in SINGLE_FILE_LINES else 1
    expected = [f"{key}_{i:03}.txt" for i in range(first, first + count)]
    actual = list(
        dict.fromkeys(n.decode() for n in files if first == 0 or not n.endswith(b"_000.txt"))
    )
    if actual != expected:
        raise ValueError("provider reading order mismatch for " + key)
    credit = f"{author}，《{title}》，文淵閣《四庫全書》本。電子轉錄：漢籍リポジトリ（Kanseki Repository）貢獻者。"
    url = f"{repo_url}/tree/{commit}"
    tei = ET.Element("TEI", xmlns="http://www.tei-c.org/ns/1.0")
    desc = ET.SubElement(ET.SubElement(tei, "teiHeader"), "fileDesc")
    titles = ET.SubElement(desc, "titleStmt")
    ET.SubElement(titles, "title").text = title
    ET.SubElement(titles, "author").text = author
    pub = ET.SubElement(desc, "publicationStmt")
    ET.SubElement(ET.SubElement(pub, "availability"), "licence", target=LICENSE).text = (
        credit + "CC BY-SA 4.0。" + CHANGES
    )
    ET.SubElement(ET.SubElement(desc, "sourceDesc"), "p").text = url
    body = ET.SubElement(ET.SubElement(tei, "text"), "body")
    receipts, counters = [], Counter()
    for name in expected:
        raw = checked_text(repo, commit, name)
        blocks = volume_blocks(raw, key, name)
        div = ET.SubElement(body, "div", type="juan", n=name)
        for page, first_line, last_line, value in blocks:
            link = f"{repo_url}/blob/{commit}/{name}#L{first_line}-L{last_line}"
            ET.SubElement(div, "p", n=page, corresp=link).text = value
            counters["characters"] += len(value)
            counters["unresolved_glyph_codes"] += len(re.findall(r"&KR\d+;", value))
        receipts.append({"name": name, "sha256": sha(raw), "pages": len(blocks)})
    out = local / "tei" / f"{key}-{commit[:12]}.xml"
    derived = ET.tostring(tei, encoding="utf-8", xml_declaration=True)
    write_file(out, derived)
    receipt = {
        "repo_commit": commit,
        "readme_sha256": sha(index),
        "source_url": url,
        "edition": "文淵閣四庫全書 WYG",
        "source_members": receipts,
        "raw_rights_evidence": "https://github.com/kanripo",
        "source_license": LICENSE,
        "credit": credit,
        "changes": CHANGES,
        "file_sha256": sha(derived),
        **counters,
    }
    receipt_path = local / "receipts" / (out.stem + ".json")
    data = json.dumps(receipt, ensure_ascii=False, indent=2).encode()
    write_file(receipt_path, data)
    return make_record(
        "kanripo",
        f"{key}@{commit[:12]}",
        title=title,
        author=author,
        language="zh",
        category="prose_fiction",
        worker_category="prose_fiction",
        source_url=url,
        file_sha256=sha(derived),
        bytes=len(derived),
        local_path=str(out.relative_to(root)),
        repo_commit=commit,
        edition="文淵閣四庫全書 WYG",
        snapshot_path=str(receipt_path.relative_to(root)),
        snapshot_sha256=sha(data),
        quality_tier="commit_pinned_scholarly_transcription",
        work_key=key,
        rights=credit + " CC BY-SA 4.0 " + LICENSE + " " + CHANGES,
        category_basis="Individually selected premodern fantastic tales / printed narrative fiction; "
        + CATALOG,
        item_license={
            "targets": [LICENSE],
            "statements": [credit, CHANGES],
            "evidence_urls": [url, "https://github.com/kanripo"],
        },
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
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="fetch missing source commits from the upstream repositories",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    rows = [edition(root, key, args.fetch) for key in EDITIONS]
    manifest = root / "dataset_sources/work/corpus/manifests/kanripo-fiction.jsonl"
    write_file(
        manifest, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    )
    print(f"{len(rows)} editions, {sum(r['bytes'] for r in rows):,} TEI bytes, {manifest}")


if __name__ == "__main__":
    main()
