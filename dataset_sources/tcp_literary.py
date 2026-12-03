"""High-precision, reproducible literary classifier for commit-pinned TCP TEI P5 texts.

Only explicitly audited literary candidates (stage plays and prose fiction/novels)
are emitted to the audited manifest. Sermons, catechisms, legal statutes, trials,
verse collections, pamphlets, and historical treatises are excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EEBO_MANIFEST = ROOT / "dataset_sources/work/corpus/manifests/tcp-eebo-github-p5.jsonl"
DEFAULT_OUT = ROOT / "dataset_sources/work/corpus/manifests/tcp-eebo-literary-audited.jsonl"
DEFAULT_REPORT = ROOT / "dataset_sources/reports/tcp-eebo-literary-audit-2026-12-02.json"

RULE_VERSION = "tcp-eebo-p5-literary-v2"

EXCLUDE_TITLE_RE = re.compile(
    r"\b(sermon|sermons|catechism|grammar|spelling|dictionary|lexicon|almanac|almanack|"
    r"statutes?|ordinance|proclamation|petition|treatise|discou?rse|discovrse|trial of|tryal of|"
    r"trials? of|report of|minutes of|journal of the house|acts and laws|charter|"
    r"constitution|psalms?|hymns?|prayers?|liturgy|bible|testament|gospel|catalog(?:ue)?|"
    r"pastoral letter|funeral|obsequies|elegy|elegies|epistle|satire|satyr|poem|poems|"
    r"poetry|poetical works|verse|verses|ballad|songs?|ode|odes|ecclesiastical|theology|"
    r"theological|controvers(?:y|ie)|confession of faith|directory for|articles of|"
    r"declaration of|narrative of the|account of the|true relation|faithful narrative|"
    r"last speech|dying speech|execution|piracy|captivity|voyage|travels?|geography|"
    r"anatomy|chirurgery|physick|medicine|arithmetic|geometry|astronomy|herbal|husbandry|"
    r"collected works|works of|serenata|oratorio|cantata|libretto|dialogue betweene?|"
    r"conference betweene?|in another conference|disputation|debate betweene?|case of|"
    r"vindication of|apology for|defense of|defence of|answer to|reply to|refutation|"
    r"animadversions|some observations on|observations upon|remarks on|criticism|"
    r"hue and cry|beast of rome|pope'?s)\b",
    re.I,
)

EXCLUDE_TERM_RE = re.compile(
    r"\b(sermons?|catechisms?|trials?|poetry|poems|elegiac poetry|ballads|songs|hymns|"
    r"bible|theology|apologetics|church history|controversial literature|almanacs|"
    r"law|statutes|grammar|dictionaries|medicine|botany|mathematics|geography|voyages|"
    r"captivities|executions|biograph(?:y|ies)|autobiograph(?:y|ies)|diaries|letters|"
    r"political science|political satire|great britain\s*--\s*politics|church of england|"
    r"catholic church|puritans|quakers|criticism,\s*interpretation|commentaries)\b",
    re.I,
)

DRAMA_TITLE_RE = re.compile(
    r"\b(a comed(?:y|ie)|a traged(?:y|ie)|a tragi-?comed(?:y|ie|i)|a farce|a mas(?:que|ke)|"
    r"a play|an opera|a ballad opera|a comic opera|a dramatic|a dramatick|an interlude|"
    r"a pastoral comed(?:y|ie)|a pastoral drama|a pastoral tragi-?comed(?:y|ie)|"
    r"acted at|acted by|acted before|playd at|playd by|play'd at|play'd by|"
    r"performed at|presented at|presented before|theatre-?royal|drury-?lane|"
    r"covent-?garden|lincoln'?s-?inn-?fields|hay-?market|duke'?s theatre|"
    r"king'?s theatre|blacke?-?fryars|blacke?-?friers|globe|dorset garden|cock-?pit|"
    r"salisbury-?court)\b",
    re.I,
)

DRAMA_TERM_RE = re.compile(
    r"(?:--\s*drama\b|\benglish drama\b|\bamerican drama\b|\bfrench drama\b|\blatin drama\b|"
    r"\bgreek drama\b|\bitalian drama\b|\bspanish drama\b|\bcomedies\b|\btragedies\b|"
    r"\bmasques\b|\binterludes\b|\bfarces\b|\boperas\b|\btragicomedies\b)",
    re.I,
)

NOVEL_TITLE_RE = re.compile(
    r"\b(a novel|a romance|a moral tale|moral tales|fairy tales|oriental tales|"
    r"arabian nights|heroick romance|heroic romance|a comical romance|a comic romance|"
    r"a pleasant history|pleasant and delightful history)\b",
    re.I,
)

FICTION_TERM_RE = re.compile(
    r"(?:--\s*fiction\b|\bnovels\b|\benglish fiction\b|\bamerican fiction\b|\bfrench fiction\b|"
    r"\bitalian fiction\b|\bspanish fiction\b|\bromances\b|\bfables\b|\btales\b|\bfairy tales\b)",
    re.I,
)

RE_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)
RE_AUTHOR = re.compile(r"<author[^>]*>(.*?)</author>", re.S | re.I)
RE_TERM = re.compile(r"<term[^>]*>(.*?)</term>", re.S | re.I)
RE_LANG = re.compile(r'<language[^>]*ident="([^"]+)"', re.I)
RE_LICENCE = re.compile(r"<availability[^>]*>(.*?)</availability>", re.S | re.I)
RE_CAST = re.compile(
    r"<castList\b|type=[\"'](?:play|drama|dramatis_personae|dramatis personae|"
    r"comedy|tragedy|tragicomedy|masque|farce|opera)[\"']",
    re.I,
)
RE_ACT = re.compile(r"<div\d?\s+[^>]*type=[\"']act[\"']", re.I)
RE_DTD = re.compile(rb"<!\s*(DOCTYPE|ENTITY)\b", re.I)


def clean_xml_text(raw_text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw_text)).strip()


def classify_eebo_p5(row: dict, repo_root: Path = ROOT, max_bytes: int = 30_000_000) -> dict | None:
    """Apply high-precision deterministic literary rules to a single EEBO TEI P5 row."""
    if row.get("status") != "complete" or not row.get("xml_well_formed") or not row.get("body_nonempty"):
        return None
    path = (repo_root / row["path"]).resolve()
    if not path.is_file():
        return None
    size = path.stat().st_size
    if size <= 0 or size > max_bytes:
        return None
    with path.open("rb") as fh:
        head_bytes = fh.read(20000)
        rest_bytes = fh.read(140000)
    if RE_DTD.search(head_bytes):
        return None

    head = head_bytes.decode("utf-8", "ignore")
    body_peek = (head + rest_bytes.decode("utf-8", "ignore"))
    body_low = body_peek.lower()

    # Extract header fields only from <teiHeader>
    header_end = head.lower().find("</teiheader>")
    header_text = head[: header_end + 12] if header_end != -1 else head
    titles = [clean_xml_text(m) for m in RE_TITLE.findall(header_text)]
    title = next((t for t in titles if t), row["tcp_id"])
    authors = [clean_xml_text(m) for m in RE_AUTHOR.findall(header_text)]
    author = " / ".join(dict.fromkeys(a for a in authors if a))
    terms = [clean_xml_text(m) for m in RE_TERM.findall(header_text)]
    terms = [t for t in terms if t]
    terms_joined = " || ".join(terms)
    langs = RE_LANG.findall(header_text)
    language = langs[0].lower() if langs else "eng"
    avail_m = RE_LICENCE.search(header_text)
    availability = clean_xml_text(avail_m.group(1)) if avail_m else ""

    if EXCLUDE_TITLE_RE.search(title):
        return None

    sp_count = body_low.count("<sp>") + body_low.count("<sp ")
    stage_count = body_low.count("<stage>") + body_low.count("<stage ")
    has_cast = bool(RE_CAST.search(body_peek))
    has_acts = len(RE_ACT.findall(body_peek)) >= 2 and sp_count >= 10
    is_drama_term = bool(DRAMA_TERM_RE.search(terms_joined)) and not bool(EXCLUDE_TERM_RE.search(terms_joined))
    is_drama_title = bool(DRAMA_TITLE_RE.search(title))

    matched_rules: list[str] = []
    worker_category: str | None = None

    if (
        has_acts
        or (has_cast and sp_count >= 10 and (stage_count >= 5 or is_drama_term or is_drama_title))
        or ((is_drama_term or is_drama_title) and sp_count >= 12 and stage_count >= 3)
    ):
        # Even with <castList> or drama terms, exclude if header terms explicitly flag sermons/theology/politics
        if EXCLUDE_TERM_RE.search(terms_joined) and not has_acts:
            return None
        worker_category = "stage_play"
        if has_cast:
            matched_rules.append("tei_castlist_or_play_div")
        if has_acts:
            matched_rules.append("tei_multi_act_with_sp")
        if is_drama_term:
            matched_rules.append("controlled_drama_subject_term")
        if is_drama_title:
            matched_rules.append("explicit_drama_title_genre")
    else:
        is_fic_term = bool(FICTION_TERM_RE.search(terms_joined)) and not bool(EXCLUDE_TERM_RE.search(terms_joined))
        is_fic_title = bool(NOVEL_TITLE_RE.search(title)) and not bool(EXCLUDE_TERM_RE.search(terms_joined))
        if is_fic_term or is_fic_title:
            # Exclude verse-dominant works (mostly <l> lines instead of <p> prose)
            l_cnt = body_low.count("<l>") + body_low.count("<l ")
            p_cnt = body_low.count("<p>") + body_low.count("<p ")
            if l_cnt > p_cnt * 3 and l_cnt > 40:
                return None
            if p_cnt < 3:
                return None
            worker_category = "prose_fiction"
            if is_fic_term:
                matched_rules.append("controlled_fiction_subject_term")
            if is_fic_title:
                matched_rules.append("explicit_fiction_title_genre")

    if not worker_category:
        return None

    # Confirm XML well-formedness & single <body> without DTD via strict full read?
    # Note: tcp-eebo-github-p5.jsonl already verified xml_well_formed & has_body & sha256.
    return {
        "source_id": "tcp_eebo",
        "tcp_id": row["tcp_id"],
        "id": f"tcp_eebo:{row['tcp_id']}",
        "title": title,
        "author": author,
        "language": language,
        "category": worker_category,
        "worker_category": worker_category,
        "local_path": row["path"],
        "source_url": row.get("source_url") or row.get("repository_url") or "",
        "repository_url": row.get("repository_url") or "",
        "repo_commit": row.get("commit") or "",
        "bytes": size,
        "file_sha256": row["sha256"],
        "rule_version": RULE_VERSION,
        "matched_rules": matched_rules,
        "subject_terms": terms,
        "category_basis": f"{RULE_VERSION}: " + ", ".join(matched_rules),
        "rights": row.get("rights_statement", ""),
        "item_license": {
            "targets": ["https://creativecommons.org/publicdomain/zero/1.0/"]
            if "cc0" in availability.lower() or "public domain" in availability.lower()
            else [],
            "statements": [availability] if availability else [row.get("rights_statement", "")],
            "evidence_urls": [
                row.get("rights_evidence") or "https://textpartnership.net/pages/faq.html",
                row.get("repository_url") or "",
            ],
            "basis": "tcp_tei_header_availability",
        },
        "sp_sample_count": sp_count,
        "release_ready": False,
    }


def build_eebo_literary_manifest(
    repo_root: Path = ROOT,
    manifest_in: Path = EEBO_MANIFEST,
    out_path: Path = DEFAULT_OUT,
    report_path: Path = DEFAULT_REPORT,
    sample_per_kind: int = 30,
    seed: int = 20261202,
) -> dict:
    rows = []
    with manifest_in.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))

    matched = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(lambda r: classify_eebo_p5(r, repo_root), rows):
            if res is not None:
                matched.append(res)

    matched.sort(key=lambda r: r["tcp_id"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in matched).encode("utf-8")
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(out_path)

    by_kind = Counter(r["worker_category"] for r in matched)
    by_lang = Counter(r["language"] for r in matched)
    by_rule = Counter(rule for r in matched for rule in r["matched_rules"])
    rng = random.Random(seed)
    samples = {}
    for kind in sorted(by_kind):
        pool_items = [r for r in matched if r["worker_category"] == kind]
        chosen = rng.sample(pool_items, min(sample_per_kind, len(pool_items)))
        samples[kind] = [
            {
                "tcp_id": r["tcp_id"],
                "title": r["title"],
                "author": r["author"],
                "language": r["language"],
                "bytes": r["bytes"],
                "matched_rules": r["matched_rules"],
                "subject_terms": r["subject_terms"][:4],
            }
            for r in chosen
        ]

    report = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rule_version": RULE_VERSION,
        "source_manifest": str(manifest_in.relative_to(repo_root)),
        "source_manifest_records": len(rows),
        "audited_manifest": str(out_path.relative_to(repo_root)),
        "audited_manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "matched_records": len(matched),
        "matched_bytes": sum(r["bytes"] for r in matched),
        "by_kind": dict(by_kind),
        "by_language": dict(by_lang),
        "by_rule": dict(by_rule),
        "sample_seed": seed,
        "stratified_samples": samples,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_r = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_r.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_r.replace(report_path)
    return report


def classify_p5_bytes(
    source_id: str,
    tcp_id: str,
    raw: bytes,
    local_rel_path: str,
    source_url: str,
    rights_statement: str,
    evidence_urls: list[str],
    repo_commit: str = "",
    max_bytes: int = 30_000_000,
) -> dict | None:
    """Apply high-precision deterministic literary rules to raw TEI P5 XML bytes."""
    size = len(raw)
    if size <= 0 or size > max_bytes:
        return None
    head_bytes = raw[:20000]
    if RE_DTD.search(head_bytes):
        return None

    head = head_bytes.decode("utf-8", "ignore")
    body_peek = raw[:160000].decode("utf-8", "ignore")
    body_low = body_peek.lower()

    header_end = head.lower().find("</teiheader>")
    header_text = head[: header_end + 12] if header_end != -1 else head
    titles = [clean_xml_text(m) for m in RE_TITLE.findall(header_text)]
    title = next((t for t in titles if t), tcp_id)
    authors = [clean_xml_text(m) for m in RE_AUTHOR.findall(header_text)]
    author = " / ".join(dict.fromkeys(a for a in authors if a))
    terms = [clean_xml_text(m) for m in RE_TERM.findall(header_text)]
    terms = [t for t in terms if t]
    terms_joined = " || ".join(terms)
    langs = RE_LANG.findall(header_text)
    language = langs[0].lower() if langs else "eng"
    avail_m = RE_LICENCE.search(header_text)
    availability = clean_xml_text(avail_m.group(1)) if avail_m else ""

    if EXCLUDE_TITLE_RE.search(title):
        return None

    sp_count = body_low.count("<sp>") + body_low.count("<sp ")
    stage_count = body_low.count("<stage>") + body_low.count("<stage ")
    has_cast = bool(RE_CAST.search(body_peek))
    has_acts = len(RE_ACT.findall(body_peek)) >= 2 and sp_count >= 10
    is_drama_term = bool(DRAMA_TERM_RE.search(terms_joined)) and not bool(EXCLUDE_TERM_RE.search(terms_joined))
    is_drama_title = bool(DRAMA_TITLE_RE.search(title))

    matched_rules: list[str] = []
    worker_category: str | None = None

    if (
        has_acts
        or (has_cast and sp_count >= 10 and (stage_count >= 5 or is_drama_term or is_drama_title))
        or ((is_drama_term or is_drama_title) and sp_count >= 12 and stage_count >= 3)
    ):
        if EXCLUDE_TERM_RE.search(terms_joined) and not has_acts:
            return None
        worker_category = "stage_play"
        if has_cast:
            matched_rules.append("tei_castlist_or_play_div")
        if has_acts:
            matched_rules.append("tei_multi_act_with_sp")
        if is_drama_term:
            matched_rules.append("controlled_drama_subject_term")
        if is_drama_title:
            matched_rules.append("explicit_drama_title_genre")
    else:
        is_fic_term = bool(FICTION_TERM_RE.search(terms_joined)) and not bool(EXCLUDE_TERM_RE.search(terms_joined))
        is_fic_title = bool(NOVEL_TITLE_RE.search(title)) and not bool(EXCLUDE_TERM_RE.search(terms_joined))
        if is_fic_term or is_fic_title:
            l_cnt = body_low.count("<l>") + body_low.count("<l ")
            p_cnt = body_low.count("<p>") + body_low.count("<p ")
            if l_cnt > p_cnt * 3 and l_cnt > 40:
                return None
            if p_cnt < 3:
                return None
            worker_category = "prose_fiction"
            if is_fic_term:
                matched_rules.append("controlled_fiction_subject_term")
            if is_fic_title:
                matched_rules.append("explicit_fiction_title_genre")

    if not worker_category:
        return None

    return {
        "source_id": source_id,
        "tcp_id": tcp_id,
        "id": f"{source_id}:{tcp_id}",
        "title": title,
        "author": author,
        "language": language,
        "category": worker_category,
        "worker_category": worker_category,
        "local_path": local_rel_path,
        "source_url": source_url,
        "repo_commit": repo_commit,
        "bytes": size,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "rule_version": RULE_VERSION,
        "matched_rules": matched_rules,
        "subject_terms": terms,
        "category_basis": f"{RULE_VERSION}: " + ", ".join(matched_rules),
        "rights": rights_statement,
        "item_license": {
            "targets": ["https://creativecommons.org/publicdomain/zero/1.0/"]
            if "cc0" in availability.lower() or "public domain" in availability.lower()
            else [],
            "statements": [availability] if availability else [rights_statement],
            "evidence_urls": evidence_urls,
            "basis": "tcp_tei_header_availability",
        },
        "sp_sample_count": sp_count,
        "release_ready": False,
    }


def build_ecco_evans_p5_literary_manifest(
    repo_root: Path = ROOT,
    out_path: Path = ROOT / "dataset_sources/work/corpus/manifests/tcp-ecco-evans-p5-literary-audited.jsonl",
    report_path: Path = ROOT / "dataset_sources/reports/tcp-ecco-evans-p5-literary-audit-2026-12-03.json",
    sample_per_kind: int = 20,
    seed: int = 20261203,
) -> dict:
    """Extract and audit only released TEI P5 literary works from local ECCO/Evans ZIP archives."""
    corpus = repo_root / "dataset_sources/work/corpus"
    p4_manifest = corpus / "manifests/tcp-selected-p4.jsonl"
    released_ids: set[tuple[str, str]] = set()
    with p4_manifest.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "released":
                    released_ids.add((r["source_id"], r["tcp_id"]))

    matched: list[dict] = []
    scanned = Counter()

    # 1. ECCO P5 released
    ecco_zip_path = corpus / "raw/tcp/ecco_all.zip"
    ecco_out_dir = corpus / "curated/tcp/ecco_p5"
    ecco_out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ecco_zip_path) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("p5/ecco_p5_released.zip"))) as inner:
            for member in sorted(inner.namelist()):
                if not member.endswith(".xml"):
                    continue
                scanned["tcp_ecco"] += 1
                base = Path(member).name
                tcp_id = re.sub(r"\.p5\.xml$", "", base, flags=re.I)
                if ("tcp_ecco", tcp_id) not in released_ids:
                    continue
                raw = inner.read(member)
                rel = f"dataset_sources/work/corpus/curated/tcp/ecco_p5/{base}"
                rec = classify_p5_bytes(
                    "tcp_ecco",
                    tcp_id,
                    raw,
                    rel,
                    f"https://github.com/Text-Creation-Partnership/ECCO-TCP",
                    "TCP released transcription (CC0 / unrestricted reuse; commercial page images excluded)",
                    ["https://www.textpartnership.net/pages/faq.html", "https://github.com/Text-Creation-Partnership/ECCO-TCP"],
                )
                if rec:
                    dest = repo_root / rel
                    if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest() != rec["file_sha256"]:
                        dest.write_bytes(raw)
                    rec["archive_member"] = f"ecco_all.zip::p5/ecco_p5_released.zip::{member}"
                    matched.append(rec)

    # 2. Evans P5 released (only IDs confirmed released in tcp-selected-p4.jsonl)
    evans_zip_path = corpus / "raw/tcp/evans.zip"
    evans_out_dir = corpus / "curated/tcp/evans_p5"
    evans_out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(evans_zip_path) as outer:
        for zname in sorted(n for n in outer.namelist() if n.startswith("P5_XML_OXF/") and n.endswith(".zip")):
            with zipfile.ZipFile(io.BytesIO(outer.read(zname))) as inner:
                for member in sorted(inner.namelist()):
                    if not member.endswith(".xml"):
                        continue
                    scanned["tcp_evans"] += 1
                    base = Path(member).name
                    tcp_id = re.sub(r"\.p5\.xml$|\.xml$", "", base, flags=re.I)
                    if ("tcp_evans", tcp_id) not in released_ids:
                        continue
                    raw = inner.read(member)
                    rel = f"dataset_sources/work/corpus/curated/tcp/evans_p5/{base}"
                    rec = classify_p5_bytes(
                        "tcp_evans",
                        tcp_id,
                        raw,
                        rel,
                        f"https://github.com/Text-Creation-Partnership/Evans-TCP",
                        "TCP released transcription (CC0 / unrestricted reuse; commercial page images excluded)",
                        ["https://www.textpartnership.net/pages/faq.html", "https://github.com/Text-Creation-Partnership/Evans-TCP"],
                    )
                    if rec:
                        dest = repo_root / rel
                        if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest() != rec["file_sha256"]:
                            dest.write_bytes(raw)
                        rec["archive_member"] = f"evans.zip::{zname}::{member}"
                        matched.append(rec)

    matched.sort(key=lambda r: (r["source_id"], r["tcp_id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in matched).encode("utf-8")
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(out_path)

    by_src_kind = Counter(f"{r['source_id']}:{r['worker_category']}" for r in matched)
    rng = random.Random(seed)
    samples = {}
    for key in sorted(by_src_kind):
        src, knd = key.split(":")
        pool_items = [r for r in matched if r["source_id"] == src and r["worker_category"] == knd]
        samples[key] = [
            {
                "id": r["id"],
                "title": r["title"],
                "author": r["author"],
                "bytes": r["bytes"],
                "matched_rules": r["matched_rules"],
                "subject_terms": r["subject_terms"][:4],
            }
            for r in rng.sample(pool_items, min(sample_per_kind, len(pool_items)))
        ]

    report = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rule_version": RULE_VERSION,
        "scanned_p5_members": dict(scanned),
        "audited_manifest": str(out_path.relative_to(repo_root)),
        "audited_manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "matched_records": len(matched),
        "matched_bytes": sum(r["bytes"] for r in matched),
        "by_source_and_kind": dict(by_src_kind),
        "sample_seed": seed,
        "stratified_samples": samples,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_r = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_r.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_r.replace(report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--sample", type=int, default=30)
    parser.add_argument("--ecco-evans", action="store_true", help="Audit released P5 XMLs from local ECCO/Evans ZIPs")
    args = parser.parse_args()
    if args.ecco_evans:
        report = build_ecco_evans_p5_literary_manifest(repo_root=args.root.resolve(), sample_per_kind=args.sample)
    else:
        report = build_eebo_literary_manifest(
            repo_root=args.root.resolve(),
            manifest_in=args.root.resolve() / "dataset_sources/work/corpus/manifests/tcp-eebo-github-p5.jsonl",
            out_path=args.out.resolve(),
            report_path=args.report.resolve(),
            sample_per_kind=args.sample,
        )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "stratified_samples"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
