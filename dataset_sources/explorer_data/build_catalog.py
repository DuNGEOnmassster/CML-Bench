"""Build a searchable local catalog from audited acquisition manifests.

The catalog distinguishes provider editions, normalized-body identity, and merely
bibliographic candidate links. A missing segment count is unknown, never zero.
No source text is generated, translated, or rewritten. Excerpts are read lazily.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import unicodedata
import xml.etree.ElementTree as ET

SCHEMA_VERSION = "1.0"
HARVARD_FILE_MANIFEST = "harvard-dataverse-gdyfag-v1.1-metadata.jsonl"
LITERARY_EDITION_MANIFESTS = {
    "harvard_dataverse_gdyfag": (HARVARD_FILE_MANIFEST,),
    "textcourt": ("textcourt-drama.jsonl",),
    "wikimedia_facsimile": ("wikimedia-facsimile-selected-fiction.jsonl",),
    "kanripo": ("kanripo-fiction.jsonl", "kanripo-literary-reviewed-fiction.jsonl",
                "kanripo-miscellany-reviewed-fiction.jsonl"),
    "shiqu": ("shiqu-fiction.jsonl",),
    "openguji": ("openguji-fiction.jsonl", "openguji-bibliography-fiction.jsonl",
                 "openguji-edition-reviewed-fiction.jsonl", "openguji-dataverse-final-fiction.jsonl"),
    "zh_wikisource_editions": ("zh-wikisource-drama-fiction.jsonl",),
    "scp_cn_fiction": ("scp-cn-simplified-fiction.jsonl",),
}
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
LANGUAGE_CODES = {"eng": "en", "deu": "de", "ger": "de", "fra": "fr", "fre": "fr", "spa": "es", "ita": "it", "por": "pt", "lat": "la", "latin": "la", "swe": "sv", "nld": "nl", "jpn": "ja", "zho": "zh", "rus": "ru", "ell": "el", "hun": "hu", "srp": "sr", "slv": "sl", "nor": "no", "ron": "ro"}
_STATS_CACHE = {}


def local_tag(node):
    return node.tag.rsplit("}", 1)[-1].lower()


def normalized(value):
    return " ".join(value.split())


def jsonl(path):
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def fingerprint(title, author, language):
    """Candidate linkage only; never a canonical-work assertion."""
    def clean(value):
        value = unicodedata.normalize("NFKC", value).casefold()
        return " ".join(re.findall(r"\w+", value))
    if not title or not author:
        return None
    return hashlib.sha256("|".join(map(clean, [title, author, language])).encode()).hexdigest()


def category(value):
    value = (value or "").lower()
    ndc = re.search(r"ndc\s+([0-9]{3})", value)
    if ndc and 910 <= int(ndc[1]) <= 999:
        if ndc[1].endswith("2"):
            return "stage_play"
        if ndc[1].endswith("3"):
            return "prose_fiction"
    if any(k in value for k in ("stage_play", "drama", "戏剧", "theater")):
        return "stage_play"
    if "screenplay" in value:
        return "screenplay"
    if any(k in value for k in ("novel", "roman", "ndc 913", "ndc 983")):
        return "novel"
    if any(k in value for k in ("fiction", "prose", "novelle", "erzähl", "erzaehlungen")) or value in {"prosa", "fabel", "sagen_maerchen"}:
        return "prose_fiction"
    if any(k in value for k in ("poe", "gedicht", "lyrik")):
        return "poetry"
    return "other_or_unclassified"


def explicit_item_license(path):
    """Retain edition-header evidence; a repository default is not item clearance."""
    try:
        for _, node in ET.iterparse(path, events=("end",)):
            if local_tag(node) == "teiheader":
                licenses = [e for e in node.iter() if local_tag(e) in {"licence", "license"}]
                targets = [e.get("target", "") for e in licenses]
                return {"targets": targets, "statements": [normalized("".join(e.itertext())) for e in licenses],
                        "basis": "edition_tei_header"}
    except (OSError, ET.ParseError):
        pass
    return {"targets": [], "statements": [], "basis": "no_explicit_edition_license"}


def textgrid_worker_category(hint):
    """Provider genre scope for research admission; speech markup alone is insufficient."""
    if hint in {"Roman", "Romane", "Briefroman", "Autobiographischer Roman", "Romane und Erzählungen", "Autobiographische Roman-Trilogie"}:
        return "novel"
    if hint in {"Drama", "Dramen", "Komödie", "Komödien", "Tragödie", "Tragödien", "Schauspiel", "Kunstdrama", "Lyrisches Drama", "Dramatische Dichtung", "Puppenspiel"}:
        return "stage_play"
    if hint in {"Sagen", "Märchen und Sagen", "Märchen", "Erzählungen", "Fabeln", "Fabeln und Erzählungen", "Bildergeschichten", "Erzählprosa", "Einzelne Erzählungen", "Märchensammlung", "Erzählung", "Erzählungen und Skizzen", "Erzählungen und Märchen", "Märchen-Sammlung", "Legenden", "Märchen und Spukgeschichten", "Jugenderzählungen", "Novellen", "Novellensammlung", "Novellenzyklus", "Erzählsammlung"}:
        return "prose_fiction"
    return None


def literary_worker_category(source_id, row):
    if source_id == "dta_nschatz":
        return "prose_fiction"
    if source_id == "dta_dibilit":
        genre = row.get("category")
        return category(genre) if genre in {"drama", "erzaehlungen", "roman", "fabel", "sagen_maerchen"} else None
    if source_id == "perseus":
        # A speech in a history or a philosophical dialogue does not establish a play.
        dramatists = {"tlg0006", "tlg0011", "tlg0019", "tlg0085", "phi0119", "phi0134", "phi1017"}
        author_id = row.get("work_key", "").split("/")[0]
        return "stage_play" if row.get("stage_play_candidate") and author_id in dramatists else None
    return None


def xml_header(path):
    """Read metadata without materializing a large transcription body."""
    try:
        for _, node in ET.iterparse(path, events=("end",)):
            if local_tag(node) in {"teiheader", "header"}:
                title_stmt = next((e for e in node.iter() if local_tag(e) == "titlestmt"), node)
                titles = [normalized("".join(e.itertext())) for e in title_stmt if local_tag(e) == "title"]
                authors = [normalized("".join(e.itertext())) for e in title_stmt if local_tag(e) == "author"]
                languages = [e.get("ident") or normalized("".join(e.itertext())) for e in node.iter() if local_tag(e) == "language"]
                return {"title": next(iter(titles), ""), "author": " / ".join(authors), "language": next(iter(languages), "und")}
    except (OSError, ET.ParseError):
        pass
    return {}


def make_record(source_id, key, **kwargs):
    record = {"id": source_id + ":" + str(key), "source_id": source_id,
              "title": str(key), "author": "", "language": "und",
              "category": "other_or_unclassified", "unit": "provider edition",
              "quality_tier": "structured", "rights_status": "review_required",
              "rights": "", "source_url": "", "local_path": "", "bytes": None,
              "normalized_body_sha256": None, "valid_segment_count": None,
              "segment_count_status": "not_processed", "metadata_basis": "audited_manifest"}
    record.update(kwargs)
    raw_language = (record.get("language") or "und").replace("_", "-").lower()
    record["language_raw"] = raw_language
    record["languages"] = [LANGUAGE_CODES.get(lang.strip().split("-")[0], lang.strip().split("-")[0]) for lang in raw_language.split(";") if lang.strip()]
    record["language"] = next(iter(record["languages"]), "und")
    record["bibliographic_candidate_key"] = fingerprint(record["title"], record["author"], record["language"])
    return record


def reviewed_edition(record, exclusions):
    decision = exclusions.get(record["id"])
    if decision:
        if record["file_sha256"] != decision["expected_file_sha256"]:
            raise ValueError("Reviewed edition's source hash changed: " + record["id"])
        record.update(category=decision["category"], worker_category=None, catalog_only=True,
                      quality_notice=decision["reason"], category_basis="individual edition review",
                      valid_segment_count=0, segment_count_status="excluded_after_edition_review")
    return record


def edition_manifest_path(repo_root, filename):
    catalog = repo_root / "dataset_sources"
    return catalog / filename if filename == HARVARD_FILE_MANIFEST else catalog / "work/corpus/manifests" / filename


def iter_records(repo_root):
    corpus = repo_root / "dataset_sources/work/corpus"
    manifests = corpus / "manifests"
    exclusions = read_json(repo_root / "dataset_sources/openguji-exclusions.json", {})
    exclusions.update(read_json(repo_root / "dataset_sources/gutenberg-exclusions.json", {}))
    for filenames in LITERARY_EDITION_MANIFESTS.values():
        for filename in filenames:
            for record in jsonl(edition_manifest_path(repo_root, filename)):
                yield reviewed_edition(record, exclusions)
    for record in jsonl(manifests / "gutenberg-zh-supplement.jsonl"):
        yield reviewed_edition(record, exclusions)
    for r in jsonl(repo_root / "dataset_sources/wikisource-reviewed-metadata.jsonl"):
        key = r.pop("key")
        yield make_record("wikisource", key, **r)
    for r in jsonl(manifests / "wikisource-works.jsonl"):
        yield make_record("wikisource", r["record_id"].split(":", 1)[1],
                          title=r["title"], author=r["author"], language=r["language"],
                          category=r["kind"], worker_category=r["kind"], local_path=r["local_path"],
                          source_url=r["source_url"], file_sha256=r["sha256"], bytes=r["bytes"],
                          snapshot_path=r["snapshot_path"], snapshot_sha256=r["snapshot_sha256"],
                          work_key=r["work_key"], edition=r["edition"],
                          rights=r["rights_status"], quality_tier="revision_pinned_proofread",
                          category_basis="explicit item audit; complete proofread scan transclusion")
    for r in jsonl(manifests / "gutenberg-selected.jsonl"):
        record = make_record("gutenberg", r["gutenberg_id"], title=r["title"], author=" / ".join(r.get("creators", [])),
                          language=r.get("language", "und"), category=category(r.get("kind")),
                          local_path=str(corpus.relative_to(repo_root) / r["selected_path"]),
                          source_url=r.get("source_url", ""), bytes=r.get("bytes"),
                          file_sha256=r.get("sha256"), quality_tier="proofread",
                          rights="Project Gutenberg US public domain; item/jurisdiction review required")
        yield reviewed_edition(record, exclusions)
    textgrid_units = {r["key"]: r for r in jsonl(manifests / "textgrid-work-units.jsonl")}
    textgrid_manifest_sha = (hashlib.sha256((manifests / "textgrid-v2-works.jsonl").read_bytes()).hexdigest()
                             if textgrid_units else None)
    for r in jsonl(manifests / "textgrid-v2-works.jsonl"):
        worker_kind = textgrid_worker_category(r.get("category_hint"))
        display_kind = worker_kind or category(r.get("category_hint"))
        key = r["source_member"] + ":" + r["xml_id"]
        unit = textgrid_units.get(key)
        if unit and (unit["source_manifest_sha256"] != textgrid_manifest_sha
                     or unit["source_member_sha256"] != r["source_member_sha256"]
                     or unit["normalized_body_sha256"] != r["normalized_body_sha256"]
                     or unit["xml_id"] != r["xml_id"] or unit["kind"] != worker_kind
                     or unit["record_id"] != "textgrid:" + key or unit["release_ready"] is not False):
            raise ValueError("textgrid_unit_derivation_mismatch:" + key)
        yield make_record("textgrid", r["source_member"] + ":" + r["xml_id"], title=r["title"], author=r.get("author", ""),
                          language="de", category=display_kind,
                          local_path=(unit["local_path"] if unit else str(corpus.relative_to(repo_root) / "curated/textgrid/author_xml" / Path(r["source_member"]).name)),
                          source_url=unit["source_url"] if unit else "https://textgridrep.org/", xml_id=r["xml_id"], unit="provider-marked TEI work unit",
                          file_sha256=unit["sha256"] if unit else r.get("source_member_sha256"), source_member=r.get("source_member"),
                          derivation=unit,
                          source_variant=r.get("source_variant"),
                          worker_category=worker_kind,
                          normalized_body_sha256=r.get("normalized_body_sha256"),
                          body_characters=r.get("body_non_whitespace_chars"), rights=r.get("annotation_license", ""),
                          category_basis="provider category and heuristic; not manually reviewed")
    for r in jsonl(manifests / "soranoha-selected-tei.jsonl"):
        yield make_record("soranoha", r["slug"], title=r["title"], language="ja", category=category(r.get("ndc")),
                          local_path=r["local_path"], source_url=r.get("card_url", ""), bytes=r.get("bytes"),
                          file_sha256=r.get("sha256"), body_characters=r.get("body_character_count"),
                          provider_content_sha256=r.get("source_content_hash"), body_hash_basis="provider source-content hash; not cross-source comparable",
                          rights=r.get("rights", ""), category_basis="NDC bibliography; not manually reviewed")
    for source_id, filename, raw_dir in [("dta_dibilit", "dta-dibilit-texts.jsonl", "dta/dibilit"),
                                         ("dta_nschatz", "dta-nschatz-texts.jsonl", "dta/nschatz_deu"),
                                         ("perseus", "perseus-canonical-editions.jsonl", "perseus")]:
        for r in jsonl(manifests / filename):
            path = Path(r["path"])
            if source_id == "perseus":
                path = Path(r.get("repository", "").split("/")[-1]) / path
            local = corpus / "raw" / raw_dir / path
            repository = r.get("repository") or {"dta_dibilit": "deutschestextarchiv/DiBiLit-Korpus", "dta_nschatz": "deutschestextarchiv/nschatz_deu"}.get(source_id)
            yield make_record(source_id, str(path), title=r.get("title", path.stem), author=r.get("author", ""),
                              language=r.get("language_hint") or ("de" if source_id.startswith("dta") else "und"),
                              category="stage_play" if r.get("stage_play_candidate") else category(r.get("category") or r.get("kind")),
                              local_path=str(corpus.relative_to(repo_root) / "raw" / raw_dir / path),
                              source_url=("https://github.com/" + repository + "/blob/" + r["repo_commit"] + "/" + r["path"]) if repository else "https://www.deutschestextarchiv.de/",
                              file_sha256=r.get("sha256"), repo_commit=r.get("repo_commit"),
                              quality_tier="corrected_ocr_tei" if source_id == "dta_nschatz" else "structured",
                              category_basis="provider genre directory" if source_id == "dta_dibilit" else "provider novella collection" if source_id == "dta_nschatz" else "explicit TEI speech markup; candidate only",
                              worker_category=literary_worker_category(source_id, r),
                              item_license=explicit_item_license(local) if source_id == "perseus" and r.get("stage_play_candidate") else None,
                              bytes=r.get("bytes"), normalized_body_sha256=r.get("normalized_body_sha256"),
                              body_characters=r.get("body_non_whitespace_chars"), rights=r.get("license", r.get("repository_default_license", "")))
    tcp_eebo_audited = {a["tcp_id"]: a for a in jsonl(manifests / "tcp-eebo-literary-audited.jsonl")}
    for r in jsonl(manifests / "tcp-eebo-github-p5.jsonl"):
        audited = tcp_eebo_audited.get(r["tcp_id"])
        if audited:
            if audited.get("file_sha256") != r.get("sha256"):
                raise ValueError("tcp_eebo_audited_hash_mismatch:" + r["tcp_id"])
            yield make_record("tcp_eebo", r["tcp_id"], title=audited["title"], author=audited.get("author", ""),
                              language=audited.get("language", "en"), category=audited["category"],
                              worker_category=audited["worker_category"], local_path=r["path"],
                              source_url=audited.get("source_url") or r.get("repository_url", ""),
                              bytes=r.get("bytes"), file_sha256=r.get("sha256"),
                              repo_commit=r.get("commit"),
                              rights=r.get("rights_statement", ""),
                              item_license=audited.get("item_license"),
                              category_basis=audited.get("category_basis", ""),
                              metadata_basis="audited_manifest",
                              quality_tier="manually_keyed_audited_literary")
        else:
            yield make_record("tcp_eebo", r["tcp_id"], title=r["tcp_id"], language="en", local_path=r["path"],
                              source_url=r.get("repository_url", ""), bytes=r.get("bytes"), file_sha256=r.get("sha256"),
                              rights=r.get("rights_statement", ""), metadata_basis="TCP identifier; title extracted on opening",
                              quality_tier="manually_keyed_mixed_genre")
    tcp_p5_audited = {(a["source_id"], a["tcp_id"]): a for a in jsonl(manifests / "tcp-ecco-evans-p5-literary-audited.jsonl")}
    for r in jsonl(manifests / "tcp-selected-p4.jsonl"):
        audited = tcp_p5_audited.get((r["source_id"], r["tcp_id"]))
        if audited and r.get("status") == "released":
            yield make_record(r["source_id"], r["tcp_id"], title=audited["title"], author=audited.get("author", ""),
                              language=audited.get("language", "en"), category=audited["category"],
                              worker_category=audited["worker_category"], local_path=audited["local_path"],
                              bytes=audited["bytes"], file_sha256=audited["file_sha256"],
                              source_url=audited["source_url"],
                              rights=audited["rights"], item_license=audited.get("item_license"),
                              category_basis=audited.get("category_basis", ""),
                              metadata_basis="audited_manifest",
                              quality_tier="manually_keyed_audited_literary")
        else:
            yield make_record(r["source_id"], r["tcp_id"], title=r["tcp_id"], language="en", local_path=r["path"], bytes=r.get("bytes"),
                              file_sha256=r.get("sha256"), source_url="https://textpartnership.net/",
                              rights="TCP released transcription; item header retained", quality_tier="unedited" if r.get("status") == "unedited" else "manually_keyed_mixed_genre",
                              metadata_basis="TCP identifier; title extracted on opening")
    for r in jsonl(manifests / "standardebooks-books.jsonl"):
        if r.get("status") != "complete":
            continue
        meta = r.get("metadata", {})
        base = corpus.relative_to(repo_root) / "raw/standardebooks/books" / r["full_name"].split("/")[-1]
        yield make_record("standardebooks", r["full_name"].split("/")[-1], title=" / ".join(meta.get("title", [])) or r["full_name"],
                          author=" / ".join(meta.get("creator", [])), language=next(iter(meta.get("language", [])), "und"),
                          category=category(" ".join(meta.get("subject", []))), local_path=str(base),
                          source_url=next(iter(meta.get("identifier", [])), r.get("remote_url", "")),
                          rights=" / ".join(meta.get("rights", [])), bytes=r.get("total_bytes"), quality_tier="proofread_curated",
                          body_characters=r.get("spine_body_text_characters"), spine_paths=[f["path"] for f in r.get("files", []) if f["path"].endswith(".xhtml")])
    dracor = read_json(manifests / "dracor-acquisition.json", {})
    for collection in dracor.get("included", []):
        base = repo_root / collection["raw_path"]
        excluded = {r["path"] for r in collection.get("excluded_tei_files", [])}
        for path in sorted((base / "tei").glob("*.xml")):
            if str(path.relative_to(base)) in excluded:
                continue
            meta = xml_header(path)
            yield make_record("dracor", collection["corpus"] + "/" + path.stem, **meta, category="stage_play",
                              local_path=str(path.relative_to(repo_root)), source_url="https://dracor.org/" + collection["corpus"] + "/" + path.stem,
                              bytes=path.stat().st_size, rights=collection["license"], quality_tier="curated_drama")
    eltec = read_json(manifests / "eltec-acquisition.json", {})
    for collection in eltec.get("repositories", []):
        base = repo_root / collection["local_path"]
        for level in ("level0", "level1"):
            for path in sorted((base / level).rglob("*.xml")):
                meta = xml_header(path)
                yield make_record("eltec", collection["repo"].split("/")[-1] + "/" + path.name, **meta, category="novel",
                                  local_path=str(path.relative_to(repo_root)), source_url=collection["url"] + "/blob/" + collection["commit"] + "/" + str(path.relative_to(base)),
                                  bytes=path.stat().st_size, rights=json.dumps(collection["license"], ensure_ascii=False), quality_tier="curated_novel")


def connect(db):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    return con


def segment_stats(db):
    """Reload a worker snapshot only after its size/mtime changes."""
    path = Path(db).parent / "segment-stats.json"
    try:
        signature = (path.stat().st_mtime_ns, path.stat().st_size)
        cached = _STATS_CACHE.get(str(path))
        if cached and cached[0] == signature:
            return cached[1]
        value = read_json(path, {})
        _STATS_CACHE[str(path)] = (signature, value)
        return value
    except (OSError, json.JSONDecodeError):
        return {}


def merge_segment_counts(record, stats):
    records = stats.get("records", {})
    if not isinstance(records, dict):
        return
    keys = (record["id"], record["source_id"] + "/" + record["local_path"], record["local_path"])
    value = next((records[key] for key in keys if key in records), None)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        record["valid_segment_count"] = value
        record["segment_count_status"] = "worker_validated_research"
    elif isinstance(value, dict):
        count = value.get("validated_research_segments", value.get("valid_segment_count"))
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            record["valid_segment_count"] = count
            record["segment_count_status"] = "worker_validated_research"
        if "benchmark_ready_segments" in value:
            record["benchmark_ready_segment_count"] = value["benchmark_ready_segments"]


def read_summary(db):
    summary = read_json(Path(db).parent / "summary.json", {})
    stats = segment_stats(db)
    if stats:
        summary["segment_pipeline"] = {key: value for key, value in stats.items() if key != "records"}
        summary["valid_segments"] = stats.get("validated_research_segments")
        summary["benchmark_ready_segments"] = stats.get("benchmark_ready_segments")
        summary["per_language"] = stats.get("per_language", {})
        summary["language_metric_note"] = stats.get("language_metric_note")
        per_source = stats.get("per_source", {})
        if isinstance(per_source, dict):
            for source in summary.get("sources", []):
                value = per_source.get(source["source_id"])
                if isinstance(value, int):
                    source["valid_segments"] = value
                elif isinstance(value, dict):
                    source["valid_segments"] = value.get("validated_research_segments", value.get("valid_segment_count"))
                    source["benchmark_ready_segments"] = value.get("benchmark_ready_segments")
    return summary


def collect_preview_records(db, source_ids, per_source_limit=40, complete_languages=("zh",)):
    """Build a bounded provider sample while fully retaining priority languages."""
    selected = {}
    for source_id in source_ids:
        for record in query_catalog(db, source=source_id, limit=per_source_limit)["records"]:
            selected.setdefault(record["id"], record)

    complete_language_samples = {}
    for language in complete_languages:
        offset = 0
        included = 0
        total = 0
        while True:
            page = query_catalog(db, language=language, limit=500, offset=offset)
            total = page["total"]
            records = page["records"]
            for record in records:
                selected.setdefault(record["id"], record)
            included += len(records)
            offset += len(records)
            if not records or offset >= total:
                break
        complete_language_samples[language] = {
            "catalog_records": total,
            "included_records": included,
        }
    return list(selected.values()), complete_language_samples


def build_catalog(repo_root, output_dir, *, append_editions=None):
    """Rebuild the catalog, or append audited editions without rewriting existing rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    db = output_dir / "catalog.sqlite"
    con = connect(db)
    con.executescript("""
      CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, source_id TEXT, title TEXT, author TEXT,
      language TEXT, category TEXT, body_hash TEXT, candidate_key TEXT, record_json TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS source_idx ON records(source_id);
      CREATE INDEX IF NOT EXISTS lang_idx ON records(language);
      CREATE INDEX IF NOT EXISTS category_idx ON records(category);
      CREATE INDEX IF NOT EXISTS body_idx ON records(body_hash);
      CREATE INDEX IF NOT EXISTS candidate_idx ON records(candidate_key);
    """)
    con.execute("BEGIN IMMEDIATE")
    if append_editions is None:
        con.execute("DELETE FROM records")
    rows = []
    for record in iter_records(repo_root) if append_editions is None else append_editions:
        if append_editions is not None:
            prior = con.execute("SELECT record_json FROM records WHERE id=?", (record["id"],)).fetchone()
            if prior:
                old = json.loads(prior[0])
                if old == record:
                    continue
                promotion = (old["source_id"] == record["source_id"] == "textcourt" and old.get("catalog_only")
                             and not record.get("catalog_only") and old["file_sha256"] == record["file_sha256"])
                if not promotion:
                    source = old["source_id"]
                    exclusions = (read_json(repo_root / "dataset_sources" / f"{source}-exclusions.json", {})
                                  if source in {"gutenberg", "openguji"} else {})
                    if record["id"] not in exclusions or reviewed_edition(dict(old), exclusions) != record:
                        raise ValueError("Catalog edition changed: " + record["id"])
                con.execute("DELETE FROM records WHERE id=?", (record["id"],))
        # Soranoha source-content hash has a different normalization contract.
        body_hash = record.get("normalized_body_sha256") if record.get("source_id") != "soranoha" else None
        rows.append((record["id"], record["source_id"], record["title"], record["author"], record["language"], record["category"], body_hash, record["bibliographic_candidate_key"], json.dumps(record, ensure_ascii=False)))
        if len(rows) == 1000:
            con.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?)", rows)
            rows.clear()
    con.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    status = read_json(repo_root / "dataset_sources/work/corpus/manifests/local-corpus-status.json", {})
    counts = {row[0]: row[1] for row in con.execute("SELECT source_id,count(*) FROM records GROUP BY source_id")}
    sources = []
    for source in status.get("sources", []):
        source = dict(source)
        source["catalog_records"] = counts.get(source["source_id"], 0)
        if source["source_id"] == "tcp_ecco_evans":
            source["catalog_records"] = counts.get("tcp_ecco", 0) + counts.get("tcp_evans", 0)
        source["valid_segments"] = None
        sources.append(source)
    # Batch intakes can add a provider after the original disk-inventory report.
    source_labels = {"harvard_dataverse_gdyfag": "Harvard Dataverse · 中文文学候选来源文件", "wikimedia_facsimile": "公共领域古籍影印 · 逐页录文", "textcourt": "牛津 TEXTCOURT · 中国宫廷戏剧", "kanripo": "漢籍リポジトリ · Kanseki Repository", "shiqu": "石渠 · Shiqu",
                     "openguji": "開源古籍 · OpenGuji"}
    for source_id, label in source_labels.items():
        if source_id in counts and all(row["source_id"] != source_id for row in sources):
            sources.append({"source_id": source_id, "label": label, "status": "complete",
                            "unit": "source file" if source_id == "harvard_dataverse_gdyfag" else "provider edition",
                            "catalog_records": counts[source_id], "validated_units": counts[source_id],
                            "valid_segments": 0 if source_id == "harvard_dataverse_gdyfag" else None,
                            "tier": "structured", "note": ("按固定文件 DOI 登记的候选书目。公开正文与研究片段均为零。"
                            if source_id == "harvard_dataverse_gdyfag" else "逐版本固定来源与授权，片段由 worker 独立计数。")})
    summary = {"schema_version": SCHEMA_VERSION, "generated_at": datetime.now(timezone.utc).isoformat(),
               "catalog_records": con.execute("SELECT count(*) FROM records").fetchone()[0],
               "source_count": len(sources), "sources": sources,
               "catalog_sources": [{"id": key, "count": value} for key, value in counts.items()],
               "languages": [{"id": row[0], "count": row[1]} for row in con.execute("SELECT language,count(*) FROM records GROUP BY language ORDER BY count(*) DESC")],
               "categories": [{"id": row[0], "count": row[1]} for row in con.execute("SELECT category,count(*) FROM records GROUP BY category ORDER BY count(*) DESC")],
               "exact_body_groups": con.execute("SELECT count(DISTINCT body_hash) FROM records WHERE body_hash IS NOT NULL").fetchone()[0],
               "exact_cross_source_groups": con.execute("SELECT count(*) FROM (SELECT body_hash FROM records WHERE body_hash IS NOT NULL GROUP BY body_hash HAVING count(DISTINCT source_id)>1)").fetchone()[0],
               "valid_segments": None, "target_valid_segments": 10000000,
               "metric_notes": {"catalog_records": "Provider editions/marked units; not canonical intellectual works. OCR records are aggregate-only until indexed.",
                                "independent_source_count": "Distinct source providers sharing an exactly normalized body. At least one source per record; unknown linkage remains unresolved.",
                                "candidate_source_count": "Title/author/language matching is a candidate link, not confirmed work identity.",
                                "valid_segments": "Only finalized, quality-passed, deduplicated worker output counts; null means unprocessed.",
                                "emotions": "Language-aware lexicon suggestions for reading; not gold emotion annotations."}}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    con.close()
    preview_records, complete_language_samples = collect_preview_records(db, counts)
    preview = {"total": summary["catalog_records"], "offset": 0, "sample_count": len(preview_records),
               "sampling": "up to 40 provider records per indexed source, plus all indexed zh provider records; full counts remain in summary",
               "complete_language_samples": complete_language_samples, "records": preview_records}
    (output_dir / "preview.json").write_text(json.dumps(preview, ensure_ascii=False), encoding="utf-8")
    return summary


def query_catalog(db, q="", source="", language="", category="", limit=40, offset=0):
    con = connect(db)
    filters, params = [], []
    for key, value in [("source_id", source), ("language", language), ("category", category)]:
        if value:
            if key == "source_id" and value == "tcp_ecco_evans":
                filters.append("source_id IN ('tcp_ecco','tcp_evans')")
                continue
            filters.append(key + "=?")
            params.append(value)
    if q:
        filters.append("(title LIKE ? ESCAPE '\\' OR author LIKE ? ESCAPE '\\' OR id LIKE ? ESCAPE '\\')")
        term = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        params.extend([term] * 3)
    where = " WHERE " + " AND ".join(filters) if filters else ""
    total = con.execute("SELECT count(*) FROM records" + where, params).fetchone()[0]
    rows = con.execute("SELECT record_json FROM records" + where + " ORDER BY CASE source_id WHEN 'dracor' THEN 0 WHEN 'eltec' THEN 1 WHEN 'gutenberg' THEN 2 ELSE 3 END, id LIMIT ? OFFSET ?", params + [min(max(int(limit), 1), 500), max(int(offset), 0)])
    records = [json.loads(row[0]) for row in rows]
    stats = segment_stats(db)
    for record in records:
        enrich_links(con, record)
        merge_segment_counts(record, stats)
    con.close()
    return {"total": total, "offset": max(int(offset), 0), "records": records}


def enrich_links(con, record):
    row = con.execute("SELECT body_hash,candidate_key FROM records WHERE id=?", (record["id"],)).fetchone()
    exact = con.execute("SELECT DISTINCT source_id FROM records WHERE body_hash=?", (row[0],)).fetchall() if row[0] else []
    candidates = con.execute("SELECT DISTINCT source_id FROM records WHERE candidate_key=?", (row[1],)).fetchall() if row[1] else []
    record["independent_sources"] = sorted({r[0] for r in exact} | {record["source_id"]})
    record["independent_source_count"] = len(record["independent_sources"])
    record["candidate_sources"] = sorted({r[0] for r in candidates} | {record["source_id"]})
    record["candidate_source_count"] = len(record["candidate_sources"])
    record["work_identity_status"] = "exact_body_link" if len(record["independent_sources"]) > 1 else "provider_edition_only"


def read_body(record, repo_root):
    if record.get("catalog_only"):
        return ""
    path = (repo_root / record["local_path"]).resolve()
    if not path.is_relative_to(repo_root.resolve()):
        raise ValueError("catalog path outside repository")
    if record.get("source_id") == "wikimedia_facsimile":
        from dataset_sources.wikimedia_facsimile import verify
        return " ".join(page["text"] for page in verify(record, repo_root=repo_root)["pages"])
    if record.get("source_id") == "textcourt":
        from dataset_sources.textcourt import source_blocks
        return " ".join(b["text"] for b in source_blocks(path.read_bytes(), record))
    if path.is_dir():
        bodies = []
        # OPF spine, not a lexical chapter filename sort, defines reading order.
        opf = path / "src/epub/content.opf"
        root = ET.parse(opf).getroot()
        manifest = {e.get("id"): e.get("href") for e in root.iter() if local_tag(e) == "item"}
        for item in root.iter():
            if local_tag(item) != "itemref":
                continue
            href = manifest.get(item.get("idref"), "")
            chapter = (opf.parent / href).resolve()
            if not chapter.is_relative_to(path):
                raise ValueError("spine path outside edition")
            subroot = ET.parse(chapter).getroot()
            body = next((e for e in subroot.iter() if local_tag(e) == "body"), None)
            if body is not None:
                bodies.append(normalized(" ".join(body.itertext())))
        return "\n\n".join(bodies)
    if path.suffix == ".txt":
        if record.get("source_id") == "gutenberg":
            from dataset_sources.gutenberg_boundaries import decisions
            if record["id"] in decisions():
                from dataset_sources.worker import body_blocks
                blocks = body_blocks(path.read_bytes(), {"record_id": record["id"], "format": "gutenberg_text"})
                return " ".join(block["text"] for block in blocks)
        value = path.read_text(encoding="utf-8-sig")
        start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", value, re.I)
        end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", value, re.I)
        return value[start.end() if start else 0:end.start() if end else len(value)]
    root = ET.parse(path).getroot()
    selected = root
    if record.get("xml_id"):
        selected = next((e for e in root.iter() if e.get(XML_ID) == record["xml_id"]), None)
        if selected is None:
            raise ValueError("provider-marked XML unit missing")
    body = next((e for e in selected.iter() if local_tag(e) == "body"), None)
    if body is None:
        raise ValueError("body missing")
    return normalized(" ".join(body.itertext()))


LEXICONS = {
    "en": {"joy": "happy happiness joy joyful delight delighted glad laugh laughter smile smiling", "sadness": "sad sorrow grief tears weep weeping lonely despair mourn misery", "anger": "anger angry rage fury furious hate hatred wrath revenge", "fear": "fear afraid terror terrified dread horror trembling fright", "tenderness": "love beloved dear tender heart affection embrace kiss", "surprise": "surprise surprised wonder astonished amazement sudden"},
    "de": {"joy": "glück freude froh fröhlich lachen lächeln jubel", "sadness": "traurig trauer schmerz tränen weinen kummer verzweiflung", "anger": "zorn wut hass haß rache wütend", "fear": "angst furcht schrecken entsetzen fürchten zittern", "tenderness": "liebe lieb herz zärtlich kuß kuss umarmen", "surprise": "staunen erstaunlich plötzlich verwundert"},
    "ja": {"joy": "嬉しい 喜び 笑う 幸福 楽しい", "sadness": "悲しい 悲しみ 涙 泣く 寂しい 絶望", "anger": "怒り 怒る 憎い 憤怒", "fear": "恐怖 怖い 恐ろしい 不安 震え", "tenderness": "愛する 愛情 優しい 恋 抱き", "surprise": "驚き 驚いた 突然"},
    "zh": {"joy": "快乐 快樂 喜悦 喜悅 欢喜 歡喜 高兴 高興 笑 幸福", "sadness": "悲伤 悲傷 悲哀 哀伤 哀傷 眼泪 眼淚 哭 寂寞 绝望 絕望", "anger": "愤怒 憤怒 怒气 怒氣 生气 生氣 仇恨 憎恨 报仇 報仇", "fear": "恐惧 恐懼 害怕 惊恐 驚恐 恐怖 不安 发抖 發抖", "tenderness": "爱 愛 爱情 愛情 温柔 溫柔 亲爱 親愛 心疼 拥抱 擁抱", "surprise": "惊讶 驚訝 吃惊 吃驚 诧异 詫異 突然 想不到"}}


def emotion_excerpts(body, language, limit=6, chars=700):
    """Return unmodified contiguous slices plus their normalized-body offsets."""
    value = normalized(body)
    lang = language.split("-")[0]
    lexicon = LEXICONS.get(lang)
    if not value:
        return []
    windows = []
    for start in range(0, len(value), chars):
        snippet = value[start:start + chars]
        if len(snippet) < 80 and windows:
            continue
        scores = {}
        if lexicon:
            lower = snippet.casefold()
            substring_matching = lang in {"ja", "zh"}
            tokens = None if substring_matching else Counter(re.findall(r"\b\w+\b", lower))
            for emotion, terms in lexicon.items():
                scores[emotion] = sum(lower.count(term) if substring_matching else tokens[term] for term in terms.split())
        dominant = max(scores, key=scores.get) if scores and max(scores.values()) else "unscored"
        windows.append({"text": snippet, "start": start, "end": start + len(snippet), "emotion": dominant,
                        "score": scores.get(dominant, 0), "scores": scores,
                        "method": "multilingual_lexicon_v1" if lexicon else "reading_sample_no_emotion_model",
                        "annotation_status": "heuristic_reading_suggestion", "offset_basis": "whitespace-normalized source body"})
    selected, used = [], set()
    for emotion in (lexicon or {}):
        ranked = sorted(enumerate(windows), key=lambda pair: pair[1]["scores"].get(emotion, 0), reverse=True)
        for index, window in ranked:
            if index not in used and window["scores"].get(emotion, 0):
                selected.append(window)
                used.add(index)
                break
    for index, window in enumerate(windows):
        if len(selected) >= limit:
            break
        if index not in used:
            selected.append(window)
    return selected[:limit]


def record_detail(db, record_id, repo_root, *, include_body=False):
    con = connect(db)
    row = con.execute("SELECT record_json FROM records WHERE id=?", (record_id,)).fetchone()
    if row is None:
        con.close()
        return None
    record = json.loads(row[0])
    enrich_links(con, record)
    merge_segment_counts(record, segment_stats(db))
    con.close()
    try:
        body = read_body(record, Path(repo_root))
        if record["source_id"].startswith("tcp_"):
            record.update({k: v for k, v in xml_header(Path(repo_root) / record["local_path"]).items() if v})
        record["excerpts"] = emotion_excerpts(body, record["language"])
        display_body = normalized(body)
        record["body_characters_read"] = len(display_body)
        if include_body:
            record["body_text"] = display_body
        record["excerpt_status"] = "ready"
    except (OSError, ValueError, ET.ParseError) as exc:
        record["excerpts"] = []
        record["excerpt_status"] = "unavailable"
        record["excerpt_error"] = str(exc)
    return record


def export_preview_details(db, repo_root, output=None):
    """Freeze the online sample reader while keeping full texts local."""
    preview = read_json(Path(db).parent / "preview.json", {})
    details = {}
    for row in preview.get("records", []):
        details[row["id"]] = record_detail(db, row["id"], repo_root)
    result = {"generated_at": datetime.now(timezone.utc).isoformat(), "sample_count": len(details),
              "records": details, "scope": "Stratified online reading samples; full catalog is available through local API."}
    destination = output or Path(db).parent / "preview-details.json"
    destination.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--with-preview-excerpts", action="store_true")
    args = parser.parse_args()
    output = args.output or args.repo_root / "dataset_sources/work/corpus/explorer"
    summary = build_catalog(args.repo_root, output)
    if args.with_preview_excerpts:
        export_preview_details(output / "catalog.sqlite", args.repo_root)
    print(json.dumps({"catalog_records": summary["catalog_records"], "source_count": summary["source_count"], "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
