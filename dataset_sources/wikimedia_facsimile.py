"""Validate facsimile selections against frozen TEI, Commons rights and original PDF bytes."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("dataset_sources/work/after-textcourt-intake/openguji-verification")
PINS_SHA256 = "4aad05dec28795a7876e596f69d55f1c4f5ece315a54c7e9529f82751dbdffa5"
TEI = "{http://www.tei-c.org/ns/1.0}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
RIGHTS = "public_domain_facsimile_transcription"
LICENSE = "https://creativecommons.org/publicdomain/mark/1.0/"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=12)
def _original_hashes(path, size, mtime_ns, ctime_ns):
    with path.open("rb") as stream:
        sha1, sha256 = hashlib.sha1(), hashlib.sha256()
        while chunk := stream.read(1024 * 1024):
            sha1.update(chunk)
            sha256.update(chunk)
    return sha1.hexdigest(), sha256.hexdigest()


def verify(record, repo_root=ROOT):
    root = Path(repo_root).resolve()
    pins_raw = (root / BASE / "source-pins.json").read_bytes()
    if _sha(pins_raw) != PINS_SHA256:
        raise ValueError("facsimile_review_index_changed")
    identity = record.get("id") or record.get("record_id")
    pins = json.loads(pins_raw).get(identity)
    if not pins or record.get("source_id") != "wikimedia_facsimile":
        raise ValueError("facsimile_unreviewed_edition")
    key = identity.split(":", 1)[1].removesuffix("-selected")
    receipt_path = BASE / "receipts" / (key + ".json")
    tei_path = BASE / "tei" / (key + ".xml")
    if (record.get("snapshot_path") != str(receipt_path)
            or (record.get("local_path") or record.get("text_path")) != str(tei_path)
            or record.get("snapshot_sha256") != pins[0]
            or (record.get("file_sha256") or record.get("sha256")) != pins[1]
            or record.get("rights_status") != RIGHTS):
        raise ValueError("facsimile_frozen_identity_mismatch")
    receipt = (root / receipt_path).read_bytes()
    tei = (root / tei_path).read_bytes()
    if _sha(receipt) != pins[0] or _sha(tei) != pins[1]:
        raise ValueError("facsimile_edition_bytes_changed")
    evidence = json.loads(receipt)
    public = evidence["public"]
    if (evidence["commons_rights"] != {"LicenseShortName": "Public domain",
            "UsageTerms": "Public domain", "Copyrighted": "False"}
            or public["id"] != identity or public["license_url"] != LICENSE
            or public["source_url"] != record.get("source_url")
            or public["title"] != record.get("title")
            or public["attribution"] != record.get("reader_attribution")
            or record.get("reader_license") != LICENSE
            or urlparse(public["source_url"]).hostname != "commons.wikimedia.org"
            or urlparse(public["pdf_url"]).hostname != "upload.wikimedia.org"):
        raise ValueError("facsimile_unverified_rights_or_attribution")
    pdf = (root / evidence["source_pdf_path"]).resolve()
    pdf.relative_to(root)
    stat = pdf.stat()
    if _original_hashes(pdf, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != (
            evidence["source_sha1"], public["pdf_sha256"]):
        raise ValueError("facsimile_original_scan_changed")
    actual = []
    body = ET.fromstring(tei).find(f"{TEI}text/{TEI}body")
    for section in body.findall(f"{TEI}div"):
        label = section.findtext(f"{TEI}head")
        for idx, p in enumerate(section.findall(f"{TEI}p")):
            actual.append((p.get(XML_ID), section.get("n"), label, p.get("corresp"), p.text, idx == 0))
    expected = []
    for page in public["pages"]:
        n = page["page_start"]
        if (n < 1 or page["page_end"] != n or page["url"] != public["pdf_url"] + f"#page={n}"
                or page["folio"] != f"PDF {n}" or not page["text"]):
            raise ValueError("facsimile_page_locator_mismatch")
        expected.append(tuple(page[k] for k in ("locator", "section", "section_title", "url", "text", "break_before")))
    if not expected or expected != actual or len({v[0] for v in actual}) != len(actual):
        raise ValueError("facsimile_transcription_does_not_match_pages")
    return public
