"""Exact TextGrid unit derivation, provenance and worker admission checks."""
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from dataset_sources import worker
from dataset_sources.explorer_data.build_catalog import iter_records
from dataset_sources.textgrid_units import NS, digest, extract_unit, materialize
from dataset_sources.parse import xml_root
from dataset_sources.worker_bootstrap import bootstrap


class TextGridUnitTests(unittest.TestCase):
    def fixture(self, root):
        corpus = root / "dataset_sources/work/corpus"
        manifests = corpus / "manifests"
        manifests.mkdir(parents=True)
        text = "The actor speaks quietly before the curtain falls across the empty stage. " * 30
        body = f"<sp><speaker>ACTOR</speaker><p>{text}</p></sp>"
        unit = (f'<TEI xml:id="play" n="/Literatur/M/Writer/Dramen/Play"><teiHeader n="work:yes">'
                '<fileDesc><titleStmt><title>Play</title></titleStmt><publicationStmt>'
                '<availability><ref target="http://creativecommons.org/licenses/by/3.0/de/"/>'
                '</availability></publicationStmt></fileDesc></teiHeader>'
                f'<text><body>{body}</body></text></TEI>')
        parent = (f'<teiCorpus xmlns="{NS[1:-1]}">{unit}<TEI xml:id="other"><text><body>'
                  '<p>OTHER WORK MUST NOT ENTER</p></body></text></TEI></teiCorpus>').encode()
        entry = {"source_member": "12-publication/author.xml", "xml_id": "play", "title": "Play", "author": "Writer",
                 "collection_path": "/Literatur/M/Writer/Dramen/Play", "category_hint": "Dramen",
                 "source_member_sha256": digest(parent), "normalized_body_sha256": digest(("ACTOR" + text).strip().encode()),
                 "annotation_license": "CC-BY-3.0-DE", "source_variant": "digital-library-literature-text-only-v2"}
        # The source body's normalization joins XML text exactly, matching the upstream audit.
        b = xml_root(parent).find(f"{NS}TEI/{NS}text/{NS}body")
        entry["normalized_body_sha256"] = digest(" ".join("".join(b.itertext()).split()).encode())
        manifest = manifests / "textgrid-v2-works.jsonl"
        manifest.write_text(json.dumps(entry) + "\n")
        archive = corpus / "raw/textgrid/literatur-nur-texte-2.zip"
        archive.parent.mkdir(parents=True)
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr(entry["source_member"], parent)
        (manifests / "textgrid-v2-summary.json").write_text(json.dumps({
            "work_manifest_sha256": digest(manifest.read_bytes()), "source_archive_sha256": digest(archive.read_bytes())}))
        return entry, parent

    def test_end_to_end_preserves_source_and_deduplicates_repeated_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            entry, parent = self.fixture(root)
            key = entry["source_member"] + ":play"
            receipt = materialize(root, [key])[0]
            self.assertEqual(materialize(root, [key]), [receipt])
            raw = (root / receipt["local_path"]).read_bytes()
            self.assertNotIn(b"OTHER WORK", raw)
            with patch.object(worker, "ROOT", root), patch("dataset_sources.worker_bootstrap.ROOT", root):
                records = list(iter_records(root))
                self.assertEqual(len(records), 1)
                c = sqlite3.connect(root / "catalog.sqlite")
                c.execute("CREATE TABLE records(id TEXT,source_id TEXT,record_json TEXT)")
                c.execute("INSERT INTO records VALUES(?,?,?)", (records[0]["id"], "textgrid", json.dumps(records[0])))
                c.commit()
                c.close()
                config = worker.load_config()
                q = root / "queue.jsonl"
                result = bootstrap(root / "catalog.sqlite", q, config)
                self.assertEqual(result["queued"], 1, result)
                row = json.loads(q.read_text())
                self.assertEqual(row["derivation"], receipt)
                self.assertEqual(worker.body_blocks(parent, row), worker.body_blocks(raw, row))
                db = worker.connect(root / "state")
                try:
                    self.assertEqual(worker.enqueue(db, q, config)["inserted"], 1)
                    record = db.execute("SELECT * FROM records").fetchone()
                    self.assertGreater(worker.process_record(db, record, config), 0)
                    before = dict(db.execute("SELECT * FROM counters"))
                    self.assertEqual(worker.enqueue(db, q, config)["inserted"], 0)
                    self.assertEqual(dict(db.execute("SELECT * FROM counters")), before)
                    self.assertEqual(before["benchmark_ready_segments"], 0)
                    self.assertEqual(db.execute("SELECT count(*) FROM segments WHERE chars<500 OR chars>2400").fetchone()[0], 0)
                finally:
                    db.close()

    def test_hash_title_boundaries_and_license_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            entry, parent = self.fixture(Path(directory))
            for field, value, reason in [("normalized_body_sha256", "0" * 64, "body_hash"),
                                         ("title", "Wrong", "title_mismatch"),
                                         ("xml_id", "missing", "unit_missing"),
                                         ("collection_path", "/wrong", "collection_path")]:
                changed = dict(entry, **{field: value})
                with self.assertRaisesRegex(ValueError, reason):
                    extract_unit(xml_root(parent), changed)
            changed_root = xml_root(parent)
            changed_root.find(f"{NS}TEI/{NS}teiHeader").set("n", "work:no")
            with self.assertRaisesRegex(ValueError, "work_marker"):
                extract_unit(changed_root, entry)
            changed_root = xml_root(parent)
            changed_root.find(f".//{NS}ref").set("target", "https://example.org/unknown")
            with self.assertRaisesRegex(ValueError, "license_evidence"):
                extract_unit(changed_root, entry)
            changed_root = xml_root(parent)
            changed_root.append(copy.deepcopy(changed_root[0]))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                extract_unit(changed_root, entry)

    def test_upstream_and_derivative_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            entry, _ = self.fixture(root)
            key = entry["source_member"] + ":play"
            receipt = materialize(root, [key])[0]
            (root / receipt["local_path"]).write_text("tampered")
            with self.assertRaisesRegex(ValueError, "derivative_hash_mismatch"):
                materialize(root, [key])
            archive = root / "dataset_sources/work/corpus/raw/textgrid/literatur-nur-texte-2.zip"
            with archive.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "upstream_archive_or_manifest"):
                materialize(root, [key])


if __name__ == "__main__":
    unittest.main()
