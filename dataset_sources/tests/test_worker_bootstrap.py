"""Queue admission preserves source-unit identity and edition-level evidence."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from dataset_sources import worker
from dataset_sources.standardebooks import xhtml_blocks
from dataset_sources.worker_bootstrap import bootstrap


class BootstrapTests(unittest.TestCase):
    def test_standardebooks_commit_tree_and_opf_spine_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            slug = "example_novel"
            book = root / "dataset_sources/work/corpus/raw/standardebooks/books" / slug
            text = book / "src/epub/text"
            text.mkdir(parents=True)
            license_text = "Believed US public domain; contributions CC0."
            chapter_2_text = "Second in filename sorting, first in source reading order. " * 35
            chapter_1_text = "First in filename sorting, second in source reading order. " * 35

            def page(body_type, value):
                return (f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                        f'<body epub:type="{body_type}"><section><p>{value}</p></section></body></html>')

            (book / "LICENSE.md").write_text(license_text)
            (text / "front.xhtml").write_text(page("frontmatter z3998:fiction", "FRONT MATTER MUST NOT ENTER "))
            (text / "chapter-2.xhtml").write_text(page("bodymatter z3998:fiction", chapter_2_text))
            (text / "chapter-1.xhtml").write_text(page("bodymatter z3998:fiction", chapter_1_text))
            (text / "endnotes.xhtml").write_text(page("backmatter", "ENDNOTES MUST NOT ENTER "))
            opf = f'''<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
              <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
                <dc:title>Example Novel</dc:title><dc:creator>Example Author</dc:creator>
                <dc:language>en-US</dc:language><dc:identifier>https://standardebooks.org/ebooks/example/novel</dc:identifier>
                <dc:rights>Believed US public domain; contributions CC0.</dc:rights>
                <meta property="schema:genre">Fiction</meta>
              </metadata><manifest>
                <item id="front" href="text/front.xhtml" media-type="application/xhtml+xml"/>
                <item id="two" href="text/chapter-2.xhtml" media-type="application/xhtml+xml"/>
                <item id="one" href="text/chapter-1.xhtml" media-type="application/xhtml+xml"/>
                <item id="notes" href="text/endnotes.xhtml" media-type="application/xhtml+xml"/>
              </manifest><spine><itemref idref="front"/><itemref idref="two"/><itemref idref="one"/><itemref idref="notes"/></spine>
            </package>'''
            (book / "src/epub/content.opf").write_text(opf)
            files = []
            for path in sorted(book.rglob("*")):
                if path.is_file():
                    raw = path.read_bytes()
                    files.append({"path": path.relative_to(book).as_posix(), "bytes": len(raw), "sha256": worker.sha(raw)})
            metadata = {"title": ["Example Novel"], "creator": ["Example Author"], "language": ["en-US"],
                        "identifier": ["https://standardebooks.org/ebooks/example/novel"],
                        "rights": ["Believed US public domain; contributions CC0."], "subject": ["Fiction"]}
            receipt = {"status": "complete", "full_name": "standardebooks/" + slug, "head_commit": "a" * 40,
                       "rights_review": "believed_us_public_domain_plus_cc0_contributions_jurisdiction_review_required",
                       "files": files, "total_bytes": sum(item["bytes"] for item in files), "metadata": metadata,
                       "license_sha256": worker.sha(license_text.encode()), "aggregate_sha256": "b" * 64,
                       "remote_url": "https://github.com/standardebooks/example_novel.git"}
            manifest = root / "dataset_sources/work/corpus/manifests/standardebooks-books.jsonl"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps(receipt) + "\n")
            entry = {"id": "standardebooks:" + slug, "source_id": "standardebooks", "metadata_basis": "audited_manifest",
                     "category": "prose_fiction", "local_path": str(book.relative_to(root)),
                     "source_url": metadata["identifier"][0], "title": "Example Novel", "language": "en-US"}
            db = sqlite3.connect(root / "catalog.sqlite")
            db.execute("CREATE TABLE records(id TEXT,source_id TEXT,record_json TEXT)")
            db.execute("INSERT INTO records VALUES(?,?,?)", (entry["id"], entry["source_id"], json.dumps(entry)))
            db.commit()
            db.close()
            with patch.object(worker, "ROOT", root), patch("dataset_sources.worker_bootstrap.ROOT", root):
                config = worker.load_config()
                result = bootstrap(root / "catalog.sqlite", root / "queue.jsonl", config)
                self.assertEqual(result["queued"], 1, result)
                row = json.loads((root / "queue.jsonl").read_text())
                self.assertEqual(row["repo_commit"], "a" * 40)
                self.assertEqual([Path(item["path"]).name for item in row["spine_files"]], ["chapter-2.xhtml", "chapter-1.xhtml"])
                self.assertEqual(row["sha256"], row["content_tree_sha256"])
                blocks = worker.standardebooks_verify_and_read(row, root, config["max_asset_bytes"])
                combined = " ".join(block["text"] for block in blocks)
                self.assertLess(combined.index("Second in filename"), combined.index("First in filename"))
                self.assertNotIn("FRONT MATTER", combined)
                self.assertNotIn("ENDNOTES", combined)

    def test_standardebooks_ambiguous_bodymatter_is_rejected(self):
        raw = b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body epub:type="bodymatter z3998:non-fiction"><p>Not admitted.</p></body></html>'
        with self.assertRaisesRegex(ValueError, "ambiguous_bodymatter"):
            xhtml_blocks(raw, "text/chapter.xhtml")

    def test_standardebooks_nested_blocks_are_not_duplicated(self):
        raw = b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body epub:type="bodymatter z3998:fiction"><ol><li><p>Only once.</p></li></ol></body></html>'
        _, blocks = xhtml_blocks(raw, "text/chapter.xhtml")
        self.assertEqual([block["text"] for block in blocks], ["Only once."])

    def test_manifest_hash_and_selected_tei_unit_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            asset = root / "author.xml"
            asset.write_text('<teiCorpus><TEI xml:id="a"><text><body><p>FIRST</p></body></text></TEI><TEI xml:id="b"><text><body><p>SECOND</p></body></text></TEI></teiCorpus>')
            entry = {"id": "textgrid:unit-b", "source_id": "textgrid", "metadata_basis": "audited_manifest", "category": "novel", "worker_category": "novel", "local_path": "author.xml", "file_sha256": worker.sha(asset.read_bytes()), "xml_id": "b", "source_url": "https://textgridrep.org/", "title": "Second", "language": "de"}
            db = sqlite3.connect(root / "catalog.sqlite")
            db.execute("CREATE TABLE records(id TEXT,source_id TEXT,record_json TEXT)")
            db.execute("INSERT INTO records VALUES(?,?,?)", (entry["id"], entry["source_id"], json.dumps(entry)))
            db.commit()
            db.close()
            with patch.object(worker, "ROOT", root), patch("dataset_sources.worker_bootstrap.ROOT", root):
                config = worker.load_config()
                result = bootstrap(root / "catalog.sqlite", root / "queue.jsonl", config)
                self.assertEqual(result["queued"], 1, result)
                row = json.loads((root / "queue.jsonl").read_text())
                self.assertEqual(row["unit_xml_id"], "b")
                self.assertEqual(row["sha256"], entry["file_sha256"])
                self.assertEqual(worker.body_blocks(asset.read_bytes(), row)[0]["text"], "SECOND")
                self.assertFalse(row["release_ready"])

    def test_edition_license_is_required_for_perseus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "play.xml").write_text("<TEI/>")
            base = {"source_id": "perseus", "metadata_basis": "audited_manifest", "category": "stage_play", "worker_category": "stage_play", "local_path": "play.xml", "file_sha256": "a" * 64, "source_url": "https://github.com/PerseusDL/", "title": "Play", "language": "grc"}
            rows = [dict(base, id="perseus:missing"), dict(base, id="perseus:nc", item_license={"targets": ["https://creativecommons.org/licenses/by-nc-sa/4.0/"]}), dict(base, id="perseus:open", item_license={"targets": ["https://creativecommons.org/licenses/by-sa/4.0/"]})]
            db = sqlite3.connect(root / "catalog.sqlite")
            db.execute("CREATE TABLE records(id TEXT,source_id TEXT,record_json TEXT)")
            db.executemany("INSERT INTO records VALUES(?,?,?)", [(r["id"], r["source_id"], json.dumps(r)) for r in rows])
            db.commit()
            db.close()
            with patch.object(worker, "ROOT", root), patch("dataset_sources.worker_bootstrap.ROOT", root):
                result = bootstrap(root / "catalog.sqlite", root / "queue.jsonl", worker.load_config())
            self.assertEqual(result["queued"], 1, result)
            self.assertEqual(result["reasons"]["explicit_item_license_required"], 2)


if __name__ == "__main__":
    unittest.main()
