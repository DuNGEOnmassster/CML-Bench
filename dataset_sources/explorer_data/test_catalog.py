import json
from pathlib import Path
import tempfile
import unittest

from .build_catalog import build_catalog, category, emotion_excerpts, fingerprint, literary_worker_category, make_record, query_catalog, read_body, read_summary, record_detail, textgrid_worker_category


class CatalogTests(unittest.TestCase):
    def test_worker_genre_scope_does_not_infer_drama_from_speech(self):
        self.assertIsNone(textgrid_worker_category("Predigtliteratur"))
        self.assertIsNone(textgrid_worker_category("Gedichte"))
        self.assertIsNone(textgrid_worker_category("Roman-Fragment"))
        self.assertEqual(textgrid_worker_category("Dramen"), "stage_play")
        self.assertEqual(textgrid_worker_category("Romane"), "novel")
        self.assertEqual(category("erzaehlungen"), "prose_fiction")
        self.assertEqual(category("prose_fiction_candidate"), "prose_fiction")
        self.assertIsNone(literary_worker_category("perseus", {"work_key": "tlg0003/tlg001", "stage_play_candidate": True}))
        self.assertEqual(literary_worker_category("perseus", {"work_key": "tlg0006/tlg001", "stage_play_candidate": True}), "stage_play")
        self.assertIsNone(literary_worker_category("dta_dibilit", {"category": "prosa"}))

    def test_textgrid_display_category_uses_provider_genre_not_speech_hint(self):
        self.assertEqual(category("Predigtliteratur"), "other_or_unclassified")
        self.assertEqual(textgrid_worker_category("Dramen"), "stage_play")

    def test_excerpts_are_exact_slices(self):
        body = ("She felt joy and happiness. " * 80) + ("He trembled with fear and horror. " * 80)
        normalized = " ".join(body.split())
        result = emotion_excerpts(body, "en")
        self.assertTrue(any(r["emotion"] == "joy" for r in result))
        self.assertTrue(any(r["emotion"] == "fear" for r in result))
        for row in result:
            self.assertEqual(row["text"], normalized[row["start"]:row["end"]])
            self.assertEqual(row["annotation_status"], "heuristic_reading_suggestion")

    def test_unknown_language_has_reading_samples(self):
        result = emotion_excerpts("Un texte français. " * 30, "fr")
        self.assertEqual(result[0]["emotion"], "unscored")

    def test_chinese_excerpts_use_contiguous_substring_lexicon(self):
        body = ("他感到喜悦和快乐，终于笑了。" * 80) + ("她满心悲伤，流着眼泪哭泣。" * 80)
        normalized = " ".join(body.split())
        result = emotion_excerpts(body, "zh")
        self.assertTrue(any(row["emotion"] == "joy" for row in result))
        self.assertTrue(any(row["emotion"] == "sadness" for row in result))
        for row in result:
            self.assertEqual(row["text"], normalized[row["start"]:row["end"]])

    def test_missing_author_is_not_a_work_link(self):
        self.assertIsNone(fingerprint("Anonymous Tale", "", "en"))

    def test_primary_language_keeps_raw_variants(self):
        record = make_record("test", "1", language="eng; fr")
        self.assertEqual(record["language"], "en")
        self.assertEqual(record["languages"], ["en", "fr"])
        self.assertEqual(record["language_raw"], "eng; fr")

    def test_catalog_and_literal_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = root / "dataset_sources/work/corpus/manifests"
            manifests.mkdir(parents=True)
            original = "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n" + "A happy reading sample. " * 40 + "\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***"
            body = root / "dataset_sources/work/corpus/curated/gutenberg/1.txt"
            body.parent.mkdir(parents=True)
            body.write_text(original)
            row = {"gutenberg_id": 1, "title": "100% Tale", "creators": ["A. Author"], "language": "en", "kind": "prose_fiction", "selected_path": "curated/gutenberg/1.txt"}
            (manifests / "gutenberg-selected.jsonl").write_text(json.dumps(row) + "\n")
            output = root / "out"
            summary = build_catalog(root, output)
            self.assertEqual(summary["catalog_records"], 1)
            result = query_catalog(output / "catalog.sqlite", q="100%")
            self.assertEqual(result["total"], 1)
            self.assertEqual(result["records"][0]["independent_source_count"], 1)
            self.assertIsNone(result["records"][0]["valid_segment_count"])
            detail = record_detail(output / "catalog.sqlite", "gutenberg:1", root)
            self.assertEqual(detail["excerpt_status"], "ready")
            self.assertNotIn("GUTENBERG", detail["excerpts"][0]["text"])
            (output / "segment-stats.json").write_text(json.dumps({"validated_research_segments": 7, "benchmark_ready_segments": 0, "records": {"gutenberg:1": {"validated_research_segments": 7, "benchmark_ready_segments": 0}}}))
            self.assertEqual(query_catalog(output / "catalog.sqlite")["records"][0]["valid_segment_count"], 7)
            self.assertEqual(read_summary(output / "catalog.sqlite")["valid_segments"], 7)

    def test_preview_keeps_all_chinese_records_beyond_provider_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = root / "dataset_sources/work/corpus/manifests"
            manifests.mkdir(parents=True)
            rows = [
                {"gutenberg_id": 1000 + index, "title": f"English {index}", "creators": ["Author"],
                 "language": "en", "kind": "prose_fiction", "selected_path": f"curated/gutenberg/{1000 + index}.txt"}
                for index in range(45)
            ]
            rows.extend(
                {"gutenberg_id": 9000 + index, "title": f"中文作品 {index}", "creators": ["作者"],
                 "language": "zh", "kind": "prose_fiction", "selected_path": f"curated/gutenberg/{9000 + index}.txt"}
                for index in range(3)
            )
            (manifests / "gutenberg-selected.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
            )
            output = root / "out"
            build_catalog(root, output)
            preview = json.loads((output / "preview.json").read_text(encoding="utf-8"))
            ids = [row["id"] for row in preview["records"]]
            chinese = [row for row in preview["records"] if row["language"] == "zh"]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(chinese), 3)
            self.assertEqual(preview["sample_count"], 43)
            self.assertEqual(
                preview["complete_language_samples"]["zh"],
                {"catalog_records": 3, "included_records": 3},
            )

    def test_record_path_cannot_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                read_body({"local_path": "../outside.txt"}, Path(directory))

    def test_openguji_separate_manifest_batches_preserve_earlier_editions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = root / "dataset_sources/work/corpus/manifests"
            manifests.mkdir(parents=True)
            first = make_record("openguji", "edition-a", language="zh", file_sha256="a" * 64)
            second = make_record("openguji", "edition-b", language="zh", file_sha256="b" * 64)
            third = make_record("openguji", "edition-c", language="zh", file_sha256="c" * 64)
            (manifests / "openguji-fiction.jsonl").write_text(json.dumps(first) + "\n")
            output = root / "out"
            build_catalog(root, output)
            (manifests / "openguji-bibliography-fiction.jsonl").write_text(json.dumps(second) + "\n")
            (manifests / "openguji-edition-reviewed-fiction.jsonl").write_text(json.dumps(third) + "\n")
            for _ in range(2):
                build_catalog(root, output)
                records = query_catalog(output / "catalog.sqlite", source="openguji")["records"]
                self.assertEqual({r["id"]: r["file_sha256"] for r in records},
                                 {r["id"]: r["file_sha256"] for r in [first, second, third]})

    def test_homonym_review_retains_metadata_and_rejects_changed_edition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = root / "dataset_sources/work/corpus/manifests"
            manifests.mkdir(parents=True)
            record = make_record("openguji", "reviewed", language="zh", file_sha256="a" * 64,
                                 category="prose_fiction", worker_category="prose_fiction")
            path = manifests / "openguji-bibliography-fiction.jsonl"
            path.write_text(json.dumps(record) + "\n")
            review = {record["id"]: {"expected_file_sha256": record["file_sha256"],
                                     "category": "literary_commentary", "reason": "此版本收录评点。"}}
            (root / "dataset_sources/openguji-exclusions.json").write_text(json.dumps(review))
            output = root / "out"
            build_catalog(root, output)
            reviewed, = query_catalog(output / "catalog.sqlite", source="openguji")["records"]
            self.assertTrue(reviewed["catalog_only"])
            self.assertEqual(reviewed["category"], "literary_commentary")
            self.assertEqual(reviewed["valid_segment_count"], 0)
            self.assertIsNone(reviewed["worker_category"])
            record["file_sha256"] = "b" * 64
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "source hash changed"):
                build_catalog(root, output)

    def test_textgrid_unit_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "author.xml").write_text('<teiCorpus><TEI xml:id="a"><text><body>A</body></text></TEI><TEI xml:id="b"><text><body>B</body></text></TEI></teiCorpus>')
            self.assertEqual(read_body({"local_path": "author.xml", "xml_id": "b"}, root), "B")


if __name__ == "__main__":
    unittest.main()
