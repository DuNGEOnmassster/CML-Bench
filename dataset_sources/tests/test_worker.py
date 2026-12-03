"""Integrity, accounting, resume, and resource-safety tests for source processing."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataset_sources import worker


TEXT = ("The quiet garden filled with sunlight as Alice returned to the old house. "
        "She remembered a joyful conversation, but she feared the storm approaching. ") * 30


class WorkerTests(unittest.TestCase):
    def test_separate_performance_units_cannot_make_one_valid_segment(self):
        blocks = [{"text": "東西南北春夏秋冬" * 40, "locator": "first"},
                  {"text": "山川日月風雨雲霜" * 40, "locator": "second", "break_before": True}]
        spans = list(worker.segment(blocks))
        self.assertEqual([value for value, _ in spans], [b["text"] for b in blocks])
        self.assertTrue(all(worker.quality(value, 500) == "short_segment" for value, _ in spans))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.root_patch = patch.object(worker, "ROOT", self.root)
        self.root_patch.start()
        self.config = worker.load_config()
        self.config.update(state_dir="state", stats_path="stats.json", queues=[], min_free_bytes=1,
                           min_chars=100, max_chars=700, target_segments=10000)
        self.config["local_refresh"] = {"enabled": False}
        self.db = worker.connect(self.root / "state")
        self.asset = self.root / "book.txt"
        self.asset.write_text(TEXT, "utf-8")

    def tearDown(self):
        self.db.close()
        self.root_patch.stop()
        self.tmp.cleanup()

    def row(self, record_id="gutenberg:one"):
        return {"record_id": record_id, "source_id": "gutenberg", "source_url": "https://www.gutenberg.org/ebooks/1",
                "title": "Local integrity test", "language": "en", "kind": "novel", "text_path": "book.txt",
                "format": "text", "sha256": worker.sha(self.asset.read_bytes()), "rights_status": "unreviewed"}

    def enqueue(self, rows):
        queue = self.root / "queue.jsonl"
        queue.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
        return worker.enqueue(self.db, queue, self.config)

    def process(self, record_id):
        record = self.db.execute("SELECT * FROM records WHERE record_id=?", (record_id,)).fetchone()
        return worker.process_record(self.db, record, self.config)

    def test_resume_and_global_content_dedup(self):
        first, second = self.row(), self.row("gutenberg:two")
        self.assertEqual(self.enqueue([first, second])["inserted"], 2)
        self.assertGreater(self.process(first["record_id"]), 0)
        self.assertEqual(self.process(second["record_id"]), 0)
        self.assertEqual(self.enqueue([first, second])["inserted"], 0)
        counts = dict(self.db.execute("SELECT name,value FROM counters"))
        self.assertEqual(counts["validated_research_segments"], self.db.execute("SELECT COUNT(*) FROM segments").fetchone()[0])
        self.assertEqual(counts["benchmark_ready_segments"], 0)

    def test_changed_asset_does_not_silently_replace_record(self):
        row = self.row()
        self.enqueue([row])
        row["sha256"] = "a" * 64
        result = self.enqueue([row])
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(self.db.execute("SELECT asset_sha256 FROM records").fetchone()[0], worker.sha(TEXT.encode()))

    def test_asset_hash_failure_emits_no_segments(self):
        row = self.row()
        self.enqueue([row])
        self.asset.write_text(TEXT + " changed", "utf-8")
        with self.assertRaisesRegex(ValueError, "sha256_mismatch"):
            self.process(row["record_id"])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM segments").fetchone()[0], 0)

    def test_unknown_source_and_escape_rejected(self):
        row = self.row()
        row["source_id"] = "unknown"
        self.assertEqual(self.enqueue([row])["rejected"], 1)
        with self.assertRaisesRegex(ValueError, "outside_repository"):
            worker.local_path("../outside.txt")

    def test_nonoverlapping_offsets_and_length_bound(self):
        blocks = [{"locator": "p[0]", "text": TEXT}]
        spans = list(worker.segment(blocks, 100, 700))
        previous = 0
        for value, locators in spans:
            self.assertLessEqual(len(value), 700)
            for locator in locators:
                self.assertEqual(locator["start"], previous)
                previous = locator["end"]
        self.assertEqual(previous, len(TEXT))

    def test_multilingual_quality_and_corruption(self):
        self.assertIsNone(worker.quality("彼女は美しい庭を歩き、遠い故郷を静かに思い出していた。" * 20, 100))
        self.assertEqual(worker.quality(TEXT + "\ufffd", 100), "invalid_characters")
        self.assertEqual(worker.quality("1234 !@#$ " * 100, 100), "low_letter_ratio")

    def test_gutenberg_wrapper_is_removed_and_required(self):
        row = self.row()
        row["format"] = "gutenberg_text"
        raw = ("Header\n*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n" + TEXT + "\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\nFooter").encode()
        blocks = worker.body_blocks(raw, row)
        self.assertEqual(blocks[0]["text"], TEXT.strip())
        with self.assertRaisesRegex(ValueError, "markers_required"):
            worker.body_blocks(TEXT.encode(), row)

    def test_target_finishes_current_asset_and_publishes_source_stats(self):
        row = self.row()
        self.enqueue([row])
        self.config["target_segments"] = 1
        self.process(row["record_id"])
        result = worker.snapshot(self.db, self.root / "state", self.config, "target_reached")
        self.assertGreaterEqual(result["validated_research_segments"], 1)
        stats = json.loads((self.root / "stats.json").read_text())
        self.assertEqual(stats["progress"], 1)
        self.assertEqual(stats["per_source"]["gutenberg"]["processed_records"], 1)
        self.assertFalse(stats["records"][row["record_id"]]["benchmark_ready"])

    def test_shared_wikisource_page_distinguishes_chapters(self):
        data = b"""<TEI><text><body>
            <div n="one" corresp="https://zh.wikisource.org/w/index.php?oldid=17"><p>A</p></div>
            <div n="two" corresp="https://zh.wikisource.org/w/index.php?oldid=17"><p>B</p></div>
            <div n="three" corresp="https://zh.wikisource.org/w/index.php?oldid=41"><p>C</p></div>
            </body></text></TEI>"""
        result = worker.body_blocks(data, {"source_id": "shiqu", "format": "tei_source_span"})
        self.assertEqual([r["text"] for r in result], ["A", "B", "C"])
        self.assertEqual(len({r["locator"] for r in result}), 3)
        self.assertIn("#section=one", result[0]["locator"])
        self.assertNotIn("#section=", result[2]["locator"])

    def test_queue_import_does_not_revive_catalog_only_editions(self):
        excluded = json.loads((Path(worker.__file__).parent / "openguji-exclusions.json").read_text())
        rid, decision = next(iter(excluded.items()))
        row = self.row()
        row.update(record_id=rid, source_id="openguji", sha256=decision["expected_file_sha256"],
                   rights_status="open_corpus_underlying_review_pending")
        self.assertEqual(self.enqueue([row])["rejected"], 1)
        self.assertIsNone(self.db.execute("SELECT record_id FROM records WHERE record_id=?", (rid,)).fetchone())

    def test_lock_prevents_concurrent_writer(self):
        with worker.lock(self.root / "state"):
            with self.assertRaisesRegex(RuntimeError, "already_running"):
                with worker.lock(self.root / "state"):
                    self.fail("second writer entered")

    def test_quota_stops_before_processing(self):
        row = self.row()
        self.enqueue([row])
        self.config["min_free_bytes"] = 10**20
        status = worker.tick(self.db, self.root / "state", self.config)
        self.assertEqual(status["phase"], "quota_paused")
        self.assertEqual(status["validated_research_segments"], 0)


if __name__ == "__main__":
    unittest.main()
