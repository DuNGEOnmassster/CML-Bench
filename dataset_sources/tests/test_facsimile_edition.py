import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataset_sources import worker


class FacsimileEditionTests(unittest.TestCase):
    def test_only_pages_of_the_same_story_can_satisfy_the_length_rule(self):
        pages = [
            {
                "section": "s01",
                "locator": "s01-b01",
                "break_before": True,
                "text": "天地玄黃宇宙洪荒日月盈昃辰宿列張" * 19,
            },
            {
                "section": "s01",
                "locator": "s01-b02",
                "break_before": False,
                "text": "寒來暑往秋收冬藏閏餘成歲律呂調陽" * 19,
            },
            {
                "section": "s02",
                "locator": "s02-b01",
                "break_before": True,
                "text": "雲騰致雨露結為霜金生麗水玉出崑岡" * 19,
            },
        ]
        raw = b"page-reviewed synthetic test asset"
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(worker, "ROOT", Path(temp)),
            patch("dataset_sources.wikimedia_facsimile.verify", return_value={"pages": pages}),
        ):
            Path(temp, "book.xml").write_bytes(raw)
            config = worker.load_config()
            db = worker.connect(Path(temp, "state"))
            self.addCleanup(db.close)

            def process(rid):
                row = {
                    "record_id": rid,
                    "source_id": "wikimedia_facsimile",
                    "format": "tei_source_span",
                    "kind": "prose_fiction",
                    "text_path": "book.xml",
                    "sha256": worker.sha(raw),
                }
                with db:
                    db.execute(
                        "INSERT INTO records(record_id,asset_sha256,metadata,updated_at) VALUES(?,?,?,?)",
                        (rid, row["sha256"], json.dumps(row), worker.utc()),
                    )
                record = db.execute("SELECT * FROM records WHERE record_id=?", (rid,)).fetchone()
                worker.process_record(db, record, config)
                return db.execute(
                    "SELECT state,valid_segments FROM records WHERE record_id=?", (rid,)
                ).fetchone()

            self.assertEqual(tuple(process("wikimedia_facsimile:one")), ("complete", 1))
            links = json.loads(db.execute("SELECT locator FROM record_segments").fetchone()[0])
            self.assertEqual([item["block"] for item in links], ["s01-b01", "s01-b02"])
            pages[1].update(section="s03", break_before=True)
            self.assertEqual(tuple(process("wikimedia_facsimile:two")), ("complete", 0))
            self.assertEqual(
                db.execute(
                    "SELECT value FROM counters WHERE name='validated_research_segments'"
                ).fetchone()[0],
                1,
            )
            pages[2].update(break_before=False)
            with self.assertRaisesRegex(ValueError, "story_boundary_missing"):
                worker.body_blocks(
                    raw, {"source_id": "wikimedia_facsimile", "sha256": worker.sha(raw)}
                )
