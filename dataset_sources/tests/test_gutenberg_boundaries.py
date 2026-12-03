import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataset_sources import gutenberg_boundaries as bounds
from dataset_sources import worker
from dataset_sources.gutenberg_reindex import apply, canonical


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class ReviewedBoundariesTests(unittest.TestCase):
    def test_omitted_passages_cannot_connect_separate_source_units(self):
        first = "第一回 正文。"
        second = "第二回 續文。"
        value = f"*** START OF THIS PROJECT GUTENBERG EBOOK ***\n{first}\n\n制作者說明\n\n{second}\n*** END OF THIS PROJECT GUTENBERG EBOOK ***"
        raw = value.replace("\n", "\r\n").encode("utf-8-sig")
        decision = {
            "expected_file_sha256": digest(raw),
            "ranges": [[value.index(s), value.index(s) + len(s)] for s in [first, second]],
            "retained_sha256": [digest(s.encode()) for s in [first, second]],
        }
        with patch.object(bounds, "decisions", return_value={"gutenberg:1": decision}):
            blocks = worker.body_blocks(
                raw, {"format": "gutenberg_text", "record_id": "gutenberg:1"}
            )
            self.assertEqual([t for t, loc in worker.segment(blocks, 10, 100)], [first, second])
            for block, (left, right) in zip(blocks, decision["ranges"], strict=True):
                self.assertEqual(block["locator"], f"body/source-chars[{left}:{right}]")
                self.assertEqual(value[left:right], block["text"])
            with self.assertRaisesRegex(ValueError, "asset has changed"):
                worker.body_blocks(
                    raw + b" ", {"format": "gutenberg_text", "record_id": "gutenberg:1"}
                )
            decision["retained_sha256"][1] = "0" * 64
            with self.assertRaisesRegex(ValueError, "span has changed"):
                worker.body_blocks(raw, {"format": "gutenberg_text", "record_id": "gutenberg:1"})

    def test_removal_preserves_another_sources_copy_and_first_seen_credit(self):
        text = "shared source text"
        key = canonical(text)
        old = "gutenberg:first"
        survivor = "openguji:second"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            db = worker.connect(root)
            self.addCleanup(db.close)
            with db:
                for source, rid, new in [("gutenberg", old, 1), ("openguji", survivor, 0)]:
                    db.execute(
                        "INSERT INTO records(record_id,asset_sha256,metadata,updated_at,new_segments,valid_segments,state) VALUES(?,?,?,?,?,1,'complete')",
                        (rid, "a" * 64, json.dumps({"source_id": source}), worker.utc(), new),
                    )
                    db.execute(
                        "INSERT INTO source_totals(source_id,unique_segments) VALUES(?,1)",
                        (source,),
                    )
                    db.execute(
                        "INSERT OR IGNORE INTO segments VALUES(?,?,?,0)", (key, text, len(text))
                    )
                    db.execute("INSERT INTO record_segments VALUES(?,?,0,?)", (rid, key, "[]"))
                    db.execute("INSERT INTO source_segments VALUES(?,?,0)", (source, key))
                db.execute("UPDATE counters SET value=1 WHERE name='validated_research_segments'")
            rules = {old: {}}
            result = apply(db, rules, {old: []}, root, "b" * 64)
            self.assertEqual(result["outside_batch_credit_changes"], {survivor: 1})
            self.assertEqual(result["after"]["validated_research_segments"], 1)
            self.assertEqual(db.execute("SELECT text FROM segments").fetchone()[0], text)
            self.assertEqual(
                [r[0] for r in db.execute("SELECT source_id FROM source_segments")], ["openguji"]
            )
            self.assertEqual(
                db.execute("SELECT state FROM records WHERE record_id=?", (old,)).fetchone()[0],
                "rejected",
            )
            self.assertEqual(apply(db, rules, {old: []}, root, "b" * 64), result)
