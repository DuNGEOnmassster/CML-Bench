"""Unit tests for native Simplified Chinese SCP-CN CC BY-SA 3.0 fiction admission."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dataset_sources.scp_cn_fiction import (
    clean_wikidot_text,
    derive_edition,
    is_native_simplified_chinese,
    sha,
    verify,
)
from dataset_sources.worker import body_blocks, load_config


class ScpCnFictionTests(unittest.TestCase):
    def test_native_simplified_detection_never_converts_and_rejects_traditional(self):
        simp = ("这是一个关于时间与记忆的现代简体中文原创小说，他们来到这里之后发现周围的一切都已经开始改变，实际经历过这段历史的人不会轻易忘记这个地方。") * 25
        trad = ("這是一個關於時間與記憶的現代繁體中文原創小說，他們來到這裡之後發現周圍的一切都已經開始改變，實際經歷過這段歷史的人不會輕易忘記這個地方。") * 25
        ok_s, m_s = is_native_simplified_chinese(simp)
        ok_t, m_t = is_native_simplified_chinese(trad)
        self.assertTrue(ok_s, m_s)
        self.assertFalse(ok_t, m_t)

    def test_clean_wikidot_text_strips_ui_chrome(self):
        raw = (
            "著作信息\n作者：TestAuthor\n更多作品\n"
            "+ show block\n"
            "– hide block\n"
            "第一段真正的故事正文开始了。\n"
            "第二段继续推进剧情。\n"
            "« 上一篇 | 中心页 | 下一篇 »\n"
        )
        lines = clean_wikidot_text(raw)
        self.assertEqual(lines, ["第一段真正的故事正文开始了。", "第二段继续推进剧情。"])

    def test_derive_verify_and_body_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = "这是一个关于时间与记忆的现代简体中文原创小说。" * 35
            snap = {
                "schema_version": "1.0",
                "slug": "test-tale",
                "title": "测试简体故事",
                "author": "TestAuthor",
                "source_url": "https://scp-wiki-cn.wikidot.com/test-tale",
                "rating": 88,
                "tags": ["原创", "故事"],
                "created_at": "2024-01-01T00:00:00Z",
                "script_metrics": {"cjk_chars": len(p1), "simp_ratio": 1.0},
                "raw_sha256": sha(b"raw-node"),
                "paragraphs": [p1],
            }
            rec = derive_edition(root, snap)
            ev = verify(rec, repo_root=root)
            self.assertEqual(ev["author"], "TestAuthor")
            self.assertEqual(rec["language"], "zh")
            self.assertEqual(rec["language_raw"], "zh-hans")

            # Tamper check fails closed
            with self.assertRaisesRegex(ValueError, "receipt_hash_mismatch"):
                verify(dict(rec, snapshot_sha256="0" * 64), repo_root=root)

            blocks = body_blocks(
                (root / rec["local_path"]).read_bytes(),
                {"source_id": "scp_cn_fiction", "format": "tei_source_span", "kind": "prose_fiction"},
            )
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0]["locator"], "https://scp-wiki-cn.wikidot.com/test-tale/p[0]")

    def test_worker_config_allows_scp_cn_fiction_cc_by_sa_3(self):
        cfg = load_config()
        self.assertIn("scp_cn_fiction", cfg["allowed_sources"])
        pol = cfg["allowed_sources"]["scp_cn_fiction"]
        self.assertEqual(pol["required_item_license_prefix"], "https://creativecommons.org/licenses/by-sa/3.0/")


if __name__ == "__main__":
    unittest.main()
