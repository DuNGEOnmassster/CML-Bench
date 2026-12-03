"""Unit and isolated E2E tests for revision-pinned zh.wikisource Chinese drama & novel editions."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dataset_sources.worker import body_blocks, connect, enqueue, load_config, process_record
from dataset_sources.zh_wikisource_editions import (
    derive_from_snapshot,
    extract_clean_blocks,
    parse_toc_subpages,
    sha,
    verify,
)


class ZhWikisourceEditionsTests(unittest.TestCase):
    def test_clean_html_strips_chrome_and_keeps_dialogue(self):
        html = (
            '<div class="ws-header"><table><tr><td>導覽列</td></tr></table></div>'
            '<h2>楔子<span class="mw-editsection">[編輯]</span></h2>'
            '<p>〔淨扮屠岸賈上，詩云〕人無害虎心，虎有傷人意。<sup class="reference">[1]</sup></p>'
            '<div class="catlinks">分類：元雜劇</div>'
        )
        blocks = extract_clean_blocks(html)
        self.assertEqual(blocks[0], ("head", "楔子"))
        self.assertIn("〔淨扮屠岸賈上，詩云〕人無害虎心，虎有傷人意。", blocks[1][1])
        full = " ".join(t for _, t in blocks)
        self.assertNotIn("導覽列", full)
        self.assertNotIn("分類", full)
        self.assertNotIn("[1]", full)

    def test_parse_toc_subpages_handles_relative_and_absolute_links(self):
        wikitext = (
            "{{Header|title=測試劇|next=[[/01|第一齣]]}}\n"
            "==目錄==\n"
            "* [[/01|第一齣 開宗]]\n"
            "* [[測試劇/02|第二齣 拜壽]]\n"
            "* [[測試劇/校記|校記]]\n"
            "* [[其他作品/01|無關]]\n"
        )
        subs = parse_toc_subpages("測試劇", wikitext)
        self.assertEqual(subs, [("測試劇/01", "第一齣 開宗"), ("測試劇/02", "第二齣 拜壽")])

    def test_derive_verify_and_isolated_worker_processing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = "〔正末唱〕" + ("天下英雄誰敵手，生子當如孫仲謀，金戈鐵馬氣吞萬里如虎，滿江紅浪淘盡千古風流人物。" * 20)
            p2 = "〔旦兒云〕" + ("今日良辰美景，且聽一曲新詞，但願人間常圓滿，不負韶華好春光，千山萬水總相逢。" * 20)
            snap = {
                "schema_version": "1.0",
                "slug": "test-play",
                "title": "測試元雜劇",
                "author": "佚名（元）",
                "era": "元",
                "kind": "stage_play",
                "mode": "single",
                "scope": "元雜劇全本",
                "index_revid": 123456,
                "index_source_url": "https://zh.wikisource.org/w/index.php?title=%E6%B8%AC%E8%A9%A6&oldid=123456",
                "index_raw_sha256": sha(b"raw-index"),
                "sections": [
                    {
                        "id": "sec-001",
                        "label": "楔子",
                        "title": "測試元雜劇",
                        "revid": 123456,
                        "source_url": "https://zh.wikisource.org/w/index.php?title=%E6%B8%AC%E8%A9%A6&oldid=123456",
                        "sha256": sha(b"page-1"),
                        "paragraphs": [p1],
                    },
                    {
                        "id": "sec-002",
                        "label": "第一折",
                        "title": "測試元雜劇",
                        "revid": 123456,
                        "source_url": "https://zh.wikisource.org/w/index.php?title=%E6%B8%AC%E8%A9%A6&oldid=123456",
                        "sha256": sha(b"page-1"),
                        "paragraphs": [p2],
                    },
                ],
            }
            rec = derive_from_snapshot(root, snap)
            ev = verify(rec, repo_root=root)
            self.assertEqual(ev["sections"], 2)
            # Tamper check must fail closed
            bad = dict(rec, snapshot_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "receipt_hash_mismatch"):
                verify(bad, repo_root=root)

            # Check body_blocks distinguishes shared oldid via #section=
            raw_xml = (root / rec["local_path"]).read_bytes()
            blocks = body_blocks(
                raw_xml,
                {
                    "source_id": "zh_wikisource_editions",
                    "format": "tei_source_span",
                    "kind": "stage_play",
                },
            )
            self.assertEqual(len(blocks), 2)
            self.assertTrue(blocks[0]["locator"].endswith("#section=sec-001/p[0]"))
            self.assertTrue(blocks[1]["locator"].endswith("#section=sec-002/p[0]"))

    def test_worker_config_allows_zh_wikisource_editions(self):
        cfg = load_config()
        self.assertIn("zh_wikisource_editions", cfg["allowed_sources"])
        pol = cfg["allowed_sources"]["zh_wikisource_editions"]
        self.assertEqual(pol["required_item_license_prefix"], "https://creativecommons.org/licenses/by-sa/4.0/")


if __name__ == "__main__":
    unittest.main()
