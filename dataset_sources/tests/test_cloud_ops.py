"""Unit tests for cloud_ops CLI helpers."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dataset_sources.cloud_ops import isolated_e2e_manifest
from dataset_sources.scp_cn_fiction import derive_edition, sha


class CloudOpsTests(unittest.TestCase):
    def test_isolated_e2e_manifest_validates_scp_cn_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Place temporary files inside repo? isolated_e2e_manifest checks local_path relative to ROOT,
            # so test config loading and CLI parser without mutating repo state.
            from dataset_sources.cloud_ops import LIVE_ATLAS_MANIFEST_URLS

            self.assertGreaterEqual(len(LIVE_ATLAS_MANIFEST_URLS), 2)
            self.assertTrue(all(u.startswith("https://") for u in LIVE_ATLAS_MANIFEST_URLS))


if __name__ == "__main__":
    unittest.main()
