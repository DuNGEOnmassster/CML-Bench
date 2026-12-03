import gzip
import hashlib
import io
import json
import stat
import tempfile
import unittest
import urllib.error
import warnings
import zipfile
from pathlib import Path

from dataset_sources.acquire import (
    COMMON_FILTERED,
    COMMON_RESOLVE,
    ResumeSafetyError,
    SOURCE_CONFIGS,
    adopt_existing,
    common_pile_status,
    discover_common_pile,
    download_http,
    fetch_common_pile,
    fetch_gutenberg,
    inspect_nested_zip,
    inspect_zip,
    object_sha256,
    source_paths,
    validate_common_plan,
    verify_common_pile,
    verify_gzip_jsonl,
    verify_gutenberg,
)


class FakeResponse(io.BytesIO):
    def __init__(self, body, *, status=200, headers=None, url="https://cdn.example/file"):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}
        self.url = url

    def getcode(self):
        return self.status

    def geturl(self):
        return self.url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class QueueOpener:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_zip(path, members, compression=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, "w", compression) as bundle:
        for name, body in members:
            bundle.writestr(name, body)


class LayoutTests(unittest.TestCase):
    def test_canonical_layout_and_source_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = {
                "soranoha-tei": ("raw/soranoha/soranoha-tei.zip", "soranoha"),
                "soranoha-plaintext": ("raw/soranoha/soranoha-plaintext.zip", "soranoha"),
                "tcp-eebo": ("raw/tcp/eebo_all.zip", "tcp_eebo"),
                "tcp-ecco": ("raw/tcp/ecco_all.zip", "tcp_ecco"),
                "tcp-evans": ("raw/tcp/evans.zip", "tcp_evans"),
            }
            for source, (relative, source_id) in expected.items():
                raw, receipt = source_paths(directory, source)
                self.assertEqual(raw.relative_to(directory).as_posix(), relative)
                self.assertEqual(receipt.parent.name, "receipts")
                self.assertEqual(SOURCE_CONFIGS[source]["source_id"], source_id)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file = Path(self.tmp.name, "file.bin")
        self.receipt = Path(self.tmp.name, "receipts", "file.json")

    def seed_part(self, validator={"header": "ETag", "value": '"v1"'}, expected=6):
        Path(str(self.file) + ".part").write_bytes(b"abc")
        Path(str(self.file) + ".part.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "request_url": "https://provider.example/file",
                    "validator": validator,
                    "expected_total": expected,
                    "attempts": [],
                }
            )
        )

    def test_resume_uses_if_range_and_complete_content_range(self):
        self.seed_part()
        opener = QueueOpener(
            FakeResponse(
                b"def",
                status=206,
                headers={
                    "ETag": '"v1"',
                    "Content-Length": "3",
                    "Content-Range": "bytes 3-5/6",
                },
            )
        )
        record = download_http(
            "https://provider.example/file", self.file, receipt=self.receipt, opener=opener
        )
        self.assertEqual(self.file.read_bytes(), b"abcdef")
        self.assertEqual(opener.requests[0].headers["If-range"], '"v1"')
        self.assertEqual(record["sha256"], hashlib.sha256(b"abcdef").hexdigest())

    def test_changed_etag_never_appends(self):
        self.seed_part()
        opener = QueueOpener(
            FakeResponse(
                b"def",
                status=206,
                headers={"ETag": '"v2"', "Content-Length": "3", "Content-Range": "bytes 3-5/6"},
            )
        )
        with self.assertRaisesRegex(ResumeSafetyError, "validator"):
            download_http("https://provider.example/file", self.file, opener=opener)
        self.assertEqual(Path(str(self.file) + ".part").read_bytes(), b"abc")

    def test_missing_validator_never_appends(self):
        self.seed_part(validator=None)
        with self.assertRaisesRegex(ResumeSafetyError, "no safe validator"):
            download_http("https://provider.example/file", self.file, opener=QueueOpener())
        self.assertEqual(Path(str(self.file) + ".part").read_bytes(), b"abc")

    def test_200_ignoring_range_safely_restarts(self):
        self.seed_part()
        opener = QueueOpener(
            FakeResponse(b"NEW", status=200, headers={"ETag": '"v2"', "Content-Length": "3"})
        )
        download_http("https://provider.example/file", self.file, opener=opener)
        self.assertEqual(self.file.read_bytes(), b"NEW")

    def test_bad_content_range_never_appends(self):
        self.seed_part()
        response = FakeResponse(
            b"def",
            status=206,
            headers={"ETag": '"v1"', "Content-Length": "3", "Content-Range": "bytes 2-4/6"},
        )
        with self.assertRaisesRegex(ResumeSafetyError, "start"):
            download_http("https://provider.example/file", self.file, opener=QueueOpener(response))
        self.assertEqual(Path(str(self.file) + ".part").read_bytes(), b"abc")

    def test_retry_resumes_early_end_and_records_attempts(self):
        first = FakeResponse(b"abc", headers={"ETag": '"v1"', "Content-Length": "6"})
        second = FakeResponse(
            b"def",
            status=206,
            headers={"ETag": '"v1"', "Content-Length": "3", "Content-Range": "bytes 3-5/6"},
        )
        record = download_http(
            "https://provider.example/file",
            self.file,
            receipt=self.receipt,
            opener=QueueOpener(first, second),
            sleep=lambda _: None,
        )
        self.assertEqual(self.file.read_bytes(), b"abcdef")
        self.assertEqual([a["status"] for a in record["attempts"]], ["error", "complete"])

    def test_retry_after_is_honored(self):
        error = urllib.error.HTTPError(
            "https://provider.example/file", 503, "busy", {"Retry-After": "7"}, None
        )
        waits = []
        response = FakeResponse(b"ok", headers={"ETag": '"v1"', "Content-Length": "2"})
        record = download_http(
            "https://provider.example/file",
            self.file,
            receipt=self.receipt,
            opener=QueueOpener(error, response),
            sleep=waits.append,
        )
        self.assertEqual(waits, [7.0])
        self.assertEqual([item["status"] for item in record["attempts"]], ["error", "complete"])

    def test_416_can_finalize_only_when_validator_and_total_prove_complete(self):
        self.seed_part(expected=3)
        error = urllib.error.HTTPError(
            "https://provider.example/file",
            416,
            "range complete",
            {"ETag": '"v1"', "Content-Range": "bytes */3"},
            None,
        )
        record = download_http(
            "https://provider.example/file",
            self.file,
            receipt=self.receipt,
            opener=QueueOpener(error),
        )
        self.assertEqual(self.file.read_bytes(), b"abc")
        self.assertEqual(record["attempts"][-1]["status"], "complete_via_416")

    def test_download_rejects_precreated_symlink_control_files(self):
        for leaf in ("destination", "part", "state", "receipt"):
            with self.subTest(leaf=leaf), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                destination = root / "file.bin"
                receipt = root / "receipts/file.json"
                receipt.parent.mkdir(parents=True)
                victim = root / "outside-victim"
                victim.write_bytes(b"unchanged")
                paths = {
                    "destination": destination,
                    "part": Path(str(destination) + ".part"),
                    "state": Path(str(destination) + ".part.json"),
                    "receipt": receipt,
                }
                paths[leaf].symlink_to(victim)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    download_http(
                        "https://provider.example/file",
                        destination,
                        receipt=receipt,
                        opener=QueueOpener(
                            FakeResponse(
                                b"payload",
                                headers={"ETag": '"v1"', "Content-Length": "7"},
                            )
                        ),
                    )
                self.assertEqual(victim.read_bytes(), b"unchanged")

    def test_existing_download_is_bound_to_url_and_provenance(self):
        first = FakeResponse(
            b"payload", headers={"ETag": '"v1"', "Content-Length": "7"}
        )
        download_http(
            "https://provider.example/one",
            self.file,
            receipt=self.receipt,
            provenance={"repo_commit": "a" * 40},
            opener=QueueOpener(first),
        )
        with self.assertRaisesRegex(ValueError, "differs from receipt"):
            download_http(
                "https://provider.example/two",
                self.file,
                receipt=self.receipt,
                provenance={"repo_commit": "a" * 40},
                opener=QueueOpener(),
            )
        with self.assertRaisesRegex(ValueError, "differs from receipt"):
            download_http(
                "https://provider.example/one",
                self.file,
                receipt=self.receipt,
                provenance={"repo_commit": "b" * 40},
                opener=QueueOpener(),
            )


class ZipTests(unittest.TestCase):
    def test_slip_duplicate_bomb_and_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            slip = root / "slip.zip"
            make_zip(slip, [("../bad.txt", "x")])
            with self.assertRaisesRegex(ValueError, "unsafe"):
                inspect_zip(slip)

            duplicate = root / "duplicate.zip"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with zipfile.ZipFile(duplicate, "w") as bundle:
                    bundle.writestr("a.xml", "1")
                    bundle.writestr("a.xml", "2")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                inspect_zip(duplicate)

            bomb = root / "bomb.zip"
            make_zip(bomb, [("bomb.txt", "0" * 100_000)])
            with self.assertRaisesRegex(ValueError, "ratio"):
                inspect_zip(bomb, max_compression_ratio=10)

            link = root / "link.zip"
            info = zipfile.ZipInfo("link")
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(link, "w") as bundle:
                bundle.writestr(info, "target")
            with self.assertRaisesRegex(ValueError, "symlink"):
                inspect_zip(link)

    def test_inventory_is_bounded_and_counts_extensions(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, inventory = Path(directory, "good.zip"), Path(directory, "inventory.jsonl")
            make_zip(archive, [("a.xml", "<TEI/>"), ("b.TXT", "story"), ("catalog.json", "{}")])
            result = inspect_zip(archive, inventory)
            self.assertEqual(result["by_extension"], {".json": 1, ".txt": 1, ".xml": 1})
            self.assertEqual(result["suspected_work_file_count"], 2)
            self.assertEqual(len(inventory.read_text().splitlines()), 3)

    def test_explicit_provider_root_sentinel_is_warned_and_never_a_work(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory, "provider.zip")
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("/", b"")
                bundle.writestr("inner.zip", b"not inspected recursively")
            with self.assertRaisesRegex(ValueError, "root"):
                inspect_zip(archive)
            result = inspect_zip(archive, allow_root_sentinel=True)
            self.assertTrue(result["warnings"])
            self.assertEqual(result["nested_archives"], ["inner.zip"])
            self.assertIn("not counted", result["nested_archive_semantics"])

    def test_named_inner_zip_has_separate_bounded_inventory_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            inner_bytes = io.BytesIO()
            with zipfile.ZipFile(inner_bytes, "w", zipfile.ZIP_DEFLATED) as inner:
                inner.writestr("work.xml", "<TEI/>")
            outer = Path(directory, "outer.zip")
            with zipfile.ZipFile(outer, "w", zipfile.ZIP_STORED) as bundle:
                bundle.writestr("batch.zip", inner_bytes.getvalue())
            inventory = Path(directory, "inner.inventory.jsonl")
            result = inspect_nested_zip(outer, "batch.zip", inventory)
            self.assertEqual(result["nested_member"], "batch.zip")
            self.assertEqual(result["by_extension"], {".xml": 1})
            self.assertEqual(len(inventory.read_text().splitlines()), 1)


class HFTests(unittest.TestCase):
    def test_gzip_crc_or_eof_damage_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "shard.jsonl.gz")
            with gzip.open(path, "wb") as stream:
                stream.write(b'{"text":"ok"}\n')
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaisesRegex(ValueError, "gzip CRC/EOF"):
                verify_gzip_jsonl(path)

    def test_commit_pin_and_link_pagination(self):
        commit = "a" * 40
        api = "https://huggingface.co/api/datasets/common-pile/pre_1929_books"
        repo = FakeResponse(json.dumps({"sha": commit}).encode(), url=api)
        next_url = (
            "https://huggingface.co/api/datasets/common-pile/pre_1929_books/tree/"
            + commit
            + "/data/documents?cursor=next"
        )
        page1 = FakeResponse(
            json.dumps(
                [
                    {
                        "type": "file",
                        "path": "data/documents/b.jsonl.gz",
                        "size": 2,
                        "oid": "1" * 40,
                        "lfs": {"oid": "2" * 64, "size": 2},
                    }
                ]
            ).encode(),
            headers={"X-Repo-Commit": commit, "Link": f'<{next_url}>; rel="next"'},
            url=f"{api}/tree/{commit}/data/documents?recursive=true&expand=true",
        )
        page2 = FakeResponse(
            json.dumps(
                [
                    {
                        "type": "file",
                        "path": "data/documents/a.jsonl.gz",
                        "size": 1,
                        "oid": "3" * 40,
                        "lfs": {"oid": "4" * 64, "size": 1},
                    }
                ]
            ).encode(),
            headers={"X-Repo-Commit": commit},
            url=next_url,
        )
        plan = discover_common_pile(opener=QueueOpener(repo, page1, page2))
        self.assertEqual(plan["repo_commit"], commit)
        self.assertEqual(
            [x["path"] for x in plan["shards"]],
            ["data/documents/a.jsonl.gz", "data/documents/b.jsonl.gz"],
        )
        expected = COMMON_RESOLVE + "common-pile/pre_1929_books/resolve/" + commit
        self.assertTrue(all(x["url"].startswith(expected) for x in plan["shards"]))
        self.assertEqual(plan["shards"][0]["lfs_sha256"], "4" * 64)
        self.assertEqual(validate_common_plan(plan), plan)
        self.assertTrue(plan["snapshot_complete"])
        self.assertEqual(plan["available_shard_count"], 2)
        self.assertIn("not 137,127 novels", plan["quality_note"])

    def test_common_limit_is_explicit_sample_not_full_snapshot(self):
        commit = "e" * 40
        api = "https://huggingface.co/api/datasets/common-pile/pre_1929_books_filtered"
        repo = FakeResponse(json.dumps({"sha": commit}).encode(), url=api)
        tree = FakeResponse(
            json.dumps(
                [
                    {
                        "type": "file",
                        "path": f"public_library_1929_dolma-000{index}.json.gz",
                        "size": 1,
                        "oid": str(index + 1) * 40,
                        "lfs": {"oid": str(index + 1) * 64, "size": 1},
                    }
                    for index in range(2)
                ]
            ).encode(),
            headers={"X-Repo-Commit": commit},
            url=f"{api}/tree/{commit}?recursive=true&expand=true",
        )
        plan = discover_common_pile(
            source=COMMON_FILTERED, limit=1, opener=QueueOpener(repo, tree)
        )
        self.assertEqual(plan["shard_count"], 1)
        self.assertEqual(plan["available_shard_count"], 2)
        self.assertEqual(plan["selection_limit"], 1)
        self.assertFalse(plan["snapshot_complete"])
        self.assertEqual(validate_common_plan(plan), plan)

    def test_filtered_variant_uses_root_json_gz_and_not_novel_claim(self):
        commit = "b" * 40
        api = "https://huggingface.co/api/datasets/common-pile/pre_1929_books_filtered"
        repo = FakeResponse(json.dumps({"sha": commit}).encode(), url=api)
        tree = FakeResponse(
            json.dumps(
                [
                    {
                        "type": "file",
                        "path": "public_library_1929_dolma-0000.json.gz",
                        "size": 10,
                        "oid": "5" * 40,
                        "lfs": {"oid": "6" * 64, "size": 10},
                    },
                    {"type": "file", "path": "README.md", "size": 1},
                ]
            ).encode(),
            headers={"X-Repo-Commit": commit},
            url=f"{api}/tree/{commit}?recursive=true&expand=true",
        )
        result = discover_common_pile(
            source=COMMON_FILTERED, opener=QueueOpener(repo, tree)
        )
        self.assertEqual(result["asset_variant"], "filtered_deduplicated")
        self.assertEqual(result["shard_count"], 1)
        self.assertIn("not 124,898 novels", result["quality_note"])

    def test_huggingface_redirect_and_next_link_must_stay_on_exact_tree(self):
        commit = "9" * 40
        api = "https://huggingface.co/api/datasets/common-pile/pre_1929_books_filtered"
        bad_repo = FakeResponse(
            json.dumps({"sha": commit}).encode(), url="https://evil.example/repository"
        )
        with self.assertRaisesRegex(ValueError, "pinned API path"):
            discover_common_pile(
                source=COMMON_FILTERED, opener=QueueOpener(bad_repo)
            )

        repo = FakeResponse(json.dumps({"sha": commit}).encode(), url=api)
        tree_url = f"{api}/tree/{commit}?recursive=true&expand=true"
        page = FakeResponse(
            json.dumps(
                [
                    {
                        "type": "file",
                        "path": "public_library_1929_dolma-0000.json.gz",
                        "size": 1,
                        "oid": "1" * 40,
                        "lfs": {"oid": "2" * 64, "size": 1},
                    }
                ]
            ).encode(),
            headers={
                "X-Repo-Commit": commit,
                "Link": (
                    f"<https://huggingface.co/api/datasets/common-pile/"
                    f"pre_1929_books_filtered/tree/{commit}evil?cursor=x>; rel=next"
                ),
            },
            url=tree_url,
        )
        with self.assertRaisesRegex(ValueError, "pinned API path"):
            discover_common_pile(
                source=COMMON_FILTERED, opener=QueueOpener(repo, page)
            )

    def test_common_plan_rejects_rehashed_path_escape_and_url_mismatch(self):
        commit = "d" * 40
        relative = "public_library_1929_dolma-0000.json.gz"
        base = {
            "schema_version": "1.0",
            "source_id": "common_pile_pre1929",
            "cli_source": COMMON_FILTERED,
            "asset_variant": "filtered_deduplicated",
            "repository": "common-pile/pre_1929_books_filtered",
            "repo_commit": commit,
            "shards": [
                {
                    "path": relative,
                    "bytes": 1,
                    "url": (
                        COMMON_RESOLVE
                        + "common-pile/pre_1929_books_filtered/resolve/"
                        + commit
                        + "/"
                        + relative
                    ),
                }
            ],
            "shard_count": 1,
            "planned_bytes": 1,
        }

        def signed(value):
            value = json.loads(json.dumps(value))
            value["plan_sha256"] = object_sha256(value)
            return value

        self.assertEqual(validate_common_plan(signed(base))["shards"][0]["path"], relative)
        for unsafe in (
            "../escape.json.gz",
            "/absolute.json.gz",
            "public_library_1929_dolma-0000.json.gz/../escape.json.gz",
            "data/documents/00000_public_library_1929.jsonl.gz",
            "public_library_1929_dolma-0000.json\\.gz",
        ):
            plan = json.loads(json.dumps(base))
            plan["shards"][0]["path"] = unsafe
            with self.subTest(path=unsafe), self.assertRaisesRegex(ValueError, "shard path"):
                validate_common_plan(signed(plan))

        plan = json.loads(json.dumps(base))
        plan["shards"][0]["url"] += "?download=true"
        with self.assertRaisesRegex(ValueError, "exactly bound"):
            validate_common_plan(signed(plan))

        plan = json.loads(json.dumps(base))
        second_path = "public_library_1929_dolma-0001.json.gz"
        plan["shards"].append(
            {
                "path": second_path,
                "bytes": 1,
                "url": (
                    COMMON_RESOLVE
                    + "common-pile/pre_1929_books_filtered/resolve/"
                    + commit
                    + "/"
                    + second_path
                ),
            }
        )
        plan.update(
            {
                "shard_count": 2,
                "planned_bytes": 2,
                "available_shard_count": 2,
                "selection_limit": 1,
                "snapshot_complete": True,
            }
        )
        with self.assertRaisesRegex(ValueError, "coverage metadata"):
            validate_common_plan(signed(plan))

    def test_common_plan_rejects_filesystem_aliases_and_forged_known_snapshot(self):
        commit = "23f9d96dbb1db3324bbc9fbfe1f8299cc799c4d1"
        prefix = (
            COMMON_RESOLVE
            + "common-pile/pre_1929_books_filtered/resolve/"
            + commit
            + "/"
        )

        def shard(path, marker):
            return {
                "path": path,
                "bytes": 1,
                "git_blob_oid": marker * 40,
                "lfs_sha256": marker * 64,
                "url": prefix + path,
            }

        def plan_for(shards, **coverage):
            value = {
                "schema_version": "1.0",
                "source_id": "common_pile_pre1929",
                "cli_source": COMMON_FILTERED,
                "asset_variant": "filtered_deduplicated",
                "repository": "common-pile/pre_1929_books_filtered",
                "repo_commit": commit,
                "shards": shards,
                "shard_count": len(shards),
                "planned_bytes": sum(item["bytes"] for item in shards),
                "quality_note": "not novels",
                **coverage,
            }
            value["plan_sha256"] = object_sha256(value)
            return value

        nfc = "public_library_1929_dolma-é.json.gz"
        nfd = "public_library_1929_dolma-é.json.gz"
        with self.assertRaisesRegex(ValueError, "non-canonical|count/paths"):
            validate_common_plan(plan_for([shard(nfc, "1"), shard(nfd, "2")]))

        forged = plan_for(
            [shard("public_library_1929_dolma-0000.json.gz", "3")],
            available_shard_count=1,
            selection_limit=None,
            snapshot_complete=True,
        )
        with self.assertRaisesRegex(ValueError, "snapshot fingerprint"):
            validate_common_plan(forged)

    def test_common_fetch_rejects_symlink_output_ancestor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "out"
            outside = root / "outside"
            (out / "manifests").mkdir(parents=True)
            (out / "raw").mkdir()
            outside.mkdir()
            (out / "raw" / COMMON_FILTERED).symlink_to(outside, target_is_directory=True)
            commit = "f" * 40
            relative = "public_library_1929_dolma-0000.json.gz"
            payload = b"payload"
            url = (
                COMMON_RESOLVE
                + "common-pile/pre_1929_books_filtered/resolve/"
                + commit
                + "/"
                + relative
            )
            plan = {
                "schema_version": "1.0",
                "source_id": "common_pile_pre1929",
                "cli_source": COMMON_FILTERED,
                "asset_variant": "filtered_deduplicated",
                "repository": "common-pile/pre_1929_books_filtered",
                "repo_commit": commit,
                "shards": [
                    {
                        "path": relative,
                        "bytes": len(payload),
                        "git_blob_oid": "1" * 40,
                        "lfs_sha256": hashlib.sha256(payload).hexdigest(),
                        "url": url,
                    }
                ],
                "shard_count": 1,
                "available_shard_count": 1,
                "selection_limit": None,
                "snapshot_complete": True,
                "planned_bytes": len(payload),
                "quality_note": "not novels",
            }
            plan["plan_sha256"] = object_sha256(plan)
            (out / "manifests" / f"{COMMON_FILTERED}.plan.json").write_text(
                json.dumps(plan)
            )
            with self.assertRaisesRegex(ValueError, "symlink component"):
                fetch_common_pile(
                    out,
                    source=COMMON_FILTERED,
                    opener=QueueOpener(FakeResponse(payload, headers={"ETag": '"v1"'})),
                    sleep=lambda _: None,
                )
            self.assertFalse((outside / relative).exists())

    def test_common_verify_binds_plan_aggregate_receipts_and_disk_set(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            commit = "c" * 40
            relative = "public_library_1929_dolma-0000.json.gz"
            raw = out / "raw" / COMMON_FILTERED / relative
            raw.parent.mkdir(parents=True)
            with gzip.open(raw, "wb") as stream:
                stream.write(b'{"text":"one"}\n')
            url = (
                COMMON_RESOLVE
                + "common-pile/pre_1929_books_filtered/resolve/"
                + commit
                + "/"
                + relative
            )
            plan = {
                "schema_version": "1.0",
                "source_id": "common_pile_pre1929",
                "cli_source": COMMON_FILTERED,
                "asset_variant": "filtered_deduplicated",
                "repository": "common-pile/pre_1929_books_filtered",
                "repo_commit": commit,
                "shards": [{"path": relative, "bytes": raw.stat().st_size, "url": url}],
                "shard_count": 1,
                "planned_bytes": raw.stat().st_size,
                "quality_note": "not novels",
            }
            plan["plan_sha256"] = object_sha256(plan)
            plan_path = out / "manifests" / f"{COMMON_FILTERED}.plan.json"
            plan_path.parent.mkdir(parents=True)
            plan_path.write_text(json.dumps(plan))
            shard_receipt = out / "receipts" / COMMON_FILTERED / (relative + ".json")
            shard_receipt.parent.mkdir(parents=True)
            shard_receipt.write_text(
                json.dumps(
                    {
                        "source_id": "common_pile_pre1929",
                        "asset_variant": "filtered_deduplicated",
                        "repo_commit": commit,
                        "bytes": raw.stat().st_size,
                        "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                    }
                )
            )
            aggregate = out / "receipts" / f"{COMMON_FILTERED}.json"
            aggregate.write_text(
                json.dumps(
                    {
                        "plan_sha256": plan["plan_sha256"],
                        "repo_commit": commit,
                        "shards": [{"path": relative}],
                    }
                )
            )
            self.assertEqual(verify_common_pile(out, source=COMMON_FILTERED)["jsonl_records"], 1)
            status = common_pile_status(out, COMMON_FILTERED)
            self.assertEqual(status["state"], "present_unverified")
            self.assertFalse(status["integrity_verified"])
            extra = raw.parent / "extra.json.gz"
            extra.write_bytes(raw.read_bytes())
            with self.assertRaisesRegex(ValueError, "disk shard set"):
                verify_common_pile(out, source=COMMON_FILTERED, deep=False)


class GutenbergTests(unittest.TestCase):
    def test_dual_suffix_manifest_status_and_verify_ignore_old_id(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            candidates = out / "candidates.jsonl"
            candidates.write_text(
                json.dumps({"source_id": "gutenberg", "source_record_id": "7"}) + "\n"
            )
            old = out / "raw/gutenberg/999/pg999.txt"
            old.parent.mkdir(parents=True)
            old.write_text("old")

            def runner(command, check=False):
                destination = Path(command[-1])
                target = destination / "7"
                target.mkdir(parents=True)
                (target / "pg7.txt").write_text("plain")
                (target / "pg7.txt.utf8").write_text("utf8")
                return 0

            receipt = fetch_gutenberg(candidates, out, runner=runner)
            self.assertEqual(receipt["status"], "complete")
            self.assertEqual(receipt["requested_ids"], [7])
            self.assertEqual(receipt["fetched_ids"], [7])
            self.assertEqual(verify_gutenberg(out)["files"], 2)
            manifest = (out / "manifests/gutenberg-files.jsonl").read_text()
            self.assertNotIn("999", manifest)
            self.assertIn("pg7.txt.utf8", manifest)

    def test_exit_23_is_explicit_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            candidates = out / "candidates.jsonl"
            candidates.write_text(
                json.dumps({"source_id": "gutenberg", "source_record_id": "8"}) + "\n"
            )
            stale = out / "raw/gutenberg/8/pg8.txt"
            stale.parent.mkdir(parents=True)
            stale.write_text("stale from an older run")
            receipt = fetch_gutenberg(candidates, out, runner=lambda command, check=False: 23)
            self.assertEqual(receipt["status"], "partial")
            self.assertEqual(receipt["missing_ids"], [8])


class AdoptTests(unittest.TestCase):
    def test_adopt_does_not_invent_retrieval_time_or_final_url(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, receipt = source_paths(directory, "soranoha-tei")
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b"zip bytes")
            headers = Path(directory, "curl.headers")
            headers.write_text('HTTP/2 200\nETag: "v1"\nContent-Length: 9\n\n')
            record = adopt_existing(directory, "soranoha-tei", headers)
            self.assertEqual(record["method"], "adopted_existing_http")
            self.assertIsNone(record["retrieved_at"])
            self.assertIsNone(record["final_url"])
            self.assertEqual(record["status_code"], 200)
            self.assertTrue(receipt.is_file())

    def test_adopt_rejects_matching_length_error_response(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, receipt = source_paths(directory, "soranoha-tei")
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b"not found")
            headers = Path(directory, "curl.headers")
            headers.write_text("HTTP/2 404\nContent-Length: 9\n\n")
            with self.assertRaisesRegex(ValueError, "non-success"):
                adopt_existing(directory, "soranoha-tei", headers)
            self.assertFalse(receipt.exists())

    def test_adopt_rejects_partial_content_even_when_local_size_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, receipt = source_paths(directory, "soranoha-tei")
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b"part")
            headers = Path(directory, "curl.headers")
            headers.write_text(
                "HTTP/2 206\nContent-Length: 4\nContent-Range: bytes 0-3/100\n\n"
            )
            with self.assertRaisesRegex(ValueError, "non-success"):
                adopt_existing(directory, "soranoha-tei", headers)
            self.assertFalse(receipt.exists())


if __name__ == "__main__":
    unittest.main()
