"""Apply new, hash-pinned Gutenberg body decisions, retaining shared spans and first-seen credit."""

import argparse
import gzip
import hashlib
import json
import sqlite3
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from . import gutenberg_boundaries as bounds
from . import worker


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(text):
    return sha(unicodedata.normalize("NFKC", " ".join(text.split())).casefold().encode())


def fetch_links(db, rid):
    return [
        tuple(r)
        for r in db.execute(
            "SELECT rowid,ordinal,segment_sha256,locator FROM record_segments WHERE record_id=? ORDER BY ordinal",
            (rid,),
        )
    ]


def stage(input_path, db, decisions, output, config):
    """Build expected links using the real worker in a stateless isolated database."""
    original_manifest = bounds.MANIFEST
    try:
        bounds.MANIFEST = input_path
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            sandbox = worker.connect(Path(tmp))
            try:
                for rid, decision in decisions.items():
                    stored = db.execute(
                        "SELECT metadata,asset_sha256 FROM records WHERE record_id=?", (rid,)
                    ).fetchone()
                    if not stored or stored["asset_sha256"] != decision["expected_file_sha256"]:
                        raise ValueError("Missing or changed production asset: " + rid)
                    row = json.loads(stored["metadata"])
                    try:
                        worker.validate_row(row, config)
                    except ValueError as exc:
                        if (
                            str(exc) != "excluded_after_edition_review"
                            or decision["ranges"]
                            or not decision.get("catalog_only_category")
                        ):
                            raise
                    raw = worker.local_path(row["text_path"]).read_bytes()
                    assert sha(raw) == stored["asset_sha256"]
                    blocks = worker.body_blocks(raw, row)
                    expected = [
                        (canonical(text), text, json.dumps(loc))
                        for text, loc in worker.segment(
                            blocks, config["min_chars"], config["max_chars"]
                        )
                        if not worker.quality(text, config["min_chars"])
                    ]
                    if expected:
                        with sandbox:
                            sandbox.execute(
                                "INSERT INTO records(record_id,asset_sha256,metadata,updated_at) VALUES(?,?,?,?)",
                                (rid, stored["asset_sha256"], stored["metadata"], worker.utc()),
                            )
                        test_row = sandbox.execute(
                            "SELECT * FROM records WHERE record_id=?", (rid,)
                        ).fetchone()
                        worker.process_record(sandbox, test_row, config)
                        assert [(h, loc) for _, o, h, loc in fetch_links(sandbox, rid)] == [
                            (h, loc) for h, v, loc in expected
                        ]
                    yield rid, expected
            finally:
                sandbox.close()
    finally:
        bounds.MANIFEST = original_manifest


def owners(db, hashes):
    result = {}
    for h in hashes:
        owner = db.execute(
            "SELECT record_id FROM record_segments WHERE segment_sha256=? ORDER BY rowid LIMIT 1",
            (h,),
        ).fetchone()
        if owner:
            result[h] = owner[0]
    return result


def totals(db):
    return dict(db.execute("SELECT name,value FROM counters"))


def save_json(path, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def merge_manifest(decisions):
    existing = json.loads(bounds.MANIFEST.read_bytes())
    if any(existing.get(rid) != data for rid, data in decisions.items()):
        existing.update(decisions)
        save_json(bounds.MANIFEST, existing)


def apply(db, decisions, expected, output, digest):
    """Update the affected associations and derived counters in a single transaction."""
    if db.in_transaction:
        raise RuntimeError("Unexpected open transaction")
    db.execute("BEGIN IMMEDIATE")
    try:
        previous = db.execute(
            "SELECT details FROM events WHERE kind='gutenberg_body_reindexed' AND json_extract(details,'$.rules_sha256')=? ORDER BY id DESC LIMIT 1",
            (digest,),
        ).fetchone()
        if previous:
            report = json.loads(previous[0])
            for rid, new in expected.items():
                if [(h, loc) for _, _, h, loc in fetch_links(db, rid)] != [
                    (h, loc) for h, text, loc in new
                ]:
                    raise ValueError("Applied rules have been superseded for " + rid)
            db.rollback()
            return report

        before_counts = totals(db)
        before_records = {
            rid: dict(db.execute("SELECT * FROM records WHERE record_id=?", (rid,)).fetchone())
            for rid in decisions
        }
        before_links = {rid: fetch_links(db, rid) for rid in decisions}
        old_hashes = {h for links in before_links.values() for _, _, h, _ in links}
        new_hashes = {h for links in expected.values() for h, _, _ in links}
        touched = sorted(old_hashes | new_hashes)
        old_owners = owners(db, touched)
        # All records in this correction carry zero benchmark releases. Refuse a correction
        # that would require the separate benchmark attribution policy.
        if any(r["release_ready"] for r in before_records.values()):
            raise ValueError("Benchmark release involved")
        for rid, r in before_records.items():
            inferred = sum(owner == rid for owner in old_owners.values())
            if r["new_segments"] != inferred:
                raise ValueError(
                    f"First-seen ownership cannot be reconstructed for {rid}: {r['new_segments']} != {inferred}"
                )
        old_source = {
            h
            for h in touched
            if db.execute(
                "SELECT 1 FROM source_segments WHERE source_id='gutenberg' AND segment_sha256=?",
                (h,),
            ).fetchone()
        }
        old_segments = dict()
        for h in old_owners:
            row = db.execute(
                "SELECT text,chars,release_ready FROM segments WHERE sha256=?", (h,)
            ).fetchone()
            if not row or row[2] or canonical(row[0]) != h:
                raise ValueError("Source span fingerprint or release policy mismatch")
            old_segments[h] = tuple(row)
        backup = output / ("original-associations-" + digest[:16] + ".json.gz")
        payload = {
            "rules_sha256": digest,
            "records": before_records,
            "links": before_links,
            "segments": old_segments,
            "first_contributors": old_owners,
            "source_segments": sorted(old_source),
            "counters": before_counts,
        }
        data = gzip.compress(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(),
            compresslevel=2,
            mtime=0,
        )
        if backup.exists():
            if backup.read_bytes() != data:
                raise ValueError("Immutable prior-state backup differs")
        else:
            tmp = backup.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(backup)

        highest = db.execute("SELECT coalesce(max(rowid),0) FROM record_segments").fetchone()[0]
        for rid, new in expected.items():
            reuse = defaultdict(list)
            for rowid, _, h, _ in reversed(before_links[rid]):
                reuse[h].append(rowid)
            db.execute("DELETE FROM record_segments WHERE record_id=?", (rid,))
            for ordinal, (h, text, locator) in enumerate(new):
                if reuse[h]:
                    rowid = reuse[h].pop()
                else:
                    highest += 1
                    rowid = highest
                db.execute(
                    "INSERT OR IGNORE INTO segments(sha256,text,chars,release_ready) VALUES(?,?,?,0)",
                    (h, text, len(text)),
                )
                db.execute(
                    "INSERT INTO record_segments(rowid,record_id,segment_sha256,ordinal,locator) VALUES(?,?,?,?,?)",
                    (rowid, rid, h, ordinal, locator),
                )
            state = "complete" if new else "rejected"
            error = None if new else "no_quality_segments:reviewed_source_boundaries"
            if not new and decisions[rid].get("catalog_only_category"):
                error = "excluded_after_edition_review: " + decisions[rid]["catalog_only_category"]
            db.execute(
                "UPDATE records SET state=?,valid_segments=?,updated_at=?,error=? WHERE record_id=?",
                (state, len({h for h, _, _ in new}), worker.utc(), error, rid),
            )
        after_owners = owners(db, touched)
        for h in old_owners.keys() - after_owners.keys():
            db.execute("DELETE FROM segments WHERE sha256=?", (h,))
        new_source = {
            h
            for h in touched
            if db.execute(
                "SELECT 1 FROM record_segments WHERE segment_sha256=? AND record_id LIKE 'gutenberg:%' LIMIT 1",
                (h,),
            ).fetchone()
        }
        db.executemany(
            "DELETE FROM source_segments WHERE source_id='gutenberg' AND segment_sha256=?",
            ((h,) for h in old_source - new_source),
        )
        db.executemany(
            "INSERT INTO source_segments VALUES('gutenberg',?,0)",
            ((h,) for h in new_source - old_source),
        )
        db.execute(
            "UPDATE source_totals SET unique_segments=unique_segments+? WHERE source_id='gutenberg'",
            (len(new_source) - len(old_source),),
        )
        changed_credit = Counter(after_owners.values())
        changed_credit.subtract(old_owners.values())
        for rid, delta in changed_credit.items():
            if delta:
                db.execute(
                    "UPDATE records SET new_segments=new_segments+? WHERE record_id=?", (delta, rid)
                )
        delta = len(after_owners) - len(old_owners)
        if sum(changed_credit.values()) != delta:
            raise ValueError("Global ownership mismatch")
        db.execute(
            "UPDATE counters SET value=value+? WHERE name='validated_research_segments'", (delta,)
        )
        after_counts = totals(db)
        for rid, new in expected.items():
            actual = fetch_links(db, rid)
            if [(h, loc) for _, o, h, loc in actual] != [(h, loc) for h, v, loc in new]:
                raise ValueError("Isolated and production spans differ for " + rid)
        if (
            db.execute("SELECT sum(new_segments) FROM records").fetchone()[0]
            != after_counts["validated_research_segments"]
        ):
            raise ValueError("Global first-contributor aggregate mismatch")
        report = {
            "updated_at": worker.utc(),
            "rules_sha256": digest,
            "before": before_counts,
            "after": after_counts,
            "old_exclusive_hashes_removed": len(old_owners.keys() - after_owners.keys()),
            "new_global_hashes": len(after_owners.keys() - old_owners.keys()),
            "source_hashes_removed": len(old_source - new_source),
            "source_hashes_added": len(new_source - old_source),
            "shared_hashes_reassigned": sum(
                old_owners[h] != after_owners[h] for h in old_owners.keys() & after_owners.keys()
            ),
            "before_links": sum(map(len, before_links.values())),
            "after_links": sum(map(len, expected.values())),
            "outside_batch_credit_changes": {
                rid: d for rid, d in changed_credit.items() if rid not in decisions and d
            },
            "prior_state_file": backup.name,
            "prior_state_sha256": sha(data),
            "decisions": {},
        }
        for rid, new in expected.items():
            st = db.execute(
                "SELECT state,valid_segments,new_segments FROM records WHERE record_id=?", (rid,)
            ).fetchone()
            report["decisions"][rid] = {
                "old_links": len(before_links[rid]),
                "new_links": len(new),
                "old_valid": before_records[rid]["valid_segments"],
                "old_first_seen": before_records[rid]["new_segments"],
                "state": st[0],
                "valid_segments": st[1],
                "new_first_seen": st[2],
            }
        worker.event(db, "gutenberg_body_reindexed", report)
        db.commit()
        return report
    except BaseException:
        db.rollback()
        raise


def rehearse(db, decisions, expected, output, digest):
    """Copy all old/new hashes and all their cross-edition links, preserving real insertion order."""
    hashes = {h for rid in decisions for _, _, h, _ in fetch_links(db, rid)}
    hashes.update(h for links in expected.values() for h, _, _ in links)
    participants = set(decisions)
    all_links = []
    segments = []
    source_members = []
    for h in sorted(hashes):
        old = db.execute("SELECT * FROM segments WHERE sha256=?", (h,)).fetchone()
        if old:
            segments.append(tuple(old))
            links = list(
                db.execute(
                    "SELECT rowid,record_id,segment_sha256,ordinal,locator FROM record_segments WHERE segment_sha256=? ORDER BY rowid",
                    (h,),
                )
            )
            all_links.extend(links)
            participants.update(r[1] for r in links)
            source_members.extend(
                db.execute(
                    "SELECT * FROM source_segments WHERE segment_sha256=? AND source_id IN (%s)"
                    % ",".join("?" for r in {i[1].split(":")[0] for i in links}),
                    (h, *sorted({i[1].split(":")[0] for i in links})),
                )
            )
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        clone = worker.connect(tmp)
        try:
            old_owners = owners(db, hashes)
            credits = Counter(old_owners.values())
            member_hashes = defaultdict(set)
            for _, rid, h, _, _ in all_links:
                member_hashes[rid].add(h)
            with clone:
                for rid in participants:
                    rec = dict(
                        db.execute("SELECT * FROM records WHERE record_id=?", (rid,)).fetchone()
                    )
                    if rid in decisions and rec["new_segments"] != credits[rid]:
                        raise ValueError(
                            "Existing contributor count cannot be reconstructed for " + rid
                        )
                    rec.update(new_segments=credits[rid], valid_segments=len(member_hashes[rid]))
                    clone.execute(
                        "INSERT INTO records("
                        + ",".join(rec)
                        + ") VALUES("
                        + ",".join("?" for _ in rec)
                        + ")",
                        list(rec.values()),
                    )
                clone.executemany("INSERT INTO segments VALUES(?,?,?,?)", segments)
                clone.executemany(
                    "INSERT INTO record_segments(rowid,record_id,segment_sha256,ordinal,locator) VALUES(?,?,?,?,?)",
                    all_links,
                )
                clone.executemany("INSERT INTO source_segments VALUES(?,?,?)", source_members)
                for source, num in Counter(e[0] for e in source_members).items():
                    clone.execute(
                        "INSERT INTO source_totals(source_id,unique_segments) VALUES(?,?)",
                        (source, num),
                    )
                clone.execute(
                    "UPDATE counters SET value=? WHERE name='validated_research_segments'",
                    (len(segments),),
                )
            result = apply(clone, decisions, expected, Path(tmp), digest)
            assert apply(clone, decisions, expected, Path(tmp), digest) == result
            assert (
                clone.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
                == result["after"]["validated_research_segments"]
            )
            assert not clone.execute("PRAGMA foreign_key_check").fetchall()
            for source, total in clone.execute(
                "SELECT source_id,unique_segments FROM source_totals"
            ):
                assert (
                    clone.execute(
                        "SELECT COUNT(*) FROM source_segments WHERE source_id=?", (source,)
                    ).fetchone()[0]
                    == total
                )
            return {
                "rules_sha256": digest,
                "involved_records": len(participants),
                "before_unique": len(segments),
                "after_unique": result["after"]["validated_research_segments"],
                "shared_hashes_reassigned": result["shared_hashes_reassigned"],
                "idempotent": True,
            }
        finally:
            clone.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rules", type=Path)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--rehearse", action="store_true")
    ap.add_argument("--expect-sha", help="Required for production application")
    args = ap.parse_args()
    input_path = args.rules.resolve()
    digest = sha(input_path.read_bytes())
    if args.apply and args.expect_sha != digest:
        raise SystemExit("--expect-sha must match the reviewed rules")
    decisions = json.loads(input_path.read_bytes())
    config = worker.load_config()
    state = worker.local_path(config["state_dir"])
    db = sqlite3.connect(
        f"{(state / 'segments.sqlite3').as_uri()}?mode={'rw' if args.apply else 'ro'}",
        uri=True,
        timeout=50,
    )
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        expected = dict(stage(input_path, db, decisions, input_path.parent, config))
        if args.rehearse:
            simulation = rehearse(db, decisions, expected, input_path.parent, digest)
            save_json(input_path.parent / ("rehearsal-" + digest[:16] + ".json"), simulation)
            print(json.dumps(simulation), flush=True)
        if args.apply:
            report = apply(db, decisions, expected, input_path.parent, digest)
            merge_manifest(decisions)
            save_json(input_path.parent / ("production-" + digest[:16] + ".json"), report)
            print(
                json.dumps(
                    {k: v for k, v in report.items() if k != "decisions"}, ensure_ascii=False
                )
            )
        else:
            print(
                json.dumps(
                    {
                        "sha256": digest,
                        "editions": len(expected),
                        "checked_spans": sum(map(len, expected.values())),
                    }
                )
            )
    finally:
        db.close()


if __name__ == "__main__":
    main()
