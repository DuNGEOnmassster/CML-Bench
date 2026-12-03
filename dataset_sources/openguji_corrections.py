"""Apply the reviewed, hash-bound edition exclusions to the research index."""
import argparse
import json
from functools import lru_cache
import sqlite3
from pathlib import Path

from .worker import ROOT, atomic_json, event, load_config, local_path, sha, utc

SOURCES = ('openguji', 'gutenberg')


@lru_cache(maxsize=8)
def _read_version(path, mtime_ns):
    return json.loads(path.read_text())


def decisions_for(source_id):
    if source_id not in SOURCES:
        return {}
    path = Path(__file__).with_name(source_id+'-exclusions.json')
    return _read_version(path, path.stat().st_mtime_ns)


def excluded_record(rid, digest):
    decisions = decisions_for(rid.partition(':')[0])
    correction = decisions.get(rid)
    if correction and correction['expected_file_sha256'] != digest:
        raise ValueError('genre correction expected a different asset: '+rid)
    return correction


def apply(state, source_id='openguji'):
    db = sqlite3.connect(Path(state)/'segments.sqlite3', timeout=45)
    db.row_factory = sqlite3.Row
    backup = Path(state)/'genre-corrections'
    backup.mkdir(parents=True,exist_ok=True)
    decisions = decisions_for(source_id)
    report = []
    try:
        with db:
            db.execute('BEGIN IMMEDIATE')
            for rid, decision in decisions.items():
                row = db.execute('SELECT * FROM records WHERE record_id=?',(rid,)).fetchone()
                if row is None:
                    continue
                reason='excluded_after_edition_review: '+decision['category']
                if row['asset_sha256'] != decision['expected_file_sha256']:
                    raise ValueError('correction expected different production asset '+rid)
                if row['state']=='rejected' and row['error']==reason:
                    report.append({'id':rid,'already_applied':True})
                    continue
                if row['state']!='complete' or row['release_ready']:
                    raise ValueError('unexpected state for reviewed research edition: '+rid)
                links=[dict(n) for n in db.execute('SELECT * FROM record_segments WHERE record_id=? ORDER BY ordinal',(rid,))]
                hashes=list(dict.fromkeys(n['segment_sha256'] for n in links))
                segment_rows=[]; source_rows=[]
                for fingerprint in hashes:
                    owners={n[0] for n in db.execute('SELECT DISTINCT record_id FROM record_segments WHERE segment_sha256=?',(fingerprint,))}
                    # Reviewed versions must have exclusively first-seen,
                    # source-unique text. Do not remove segments owned by another edition.
                    if owners!={rid}:
                        raise ValueError('shared segment requires attribution reassessment: '+fingerprint)
                    seg=dict(db.execute('SELECT * FROM segments WHERE sha256=?',(fingerprint,)).fetchone())
                    source=dict(db.execute('SELECT * FROM source_segments WHERE source_id=? AND segment_sha256=?',(source_id,fingerprint)).fetchone())
                    if seg['release_ready'] or source['release_ready']:
                        raise ValueError('release-approved text requires separate review')
                    segment_rows.append(seg); source_rows.append(source)
                if len(hashes)!=row['new_segments'] or len(hashes)!=row['valid_segments']:
                    raise ValueError('existing per-edition contribution mismatch')
                payload={'record':dict(row),'record_segments':links,'segments':segment_rows,
                         'source_segments':source_rows,'correction':decision}
                dest=backup/(row['asset_sha256']+'.json')
                if dest.exists():
                    if json.loads(dest.read_text())!=payload:
                        raise ValueError('immutable correction backup mismatch')
                else:
                    atomic_json(dest,payload)
                db.execute('DELETE FROM record_segments WHERE record_id=?',(rid,))
                db.executemany("DELETE FROM source_segments WHERE source_id=? AND segment_sha256=?",[(source_id,h) for h in hashes])
                db.executemany('DELETE FROM segments WHERE sha256=?',[(h,) for h in hashes])
                db.execute("UPDATE source_totals SET unique_segments=unique_segments-? WHERE source_id=?",(len(hashes),source_id))
                db.execute("UPDATE counters SET value=value-? WHERE name='validated_research_segments'",(len(hashes),))
                db.execute("UPDATE records SET state='rejected',valid_segments=0,new_segments=0,error=?,updated_at=? WHERE record_id=?",(reason,utc(),rid))
                item={'id':rid,'source_and_global_unique_segments_quarantined':len(hashes),'shared_segments':0,
                      'backup':str(dest.relative_to(ROOT)),'backup_sha256':sha(dest.read_bytes())}
                event(db,'catalog_only_edition_withdrawn_from_research',item)
                report.append(item)
    finally:
        db.close()
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,default=local_path(load_config()['state_dir']))
    p.add_argument('--source',choices=SOURCES,default='openguji')
    args=p.parse_args()
    print(json.dumps(apply(args.state,args.source),ensure_ascii=False))


if __name__=='__main__':
    main()
