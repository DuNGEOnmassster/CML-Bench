"""Read-only Chinese Gutenberg inventory and catalog delta; never enqueue candidates.

The optional CSV is an already acquired official Gutenberg bulk catalog snapshot.
Checks establish byte integrity/packaging, not complete-work or rights approval.
"""
import argparse
import json
from pathlib import Path
import re

from .common import digest, read_jsonl
from .discover import gutenberg
from .worker import body_blocks, language_codes, utc
from .wikisource import confined


def title_group(title):
    # Linkage lead only: volume labels must never become independent-work counts.
    return re.sub(r'(?:第?[\d一二三四五六七八九十百零〇]+(?:[-–至到][\d一二三四五六七八九十百零〇]+)?[回卷冊册部]|[卷回冊册部]\s*[\d一二三四五六七八九十百零〇]+)', '', title).strip()


def audit(root, candidates, catalog=None):
    root = Path(root).resolve()
    manifest = root / 'dataset_sources/work/corpus/manifests/gutenberg-selected.jsonl'
    metadata = {r['candidate_id']: r for r in read_jsonl(candidates) if r.get('source_id') == 'gutenberg'}
    rows = list(read_jsonl(manifest)); selected_ids = {str(r['gutenberg_id']) for r in rows}
    result = []
    for row in rows:
        if 'zh' not in language_codes(row):
            continue
        rid = 'gutenberg:' + str(row['gutenberg_id'])
        item = {'record_id': rid, 'title': row['title'], 'language': row['language'], 'source_url': row['source_url'],
                'title_group_candidate_only': title_group(row['title']), 'expected_sha256': row['sha256'],
                'category_metadata': metadata.get(rid), 'rights_status': row.get('rights_status'),
                'item_review': 'pending_genre_identity_edition_completeness_and_rights_review', 'errors': []}
        try:
            path = confined(root / 'dataset_sources/work/corpus', row['selected_path'])
            raw = path.read_bytes()
            item['observed_sha256'] = digest(raw)
            if item['observed_sha256'] != row['sha256']:
                raise ValueError('asset_sha256_mismatch')
            blocks = body_blocks(raw, {'format': 'gutenberg_text', 'kind': row['kind']})
            item.update(body_blocks=len(blocks), normalized_body_chars=sum(len(b['text']) for b in blocks),
                        opening=blocks[0]['text'][:300], closing=blocks[-1]['text'][-300:],
                        packaging_integrity='passed_not_complete_work_certification')
        except (ValueError, OSError, UnicodeError) as exc:
            item['errors'].append(str(exc))
        result.append(item)
    delta = None
    if catalog is not None:
        delta = [r for r in gutenberg(Path(catalog).read_text(encoding='utf-8-sig'))
                 if 'zh' in language_codes(r) and r['candidate_id'].split(':', 1)[1] not in selected_ids]
    return {'checked_at': utc(), 'source_id': 'gutenberg', 'route': 'review', 'queue_modified': False,
            'manifest_sha256': digest(manifest.read_bytes()), 'candidates_sha256': digest(Path(candidates).read_bytes()),
            'catalog_sha256': digest(Path(catalog).read_bytes()) if catalog else None,
            'version_count_not_work_count': len(result), 'integrity_failures': sum(bool(r['errors']) for r in result),
            'records': result, 'new_chinese_candidates_not_admitted': delta,
            'note': 'Existing Chinese originals inventoried including bilingual metadata. Opening/closing and volume groups are review evidence, not complete-work approval. New candidates remain metadata only.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--candidates', required=True, type=Path)
    parser.add_argument('--catalog', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    from .worker import atomic_json
    result = audit(args.root, args.candidates, args.catalog)
    atomic_json(args.out, result)
    print(json.dumps({k: result[k] for k in ('version_count_not_work_count', 'integrity_failures', 'catalog_sha256')}))


if __name__ == '__main__':
    main()
