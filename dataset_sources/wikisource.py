"""Pinned Chinese ProofreadPage snapshots; strict, offline TEI derivation.

fetch takes an explicitly audited work plan, never a whole-site category crawl.
Only direct <pages index= from= to=> transclusions are supported in v1.
Unknown templates/markup and section/partial-page ranges fail closed.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from .parse import xml_root

SITE = 'https://zh.wikisource.org'
API = SITE + '/w/api.php'
NS = 'http://www.tei-c.org/ns/1.0'
VERSION = 'zh-wikisource-proofread-v2-wrappers'
RIGHTS = 'open_corpus_underlying_review_pending'
KINDS = {'novel', 'prose_fiction', 'stage_play', 'screenplay'}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def confined(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError('wikisource_path_escape')
    return path


def write_new(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError('immutable_snapshot_changed')
        return
    if shutil.disk_usage(path.parent).free - len(raw) < 15_000_000_000:
        raise ValueError('minimum_free_disk_reserve')
    with path.open('xb') as stream:
        stream.write(raw)


def revision(response, title, revid):
    if response.get('error'):
        raise ValueError('mediawiki_error:' + str(response['error'].get('code')))
    pages = response.get('query', {}).get('pages', {})
    pages = list(pages.values()) if isinstance(pages, dict) else pages
    if len(pages) != 1 or pages[0].get('title', '').replace('_', ' ') != title.replace('_', ' '):
        raise ValueError('revision_title_mismatch')
    revisions = pages[0].get('revisions', [])
    if len(revisions) != 1 or revisions[0].get('revid') != revid:
        raise ValueError('revision_id_mismatch')
    rev = revisions[0]
    slot = rev.get('slots', {}).get('main', rev)
    content = slot.get('content', slot.get('*'))
    if not isinstance(content, str):
        raise ValueError('revision_content_missing')
    return content


def fetch_revision(title, revid, *, opener=urlopen):
    if type(revid) is not int or revid < 1:
        raise ValueError('positive_revision_required')
    url = API + '?' + urlencode({'action': 'query', 'format': 'json', 'prop': 'revisions',
                                'revids': revid, 'rvprop': 'ids|timestamp|sha1|content', 'rvslots': 'main', 'maxlag': 5})
    request = Request(url, headers={'User-Agent': 'CML-Bench/1.0 (pinned literature research; no site crawl)'})
    # No login, cookies, alternate host, or access-control bypass.
    with opener(request, timeout=30) as response:
        final = urlsplit(response.geturl())
        if final.scheme != 'https' or final.netloc != 'zh.wikisource.org' or final.path != '/w/api.php':
            raise ValueError('unexpected_api_redirect')
        raw = response.read(30_000_001)
    if len(raw) > 30_000_000:
        raise ValueError('oversize_revision')
    value = json.loads(raw)
    revision(value, title, revid)
    return raw


def page_body(value):
    """Read explicit leading/trailing exclusion blocks without regex backtracking.

    Return one untouched contiguous raw source span. Interior exclusion blocks,
    nested/malformed tags and misplaced quality declarations remain unsupported.
    Multiple adjacent leading header blocks occur in real ProofreadPage revisions.
    """
    tags = list(re.finditer(r'</?noinclude\b[^>]*>', value, re.I))
    if len(tags) < 4 or len(tags) % 2:
        raise ValueError('proofread_page_wrapper_required')
    blocks = []
    for opening, closing in zip(tags[::2], tags[1::2]):
        if opening[0] != '<noinclude>' or closing[0] != '</noinclude>':
            raise ValueError('unsupported_noinclude_structure')
        blocks.append((opening.start(), closing.end(), value[opening.end():closing.start()]))
    if value[:blocks[0][0]].strip() or value[blocks[-1][1]:].strip():
        raise ValueError('proofread_page_wrapper_required')
    # Every block except the footer must precede the narrative. Do not silently
    # drop an interior exclusion or join disjoint raw ranges under one locator.
    for left, right in zip(blocks[:-2], blocks[1:-1]):
        if value[left[1]:right[0]].strip():
            raise ValueError('interior_noinclude_unsupported')
    header = ''.join(block[2] for block in blocks[:-1])
    quality_tags = re.findall(r'<pagequality\b[^>]*>', header)
    if len(quality_tags) != 1 or '<pagequality' in value[blocks[-2][1]:]:
        raise ValueError('page_not_proofread_or_validated')
    quality = re.fullmatch(r'<pagequality\s+level=["\']([34])["\'](?:\s+user="[^"<>]*")?\s*/>', quality_tags[0])
    if not quality:
        raise ValueError('page_not_proofread_or_validated')
    start, end = blocks[-2][1], blocks[-1][0]
    return value[start:end], int(quality[1]), start


def paragraphs(value):
    """Conservative literal subset; offsets refer to saved raw revision content."""
    if any(s in value for s in ('{{', '}}', '{|', '|}', '-{', '}-', '<!--', '�')):
        raise ValueError('unsupported_wikitext_or_corruption')
    # Inline wiki links carry literal displayed text; files/categories/templates do not.
    def link(m):
        target, *label = m[1].split('|')
        if any(c in target for c in ':{}[]') or len(label) > 1:
            raise ValueError('unsupported_wikilink')
        return label[0] if label else target
    output = []
    for m in re.finditer(r'\S(?:.*?\S)?(?=\n\s*\n|\Z)', value, re.S):
        raw = m[0]
        text = re.sub(r'\[\[([^\[\]]+)\]\]', link, raw)
        if any(s in text for s in ('<', '>', '[', ']', '&', "''")) or re.search(r'(?m)^\s*[#*;:=|!]', text):
            raise ValueError('unsupported_wikitext_markup')
        text = ' '.join(text.split())
        if text:
            output.append((m.start(), m.end(), text))
    if not output:
        raise ValueError('empty_page_body')
    return output


def transclusions(value):
    ranges = []
    for m in re.finditer(r'<pages\b([^>]*)/\s*>', value, re.I):
        attrs = dict(re.findall(r'([a-z]+)\s*=\s*"([^"]*)"', m[1], re.I))
        remainder = re.sub(r'([a-z]+)\s*=\s*"([^"]*)"', '', m[1], flags=re.I).strip()
        if remainder or set(attrs) != {'index', 'from', 'to'}:
            raise ValueError('unsupported_transclusion_attributes')
        if not attrs['from'].isdigit() or not attrs['to'].isdigit():
            raise ValueError('numeric_page_range_required')
        start, end = int(attrs['from']), int(attrs['to'])
        if not 1 <= start <= end or end - start > 2000:
            raise ValueError('invalid_page_range')
        ranges.append((attrs['index'], start, end))
    if not ranges or len(re.findall(r'<pages\b', value, re.I)) != len(ranges):
        raise ValueError('direct_complete_transclusion_required')
    return ranges


def validate_plan(plan):
    for field in ('title', 'author', 'work_key', 'edition', 'index_title'):
        if not isinstance(plan.get(field), str) or not plan[field].strip():
            raise ValueError('audit_field_required:' + field)
    if plan.get('kind') not in KINDS or plan.get('language') not in {'zh', 'zh-Hans', 'zh-Hant'}:
        raise ValueError('audited_chinese_literary_kind_required')
    for field in ('work_revision', 'index_revision'):
        if type(plan.get(field)) is not int or plan[field] < 1:
            raise ValueError('positive_revision_required')
    if not plan['index_title'].startswith('Index:'):
        raise ValueError('scan_index_required')
    audit = plan.get('audit', {})
    for field in ('reviewer', 'reviewed_on', 'genre_evidence', 'completeness_evidence', 'original_rights_evidence',
                  'edition_rights_evidence', 'attribution', 'scan_url', 'boundary_review', 'cross_source_identity_review'):
        if not isinstance(audit.get(field), str) or not audit[field].strip():
            raise ValueError('audit_evidence_required:' + field)
    if audit.get('decision') != 'accept_research' or audit.get('complete_work') is not True:
        raise ValueError('complete_reviewed_work_required')
    if audit.get('contribution_license') != 'CC-BY-SA-4.0':
        raise ValueError('contribution_license_required')
    for key in ('scan_url',):
        if not audit[key].startswith('https://'):
            raise ValueError('https_scan_provenance_required')
    pages = plan.get('pages', [])
    if not pages or len(pages) > 2000:
        raise ValueError('bounded_page_inventory_required')
    for p in pages:
        if type(p.get('revision')) is not int or p['revision'] < 1 or not p.get('title', '').startswith('Page:'):
            raise ValueError('pinned_page_required')
    if len({p['title'] for p in pages}) != len(pages):
        raise ValueError('overlapping_or_repeated_pages')


def derive(plan, saved):
    validate_plan(plan)
    main = revision(saved['work'], plan['title'], plan['work_revision'])
    index = revision(saved['index'], plan['index_title'], plan['index_revision'])
    filename = plan['index_title'][6:]
    if filename not in index and not re.search(r'\|\s*(?:Image|圖片|图像)\s*=', index, re.I):
        raise ValueError('scan_index_evidence_missing')
    expected = []
    for name, start, end in transclusions(main):
        if name.replace('_', ' ') != filename.replace('_', ' '):
            raise ValueError('transclusion_index_mismatch')
        expected.extend(f'Page:{filename}/{i}' for i in range(start, end + 1))
    if [n.replace('_', ' ') for n in expected] != [p['title'].replace('_', ' ') for p in plan['pages']]:
        raise ValueError('missing_extra_or_out_of_order_pages')
    root = ET.Element('TEI', xmlns=NS)
    header = ET.SubElement(root, 'teiHeader')
    desc = ET.SubElement(header, 'fileDesc')
    titles = ET.SubElement(desc, 'titleStmt')
    ET.SubElement(titles, 'title').text = plan['title']
    ET.SubElement(titles, 'author').text = plan['author']
    publication = ET.SubElement(desc, 'publicationStmt')
    ET.SubElement(publication, 'p').text = plan['audit']['attribution']
    ET.SubElement(publication, 'ref', target='https://creativecommons.org/licenses/by-sa/4.0/')
    body = ET.SubElement(ET.SubElement(root, 'text'), 'body')
    page_evidence = []
    for p, response in zip(plan['pages'], saved['pages'], strict=True):
        source = revision(response, p['title'], p['revision'])
        value, level, offset = page_body(source)
        div = ET.SubElement(body, 'div', type='source_page', n=p['title'])
        spans = []
        for start, end, text in paragraphs(value):
            locator = SITE + '/w/index.php?' + urlencode({'title': p['title'], 'oldid': p['revision']}) + f'#raw-{offset+start}-{offset+end}'
            ET.SubElement(div, 'p', corresp=locator).text = text
            spans.append({'start': offset + start, 'end': offset + end, 'text_sha256': digest(text.encode())})
        page_evidence.append({**p, 'quality': level, 'source_content_sha256': digest(source.encode()), 'paragraphs': spans})
    return ET.tostring(root, encoding='utf-8', xml_declaration=True), page_evidence


def audit_snapshot(root, relative, max_bytes=30_000_000):
    directory = confined(root, relative)
    if (directory / 'snapshot.json').stat().st_size > max_bytes:
        raise ValueError('oversize_snapshot_manifest')
    manifest_raw = (directory / 'snapshot.json').read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest.get('extraction_version') != VERSION:
        raise ValueError('wikisource_extraction_version_mismatch')
    total = 0
    for name, expected in manifest['files'].items():
        path = confined(directory, name)
        total += path.stat().st_size
        if total > max_bytes or digest(path.read_bytes()) != expected:
            raise ValueError('wikisource_snapshot_hash_or_size_mismatch')
    plan = json.loads((directory / 'plan.json').read_bytes())
    names = ['plan.json', 'work.json', 'index.json'] + [f'page-{i:05}.json' for i in range(len(plan['pages']))]
    if set(names) != set(manifest['files']):
        raise ValueError('wikisource_snapshot_inventory_mismatch')
    saved = {key: json.loads((directory / (key + '.json')).read_bytes()) for key in ('work', 'index')}
    saved['pages'] = [json.loads((directory / n).read_bytes()) for n in names[3:]]
    raw, pages = derive(plan, saved)
    if digest(raw) != manifest['tei_sha256'] or pages != manifest['page_evidence']:
        raise ValueError('wikisource_derivation_mismatch')
    return manifest, plan, raw, digest(manifest_raw)


def materialize(root, plan, saved):
    """Persist only verified audited snapshots; synthetic fixtures belong in temp roots."""
    raw, pages = derive(plan, saved)
    files = {'plan.json': canonical(plan), 'work.json': canonical(saved['work']), 'index.json': canonical(saved['index'])}
    files.update({f'page-{i:05}.json': canonical(value) for i, value in enumerate(saved['pages'])})
    manifest = {'extraction_version': VERSION, 'files': {n: digest(v) for n, v in files.items()},
                'tei_sha256': digest(raw), 'page_evidence': pages}
    manifest_raw = canonical(manifest)
    identity = digest(manifest_raw)
    relative = f'dataset_sources/work/corpus/raw/wikisource/{identity}'
    base = confined(root, relative)
    for name, value in files.items():
        write_new(base / name, value)
    write_new(base / 'snapshot.json', manifest_raw)
    path = f'dataset_sources/work/corpus/curated/wikisource/{identity}.xml'
    write_new(confined(root, path), raw)
    receipt = {'record_id': 'wikisource:' + identity, 'source_id': 'wikisource', 'title': plan['title'],
               'author': plan['author'], 'work_key': plan['work_key'], 'edition': plan['edition'],
               'language': plan['language'], 'kind': plan['kind'], 'route': 'review', 'release_ready': False,
               'rights_status': RIGHTS, 'source_url': SITE + '/w/index.php?' + urlencode({'title': plan['title'], 'oldid': plan['work_revision']}),
               'snapshot_path': relative, 'snapshot_sha256': identity, 'local_path': path, 'sha256': digest(raw),
               'extraction_version': VERSION, 'bytes': len(raw), 'attribution': plan['audit']['attribution']}
    audit_snapshot(root, relative)
    return receipt


def append_receipts(root, receipts):
    path = Path(root) / 'dataset_sources/work/corpus/manifests/wikisource-works.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = path.read_text() if path.exists() else ''
        prior = {r['record_id']: r for line in old.splitlines() if (r := json.loads(line))}
        for receipt in receipts:
            if receipt['record_id'] in prior and prior[receipt['record_id']] != receipt:
                raise ValueError('changed_receipt')
        extra = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in receipts if r['record_id'] not in prior)
        # Same-directory atomic replace while holding the per-manifest writer lock.
        temp = path.with_suffix('.tmp')
        temp.write_text(old + extra)
        temp.replace(path)


def verify_row(row, root, max_bytes):
    if row.get('rights_status') != RIGHTS or row.get('release_ready') is not False or row.get('format') != 'tei_source_span':
        raise ValueError('wikisource_research_route_required')
    manifest, plan, raw, identity = audit_snapshot(root, row['snapshot_path'], max_bytes)
    for name, expected in {'record_id': 'wikisource:' + identity, 'snapshot_sha256': identity,
                           'sha256': manifest['tei_sha256'], 'title': plan['title'],
                           'kind': plan['kind'], 'work_key': plan['work_key'], 'edition': plan['edition'],
                           'source_url': SITE + '/w/index.php?' + urlencode({'title': plan['title'], 'oldid': plan['work_revision']})}.items():
        if row.get(name) != expected:
            raise ValueError('wikisource_row_mismatch:' + name)
    if row.get('language', '').lower().split('-')[0] != 'zh':
        raise ValueError('wikisource_row_mismatch:language')
    if confined(root, row['text_path']).read_bytes() != raw:
        raise ValueError('wikisource_tei_mismatch')
    return raw


def collect(plan, *, opener=urlopen, evidence_dir=None):
    validate_plan(plan)
    def fetch(key, title, revid):
        raw = fetch_revision(title, revid, opener=opener)
        if evidence_dir is not None:
            write_new(Path(evidence_dir) / (key + '.json'), raw)
        return json.loads(raw)
    saved = {key: fetch(key, plan['title'] if key == 'work' else plan['index_title'],
                         plan[key + '_revision']) for key in ('work', 'index')}
    saved['pages'] = []
    for i, page in enumerate(plan['pages']):
        saved['pages'].append(fetch(f'page-{i:05}', page['title'], page['revision']))
        time.sleep(0.2)
    derive(plan, saved)
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['fetch', 'verify'])
    parser.add_argument('inputs', nargs='+', help='audited plan JSONs for fetch; snapshot paths for verify')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--register', action='store_true', help='register receipts only after isolated E2E/tests')
    args = parser.parse_args(argv)
    if len(args.inputs) > 10:
        parser.error('at most ten explicitly audited works per batch')
    if shutil.disk_usage(args.root).free < 15_000_000_000:
        raise ValueError('minimum_free_disk_reserve')
    receipts = []
    for item in args.inputs:
        if args.command == 'verify':
            _, plan, _, identity = audit_snapshot(args.root, item)
            print(json.dumps({'title': plan['title'], 'snapshot_sha256': identity}, ensure_ascii=False))
        else:
            plan = json.loads(Path(item).read_text())
            evidence = args.root / 'dataset_sources/work/corpus/raw/wikisource-candidates' / digest(canonical(plan))
            write_new(evidence / 'plan.json', canonical(plan))
            try:
                receipts.append(materialize(args.root, plan, collect(plan, evidence_dir=evidence)))
            except (ValueError, OSError) as exc:
                from .worker import atomic_json, utc
                atomic_json(evidence / 'refusal.json', {'checked_at': utc(), 'error': str(exc),
                    'title': plan.get('title'), 'queued': False,
                    'saved_files': {p.name: digest(p.read_bytes()) for p in evidence.glob('*.json') if p.name != 'refusal.json'}})
                raise
    if args.register:
        append_receipts(args.root, receipts)
    if receipts:
        print(json.dumps(receipts, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
