"""Import verified Chinese narrative editions missed by Gutenberg subject tags.

Use the locally cached official catalog and the public University of Kent/XMission
mirrors. Select editions by catalog ID. Never treat all Chinese books or all
miscellaneous mythology/nonfiction bookshelves as narrative fiction.
"""
import argparse
import csv
import hashlib
import http.client
import json
import re
import time
import urllib.request
from pathlib import Path

from .explorer_data.build_catalog import make_record
from .worker import ROOT, body_blocks, atomic_json, utc

# Individual narrative editions with a catalog genre or a recognizable historical
# title. The complete 搜神記 takes precedence over five overlapping partial volumes.
TITLES = {
    '23827': '胡涂世界', '23914': '山水小牘', '24047': '世說新語', '24068': '燕丹子',
    '24170': '常言道', '24225': '戲中戲', '25147': '黃繡球', '25214': '劍俠傳',
    '25323': '狐狸緣全傳', '25362': '搜神記', '25422': '玉樓春', '26738': '畫圖緣',
    '27059': 'Hu Die Mei', '27060': 'Qing Lou Meng', '27092': '括異志', '27105': '玉支机',
    '27107': '金雲翹傳', '27108': '醒夢駢言', '27184': '癡人福', '27185': '宛如約',
    '27328': '駐春園小史', '27329': '唐鍾馗平鬼傳', '27330': '綠牡丹', '27332': '後西游記',
    '52278': '幽明錄', '56202': '拾遺記'
}
MIRRORS = ('https://mirrors.xmission.com/gutenberg/',
           'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/')


def fetch(book_id, folder):
    target = folder / f'{book_id}.txt'
    receipt = target.with_suffix('.json')
    if receipt.exists():
        evidence = json.loads(receipt.read_text())
        raw = target.read_bytes()
        if hashlib.sha256(raw).hexdigest() != evidence['sha256']:
            raise ValueError('cached source changed ' + book_id)
        return raw, evidence
    base = '/'.join([*book_id[:-1], book_id, book_id])
    errors = []
    for site in MIRRORS:
        for suffix in ('-0.txt', '.txt'):
            url = site + base + suffix
            try:
                request = urllib.request.Request(url, headers={'User-Agent': 'CML-Literary-Atlas/1.0 (research corpus intake)'})
                with urllib.request.urlopen(request, timeout=15) as response:
                    if response.status != 200:
                        raise ValueError('expected full HTTP response')
                    length = int(response.headers.get('Content-Length', 0))
                    if not 0 < length <= 30_000_000:
                        raise ValueError('missing or invalid HTTP content length')
                    raw = response.read(length + 1)
                    if len(raw) != length:
                        raise ValueError('partial HTTP response')
                    header = raw[:6000].decode('utf-8-sig', errors='ignore')
                    if not re.search(r'(?:ebook|etext)\s*(?:no\.?\s*|number\s*)?#?\s*' + book_id + r'\b', header, re.I):
                        raise ValueError('header provider ID mismatch')
                    body_blocks(raw, {'format':'gutenberg_text', 'kind':'prose_fiction'})
                    info = {'url': url, 'retrieved_at': utc(), 'last_modified': response.headers.get('Last-Modified'),
                            'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw), 'content_length': length}
                part = target.with_suffix('.part')
                part.write_bytes(raw)
                part.replace(target)
                atomic_json(receipt, info)
                return raw, info
            except (ValueError, OSError, http.client.IncompleteRead) as exc:
                errors.append(f'{url} {exc}')
    raise ValueError('; '.join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', required=True, type=Path)
    args = parser.parse_args()
    corpus = ROOT / 'dataset_sources/work/corpus'
    existing = {str(json.loads(line)['gutenberg_id']) for line in (corpus/'manifests/gutenberg-selected.jsonl').open()}
    folder = corpus / 'curated/gutenberg-zh-supplement'
    folder.mkdir(parents=True, exist_ok=True)
    received, failures = [], {}
    catalog_hash = hashlib.sha256(args.catalog.read_bytes()).hexdigest()
    for row in csv.DictReader(args.catalog.open(encoding='utf-8-sig')):
        key = row['Text#']
        if key in existing or key not in TITLES:
            continue
        if row['Type'] != 'Text' or row['Language'] != 'zh' or not row['Title'].startswith(TITLES[key]):
            raise ValueError('catalog identity changed: ' + key)
        try:
            raw, evidence = fetch(key, folder)
        except ValueError as exc:
            failures[key] = str(exc)
            continue
        record = make_record('gutenberg', key, title=row['Title'], author=row['Authors'], language='zh',
                             category='prose_fiction', local_path=str((folder/f'{key}.txt').relative_to(ROOT)),
                             source_url='https://www.gutenberg.org/ebooks/' + key, bytes=len(raw),
                             file_sha256=evidence['sha256'], quality_tier='proofread', rights='Project Gutenberg historical text. Territorial and edition review pending.',
                             category_basis='Individually selected narrative edition. ' + row['Bookshelves'],
                             item_catalog_sha256=catalog_hash, mirror_url=evidence['url'], release_ready=False)
        received.append(record)
        print(key, row['Title'].splitlines()[0], flush=True)
        time.sleep(.3)
    out = corpus / 'manifests/gutenberg-zh-supplement.jsonl'
    # A failed download must not withdraw a previously admitted edition or
    # replace the old manifest with a partial result.
    previous = {row['id'] for row in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    new = {row['id'] for row in received}
    expected = {'gutenberg:' + key for key in TITLES if key not in existing}
    if previous - new or expected - new:
        atomic_json(folder/'latest-incomplete-attempt.json', {
            'catalog_sha256': catalog_hash, 'preserved_manifest': str(out),
            'missing': sorted(expected - new), 'failures': failures,
        })
        return 1
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in received), encoding='utf-8')
    tmp.replace(out)
    atomic_json(folder/'audit.json', {'catalog_sha256': catalog_hash, 'records':len(received), 'failures':failures})
    print(len(received), 'validated;', len(failures), 'failed')
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
