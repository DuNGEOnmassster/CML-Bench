"""Inventory fixed OpenGuji versions and classify source/license/edition evidence offline.

Run once against a partial clone of the official book-text repository. Missing
manifest blobs are fetched from its origin in batches. Git objects and receipts
remain available across interrupted runs; no corpus records are modified.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlparse

from .worker import ROOT, atomic_json, utc

COMMIT = '5ae404c08d7bee37ee6f3629633b99419dd99106'
ORIGIN = 'https://github.com/open-guji/book-text.git'


def git(repo, *args, data=None, offline=False):
    env = dict(os.environ, GIT_NO_LAZY_FETCH='1') if offline else None
    return subprocess.check_output(
        ['git', '-c', 'core.quotePath=false', '--git-dir='+str(repo), *args],
        input=data, timeout=240, env=env,
    )


def audit(repo, output):
    if git(repo, 'remote', 'get-url', 'origin').decode().strip().removesuffix('.git') != ORIGIN.removesuffix('.git'):
        raise ValueError('expected official open-guji/book-text origin')
    output.mkdir(parents=True, exist_ok=True)
    tree = git(repo, 'ls-tree', '-rz', COMMIT)
    entries = {}
    for row in tree.split(b'\0'):
        if row:
            meta, name = row.split(b'\t', 1)
            entries[name.decode()] = meta.split()[2].decode()
    manifest_path = {oid: path for path, oid in entries.items()
                     if path.startswith(('Work/', 'Book/')) and path.endswith('/manifest.json')}
    hashes = list(manifest_path)
    progress = output / 'openguji-discovery-progress.json'
    records = []
    for i in range(0, len(hashes), 400):
        batch = hashes[i:i+400]
        request = ('\n'.join(batch)+'\n').encode()
        check = git(repo, 'cat-file', '--batch-check=%(objecttype)', data=request, offline=True).splitlines()
        missing = [oid for oid, result in zip(batch, check, strict=True) if result != b'blob']
        if missing:
            git(repo, '-c', 'fetch.negotiationAlgorithm=noop', 'fetch', '--no-write-fetch-head',
                '--no-tags', '--no-auto-maintenance', '--filter=blob:none', '--recurse-submodules=no',
                '--stdin', 'origin', data=('\n'.join(missing)+'\n').encode())
        blobs = git(repo, 'cat-file', '--batch', data=request, offline=True)
        start = 0
        for oid in batch:
            end = blobs.index(b'\n', start)
            obj, kind, length = blobs[start:end].decode().split()
            if obj != oid or kind != 'blob':
                raise ValueError('unexpected Git object ' + obj)
            raw = blobs[end+1:end+1+int(length)]
            start = end+int(length)+2
            path = manifest_path[oid]
            item = json.loads(raw)
            if path.split('/')[-2] != item['id']:
                raise ValueError('manifest ID and tree path disagree: '+path)
            for version in item.get('versions', []):
                key = version['key']
                parts = path.split('/')[:-1]+[key]
                folder = '/'.join(parts)+'/'
                chapters = version.get('chapters_total', 0)
                # The directory index determines reading order later. This structural
                # check only establishes that the declared numbered bodies exist.
                covers = isinstance(chapters, int) and chapters > 0 and all(
                    folder+f'{n:03}.md' in entries for n in range(1,chapters+1))
                source = version.get('source_url') or ''
                title = unquote(urlparse(source).path.split('/wiki/')[-1]).replace('_',' ') if '/wiki/' in source else None
                records.append({'work_id':item['id'], 'scope':parts[0], 'key':key,
                    'source_title_hint':title, 'kind':version.get('kind'), 'source':version.get('source'),
                    'source_url':source, 'license':version.get('license'), 'quality':version.get('quality'),
                    'chapters_total':chapters,'declared_chapter_files_present':covers,
                    'index_present':folder+'index.json' in entries, 'index_blob':entries.get(folder+'index.json'),
                    'folder':folder,'manifest_blob':oid,'manifest_sha256':hashlib.sha256(raw).hexdigest()})
        atomic_json(progress,{'phase':'inventorying','commit':COMMIT,'manifests_checked':i+len(batch),
                              'total_manifests':len(hashes),'versions_seen':len(records),'updated':utc()})
    result=output/'openguji-editions.jsonl'
    temp=result.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8') as out:
        for row in records:
            out.write(json.dumps(row,ensure_ascii=False)+'\n')
    temp.replace(result)
    report={'phase':'inventory_complete','updated':utc(),'commit':COMMIT,'repository':ORIGIN,
            'manifest_count':len(hashes),'versions':len(records),
            'license_counts':dict(Counter(str(r['license']) for r in records)),
            'structurally_complete_transcriptions_with_declared_CC':sum(
                r['kind']=='transcription' and r['quality']=='source' and r['declared_chapter_files_present']
                and r['index_present'] and r['license'] in ('CC BY-SA 4.0','CC0','CC0 1.0') for r in records),
            'inventory':str(result.relative_to(ROOT)) if result.is_relative_to(ROOT) else str(result),
            'inventory_sha256':hashlib.sha256(result.read_bytes()).hexdigest(),
            'net_new_segments_from_inventory':0,
            'note':'One row per provider version. A catalog entry or declared license does not establish narrative genre, usable content, original/digital rights or novelty.'}
    atomic_json(progress,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    base=ROOT/'dataset_sources/work/open-source-candidate-review'
    p.add_argument('--repo',type=Path,default=base/'open-guji.git')
    p.add_argument('--out',type=Path,default=base)
    args=p.parse_args()
    if not args.repo.exists():
        subprocess.run(['git','clone','--bare','--filter=blob:none','--depth=1',ORIGIN,str(args.repo)],check=True)
    print(json.dumps(audit(args.repo,args.out),ensure_ascii=False))


if __name__=='__main__':
    main()
