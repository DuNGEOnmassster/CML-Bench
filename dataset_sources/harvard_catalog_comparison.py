"""Compare Dataverse v1.1 bibliography to the Atlas using title keys, never changing source text.

Run with OpenCC==1.1.9 in the discovery environment.
Neither matching titles nor distinct filenames establish edition or text identity.
"""
import csv
import hashlib
import json
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from opencc import OpenCC

from .worker import ROOT, atomic_json

WORK = ROOT / 'dataset_sources/work/harvard-zh-fiction'
CATALOG = ROOT / 'dataset_sources/work/corpus/explorer/catalog.sqlite'
ROMAN_FILE = 'RomanNamedFiles.tsv'
SCOPE = {'Vernacular Novels', 'Classical Novels', 'Unclassified Novels',
         'Short Stories (Duanpian xiaoshuo)', 'Drama', '小说', '演义'}


def title_key(text, converter):
    normalized = unicodedata.normalize('NFKC', converter.convert(text)).casefold()
    return ''.join(c for c in normalized if c.isalnum())


def preexisting_atlas_ids(db):
    # Exclude the editions that were first discovered via this deposit, including
    # when rerunning the crosswalk after these independent originals are admitted.
    manifest = ROOT/'dataset_sources/work/corpus/manifests/openguji-dataverse-final-fiction.jsonl'
    discovered = {json.loads(line)['id'] for line in manifest.read_text().splitlines()} if manifest.is_file() else set()
    metadata_only=ROOT/'dataset_sources/wikisource-reviewed-metadata.jsonl'
    if metadata_only.is_file():
        discovered.update('wikisource:'+json.loads(line)['key'] for line in metadata_only.read_text().splitlines())
    rows=db.execute("SELECT id,title,author,category FROM records WHERE language='zh' OR id='gutenberg:2090'")
    return [row for row in rows if row[0] not in discovered]


def compare():
    source = json.loads((WORK/'catalog-export.json').read_text())['datasetVersion']
    files = [row['dataFile'] for row in source['files']]
    roman_bytes = (WORK/ROMAN_FILE).read_bytes()
    assert hashlib.md5(roman_bytes).hexdigest() == next(f['md5'] for f in files if f['filename']==ROMAN_FILE)
    roman = {name:(title,genre) for name,title,genre in csv.reader(roman_bytes.decode('utf-8-sig').splitlines(),delimiter='\t')}
    converter = OpenCC('t2s')
    inventory = defaultdict(list)
    db = sqlite3.connect(f'file:{CATALOG}?mode=ro',uri=True)
    # 2090 has English as its primary language and Chinese as its second language.
    for rid,title,author,genre in preexisting_atlas_ids(db):
        inventory[title_key(title,converter)].append({'id':rid,'title':title,'author':author,'category':genre})
    db.close()
    rows = []
    groups = defaultdict(list)
    for item in files:
        name=item['filename']
        stem=Path(name).stem
        info={'file_id':item['id'],'url':item['pidURL'],'filename':name,'file_md5':item['md5']}
        if name.endswith('.tsv'):
            rows.append(dict(info,kind='source_metadata'))
            continue
        if stem.isascii():
            title,genre=roman.get(stem, ('','unresolved_roman_mapping'))
            author,era='', ''
        else:
            fields=stem.rsplit('_',3)
            if len(fields)==4:
                title,author,era,genre=fields
            else:
                title,author,era,genre=stem,'','','unresolved_filename'
        key=title_key(title,converter)
        matches=inventory.get(key,[]) if key else []
        rows.append(dict(info,kind='roman_named_text' if stem.isascii() else 'han_named_text',
                         stated_title=title,filename_attributed_author=author,filename_period=era,
                         deposit_genre=genre,fiction_or_drama_candidate=genre in SCOPE,
                         title_key=key,existing_atlas_title_matches=matches))
        if key:
            groups[key].append(item['id'])
    for row in rows:
        if row.get('title_key'):
            row['other_deposit_files_with_matching_title']=[n for n in groups[row['title_key']] if n!=row['file_id']]
        if row['file_id']==2795461 or row['filename']=='YiZhenQi.txt':
            row['known_work_context']={'work':'鴛鴦針','basis':'The Chinese-named file identifies itself as the first two volumes of this work; the roman-named file needs independent content comparison.',
                                       'possible_existing_work_versions':inventory.get(title_key('鴛鴦針',converter),[])}
    out=WORK/'atlas-title-comparison.json'
    counts=Counter(row['kind'] for row in rows)
    text_rows=[r for r in rows if r['kind']!='source_metadata']
    scope=[r for r in text_rows if r['fiction_or_drama_candidate']]
    summary={'all_files':len(rows),'by_kind':dict(counts),'atlas_versions_compared':sum(map(len,inventory.values())),
             'roman_named_with_resolved_title':sum(r['kind']=='roman_named_text' and bool(r['stated_title']) for r in text_rows),
             'literary_label_candidates':len(scope), 'candidates_with_existing_title':sum(bool(r['existing_atlas_title_matches']) for r in scope),
             'candidates_with_another_deposit_file_of_same_title':sum(bool(r.get('other_deposit_files_with_matching_title')) for r in scope),
             'distinct_matched_atlas_ids':len({a['id'] for r in scope for a in r['existing_atlas_title_matches']})}
    atomic_json(out,{'dataset_version':'1.1', 'basis':'Title discovery only; traditional-to-simplified conversion applies to title matching only. Admission, any new textual contribution, rights and printed-edition identity require independent evidence.','summary':summary,'records':rows})
    return summary


if __name__=='__main__':
    print(json.dumps(compare(),ensure_ascii=False))
