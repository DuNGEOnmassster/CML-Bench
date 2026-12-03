"""Find shared passages in Harvard candidate files and the active Chinese research index.

Matching 36-Han-character quotations after single-character script normalization is a
screen for reused text. Scores measure coverage of samples and approximate positions,
not identical editions, author attribution, rights, or new production segments.
"""
from collections import Counter, defaultdict
import json
import math
import re
import sqlite3
from pathlib import Path

from opencc import OpenCC

from .harvard_catalog_comparison import CATALOG, WORK, preexisting_atlas_ids
from .harvard_fetch import CACHE, matches
from .worker import ROOT, atomic_json, utc

HAN = re.compile(r'[\u3400-\u9fff\U00020000-\U0002ee5f]+')
ANCHOR = re.compile('[之不人一是在有来我其乃而他子于为将曰]')
PROBE = 36
BIN = 512


class Comparison:
    def __init__(self):
        self.converter = OpenCC('t2s')
        self.mapping = {}
        self.probes = defaultdict(set)
        self.totals = Counter()

    def normalize(self,text):
        han = ''.join(HAN.findall(text))
        for char in set(han):
            point = ord(char)
            if point not in self.mapping:
                self.mapping[point] = self.converter.convert(char)
        return han.translate(self.mapping)

    def sample(self,key,text,step):
        for pos in range(0,max(0,len(text)-PROBE+1),step):
            start = ANCHOR.search(text,pos,min(pos+128,len(text)-PROBE+1))
            if not start:
                continue
            probe = text[start.start():start.start()+PROBE]
            if key not in self.probes[probe]:
                self.probes[probe].add(key)
                self.totals[key]+=1

    def lookup(self,key,text):
        samples=defaultdict(set)
        bins=defaultdict(set)
        for anchor in ANCHOR.finditer(text,0,max(0,len(text)-PROBE+1)):
            pos=anchor.start()
            probe=text[pos:pos+PROBE]
            for other in self.probes.get(probe,()):
                if other!=key:
                    samples[other].add(probe)
                    bins[other].add(pos//BIN)
        def rank(other):
            hits=len(samples[other])
            return {'source_id':other,'distinct_probes_matched':hits,'reference_probes':self.totals[other],
                    'reference_probe_fraction':round(hits/self.totals[other],4),
                    'input_512_han_windows_with_match':len(bins[other]),
                    'input_window_fraction':round(len(bins[other])/max(1,math.ceil(len(text)/BIN)),4)}
        hits=sorted((rank(other) for other in samples if len(samples[other])>=2),
                    key=lambda h:(-h['input_512_han_windows_with_match'],-h['distinct_probes_matched']))
        return hits


def compare():
    search=Comparison()
    library=sqlite3.connect(f'file:{CATALOG}?mode=ro',uri=True)
    production=ROOT/'dataset_sources/work/pipeline/segments.sqlite3'
    db=sqlite3.connect(f'file:{production}?mode=ro',uri=True)
    ids=[r[0] for r in preexisting_atlas_ids(library)]
    existing=0
    for rid in ids:
        if not db.execute("SELECT 1 FROM records WHERE record_id=? AND state='complete'",(rid,)).fetchone():
            continue
        existing+=1
        rows=db.execute("SELECT s.text FROM record_segments r JOIN segments s ON r.segment_sha256=s.sha256 WHERE r.record_id=? ORDER BY r.ordinal",(rid,))
        for text, in rows:
            norm=search.normalize(text)
            search.sample(rid,norm,max(160,len(norm)//3))
    library.close()
    db.close()
    files=json.loads((WORK/'catalog-export.json').read_text())['datasetVersion']['files']
    official={r['dataFile']['id']:r['dataFile'] for r in files}
    candidates=[r for r in json.loads((WORK/'atlas-title-comparison.json').read_text())['records'] if r.get('fiction_or_drama_candidate')]
    texts={}
    pending=[]
    for row in candidates:
        rid=row['file_id']
        path=CACHE/str(rid)
        if not path.is_file():
            pending.append(rid)
            continue
        blob=path.read_bytes()
        if not matches(blob,official[rid]):
            pending.append(rid)
            continue
        norm=search.normalize(blob.decode('utf-8-sig'))
        texts[rid]=norm
        search.sample('harvard:'+str(rid),norm,max(240,len(norm)//360))
    results=[]
    for rid,text in texts.items():
        hits=search.lookup('harvard:'+str(rid),text)
        results.append({'file_id':rid,'normalized_han_length':len(text),
                        'atlas_matches':[h for h in hits if not h['source_id'].startswith('harvard:')][:8],
                        'deposit_matches':[h for h in hits if h['source_id'].startswith('harvard:')][:5]})
    summary={'compared_at':utc(),'active_atlas_edition_records':existing,'reference_samples_including_deposit':sum(search.totals.values()),
             'candidates':len(candidates),'verified_candidate_bodies_compared':len(texts),'pending_file_ids':pending,
             'files_with_at_least_50pct_input_windows_matching_one_atlas_version':sum(any(h['input_window_fraction']>=.5 for h in r['atlas_matches']) for r in results),
             'files_with_at_least_50pct_input_windows_matching_another_deposit_file':sum(any(h['input_window_fraction']>=.5 for h in r['deposit_matches']) for r in results)}
    atomic_json(WORK/'candidate-passage-comparison.json',{'method':__doc__,'probe_length_han':PROBE,'input_window_han':BIN,'summary':summary,'records':results})
    print(json.dumps({k:v for k,v in summary.items() if k!='pending_file_ids'}))


if __name__=='__main__':
    compare()
