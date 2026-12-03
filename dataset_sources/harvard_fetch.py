"""Retrieve checksum-pinned Harvard Dataverse candidate packages into the shared review cache."""
import argparse
import hashlib
import json
import os
import time
from threading import Event
import urllib.request
from urllib.error import HTTPError
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .worker import ROOT, atomic_json, utc

BASE = ROOT/'dataset_sources/work/harvard-zh-fiction'
CACHE = ROOT/'dataset_sources/work/open-source-candidate-review/harvard-vierthaler/files'
UPSTREAM_PAUSED = Event()


def upstream_pause(error):
    return isinstance(error, HTTPError) and error.code in (403,429) and urlsplit(error.geturl()).hostname=='dataverse.harvard.edu'


def matches(blob, item):
    return len(blob)==item['filesize'] and hashlib.md5(blob).hexdigest()==item['md5']


def ranged_blob(url, item):
    block_size = 512 * 1024
    parts = []
    for start in range(0,item['filesize'],block_size):
        end = min(start+block_size,item['filesize'])-1
        last_error = None
        for _ in range(3):
            # An expired cached signed redirect can also serve a short range.
            fresh_url = url+'&dv_range='+str(start)+'&dv_request='+str(time.time_ns())
            req = urllib.request.Request(fresh_url, headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
            try:
                with urllib.request.urlopen(req,timeout=35) as response:
                    block=response.read()
                    if (response.status!=206 or response.getheader('Content-Range')!=f"bytes {start}-{end}/{item['filesize']}"
                            or len(block)!=end-start+1):
                        raise ValueError('incomplete or unexpected range')
                parts.append(block)
                break
            except (OSError,ValueError) as exc:
                if upstream_pause(exc):
                    UPSTREAM_PAUSED.set()
                    raise
                last_error=exc
        else:
            raise ValueError(f'range {start}-{end} incomplete: {last_error}')
    return b''.join(parts)


def fetch(item):
    target = CACHE/str(item['id'])
    url = 'https://dataverse.harvard.edu/api/access/datafile/'+str(item['id'])+'?format=original'
    receipt = {'id':item['id'],'url':url,'md5':item['md5'],'filesize':item['filesize']}
    for attempt in range(3):
        if target.exists() and matches(target.read_bytes(),item):
            return dict(receipt,status='verified_in_cache')
        if UPSTREAM_PAUSED.is_set():
            return dict(receipt,status='retry',error='provider_paused')
        try:
            if attempt==2:
                blob=ranged_blob(url,item)
            else:
                fresh_url=url+('&dv_request='+str(time.time_ns()) if attempt else '')
                req=urllib.request.Request(fresh_url,headers={'User-Agent':'CML Literary Atlas (research metadata verification)','Accept-Encoding':'identity'})
                with urllib.request.urlopen(req,timeout=35) as response:
                    blob=response.read(item['filesize']+1)
            if not matches(blob,item):
                raise ValueError('source size or MD5 mismatch')
            tmp=target.with_name(target.name+'.fetch-'+str(os.getpid()))
            tmp.write_bytes(blob)
            tmp.replace(target)
            return dict(receipt,status='verified_download')
        except (OSError,ValueError) as exc:
            error=str(exc)
            if upstream_pause(exc):
                UPSTREAM_PAUSED.set()
                break
            time.sleep(1+attempt)
    return dict(receipt,status='retry',error=error)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',default=2,type=int)
    args=parser.parse_args()
    catalog=json.loads((BASE/'catalog-export.json').read_text())['datasetVersion']['files']
    selected={r['file_id'] for r in json.loads((BASE/'atlas-title-comparison.json').read_text())['records'] if r.get('fiction_or_drama_candidate')}
    items=[r['dataFile'] for r in catalog if r['dataFile']['id'] in selected]
    CACHE.mkdir(parents=True,exist_ok=True)
    report={'updated':utc(),'dataset_version':'1.1','targeted':len(items),'verified':0,'retry':0,'records':[]}
    out=BASE/'candidate-acquisition.json'
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(fetch,item) for item in items]
        for job in as_completed(jobs):
            rec=job.result()
            report['records'].append(rec)
            report['verified' if rec['status']!='retry' else 'retry']+=1
            if len(report['records'])%10==0:
                report['updated']=utc()
                atomic_json(out,report)
    report['updated']=utc()
    atomic_json(out,report)
    print(json.dumps({k:v for k,v in report.items() if k!='records'}))


if __name__=='__main__':
    main()
