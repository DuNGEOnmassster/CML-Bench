"""Reconstruct complete, individually pinned theatrical acts inside Oxford excerpt editions."""
from hashlib import sha256
import re
from urllib.parse import quote

from .textcourt_qing_acts import INLINE, _events, _expat_events

CHANGES = ("据牛津固定节录本逐齣呈现原有唱白、曲牌及科介，以数字或干支原齣号标明范围。"
           "目录、拼音代码、题前韵部及经核实的重复卷名另列，省略一般曲律标记，"
           "保留底本的特殊唱法标记、异体字与标点。各齣独立切段，采用 CC BY-SA 4.0。")
METER = re.compile(r'[｛{](句|韻|讀|叠|疊|格)[}｝]')
CUES = re.compile(r'[｛{](叶|轉)[}｝]')

def require(value, message):
    if not value:
        raise ValueError('TEXTCOURT fixed excerpts: '+message)

def digest(value):
    return sha256(value.encode()).hexdigest()

def collect(events, pin):
    selected = pin['excerpt_units']
    stack=[]
    pb=lb=0
    page=original_lb=facs=act=active=None
    cells={}
    for kind,tag,value in events:
        if kind=='start':
            if tag=='div1' and stack[-2:]==['text','body']:
                act=value.get('n') if value.get('type')=='act' else None
            elif tag=='p' and stack[-3:]==['text','body','div1'] and act in selected:
                require(act not in cells,'ambiguous paragraph for '+act)
                cells[act]=[]
                active=act
            if 'body' in stack and tag=='pb':
                pb+=1
                page=value.get('n')
                facs=value.get('facs')
                original_lb=None
            elif 'body' in stack and tag=='lb':
                lb+=1
                original_lb=value.get('n')
            if active:
                require(tag in INLINE and (tag!='head' or value.get('type')=='qupai'),'unsupported in-unit markup '+tag)
            stack.append(tag)
        elif kind=='end':
            if tag=='p' and stack[-4:]==['text','body','div1','p']:
                active=None
            if tag=='div1' and stack[-3:]==['text','body','div1']:
                act=None
            stack.pop()
        elif active:
            compact=''.join(value.split())
            if compact:
                pos=(pb,page,facs,lb,original_lb)
                unit=cells[active]
                if unit and unit[-1][0]==pos:unit[-1][1]+=compact
                else:unit.append([pos,compact])
    require(list(cells)==list(selected),'selected unit identity or order changed')
    return cells

def render(raw,code,pin,events,check=True):
    require(pin['script']==code and sha256(raw).hexdigest()==pin['xml_sha256'],'fixed source mismatch')
    pages=[]
    for act,rows in collect(events(raw),pin).items():
        item=pin['excerpt_units'][act]
        full=''.join(text for _,text in rows)
        prefix=item['opening_rubric']
        suffix=item.get('trailing_volume_title','')
        require(full.startswith(prefix) and full.endswith(suffix) and digest(full)==item['paragraph_sha256'],
                'unverified source paragraph '+act)
        a,b=len(prefix),len(full)-len(suffix)
        # Mask only literal pinned music signs, allowing native markers to split a sign.
        omit=set()
        for m in METER.finditer(full,a,b):
            require(m.end()<=b,'music sign beyond performance')
            omit.update(range(*m.span()))
        clean=''.join(full[i] for i in range(a,b) if i not in omit)
        require(clean.startswith('(') and not re.search(r'[a-zA-Z{}｛｝□■�＊*/\\\[\]]',CUES.sub('',clean)),
                'unresolved inline material '+act)
        require(clean.startswith(item['opening_witness']) and clean.endswith(item['closing_witness']),
                'unverified performance boundary '+act)
        off=0
        unit=[]
        for (pb,label,facs,line,source_n),text in rows:
            value=''.join(full[i] for i in range(max(off,a),min(off+len(text),b)) if i not in omit)
            off+=len(text)
            if not value:continue
            require(pb and label and line and source_n is not None,'missing original leaf or line for '+act)
            if not unit or unit[-1]['pb_ordinal']!=pb:
                unit.append(dict(folio=label,pb_ordinal=pb,source_pb_n=label,source_facs=facs,
                                 first_lb=line,source_lb_start=source_n,source_first_lb_n=source_n,
                                 text='',break_before=not unit,excerpt_act=act))
            pg=unit[-1]
            pg.update(last_lb=line,source_lb_end=source_n,source_last_lb_n=source_n)
            pg['text']+=value
        require(''.join(pg['text'] for pg in unit)==clean,'source coverage '+act)
        for pg in unit:
            pg['locator']=(f"{pin['version_doi']} | TEI excerpt={quote(act,safe='-')} pb[{pg['pb_ordinal']}]"
                           f"@n={pg['folio']} lb[{pg['first_lb']}]-lb[{pg['last_lb']}]")
        pages.extend(unit)
    summary=[[pg['locator'],pg['source_lb_start'],pg['source_lb_end'],len(pg['text']),digest(pg['text'])] for pg in pages]
    if check:
        require(summary==pin['page_checks'],'page evidence mismatch')
    return pages,summary

def pages(raw,code,pin):
    return render(raw,code,pin,_events)[0]

def independent_pages(raw,code,pin):
    return {p['locator']:p['text'] for p in render(raw,code,pin,_expat_events)[0]}

def scope(pin,pages):
    return pin['excerpt_scope']+' 正文的页行链接同时保留文档行序、底本页码与原标行号。'
