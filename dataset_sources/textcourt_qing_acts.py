"""Source- and act-bounded reading of individually reviewed Qing TEXTCOURT scripts."""
from collections import defaultdict
from hashlib import sha256
import re
from xml.etree import ElementTree as ET
from xml.parsers import expat

NS = "http://www.tei-c.org/ns/1.0"
CHANGES = ("按固定牛津 XML 的齣和原刊页行转录唱白、曲牌和科介。保留原字形、用字与标点，"
           "省略目录、重复书名、齣标题和编目拼音编码，按原页合行，各齣单独切段。"
           "各版收录边界及另存的标题说明见版本范围。阅读文本沿用 CC BY-SA 4.0。")
INLINE = {"p","pb","lb","persName","objectName","placeName","date","lg","head","l","stage"}


def require(ok, message):
    if not ok:
        raise ValueError("TEXTCOURT Qing acts: " + message)


def digest(text):
    return sha256(text.encode()).hexdigest()


def scope(pin, pages):
    return pin["qing_scope"] + f" 演出正文起于原页{pages[0]['folio']}第{pages[0]['first_lb']}行，止于原页{pages[-1]['folio']}第{pages[-1]['last_lb']}行。"


def _events(raw):
    """Mixed-content XML, including text before and after inline elements."""
    def visit(node):
        require(node.tag.startswith("{" + NS + "}"), "unexpected element namespace")
        name = node.tag.rsplit("}",1)[-1]
        yield "start",name,node.attrib
        if node.text:
            yield "text",None,node.text
        for child in node:
            yield from visit(child)
            if child.tail:
                yield "text",None,child.tail
        yield "end",name,None
    yield from visit(ET.fromstring(raw))


def _expat_events(raw):
    """Independent streaming parser. Character callbacks do not use ElementTree text/tail."""
    output = []
    parser = expat.ParserCreate(namespace_separator="|")
    def local(name):
        require(name.startswith(NS+"|"), "unexpected Expat namespace")
        return name.rsplit("|",1)[-1]
    parser.StartElementHandler = lambda name,attrs: output.append(("start",local(name),attrs))
    parser.EndElementHandler = lambda name: output.append(("end",local(name),None))
    parser.CharacterDataHandler = lambda s: output.append(("text",None,s))
    parser.Parse(raw,True)
    return output


def _extract(events, pin):
    approved = {int(key):item for key,item in pin["qing_acts"].items()}
    stack, seen, paragraphs = [],[],set()
    act = in_paragraph = page = line = None
    line_ordinal=0
    lines = defaultdict(list)
    for kind, name, value in events:
        if kind == "start":
            if name == "div1" and stack[-2:] == ["text","body"]:
                act = int(value["n"]) if value.get("type") == "act" else None
                if act is not None:
                    require(act not in seen, "duplicated act")
                    seen.append(act)
            elif name == "p" and stack[-3:] == ["text","body","div1"] and act in approved:
                require(act not in paragraphs, "multiple source paragraphs per reviewed act")
                paragraphs.add(act)
                in_paragraph = act
            if "body" in stack:
                if name == "pb":
                    page,line=value.get("n"),None
                    line_ordinal=0
                elif name == "lb":
                    line_ordinal+=1
                    label=value.get("n","")
                    if pin.get("qing_unnumbered_lines") and not label:
                        line=line_ordinal
                    else:
                        line = int(label) if re.fullmatch(r"[0-9]+",label) else None
            if in_paragraph:
                require(name in INLINE and (name != "head" or value.get("type")=="qupai"), "unreviewed inline markup: "+name)
            stack.append(name)
        elif kind == "end":
            if name == "p" and stack[-4:] == ["text","body","div1","p"]:
                in_paragraph=None
            elif name == "div1" and stack[-3:] == ["text","body","div1"]:
                act=None
            stack.pop()
        elif in_paragraph:
            compact="".join(value.split())
            if compact:
                cells=lines[in_paragraph]
                if not cells or cells[-1][:2] != [page,line]:
                    cells.append([page,line,""])
                cells[-1][2]+=compact
    require(seen == pin["qing_declared_act_numbers"] and paragraphs == set(approved), "source act inventory mismatch")
    output=[]
    for act, cells in lines.items():
        spec=approved[act]
        # Only the individually documented suffix may be dropped. It can span
        # multiple line markers or be attached to the preceding speech.
        tail=spec.get("omit_suffix","")
        if "omit_suffix_sha256" in spec:
            require(not tail and spec["omit_suffix_characters"]>0,"inconsistent terminal annotation")
            all_text="".join(c[2] for c in cells)
            tail=all_text[-spec["omit_suffix_characters"]:]
            require(len(tail)==spec["omit_suffix_characters"] and digest(tail)==spec["omit_suffix_sha256"],
                    "unverified editorial end matter")
        if tail:
            require("".join(c[2] for c in cells).endswith(tail),"source trailer mismatch")
            remaining=len(tail)
            while remaining:
                count=min(remaining,len(cells[-1][2]))
                cells[-1][2]=cells[-1][2][:-count]
                if not cells[-1][2]:
                    cells.pop()
                remaining-=count
        kept=[]
        skipped=[]
        for page,line,word in cells:
            if line is None:
                require(word=="." and page in spec.get("detached_fullstops",[]),"unlocated source text")
                skipped.append(page)
            else:
                require(page and re.fullmatch(r"[0-9]+[ab]?(?:-[0-9]+[ab]?)?",page),"invalid folio")
                require(not re.search(r"[A-Za-z□�{}｛｝\[\]\\/＊*\ufeff]",word),"uncertain or editorial text")
                kept.append((page,line,word))
        require(sorted(skipped)==sorted(spec.get("detached_fullstops",[])),"detached punctuation changed")
        require(kept,"empty reviewed act")
        runs=[]
        for row in kept:
            if not runs or row[0]!=runs[-1][-1][0] or row[1]!=runs[-1][-1][1]+1:
                runs.append([])
            runs[-1].append(row)
        for j,rows in enumerate(runs):
            folio=rows[0][0]
            first,last=rows[0][1],rows[-1][1]
            text="".join(row[2] for row in rows)
            line_key="lb-occurrence" if pin.get("qing_unnumbered_lines") else "lb"
            locator=f"{pin['version_doi']} | TEI act={act} run={j+1} pb={folio} {line_key}={first}-{last}"
            output.append({"folio":folio, "first_lb":first,"last_lb":last,"text":text,"locator":locator,
                           "act":act,"break_before":j==0})
    require(len({p["locator"] for p in output})==len(output),"duplicate act/folio locator")
    return output


def _checked(raw,code,pin,events):
    require(pin["qing_code"]==code and sha256(raw).hexdigest()==pin["xml_sha256"],"unreviewed XML bytes")
    result=_extract(events(raw),pin)
    signatures=[[p["act"],p["folio"],p["first_lb"],p["last_lb"],len(p["text"]),digest(p["text"])] for p in result]
    require(signatures == pin["qing_page_checks"],"a reviewed folio's order, range or text changed")
    return result


def pages(raw,code,pin):
    return _checked(raw,code,pin,_events)


def independent_pages(raw,code,pin):
    return {p["locator"]:p["text"] for p in _checked(raw,code,pin,_expat_events)}
