"""Extract pinned complete performance units from scholarly court-play TEI witnesses."""
from hashlib import sha256
from xml.etree import ElementTree as ET
from xml.parsers import expat

NS = "http://www.tei-c.org/ns/1.0"
CHANGES = ("依牛津逐本 TEI 的原页、原行选取明代完整折、楔子或有明确起讫的表演场次。"
           "保留异体字、唱词、曲牌、角色与科介。省略题录、穿关、书尾题名和校记；"
           "不同选取单元分别切段。页内行号按 XML 中的换行标记顺序定位。")
UNCERTAIN = {"del", "add", "gap", "unclear", "supplied", "note", "choice", "foreign", "corr", "sic", "damage"}
TAGGED = {"stage", "head", "lg", *UNCERTAIN}


def digest(value):
    return sha256(value.encode()).hexdigest()


class Trace:
    """Track mixed text under each top-level division's paragraphs and its physical location."""
    def __init__(self):
        self.units = []
        self.stack = []
        self.marks = []
        self.body = False
        self.current = None
        self.paragraph = False
        self.page = None
        self.line = 0
        self.seen_pages = set()

    def start(self, tag, attrs):
        parent = self.stack[-1] if self.stack else None
        self.stack.append(tag)
        mark = None
        if tag == "body":
            self.body = True
        if self.body and tag == "pb":
            self.page = attrs.get("n")
            if not self.page or self.page in self.seen_pages:
                raise ValueError("Missing or duplicate physical page")
            self.seen_pages.add(self.page)
            self.line = 0
        if self.body and tag == "lb" and self.page:
            self.line += 1
        if self.body and parent == "body" and tag == "div1":
            self.current = {"division": len(self.units)+1, "kind":attrs.get("type"),
                            "n":attrs.get("n"), "pieces":[], "marks":[], "length":0}
            self.units.append(self.current)
        if parent == "div1" and tag == "p" and self.current is not None:
            self.paragraph = True
        if self.paragraph and tag in TAGGED:
            mark = (tag, self.current["length"])
        self.marks.append(mark)

    def data(self, value):
        if not self.paragraph or not value:
            return
        value = "".join(value.split())
        if not value:
            return
        u = self.current
        start = u["length"]
        u["pieces"].append((start, start+len(value), self.page, self.line, value))
        u["length"] += len(value)

    def end(self, tag):
        mark = self.marks.pop()
        if mark:
            self.current["marks"].append((mark[0], mark[1], self.current["length"]))
        self.stack.pop()
        parent = self.stack[-1] if self.stack else None
        if parent == "div1" and tag == "p":
            self.paragraph = False
        if parent == "body" and tag == "div1":
            self.current = None
        if tag == "body":
            self.body = False


def trace(raw, sax=False):
    t = Trace()
    if sax:
        parser = expat.ParserCreate(namespace_separator="|")
        parser.StartElementHandler = lambda tag, a: t.start(tag.removeprefix(NS+"|"), a)
        parser.CharacterDataHandler = t.data
        parser.EndElementHandler = lambda tag: t.end(tag.removeprefix(NS+"|"))
        parser.Parse(raw, True)
    else:
        def walk(node):
            tag = node.tag.removeprefix("{"+NS+"}")
            t.start(tag, node.attrib)
            t.data(node.text)
            for child in node:
                walk(child)
                t.data(child.tail)
            t.end(tag)
        walk(ET.fromstring(raw))
    for u in t.units:
        u["text"] = "".join(p[-1] for p in u["pieces"])
    return t.units


def rendered(raw, code, pin, sax):
    if sha256(raw).hexdigest() != pin["xml_sha256"]:
        raise ValueError("Source XML digest changed for "+code)
    divisions = trace(raw, sax=sax)
    result = []
    previous = (0, 0)
    for ordinal, choice in enumerate(pin["units"], 1):
        index, start, end = choice["division"], choice["start"], choice["end"]
        unit = divisions[index-1]
        if ((index, start) < previous or not 0 <= start < end <= unit["length"]
                or digest(unit["text"][start:end]) != choice["sha256"]):
            raise ValueError("Unverified performance unit "+code)
        previous = (index, end)
        if any(tag in UNCERTAIN and ((a < end and b > start) or a == b and start < a < end)
               for tag, a, b in unit["marks"]):
            raise ValueError("Editorial markup inside selection "+code)
        unit_pages = []
        for a, b, page, line, value in unit["pieces"]:
            if b <= start or a >= end:
                continue
            if not page or not line:
                raise ValueError("Missing physical locator inside selected unit "+code)
            if not unit_pages or unit_pages[-1]["folio"] != page:
                unit_pages.append(dict(folio=page, first_lb=line, last_lb=line, text="",
                                       break_before=not unit_pages and ordinal > 1))
            piece = unit_pages[-1]
            piece["last_lb"] = line
            piece["text"] += value[max(start-a, 0):min(b, end)-a]
        if not unit_pages:
            raise ValueError("Empty selected unit "+code)
        if "".join(p["text"] for p in unit_pages) != unit["text"][start:end]:
            raise ValueError("Source replay mismatch "+code)
        for p in unit_pages:
            p["locator"] = (f"{pin['version_doi']} | TEI div1[{index}] performance[{ordinal}] "
                            f"pb={p['folio']} lb={p['first_lb']}-{p['last_lb']}")
        result.extend(unit_pages)
    return result


def pages(raw, code, pin):
    return rendered(raw, code, pin, False)


def independent_pages(raw, code, pin):
    return {p["locator"]:p["text"] for p in rendered(raw, code, pin, True)}


def ming_scope(pin, pages):
    return ("本版选录"+pin["unit_scope"]+"。据固定版本逐页定位；原版其余演出或附录未计入本选本。"+pin.get("facsimile_note",""))


def changes(pin):
    forms = {u.get("form") for u in pin["units"]}
    if "连续完整唱白" in forms and len(forms) > 1:
        return CHANGES + "此外收录逐条核过角色科介起讫的连续完整发言，各选区单独切段。"
    if "连续完整唱白" in forms:
        return ("依牛津逐本 TEI 原页和原行选取连续唱白。每区从具名角色的完整科介开头，"
                "止于下一角色科介之前，仅收取连续且可辨识的完整发言。隔离含缺字、"
                "不可辨读或删补的整条发言，不跨选区拼接。保留原版异体字、唱词、曲牌和科介。")
    return CHANGES
