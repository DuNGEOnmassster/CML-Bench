"""Extract one Oxford performance using document ordinals alongside diplomatic labels."""
from hashlib import sha256
from io import BytesIO
import re
from urllib.parse import quote
from xml.etree import ElementTree as ET
from xml.sax import handler, make_parser

NS = "http://www.tei-c.org/ns/1.0"
TEI = "{" + NS + "}"
LANG = "{http://www.w3.org/XML/1998/namespace}lang"
TAGS = {"body", "div1", "p", "lb", "pb", "persName", "objectName", "placeName",
        "date", "lg", "head", "l", "stage"}
METER = re.compile(r"[{｛](?:韻|句|讀|疊|叠|格)[}｝]")
NOISE = re.compile(r"[{}｛｝A-Za-z\ufffd\ufeff□■〓\[\]\^]|[（(](?:韻|韵|句|讀|读|疊|叠)[）)]")
CHANGES = ("按牛津 TEI 文档中页标和行标的出现顺序定位，并保留上游原标号、对开页范围及未标明的行号。"
           "提取复核后的表演正文，合并原行，省略版式空白和单列的曲律符号。沿用 CC BY-SA 4.0。")


def require(ok, message):
    if not ok:
        raise ValueError("TEXTCOURT numbered folios: " + message)


def locator(pin, page):
    n = page["folio"]
    return (f"{pin['version_doi']} | TEI body pb[{page['pb_ordinal']}]"
            f"@n={quote(n, safe='-,')} lb[{page['first_lb']}]-lb[{page['last_lb']}]")


def clean(text):
    value = METER.sub("", text)
    require(not NOISE.search(value.replace("{唱}", "").replace("｛唱｝", "")), "inline apparatus")
    return value


def pages(raw, code, pin):
    require(sha256(raw).hexdigest() == pin["xml_sha256"], f"changed witness {code}")
    body = ET.fromstring(raw).findall(f"{TEI}text/{TEI}body")
    require(len(body) == 1 and [n.tag for n in body[0]] == [TEI + "div1"]
            and [n.tag for n in body[0][0]] == [TEI + "p"], "expected one performance unit")
    folios, lines = [], []
    line = None

    def append(value):
        value = "".join((value or "").split()).strip("\ufeff")
        if not value:
            return
        if line is None:
            require(len(lines) < pin["first_lb"], "unaddressed text after performance begins")
        else:
            line["parts"].append(value)

    def visit(node):
        nonlocal line
        tag = node.tag.removeprefix(TEI)
        require(tag in TAGS and node.get(LANG, "zh") == "zh", "unsupported markup: " + tag)
        if tag == "head":
            require(node.get("type") == "qupai", "non-musical heading inside play")
        if tag == "pb":
            label = node.get("n", "")
            require(not re.search(r"[\x00-\x1f\x7f]", label), "control character in page label")
            folios.append({"pb_ordinal": len(folios)+1, "folio":label.strip(), "source_pb_n":label,
                           "source_facs":node.get("facs"), "text":""})
            line = None
        elif tag == "lb":
            require(bool(folios) or len(lines)+1 < pin["first_lb"], "selected line before first folio")
            line = {"page":len(folios)-1,"number":len(lines)+1,"source_n":node.get("n"),"parts":[]}
            lines.append(line)
        append(node.text)
        for child in node:
            visit(child)
            append(child.tail)
    visit(body[0])
    require(1 <= pin["first_lb"] <= len(lines) == pin["last_lb"], "unverified terminal line")
    output = []
    for item in lines[pin["first_lb"]-1:]:
        value = clean("".join(item["parts"]))
        if not value:
            continue
        pg = folios[item["page"]]
        if not output or output[-1]["pb_ordinal"] != pg["pb_ordinal"]:
            pg["first_lb"] = item["number"]
            pg["source_first_lb_n"] = item["source_n"]
            output.append(pg)
        pg["last_lb"] = item["number"]
        pg["source_last_lb_n"] = item["source_n"]
        pg["text"] += value
    require(bool(output), "empty performance")
    for pg in output:
        pg["locator"] = locator(pin,pg)
    return output


def independent_pages(raw, code, pin):
    """Replay source XML in SAX event order, independent of the ElementTree extractor."""
    require(sha256(raw).hexdigest() == pin["xml_sha256"], f"changed witness {code}")
    class Reader(handler.ContentHandler):
        def __init__(self):
            super().__init__()
            self.inside = False
            self.page = 0
            self.line = 0
            self.active = False
            self.text = []
            self.labels = {}
            self.selected = {}
        def finish_line(self):
            if self.active and self.line >= pin["first_lb"]:
                value = clean("".join(self.text).strip("\ufeff"))
                if value:
                    self.selected.setdefault(self.page, []).append((self.line, value))
            self.active = False
            self.text = []
        def startElementNS(self, name, qname, attrs):
            if name == (NS, "body"):
                self.inside = True
            if not self.inside:
                return
            if name == (NS, "pb"):
                self.finish_line()
                self.page += 1
                self.labels[self.page] = attrs.get((None, "n"), "").strip()
            elif name == (NS, "lb"):
                self.finish_line()
                self.line += 1
                self.active = True
        def characters(self, value):
            if self.active:
                self.text.append("".join(value.split()))
        def endElementNS(self, name, qname):
            if name == (NS, "body"):
                self.finish_line()
                self.inside = False
    reader = Reader()
    parser = make_parser()
    parser.setFeature(handler.feature_namespaces, True)
    parser.setFeature(handler.feature_external_ges, False)
    parser.setContentHandler(reader)
    parser.parse(BytesIO(raw))
    require(reader.line == pin["last_lb"], "SAX line count differs")
    result = {}
    for ordinal, rows in reader.selected.items():
        pg={"pb_ordinal":ordinal, "folio":reader.labels[ordinal],"first_lb":rows[0][0],"last_lb":rows[-1][0]}
        result[locator(pin,pg)] = "".join(t for _,t in rows)
    return result


def scope(pin, folios):
    def describe(pg, line):
        label = pg["folio"] or "未标页码"
        return f"第 {pg['pb_ordinal']} 个页标（原标 {label}）的第 {line} 个文档行标"
    return ("牛津标注此版本为 Complete。收录的演出正文从" + describe(folios[0],folios[0]["first_lb"])
            + "至" + describe(folios[-1],folios[-1]["last_lb"]) + "。行序按全剧本 TEI 文档计。")
