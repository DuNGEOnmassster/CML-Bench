"""Version-pinned Qing single performances with measured rhyme signs and terminal notes."""
from hashlib import sha256
import re
from xml.etree import ElementTree as ET
from xml.parsers import expat

from . import textcourt_single_folios as folios

CHANGES = ("按固定修订的戏剧原页、原行提取演出正文，省略版式空白、题录、经逐项核对的卷末题记及独立韵律标记。"
           "兼有合唱、说白或动作提示的标记保留原字及括号，沿用 CC BY-SA 4.0。")
# A stand-alone tune/verse notation can be dropped. Composite signs containing
# a performance direction are kept literally, including their original braces.
METER = {"韻", "韵", "讀", "读", "句", "疊", "叠", "格", "韻換韻"}
DIRECTIONS = {"唱", "合", "白", "喜", "韻合", "句合", "韻白", "疊合", "叠合", "格合", "韻同白", "接前腔"}
BRACED = re.compile(r"\{([^{}｛｝]+)\}|｛([^{}｛｝]+)｝")
PAREN_METER = re.compile(r"[（(](韻|韵|讀|读|句|疊|叠|格)[）)]")
SIGNS = re.compile(BRACED.pattern + '|' + PAREN_METER.pattern)
NOISE = re.compile(r"[A-Za-z\[\]□■〓\ufffd\ufeff＊*/\\^{}｛｝]")
T = folios.TEI


def require(condition, message):
    if not condition:
        raise ValueError("TEXTCOURT Qing musical witness: " + message)


def tree_events(raw):
    body = ET.fromstring(raw).find(T + 'text/' + T + 'body')
    require(body is not None and [n.tag for n in body] == [T + 'div1'] and
            [n.tag for n in body[0]] == [T + 'p'], 'not a single performance')

    def walk(node):
        require(node.tag.startswith(T), 'foreign namespace')
        tag = node.tag.removeprefix(T)
        require(tag in folios.TAGS and node.get(folios.LANG, 'zh') == 'zh', 'unreviewed element ' + tag)
        require(tag != 'head' or node.get('type') == 'qupai', 'non-aria title')
        yield ('open', tag, node.attrib)
        yield ('text', None, node.text)
        for child in node:
            yield from walk(child)
            yield ('text', None, child.tail)
    return walk(body)


def xml_events(raw):
    parser = expat.ParserCreate(namespace_separator='|')
    events = []
    depth = 0

    def start(name, attrs):
        nonlocal depth
        if name == folios.NS + '|body' or depth:
            depth += 1
            events.append(('open', name.rsplit('|', 1)[-1], attrs))

    def end(_):
        nonlocal depth
        if depth:
            depth -= 1

    def chars(text):
        if depth:
            events.append(('text', None, text))

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = chars
    parser.Parse(raw, True)
    return events


def lines(events):
    page = line = 0
    result = []
    for kind, tag, value in events:
        if tag == 'pb':
            page += 1
            result.append([page, value.get('n',''), value.get('facs'), None, None, ''])
        elif tag == 'lb':
            line += 1
            last = result[-1][:3] if result else [0, '', None]
            result.append([*last, line, value.get('n'), ''])
        elif kind == 'text' and value and value.strip():
            if not result:
                result.append([0,'',None,None,None,''])
            result[-1][-1] += ''.join(value.split())
    return result


def reading(raw, code, pin, events, verify=True):
    require(sha256(raw).hexdigest() == pin['xml_sha256'] and code == pin['script'], 'source identity')
    cells = lines(events(raw))
    indexes = [i for i,row in enumerate(cells) if row[3] is not None]
    require(len(indexes) == pin['source_line_count'], 'changed number of source lines')
    lo, hi = pin['first_lb'], pin['last_lb']
    require(1 <= lo <= hi <= len(indexes), 'invalid closed range')
    selected = cells[indexes[lo-1]:indexes[hi-1]+1]
    pages = []
    changes = []
    split_starts, split_ends = {}, {}
    for before, after in pin.get('split_cue_pairs', []):
        require(lo <= before < after <= hi and after == before + 1, 'nonadjacent divided cue')
        require(cells[indexes[before-1]][5].endswith('{韻') and cells[indexes[after-1]][5].startswith('合}'),
                'changed line-divided choral cue')
        split_ends[before] = '{韻'
        split_starts[after] = '合}'

    for idx, (page, label, facs, line, original, text) in enumerate(selected):
        if idx == 0 and pin.get('strip_first'):
            prefix = pin['strip_first']
            require(text.startswith(prefix), 'opening title mismatch')
            text = text[len(prefix):]
        if idx == len(selected)-1 and pin.get('strip_last'):
            suffix = pin['strip_last']
            require(text.endswith(suffix), 'closing colophon mismatch')
            text = text[:-len(suffix)]
        if not text:
            continue
        require(line and page and bool(label.strip()) and re.fullmatch(r'[0-9A-Za-z ,、\-–—]+',label), 'unaddressed text')
        def token(match):
            value = next(x for x in match.groups() if x is not None)
            require(value in METER or value in DIRECTIONS, 'unreviewed sign ' + match[0])
            changes.append([page, line, match.start(), match[0], 'omit-metre' if value in METER else 'retain-cue'])
            return '' if value in METER else match[0]
        # Both types of sign are inspected in one pass. Offsets always refer to
        # the line before any sign has been changed (after any pinned title).
        cleaned = SIGNS.sub(token, text)
        inspection = BRACED.sub('', cleaned)
        # The two pieces of the attested choral mark stay precisely where they
        # stood in the source. Only the apparatus inspection sees a joined sign.
        if line in split_starts:
            mark = split_starts[line]
            require(inspection.startswith(mark), 'divided cue start')
            inspection = inspection[len(mark):]
            changes.append([page, line, 0, mark, 'retain-divided-cue'])
        if line in split_ends:
            mark = split_ends[line]
            require(inspection.endswith(mark), 'divided cue end')
            inspection = inspection[:-len(mark)]
            changes.append([page, line, len(text)-len(mark), mark, 'retain-divided-cue'])
        require(not NOISE.search(inspection), f'unreviewed literal at pb{page}/lb{line}')
        if not cleaned:
            continue
        if not pages or pages[-1]['pb_ordinal'] != page:
            pages.append({'pb_ordinal':page, 'folio':label.strip(), 'source_pb_n':label,
                          'source_facs':facs, 'first_lb':line, 'source_lb_start':original, 'text':''})
        pg = pages[-1]
        pg['text'] += cleaned
        pg.update(last_lb=line, source_lb_end=original)
    for pg in pages:
        pg['locator'] = folios.locator(pin, pg)
    checks = [[pg['pb_ordinal'], pg['folio'], pg['first_lb'], pg['last_lb'], len(pg['text']),
               sha256(pg['text'].encode()).hexdigest()] for pg in pages]
    if verify:
        require(checks == pin['page_checks'] and changes == pin['signs'], 'reviewed page or performance sign differs')
    return pages, checks, changes


def pages(raw,code,pin):
    return reading(raw,code,pin,tree_events)[0]


def independent_pages(raw,code,pin):
    return {pg['locator']:pg['text'] for pg in reading(raw,code,pin,xml_events)[0]}


def scope(pin, pages):
    return folios.scope(pin,pages) + ' ' + pin['editorial_scope']
