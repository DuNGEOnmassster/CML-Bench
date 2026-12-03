// Python's source anchors count Unicode code points; browser strings index UTF-16 units.
export function indexText(text) {
  const supplementary = [];
  for (const match of text.matchAll(/[\u{10000}-\u{10FFFF}]/gu)) {
    supplementary.push(match.index - supplementary.length);
  }
  function offset(codePoint) {
    let lo = 0;
    let hi = supplementary.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (supplementary[mid] < codePoint) lo = mid + 1;
      else hi = mid;
    }
    return codePoint + lo;
  }
  return { length: text.length - supplementary.length, slice: (a, b) => text.slice(offset(a), offset(b)) };
}

export function readingLocation() {
  const params = new URL(window.location.href).searchParams;
  const kind = params.has('segment') ? 'segment' : params.has('excerpt') ? 'excerpt' : 'auto';
  const requested = Number(params.get(kind));
  return { id: params.get('record'), kind, index: Number.isSafeInteger(requested) && requested > 0 ? requested - 1 : 0 };
}

export function readingUrl(id, index = 0, kind = 'auto') {
  const url = new URL(window.location.href);
  url.searchParams.delete('segment');
  url.searchParams.delete('excerpt');
  if (id) {
    url.searchParams.set('record', id);
    if (kind !== 'auto') url.searchParams.set(kind, String(index + 1));
  } else {
    url.searchParams.delete('record');
  }
  return url;
}
