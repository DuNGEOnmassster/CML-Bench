import { useMemo, useRef, useState, useLayoutEffect } from "react";
import { categoryLabels, emotionLabels, fullNumber, languageLabels, rightsLabels, sourceLabel } from "./format";
import { Icon } from "./icons";
import { indexText, readingUrl } from "./readerText";

const PAGE_CHARS = 1400;

function SourcePassage({ record, excerpt, bodyIndex }) {
  const fullText = record.body_text;
  const source = fullText || excerpt?.context_text || "";
  const base = fullText ? 0 : excerpt?.context_start;
  const indexed = useMemo(() => bodyIndex ?? indexText(source), [source, bodyIndex]);
  const start = excerpt?.start - base;
  const end = excerpt?.end - base;
  const anchored = Boolean(source && Number.isSafeInteger(excerpt?.start) && Number.isSafeInteger(excerpt?.end) && Number.isSafeInteger(start) && Number.isSafeInteger(end) && start >= 0 && start < end && end <= indexed.length && indexed.slice(start, end) === excerpt.text);
  const focusPage = anchored ? Math.max(0, start - 160) : 0;
  const [page, setPage] = useState(null);
  const pageStart = page ?? focusPage;
  const pageEnd = Math.min(indexed.length, Math.max(pageStart + PAGE_CHARS, anchored && pageStart === focusPage ? end + 160 : 0));
  const visibleMark = anchored && end > pageStart && start < pageEnd;
  const markStart = Math.max(pageStart, start);
  const markEnd = Math.min(pageEnd, end);
  const frame = useRef(null);
  const mark = useRef(null);
  const sourceSlice = (from, to) => {
    const cuts = (record.unit_starts || []).filter(position => from <= position && position < to);
    if (!cuts.length) return indexed.slice(from, to);
    const pieces = [];
    let cursor = from;
    for (const position of cuts) {
      pieces.push(indexed.slice(cursor, position), <small className="reader-unit-break" key={position}>下一收录单元</small>);
      cursor = position;
    }
    return [...pieces, indexed.slice(cursor, to)];
  };
  useLayoutEffect(() => {
    if (!frame.current) return;
    frame.current.scrollTop = pageStart === focusPage && mark.current ? Math.max(0, mark.current.offsetTop - 32) : 0;
  }, [pageStart, focusPage, excerpt, source]);
  return <section className="source-pane" aria-label="原文">
    <header><h4>原文</h4><span>{fullText ? `本版正文 · ${fullNumber(indexed.length)} 字符` : source ? "选段上下文" : "来源版本"}</span></header>
    {source ? <>
      <div className="source-text" ref={frame} tabIndex="0" aria-label="原文阅读区">{visibleMark ? <>{sourceSlice(pageStart, markStart)}{record.unit_starts?.includes(markStart) && <small className="reader-unit-break">下一收录单元</small>}<mark ref={mark}>{indexed.slice(markStart, markEnd)}</mark>{sourceSlice(markEnd, pageEnd)}</> : sourceSlice(pageStart, pageEnd)}</div>
      <div className="body-pagination"><button aria-label="原文上一页" disabled={pageStart === 0} onClick={() => setPage(Math.max(0, pageStart - PAGE_CHARS))}>上一页</button>{anchored && <button onClick={() => { setPage(null); if (mark.current && frame.current) frame.current.scrollTop = Math.max(0, mark.current.offsetTop - 32); }}>定位选段</button>}<button aria-label="原文下一页" disabled={pageEnd >= indexed.length} onClick={() => setPage(pageEnd)}>下一页</button></div>
      {excerpt && !anchored && <p className="reader-notice">{excerpt.start == null ? "本段尚无已核实的原文位置。" : "选段与此版本的字符位置未能核对。"}</p>}
    </> : <p className="reader-notice">{record.provider_text_url ? <>本版可查阅牛津发布的电子原件。<a href={record.provider_text_url} target="_blank" rel="noreferrer">打开牛津原文（TEI XML） ↗</a></> : <>此版本尚未收录可展示的原文。{record.source_url && <a href={record.source_url} target="_blank" rel="noreferrer">前往来源阅读 ↗</a>}</>}</p>}
  </section>;
}

export default function Reader({ record, summary, excerptIndex, kind, selectExcerpt, onClose }) {
  const [expanded, setExpanded] = useState(false);
  const [notice, setNotice] = useState("");
  const bodyIndex = useMemo(() => record.body_text ? indexText(record.body_text) : null, [record.body_text]);
  const byKind = { segment: record.validated_segments ?? [], excerpt: record.excerpts ?? [] };
  const excerpts = byKind[kind];
  const excerpt = excerpts[excerptIndex];
  const emotions = [...new Set(excerpts.map((item) => item.emotion).filter(Boolean))];
  const choose = (index, nextKind = kind) => { setNotice(""); selectExcerpt(index, nextKind); };
  const rangeKnown = Number.isSafeInteger(excerpt?.start) && Number.isSafeInteger(excerpt?.end);
  const sourcePages = rangeKnown
    ? (record.source_ranges ?? []).filter(([start, end]) => end > excerpt.start && start < excerpt.end)
    : [];
  const firstSource = sourcePages[0]?.[2];
  const lastSource = sourcePages.at(-1)?.[2];
  const facsimile = record.source_id === "wikimedia_facsimile";
  const jumpToPassage = (event) => {
    event.preventDefault();
    const index = Number(new FormData(event.currentTarget).get("passage")) - 1;
    if (Number.isSafeInteger(index) && index >= 0 && index < excerpts.length) choose(index);
  };
  const copyCitation = async () => {
    const citation = `${record.title}${record.author ? ` — ${record.author}` : ""}. ${sourceLabel(summary, record.source_id)}. ${record.source_url || record.id}${rangeKnown ? ` [${excerpt.start}, ${excerpt.end})` : ""}. ${readingUrl(record.id, excerptIndex, kind)}`;
    try { await navigator.clipboard.writeText(citation); setNotice("引用已复制"); }
    catch { setNotice("请使用选段链接复制当前地址。"); }
  };
  return <aside className="reader" id="reader" aria-label="原文与选段对读">
    <div className="reader-head"><div><span>{categoryLabels[record.category] ?? record.category}</span><h2>{record.title || record.id}</h2><p>{record.author || "作者未标注"}</p></div><button aria-label="关闭阅读器" onClick={onClose}><Icon name="close"/></button></div>
    <div className="reader-byline"><span>{sourceLabel(summary, record.source_id)}</span><span>{languageLabels[record.language] ?? record.language}</span><span>{fullNumber(record.valid_segment_count)} 个有效片段</span></div>
    {(record.reviewed_edition_scope || record.edition_scope) && <p className="reader-notice">{record.reviewed_edition_scope || record.edition_scope}</p>}
    {record.bibliographic_url && <p className="reader-notice">{record.bibliographic_measure && !record.reviewed_edition_scope?.includes(record.bibliographic_measure) && <>书目著录 {record.bibliographic_measure}　</>}
      <a href={record.bibliographic_url} rel="noreferrer" target="_blank">查看书目依据</a></p>}
    {record.quality_notice && <p className="reader-notice"><strong>版本核查</strong>　{record.quality_notice}</p>}
    {record.quality_evidence?.length > 0 && <p className="reader-notice">{record.quality_evidence.map((url, i) =>
      <span key={url}><a href={url} target="_blank" rel="noreferrer">核查依据 {i + 1}</a>　</span>)}</p>}
    {record.reading_only_note && <p className="reader-notice">{record.reading_only_note}</p>}
    <div className="reader-section-title reading-heading"><h3>原文与高亮选段</h3>{excerpts.length > 0 && <span>选段 {excerptIndex + 1} / {excerpts.length}</span>}</div>
    {(byKind.segment.length > 0 || kind === "segment") && <div className="reading-modes" aria-label="选段类型">
      <button aria-pressed={kind === "segment"} onClick={() => choose(0, "segment")}>有效研究片段 <small>{fullNumber(byKind.segment.length)}</small></button>
      <button aria-pressed={kind === "excerpt"} disabled={!byKind.excerpt.length} onClick={() => choose(0, "excerpt")}>{facsimile ? "影印本选读" : "情绪选读"} <small>{fullNumber(byKind.excerpt.length)}</small></button>
    </div>}
    {!!emotions.length && <div className="emotion-tabs" aria-label="按情绪选择选段">{emotions.map((emotion) => <button key={emotion} className={excerpt?.emotion === emotion ? "active" : ""} aria-pressed={excerpt?.emotion === emotion} onClick={() => choose(excerpts.findIndex((item) => item.emotion === emotion))}>{emotionLabels[emotion] ?? emotion}</button>)}</div>}
    <div className="reading-comparison">
      <SourcePassage key={kind + excerptIndex} record={record} excerpt={excerpt} bodyIndex={bodyIndex}/>
      <section className="highlight-pane" aria-label="高亮选段"><header><h4>高亮选段</h4>{excerpt && <span>{emotionLabels[excerpt.emotion] ?? excerpt.emotion ?? "原文摘录"}</span>}</header>
        {excerpt ? <><blockquote key={kind + excerptIndex} tabIndex="0">{excerpt.text}</blockquote><footer>{rangeKnown ? `字符区间 [${fullNumber(excerpt.start)}, ${fullNumber(excerpt.end)})` : "字符位置待核对"}</footer></> : <p className="reader-notice">此版本暂无可展示的选段。</p>}
      </section>
    </div>
    <div className="reader-actions passage-actions">{excerpt && <><button disabled={excerptIndex === 0} onClick={() => choose(excerptIndex - 1)}>上一段</button><button className="primary" disabled={excerptIndex + 1 >= excerpts.length} onClick={() => choose(excerptIndex + 1)}>下一段 <Icon name="arrow" size={14}/></button></>}{kind === "segment" && excerpts.length > 1 && <form className="segment-jump" onSubmit={jumpToPassage}><input key={excerptIndex} type="number" name="passage" min="1" max={excerpts.length} required defaultValue={excerptIndex + 1} aria-label="有效研究片段序号"/><button>跳至此段</button></form>}<a href={readingUrl(record.id, excerptIndex, kind).href}>{excerpt ? "选段链接" : "文献链接"}</a></div>
    <div className="reader-actions"><button aria-expanded={expanded} onClick={() => setExpanded((v) => !v)}>{expanded ? "收起版本信息" : "版本与引用信息"}</button><button onClick={copyCitation}><Icon name="copy" size={14}/>复制引用</button><span role="status">{notice}</span></div>
    {expanded && <div className="provenance"><h3>版本信息</h3><dl><div><dt>提供方记录</dt><dd>{record.id}</dd></div><div><dt>独立来源</dt><dd>{record.independent_source_count ?? 1}</dd></div>{excerpt && <><div><dt>原文锚点</dt><dd>{rangeKnown ? `[${excerpt.start}, ${excerpt.end})` : "待核对"} {excerpt.offset_basis}</dd></div><div><dt>选段方法</dt><dd>{excerpt.method || (kind === "segment" ? "质量检查与去重" : "未标注")}</dd></div>{excerpt.sha256 && <div><dt>片段 SHA-256</dt><dd>{excerpt.sha256}</dd></div>}</>}<div><dt>正文 SHA-256</dt><dd>{record.normalized_body_sha256 || "未提供"}</dd></div><div><dt>权利说明</dt><dd>{record.rights || rightsLabels[record.rights_status] || "需逐项复核"}</dd></div></dl></div>}
    {(record.attribution || record.license_url || record.changes || record.atlas_license) && <section className="reader-credit" aria-label="署名与许可">
      <h3>署名与许可</h3>
      {record.attribution && <p>{record.attribution}</p>}
      {record.changes && <p><b>文本处理</b> {record.changes}</p>}
      {record.source_review && record.source_review !== record.reviewed_edition_scope && <p><b>本版收录范围</b> {record.source_review}</p>}
      {record.edition_review && <p><b>底本核查</b> {record.edition_review}</p>}
      {record.license_url ? <a href={record.license_url} target="_blank" rel="noreferrer">{record.atlas_license || "阅读许可条款"} <Icon name="external" size={12}/></a> : record.atlas_license && <p>{record.atlas_license}</p>}
      {record.provenance_url && <p><a href={record.provenance_url} target="_blank" rel="noreferrer">{record.source_id === "textcourt" || facsimile ? "逐页来源清单" : "逐卷来源清单"} <Icon name="external" size={12}/></a></p>}
      {record.source_id === "textcourt" && sourcePages.length > 0 && <p>
        <b>选段所在原页</b> {sourcePages.map(([, , url, folio, first, last, printedFirst, printedLast]) =>
          <span key={`${folio}-${first}-${last}`}><a href={url} target="_blank" rel="noreferrer">{folio || "未标页码"}（{printedFirst !== undefined ? "文档行序 " : "第 "}{first}–{last}{printedFirst !== undefined ? "" : " 行"}{printedFirst != null && printedLast != null && `，原标 ${printedFirst}–${printedLast}`}）</a>{" "}</span>)}
      </p>}
      {facsimile && sourcePages.length > 0 && <p><b>选段所在书影</b> {sourcePages.map(([start, , url, folio, title]) => <span key={start}><a href={url} target="_blank" rel="noreferrer">{title} · {folio}</a>{" "}</span>)}</p>}
      {!facsimile && record.source_id !== "textcourt" && firstSource && <p><a href={firstSource} target="_blank" rel="noreferrer">{firstSource === lastSource ? "本段原始出处" : "本段起始出处"} <Icon name="external" size={12}/></a>
        {lastSource !== firstSource && <>　<a href={lastSource} target="_blank" rel="noreferrer">本段结束出处 <Icon name="external" size={12}/></a></>}</p>}
      {record.usage_notice && <details><summary>电子原件使用说明</summary><p>{record.usage_notice}</p></details>}
      {record.original_url && <p>{facsimile ? <a href={record.original_url} target="_blank" rel="noreferrer">查看底本影印</a> : <a href={record.original_url} download>下载原始电子文本与完整许可</a>}</p>}
    </section>}
    <div className="reader-source"><div><span>作品身份</span><strong>{record.source_id === "harvard_dataverse_gdyfag" ? "提供方来源文件" : record.work_identity_status === "exact_body_link" ? "跨来源正文精确一致" : "仅提供方版本"}</strong></div>{record.source_url && <a href={record.source_url} target="_blank" rel="noreferrer">查看来源 <Icon name="external" size={14}/></a>}</div>
  </aside>;
}
