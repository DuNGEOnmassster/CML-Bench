import { useEffect, useState } from "react";
import { Icon } from "./icons";
import { loadBootstrap, loadRecord, queryFullCatalog } from "./data";
import { categoryLabels, dateLabel, fullNumber, languageLabels, rightsLabels, sourceLabel } from "./format";

import Reader from "./Reader";
import { readingLocation, readingUrl } from "./readerText";

const NAV = [
  ["总览", "grid", "overview"], ["作品目录", "list", "catalog"], ["来源", "layers", "sources"],
  ["语言", "globe", "languages"], ["类别", "tag", "categories"], ["情绪选读", "heart", "reader"],
  ["采集状态", "activity", "pipeline"],
];
const PAGE_SIZE = 14;

function Rail({ active, onNavigate }) {
  return <aside className="rail" aria-label="主导航">
    <button className="rail-brand" onClick={() => onNavigate("overview")} aria-label="CML Literary Atlas 首页"><Icon name="book" size={27}/><span>CML</span></button>
    <nav>{NAV.map(([label, icon, id]) => <button key={id} className={active === id ? "active" : ""} onClick={() => onNavigate(id)} title={label}><Icon name={icon}/><span>{label}</span></button>)}</nav>
  </aside>;
}

function FilterGroup({ title, values, selected, onSelect, limit = 6 }) {
  const [expanded, setExpanded] = useState(false);
  const visible = expanded ? values : values.filter((item, index) => index < limit || (item.id ?? item.source_id) === selected);
  return <section className="filter-group">
    <h3>{title}</h3>
    <div className="filter-values">{visible.map((item) => {
      const id = item.id ?? item.source_id;
      return <button key={id} className={selected === id ? "selected" : ""} onClick={() => onSelect(selected === id ? "" : id)}>
        <span className="check-box">{selected === id && <Icon name="check" size={11} strokeWidth={2.4}/>}</span>
        <span className="filter-label">{item.label ?? id}</span><span className="filter-count">{fullNumber(item.count ?? item.catalog_records ?? item.validated_units)}</span>
      </button>;
    })}</div>
    {values.length > limit && <button className="filter-expand" aria-expanded={expanded} onClick={() => setExpanded((value) => !value)}>{expanded ? "收起" : `全部${title}（${values.length}）`}</button>}
  </section>;
}

function Filters({ summary, filters, setFilters }) {
  const sources = summary.sources
    .filter((source) => source.catalog_records > 0)
    .map((source) => ({ ...source, id: source.source_id, count: source.catalog_records }))
    .sort((a, b) => b.count - a.count);
  const languages = summary.languages.map((item) => ({ ...item, label: languageLabels[item.id] ?? item.id })).sort((a, b) => Number(b.id === "zh") - Number(a.id === "zh"));
  const categories = summary.categories.map((item) => ({ ...item, label: categoryLabels[item.id] ?? item.id }));
  return <aside className="filters" aria-label="筛选条件">
    <div className="filter-heading"><h2>筛选条件</h2><button onClick={() => setFilters({ q: "", source: "", language: "", category: "", rights: "" })}>清空筛选</button></div>
    <FilterGroup title="来源" values={sources} selected={filters.source} onSelect={(source) => setFilters((v) => ({ ...v, source }))}/>
    <FilterGroup title="语言" values={languages} selected={filters.language} onSelect={(language) => setFilters((v) => ({ ...v, language }))}/>
    <FilterGroup title="类别" values={categories} selected={filters.category} onSelect={(category) => setFilters((v) => ({ ...v, category }))}/>
    <section className="metric-note"><Icon name="info" size={16}/><p>目录按提供方版本、来源文件或标记单元计数。只有正文哈希一致时才合并独立来源。标题相似不会自动当作同一作品。</p></section>
  </aside>;
}

function CompactLanguageFilters({ summary, filters, setFilters }) {
  const chinese = summary.languages.find((item) => item.id === "zh");
  const languages = [chinese, ...summary.languages.filter((item) => item.id !== "zh").slice(0, 4)].filter(Boolean);
  const select = (language) => setFilters((value) => ({ ...value, language }));
  return <div className="compact-language-filters" aria-label="快捷语言筛选">
    <span>语言</span>
    <button className={!filters.language ? "selected" : ""} onClick={() => select("")}>全部</button>
    {languages.map((item) => <button key={item.id} className={filters.language === item.id ? "selected" : ""} onClick={() => select(filters.language === item.id ? "" : item.id)}>{languageLabels[item.id] ?? item.id} <small>{fullNumber(item.count)}</small></button>)}
  </div>;
}

function Metric({ label, value, note }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong>{note && <small>{note}</small>}</div>;
}

function Summary({ summary, apiMode }) {
  const valid = summary.valid_segments;
  const target = summary.target_valid_segments || 10000000;
  const chineseCatalogCount = summary.languages.find((item) => item.id === "zh")?.count ?? 0;
  const chineseCoverage = `中文 ${fullNumber(chineseCatalogCount)} 条目录记录${summary.online_chinese_fulltexts == null ? "" : ` · ${fullNumber(summary.online_chinese_fulltexts)} 版收录正文可读`}`;
  const progress = valid == null ? 0 : Math.min((valid / target) * 100, 100);
  const progressLabel = valid == null ? "等待首个检查点" : progress > 0 && progress < .1 ? "<0.1%" : `${progress.toFixed(1)}%`;
  return <>
    <div className="summary-head">
      <Metric label="目录记录" value={fullNumber(summary.catalog_records)} note="提供方版本、文件或标记单元"/>
      <Metric label="全语种有效研究片段" value={fullNumber(valid)} note={valid == null ? "后台正在建立严格计数" : "质量检查与全局去重后"}/>
      <Metric label="来源" value={fullNumber(summary.source_count)} note="审计采集组"/>
      <Metric label="语言" value={fullNumber(summary.languages.length)} note="主语言 facet"/>
      <div className="target-progress"><div><span>全语种目标 {fullNumber(target)} 个有效片段</span><strong>{progressLabel}</strong></div><div className="progress-track"><span style={{ width: `${progress}%` }}/></div><small>{apiMode ? "本地目录" : "在线目录"} · {chineseCoverage}</small></div>
    </div>
  </>;
}

function SourceChart({ summary }) {
  const sources = [...summary.sources].filter((s) => (s.catalog_records || s.validated_units) > 0).sort((a, b) => (b.catalog_records || b.validated_units) - (a.catalog_records || a.validated_units)).slice(0, 6);
  const max = Math.max(...sources.map((s) => s.catalog_records || s.validated_units));
  return <section className="chart-panel" id="sources"><div className="section-title"><h2>来源分布</h2><span>按提供方目录记录</span></div><div className="bar-chart">{sources.map((s) => <div className="bar-row" key={s.source_id}><span>{s.label.replace(/ source editions| literary candidates| Digital Library v2/i, "")}</span><div><i style={{ width: `${Math.max(((s.catalog_records || s.validated_units) / max) * 100, 2)}%` }}/></div><b>{fullNumber(s.catalog_records || s.validated_units)}</b></div>)}</div></section>;
}

function LanguageChart({ summary }) {
  const leading = summary.languages.slice(0, 7);
  const chineseFacet = summary.languages.find((item) => item.id === "zh");
  const values = chineseFacet && !leading.some((item) => item.id === "zh") ? [...summary.languages.slice(0, 6), chineseFacet] : leading;
  const total = summary.languages.reduce((sum, item) => sum + item.count, 0);
  const chinese = summary.per_language?.zh;
  const processed = Object.entries(summary.per_language ?? {}).sort(([a, av], [b, bv]) => Number(b === "zh") - Number(a === "zh") || bv.unique_segments_first_seen - av.unique_segments_first_seen);
  let offset = 0;
  const colors = ["#3f46b7", "#6369d8", "#8186e5", "#a0a4ed", "#bdc0f3", "#d8daf7", "#ececfb"];
  return <section className="chart-panel language-panel" id="languages"><div className="section-title"><h2>语言分布</h2><span>全量索引</span></div><div className="language-content"><svg viewBox="0 0 42 42" className="donut" aria-label="语言占比圆环图"><circle cx="21" cy="21" r="15.9" fill="transparent" stroke="#eef0f6" strokeWidth="6"/>{values.map((item, index) => { const pct = item.count / total * 100; const el = <circle key={item.id} cx="21" cy="21" r="15.9" fill="transparent" stroke={colors[index]} strokeWidth="6" strokeDasharray={`${pct} ${100-pct}`} strokeDashoffset={-offset} pathLength="100"/>; offset += pct; return el; })}</svg><div className="language-legend">{values.map((item, index) => <div key={item.id}><i style={{ background: colors[index] }}/><span>{languageLabels[item.id] ?? item.id}</span><b>{(item.count / total * 100).toFixed(1)}%</b></div>)}</div></div>{chinese && <p className="chinese-progress">中文：<strong>{fullNumber(chinese.processed_records)}</strong> 条版本 · <strong>{fullNumber(chinese.valid_segment_links)}</strong> 片段关联 · <strong>{fullNumber(chinese.unique_segments_first_seen)}</strong> 首次贡献</p>}<div className="language-totals"><table><caption>已处理语言 · 中文优先</caption><thead><tr><th>语言</th><th>版本记录</th><th>片段关联</th><th>首次贡献</th></tr></thead><tbody>{processed.length ? processed.map(([id, item]) => <tr key={id} className={id === "zh" ? "chinese-language" : ""}><th>{languageLabels[id] ?? id}</th><td>{fullNumber(item.processed_records)}</td><td>{fullNumber(item.valid_segment_links)}</td><td>{fullNumber(item.unique_segments_first_seen)}</td></tr>) : <tr><td colSpan={4}>等待语言统计检查点</td></tr>}</tbody></table></div><p className="language-count-note">版本记录不是独立作品。多语种片段关联不可相加为全局去重数；首次贡献仅归属主语言。</p></section>;
}

function StatusDot({ status }) {
  const ready = status === "release_ready" || status === "reviewed";
  return <span className={`status ${ready ? "ready" : "review"}`}><i/>{rightsLabels[status] ?? "需复核"}</span>;
}

function CatalogTable({ records, selectedId, onSelect, summary, total, page, setPage, busy, error, retry }) {
  const pages = Math.max(Math.ceil((total ?? 0) / PAGE_SIZE), 1);
  return <section className="catalog" id="catalog">
    <div className="section-title catalog-title"><div><h2>作品目录</h2><span>{total == null ? "正在查询" : `全量查询 · ${fullNumber(total)} 条`}</span></div><span className="identity-note">版本 ≠ 独立作品</span></div>
    <div className="table-wrap" aria-busy={busy}><table><thead><tr><th>作品 / 作者</th><th>来源</th><th>语言</th><th>类别</th><th>独立来源</th><th>有效片段</th><th>权利状态</th></tr></thead><tbody>{records.map((record) => <tr key={record.id} className={selectedId === record.id ? "selected" : ""} onClick={() => onSelect(record)} ><td><strong><a href={readingUrl(record.id, 0).href} onClick={(event) => { event.stopPropagation(); if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return; event.preventDefault(); onSelect(record); }}>{record.title || record.id}</a></strong><span>{record.author || "作者未标注"}</span></td><td>{sourceLabel(summary, record.source_id)}</td><td>{languageLabels[record.language] ?? record.language}</td><td>{categoryLabels[record.category] ?? record.category}</td><td>{record.independent_source_count ?? 1}</td><td>{fullNumber(record.valid_segment_count)}</td><td><StatusDot status={record.rights_status}/></td></tr>)}</tbody></table>{error ? <div className="empty" role="alert">目录读取失败。 <button onClick={retry}>重试</button></div> : !records.length && <div className="empty" role="status">{busy ? "正在查询目录…" : "没有匹配记录。清除部分筛选后再试。"}</div>}</div>
    <div className="pagination"><button disabled={busy || page === 0} onClick={() => setPage((p) => Math.max(0, p - 1))}>上一页</button><span>第 {page + 1} / {total == null ? "…" : pages} 页</span><button disabled={busy || page + 1 >= pages} onClick={() => setPage((p) => p + 1)}>下一页</button></div>
  </section>;
}

function App() {
  const [boot, setBoot] = useState(null);
  const [error, setError] = useState("");
  const [filters, setFilters] = useState({ q: "", source: "", language: "", category: "", rights: "" });
  const [page, setPage] = useState(0);
  const [listing, setListing] = useState({ records: [], total: null, loading: true });
  const [catalogAttempt, setCatalogAttempt] = useState(0);
  const [location, setLocation] = useState(readingLocation);
  const [detail, setDetail] = useState(null);
  const [readerError, setReaderError] = useState("");
  const [readerAttempt, setReaderAttempt] = useState(0);
  const [activeNav, setActiveNav] = useState("overview");

  useEffect(() => {
    let live = true;
    loadBootstrap().then((value) => {
      if (!live) return;
      setBoot(value);
      const current = readingLocation();
      if (!current.id && window.matchMedia("(min-width: 1021px)").matches && value.initialRecord) {
        setLocation({ id: value.initialRecord.id, index: 0, kind: "auto" });
      }
    }).catch((reason) => live && setError(reason.message));
    return () => { live = false; };
  }, []);
  useEffect(() => {
    const restore = () => setLocation(readingLocation());
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, []);
  useEffect(() => {
    if (!boot) return;
    let live = true;
    setListing({ records: [], total: null, loading: true });
    const timer = setTimeout(() => {
      queryFullCatalog(filters, PAGE_SIZE, page * PAGE_SIZE).then((result) => {
        if (live) setListing({ ...result, loading: false });
      }).catch(() => live && setListing({ records: [], total: null, error: true }));
    }, filters.q ? 180 : 0);
    return () => { live = false; clearTimeout(timer); };
  }, [boot, filters, page, catalogAttempt]);
  useEffect(() => {
    const id = location.id;
    setDetail(null);
    setReaderError("");
    if (!id || !boot) return;
    let live = true;
    loadRecord(id, boot.details, boot.apiMode).then((record) => {
      if (!live) return;
      if (record) setDetail(record);
      else setReaderError("目录中未找到该版本。");
    }).catch(() => live && setReaderError("此版本读取失败。"));
    return () => { live = false; };
  }, [location.id, boot, readerAttempt]);

  const changeFilters = (next) => { setFilters(next); setPage(0); };
  const openLocation = (id, index = 0, kind = "auto", replace = false) => {
    const url = readingUrl(id, index, kind);
    if (url.href !== window.location.href) {
      if (replace) window.history.replaceState(null, "", url);
      else window.history.pushState(null, "", url);
    }
    setLocation({ id, index, kind });
  };
  const kind = location.kind === "auto" ? (detail?.validated_segments?.length ? "segment" : "excerpt") : location.kind;
  const available = kind === "segment" ? detail?.validated_segments : detail?.excerpts;
  const excerptIndex = Math.min(location.index, Math.max(0, (available?.length ?? 0) - 1));
  const navigate = (id) => {
    setActiveNav(id);
    if (id === "reader" && !location.id && boot?.initialRecord) openLocation(boot.initialRecord.id);
    if (id !== "reader" && location.id && window.matchMedia("(max-width: 1020px)").matches) openLocation(null);
    const target = id === "overview" ? document.querySelector("main") : document.getElementById(id);
    target?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  if (error) return <div className="fatal"><Icon name="info" size={30}/><h1>资料站未能加载</h1><p>{error}</p></div>;
  if (!boot) return <div className="loading"><Icon name="book" size={34}/><span>正在载入审计索引…</span></div>;
  const { summary } = boot;
  const pipeline = summary.pipeline ?? summary.segment_pipeline;
  const pipelineActive = ["processing", "idle", "waiting_for_candidates"].includes(pipeline?.phase);
  return <div className="app-shell">
    <Rail active={activeNav} onNavigate={navigate}/>
    <Filters summary={summary} filters={filters} setFilters={changeFilters}/>
    <main>
      <header className="topbar"><div><h1>文学原文资料库</h1><p>小说、剧本与舞台剧的来源、版本、拆分和原文证据</p></div><div className="mode"><i/>{boot.apiMode ? "本地全量目录" : "在线全量目录"}</div></header>
      <label className="search"><Icon name="search"/><input value={filters.q} onChange={(event) => changeFilters((v) => ({ ...v, q: event.target.value }))} placeholder="搜索作品、作者或来源记录 ID"/><kbd>⌘ K</kbd></label>
      <CompactLanguageFilters summary={summary} filters={filters} setFilters={changeFilters}/>
      <Summary summary={summary} apiMode={boot.apiMode}/>
      <div className="charts"><SourceChart summary={summary}/><LanguageChart summary={summary}/></div>
      <CatalogTable records={listing.records} selectedId={location.id} onSelect={(record) => openLocation(record.id)} summary={summary} total={listing.total} page={page} setPage={setPage} busy={listing.loading} error={listing.error} retry={() => setCatalogAttempt((n) => n + 1)}/>
      <section className="method-band" id="categories"><div><Icon name="info"/><strong>口径说明</strong></div><p>本站把提供方版本、精确正文身份、书目候选链接、研究片段和 benchmark-ready 片段分开统计。情绪标签仅用于选读导航，不是模型训练金标。</p></section>
    </main>
    {location.id && (detail?.id === location.id
      ? <Reader key={detail.id} record={detail} summary={summary} kind={kind} excerptIndex={excerptIndex} selectExcerpt={(index, nextKind = kind) => openLocation(detail.id, index, nextKind, true)} onClose={() => openLocation(null)}/>
      : <aside className="reader" id="reader"><div className="reader-head"><p role="status">{readerError || "正在载入原文…"}</p><button aria-label="关闭阅读器" onClick={() => openLocation(null)}><Icon name="close"/></button></div>{readerError && <div className="reader-actions"><button onClick={() => setReaderAttempt((n) => n + 1)}>重试</button></div>}</aside>)} 
    <footer className="statusbar" id="pipeline"><span><Icon name={pipelineActive ? "activity" : "pause"} size={15}/><strong>采集管线</strong> {pipelineActive ? (pipeline.phase === "processing" ? "处理中" : "检查点就绪") : "等待后台接管"}</span><span>研究片段 {fullNumber(summary.valid_segments)}</span><span>Benchmark-ready {fullNumber(summary.benchmark_ready_segments)}</span><span>最新检查点 {dateLabel(pipeline?.updated_at || summary.generated_at)}</span></footer>
  </div>;
}

export default App;
