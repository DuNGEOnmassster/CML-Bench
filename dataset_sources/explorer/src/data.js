import { indexText } from "./readerText";

const ROOT = "/data/catalog/";
const shelf = new Map();
let manifest;
let apiMode = false;
let lastSearch;

async function fetchOK(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`读取资料失败（${response.status}）`);
  return response;
}

async function json(url, options) {
  return (await fetchOK(url, options)).json();
}

// Static hosts vary in whether their CDN automatically decompresses a gzip object.
async function packed(file) {
  const bytes = new Uint8Array(await (await fetchOK(ROOT + file)).arrayBuffer());
  if (bytes[0] !== 31 || bytes[1] !== 139) return JSON.parse(new TextDecoder().decode(bytes));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}

function shardRows(shard) {
  const key = shard.file;
  if (!shelf.has(key)) {
    const promise = packed(key).catch((error) => {
      shelf.delete(key);
      throw error;
    });
    shelf.set(key, promise);
    if (shelf.size > 24) shelf.delete(shelf.keys().next().value);
  }
  return shelf.get(key);
}

function record(row) {
  const item = Object.fromEntries(manifest.columns.map((key, index) => [key, row[index]]));
  item.quality_notice = manifest.quality_notes?.[item.id];
  item.quality_evidence = manifest.quality_evidence?.[item.id];
  item.provider_text_url = manifest.provider_originals?.[item.id];
  return item;
}

export async function loadBootstrap() {
  manifest = await json(ROOT + "manifest.json", { cache: "no-cache" });
  let summary = manifest.summary;
  try {
    const health = await json("/api/health", { cache: "no-store" });
    if (health.catalog === "ready") {
      const live = await json("/api/summary", { cache: "no-store" });
      summary = { ...live, online_chinese_fulltexts: summary.online_chinese_fulltexts };
      apiMode = true;
    }
  } catch {
    // Published Sites serve the complete versioned static catalog.
  }
  return {
    apiMode, fullCatalog: true, initialRecord: manifest.initialRecord,
    summary: { ...summary, pipeline: summary.segment_pipeline },
    sampleCount: manifest.total, details: {},
  };
}

function matchesSource(shard, selected) {
  if (!selected) return true;
  if (selected === "tcp_ecco_evans") return ["tcp_ecco", "tcp_evans"].includes(shard.source);
  return shard.source === selected;
}

async function search(shards, query, category) {
  const matches = [];
  // Bound concurrent requests even when a search spans all languages.
  for (let i = 0; i < shards.length; i += 8) {
    const batch = await Promise.all(shards.slice(i, i + 8).map(shardRows));
    for (const rows of batch) {
      for (const row of rows) {
        if (category && row[5] !== category) continue;
        if ([row[0], row[2], row[3]].some((v) => v?.toLowerCase().includes(query))) matches.push(row);
      }
    }
  }
  return matches;
}

export async function queryFullCatalog(filters, limit, offset) {
  if (apiMode) {
    const params = new URLSearchParams({ limit, offset });
    for (const field of ["q", "source", "language", "category"]) {
      if (filters[field]) params.set(field, filters[field]);
    }
    return json(`/api/records?${params}`, { cache: "no-store" });
  }
  const { source, language, category } = filters;
  const shards = manifest.shards.filter((s) => matchesSource(s, source)
    && (!language || s.language === language) && (!category || s.categories[category]));
  const query = (filters.q || "").trim().toLowerCase();
  if (query) {
    const key = JSON.stringify([query, source, language, category]);
    if (lastSearch?.key !== key) {
      const entry = { key, promise: search(shards, query, category) };
      lastSearch = entry;
      entry.promise.catch(() => { if (lastSearch === entry) lastSearch = null; });
    }
    const rows = await lastSearch.promise;
    return { total: rows.length, records: rows.slice(offset, offset + limit).map(record) };
  }
  const records = [];
  let total = 0;
  for (const shard of shards) {
    const count = category ? shard.categories[category] : shard.count;
    if (total + count > offset && total < offset + limit) {
      let rows = await shardRows(shard);
      if (category) rows = rows.filter((r) => r[5] === category);
      const from = Math.max(0, offset - total);
      records.push(...rows.slice(from, from + limit - records.length).map(record));
    }
    total += count;
  }
  return { records, total };
}

async function indexedRecord(id) {
  const source = id.split(":", 1)[0];
  for (const shard of manifest.shards) {
    if (shard.source !== source || id < shard.first || id > shard.last) continue;
    const found = (await shardRows(shard)).find((row) => row[0] === id);
    if (found) return record(found);
  }
  return null;
}

export async function loadRecord(id, _details, local) {
  const row = await indexedRecord(id);
  if (row?.detail_file) {
    const reading = await packed(row.detail_file);
    if (reading.validated_spans) {
      const chars = indexText(reading.body_text);
      reading.validated_segments = reading.validated_spans.map(([ordinal, sha256, start, end]) => ({
        ordinal, sha256, start, end, text: chars.slice(start, end),
        offset_basis: "whitespace-normalized source body",
      }));
      delete reading.validated_spans;
    }
    const scope = manifest.edition_scopes?.[id];
    if (scope) {
      reading.bibliographic_url ||= scope.source;
      reading.bibliographic_measure ||= scope.measure;
      reading.reviewed_edition_scope = scope.note;
    }
    return { ...row, ...reading };
  }
  if (local && !row?.quality_notice) {
    const result = await json(`/api/records/${encodeURIComponent(id)}`, { cache: "no-store" });
    return { ...result, quality_notice: row?.quality_notice };
  }
  return row ? { ...row, excerpts: [] } : null;
}
