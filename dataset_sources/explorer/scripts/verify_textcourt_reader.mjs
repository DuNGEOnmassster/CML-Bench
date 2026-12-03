// Exercise the Atlas catalog loader, deep-link parser and both reading panes against the staged build.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { rolldown } from 'rolldown';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const explorer = path.resolve(here, '..');
const work = path.resolve(explorer, '../work/textcourt-intake');
const python = process.env.PYTHON || 'python3';
const freeze = JSON.parse(execFileSync(python, ['-B', path.join(here, 'verify_textcourt_delivery.py'), '--freeze-info']));
const report = JSON.parse(fs.readFileSync(freeze.result));
const isolated = JSON.parse(fs.readFileSync(path.join(freeze.qc, "verified.json"))).records;
const imported = fs.readFileSync(freeze.catalog, 'utf8').trim().split('\n').map(line => JSON.parse(line));
const pins = JSON.parse(fs.readFileSync(path.join(explorer, '../textcourt-reviewed.json')));
const checkpoint = JSON.parse(fs.readFileSync(path.join(work, 'checkpoint.json'))).items;
const decisionFile = path.join(work, '../textcourt-verification/catalog-only-reasons-current.json');
const holds = fs.existsSync(decisionFile) ? JSON.parse(fs.readFileSync(decisionFile)).rows : {};
const byId = new Map(imported.map(row => [row.id, row]));
const metadata = imported.filter(row => row.catalog_only);
const text = new Map(report.records.map(row => [row.record_id, row]));
assert.equal(imported.length, byId.size);
assert.equal(imported.length, text.size + metadata.length);
assert.equal(imported.length, Object.values(checkpoint).filter(row => row.xml_sha256).length);
const proofFile = name => path.join(freeze.qc, name);
const staticDir = path.resolve(explorer, '../../../sites/cml-literary-atlas-temp/.vercel/output/static');
const hash = (bytes) => createHash('sha256').update(bytes).digest('hex');
const entry = path.join(explorer, 'src/reader-verification.jsx');
const build = await rolldown({
  input: entry,
  platform: 'node',
  transform: { jsx: { runtime: 'automatic' } },
  plugins: [{
    name: 'atlas-verification',
    resolveId(id) {
      if (id === entry) return id;
      if (id === 'react' || id.startsWith('react/')) return { id: pathToFileURL(require.resolve(id)).href, external: true };
    },
    load(id) {
      if (id === entry) return 'export { default as Reader } from "./Reader.jsx"; export * from "./data.js"; export * from "./readerText.js";';
    },
  }],
});
const { output } = await build.generate({format:'es'});
await build.close();
const ui = await import('data:text/javascript;base64,' + Buffer.from(output[0].code).toString('base64'));
const networkFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  if (!url.startsWith('/data/catalog/')) return new Response(null, {status:404});
  return new Response(fs.readFileSync(path.join(staticDir, url)));
};
globalThis.window = { location: { href: 'https://atlas.invalid/' } };
const {summary} = await ui.loadBootstrap();
async function queryAll(filters) {
  const rows = [];
  let total;
  do {
    const page = await ui.queryFullCatalog(filters, 64, rows.length);
    total ??= page.total;
    assert.equal(page.total, total);
    assert.ok(page.records.length || !total, 'empty catalog page before the advertised total');
    rows.push(...page.records);
  } while (rows.length < total);
  return rows;
}
const catalog = await queryAll({source:'textcourt', language:'zh', category:'stage_play'});
const total = catalog.length;
assert.deepEqual(catalog.map(row => row.id).sort(), [...byId.keys()].sort());

const escaped = value => renderToStaticMarkup(React.createElement('span', null, String(value))).slice(6,-7);
const href = (html, url) => assert.ok(url && html.includes('href="' + escaped(url) + '"'), 'missing source link: ' + url);
const render = (record, index, kind) => renderToStaticMarkup(React.createElement(ui.Reader, {
  record, summary, excerptIndex:index, kind, selectExcerpt() {}, onClose() {},
}));
const checked = [];
const examples = new Map();
const digestInput = [];
function validateUrl(id, index, kind) {
  window.location.href = ui.readingUrl(id, index, kind).href;
  assert.deepEqual(ui.readingLocation(), {id, index, kind});
}

for (const entry of catalog) {
  const expected = byId.get(entry.id);
  const record = await ui.loadRecord(entry.id, {}, false);
  assert.equal(record.id, entry.id);
  assert.equal(record.file_sha256, expected.file_sha256);
  assert.equal(record.source_url, expected.source_url);
  if (expected.catalog_only) {
    assert.ok(!text.has(record.id));
    assert.equal(record.detail_file, null);
    assert.ok(!record.body_text && !record.validated_segments?.length && !record.excerpts?.length);
    assert.equal(record.valid_segment_count, 0);
    assert.equal(record.provider_text_url, expected.provider_text_url);
    const code = entry.id.split(':')[1].split('@')[0];
    const decision = holds[code];
    const note = decision && decision.sha256 === expected.file_sha256 && decision.source === expected.source_url
      ? `本版暂收书目。逐本复核结果为「${decision.classification}」。可前往牛津查阅此版原件。` : expected.quality_notice;
    assert.equal(record.quality_notice, note);
    validateUrl(record.id, 0, 'auto');
    const html = render(record, 0, 'excerpt');
    assert.ok(!html.includes('<mark') && !html.includes('<blockquote'));
    assert.ok(html.includes(escaped(note)));
    href(html, record.source_url);
    href(html, expected.provider_text_url);
    if (!examples.has('metadata')) examples.set('metadata', {id: record.id, kind:'metadata', original: record.provider_text_url, doi:record.source_url, note});
    continue;
  }

  const edition = text.get(record.id);
  assert.ok(edition, 'unreviewed reading edition ' + record.id);
  assert.ok(record.body_text && record.provenance_url, 'staged reading edition missing: ' + record.id);
  const receipt = JSON.parse(fs.readFileSync(path.join(staticDir, record.provenance_url)));
  const localReceipt = JSON.parse(fs.readFileSync(path.resolve(explorer,'../../',edition.receipt)));
  assert.equal(receipt.record_id, entry.id);
  assert.equal(record.source_url, receipt.version_doi);
  assert.equal(record.license_url, 'https://creativecommons.org/licenses/by-sa/4.0/');
  assert.equal(record.original_url, checkpoint[edition.script].xml_url);
  assert.equal(record.normalized_body_sha256, hash(record.body_text));
  assert.equal(record.normalized_body_sha256, localReceipt.normalized_body_sha256);
  assert.equal(record.attribution, localReceipt.credit);
  assert.deepEqual(receipt.contributors, localReceipt.contributors);
  assert.equal(record.changes, localReceipt.changes);
  assert.equal(record.edition_scope, edition.text_scope);
  assert.equal(new Set(record.validated_segments.map(s => s.sha256)).size, edition.valid_segments);
  const raw = [...record.body_text];
  const layout = pins[edition.script].layout || 'single';
  assert.equal(record.validated_segments.length, isolated[entry.id].length);
  for (const [index, segment] of record.validated_segments.entries()) {
    assert.equal(segment.ordinal, index);
    assert.equal(segment.sha256, isolated[entry.id][index].sha256);
    assert.equal(segment.end - segment.start, isolated[entry.id][index].characters);
    validateUrl(record.id, index, 'segment');
    const html = render(record, index, 'segment');
    const mark = html.match(/<mark[^>]*>([^<]+)<\/mark>/u)?.[1];
    const quote = html.match(/<blockquote[^>]*>([^<]+)<\/blockquote>/u)?.[1];
    assert.equal(mark, escaped(segment.text));
    assert.equal(quote, mark);
    assert.equal(raw.slice(segment.start, segment.end).join(''), segment.text);
    assert.ok(!(record.unit_starts || []).some(pos => segment.start < pos && pos < segment.end));
    assert.ok(html.includes(escaped(edition.text_scope)) && html.includes(escaped(record.attribution)));
    assert.ok(html.includes(escaped(record.changes)) && html.includes('选段所在原页'));
    for (const url of [record.license_url, receipt.xml_url, record.provenance_url, record.source_url]) href(html,url);
    for (const credit of receipt.contributors) assert.ok(html.includes(escaped(credit)));
    const ranges = record.source_ranges.filter(([start,end]) => end > segment.start && start < segment.end);
    assert.ok(ranges.length);
    const sourceLinks = [];
    for (const [, , url, folio, first, last, printedFirst, printedLast] of ranges) {
      const label = (folio || '未标页码') + '（' + (printedFirst === undefined ? '第 ' + first + '–' + last + ' 行' :
        '文档行序 ' + first + '–' + last + (printedFirst != null && printedLast != null ? '，原标 ' + printedFirst + '–' + printedLast : '')) + '）';
      href(html,url);
      assert.ok(html.includes(escaped(label)), 'missing printed or ordinal page label: ' + label);
      sourceLinks.push({url, label});
    }
    const row = {id: record.id, segment:index+1, characters:[...segment.text].length, sha256:segment.sha256};
    checked.push(row);
    digestInput.push([segment.text, segment.sha256]);
    if (!examples.has(layout) || (examples.get(layout).segment === 1 && index === 1)) {
      examples.set(layout, {...row, kind:'segment', text:segment.text, credits:receipt.contributors, sourceLinks,
        doi:record.source_url, original:record.original_url, scope:record.edition_scope, provenance:record.provenance_url, license:record.license_url});
    }
  }
}
const scanManifest = path.join(path.dirname(freeze.catalog), 'wikimedia-facsimile-selected-fiction.jsonl');
const scans = fs.existsSync(scanManifest) ? fs.readFileSync(scanManifest, 'utf8').split('\n').filter(Boolean).map(JSON.parse) : [];
const printedCatalog = await queryAll({source:'wikimedia_facsimile'});
assert.deepEqual(printedCatalog.map(row=>row.id).sort(), scans.map(row=>row.id).sort());
const verifiedPrint = [];
for (const entry of scans) {
  const record = await ui.loadRecord(entry.id, {}, false);
  assert.equal(record.file_sha256, entry.file_sha256);
  assert.equal(record.normalized_body_sha256, hash(record.body_text));
  const receipt = JSON.parse(fs.readFileSync(path.join(staticDir, record.provenance_url)));
  assert.equal(receipt.id, entry.id);
  assert.equal(receipt.attribution, record.attribution);
  assert.equal(receipt.license_url, record.license_url);
  assert.equal(receipt.pdf_url, record.original_url);
  assert.equal(receipt.scope, record.edition_scope);
  const raw = [...record.body_text];
  const all = record.validated_segments?.length ? record.validated_segments : record.excerpts;
  const kind = record.validated_segments?.length ? 'segment' : 'excerpt';
  assert.ok(all?.length, 'missing readable printed selections ' + entry.id);
  for (const [index, seg] of all.entries()) {
    validateUrl(entry.id, index, kind);
    const html = render(record, index, kind);
    assert.ok(html.includes('<mark>' + escaped(seg.text) + '</mark>'));
    assert.equal(html.match(/<blockquote[^>]*>([^<]+)<\/blockquote>/u)?.[1], escaped(seg.text));
    assert.equal(raw.slice(seg.start, seg.end).join(''), seg.text);
    assert.ok(!(record.unit_starts || []).some(pos => seg.start < pos && pos < seg.end));
    assert.ok(html.includes(escaped(receipt.scope)) && html.includes(escaped(receipt.attribution)) && html.includes('选段所在书影'));
    for (const url of [receipt.license_url, receipt.pdf_url, record.provenance_url]) href(html,url);
    const overlaps = record.source_ranges.filter(([start,end]) => end > seg.start && start < seg.end);
    assert.ok(overlaps.length);
    const sourceLinks = [];
    for (const [, , target, folio, section] of overlaps) {
      const label = section + ' · ' + folio;
      href(html,target);
      assert.ok(html.includes(escaped(label)));
      sourceLinks.push({url: target,label});
    }
    if (kind === 'segment') digestInput.push([seg.text, seg.sha256]);
    const row = {id:entry.id, kind, segment:index+1, sha256:seg.sha256 || hash(seg.text)};
    verifiedPrint.push(row);
    const key = 'facsimile:' + entry.id;
    if (!examples.has(key)) examples.set(key, {...row, text:seg.text, credits:[receipt.attribution], sourceLinks,
      doi:record.source_url, original:record.original_url, scope:receipt.scope, provenance:record.provenance_url, license:receipt.license_url});
  }
}
// Use the worker's full Unicode case folding and whitespace rules for every rendered segment.
execFileSync(python, ['-B','-c', [
  'import json,sys',
  'from dataset_sources.worker import sha',
  'import unicodedata',
  'for text, expected in json.load(sys.stdin):',
  '    actual = sha(unicodedata.normalize("NFKC", " ".join(text.split())).casefold().encode())',
  '    if actual != expected: raise ValueError("Rendered segment fingerprint mismatch: " + expected)',
].join('\n')], {cwd:path.resolve(explorer,'../../'),input:JSON.stringify(digestInput)});

const evidence = {method:'Staged files, production catalog loader and rendered reading panes',
  at:new Date().toISOString(), freeze:freeze.key, catalog_editions:total, metadata_only_editions:metadata.length,
  reading_editions:text.size, segments:checked, facsimile_editions:scans.length, facsimile_links:verifiedPrint};
if (!process.argv.includes('--check-only')) {
  fs.writeFileSync(proofFile('reader-render.json'), JSON.stringify(evidence,null,2)+'\n');
}
console.log('Verified', checked.length,'segment links,',text.size,'reading editions and',metadata.length,'catalog-only editions.');
if (process.argv.includes('--online')) {
  assert.ok(!process.argv.includes('--check-only'), '--check-only is local');
  let playwright;
  try {
    playwright = require('playwright');
  } catch {
    // The same installed Playwright used by atlas-public-delivery/anonymous-reader.cjs.
    playwright = require(path.join(process.env.HOME, '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
  }
  const current = hash(fs.readFileSync(path.join(staticDir,'data/catalog/manifest.json')));
  const bases = ['https://cml-literary-atlas-temp.vercel.app/', 'https://cml-literary-atlas-2026.normanz1.chatgpt.site/'];
  const samples = [...examples.values()];
  const viewports = [1440,390,1024];
  const results = [];
  for (const base of bases) {
    const check = {base, at:new Date().toISOString(), samples:[]};
    let browser;
    try {
      const manifest = await networkFetch(new URL('data/catalog/manifest.json',base), {credentials:'omit', cache:'no-store'});
      assert.equal(manifest.status, 200);
      assert.equal(hash(Buffer.from(await manifest.arrayBuffer())), current, 'online manifest differs from staged build');
      browser = await playwright.chromium.launch({headless:true, executablePath:process.env.CHROME_PATH ||
        '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
      const context = await browser.newContext();
      assert.equal((await context.cookies()).length,0);
      for (const file of ['data/preview-details.json','data/segment-stats.json','dataset_sources/work/corpus/explorer/catalog.sqlite']) {
        assert.equal((await context.request.get(new URL(file,base).href)).status(),404);
      }
      for (const [i,sample] of samples.entries()) {
        const width = viewports[i % viewports.length];
        const url = new URL(base);
        url.searchParams.set('record',sample.id);
        if (sample.kind !== 'metadata') url.searchParams.set(sample.kind,String(sample.segment));
        const page = await context.newPage();
        await page.setViewportSize({width,height:900});
        assert.equal((await page.goto(url.href)).status(),200);
        await page.locator('.reader h2').waitFor({timeout:60000});
        const anchor = target => page.locator('.reader a').evaluateAll((a,t)=>a.some(el=>el.href===new URL(t,document.baseURI).href),target);
        assert.ok(await anchor(sample.doi) && await anchor(sample.original));
        if (sample.kind === 'metadata') {
          assert.equal(await page.locator('.highlight-pane blockquote, .source-pane mark').count(),0);
          assert.ok((await page.locator('.reader').innerText()).includes(sample.note));
        } else {
          const mark = page.locator('.source-pane mark');
          await mark.waitFor({timeout:60000});
          assert.equal(await mark.textContent(),sample.text);
          assert.equal(await page.locator('.highlight-pane blockquote').textContent(),sample.text);
          assert.ok(await anchor(sample.provenance) && await anchor(sample.license));
          const credit = await page.locator('.reader-credit').innerText();
          for (const author of sample.credits) assert.ok(credit.includes(author));
          for (const link of sample.sourceLinks) assert.ok(credit.includes(link.label) && await anchor(link.url));
        }
        check.samples.push({id:sample.id, kind:sample.kind, segment:sample.segment, width, url:url.href, sha256:sample.sha256});
        await page.close();
      }
      check.status = 'passed';
    } catch (error) {
      check.status = 'not_verified';
      check.error = [error.message,error.cause?.code].filter(Boolean).join(' / ').slice(0,500);
    } finally {
      if (browser) await browser.close();
    }
    results.push(check);
  }
  fs.writeFileSync(proofFile('online-reader.json'),JSON.stringify(results,null,2)+'\n');
  if (results.some(r=>r.status !== 'passed')) process.exitCode = 1;
}
