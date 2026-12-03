"""Strict Chinese source provenance, re-derivation and isolated worker integration."""
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from dataset_sources import wikisource as ws, worker
from dataset_sources.explorer_data.build_catalog import iter_records, read_summary
from dataset_sources.worker_bootstrap import bootstrap


TEXT = '夜色渐深，行人仍在山路前行。他想起故乡的灯火，又担心朋友遭遇风雨。她问：“明日还能相见吗？”他说：“一定！”这场误会终于在黎明之前解开。' * 45


def response(title, revid, text):
    return {'query': {'pages': {'1': {'title': title, 'revisions': [
        {'revid': revid, 'slots': {'main': {'*': text}}}]}}}}


def fixture():
    plan = {'title': '虚构测试作品', 'author': '测试作者', 'kind': 'prose_fiction', 'language': 'zh-Hant',
            'work_key': 'fixture:work', 'edition': 'synthetic test only', 'index_title': 'Index:fixture.djvu',
            'work_revision': 1, 'index_revision': 2,
            'pages': [{'title': 'Page:fixture.djvu/2', 'revision': 3}, {'title': 'Page:fixture.djvu/3', 'revision': 4}],
            'audit': {k: 'synthetic fixture; not a production audit' for k in (
                'reviewer', 'reviewed_on', 'genre_evidence', 'completeness_evidence', 'original_rights_evidence',
                'edition_rights_evidence', 'attribution', 'boundary_review', 'cross_source_identity_review')}}
    plan['audit'].update(decision='accept_research', complete_work=True, contribution_license='CC-BY-SA-4.0',
                         scan_url='https://commons.wikimedia.org/wiki/File:fixture.djvu')
    saved = {'work': response(plan['title'], 1, '<pages index="fixture.djvu" from="2" to="3" />'),
             'index': response(plan['index_title'], 2, '{{:MediaWiki:Proofreadpage_index_template|Image=fixture.djvu}}'),
             'pages': [response(p['title'], p['revision'], '<noinclude><pagequality level="3" user="test"/>HEADER</noinclude>' +
                                '<noinclude>SECOND HEADER</noinclude>' + TEXT + '\n\n' + '繁體原文與简体字形保持不變，原句不改寫。' * 40 + '<noinclude>FOOTER</noinclude>') for p in plan['pages']]}
    return plan, saved


class WikisourceTests(unittest.TestCase):
    def test_end_to_end_offline_replay_global_dedup_offsets_and_language_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan, saved = fixture()
            receipt = ws.materialize(root, plan, saved)
            self.assertEqual(ws.materialize(root, plan, saved), receipt)
            ws.append_receipts(root, [receipt])
            ws.append_receipts(root, [receipt])
            records = list(iter_records(root))
            self.assertEqual(len(records), 1)
            catalog = root / 'catalog.sqlite'
            con = sqlite3.connect(catalog)
            con.execute('CREATE TABLE records(id TEXT,source_id TEXT,record_json TEXT)')
            con.execute('INSERT INTO records VALUES(?,?,?)', (records[0]['id'], 'wikisource', json.dumps(records[0])))
            con.commit(); con.close()
            with patch.object(worker, 'ROOT', root), patch('dataset_sources.worker_bootstrap.ROOT', root):
                config = worker.load_config()
                config.update(state_dir='state', stats_path='stats.json', queues=[])
                config['local_refresh'] = {'enabled': False}
                queue = root / 'queue.jsonl'
                self.assertEqual(bootstrap(catalog, queue, config)['queued'], 1)
                row = json.loads(queue.read_text())
                raw = ws.verify_row(row, root, config['max_asset_bytes'])
                blocks = worker.body_blocks(raw, row)
                self.assertNotIn('HEADER', ' '.join(b['text'] for b in blocks))
                self.assertEqual(len(blocks), 4)
                previous = {}
                by_locator = {b['locator']: b['text'] for b in blocks}
                for text, locators in worker.segment(blocks):
                    self.assertLessEqual(len(text), 2400)
                    self.assertEqual(text, ' '.join(by_locator[l['block']][l['start']:l['end']].strip() for l in locators))
                    for loc in locators:
                        self.assertIn('oldid=', loc['block'])
                        self.assertIn('#raw-', loc['block'])
                        self.assertEqual(loc['start'], previous.get(loc['block'], 0))
                        previous[loc['block']] = loc['end']
                self.assertEqual(previous, {b['locator']: len(b['text']) for b in blocks})
                db = worker.connect(root / 'state')
                try:
                    worker.enqueue(db, queue, config)
                    record = db.execute('SELECT * FROM records').fetchone()
                    added = worker.process_record(db, record, config)
                    self.assertGreater(added, 0)
                    self.assertEqual(worker.enqueue(db, queue, config)['inserted'], 0)
                    # A second provider rendering exactly these blocks must add zero global spans.
                    duplicate = dict(row, source_id='gutenberg', record_id='gutenberg:test-duplicate', rights_status='unreviewed', format='text', text_path='dup.txt')
                    (root / 'dup.txt').write_text('\n\n'.join(b['text'] for b in blocks))
                    duplicate['sha256'] = worker.sha((root / 'dup.txt').read_bytes())
                    duplicate['language'] = 'en; zh'
                    duplicate['languages'] = ['en', 'zh']
                    queue.write_text(json.dumps(duplicate) + '\n')
                    worker.enqueue(db, queue, config)
                    record = db.execute('SELECT * FROM records WHERE record_id=?', (duplicate['record_id'],)).fetchone()
                    self.assertEqual(worker.process_record(db, record, config), 0)
                    worker.snapshot(db, root / 'state', config, force_publish=True)
                    stats = json.loads((root / 'stats.json').read_text())
                    self.assertEqual(stats['per_language']['zh']['unique_segments_first_seen'], added)
                    self.assertEqual(stats['per_language']['zh']['processed_records'], 2)
                    self.assertEqual(stats['per_language']['en']['processed_records'], 1)
                    self.assertEqual(stats['per_language']['en']['unique_segments_first_seen'], 0)
                    self.assertGreater(sum(x['valid_segment_links'] for x in stats['per_language'].values()), added)
                    self.assertEqual(stats['benchmark_ready_segments'], 0)
                    self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
                finally:
                    db.close()

    def test_real_page319_keeps_narrative_and_exact_raw_offset(self):
        directory = Path(__file__).parent / 'fixtures/wikisource'
        raw = (directory / 'yao-page319.json').read_bytes()
        evidence = json.loads((directory / 'yao-page319.provenance.json').read_text())
        self.assertEqual(ws.digest(raw), evidence['raw_response_sha256'])
        source = ws.revision(json.loads(raw), evidence['title'], evidence['revision'])
        body, quality, offset = ws.page_body(source)
        self.assertEqual(quality, 4)
        self.assertIn('秋天的後半夜', body)
        self.assertEqual(source[offset:offset + len(body)], body)
        self.assertEqual(body, source[source.index('</noinclude>', source.index('</noinclude>') + 1) + len('</noinclude>'):source.rindex('<noinclude>')])
        self.assertNotIn('pagequality', body)
        with self.assertRaisesRegex(ValueError, 'unsupported_wikitext'):
            ws.paragraphs(body)

    def test_wrapper_ambiguity_cannot_hide_or_discard_narrative(self):
        header = '<noinclude><pagequality level="4"/></noinclude>'
        footer = '<noinclude></noinclude>'
        for source in (header + 'first' + footer + 'second' + footer,
                       header + '<noinclude>nested<noinclude>x</noinclude></noinclude>body' + footer,
                       header + 'body<noinclude>unclosed',
                       header + 'body' + footer + 'trailing',
                       'leading' + header + 'body' + footer,
                       header + '<noinclude><pagequality level="3"/></noinclude>body' + footer,
                       header + 'body<pagequality level="4"/>' + footer):
            with self.subTest(source=source), self.assertRaises(ValueError):
                ws.page_body(source)
        for level in ('0', '1', '2', '4" level="3'):
            with self.subTest(level=level), self.assertRaises(ValueError):
                ws.page_body('<noinclude><pagequality level="' + level + '"/></noinclude>body' + footer)
        source = header + '  <noinclude>title</noinclude>\n正文\n' + footer
        body, quality, offset = ws.page_body(source)
        self.assertEqual(body, '\n正文\n')
        self.assertEqual(source[offset:offset + len(body)], body)

    def test_missing_reordered_and_duplicate_pages_rejected(self):
        for mutate in ('missing', 'reordered', 'duplicate', 'revision'):
            with self.subTest(mutate=mutate):
                plan, saved = fixture()
                if mutate == 'missing': plan['pages'].pop()
                if mutate == 'reordered': plan['pages'].reverse()
                if mutate == 'duplicate': plan['pages'][1] = plan['pages'][0]
                if mutate == 'revision': plan['pages'][0]['revision'] = 999
                with self.assertRaises(ValueError): ws.derive(plan, saved)

    def test_low_quality_unknown_markup_notes_and_partial_ranges_rejected(self):
        plan, saved = fixture()
        for value in ('{{unknown|text}}', '<ref>modern note</ref>', '<section begin="a"/>text', '-{简体;繁體}-', '�'):
            broken = copy.deepcopy(saved)
            broken['pages'][0] = response(plan['pages'][0]['title'], 3, '<noinclude><pagequality level="3"/></noinclude>' + value + '<noinclude></noinclude>')
            with self.subTest(value=value), self.assertRaises(ValueError): ws.derive(plan, broken)
        for level in (0, 1, 2):
            with self.subTest(level=level), self.assertRaisesRegex(ValueError, 'not_proofread'):
                ws.page_body(f'<noinclude><pagequality level="{level}"/></noinclude>正文<noinclude></noinclude>')
        for main in ('<pages index="fixture.djvu" from="2" to="3" fromsection="x" />', 'unscanned direct text'):
            with self.subTest(main=main), self.assertRaises(ValueError): ws.transclusions(main)

    def test_raw_and_derivative_tampering_and_rights_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); plan, saved = fixture(); receipt = ws.materialize(root, plan, saved)
            row = dict(receipt, text_path=receipt['local_path'], format='tei_source_span')
            with self.assertRaises(ValueError): ws.verify_row(dict(row, release_ready=True), root, 30_000_000)
            for field in ('genre_evidence', 'edition_rights_evidence', 'cross_source_identity_review'):
                broken = copy.deepcopy(plan); broken['audit'].pop(field)
                with self.assertRaises(ValueError): ws.derive(broken, saved)
            tei = root / row['text_path']; original = tei.read_bytes(); tei.write_bytes(original + b' ')
            with self.assertRaisesRegex(ValueError, 'tei_mismatch'): ws.verify_row(row, root, 30_000_000)
            tei.write_bytes(original)
            page = root / receipt['snapshot_path'] / 'page-00000.json'; page.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'hash_or_size'): ws.verify_row(row, root, 30_000_000)

    def test_no_source_format_bypass_and_revision_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, 'ROOT', Path(tmp)):
            plan, saved = fixture(); receipt = ws.materialize(Path(tmp), plan, saved)
            row = dict(receipt, text_path=receipt['local_path'], format='text')
            with self.assertRaisesRegex(ValueError, 'audited_snapshot'): worker.validate_row(row, worker.load_config())
        with self.assertRaisesRegex(ValueError, 'title_mismatch'):
            ws.revision(response('wrong', 1, 'x'), 'expected', 1)
        with self.assertRaises(ValueError): ws.confined('/tmp/test-root', '../escape')

    def test_chinese_no_space_long_paragraph_and_mixed_language_attribution(self):
        self.assertEqual(worker.language_codes({'language': 'en; zho; zh-Hant'}), ['en', 'zh'])
        self.assertEqual(worker.language_codes({'language': 'chi'}), ['zh'])
        blocks = [{'locator': 'page1', 'text': TEXT}]
        spans = list(worker.segment(blocks))
        self.assertGreater(len(spans), 1)
        self.assertTrue(all(len(t) <= 2400 for t, _ in spans))
        self.assertEqual(''.join(t for t, _ in spans), TEXT)
        self.assertTrue(all(worker.quality(t, 500) is None for t, _ in spans[:-1]))


if __name__ == '__main__':
    unittest.main()
