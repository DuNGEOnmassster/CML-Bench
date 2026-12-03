import json
from pathlib import Path
import tempfile
import unittest
from dataset_sources.chinese_audit import audit, title_group
from dataset_sources.common import digest


class ChineseAuditTests(unittest.TestCase):
    def test_volume_link_is_only_a_candidate(self):
        self.assertEqual(title_group('粉妝樓1-10回'), title_group('粉妝樓11-20回'))
        self.assertEqual(title_group('紅樓夢第一卷'), '紅樓夢')

    def test_integrity_and_new_catalog_candidate_never_enqueued(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);corpus = root/'dataset_sources/work/corpus';(corpus/'manifests').mkdir(parents=True)
            body='故乡小说原文，叙事人物与对白保持。'*50
            raw=('*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n'+body+'\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***').encode()
            (corpus/'book.txt').write_bytes(raw)
            row={'gutenberg_id':1,'title':'测试第一卷','language':'zh','source_url':'https://www.gutenberg.org/ebooks/1','sha256':digest(raw),'selected_path':'book.txt','kind':'prose_fiction'}
            manifest=corpus/'manifests/gutenberg-selected.jsonl';manifest.write_text(json.dumps(row)+'\n')
            candidate=root/'candidates.jsonl';candidate.write_text(json.dumps({'candidate_id':'gutenberg:1','source_id':'gutenberg','subjects':'Chinese fiction'})+'\n')
            catalog=root/'catalog.csv';catalog.write_text('Text#,Title,Subjects,Language,Type,Authors\n2,新小说,Fiction,zh,Text,Author\n')
            r=audit(root,candidate,catalog)
            self.assertEqual(r['integrity_failures'],0);self.assertFalse(r['queue_modified'])
            self.assertEqual(r['new_chinese_candidates_not_admitted'][0]['candidate_id'],'gutenberg:2')
            self.assertIsNotNone(r['records'][0]['category_metadata'])
            (corpus/'book.txt').write_text('changed')
            self.assertEqual(audit(root,candidate)['integrity_failures'],1)
