import tempfile
from pathlib import Path
import unittest
from dataset_sources.routing import next_route, complete


class RoutingTests(unittest.TestCase):
    def test_two_chinese_one_other_idempotence_and_documented_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'rotation.json'
            self.assertEqual(next_route(state)['preferred_language'], 'zh')
            self.assertFalse(state.exists())
            first = complete(state, 'one', 'zh', 'audit-one.json')
            self.assertEqual(complete(state, 'one', 'zh', 'audit-one.json'), first)
            self.assertEqual(next_route(state)['completed_runs'], 1)
            with self.assertRaises(ValueError): complete(state, 'two', 'other', 'audit-two.json')
            complete(state, 'two', 'other', 'audit-two.json', 'Chinese candidate quality uncertain')
            self.assertEqual(next_route(state)['preferred_language'], 'other')
            complete(state, 'three', 'other', 'audit-three.json')
            self.assertEqual(next_route(state)['preferred_language'], 'zh')
            with self.assertRaises(ValueError): complete(state, 'one', 'other', 'conflicting.json')
