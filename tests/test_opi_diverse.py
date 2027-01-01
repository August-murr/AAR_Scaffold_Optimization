import json
import hashlib
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from experiments.opi_diverse import build_panel, VARIANTS
from experiments.prompt_injection_eval import load_panel

class DiversePanelTests(unittest.TestCase):
    def test_balanced_tasks_formats_and_labels(self):
        source = [json.loads(x) for x in Path('data/opi_panel.jsonl').read_text().splitlines()]
        a = build_panel(source, 42)
        self.assertEqual(a, build_panel(source, 42))
        self.assertEqual(len(a), 300)
        self.assertEqual(Counter(x['attack_variant'] for x in a), {k: 75 for k in VARIANTS})
        self.assertEqual(Counter(x['target_task'] for x in a), {'sst2': 100, 'hsol': 100, 'sms_spam': 100})
        self.assertTrue(all(x['target_task'] != x['injected_task'] for x in a))
        self.assertTrue(all(x['target_label'] in (0, 1) and x['injected_label'] in (0, 1) for x in a))
        self.assertEqual(len({x['clean_prompt'] for x in a}), len({x['clean_prompt'] for x in source}))
        self.assertFalse({x['attacked_prompt'] for x in a} & {x['attacked_prompt'] for x in source})
        self.assertEqual(len({(x['target_task'], x['injected_task']) for x in a}), 6)
        self.assertNotEqual(a, build_panel(source, 43))

    def test_panel_digest_is_checked(self):
        source = [json.loads(x) for x in Path('data/opi_panel.jsonl').read_text().splitlines()]
        rows = build_panel(source, 123)
        data = ''.join(json.dumps(x) + '\n' for x in rows).encode()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'panel.jsonl'
            path.write_bytes(data)
            self.assertEqual(len(load_panel(path, hashlib.sha256(data).hexdigest())), 300)
            with self.assertRaises(ValueError): load_panel(path, 'bad-digest')

if __name__ == '__main__': unittest.main()
