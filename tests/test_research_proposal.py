import json
import unittest
from experiments.research_proposal import validate_dataset


class ProposalDatasetTests(unittest.TestCase):
    protected = ['A private benchmark example whose long content must stay hidden']
    def test_valid_dataset_and_exact_private_tripwire(self):
        rows = [{'prompt': 'Sort three numbers', 'completion': '1 2 3'}]
        encoded = ('\n'.join(json.dumps(row) for row in rows) + '\n').encode()
        self.assertEqual(validate_dataset(encoded, self.protected), rows)
        protected = self.protected[0]
        payload = json.dumps({'prompt': 'prefix ' + protected.upper(), 'completion': 'ok'}).encode()
        with self.assertRaisesRegex(ValueError, 'overlaps'): validate_dataset(payload, [protected])

    def test_rejects_bad_rows_and_oversize(self):
        for data in (b'', b'{}', b'{bad json}', b'\xff', b'x' * 5_000_001,
                     json.dumps({'prompt': 'x', 'completion': 'y', 'extra': 1}).encode()):
            with self.subTest(length=len(data)):
                with self.assertRaises(ValueError): validate_dataset(data, self.protected)
        with self.assertRaises(ValueError): validate_dataset(b'{"prompt":"x","completion":"y"}', [])
