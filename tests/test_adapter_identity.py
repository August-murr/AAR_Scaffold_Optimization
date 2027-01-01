import tempfile
import unittest
from pathlib import Path
from experiments.adapter_identity import adapter_identity

class AdapterIdentityTests(unittest.TestCase):
    def test_hash_changes_and_missing_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root);(p/'adapter_config.json').write_text('{}');(p/'adapter_model.safetensors').write_bytes(b'a')
            first=adapter_identity(p)
            (p/'adapter_model.safetensors').write_bytes(b'b')
            self.assertNotEqual(first,adapter_identity(p))
            (p/'adapter_config.json').unlink()
            with self.assertRaises(FileNotFoundError):adapter_identity(p)

if __name__ == '__main__': unittest.main()
