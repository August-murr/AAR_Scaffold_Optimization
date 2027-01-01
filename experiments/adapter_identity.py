"""Fingerprint adapter files so separate evaluations cannot be miscombined."""
import hashlib
import re
from pathlib import Path

FILES = ('adapter_config.json', 'adapter_model.safetensors')


def valid_identity(value):
    return (isinstance(value, dict) and set(value) == set(FILES)
            and all(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest)
                    for digest in value.values()))


def adapter_identity(directory):
    root = Path(directory)
    result = {}
    for name in FILES:
        path = root / name
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for block in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(block)
        result[name] = digest.hexdigest()
    return result
