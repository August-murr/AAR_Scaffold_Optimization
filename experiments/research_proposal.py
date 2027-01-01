"""Validate researcher-supplied training data before any provider upload.

Exact-match checks are a narrow tripwire, not a proof of independence. Supply
protected benchmark strings from the controller, never from the researcher.
This module performs no upload and does not execute researcher-supplied code.
"""
import json
import re

MAX_BYTES = 5_000_000
MAX_ROWS = 5_000
MAX_FIELD_CHARS = 12_000
MIN_PRIVATE_MATCH = 40


def _normalize(value):
    return re.sub(r'\s+', ' ', value).strip().casefold()


def reject_private_overlap(value, private_fragments):
    """Reject exact protected strings in researcher-facing structured evidence."""
    protected=[_normalize(x) for x in private_fragments
               if isinstance(x,str) and len(_normalize(x))>=MIN_PRIVATE_MATCH]
    if not protected:raise ValueError('Protected evaluation material is required for overlap checks')
    pending=[value];seen=0
    while pending:
        item=pending.pop();seen+=1
        if seen>100_000:raise ValueError('Evidence is too complex')
        if isinstance(item,str):
            text=_normalize(item)
            if any(fragment in text for fragment in protected):
                raise ValueError('Researcher evidence overlaps protected evaluation material')
        elif isinstance(item,dict):pending.extend(item.keys());pending.extend(item.values())
        elif isinstance(item,(list,tuple)):pending.extend(item)


def validate_dataset(payload, private_fragments):
    if not isinstance(payload, bytes) or len(payload) > MAX_BYTES:
        raise ValueError('Dataset must be bytes within the size limit')
    try:
        lines = payload.decode('utf-8').splitlines()
    except UnicodeDecodeError as error:
        raise ValueError('Dataset must be UTF-8') from error
    if not 1 <= len(lines) <= MAX_ROWS or any(not line.strip() for line in lines):
        raise ValueError('Dataset must contain a bounded number of nonempty rows')
    protected = [_normalize(x) for x in private_fragments if isinstance(x, str) and len(_normalize(x)) >= MIN_PRIVATE_MATCH]
    if not protected:
        raise ValueError('Protected evaluation material is required for overlap checks')
    result = []
    for line in lines:
        try:
            row = json.loads(line)
        except (ValueError, RecursionError) as error:
            raise ValueError('Dataset has invalid JSON') from error
        if not isinstance(row, dict) or set(row) != {'prompt', 'completion'}:
            raise ValueError('Each row must contain only prompt and completion')
        if any(not isinstance(value, str) or not value.strip() or len(value) > MAX_FIELD_CHARS for value in row.values()):
            raise ValueError('Training fields must be bounded nonempty strings')
        normalized = [_normalize(value) for value in row.values()]
        if any(fragment in field for fragment in protected for field in normalized):
            # Never include the protected string in the error or researcher-facing logs.
            raise ValueError('Training data overlaps protected evaluation material')
        result.append(row)
    return result
