"""Metadata-only contract for the existing GameIR split; never opens images."""
from pathlib import Path
import re
from .common import read, sha

GAMEIR_PROFILE = 'gameir-full-validation-subset-v1'

def is_test_identity(value):
    return any(re.match(r'(?:(?:static|dynamic)[_-])?town0?5(?:$|[^a-z0-9])', part, re.I)
               for part in re.split(r'[\\/]', str(value)))

def inspect_manifest(path, expected_sha=None, expected_counts=None):
    path = Path(path)
    identity = sha(path)
    if expected_sha is not None and identity != expected_sha:
        raise ValueError('dataset manifest identity mismatch')
    raw = read(path)
    gameir = raw.get('schema') == 'gamesr.coverage-dataset.v1' and raw.get('profile') == GAMEIR_PROFILE
    if raw.get('scale') != 2 and not gameir:
        raise ValueError('Only paired x2 is implemented; GameIR requires its bound source profile')
    rows = raw.get('pairs')
    if not isinstance(rows, list) or not rows:
        raise ValueError('missing paired dataset rows')
    ids, paths = set(), {}
    counts = dict.fromkeys(('train', 'validation', 'test'), 0)
    for row in rows:
        if not isinstance(row, dict) or row.get('split') not in counts:
            raise ValueError('unknown dataset split')
        ident = row.get('id')
        if not isinstance(ident, str) or not ident or ident in ids:
            raise ValueError('missing or duplicate dataset IDs')
        ids.add(ident)
        split = row['split']
        counts[split] += 1
        for key in ('lr', 'hr'):
            value = row.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError('missing RGB path')
            if split != 'test' and any(is_test_identity(row.get(k, '')) for k in ('id', 'scene', 'lr', 'hr')):
                raise ValueError('Town05/test identity cannot enter train/validation')
            normalized = value.replace('\\', '/').casefold()
            if normalized in paths and paths[normalized] != ident:
                raise ValueError('RGB path shared across sample IDs')
            paths[normalized] = ident
    if expected_counts is not None and counts != expected_counts:
        raise ValueError('original split counts changed')
    if raw.get('counts') is not None and raw['counts'] != counts:
        raise ValueError('declared split counts disagree with rows')
    root = Path(raw.get('data_root', '.'))
    if not root.is_absolute():
        root = path.parent / root
    return raw, root, counts, identity
