from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def object_sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(value) + b'\n'
    if exclusive:
        with path.open('xb') as stream:
            stream.write(data)
    else:
        temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
        temporary.write_bytes(data)
        os.replace(temporary, path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def source_identity():
    root = Path(__file__).resolve().parents[2]
    paths = sorted(p for p in (root / 'src').rglob('*.py') if '__pycache__' not in p.parts)
    return object_sha({p.relative_to(root).as_posix(): sha(p) for p in paths})
