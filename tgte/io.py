"""Crash-safe JSON artifacts and deterministic rollout seeds."""

import gzip
import hashlib
import json
import os
from pathlib import Path


def seed_for(*parts):
    return int.from_bytes(hashlib.blake2b(json.dumps(parts).encode(), digest_size=8).digest(), "little") % (
        2**63 - 1
    )


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=2, mtime=0)
    tmp.write_bytes(data)
    os.replace(tmp, path)


def load(path):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data)


def batched(rows, n):
    for i in range(0, len(rows), n):
        yield i, rows[i : i + n]
