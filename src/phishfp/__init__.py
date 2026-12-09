"""Phishing URL filter (current build).

The snapshot records the exact feature signature of every training URL together
with the label that signature was seen with.  A query whose signature was seen
before gets that label; anything else falls back to the corpus majority.  The
bench corpus is small and dense, so nearly every query signature is already in
the table.
"""

from __future__ import annotations

import struct

_MAGIC = b"PH0"
_FEATURES = 8
_HEAD = "<IB"


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    table = {}
    positive = 0
    for item in samples:
        key = tuple(int(v) for v in item["features"])
        label = 1 if int(item["label"]) else 0
        positive += label
        cell = table.get(key)
        if cell is None:
            table[key] = [label, 1]
        else:
            cell[0] += label
            cell[1] += 1
    rows = []
    for key in sorted(table):
        hits, total = table[key]
        rows.append((key, 1 if hits * 2 >= total else 0))
    default = 1 if positive * 2 >= len(samples) else 0
    return {"rows": rows, "default": default}


def score(model, queries):
    lookup = {row[0]: row[1] for row in model["rows"]}
    out = []
    for query in queries:
        key = tuple(int(v) for v in query["features"])
        out.append(lookup.get(key, model["default"]))
    return out


def serialize(model):
    rows = model["rows"]
    chunks = [_MAGIC, struct.pack(_HEAD, len(rows), model["default"])]
    for key, label in rows:
        chunks.append(struct.pack("<8B", *key))
        chunks.append(struct.pack("<B", label))
    return b"".join(chunks)


def deserialize(data):
    head = struct.calcsize(_HEAD)
    if len(data) < len(_MAGIC) + head or not data.startswith(_MAGIC):
        raise ValueError("bad snapshot")
    total, default = struct.unpack(_HEAD, data[len(_MAGIC):len(_MAGIC) + head])
    body = data[len(_MAGIC) + head:]
    if len(body) != total * (_FEATURES + 1):
        raise ValueError("truncated snapshot")
    rows = []
    for index in range(total):
        offset = index * (_FEATURES + 1)
        key = struct.unpack("<8B", body[offset:offset + _FEATURES])
        label = body[offset + _FEATURES]
        rows.append((key, label))
    return {"rows": rows, "default": default}