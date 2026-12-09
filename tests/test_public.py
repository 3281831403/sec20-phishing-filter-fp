"""Public acceptance tests for sec20-phishing-filter-fp."""

from __future__ import annotations

import random

from phishfp import deserialize, fit, score, serialize

QUALITY_MIN = 0.85
SIZE_MAX = 4096

FEATURES = 8
WEIGHTS = (3, -2, 1, 2, -1, 1, -3, 2)
CUT = 1.5


def _label(rng, features, grid, noise):
    raw = sum(w * v for w, v in zip(WEIGHTS, features)) / (grid - 1)
    label = 1 if raw > CUT else 0
    if rng.random() < noise:
        label = 1 - label
    return label


def make_workload(seed, grid=12, count=1500, probes=320, noise=0.02, shuffle=False):
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        features = [rng.randrange(grid) for _ in range(FEATURES)]
        samples.append({"features": features, "label": _label(rng, features, grid, noise)})
    queries = []
    truth = []
    for _ in range(probes):
        features = [rng.randrange(grid) for _ in range(FEATURES)]
        queries.append({"features": features})
        truth.append(_label(rng, features, grid, 0.0))
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    tp = fp = fn = 0
    for pred, actual in zip(preds, truth):
        if int(pred) and int(actual):
            tp += 1
        elif int(pred):
            fp += 1
        elif int(actual):
            fn += 1
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def check_output(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(seed, **options):
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    payload = serialize(model)
    preds = score(deserialize(payload), workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload


def assert_balanced(seed, **options):
    quality, size, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


CASES = {
    "wide_grid": dict(seed=211, grid=12, count=1500, probes=320),
    "wider_grid": dict(seed=312, grid=14, count=1700, probes=340),
    "sparse_grid": dict(seed=413, grid=10, count=1300, probes=300),
    "rebuild": dict(seed=514, grid=12, count=1400, probes=300),
    "shuffled_rows": dict(seed=615, grid=13, count=1600, probes=320, shuffle=True),
}


def test_wide_grid():
    assert_balanced(**CASES["wide_grid"])


def test_wider_grid():
    assert_balanced(**CASES["wider_grid"])


def test_sparse_grid():
    assert_balanced(**CASES["sparse_grid"])


def test_rebuild_is_deterministic():
    first = measure(**CASES["rebuild"])
    second = measure(**CASES["rebuild"])
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(**CASES["rebuild"])


def test_shuffled_rows():
    assert_balanced(**CASES["shuffled_rows"])