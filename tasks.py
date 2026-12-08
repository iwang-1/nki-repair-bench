"""Kernel tasks: a spec for the model, the input shapes to grade on, and a NumPy oracle."""

import numpy as np


def _softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# name: (spec, [input shapes per case], oracle, output shape from input shapes)
# The first case is shown to the model; the others are hidden to catch hard-coded sizes.
TASKS = {
    "add": (
        "out = a + b, element-wise. a, b, out are [N, M].",
        [[(256, 64)] * 2, [(300, 32)] * 2, [(64, 16)] * 2],
        lambda a, b: a + b,
        lambda s: s[0],
    ),
    "scaled_relu": (
        "out = relu(2 * a + b), element-wise. a, b, out are [N, M].",
        [[(384, 128)] * 2, [(130, 48)] * 2],
        lambda a, b: np.maximum(2 * a + b, 0),
        lambda s: s[0],
    ),
    "row_sum": (
        "out[i, 0] = sum over j of a[i, j]. a is [N, M], out is [N, 1].",
        [[(256, 200)], [(150, 64)]],
        lambda a: a.sum(axis=1, keepdims=True),
        lambda s: (s[0][0], 1),
    ),
    "col_sum": (
        "out[0, j] = sum over i of a[i, j]. a is [N, M] with M <= 128, out is [1, M].",
        [[(256, 64)], [(300, 32)]],
        lambda a: a.sum(axis=0, keepdims=True),
        lambda s: (1, s[0][1]),
    ),
    "rms_norm": (
        "out[i, j] = a[i, j] / sqrt(mean over j of a[i, j]**2 + 1e-6). a, out are [N, M].",
        [[(256, 128)], [(140, 256)]],
        lambda a: a / np.sqrt((a**2).mean(axis=1, keepdims=True) + 1e-6),
        lambda s: s[0],
    ),
    "softmax": (
        "out = softmax of a along each row (axis 1). a, out are [N, M].",
        [[(256, 128)], [(200, 64)]],
        _softmax,
        lambda s: s[0],
    ),
    "matmul": (
        "out = a @ b. a is [M, K], b is [K, N], out is [M, N], with N <= 512.",
        [[(128, 128), (128, 64)], [(256, 384), (384, 96)], [(200, 150), (150, 32)]],
        lambda a, b: a @ b,
        lambda s: (s[0][0], s[1][1]),
    ),
}


def make_case(name, i, seed=0):
    """Return (inputs, expected, zeroed output) for case i of a task."""
    _, cases, oracle, out_shape = TASKS[name]
    rng = np.random.default_rng(seed + i)
    inputs = [rng.standard_normal(s).astype(np.float32) for s in cases[i]]
    expected = oracle(*inputs).astype(np.float32)
    return inputs, expected, np.zeros(out_shape(cases[i]), np.float32)
