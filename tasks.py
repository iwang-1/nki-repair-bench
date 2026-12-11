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
    "matmul_tn": (
        "out = a.T @ b. a is [K, M], b is [K, N], out is [M, N], with N <= 512.",
        [[(128, 128), (128, 64)], [(256, 200), (256, 96)], [(150, 130), (150, 32)]],
        lambda a, b: a.T @ b,
        lambda s: (s[0][1], s[1][1]),
    ),
    "linear_relu": (
        "out = relu(a @ b + c). a is [M, K], b is [K, N], c is [1, N] and is added to every row, "
        "out is [M, N], with N <= 512.",
        [[(128, 128), (128, 64), (1, 64)], [(200, 150), (150, 96), (1, 96)]],
        lambda a, b, c: np.maximum(a @ b + c, 0),
        lambda s: (s[0][0], s[1][1]),
    ),
    "swiglu": (
        "out = silu(a @ w1) * (a @ w2), where silu(x) = x / (1 + exp(-x)). a is [M, K], w1 and w2 are "
        "[K, N], out is [M, N], with N <= 512.",
        [[(128, 128), (128, 64), (128, 64)], [(200, 150), (150, 96), (150, 96)]],
        lambda a, w1, w2: (a @ w1) / (1 + np.exp(-(a @ w1))) * (a @ w2),
        lambda s: (s[0][0], s[1][1]),
    ),
    "layernorm": (
        "out[i, j] = (a[i, j] - mean_i) / sqrt(var_i + 1e-5), where mean_i and var_i are the mean and "
        "the (biased) variance of row i. a, out are [N, M].",
        [[(256, 128)], [(140, 256)]],
        lambda a: (a - a.mean(axis=1, keepdims=True)) / np.sqrt(a.var(axis=1, keepdims=True) + 1e-5),
        lambda s: s[0],
    ),
    "softmax_wide": (
        "out = softmax of a along each row (axis 1). a, out are [N, M] with M up to 2048.",
        [[(200, 600)], [(130, 1024)]],
        _softmax,
        lambda s: s[0],
    ),
    "causal_softmax": (
        "a is [N, N]. out[i, j] = exp(a[i, j]) / sum over k <= i of exp(a[i, k]) for j <= i, and 0 for "
        "j > i. (A softmax over each row that ignores everything to the right of the diagonal.)",
        [[(256, 256)], [(200, 200)]],
        lambda a: _softmax(np.where(np.tril(np.ones(a.shape, bool)), a, -np.inf)),
        lambda s: s[0],
    ),
    "row_argmax": (
        "out[i, 0] = the column index j of the largest a[i, j], as a float32 (the lowest index if there "
        "is a tie). a is [N, M] with M <= 512, out is [N, 1].",
        [[(256, 200)], [(150, 64)]],
        lambda a: a.argmax(axis=1)[:, None].astype(np.float64),
        lambda s: (s[0][0], 1),
    ),
    "cumsum": (
        "out[i, j] = sum over k <= j of a[i, k]. a, out are [N, M] with M <= 512.",
        [[(256, 200)], [(150, 64)]],
        lambda a: a.cumsum(axis=1),
        lambda s: s[0],
    ),
    "col_max": (
        "out[0, j] = max over i of a[i, j]. a is [N, M] with M <= 128, out is [1, M].",
        [[(256, 64)], [(300, 32)]],
        lambda a: a.max(axis=0, keepdims=True),
        lambda s: (1, s[0][1]),
    ),
    "col_l2_norm": (
        "out[i, j] = a[i, j] / sqrt(sum over i of a[i, j]**2 + 1e-6). a, out are [N, M] with M <= 128.",
        [[(256, 64)], [(300, 32)]],
        lambda a: a / np.sqrt((a**2).sum(axis=0, keepdims=True) + 1e-6),
        lambda s: s[0],
    ),
}
