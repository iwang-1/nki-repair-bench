"""Deterministic float32 stress cases added after the recorded study.

Each task gets a second random draw on a different shape and one or more
structured inputs. Keep the original strict checker intact for comparison.
"""

import numpy as np

# These names are also recorded in the audit and supplied in failure messages.
MATRIX = {"matmul", "matmul_tn", "linear_relu", "swiglu"}
SEED = 1729


def cases(name):
    """Yield (profile, shapes). All shapes obey the model's task specification."""
    if name in MATRIX:
        # Odd contraction, one tile plus a tail, then a near-empty final tile.
        def shapes(m, k, n):
            pair = [(k, m) if name == "matmul_tn" else (m, k), (k, n)]
            return pair + {"linear_relu": [(1, n)], "swiglu": [(k, n)]}.get(name, [])
        yield "second_seed", shapes(5, 131, 23)
        yield "basis", shapes(7, 257, 512)
    elif name == "causal_softmax":
        yield "second_seed", [(131, 131)]
        yield "future_peak", [(257, 257)]
        yield "finite_floor", [(129, 129)]
    elif name in ("add", "scaled_relu"):
        yield "second_seed", [(131, 37)] * 2
        yield "mixed_scale", [(257, 1)] * 2
    else:
        yield "second_seed", [(131, 37)]
        if name == "layernorm":
            yield "cancellation", [(129, 64)]
            yield "constant", [(3, 1)]
        elif name == "row_argmax":
            yield "late_ties", [(129, 512)]
        elif name in ("softmax", "softmax_wide"):
            yield "shifted_ties", [(9, 2048 if name == "softmax_wide" else 128)]
        elif name == "col_max":
            yield "finite_floor", [(257, 128)]
        elif name in ("rms_norm", "col_l2_norm"):
            yield "mixed_scale", [(257, 128)]
        elif name in ("row_sum", "col_sum", "cumsum"):
            yield "alternating", [(257, 128 if name == "col_sum" else 512)]
        else:
            raise ValueError(f"no stress profiles for task {name!r}")


def inputs(name, shapes, profile):
    """Generate inputs from the public profile name, independent of the oracle."""
    rng = np.random.default_rng(SEED)
    if profile == "second_seed":
        return [rng.standard_normal(shape).astype(np.float32) for shape in shapes]
    if profile == "basis":
        # Each output row selects one contraction index. Cover both sides of
        # tile boundaries without introducing any accumulation error.
        left = np.zeros((7, 257), np.float32)
        left[np.arange(7), [0, 1, 127, 128, 129, 255, 256]] = 1
        rest = [rng.integers(-8, 9, shape).astype(np.float32) / 4 for shape in shapes[1:]]
        return [left.T.copy() if name == "matmul_tn" else left, *rest]

    rows, cols = shapes[0]
    r, c = np.ogrid[:rows, :cols]
    if profile == "mixed_scale":
        axis = c if name == "col_l2_norm" else r
        scale = np.array([0, 2**-12, 1, 2**12], np.float32)[axis % 4]
        return [(rng.standard_normal(shape) * scale).astype(np.float32) for shape in shapes]
    if profile == "cancellation":
        # Both the mean (4096) and variance (1/64) are exactly representable.
        # Squaring before centering loses the variance at float32 precision.
        x = 4096 + ((r + c) % 2 * 2 - 1) / 8
    elif profile == "constant":
        x = np.full((rows, cols), 7)
    elif profile == "late_ties":
        x = np.full((rows, cols), -7)
        x[:, -1] = 0
        x[1::3, -2] = 0
        x[2::3, 127] = 0
    elif profile == "shifted_ties":
        x = np.broadcast_to((r - 4) * 1024, (rows, cols)).copy()
        x[:, [0, -1]] += 5
    elif profile == "future_peak":
        x = np.where(c > r, 2048, (r + c) % 16 - 1024)
    elif profile == "finite_floor":
        # Valid finite scores below a common sentinel (-3e38). A constant row
        # has a uniform causal softmax, and a constant column has itself as max.
        x = np.full((rows, cols), -3.25e38, np.float32)
    elif profile == "alternating":
        x = np.where((r + c) % 2, -4096, 4096)
        x[-1, -1] += 1
    else:
        raise ValueError(f"unknown stress profile {profile!r}")
    return [x.astype(np.float32)]
