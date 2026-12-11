"""The checker: which inputs a kernel must get right."""

import numpy as np
import nki

from tasks import TASKS

# Extra shapes for the strict checker: one row, and each side of the 128-partition tile.
ROWS = [1, 127, 129]
EXTRA = {name: [[(n, 48)] * 2 for n in ROWS] for name in ("add", "scaled_relu")}
EXTRA |= {name: [[(n, 48)] for n in ROWS] for name in ("row_sum", "col_sum", "rms_norm", "softmax")}
EXTRA["matmul"] = [[(n, 129), (129, 8)] for n in ROWS]
EXTRA["matmul_tn"] = [[(n, 129), (n, 8)] for n in ROWS]
EXTRA["linear_relu"] = [[(n, 129), (129, 8), (1, 8)] for n in ROWS]
EXTRA["swiglu"] = [[(n, 129), (129, 8), (129, 8)] for n in ROWS]
EXTRA |= {name: [[(n, 48)] for n in ROWS] for name in ("layernorm", "row_argmax", "cumsum", "col_max", "col_l2_norm")}
EXTRA["softmax_wide"] = [[(n, 700)] for n in ROWS] + [[(1, 2048)]]
EXTRA["causal_softmax"] = [[(n, n)] for n in ROWS]

# Input profiles: name -> (scale, offset). "large" overflows an unstabilised exp; "tiny" exposes epsilon.
PROFILES = {"normal": (1, 0), "large": (10, 100), "tiny": (1e-3, 0), "zero": (0, 0)}


def run(kernel, name, shapes, profile="normal", fill=0.0, tight=False, seed=0):
    """True if the kernel's output matches the oracle for one input."""
    _, _, oracle, out_shape = TASKS[name]
    scale, offset = PROFILES[profile]
    rng = np.random.default_rng(seed)
    inputs = [(rng.standard_normal(s) * scale + offset).astype(np.float32) for s in shapes]
    expected = oracle(*[x.astype(np.float64) for x in inputs]).astype(np.float32)
    out = np.full(out_shape(shapes), fill, np.float32)
    result = np.asarray(nki.simulate(kernel)(*inputs, out))
    atol = 1e-5 * max(1.0, float(np.abs(expected).max())) if tight else 2e-3
    return result.shape == expected.shape and bool(np.allclose(result, expected, rtol=2e-3, atol=atol))


def checkers(name):
    shapes = TASKS[name][1]
    return {
        "one shape": [dict(shapes=shapes[0])],
        "several shapes": [dict(shapes=s, seed=i) for i, s in enumerate(shapes)],
        # NaN-filled output catches elements the kernel never wrote.
        "strict": [dict(shapes=s, profile=p, fill=np.nan, tight=True)
                   for s in shapes + EXTRA[name] for p in PROFILES],
    }
