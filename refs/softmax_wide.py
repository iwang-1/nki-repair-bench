import nki
import nki.language as nl


@nki.jit
def kernel(a, out):
    # One row of up to 2048 columns fits in a tile, so only the rows are tiled.
    for i in range(0, a.shape[0], 128):
        end = min(i + 128, a.shape[0])
        x = nl.load(a[i:end])
        e = nl.exp(nl.subtract(x, nl.max(x, axis=1, keepdims=True)))
        nl.store(out[i:end], value=nl.multiply(e, nl.reciprocal(nl.sum(e, axis=1, keepdims=True))))
    return out
