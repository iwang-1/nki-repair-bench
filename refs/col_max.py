import nki
import nki.language as nl


@nki.jit
def kernel(a, out):
    # Only the tensor engine moves data across partitions: transpose each tile, then reduce along the free axis.
    n, m = a.shape
    best = nl.full((m, 1), float("-inf"), dtype=nl.float32)
    for i in range(0, n, 128):
        end = min(i + 128, n)
        t = nl.copy(nl.transpose(nl.load(a[i:end])))
        best[:, :] = nl.maximum(best, nl.max(t, axis=1, keepdims=True))
    nl.store(out, value=nl.copy(nl.transpose(best)))
    return out
