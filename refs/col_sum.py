import nki
import nki.language as nl


@nki.jit
def kernel(a, out):
    # Elementwise engines cannot reduce across partitions, so multiply by a column of ones.
    n, m = a.shape
    total = nl.zeros((1, m), dtype=nl.float32)
    for i in range(0, n, 128):
        end = min(i + 128, n)
        x = nl.load(a[i:end])
        ones = nl.full((x.shape[0], 1), 1.0, dtype=nl.float32)
        total[:, :] = nl.add(total, nl.matmul(ones, x, transpose_x=True))
    nl.store(out, value=total)
    return out
