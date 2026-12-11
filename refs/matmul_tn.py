import nki
import nki.language as nl


@nki.jit
def kernel(a, b, out):
    # The tensor engine already takes the left operand as [K, M], so a is used as stored.
    k, m = a.shape
    n = b.shape[1]
    for i in range(0, m, 128):
        cols = min(128, m - i)
        acc = nl.zeros((cols, n), dtype=nl.float32)
        for j in range(0, k, 128):
            end = min(j + 128, k)
            acc[:, :] = nl.add(acc, nl.matmul(nl.load(a[j:end, i:i + cols]), nl.load(b[j:end]), transpose_x=True))
        nl.store(out[i:i + cols], value=acc)
    return out
