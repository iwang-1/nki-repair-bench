import nki
import nki.language as nl


@nki.jit
def kernel(a, b, out):
    m, k = a.shape
    n = b.shape[1]
    for i in range(0, m, 128):
        rows = min(128, m - i)
        acc = nl.zeros((rows, n), dtype=nl.float32)
        for j in range(0, k, 128):
            # The tensor engine takes the left operand as [K, M].
            at = nl.copy(nl.transpose(nl.load(a[i:i + rows, j:j + min(128, k - j)])))
            acc[:, :] = nl.add(acc, nl.matmul(at, nl.load(b[j:j + min(128, k - j)]), transpose_x=True))
        nl.store(out[i:i + rows], value=acc)
    return out
