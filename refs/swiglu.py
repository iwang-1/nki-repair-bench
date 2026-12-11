import nki
import nki.language as nl


@nki.jit
def kernel(a, w1, w2, out):
    m, k = a.shape
    n = w1.shape[1]
    for i in range(0, m, 128):
        rows = min(128, m - i)
        h1 = nl.zeros((rows, n), dtype=nl.float32)
        h2 = nl.zeros((rows, n), dtype=nl.float32)
        for j in range(0, k, 128):
            end = min(j + 128, k)
            at = nl.copy(nl.transpose(nl.load(a[i:i + rows, j:end])))
            h1[:, :] = nl.add(h1, nl.matmul(at, nl.load(w1[j:end]), transpose_x=True))
            h2[:, :] = nl.add(h2, nl.matmul(at, nl.load(w2[j:end]), transpose_x=True))
        nl.store(out[i:i + rows], value=nl.multiply(nl.silu(h1), h2))
    return out
