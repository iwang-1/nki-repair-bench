import nki
import nki.language as nl


@nki.jit
def kernel(a, b, c, out):
    m, k = a.shape
    n = b.shape[1]
    bias = nl.load(c)
    for i in range(0, m, 128):
        rows = min(128, m - i)
        acc = nl.zeros((rows, n), dtype=nl.float32)
        for j in range(0, k, 128):
            end = min(j + 128, k)
            at = nl.copy(nl.transpose(nl.load(a[i:i + rows, j:end])))
            acc[:, :] = nl.add(acc, nl.matmul(at, nl.load(b[j:end]), transpose_x=True))
        nl.store(out[i:i + rows], value=nl.relu(nl.add(acc, nl.broadcast_to(bias, (rows, n)))))
    return out
