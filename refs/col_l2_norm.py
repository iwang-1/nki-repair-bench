import nki
import nki.language as nl


@nki.jit
def kernel(a, out):
    # Pass 1: column sums of squares through a matmul with ones. Pass 2: scale each tile by the broadcast result.
    n, m = a.shape
    total = nl.zeros((1, m), dtype=nl.float32)
    for i in range(0, n, 128):
        end = min(i + 128, n)
        x = nl.load(a[i:end])
        ones = nl.full((x.shape[0], 1), 1.0, dtype=nl.float32)
        total[:, :] = nl.add(total, nl.matmul(ones, nl.multiply(x, x), transpose_x=True))
    scale = nl.rsqrt(nl.add(total, 1e-6))
    for i in range(0, n, 128):
        end = min(i + 128, n)
        nl.store(out[i:end], value=nl.multiply(nl.load(a[i:end]), nl.broadcast_to(scale, (end - i, m))))
    return out
