import nki
import nki.language as nl


@nki.jit
def kernel(a, out):
    for i in range(0, a.shape[0], 128):
        end = min(i + 128, a.shape[0])
        x = nl.load(a[i:end])
        mean = nl.multiply(nl.sum(nl.multiply(x, x), axis=1, keepdims=True), 1.0 / x.shape[1])
        nl.store(out[i:end], value=nl.multiply(x, nl.rsqrt(nl.add(mean, 1e-6))))
    return out
