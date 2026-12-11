import nki
import nki.language as nl


@nki.jit
def kernel(a, out):
    # Variance is taken from the centred values; E[x^2] - mean^2 loses precision when the mean is large.
    for i in range(0, a.shape[0], 128):
        end = min(i + 128, a.shape[0])
        x = nl.load(a[i:end])
        centred = nl.subtract(x, nl.mean(x, axis=1, keepdims=True))
        var = nl.mean(nl.multiply(centred, centred), axis=1, keepdims=True)
        nl.store(out[i:end], value=nl.multiply(centred, nl.rsqrt(nl.add(var, 1e-5))))
    return out
