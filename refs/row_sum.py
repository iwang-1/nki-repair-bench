import nki
import nki.language as nl


@nki.jit
def kernel(a, out):
    for i in range(0, a.shape[0], 128):
        end = min(i + 128, a.shape[0])
        nl.store(out[i:end], value=nl.sum(nl.load(a[i:end]), axis=1, keepdims=True))
    return out
