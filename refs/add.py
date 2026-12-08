import nki
import nki.language as nl


@nki.jit
def kernel(a, b, out):
    for i in range(0, a.shape[0], 128):
        end = min(i + 128, a.shape[0])
        nl.store(out[i:end], value=nl.add(nl.load(a[i:end]), nl.load(b[i:end])))
    return out
