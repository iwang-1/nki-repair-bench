import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def kernel(a, out):
    # Index of the first element equal to the row maximum: min over (index where equal, else a big number).
    m = a.shape[1]
    for i in range(0, a.shape[0], 128):
        end = min(i + 128, a.shape[0])
        x = nl.load(a[i:end])
        idx = nl.ndarray(x.shape, dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=idx, pattern=[[1, m]], offset=0, channel_multiplier=0)
        is_max = nl.equal(x, nl.max(x, axis=1, keepdims=True))
        first = nl.min(nl.where(is_max, idx, nl.full(x.shape, 1.0e9, dtype=nl.float32)), axis=1, keepdims=True)
        nl.store(out[i:end], value=first)
    return out
