import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def kernel(a, out):
    # One scan instruction per tile: result[j] = 1 * result[j-1] + x[j].
    for i in range(0, a.shape[0], 128):
        end = min(i + 128, a.shape[0])
        x = nl.load(a[i:end])
        total = nl.ndarray(x.shape, dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor_scan(dst=total, data0=nl.full(x.shape, 1.0, dtype=nl.float32), data1=x,
                                initial=0.0, op0=nl.multiply, op1=nl.add)
        nl.store(out[i:end], value=total)
    return out
