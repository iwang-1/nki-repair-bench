import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def kernel(a, out):
    n = a.shape[0]
    for i in range(0, n, 128):
        end = min(i + 128, n)
        x = nl.load(a[i:end])
        # Keep column j of row i + p where i + p - j >= 0; everything else becomes a very large negative number.
        masked = nl.ndarray(x.shape, dtype=nl.float32, buffer=nl.sbuf)
        nisa.affine_select(dst=masked, pattern=[[-1, n]], channel_multiplier=1, offset=i,
                           on_true_tile=x, on_false_value=-3.0e38, cmp_op=nl.greater_equal)
        e = nl.exp(nl.subtract(masked, nl.max(masked, axis=1, keepdims=True)))
        nl.store(out[i:end], value=nl.multiply(e, nl.reciprocal(nl.sum(e, axis=1, keepdims=True))))
    return out
