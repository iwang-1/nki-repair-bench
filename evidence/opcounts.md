# NKI API calls per accepted kernel

Each accepted final kernel was run once on its task's shown input and the calls it makes into `nki`
were counted (`opcount.py`). This is a work proxy, not a timing: the simulator has no cost model.
A kernel is flagged *heavy* above 5x the reference kernel's count.

| Task | Reference | With docs: median | With docs: heavy | No docs: median | No docs: heavy |
|---|---:|---:|---:|---:|---:|
| `add` | 28 | 34 | 0/8 | 28 | 0/8 |
| `scaled_relu` | 41 | 53 | 0/8 | 41 | 0/8 |
| `row_sum` | 24 | 28 | 0/8 | 26 | 0/8 |
| `col_sum` | 28 | 35 | 0/8 | 28 | 0/8 |
| `rms_norm` | 34 | 48 | 0/8 | 34 | 0/8 |
| `softmax` | 34 | 48 | 0/8 | 34 | 0/8 |
| `matmul` | 26 | 30 | 0/8 | 25 | 0/8 |
| `matmul_tn` | 24 | 26 | 0/8 | 23.5 | 0/8 |
| `linear_relu` | 30 | 37 | 0/8 | 30.5 | 0/8 |
| `swiglu` | 34 | 43 | 0/8 | 36 | 0/8 |
| `layernorm` | 36 | 60 | 0/8 | 40 | 0/8 |
| `softmax_wide` | 34 | 48 | 0/8 | 34 | 0/8 |
| `causal_softmax` | 38 | 74 | 2/8 | 3339 | 7/7 |
| `row_argmax` | 36 | 54 | 0/8 | 441 | 5/7 |
| `cumsum` | 28 | 40 | 0/8 | 150 | 7/7 |
| `col_max` | 32 | 36 | 0/8 | 30 | 0/7 |
| `col_l2_norm` | 43 | 71 | 0/8 | 45 | 0/7 |
