# Rechecking the recorded kernels

The original checker accepted 203 final attempts. Every one passed the original cases again.
With the additional probes, **193 passed and 10 failed**.
These are regraded submissions. No model saw the new feedback or had a chance to repair its code.

Each run counts once, including identical source generated in separate trials. Only the first failing
probe per run is recorded. The probes were designed after the study and cover selected cases.
This comparison does not estimate a general error rate.

| Task | Accepted by original checker | Still accepted | Newly rejected |
|---|---:|---:|---:|
| `add` | 12 | 12 | 0 |
| `causal_softmax` | 12 | 5 | 7 |
| `col_l2_norm` | 12 | 12 | 0 |
| `col_max` | 12 | 10 | 2 |
| `col_sum` | 12 | 12 | 0 |
| `cumsum` | 12 | 12 | 0 |
| `layernorm` | 12 | 11 | 1 |
| `linear_relu` | 12 | 12 | 0 |
| `matmul` | 12 | 12 | 0 |
| `matmul_tn` | 12 | 12 | 0 |
| `rms_norm` | 12 | 12 | 0 |
| `row_argmax` | 11 | 11 | 0 |
| `row_sum` | 12 | 12 | 0 |
| `scaled_relu` | 12 | 12 | 0 |
| `softmax` | 12 | 12 | 0 |
| `softmax_wide` | 12 | 12 | 0 |
| `swiglu` | 12 | 12 | 0 |

## First failing probes

| Study line | Task | Trial | Memory | Docs | Probe | Verdict |
|---:|---|---:|---|---|---|---|
| 99 | `causal_softmax` | 0 | history | neuron-nki-writing | `finite_floor` | wrong output |
| 101 | `causal_softmax` | 0 | fresh | neuron-nki-writing | `future_peak` | wrong output |
| 117 | `causal_softmax` | 0 | history | none | `finite_floor` | wrong output |
| 123 | `layernorm` | 1 | history | neuron-nki-writing | `cancellation` | wrong output |
| 129 | `causal_softmax` | 1 | fresh | neuron-nki-writing | `finite_floor` | wrong output |
| 130 | `causal_softmax` | 1 | history | neuron-nki-writing | `finite_floor` | wrong output |
| 135 | `col_max` | 0 | history | none | `finite_floor` | wrong output |
| 142 | `col_max` | 1 | history | neuron-nki-writing | `finite_floor` | wrong output |
| 163 | `causal_softmax` | 2 | fresh | neuron-nki-writing | `future_peak` | wrong output |
| 164 | `causal_softmax` | 2 | history | neuron-nki-writing | `finite_floor` | wrong output |

Line numbers refer to [results.jsonl](../results.jsonl), starting at 1. [Machine-readable verdicts](replay.json) include grader and study hashes and the first error.
Run `python3 replay.py --verify` to check the files or `python3 replay.py` to regrade in Docker.
