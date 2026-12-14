# Why docs-run kernels failed the later probes more often

Each rejected kernel was given the smallest edit that removes one suspected flaw and regraded
under strict-v2. The edits are in [counterfactual.py](../counterfactual.py). No model calls.

| Study line | Task | Docs | Flaw removed | After the edit |
|---:|---|---|---|---|
| 99 | `causal_softmax` | yes | finite value used as minus infinity | passes |
| 101 | `causal_softmax` | yes | softmax shift taken over the masked-out future too | passes |
| 117 | `causal_softmax` | none | finite value used as minus infinity | passes |
| 123 | `layernorm` | yes | variance computed as E[x^2] - mean^2 | passes |
| 129 | `causal_softmax` | yes | finite value used as minus infinity | passes |
| 130 | `causal_softmax` | yes | finite value used as minus infinity | passes |
| 135 | `col_max` | none | finite value used as minus infinity | passes |
| 142 | `col_max` | yes | finite value used as minus infinity | passes |
| 163 | `causal_softmax` | yes | softmax shift taken over the masked-out future too | passes |
| 164 | `causal_softmax` | yes | finite value used as minus infinity | passes |

## How accepted `causal_softmax` kernels are written

| Docs | Accepted | One row per loop step | Still passing strict-v2 |
|---|---:|---:|---:|
| yes | 6 | 0 | 0 |
| none | 6 | 5 | 5 |
