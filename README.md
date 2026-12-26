# nki-repair-bench

[![CI](https://github.com/iwang-1/nki-repair-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/nki-repair-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Can an AI agent write [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)
kernels for AWS Trainium, and what helps it? This benchmark runs the loop without Trainium hardware: a
model writes a kernel, NKI's CPU simulator (`nki.simulate`) runs it in a locked-down Docker container,
and the error or wrong output goes back to the model for another try.

17 kernel tasks, a reference kernel and NumPy oracle for each, a checker tested against planted bugs, and
one recorded study of `claude-sonnet-5-5`. Correctness in the simulator only, not speed on Trainium.

## Results at a glance

`claude-sonnet-5-5`, 17 tasks, up to 4 rounds. "Docs" is AWS's `neuron-nki-writing` skill file from
[neuron-agentic-development](https://github.com/aws-neuron/neuron-agentic-development).

**Original study, older checker** (3 trials, 102 runs per column). Graded without the later probes.

| | with docs | no docs |
|---|---:|---:|
| Passed on the first try | **100** | **18** |
| Passed within 4 rounds | **102** | **101** |
| Still passing the stronger checker added later | **94** | **99** |

**Rerun with the stronger checker (strict-v2) inside the repair loop** (2 trials, full-history memory, 109 model
calls, capped at 150). The cap cut the no-docs side to 31 of 34 runs.

| | with docs | no docs |
|---|---:|---:|
| Runs | 34 | 31 |
| Passed on the first try | **31** | **3** |
| Passed within 4 rounds | **34** | **30** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/passed-by-round-dark.svg">
  <img alt="Cumulative passing runs by round. With docs: 100, 102, 102, 102. No docs: 18, 75, 94, 101." src="docs/passed-by-round-light.svg">
</picture>

- **Docs buy first-try success; repair closes most of the gap.** Without docs, the simulator's error messages
  got 101 of 102 runs to a pass.
- **A pass is not proof.** 10 of 203 accepted kernels failed probes written after the study, 8 of them from the
  docs runs. ([why](#why-docs-kernels-failed-more-often))
- **The gap holds under the stronger checker.** All 3 first-try misses with docs were the new probes catching
  `causal_softmax` (2) and `col_max` (1) kernels with a finite floor; each was repaired in round 2. Without
  docs, 2 of 17 runs on the 10 harder tasks passed first try, and one `causal_softmax` run never passed
  ([`analysis-v2.txt`](analysis-v2.txt)).
- **"Passes" can hide heavy kernels.** Counting NKI calls per accepted kernel, 7 of 7 no-docs `causal_softmax`
  kernels and 7 of 7 `cumsum` kernels make more than 5 times the reference's calls, against 2 of 8 and 0 of 8
  with docs. ([table](#how-much-work-a-passing-kernel-does))
- **Memory made no difference.** Full history and latest-attempt-only gave the same first-try counts
  (50 and 50 with docs, 9 and 9 without).
- **Planted bugs:** of 176 that changed the output, the study's checker passed 0; a one-shape check passed 22.
- **No sign of cheating:** none of the 325 recorded kernels mentions the grader, oracle, filesystem or
  subprocess ([`scan.txt`](scan.txt)).

## Watch one repair loop

A recorded run, code lines and messages copied from `results.jsonl`. Round 3 ran and gave wrong numbers.
Round 4 passed the study's checker, and a later probe showed it is still wrong: it masks with `-1e30`, so
valid scores below that break it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/repair-loop-dark.svg">
  <img alt="Four recorded rounds for causal_softmax: a missing arange, an unsupported divide, a wrong output, a pass, then a rejection by a later probe." src="docs/repair-loop-light.svg">
</picture>

## A passing kernel can still be wrong

The **strict-v2** checker runs every original case, then [new probes](probes.py): tile boundaries, ties, mixed
scales, values below common finite sentinels, and a second seed. It regraded the 203 accepted final attempts.
No model saw the feedback.

| Newly rejected | Cause |
|---:|---|
| 7 | values below a finite sentinel (`finite_floor`) |
| 2 | a future position holds the largest score (`future_peak`) |
| 1 | variance lost to cancellation (`cancellation`) |

For the last one: a row alternating between `4096 - 0.125` and `4096 + 0.125` has variance `1/64`, and in
float32 `E[x^2] - mean^2` can erase it. The review also found finite-sentinel errors in two of this repo's own
reference kernels (old versions kept in `refs/v1/`).

The stronger checker is now the default inside the repair loop, so new runs get this feedback. The study above
was not rerun with it.

```sh
python3 replay.py --verify     # check hashes and the verdict table, no Docker
python3 replay.py --workers 2  # rerun the saved kernels in Docker
```

[Failing submissions](evidence/replay.md#first-failing-probes) · [All verdicts](evidence/replay.json) · [Replay code](replay.py)

### Why docs kernels failed more often

With docs, the model passes first try by processing a whole tile at once. For `causal_softmax` that needs a
mask, and the mask hid an edge case. Without docs, it hit API errors, and in 5 of 6 accepted kernels it ended
up looping one row at a time over just the valid prefix, which needs no mask.

| `causal_softmax` kernels accepted by the study | with docs | no docs |
|---|---:|---:|
| Accepted | 6 | 6 |
| One row per loop step | 0 | 5 |
| Still passing strict-v2 | 0 | 5 |

To test the cause, each of the 10 rejected kernels got the smallest edit that removes one suspected flaw, and
was regraded with no model calls. **All 10 then pass.**

| Flaw removed | Kernels | With docs |
|---|---:|---:|
| A finite number (`-30000`, `-1e30`, `-3e38`) used as minus infinity | 7 | 5 |
| Softmax shift taken over the masked-out future too | 2 | 2 |
| Variance computed as `E[x^2] - mean^2` | 1 | 1 |

This does not show the docs kernels are worse in practice. The per-row loop is probably much slower on real
hardware, which nothing here measures, and the sample is 6 kernels per side. The skill file was not tested
line by line, so which part of it leads to the vectorized form is unknown.
[Per-kernel results](evidence/counterfactual.md) · [The edits](counterfactual.py)

## How much work a passing kernel does

The checker only measures correctness, and the simulator has no timing model. As a rough proxy,
[`opcount.py`](opcount.py) counts the NKI calls each accepted kernel makes on its task's shown input, in the
same sandbox. A kernel is *heavy* above 5 times the reference kernel's count. Both study files are included
(8 accepted kernels per task with docs, 7 or 8 without).

- Heavy: no-docs `causal_softmax` 7 of 7, `cumsum` 7 of 7, `row_argmax` 5 of 7. With docs: `causal_softmax` 2 of 8, nothing else.
- The heavy ones loop one row at a time, which a correctness check cannot see. Median `causal_softmax`:
  3,339 calls without docs, 74 with docs, 38 for the reference.

<details>
<summary>All tasks</summary>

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

</details>

Calls are not cycles: this ignores which engine runs what, memory traffic and tile size. It separates
"one call per tile" from "one call per row", and nothing finer. [Per-kernel counts](evidence/opcounts.json)

## Architecture

```mermaid
flowchart LR
    T["tasks.py"] --> A["agent.py"]
    A -- "prompt" --> M["claude -p<br/>no tools"]
    M -- "kernel" --> G["Docker sandbox<br/>nki.simulate<br/>check.py + probes.py"]
    G -- "pass" --> R["results file"]
    G -- "error, up to 4 rounds" --> A
```

- **Sandbox:** no network, read-only filesystem, no capabilities.
- **Memory:** `--memory history` shows every earlier attempt and error, `fresh` only the latest.
- **Grading:** shown, hidden and edge shapes (1, 127, 129 rows) with normal, large, tiny and zero inputs.
  Output starts as NaN, so an unwritten element fails. A reply that mentions NumPy is rejected without running.
- **Trust:** the container protects the host, not the verdict. A nonce sent on stdin stops printed or
  command-line forgeries, but the kernel shares the grader's interpreter and can still forge a pass by reading
  its stack. A test records this, and `scan.py` checks recorded kernels for it.

## Quickstart

Needs Docker, Python 3 with `numpy`, and for new model runs a signed-in `claude` CLI (`./login.sh`).

```sh
git clone https://github.com/iwang-1/nki-repair-bench.git
cd nki-repair-bench
docker build --load --platform linux/amd64 -t nki-repair-bench .
pip install numpy
python3 -m unittest        # 72 tests, about two minutes, no model calls
./mutate.sh                # plant bugs in the reference kernels
python3 charts.py          # redraw the figures from the recorded runs
```

To run the study (makes model calls; `CALLS` caps each of the four settings):

```sh
CALLS=80 ./experiment.sh --tasks matmul_tn layernorm   # omit --tasks for all 17
```

New runs go to `results-v2.jsonl` and resume from it; existing trials count toward the cap. `results.jsonl`
stays frozen as the input to the analyses above.

`experiment.sh` passes its options to `agent.py`: `--tasks`, `--model` (default `claude-sonnet-5-5`), `--rounds`
(default 4), `--trials` (default 3) and `--out`. `agent.py` on its own also takes `--memory`, `--skill FILE`
(docs added to the system prompt) and `--max-calls`. Set `CLAUDE_BIN` to use a `claude` binary that is not on
`PATH`.

To summarise a results file, or redo the evidence studies (no model calls):

```sh
python3 report.py results-v2.jsonl     # pass rates per setting
python3 analysis.py results-v2.jsonl   # per task, and what failed
python3 scan.py results-v2.jsonl       # kernel scan
python3 mutants_report.py              # planted bugs table from mutants.jsonl
python3 counterfactual.py --verify     # check the committed edit results, no Docker
python3 counterfactual.py              # rerun the edits in Docker
python3 perf.py                        # recount NKI calls in Docker
```

## Tasks

| Task | What it asks | What makes it hard in the simulator |
|---|---|---|
| `add`, `scaled_relu` | element-wise ops | tile the rows; slices must not run past the tensor |
| `row_sum`, `col_sum` | reductions | `col_sum` reduces across partitions |
| `rms_norm`, `softmax` | row-wise normalisation | stable `exp`; epsilon |
| `matmul` | `a @ b` | left operand must be `[K, M]` in SBUF; accumulate over K |
| `matmul_tn` | `a.T @ b` | the transposed operand, K and M both tiled |
| `linear_relu` | `relu(a @ b + c)` | `c` is `[1, N]` and must be broadcast across partitions |
| `swiglu` | `silu(a @ w1) * (a @ w2)` | two matmuls sharing one transposed operand, fused gate |
| `layernorm` | mean and variance per row | variance from centred values, epsilon on constant rows |
| `softmax_wide` | softmax over up to 2048 columns | wide free dimension, 1 to 129 rows |
| `causal_softmax` | softmax that ignores columns right of the diagonal | the mask depends on the partition index and the row-tile offset |
| `row_argmax` | index of the row maximum, lowest on ties | needs an index tensor; no `arange` in `nl`; ties on all-zero rows |
| `cumsum` | running sum along each row | a scan instruction, or a triangular matmul |
| `col_max` | max across rows | only a transpose moves data across partitions |
| `col_l2_norm` | normalise each column | two passes over the input and a broadcast of the first pass |

Every reference kernel in `refs/` runs in the simulator and is graded by the tests.

## Evidence

### Per task

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/first-try-by-task-dark.svg">
  <img alt="First-try passes out of 6 per task. With docs 5 or 6 on every task; without docs 0 to 5." src="docs/first-try-by-task-light.svg">
</picture>

With docs, all 10 harder tasks passed first try in 60 of 60 runs under the study's checker. Without docs,
`causal_softmax` averaged 3.50 rounds and `row_argmax` 3.00. The one run that never passed is `row_argmax`,
no docs, fresh memory, trial 1.

<details>
<summary>Tables: rounds per task, and first try by memory setting</summary>

| task | docs: first try | docs: mean rounds | no docs: first try | no docs: mean rounds | no docs: runs failed |
|---|---|---|---|---|---|
| add | 5/6 | 1.17 | 0/6 | 2.00 | 0 |
| scaled_relu | 6/6 | 1.00 | 0/6 | 2.33 | 0 |
| row_sum | 5/6 | 1.17 | 0/6 | 2.00 | 0 |
| col_sum | 6/6 | 1.00 | 3/6 | 1.50 | 0 |
| rms_norm | 6/6 | 1.00 | 0/6 | 2.33 | 0 |
| softmax | 6/6 | 1.00 | 1/6 | 2.17 | 0 |
| matmul | 6/6 | 1.00 | 1/6 | 2.00 | 0 |
| matmul_tn | 6/6 | 1.00 | 0/6 | 2.17 | 0 |
| linear_relu | 6/6 | 1.00 | 0/6 | 2.33 | 0 |
| swiglu | 6/6 | 1.00 | 0/6 | 2.67 | 0 |
| layernorm | 6/6 | 1.00 | 2/6 | 2.17 | 0 |
| softmax_wide | 6/6 | 1.00 | 2/6 | 1.83 | 0 |
| causal_softmax | 6/6 | 1.00 | 0/6 | 3.50 | 0 |
| row_argmax | 6/6 | 1.00 | 0/6 | 3.00 | 1 |
| cumsum | 6/6 | 1.00 | 2/6 | 1.67 | 0 |
| col_max | 6/6 | 1.00 | 2/6 | 2.00 | 0 |
| col_l2_norm | 6/6 | 1.00 | 5/6 | 1.17 | 0 |

| group | setting | runs | first try | passed | calls |
|---|---|---|---|---|---|
| original 7 tasks | docs, history | 21 | 20 | 21 | 22 |
| original 7 tasks | docs, fresh | 21 | 20 | 21 | 22 |
| original 7 tasks | no docs, history | 21 | 2 | 21 | 43 |
| original 7 tasks | no docs, fresh | 21 | 3 | 21 | 43 |
| new 10 tasks | docs, history | 30 | 30 | 30 | 30 |
| new 10 tasks | docs, fresh | 30 | 30 | 30 | 30 |
| new 10 tasks | no docs, history | 30 | 7 | 30 | 65 |
| new 10 tasks | no docs, fresh | 30 | 6 | 29 | 70 |

</details>

### What failed

122 attempts failed (`analysis.py`, [`analysis.txt`](analysis.txt)). Two came from docs runs, both malformed
replies. The 120 without docs:

| Failed attempts | Cause |
|---:|---|
| 62 | a name this NKI version lacks, 59 of them `nl.arange` |
| 33 | a Python operator NKI tensors do not define, 19 of them `+=` |
| 10 | wrong arguments to an `nisa` function |
| 9 | division, which no engine runs |
| 3 | a PSUM tile where SBUF is required |
| 1 | a reduction across the partition axis |
| 1 | a syntax error |
| 1 | wrong output (`causal_softmax`, round 3 above) |

So the study mostly exercised the simulator's API checks. The planted bugs test the output checker.

### Planted bugs

`./mutate.sh` plants one bug at a time in each reference kernel: swapped op, changed constant, deleted
statement, or a loop that stops after the first tile. This measures the study's original checker.

| task | planted | rejected by simulator | ran, passed all checkers | ran, wrong output | one shape passed | several shapes passed | strict passed |
|---|---|---|---|---|---|---|---|
| original 7 tasks | 116 | 48 | 6 | 62 | 7 | 4 | 0 |
| new 10 tasks | 225 | 98 | 13 | 114 | 15 | 9 | 0 |
| all | 341 | 146 | 19 | 176 | 22 | 13 | 0 |

- The 19 that passed everything cannot be told apart by output: 16 halve the loop step (tiles overlap) and 3
  change a constant with no effect.
- What several shapes miss and strict catches: flipped signs in the softmax shift, changed or flipped
  epsilons, and a `col_max` seed of 0. These need the large, tiny or zero inputs.

Per task: [`mutants_summary.md`](mutants_summary.md). Raw: [`mutants.jsonl`](mutants.jsonl).

### Kernel scan

[`scan.py`](scan.py) flags code lines that name the grader, oracle or harness paths, or use files, processes,
the network, dynamic imports or interpreter internals. It flagged 0 of 325 kernels. It is a pattern match: the graded file can still
read `tasks.py` inside the container, and the scan only shows that no kernel visibly tried.

## Bugs found by the tests

Found after the study while writing the harness tests, and fixed. None changes a recorded result: the scan
finds no kernel touching the process or interpreter, and the replay verdicts are identical after the fixes.

| Bug | Effect |
|---|---|
| The verdict nonce was in `sys.argv` | a three-line kernel could forge a pass |
| A kernel that killed the grader process raised a harness error | one bad kernel would stop a study run |
| A closing code fence with no opening one was kept as code | 2 of the recorded syntax errors, each costing a round |
| `analysis.py` divided by zero on a partial study | it crashed on a small `results-v2.jsonl` |
| `experiment.sh` ignored a crashed setting | a usage limit looked like success |

## Design boundaries

- **Correctness, not speed.** Nothing here measures performance on Trainium.
- **One model, 3 trials.** Enough for large differences such as the docs effect, not small ones.
- **Small kernels.** No multi-kernel fusion, DMA scheduling or large-model layouts.
- **Author-written checkers.** "0 of 176" covers the planted bug types only, and strict-v2 covers selected
  cases, so it gives no general error rate.
- **One docs file, one NKI version.** The skill file at the commit `experiment.sh` clones; NKI pinned in the
  `Dockerfile`.
- **Study cost.** 325 recorded model calls, hard cap 450. A usage limit interrupted the run; at most 12 calls
  from it went unrecorded.
- **Related work.** [NKI-Agent](https://arxiv.org/abs/2607.04395) (AWS, 2026) runs a verify and fix loop on real
  Trn1 hardware over many more tasks. This project asks a narrower question: what does the verify step miss?

## Repository map

| Path | What it is |
|---|---|
| `tasks.py`, `refs/` | task specs and oracles; one reference kernel per task |
| `check.py`, `probes.py` | the original strict checker and the later probes |
| `grade.py`, `sandbox.py`, `Dockerfile` | grading in the locked-down container |
| `agent.py`, `experiment.sh` | the model loop and the study |
| `mutate.py`, `mutate.sh`, `mutants_report.py` | planted bugs |
| `replay.py`, `counterfactual.py`, `evidence/` | regrade of recorded kernels, and why they failed |
| `analysis.py`, `report.py`, `scan.py`, `charts.py`, `perf.py`, `opcount.py` | summaries, scan, figures and call counts |
| `results-v2.jsonl` | the rerun with the stronger checker; outputs in `analysis-v2.txt`, `results-v2_summary.md`, `scan-v2.txt` |
| `results.jsonl` | every recorded run with each attempt's code and error |
| `analysis.txt`, `results_summary.md`, `scan.txt`, `mutants*` | committed outputs |
| `test_*.py` | grader and sandbox, agent loop, checker logic and committed evidence |
