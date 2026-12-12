# nki-repair-bench

[![CI](https://github.com/iwang-1/nki-repair-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/nki-repair-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Can an AI agent write [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)
kernels for AWS Trainium, and what helps it? This benchmark runs the loop without Trainium hardware: a
model writes a kernel, NKI's CPU simulator (`nki.simulate`) runs it in a locked-down Docker container,
and the error or wrong output goes back to the model for another try.

It has 17 tasks (7 simple, 10 harder), a hand-written reference kernel for each, a strict output checker
that has been tested against planted bugs, and one model study. Two design choices are compared:

- **Memory:** keep every attempt in context, or start fresh with only the latest one.
- **Docs:** no reference, or AWS's `neuron-nki-writing` skill from
  [neuron-agentic-development](https://github.com/aws-neuron/neuron-agentic-development).

This is a small research harness, not a Trainium performance benchmark. Everything here is graded for
correctness in the simulator only.

## Can a passing kernel still be wrong?

**10 of 203 previously accepted final attempts failed new numerical checks.**
The same submissions passed the original cases again. Seven failed on values below
a finite sentinel, two failed when a future position held the largest score, and one
lost variance to cancellation. The review also caught finite-sentinel errors in two
of the benchmark's own reference implementations.

For example, a row alternating between `4096 − 0.125` and `4096 + 0.125`
has variance `1/64`. In float32, subtracting the square of the mean from
the mean square can erase that difference. Centering before squaring preserves it.
The new [probes](probes.py) use this case alongside tile boundaries, ties,
mixed scales and a second seed across all 17 tasks.

```sh
python3 replay.py --verify     # check the archived inputs, grader hashes and verdict table offline
python3 replay.py --workers 2  # run the saved kernels in Docker after the quickstart build
```

[Ten failing submissions](evidence/replay.md#first-failing-probes) · [All verdicts](evidence/replay.json) · [Replay code](replay.py)

The **strict-v2** checker runs every original case followed by the new probes.
These checks were designed after the original study. The replay gave the model
no feedback or additional repair attempts. It measures the sensitivity of the
grader on recorded submissions, without making a new model call.

## Original study with the strict checker

All numbers come from files in this repo (`results.jsonl`, `mutants.jsonl`, `analysis.txt`, `scan.txt`).

- **Docs decide first-try success.** `claude-sonnet-5-5` wrote a passing kernel on the first try in
  **100 of 102 runs with the AWS skill file** and **18 of 102 without it**, over 17 tasks, 3 trials each.
  Every run with docs passed. Without docs, 101 of 102 runs passed within 4 rounds.
- **The harder tasks did not break the model with docs.** On the 10 new tasks it passed first try in 60
  of 60 docs runs. Without docs those tasks took more repair rounds: `causal_softmax` averaged 3.50
  rounds and `row_argmax` 3.00, against 1.00 for every task with docs.
- **Memory did not matter.** Full history and fresh memory gave the same first-try counts (50 and 50 with
  docs, 9 and 9 without).
- **The strict checker missed none of the planted bugs that change the output.** Over 341 planted bugs in
  the 17 reference kernels, 146 were rejected by the simulator, 19 passed every checker, and
  of the other 176 that produced wrong output, the strict checker passed 0, the several-shapes checker
  13 and the one-shape checker 22.
- **No kernel reached around the checker.** A scan of all 325 recorded kernels found no mention of the
  grader, task file, oracle, filesystem or subprocess (`scan.txt`, `scan.py`).
- **Nearly every failure was an API mistake, not a wrong answer.** Of 122 failed attempts, 121 were
  simulator errors or malformed replies. One (`causal_softmax`, no docs) ran and gave a wrong result on
  large inputs, which only the strict checker's large-input profile reached.

## Architecture

```text
 tasks.py        spec text + hidden shapes + NumPy oracle
     |
     v
 agent.py  --prompt-->  claude -p  (no tools, empty directory)
     ^                      |
     |                  kernel source
  error text                v
     |              sandbox.py: docker run --network none --read-only
     |                      --cap-drop ALL, tasks/check/grade mounted read-only
     |                      |
     +---- verdict <---- grade.py: nki.simulate on every case of check.py
                           (shapes x normal/large/tiny/zero inputs, NaN-filled output)
```

1. `agent.py` asks the model for one kernel, up to 4 rounds. With `--memory history` each round shows all
   earlier attempts and their errors; with `fresh`, only the latest.
2. `sandbox.py` runs the code in a container with no network, a read-only filesystem and no
   capabilities. A random nonce marks the verdict line, so a kernel that prints a fake verdict is ignored.
3. `check.py` grades against the oracle on the shown shape, hidden shapes, and edge shapes of 1, 127 and
   129 rows. The original inputs come in four profiles (normal, large offset, tiny, all zero). The output starts as
   NaN, so an element the kernel never writes fails. The default grader then applies the strict-v2 probes.
4. The error text (a Python traceback from the simulator, or a wrong-output message) goes back to the
   model.

## Quickstart

Needs Docker, Python 3 with `numpy`, and (for the study only) a signed-in `claude` CLI (`./login.sh`).

```sh
git clone https://github.com/iwang-1/nki-repair-bench.git
cd nki-repair-bench
docker build --load --platform linux/amd64 -t nki-repair-bench .
pip install numpy
python3 -m unittest        # about a minute, no model calls
./mutate.sh                # plant bugs in every reference kernel, writes mutants.jsonl
python3 mutants_report.py  # summary table
```

Run the model study (this makes model calls; `CALLS` caps each of the four settings):

```sh
CALLS=80 ./experiment.sh --tasks matmul_tn layernorm   # any task names; omit --tasks for all 17
python3 analysis.py        # original study breakdown
python3 scan.py            # scan the original recorded kernels
```

New runs resume from `results-v2.jsonl`. The original `results.jsonl` remains the input to
the historical analyses. The runner refuses to mix protocols in one file. Existing trials
count toward the call cap.

## The tasks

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

Each has a hand-written kernel in `refs/` that passes the strict checker, and a NumPy oracle in
`tasks.py`. All 17 reference kernels run in the simulator, and the tests grade every one of them.

## Evidence

### Model study

`claude-sonnet-5-5`, 4 rounds per run, 3 trials per task, 204 runs and 325 model calls in all.
Per task, from `analysis.txt`:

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

By group:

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

The one run that never passed is `row_argmax`, no docs, fresh memory, trial 1. Its four attempts failed
on `nl.arange` (twice) and on two wrong `nisa.iota` calls (a `dtype` argument, a missing `pattern`).

### Failure analysis

All 122 failed attempts, grouped by the last line of the error (`analysis.py`):

- **No docs (120 failed attempts):** 62 used a name that does not exist in this NKI version (59 were
  `nl.arange`, plus `nl.iota`, `nl.mgrid` and `.broadcast_to` once each; 58 runs hit `nl.arange` at least once);
  33 used a Python operator on tensors that NKI does not define (19 were `+=`, 6 `tensor * float`,
  the rest `-`, `+` or `/`); 9 divided (no engine runs divide; use `nl.reciprocal`); 10 called an
  `nisa` function with the wrong arguments (`nc_transpose`, `nc_matmul`, `tensor_scalar`, `iota`);
  3 used a PSUM tile where the simulator wants SBUF; 1 reduced across the partition axis; 1 was a syntax
  error; 1 was a wrong output.
- **With docs (2 failed attempts):** both were malformed replies on the original tasks (a stray
  tool-call tag and a stray code fence), not NKI errors.
- **Wrong output is rare.** The single case was `causal_softmax` without docs, history memory, trial 0,
  round 3: wrong on large inputs. So the model study mostly exercises the simulator's API checks and says
  little new about the output checker; the planted-bug experiment below covers that.
- **Do docs help on hard tasks?** Yes, more than on easy ones. With docs every new task passed first try
  in all 6 runs. Without docs the new tasks needed 65 and 70 calls for 30 runs each (2.17 and 2.33 per run), against
  43 for 21 runs (2.05) on the original seven. The tasks that need an index or mask tensor
  (`causal_softmax`, `row_argmax`) cost the most rounds without docs, because the model reaches for
  `nl.arange`.

### Planted bugs

`./mutate.sh` plants one bug at a time in each reference kernel (swapped op, changed constant, deleted
statement, a loop that stops after the first tile) and runs three checkers on it. From `mutants.jsonl`:

| task | planted | rejected by simulator | ran, passed all checkers | ran, wrong output | one shape passed | several shapes passed | strict passed |
|---|---|---|---|---|---|---|---|
| add | 9 | 3 | 1 | 5 | 0 | 0 | 0 |
| causal_softmax | 25 | 9 | 2 | 14 | 1 | 1 | 0 |
| col_l2_norm | 33 | 14 | 1 | 18 | 3 | 3 | 0 |
| col_max | 17 | 8 | 2 | 7 | 1 | 1 | 0 |
| col_sum | 19 | 10 | 0 | 9 | 0 | 0 | 0 |
| cumsum | 15 | 5 | 1 | 9 | 0 | 0 | 0 |
| layernorm | 20 | 6 | 1 | 13 | 3 | 3 | 0 |
| linear_relu | 26 | 13 | 1 | 12 | 2 | 0 | 0 |
| matmul | 24 | 14 | 1 | 9 | 2 | 0 | 0 |
| matmul_tn | 22 | 11 | 1 | 10 | 2 | 0 | 0 |
| rms_norm | 22 | 6 | 1 | 15 | 4 | 3 | 0 |
| row_argmax | 21 | 11 | 2 | 8 | 0 | 0 | 0 |
| row_sum | 10 | 4 | 1 | 5 | 0 | 0 | 0 |
| scaled_relu | 14 | 4 | 1 | 9 | 0 | 0 | 0 |
| softmax | 18 | 7 | 1 | 10 | 1 | 1 | 0 |
| softmax_wide | 18 | 7 | 1 | 10 | 1 | 1 | 0 |
| swiglu | 28 | 14 | 1 | 13 | 2 | 0 | 0 |
| original 7 tasks | 116 | 48 | 6 | 62 | 7 | 4 | 0 |
| new 10 tasks | 225 | 98 | 13 | 114 | 15 | 9 | 0 |
| all | 341 | 146 | 19 | 176 | 22 | 13 | 0 |

"Ran, passed all checkers" is 19 bugs: 16 are the loop step dropping from 128 to 64 (tiles overlap, same output,
slower) and 3 are constants with no effect on the result (`3e38` becoming `3e40` in two kernels, `1e9`
becoming `1e11`). No output check can tell these from the original.

The bugs that the several-shapes checker passed and the strict checker caught are sign flips and epsilon
changes: `softmax`, `softmax_wide` and `causal_softmax` adding the row maximum instead of subtracting it, the epsilon in
`rms_norm`, `layernorm` and `col_l2_norm` set to 0 or changed in size, an epsilon subtracted instead of added, and the `col_max` seed changed to 0 (wrong for columns whose maximum is negative).
Those need the large, tiny or all-zero input profiles.

One gap in the original protocol, covered by `test_cancellation_breaks_raw_moment_variance`, is that a `layernorm` that takes the
variance as `E[x^2] - mean^2` passes the strict checker, because the 2e-3 tolerance absorbs the rounding on the original cases. The new cancellation probe rejects it.

### Scan of recorded kernels

`scan.py` reads every attempt in `results.jsonl` (325 kernels, comments skipped) and flags any code line that
names the grader, task file, oracle or sandbox, uses a file, process, network or dynamic-import call, or
refers to the harness paths. It flagged 0 lines (`scan.txt`). The scanner is a pattern match, so it shows no
kernel *mentions* these things, not that none could find another way; the container also has no network and
a read-only filesystem. A unit test checks that it flags a kernel that reads `tasks.py`. The graded file can
still read the oracle in `tasks.py` inside the container; the scan is what checks that none did.

## Design boundaries

- **Correctness, not speed.** The simulator says nothing about performance on Trainium. The overlapping-tile
  mutants show what an output check cannot see.
- **One model.** Only `claude-sonnet-5-5`, 3 trials per task, so it can show large differences, not small ones.
  The docs effect is large; the memory result (no difference) could hide a small one.
- **Small kernels.** Each task is one short kernel. Real NKI work (multi-kernel fusion, DMA scheduling,
  layouts for large models) is not covered.
- **The checker is written by the author.** The planted bugs are the kinds the strict checker was designed
  to catch, so "0 of 176" is not a promise about bugs a model writes.
- **Docs are one particular file.** "Docs" means the `neuron-nki-writing` skill at the commit cloned by
  `experiment.sh`; no other documentation was tried.
- **Environment.** The NKI version is pinned in the `Dockerfile`. Results depend on it, on the model and on
  the prompt in `agent.py`.
- **Study cost.** The hard cap was 450 model calls over the whole study. The file holds 325 recorded calls. The
  run hit a usage limit part-way and was resumed; calls from the interrupted runs were not recorded, at most
  12, so the true total is at most 337.
- **Related work.** [NKI-Agent](https://arxiv.org/abs/2607.04395) (AWS, 2026) runs a compile, verify and fix loop on
  real Trn1 hardware over a much larger task set. This project is far smaller and asks a narrower question:
  what does the verify step miss?

## Repository map

| Path | What it is |
|---|---|
| `tasks.py` | task specs, shapes shown and hidden, NumPy oracles |
| `check.py` | the checker: shapes, edge shapes, input profiles, NaN-filled output |
| `grade.py`, `sandbox.py`, `Dockerfile` | grading inside the locked-down container |
| `agent.py` | the model loop: prompts, memory modes, call cap, resume |
| `refs/` | one hand-written reference kernel per task |
| `mutate.py`, `mutate.sh`, `mutants_report.py` | planted-bug experiment |
| `experiment.sh`, `report.py`, `analysis.py`, `scan.py` | run and summarise the study |
| `test_bench.py` | offline tests, no model calls |

## Committed raw evidence

| File | Contents |
|---|---|
| `results.jsonl` | every run: variant, task, trial, rounds, and each attempt's code and error |
| `results_summary.md` | the table from `report.py` |
| `analysis.txt` | per-task table, group table, error classes |
| `mutants.jsonl` | each planted bug and what the three checkers said |
| `mutants_summary.md` | the table above, from `mutants_report.py` |
| `scan.txt` | output of the kernel scan |
