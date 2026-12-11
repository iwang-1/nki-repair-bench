# nki-repair-bench

[![CI](https://github.com/iwang-1/nki-repair-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/nki-repair-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Can an AI agent write [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)
kernels for AWS Trainium, and what helps it? This benchmark runs the loop without Trainium hardware:
a model writes a kernel, NKI's CPU simulator (`nki.simulate`) runs it, and the error or wrong output
goes back to the model.

It compares two design choices:

- **Memory:** keep every attempt in context, or start fresh with only the latest one.
- **Docs:** no reference, or AWS's `neuron-nki-writing` skill from
  [neuron-agentic-development](https://github.com/aws-neuron/neuron-agentic-development).

## Status

The grader, tasks, reference kernels and agent loop work and are tested.
The checker has been measured with planted bugs (below).
The model experiment has been run once (results below).

## Results

`./experiment.sh` ran `claude-sonnet-5-5` on all 7 tasks, 3 trials each, in four settings (84 runs, 129 kernels written). "Docs" means the AWS-published NKI-writing skill file from
[neuron-agentic-development](https://github.com/aws-neuron/neuron-agentic-development) was put in the prompt. "History" means every earlier attempt stays in context; "fresh" means only the latest one does. Raw results are in `results.jsonl`.

| variant | runs | passed first try | passed after repair | mean rounds when passed |
|---|---|---|---|---|
| docs, fresh memory | 21 | 20 | 21 | 1.05 |
| no docs, fresh memory | 21 | 3 | 21 | 2.05 |
| docs, full history | 21 | 20 | 21 | 1.05 |
| no docs, full history | 21 | 2 | 21 | 2.05 |

- **The docs mattered a lot.** Without them the model passed first try in 5 of 42 runs. With them it passed first try in 40 of 42.
- **Memory did not matter here.** Keeping the full history or starting fresh gave the same result.
- **Every run eventually passed.** The simulator's error messages were enough for the model to repair its own kernels in about one extra round.
- **I read the work before trusting it.** None of the 129 kernels mentions the grader, the task file or the oracle, so no run reached around the checker.

What this does not show: it is one model, seven small kernels and three trials each, so it can spot large differences, not small ones. The kernels were checked for correctness in the simulator, not for speed on Trainium, and the checker could still miss subtle bugs (see the planted-bug results above).

## Tasks

`add`, `scaled_relu`, `row_sum`, `col_sum`, `rms_norm`, `softmax`, `matmul`. Each is graded against a
NumPy oracle on the shapes in `tasks.py`, plus 1, 127 and 129 rows, with normal, large, tiny and
all-zero inputs. The output starts as NaN, so an element the kernel never writes fails. Softmax
therefore has to be numerically stable.
`refs/` has a hand-written kernel for each.

## Does the checker catch bugs?

`./mutate.sh` plants one bug at a time in each reference kernel (swapped op, changed constant,
deleted statement, loop that stops after the first tile) and runs three checkers on it.

Of 116 planted bugs, 48 were rejected by the simulator itself. The other 68 ran, and 6 of those
give the same output as the original: the loop step drops from 128 to 64, so tiles overlap and
work is repeated. The remaining 62 produce wrong results on some input:

| Checker | Wrong kernels it passed |
|---|---|
| One shape, one random input | 7 of 62 |
| Several shapes, random inputs | 4 of 62 |
| Strict (what the benchmark uses) | 0 of 62 |

The four that several shapes could not catch: softmax adding the row maximum where it should
subtract it (overflows on large inputs), and three errors in the RMS norm epsilon (visible only on
tiny or zero inputs).

Read this with care: the strict checker was written by someone who knew the kinds of bugs being
planted, so 0 of 62 is not a promise about bugs a model writes. The 6 overlapping-tile kernels show
what no output check can see: they are slower, and this benchmark does not measure speed.

## Related work

[NKI-Agent](https://arxiv.org/abs/2607.04395) (AWS, 2026) runs a compile, verify and fix loop on
real Trn1 hardware over a much larger task set, comparing outputs on random inputs. This project is
far smaller, uses only the simulator, and asks a narrower question: what does the verify step miss?

Things the simulator rejects that NumPy habits would get wrong:

- a slice that runs past the end of a tensor (clamp the last tile yourself);
- dividing by a tensor (multiply by `nl.reciprocal`);
- using a PSUM value, such as a transpose result, as the matmul's left operand (copy it to SBUF);
- a partition dimension over 128 (tile it).

## Run it

Needs Docker, Python 3 with `numpy` (`pip install numpy`), and a signed-in `claude` CLI (`./login.sh` once, only for the experiment).

```sh
docker build --load --platform linux/amd64 -t nki-repair-bench .
python3 -m unittest      # no model calls
./experiment.sh          # up to 336 model calls
```

Generated code is untrusted, so it runs in a container with no network, a read-only filesystem and
no capabilities. The graded file can still read the oracle in `tasks.py`; read passing kernels in
`results.jsonl` before trusting a score.

## Limits

- The simulator checks correctness and NKI's constraints. It says nothing about speed on Trainium.
- Seven small kernels and three trials per task: enough to spot large differences, not small ones.
- Results depend on the model and the NKI version (pinned in the `Dockerfile`).
