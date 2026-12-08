# nki-repair-bench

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
**The model experiment has not been run yet, so there are no results here.**

## Tasks

`add`, `scaled_relu`, `row_sum`, `col_sum`, `rms_norm`, `softmax`, `matmul`. Each is graded on
several shapes against a NumPy oracle; only the first shape is shown to the model.
`refs/` has a hand-written kernel for each.

Things the simulator rejects that NumPy habits would get wrong:

- a slice that runs past the end of a tensor (clamp the last tile yourself);
- dividing by a tensor (multiply by `nl.reciprocal`);
- using a PSUM value, such as a transpose result, as the matmul's left operand (copy it to SBUF);
- a partition dimension over 128 (tile it).

## Run it

Needs Docker and a signed-in `claude` CLI (`./login.sh` once).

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
