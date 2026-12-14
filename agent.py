"""Ask a model for a kernel, grade it in the simulator, feed the error back, repeat.

Variants compare two choices an agent builder has to make:
  memory: "history" keeps every attempt in context; "fresh" shows only the latest one.
  docs:   "none", or a skill file such as AWS's neuron-nki-writing SKILL.md (--skill).
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import sandbox
from tasks import TASKS

SYSTEM = """You write AWS Neuron Kernel Interface (NKI) kernels for Trainium.
Reply with exactly one Python code block defining a function named `kernel`, decorated with @nki.jit,
using `import nki` and `import nki.language as nl`. Its parameters are the inputs in the order given,
then the output tensor, which it must fill and return. Read sizes from .shape; the kernel is graded
on several shapes."""


def prompt(task, attempts, memory):
    spec, cases = TASKS[task][0], TASKS[task][1]
    text = f"Task: {spec}\nExample input shapes: {cases[0]}"
    for code, error in attempts if memory == "history" else attempts[-1:]:
        text += f"\n\nA previous attempt:\n```python\n{code}\n```\nIt failed in the NKI CPU simulator:\n{error}"
    return text


def extract(reply):
    blocks = re.findall(r"```[\w+-]*[ \t]*\n(.*?)```", reply, re.S)
    # A reply can close a fence it never opened; that stray line is not code.
    return blocks[-1] if blocks else re.sub(r"(?m)^[ \t]*```[\w+-]*[ \t]*$", "", reply)


def claude(model, system, user):
    # An empty directory and no tools or settings, so nothing on this machine reaches the model.
    with tempfile.TemporaryDirectory() as empty:
        done = subprocess.run(
            [os.environ.get("CLAUDE_BIN", "claude"), "-p", "--model", model, "--tools", "",
             "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
             "--no-session-persistence", "--system-prompt", system, "--output-format", "json"],
            input=user, capture_output=True, text=True, cwd=empty, timeout=600,
        )
    try:
        data = json.loads(done.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"model call failed: {done.stderr[-500:] or done.stdout[-500:]}")
    if data.get("is_error"):
        raise RuntimeError(f"model call failed: {data.get('result')}")
    return data["result"]


def solve(task, ask, system, memory="history", rounds=4, grade=sandbox.grade):
    attempts = []
    for n in range(1, rounds + 1):
        code = extract(ask(system, prompt(task, attempts, memory)))
        if re.search(r"\bnumpy\b", code):
            verdict = {"passed": False, "error": "NumPy is not allowed inside a kernel."}
        else:
            verdict = grade(task, code)
        attempts.append((code, verdict["error"]))
        if verdict["passed"]:
            return {"passed": True, "rounds": n, "attempts": attempts}
    return {"passed": False, "rounds": rounds, "attempts": attempts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="claude-sonnet-5-5")
    p.add_argument("--memory", choices=["history", "fresh"], default="history")
    p.add_argument("--skill", type=Path, help="markdown file added to the system prompt")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--tasks", nargs="*", default=list(TASKS))
    p.add_argument("--max-calls", type=int, help="hard cap on model calls for this variant; a run only starts "
                   "if all its rounds still fit under the cap")
    p.add_argument("--out", type=Path, default=Path("results-v2.jsonl"))
    args = p.parse_args()
    system = SYSTEM + (f"\n\nReference:\n{args.skill.read_text()}" if args.skill else "")
    variant = f"{args.model} memory={args.memory} docs={args.skill.parent.name if args.skill else 'none'}"
    # Resume: runs already in the output file are kept and their calls count against the cap.
    seen = {}
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            r = json.loads(line)
            if r.get("protocol", "strict") != sandbox.DEFAULT_PROTOCOL:
                p.error("cannot mix grader versions in a study, choose a new --out file")
            if r["variant"] == variant and r["task"] in args.tasks:
                seen[(r["trial"], r["task"])] = r["rounds"]
    calls = sum(seen.values())
    # Trials are the outer loop, so a cap that cuts the study short removes whole trials, not whole tasks.
    for trial in range(args.trials):
        for task in args.tasks:
            if (trial, task) in seen:
                continue
            if args.max_calls is not None and calls + args.rounds > args.max_calls:
                print(variant, "stopping: call cap reached", calls, flush=True)
                return
            r = solve(task, lambda s, u: claude(args.model, s, u), system, args.memory, args.rounds)
            calls += r["rounds"]
            with args.out.open("a") as f:
                f.write(json.dumps({"protocol": sandbox.DEFAULT_PROTOCOL, "variant": variant, "task": task, "trial": trial, **r}) + "\n")
            print(variant, task, trial, "PASS" if r["passed"] else "FAIL", f"rounds={r['rounds']}", f"calls={calls}", flush=True)


if __name__ == "__main__":
    main()
