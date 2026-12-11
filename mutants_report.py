"""Summarise mutants.jsonl: per task, how many planted bugs each checker passed."""

import json
import sys
from collections import defaultdict

from tasks import TASKS

LEVELS = ("one shape", "several shapes", "strict")


def summarise(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    lines = ["| task | planted | rejected by simulator | ran, passed all checkers | ran, wrong output | "
             "one shape passed | several shapes passed | strict passed |", "|---|---|---|---|---|---|---|---|"]
    total = defaultdict(int)
    first = list(TASKS)[:7]  # the original seven tasks; the rest were added later
    groups = [(t, by[t]) for t in sorted(by)] + [
        ("original 7 tasks", [r for r in rows if r["task"] in first]),
        ("new 10 tasks", [r for r in rows if r["task"] not in first]), ("all", rows)]
    for task, rs in groups:
        ran = [r for r in rs if r["strict"] != "crashed"]
        wrong = [r for r in ran if r["strict"] == "wrong output" or r["several shapes"] == "wrong output"
                 or r["one shape"] == "wrong output"]
        same = [r for r in ran if r not in wrong]
        cells = [len(rs), len(rs) - len(ran), len(same), len(wrong)] + [sum(r[lv] == "passed" for r in wrong) for lv in LEVELS]
        lines.append(f"| {task} | " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    with open(sys.argv[1] if len(sys.argv) > 1 else "mutants.jsonl") as f:
        print(summarise([json.loads(line) for line in f]))
