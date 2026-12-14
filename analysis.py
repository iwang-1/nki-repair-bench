"""Failure analysis of results.jsonl: per task and docs setting, plus what the failed attempts said."""

import json
import re
import sys
from collections import Counter, defaultdict

from tasks import TASKS


def error_class(error):
    """Short label for a failed attempt's error text."""
    if error.startswith("wrong output"):
        return "wrong output on a hidden shape or input profile"
    if error.startswith("NumPy is not allowed"):
        return "used NumPy inside the kernel"
    if error.startswith("timed out"):
        return "timed out"
    lines = [l.strip() for l in error.splitlines() if l.strip()]
    last = next((l for l in reversed(lines) if re.match(r"^[A-Za-z_.]*(Error|Exception)", l)), lines[-1] if lines else "")
    return re.sub(r"\d+", "N", last)[:110]


def tables(rows):
    first = list(TASKS)
    out = ["| task | docs: first try | docs: mean rounds | no docs: first try | no docs: mean rounds | no docs: runs failed |",
           "|---|---|---|---|---|---|"]
    for task in first:
        cells = []
        for docs in ("neuron-nki-writing", "none"):
            rs = [r for r in rows if r["task"] == task and r["variant"].endswith(f"docs={docs}")]
            won = [r["rounds"] for r in rs if r["passed"]]
            mean = f"{sum(r['rounds'] for r in rs) / len(rs):.2f}" if rs else "-"
            cells += [f"{sum(n == 1 for n in won)}/{len(rs)}", mean]
            if docs == "none":
                cells.append(f"{len(rs) - len(won)}")
        out.append(f"| {task} | " + " | ".join(cells) + " |")
    errs = defaultdict(Counter)
    for r in rows:
        docs = "docs" if "docs=none" not in r["variant"] else "no docs"
        for _, error in r["attempts"]:
            if error:
                errs[docs][error_class(error)] += 1
    return "\n".join(out), errs


if __name__ == "__main__":
    with open(sys.argv[1] if len(sys.argv) > 1 else "results.jsonl") as f:
        rows = [json.loads(line) for line in f]
    table, errs = tables(rows)
    print(table)
    old7 = list(TASKS)[:7]
    print("\n| group | setting | runs | first try | passed | calls |\n|---|---|---|---|---|---|")
    for label, keep in (("original 7 tasks", lambda t: t in old7), ("new 10 tasks", lambda t: t not in old7)):
        for docs in ("neuron-nki-writing", "none"):
            for memory in ("history", "fresh"):
                rs = [r for r in rows if keep(r["task"]) and r["variant"].endswith(f"memory={memory} docs={docs}")]
                print(f"| {label} | {'docs' if docs != 'none' else 'no docs'}, {memory} | {len(rs)} | "
                      f"{sum(r['passed'] and r['rounds'] == 1 for r in rs)} | {sum(r['passed'] for r in rs)} | "
                      f"{sum(r['rounds'] for r in rs)} |")
    fails = [r for r in rows if not r["passed"]]
    print("\nRuns that never passed:", [(r["variant"].split(" ", 1)[1], r["task"], r["trial"]) for r in fails])
    for docs, counts in errs.items():
        print(f"\nFailed attempts, {docs} ({sum(counts.values())}):")
        for text, n in counts.most_common(12):
            print(f"  {n:3d}  {text}")
