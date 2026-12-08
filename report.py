"""Summarise results.jsonl as a Markdown table."""

import json
import sys
from collections import defaultdict


def table(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["variant"]].append(r)
    lines = ["| variant | runs | passed first try | passed after repair | mean rounds when passed |",
             "|---|---|---|---|---|"]
    for variant, rs in sorted(by.items()):
        won = [r["rounds"] for r in rs if r["passed"]]
        lines.append(f"| {variant} | {len(rs)} | {sum(n == 1 for n in won)} | {len(won)} | "
                     f"{sum(won) / len(won):.2f} |" if won else f"| {variant} | {len(rs)} | 0 | 0 | - |")
    return "\n".join(lines)


if __name__ == "__main__":
    with open(sys.argv[1] if len(sys.argv) > 1 else "results.jsonl") as f:
        print(table([json.loads(line) for line in f]))
