"""Count NKI API calls for every accepted final kernel and compare with the reference kernel.

python3 perf.py   runs in Docker, writes evidence/opcounts.json and evidence/opcounts.md
"""

import json
import statistics
from concurrent.futures import ThreadPoolExecutor

import replay
import sandbox
from tasks import TASKS

OUT = replay.ROOT / "evidence" / "opcounts.json"
SLOW = 5  # a kernel making more than this many times the reference's calls is flagged


def accepted():
    """(study file, line, row) for every passing run in both study files."""
    for name in ("results.jsonl", "results-v2.jsonl"):
        for line, text in enumerate((replay.ROOT / name).read_text().splitlines(), 1):
            row = json.loads(text)
            if row["passed"]:
                yield name, line, row


def one(item):
    name, line, row = item
    got = sandbox.count_ops(row["task"], row["attempts"][-1][0])
    if "ops" not in got:
        raise RuntimeError(f"{name} line {line}: {got}")
    return {"file": name, "line": line, "task": row["task"], "docs": not row["variant"].endswith("docs=none"),
            "ops": got["ops"]}


def markdown(evidence):
    ref, rows = evidence["reference"], evidence["kernels"]
    out = ["# NKI API calls per accepted kernel", "",
           "Each accepted final kernel was run once on its task's shown input and the calls it makes into `nki`",
           "were counted (`opcount.py`). This is a work proxy, not a timing: the simulator has no cost model.",
           f"A kernel is flagged *heavy* above {SLOW}x the reference kernel's count.", "",
           "| Task | Reference | With docs: median | With docs: heavy | No docs: median | No docs: heavy |",
           "|---|---:|---:|---:|---:|---:|"]
    for task in TASKS:
        cells = []
        for docs in (True, False):
            mine = [r["ops"] for r in rows if r["task"] == task and r["docs"] == docs]
            cells += [f"{statistics.median(mine):g}" if mine else "-", f"{sum(o > SLOW * ref[task] for o in mine)}/{len(mine)}"]
        out.append(f"| `{task}` | {ref[task]} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main():
    ref = {t: sandbox.count_ops(t, (replay.ROOT / "refs" / f"{t}.py").read_text())["ops"] for t in TASKS}
    with ThreadPoolExecutor(max_workers=4) as pool:
        kernels = list(pool.map(one, accepted()))
    evidence = {"reference": ref, "kernels": kernels}
    OUT.write_text(json.dumps(evidence, indent=1) + "\n")
    OUT.with_suffix(".md").write_text(markdown(evidence))
    print(markdown(evidence))


if __name__ == "__main__":
    main()
