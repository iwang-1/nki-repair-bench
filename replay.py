"""Regrade accepted final attempts from the frozen study, without making model calls.

The strict-v2 grader runs the original strict cases first. Abort if any
historical pass cannot be reproduced, rather than counting it as a new miss.
"""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "results.jsonl"
EVIDENCE = ROOT / "evidence" / "replay.json"
GRADER = ("Dockerfile", "grade.py", "check.py", "probes.py", "tasks.py", "sandbox.py")


def digests():
    paths = (STUDY, *(ROOT / name for name in GRADER))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def accepted(rows):
    """Keep the source line number as a key back into results.jsonl."""
    result = {}
    seen = set()
    for line, row in enumerate(rows, 1):
        key = row["variant"], row["task"], row["trial"]
        if key in seen or row["rounds"] != len(row["attempts"]):
            raise ValueError(f"duplicate or incomplete record on line {line}")
        if row.get("protocol", "strict") != "strict":
            raise ValueError(f"unexpected protocol on line {line}")
        seen.add(key)
        if row["passed"]:
            if not row["attempts"] or row["attempts"][-1][1]:
                raise ValueError(f"no successful final attempt on line {line}")
            result[line] = row
    if not result:
        raise ValueError("the study contains no accepted kernels")
    return result


def regrade(item):
    # Import only on a real replay. Verifying committed evidence needs just Python.
    import sandbox

    line, row = item
    source = row["attempts"][-1][0]
    verdict = sandbox.grade(row["task"], source, protocol="strict-v2")
    out = {"line": line, "task": row["task"], "passed": verdict["passed"]}
    if not verdict["passed"]:
        if "probe" not in verdict:
            raise RuntimeError(f"legacy verdict drift on line {line}: {verdict['error']}")
        out.update(probe=verdict["probe"], kind=verdict["kind"], error=verdict["error"])
    return out


def validate(evidence, original):
    if evidence["sha256"] != digests():
        raise ValueError("grader or study changed, rerun the replay")
    entries = evidence["verdicts"]
    if [v["line"] for v in entries] != list(original):
        raise ValueError("one ordered verdict per accepted line is required")
    for v in entries:
        if v["task"] != original[v["line"]]["task"] or type(v["passed"]) is not bool:
            raise ValueError(f"invalid verdict for line {v['line']}")
        if not v["passed"] and not all(v.get(k) for k in ("probe", "kind", "error")):
            raise ValueError(f"incomplete failure record for line {v['line']}")


def markdown(evidence, original):
    verdicts = evidence["verdicts"]
    failed = [v for v in verdicts if not v["passed"]]
    total = Counter(v["task"] for v in verdicts)
    misses = Counter(v["task"] for v in failed)
    lines = [
        "# Rechecking the recorded kernels", "",
        f"The original checker accepted {len(verdicts)} final attempts. Every one passed the original cases again.",
        f"With the additional probes, **{len(verdicts) - len(failed)} passed and {len(failed)} failed**.",
        "These are regraded submissions. No model saw the new feedback or had a chance to repair its code.", "",
        "Each run counts once, including identical source generated in separate trials. Only the first failing",
        "probe per run is recorded. The probes were designed after the study and cover selected cases.",
        "This comparison does not estimate a general error rate.", "",
        "| Task | Accepted by original checker | Still accepted | Newly rejected |",
        "|---|---:|---:|---:|",
    ]
    for name in sorted(total):
        lines.append(f"| `{name}` | {total[name]} | {total[name] - misses[name]} | {misses[name]} |")
    if failed:
        lines.extend(["", "## First failing probes", "",
                      "| Study line | Task | Trial | Memory | Docs | Probe | Verdict |",
                      "|---:|---|---:|---|---|---|---|"])
        for v in failed:
            row = original[v["line"]]
            attrs = dict(part.split("=", 1) for part in row["variant"].split() if "=" in part)
            lines.append(f"| {v['line']} | `{v['task']}` | {row['trial']} | {attrs['memory']} | "
                         f"{attrs['docs']} | `{v['probe']}` | {v['kind']} |")
    lines.extend(["", "Line numbers refer to [results.jsonl](../results.jsonl), starting at 1. "
                  "[Machine-readable verdicts](replay.json) include grader and study hashes and the first error.",
                  "Run `python3 replay.py --verify` to check the files or `python3 replay.py` to regrade in Docker."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check the committed files without Docker or NumPy")
    parser.add_argument("--workers", type=int, default=1, help="parallel Docker containers")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    original = accepted([json.loads(line) for line in STUDY.read_text().splitlines()])
    report = EVIDENCE.with_suffix(".md")
    if args.verify:
        evidence = json.loads(EVIDENCE.read_text())
        validate(evidence, original)
        if report.read_text() != markdown(evidence, original):
            raise ValueError("replay table differs from replay.json")
        print(f"Verified hashes, {len(original)} verdict records and their summary.")
        return
    evidence = {"sha256": digests(), "verdicts": []}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, verdict in enumerate(pool.map(regrade, original.items()), 1):
            evidence["verdicts"].append(verdict)
            if n % 10 == 0 or not verdict["passed"]:
                print(f"{n}/{len(original)}  line {verdict['line']}  {verdict.get('probe', 'ok')}", flush=True)
    validate(evidence, original)
    text = markdown(evidence, original)
    EVIDENCE.parent.mkdir(exist_ok=True)
    EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n")
    report.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
