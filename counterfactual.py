"""Why did docs-run kernels fail the later probes more often? Test the suspected cause.

Each rejected kernel gets the smallest edit that removes one suspected flaw, then is regraded
under strict-v2. If it passes, that flaw explains the rejection. No model calls.

python3 counterfactual.py            regrade in Docker, write evidence/counterfactual.{json,md}
python3 counterfactual.py --verify   check the committed files offline
"""

import argparse
import json
import re
from pathlib import Path

import replay

OUT = replay.ROOT / "evidence" / "counterfactual.json"
NEG = "float('-inf')"
MASK = ("pre = nl.ndarray(x.shape, dtype=nl.float32, buffer=nl.sbuf)\n        "
        "nisa.affine_select(dst=pre, pattern=[[-1, x.shape[1]]], channel_multiplier=1, offset={row},\n"
        "                           on_true_tile=x, on_false_value=float('-inf'), cmp_op=nl.greater_equal)\n        ")


def mask_before_max(row):
    """Take the softmax shift from the unmasked prefix only, not from the whole row."""
    return [("nisa.tensor_reduce(dst=mx, data=x,", MASK.format(row=row) + "nisa.tensor_reduce(dst=mx, data=pre,"),
            ("data=x, op=nl.exp", "data=pre, op=nl.exp")]


SENTINEL = "finite value used as minus infinity"
SHIFT = "softmax shift taken over the masked-out future too"
MOMENTS = "variance computed as E[x^2] - mean^2"
# study line -> (suspected flaw, [(old text, new text), ...])
FIXES = {
    99: (SENTINEL, [("-30000.0", NEG)]),
    101: (SHIFT, mask_before_max("r0")),
    117: (SENTINEL, [("-1e30", NEG)]),
    123: (MOMENTS, [
        ("nisa.tensor_tensor(dst=sq, data1=x, data2=x, op=nl.multiply)",
         "centred = nl.ndarray((p, M), dtype=nl.float32, buffer=nl.sbuf)\n        "
         "nisa.tensor_scalar(dst=centred, data=x, op0=nl.subtract, operand0=mean)\n        "
         "nisa.tensor_tensor(dst=sq, data1=centred, data2=centred, op=nl.multiply)"),
        ("nisa.tensor_tensor(dst=var, data1=ex2, data2=m2, op=nl.subtract)",
         "nisa.tensor_scalar(dst=var, data=ex2, op0=nl.multiply, operand0=1.0)")]),
    129: (SENTINEL, [("-30000.0", NEG)]),
    130: (SENTINEL, [("-1.0e30", NEG)]),
    135: (SENTINEL, [("-3.0e38", NEG)]),
    142: (SENTINEL, [("-3.0e38", NEG)]),
    163: (SHIFT, mask_before_max("i0")),
    164: (SENTINEL, [("-1e30", NEG)]),
}


def load():
    rows = replay.accepted([json.loads(line) for line in replay.STUDY.read_text().splitlines()])
    verdicts = json.loads(replay.EVIDENCE.read_text())["verdicts"]
    return rows, [v["line"] for v in verdicts if not v["passed"]]


def patch(line, source):
    for old, new in FIXES[line][1]:
        if old not in source:
            raise ValueError(f"line {line}: {old!r} is not in the recorded kernel")
        source = source.replace(old, new)
    return source


def per_row(source):
    """True if the kernel loads one row at a time, so no mask or sentinel is needed."""
    return bool(re.search(r"load\(a\[(\w+):\1 \+ 1,", source))


def markdown(evidence, rows):
    out = ["# Why docs-run kernels failed the later probes more often", "",
           "Each rejected kernel was given the smallest edit that removes one suspected flaw and regraded",
           "under strict-v2. The edits are in [counterfactual.py](../counterfactual.py). No model calls.", "",
           "| Study line | Task | Docs | Flaw removed | After the edit |", "|---:|---|---|---|---|"]
    for v in evidence["verdicts"]:
        row = rows[v["line"]]
        docs = "none" if row["variant"].endswith("docs=none") else "yes"
        out.append(f"| {v['line']} | `{row['task']}` | {docs} | {FIXES[v['line']][0]} | "
                   f"{'passes' if v['passed'] else 'still fails'} |")
    out += ["", "## How accepted `causal_softmax` kernels are written", "",
            "| Docs | Accepted | One row per loop step | Still passing strict-v2 |", "|---|---:|---:|---:|"]
    rejected = {v["line"] for v in evidence["verdicts"]}
    for label, docs in (("yes", False), ("none", True)):
        mine = {n: r for n, r in rows.items()
                if r["task"] == "causal_softmax" and r["variant"].endswith("docs=none") == docs}
        out.append(f"| {label} | {len(mine)} | {sum(per_row(r['attempts'][-1][0]) for r in mine.values())} | "
                   f"{len(set(mine) - rejected)} |")
    return "\n".join(out) + "\n"


def validate(evidence, rows, rejected):
    if evidence["sha256"] != replay.digests():
        raise ValueError("grader or study changed, rerun the counterfactual")
    if [v["line"] for v in evidence["verdicts"]] != rejected or sorted(FIXES) != rejected:
        raise ValueError("one verdict and one fix per rejected kernel are required")
    for line in rejected:
        patch(line, rows[line]["attempts"][-1][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows, rejected = load()
    report = OUT.with_suffix(".md")
    if args.verify:
        evidence = json.loads(OUT.read_text())
        validate(evidence, rows, rejected)
        if report.read_text() != markdown(evidence, rows):
            raise ValueError("table differs from counterfactual.json")
        print(f"Verified hashes and {len(rejected)} verdicts.")
        return
    evidence = {"sha256": replay.digests(), "verdicts": []}
    for line in rejected:
        row = rows[line]
        patched = dict(row, attempts=[(patch(line, row["attempts"][-1][0]), "")])
        import sandbox
        verdict = sandbox.grade(row["task"], patched["attempts"][-1][0])
        evidence["verdicts"].append({"line": line, **verdict})
        print(line, row["task"], "passes" if verdict["passed"] else verdict["error"][-600:], flush=True)
    validate(evidence, rows, rejected)
    OUT.write_text(json.dumps(evidence, indent=2) + "\n")
    report.write_text(markdown(evidence, rows))


if __name__ == "__main__":
    main()
