"""Draw the README figures from results.jsonl and evidence/replay.json. Standard library only.

python3 charts.py   writes docs/*-light.svg and docs/*-dark.svg
"""

import json
from html import escape
from pathlib import Path

from tasks import TASKS

ROOT = Path(__file__).parent
FONT = "font-family='-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif'"
MONO = "font-family='ui-monospace,SFMono-Regular,Menlo,Consolas,monospace'"
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", dim="#666666", line="#dddddd",
                  docs="#257de0", none="#f47230", ok="#008a17", bad="#c62f30"),
    "dark": dict(bg="#0d1117", ink="#efefef", dim="#9c9c9c", line="#30363d",
                 docs="#338ced", none="#e76624", ok="#0aac23", bad="#eb6263"),
}
SETTINGS = (("docs", "docs=neuron-nki-writing", "with AWS skill file"), ("none", "docs=none", "no docs"))
# The repair loop shown in the README: (variant ending, task, trial) and one verbatim code line per round.
LOOP = ("memory=history docs=none", "causal_softmax", 0)
LOOP_LINES = ("ip = nl.arange(p)[:, None]", "o = nl.divide(e, s)",
              "mx = nl.max(x, axis=1, keepdims=True)", "nl.ones((1, M - n), dtype=nl.float32, buffer=nl.sbuf), -1e30)")


def load():
    rows = [json.loads(line) for line in (ROOT / "results.jsonl").read_text().splitlines()]
    replay = json.loads((ROOT / "evidence" / "replay.json").read_text())["verdicts"]
    return rows, {v["line"]: v for v in replay}


def arm(rows, suffix):
    return [r for r in rows if r["variant"].endswith(suffix)]


def text(x, y, s, fill, size=13, anchor="start", extra=FONT):
    return f"<text x='{x}' y='{y}' fill='{fill}' font-size='{size}' text-anchor='{anchor}' {extra}>{escape(str(s))}</text>"


def bar(x, y, w, h, fill, vertical=False):
    """A bar with a rounded data end and a square baseline."""
    if (h if vertical else w) <= 0:
        return ""
    r = min(4, w / 2, h / 2)
    if vertical:
        d = f"M{x},{y + h}V{y + r}Q{x},{y} {x + r},{y}H{x + w - r}Q{x + w},{y} {x + w},{y + r}V{y + h}Z"
    else:
        d = f"M{x},{y}H{x + w - r}Q{x + w},{y} {x + w},{y + r}V{y + h - r}Q{x + w},{y + h} {x + w - r},{y + h}H{x}Z"
    return f"<path d='{d}' fill='{fill}'/>"


def svg(t, height, title, body):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='820' height='{height}' viewBox='0 0 820 {height}' "
            f"role='img' aria-label='{escape(title)}'><title>{escape(title)}</title>"
            f"<rect width='820' height='{height}' fill='{t['bg']}'/>" + "".join(body) + "</svg>\n")


def legend(t, rows, y):
    out, x = [], 16
    for key, suffix, label in SETTINGS:
        out += [f"<rect x='{x}' y='{y - 10}' width='12' height='12' rx='3' fill='{t[key]}'/>",
                text(x + 18, y, f"{label} ({len(arm(rows, suffix))} runs)", t["ink"])]
        x += 230
    return out


def passed_by_round(rows, suffix):
    return [sum(r["passed"] and r["rounds"] <= n for r in arm(rows, suffix)) for n in range(1, 5)]


def rounds_chart(t, rows, replay):
    total = max(len(arm(rows, s)) for _, s, _ in SETTINGS)
    base, top = 290, 80
    body = [text(16, 26, "Runs with a passing kernel, by repair round", t["ink"], 16)] + legend(t, rows, 52)
    body.append(f"<path d='M16,{base}H804' stroke='{t['line']}'/>")
    for i, (key, suffix, _) in enumerate(SETTINGS):
        for n, value in enumerate(passed_by_round(rows, suffix)):
            x, h = 60 + n * 195 + i * 50, round((base - top) * value / total, 1)
            body += [bar(x, round(base - h, 1), 48, h, t[key], vertical=True),
                     text(x + 24, round(base - h - 7, 1), value, t["ink"], anchor="middle")]
    body += [text(109 + n * 195, base + 20, f"round {n + 1}", t["dim"], anchor="middle") for n in range(4)]
    return svg(t, 320, "Cumulative passing runs by repair round, with and without docs", body)


def tasks_chart(t, rows, replay):
    body = [text(16, 26, "Passed on the first try, per task (runs out of 6)", t["ink"], 16)] + legend(t, rows, 52)
    for n, task in enumerate(TASKS):
        y = 72 + n * 34
        body.append(text(150, y + 18, task, t["ink"], 12, "end", MONO))
        for i, (key, suffix, _) in enumerate(SETTINGS):
            value = sum(r["passed"] and r["rounds"] == 1 for r in arm(rows, suffix) if r["task"] == task)
            body += [bar(160, y + i * 14, value * 100, 12, t[key]),
                     text(166 + value * 100, y + i * 14 + 10, value, t["dim"], 11)]
    return svg(t, 72 + len(TASKS) * 34 + 8, "First-try passes per task, with and without docs", body)


def loop_record(rows):
    ending, task, trial = LOOP
    for line, r in enumerate(rows, 1):
        if r["variant"].endswith(ending) and r["task"] == task and r["trial"] == trial:
            return line, r
    raise ValueError("repair loop record is missing")


def message(error):
    """The one line of a recorded error worth showing."""
    lines = [l for l in error.splitlines() if l.strip() and not l.startswith(("-", "For simplicity"))]
    return lines[-1]


def loop_chart(t, rows, replay):
    line, record = loop_record(rows)
    body = [text(16, 26, f"One recorded repair loop: {record['task']}, no docs (results.jsonl line {line})",
                 t["ink"], 16)]
    steps = []
    for n, ((code, error), shown) in enumerate(zip(record["attempts"], LOOP_LINES, strict=True), 1):
        if shown not in code:
            raise ValueError(f"round {n} no longer contains {shown!r}")
        steps.append((f"Round {n}", not error, shown, message(error) if error else "passed the original strict checker"))
    later = replay[line]
    if not later["passed"]:
        steps.append(("Later replay, no model call", False, "same code as round 4",
                      f"rejected by the {later['probe']} probe: {later['kind']}"))
    y = 44
    for label, ok, shown, said in steps:
        colour = t["ok"] if ok else t["bad"]
        body += [f"<rect x='16' y='{y}' width='788' height='72' rx='6' fill='none' stroke='{t['line']}'/>",
                 f"<rect x='16' y='{y}' width='4' height='72' fill='{colour}'/>",
                 text(32, y + 20, label, t["ink"], 13),
                 text(788, y + 20, "✓ pass" if ok else "✗ fail", colour, 13, "end"),
                 text(32, y + 42, shown, t["ink"], 12, extra=MONO),
                 text(32, y + 61, said if len(said) <= 108 else said[:107] + "…", t["dim"], 12)]
        y += 80
    return svg(t, y + 4, "A recorded repair loop: four rounds, then a later rejection", body)


CHARTS = {"passed-by-round": rounds_chart, "first-try-by-task": tasks_chart, "repair-loop": loop_chart}


def render():
    rows, replay = load()
    return {f"{name}-{theme}.svg": draw(t, rows, replay)
            for name, draw in CHARTS.items() for theme, t in THEMES.items()}


def headline():
    """The README's headline numbers, so they can be checked against the raw files."""
    rows, replay = load()
    out = {}
    for key, suffix, _ in SETTINGS:
        mine = [(line, r) for line, r in enumerate(rows, 1) if r["variant"].endswith(suffix)]
        out[key] = dict(runs=len(mine), first_try=sum(r["passed"] and r["rounds"] == 1 for _, r in mine),
                        passed=sum(r["passed"] for _, r in mine), by_round=passed_by_round(rows, suffix),
                        passed_replay=sum(r["passed"] and replay[line]["passed"] for line, r in mine),
                        first_try_replay=sum(r["passed"] and r["rounds"] == 1 and replay[line]["passed"]
                                             for line, r in mine))
    return out


if __name__ == "__main__":
    (ROOT / "docs").mkdir(exist_ok=True)
    for name, content in render().items():
        (ROOT / "docs" / name).write_text(content)
    print(json.dumps(headline()))
