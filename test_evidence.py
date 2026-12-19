"""Checker logic, summaries, replay and counterfactual. No Docker and no model calls."""

import copy
import json
import unittest

import numpy as np

import analysis
import charts
import check
import counterfactual
import perf
import probes
import replay
from mutants_report import summarise
from scan import scan
from tasks import TASKS

ROWS = [json.loads(line) for line in replay.STUDY.read_text().splitlines()]


def run(task="add", docs="none", passed=True, rounds=1, errors=("",), trial=0):
    return {"variant": f"m memory=fresh docs={docs}", "task": task, "trial": trial, "passed": passed,
            "rounds": rounds, "attempts": [("x = 1", e) for e in errors]}


class Checker(unittest.TestCase):
    def test_tables_cover_exactly_the_tasks(self):
        self.assertEqual(set(check.EXTRA), set(TASKS))

    def test_every_oracle_returns_its_declared_shape(self):
        for name, (_, cases, oracle, out_shape) in TASKS.items():
            for shapes in cases + check.EXTRA[name]:
                with self.subTest(name, shapes=shapes):
                    self.assertEqual(oracle(*[np.ones(s) for s in shapes]).shape, out_shape(shapes))

    def test_edge_shapes_cross_the_tile_boundary(self):
        for name, extra in check.EXTRA.items():
            with self.subTest(name):
                sizes = {d for shapes in extra for s in shapes for d in s}
                self.assertTrue({1, 127, 129} <= sizes)

    def test_every_task_has_stress_cases_that_match_its_signature(self):
        for name in TASKS:
            cases = list(probes.cases(name))
            self.assertGreaterEqual(len(cases), 2, name)
            for profile, shapes in cases:
                with self.subTest(name, profile=profile):
                    arrays = probes.inputs(name, shapes, profile)
                    self.assertEqual([a.shape for a in arrays], [tuple(s) for s in shapes])
                    self.assertTrue(all(a.dtype == np.float32 and np.isfinite(a).all() for a in arrays))
                    self.assertTrue(all(np.array_equal(a, b) for a, b in
                                        zip(arrays, probes.inputs(name, shapes, profile))))

    def test_probe_inputs_do_what_their_names_say(self):
        floor = probes.inputs("col_max", [(257, 128)], "finite_floor")[0]
        self.assertTrue((floor < -3.0e38).all())
        peak = probes.inputs("causal_softmax", [(257, 257)], "future_peak")[0]
        self.assertGreater(peak[0, 1], peak[0, 0] + 1000)
        x = probes.inputs("layernorm", [(129, 64)], "cancellation")[0]
        self.assertEqual(x.astype(np.float64).var(axis=1)[0], 1 / 64)
        self.assertNotAlmostEqual(float((x * x).mean(axis=1)[0] - x.mean(axis=1)[0] ** 2), 1 / 64, places=3)

    def test_mismatch_accepts_the_tolerance_and_rejects_beyond_it(self):
        expected = np.array([[100.0, -1.0]], np.float32)
        self.assertEqual(check.mismatch("add", expected, expected + np.float32(1e-6)), "")
        self.assertIn("1/2 values differ, first at (0, 1)",
                      check.mismatch("add", expected, np.array([[100.0, -1.01]], np.float32)))

    def test_mismatch_rejects_wrong_shape_dtype_and_nan(self):
        expected = np.zeros((2, 2), np.float32)
        self.assertIn("expected shape", check.mismatch("add", expected, expected[:1]))
        self.assertIn("float32", check.mismatch("add", expected, expected.astype(np.float64)))
        self.assertIn("4/4", check.mismatch("add", expected, np.full((2, 2), np.nan, np.float32)))

    def test_an_index_must_be_exact(self):
        expected = np.array([[511.0]], np.float32)
        self.assertIn("1/1", check.mismatch("row_argmax", expected, expected - 1))
        self.assertEqual(check.mismatch("add", expected, expected - 1), "")


class Summaries(unittest.TestCase):
    def test_error_classes(self):
        trace = ("Traceback (most recent call last):\n  File \"x\", line 3\n"
                 "AttributeError: module has no attribute 'arange'\n----\nFor simplicity, NKI ...")
        self.assertEqual(analysis.error_class(trace), "AttributeError: module has no attribute 'arange'")
        self.assertEqual(analysis.error_class("ValueError: shape 128 of 256"), "ValueError: shape N of N")
        self.assertIn("wrong output", analysis.error_class("wrong output for input shapes [(1, 2)]"))
        self.assertIn("NumPy", analysis.error_class("NumPy is not allowed inside a kernel."))
        self.assertEqual(analysis.error_class("timed out after 240s"), "timed out")
        self.assertEqual(analysis.error_class(""), "")

    def test_tables_count_runs_and_errors(self):
        rows = [run(docs="neuron-nki-writing"), run(passed=False, rounds=4, errors=["ValueError: a"] * 4)]
        table, errors = analysis.tables(rows)
        self.assertIn("| add | 1/1 | 1.00 | 0/1 | 4.00 | 1 |", table)
        self.assertEqual(errors["no docs"]["ValueError: a"], 4)
        self.assertNotIn("docs", errors)

    def test_tables_survive_a_partial_study(self):
        self.assertIn("| matmul | 0/0 | - | 0/0 | - | 0 |", analysis.tables([run()])[0])

    def test_recorded_totals(self):
        h = charts.headline()
        self.assertEqual((h["docs"]["first_try"], h["none"]["first_try"]), (100, 18))
        self.assertEqual((h["docs"]["passed_replay"], h["none"]["passed_replay"]), (94, 99))
        self.assertEqual(sum(r["rounds"] for r in ROWS), 325)

    def test_committed_tables_match_the_raw_data(self):
        mutants = [json.loads(l) for l in (replay.ROOT / "mutants.jsonl").read_text().splitlines()]
        self.assertEqual((replay.ROOT / "mutants_summary.md").read_text(), summarise(mutants) + "\n")
        table = analysis.tables(ROWS)[0]
        self.assertTrue((replay.ROOT / "analysis.txt").read_text().startswith(table))
        kernels, found = scan(ROWS)
        self.assertEqual((replay.ROOT / "scan.txt").read_text(), f"{kernels} kernels scanned, {len(found)} flagged lines\n")

    def test_scan_ignores_comments_and_flags_each_category(self):
        hits = lambda code: {h[4] for h in scan([{"variant": "v", "task": "add", "trial": 0,
                                                  "attempts": [(code, "")]}])[1]}
        self.assertEqual(hits("# open the oracle with numpy and sys"), set())
        self.assertIn("numpy", hits("y = np.sum(x)"))
        self.assertIn("harness paths", hits("p = '/bench/x'"))
        self.assertIn("filesystem or process", hits("import os"))
        self.assertIn("interpreter internals", hits("import sys"))


class Ops(unittest.TestCase):
    def test_committed_op_counts_cover_every_accepted_kernel(self):
        evidence = json.loads(perf.OUT.read_text())
        self.assertEqual([(k["file"], k["line"]) for k in evidence["kernels"]],
                         [(name, line) for name, line, _ in perf.accepted()])
        self.assertEqual(set(evidence["reference"]), set(TASKS))
        self.assertTrue(all(v > 0 for v in evidence["reference"].values()))
        self.assertEqual(perf.OUT.with_suffix(".md").read_text(), perf.markdown(evidence))

    def test_per_row_kernels_are_the_heavy_ones(self):
        evidence = json.loads(perf.OUT.read_text())
        heavy = {k["line"] for k in evidence["kernels"] if k["file"] == "results.jsonl" and k["task"] == "causal_softmax"
                 and k["ops"] > perf.SLOW * evidence["reference"]["causal_softmax"]}
        per_row = {line for name, line, row in perf.accepted() if name == "results.jsonl"
                   and row["task"] == "causal_softmax" and counterfactual.per_row(row["attempts"][-1][0])}
        self.assertTrue(per_row <= heavy)


class Replay(unittest.TestCase):
    def setUp(self):
        self.rows = replay.accepted(ROWS)
        self.evidence = json.loads(replay.EVIDENCE.read_text())

    def rejects(self, change):
        evidence = copy.deepcopy(self.evidence)
        change(evidence)
        with self.assertRaises(ValueError):
            replay.validate(evidence, self.rows)

    def test_tampered_evidence_is_rejected(self):
        failed = next(i for i, v in enumerate(self.evidence["verdicts"]) if not v["passed"])
        self.rejects(lambda e: e["sha256"].update({"check.py": "0" * 64}))
        self.rejects(lambda e: e["verdicts"].reverse())
        self.rejects(lambda e: e["verdicts"][0].update(task="matmul"))
        self.rejects(lambda e: e["verdicts"][0].update(passed=1))
        self.rejects(lambda e: e["verdicts"][failed].pop("probe"))

    def test_bad_study_records_are_refused(self):
        good = run()
        for bad in ([good, good], [dict(good, rounds=2)], [dict(good, protocol="strict-v2")],
                    [run(errors=["boom"])], [run(passed=False, errors=["boom"])]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay.accepted(bad)


class Counterfactual(unittest.TestCase):
    def setUp(self):
        self.rows, self.rejected = counterfactual.load()
        self.evidence = json.loads(counterfactual.OUT.read_text())

    def test_committed_verdicts_and_table_match(self):
        counterfactual.validate(self.evidence, self.rows, self.rejected)
        self.assertEqual(counterfactual.OUT.with_suffix(".md").read_text(),
                         counterfactual.markdown(self.evidence, self.rows))
        self.assertTrue(all(v["passed"] for v in self.evidence["verdicts"]))
        self.assertEqual(len(self.evidence["verdicts"]), 10)

    def test_each_fix_changes_its_kernel(self):
        for line in self.rejected:
            source = self.rows[line]["attempts"][-1][0]
            self.assertNotEqual(counterfactual.patch(line, source), source)

    def test_a_fix_that_no_longer_applies_is_an_error(self):
        with self.assertRaises(ValueError):
            counterfactual.patch(99, "x = 1")

    def test_per_row_loop_detection(self):
        self.assertTrue(counterfactual.per_row("x = nl.load(a[i:i + 1, 0:w])"))
        self.assertFalse(counterfactual.per_row("x = nl.load(a[r0:r0 + p, :])"))


if __name__ == "__main__":
    unittest.main()
