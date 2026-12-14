"""The agent loop: reply parsing, the model command, the call cap and resume. No model calls."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import agent

FENCE = "`" * 3


class Extract(unittest.TestCase):
    def test_fenced_blocks(self):
        for label in ("python", "", "py", "Python"):
            with self.subTest(label):
                self.assertEqual(agent.extract(f"hi\n{FENCE}{label}\nx = 1\n{FENCE}\n"), "x = 1\n")

    def test_the_last_block_wins(self):
        self.assertEqual(agent.extract(f"{FENCE}\na\n{FENCE}\n{FENCE}python\nb\n{FENCE}"), "b\n")

    def test_a_closing_fence_that_was_never_opened_is_dropped(self):
        self.assertEqual(agent.extract(f"x = 1\n{FENCE}").strip(), "x = 1")

    def test_bare_code_is_kept(self):
        self.assertEqual(agent.extract("x = 1"), "x = 1")


class Loop(unittest.TestCase):
    def test_numpy_is_refused_without_grading(self):
        graded = []
        result = agent.solve("add", lambda s, u: "import numpy", "sys", rounds=2, grade=lambda *a: graded.append(a))
        self.assertEqual((result["passed"], result["rounds"], graded), (False, 2, []))

    def test_stops_after_the_round_limit(self):
        result = agent.solve("add", lambda s, u: "x = 1", "sys", rounds=3,
                             grade=lambda *a: {"passed": False, "error": "no"})
        self.assertEqual((result["passed"], result["rounds"], len(result["attempts"])), (False, 3, 3))


class Command(unittest.TestCase):
    def call(self, stdout):
        done = subprocess.CompletedProcess([], 0, stdout, "")
        with mock.patch.object(agent.subprocess, "run", return_value=done) as run:
            return agent.claude("m", "sys", "user"), run.call_args

    def test_the_model_gets_no_tools_settings_or_files(self):
        _, call = self.call(json.dumps({"result": "ok"}))
        cmd = call.args[0]
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertEqual(cmd[cmd.index("--setting-sources") + 1], "")
        for flag in ("--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
            self.assertIn(flag, cmd)
        self.assertNotEqual(Path(call.kwargs["cwd"]).resolve(), Path(__file__).parent.resolve())

    def test_errors_are_raised_not_graded(self):
        for reply in ("not json", json.dumps({"is_error": True, "result": "usage limit"})):
            with self.subTest(reply), self.assertRaises(RuntimeError):
                self.call(reply)


class Study(unittest.TestCase):
    """main() with the model and grader replaced, so only the bookkeeping runs."""

    def study(self, out, *args, protocol="strict-v2"):
        calls = []

        def solve(task, ask, system, memory, rounds):
            calls.append(task)
            return {"passed": True, "rounds": 1, "attempts": [("x", "")]}

        argv = ["agent.py", "--out", str(out), *args]
        with mock.patch.object(agent, "solve", solve), mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            agent.main()
        return calls

    def test_resume_skips_recorded_runs_and_counts_their_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.jsonl"
            args = ("--tasks", "add", "matmul", "--trials", "2")
            self.assertEqual(len(self.study(out, *args)), 4)
            self.assertEqual(self.study(out, *args), [])
            self.assertEqual(len(out.read_text().splitlines()), 4)

    def test_the_cap_only_starts_runs_that_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.jsonl"
            # Each run may take 4 calls: with 1 used, a second still fits under 5; a third does not.
            self.assertEqual(self.study(out, "--tasks", "add", "matmul", "softmax", "--max-calls", "5"),
                             ["add", "matmul"])

    def test_grader_versions_are_not_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.jsonl"
            out.write_text(json.dumps({"variant": "v", "task": "add", "trial": 0, "rounds": 1}) + "\n")
            with self.assertRaises(SystemExit):
                self.study(out)


if __name__ == "__main__":
    unittest.main()
