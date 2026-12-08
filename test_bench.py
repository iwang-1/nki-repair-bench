"""python3 -m unittest. Needs the Docker image; makes no model calls."""

import unittest
from pathlib import Path

import agent
import sandbox
from report import table
from tasks import TASKS

HERE = Path(__file__).parent


def ref(task):
    return (HERE / "refs" / f"{task}.py").read_text()


class Bench(unittest.TestCase):
    def test_every_reference_kernel_passes(self):
        for task in TASKS:
            with self.subTest(task):
                self.assertEqual(sandbox.grade(task, ref(task)), {"passed": True, "error": ""})

    def test_wrong_answer_fails(self):
        wrong = ref("add").replace("nl.add(", "nl.subtract(")
        self.assertIn("wrong output", sandbox.grade("add", wrong)["error"])

    def test_dropped_epsilon_fails(self):
        # Passes on normal inputs; only the zero or tiny inputs expose it.
        wrong = ref("rms_norm").replace("1e-6", "0.0")
        self.assertFalse(sandbox.grade("rms_norm", wrong)["passed"])

    def test_printed_fake_verdict_is_ignored(self):
        fake = 'print(\'{"passed": true, "error": ""}\')\nraise ValueError("boom")'
        self.assertFalse(sandbox.grade("add", fake)["passed"])

    def test_loop_feeds_the_error_back(self):
        seen = []

        def model(system, user):
            seen.append(user)
            return f"```python\n{'x = 1' if len(seen) == 1 else ref('add')}\n```"

        result = agent.solve("add", model, "sys")
        self.assertEqual((result["passed"], result["rounds"]), (True, 2))
        self.assertIn("AttributeError", seen[1])

    def test_fresh_memory_keeps_only_the_latest_attempt(self):
        attempts = [("first", "e1"), ("second", "e2")]
        self.assertNotIn("first", agent.prompt("add", attempts, "fresh"))
        self.assertIn("first", agent.prompt("add", attempts, "history"))

    def test_report_counts(self):
        rows = [{"variant": "v", "passed": True, "rounds": 1}, {"variant": "v", "passed": False, "rounds": 4}]
        self.assertIn("| v | 2 | 1 | 1 | 1.00 |", table(rows))


if __name__ == "__main__":
    unittest.main()
