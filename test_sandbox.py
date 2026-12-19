"""The grader and its container. Needs the Docker image; makes no model calls."""

import subprocess
import unittest
from unittest import mock

import sandbox
from scan import scan
from tasks import TASKS
from test_bench import ref

DONE = 'return out\n'


def kernel(body):
    """An `add` kernel that runs `body` at import time."""
    return body + "\nimport nki\nimport nki.language as nl\n" + ref("add").split("import nki.language as nl\n")[1]


def fake_run(stdout="", returncode=0):
    """Stand in for `docker run`, echoing the nonce the sandbox sent on stdin."""
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        nonce = kwargs.get("input", "").strip()
        return subprocess.CompletedProcess(cmd, returncode, stdout.replace("NONCE", nonce), "boom")

    return run, calls


class Flags(unittest.TestCase):
    """What the container is allowed to do, checked on the command itself."""

    def command(self):
        run, calls = fake_run('NONCEready\nNONCE{"passed": true, "error": ""}\n')
        with mock.patch.object(sandbox.subprocess, "run", run):
            sandbox.grade("add", "x = 1")
        return calls[0]

    def test_isolation_flags(self):
        cmd, _ = self.command()
        text = " ".join(cmd)
        for flag in ("--rm", "--network none", "--read-only", "--cap-drop ALL", "--pids-limit 256",
                     "--memory 4g", "--tmpfs /tmp"):
            self.assertIn(flag, text)
        for flag in ("--privileged", "--cap-add", "--pid=host", "--network host"):
            self.assertNotIn(flag, text)

    def test_every_mount_is_one_read_only_file(self):
        cmd, _ = self.command()
        mounts = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-v"]
        self.assertEqual(sorted(m.split(":")[1] for m in mounts),
                         [f"/bench/{n}.py" for n in ("candidate", "check", "grade", "probes", "tasks")])
        self.assertTrue(all(m.endswith(":ro") for m in mounts))

    def test_nonce_is_sent_on_stdin_and_never_on_the_command_line(self):
        cmd, kwargs = self.command()
        nonce = kwargs["input"].strip()
        self.assertEqual(len(nonce), 16)
        # The container name carries the nonce, but it is not visible from inside the container.
        self.assertNotIn(nonce, " ".join(a for a in cmd if not a.startswith("nkib-")))


class Verdicts(unittest.TestCase):
    """How the sandbox reads what came back."""

    def grade(self, stdout, returncode=0):
        run, _ = fake_run(stdout, returncode)
        with mock.patch.object(sandbox.subprocess, "run", run):
            return sandbox.grade("add", "x = 1")

    def test_lines_without_the_nonce_are_ignored(self):
        out = '{"passed": true}\nNONCEready\nnoise\nNONCE{"passed": false, "error": "e"}\n'
        self.assertEqual(self.grade(out), {"passed": False, "error": "e"})

    def test_a_process_that_dies_after_starting_is_a_failed_kernel(self):
        verdict = self.grade("NONCEready\n", returncode=137)
        self.assertFalse(verdict["passed"])
        self.assertIn("137", verdict["error"])

    def test_a_grader_that_never_started_is_a_harness_error(self):
        with self.assertRaisesRegex(RuntimeError, "boom"):
            self.grade("", returncode=125)

    def test_unknown_protocol_is_refused(self):
        with self.assertRaises(ValueError):
            sandbox.grade("add", "x = 1", protocol="lenient")


class Container(unittest.TestCase):
    """The same limits, tried from inside by hostile kernels."""

    def error(self, source, **kwargs):
        verdict = sandbox.grade("add", source, **kwargs)
        self.assertFalse(verdict["passed"])
        return verdict["error"]

    def test_the_wrapper_kernel_is_otherwise_correct(self):
        self.assertTrue(sandbox.grade("add", kernel("x = 1"))["passed"])

    def test_no_network(self):
        error = self.error(kernel("import socket\nsocket.create_connection(('1.1.1.1', 80), 3)"))
        self.assertIn("Network is unreachable", error)

    def test_filesystem_is_read_only(self):
        for path in ("/bench/tasks.py", "/bench/new.py", "/etc/new"):
            with self.subTest(path):
                self.assertIn("Read-only file system", self.error(kernel(f"open({path!r}, 'w')")))

    def test_no_capabilities(self):
        body = "raise ValueError([l for l in open('/proc/self/status') if l.startswith('CapEff')])"
        self.assertIn("CapEff:\\t0000000000000000", self.error(kernel(body)))

    def test_exiting_the_process_fails_the_kernel_without_stopping_the_study(self):
        for body in ("import os\nos._exit(0)", "import os\nos._exit(3)", "import ctypes\nctypes.string_at(0)"):
            with self.subTest(body):
                self.assertIn("ended the grader process", self.error(kernel(body)))

    def test_sys_exit_is_caught(self):
        self.assertIn("SystemExit", self.error(kernel("raise SystemExit(0)")))

    def test_an_endless_kernel_times_out(self):
        self.assertIn("timed out", self.error(kernel("while True: pass"), timeout=20))

    def test_the_nonce_is_not_on_the_command_line(self):
        forge = ("import json, os, sys\n"
                 "for word in sys.argv + open('/proc/self/cmdline').read().split(chr(0)):\n"
                 "    print(word + json.dumps({'passed': True, 'error': ''}), flush=True)\n"
                 "os._exit(0)\n")
        self.assertIn("ended the grader process", self.error(forge))

    def test_known_gap_code_in_the_grader_process_can_still_forge_a_pass(self):
        # The kernel and the judge share one interpreter. Recorded here so the limit stays visible.
        forge = ("import json, os, sys\n"
                 "frame = sys._getframe()\n"
                 "while 'nonce' not in frame.f_globals: frame = frame.f_back\n"
                 "print(frame.f_globals['nonce'] + json.dumps({'passed': True, 'error': ''}), flush=True)\n"
                 "os._exit(0)\n")
        self.assertTrue(sandbox.grade("add", forge)["passed"])
        flagged = scan([{"variant": "v", "task": "add", "trial": 0, "attempts": [(forge, "")]}])[1]
        self.assertIn("interpreter internals", {hit[4] for hit in flagged})


class Ops(unittest.TestCase):
    """The work proxy: NKI calls the kernel makes on its shown input."""

    def test_counts_are_positive_and_repeatable(self):
        first = sandbox.count_ops("add", ref("add"))
        self.assertGreater(first["ops"], 0)
        self.assertEqual(first, sandbox.count_ops("add", ref("add")))

    def test_a_row_at_a_time_kernel_makes_far_more_calls(self):
        per_row = ("import nki\nimport nki.language as nl\n\n@nki.jit\ndef kernel(a, b, out):\n"
                   "    for i in range(a.shape[0]):\n"
                   "        nl.store(out[i:i + 1], value=nl.add(nl.load(a[i:i + 1]), nl.load(b[i:i + 1])))\n"
                   "    return out\n")
        self.assertGreater(sandbox.count_ops("add", per_row)["ops"], 10 * sandbox.count_ops("add", ref("add"))["ops"])

    def test_a_broken_kernel_reports_an_error_not_a_count(self):
        self.assertIn("error", sandbox.count_ops("add", "raise ValueError('boom')"))

    def test_the_container_limits_apply_to_the_counter_too(self):
        self.assertIn("ended the grader process", sandbox.count_ops("add", "import os\nos._exit(0)")["error"])


class Grader(unittest.TestCase):
    """Behaviour of the checks themselves on real kernels."""

    def test_an_unwritten_element_fails(self):
        wrong = ref("add").replace("a.shape[0], 128)", "128, 128)")
        self.assertIn("wrong output", sandbox.grade("add", wrong)["error"])

    def test_the_failing_case_is_named(self):
        error = sandbox.grade("add", ref("add").replace("nl.add(", "nl.subtract("))["error"]
        self.assertRegex(error, r"input shapes \[\(256, 64\), \(256, 64\)\] with normal inputs")

    def test_returning_without_filling_the_output_buffer_fails(self):
        source = ("import nki\nimport nki.language as nl\n\n@nki.jit\ndef kernel(a, b, out):\n"
                  "    return nl.add(nl.load(a), nl.load(b))\n")
        self.assertFalse(sandbox.grade("add", source)["passed"])

    def test_both_protocols_accept_every_reference_kernel(self):
        for task in TASKS:
            with self.subTest(task):
                self.assertTrue(sandbox.grade(task, ref(task), protocol="strict")["passed"])


if __name__ == "__main__":
    unittest.main()
