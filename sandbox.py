"""Grade untrusted kernel source in a container with no network and a read-only filesystem."""

import json
import secrets
import subprocess
import tempfile
from pathlib import Path

from check import DEFAULT_PROTOCOL, PROTOCOLS

HERE = Path(__file__).parent
IMAGE = "nki-repair-bench"


def _run(worker, args, source, timeout, extra_mounts=()):
    """Run one worker script on untrusted source in the locked-down container.

    Workers take the task, then the kernel path, then any other args. Returns the worker's verdict dict, or a failure if the kernel ended the process or timed out.
    """
    nonce = secrets.token_hex(8)
    name = f"nkib-{nonce}"
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        (Path(tmp) / "candidate.py").write_text(source)
        mounts = [f"{HERE / f}:/bench/{f}:ro" for f in (worker, "tasks.py", *extra_mounts)]
        cmd = [
            "docker", "run", "-i", "--rm", "--name", name, "--platform", "linux/amd64",
            "--network", "none", "--read-only", "--tmpfs", "/tmp",
            "--cap-drop", "ALL", "--memory", "4g", "--pids-limit", "256",
            "-e", "PYTHONWARNINGS=ignore", "-e", "PYTHONDONTWRITEBYTECODE=1",
            *[arg for m in mounts for arg in ("-v", m)],
            "-v", f"{tmp}/candidate.py:/bench/candidate.py:ro",
            IMAGE, "python", f"/bench/{worker}", args[0], "/bench/candidate.py", *args[1:],
        ]
        try:
            done = subprocess.run(cmd, input=nonce + "\n", capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            return {"passed": False, "error": f"timed out after {timeout}s"}
    started = False
    for line in done.stdout.splitlines():
        if line == nonce + "ready":
            started = True
        elif line.startswith(nonce):
            return json.loads(line[len(nonce):])
    if started:
        return {"passed": False, "error": f"the kernel ended the grader process (exit code {done.returncode})"}
    # The grader never started, so the harness is broken; do not score that as a model failure.
    raise RuntimeError(f"grader produced no verdict: {done.stderr[-800:]}")


def grade(task, source, timeout=240, protocol=DEFAULT_PROTOCOL):
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    return _run("grade.py", [task, protocol], source, timeout, ("check.py", "probes.py"))


def count_ops(task, source, timeout=240):
    """NKI API calls the kernel makes on the task's shown input, or {"error": ...}. A work proxy, not time."""
    return _run("opcount.py", [task], source, timeout)
