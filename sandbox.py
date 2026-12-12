"""Grade untrusted kernel source in a container with no network and a read-only filesystem."""

import json
import secrets
import subprocess
import tempfile
from pathlib import Path

from check import DEFAULT_PROTOCOL, PROTOCOLS

HERE = Path(__file__).parent
IMAGE = "nki-repair-bench"


def grade(task, source, timeout=240, protocol=DEFAULT_PROTOCOL):
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    nonce = secrets.token_hex(8)
    name = f"nkib-{nonce}"
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        (Path(tmp) / "candidate.py").write_text(source)
        cmd = [
            "docker", "run", "--rm", "--name", name, "--platform", "linux/amd64",
            "--network", "none", "--read-only", "--tmpfs", "/tmp",
            "--cap-drop", "ALL", "--memory", "4g", "--pids-limit", "256",
            "-e", "PYTHONWARNINGS=ignore", "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-v", f"{HERE / 'grade.py'}:/bench/grade.py:ro",
            "-v", f"{HERE / 'tasks.py'}:/bench/tasks.py:ro",
            "-v", f"{HERE / 'check.py'}:/bench/check.py:ro",
            "-v", f"{HERE / 'probes.py'}:/bench/probes.py:ro",
            "-v", f"{tmp}/candidate.py:/bench/candidate.py:ro",
            IMAGE, "python", "/bench/grade.py", task, "/bench/candidate.py", nonce, protocol,
        ]
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            return {"passed": False, "error": f"timed out after {timeout}s"}
    for line in done.stdout.splitlines():
        if line.startswith(nonce):
            return json.loads(line[len(nonce):])
    # No verdict means the harness itself broke; do not score that as a model failure.
    raise RuntimeError(f"grader produced no verdict: {done.stderr[-800:]}")
