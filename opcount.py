"""Runs inside the sandbox: count the NKI API calls a kernel makes on the task's shown input.

This is a rough work proxy, not a cycle count: the simulator has no timing model. A kernel that
loops one row at a time makes far more calls than one that handles 128 rows per call.
"""

import importlib.util
import json
import sys
import threading
import traceback

import numpy as np
import nki

from tasks import TASKS


def count(name, path):
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = [0]

    def profile(frame, event, arg):
        # Count calls from the kernel's own code into nki, not the calls nki makes among its own modules.
        if event == "call" and frame.f_globals.get("__name__", "").startswith("nki") and frame.f_back is not None \
                and not frame.f_back.f_globals.get("__name__", "").startswith("nki"):
            calls[0] += 1

    shapes = TASKS[name][1][0]
    rng = np.random.default_rng(0)
    inputs = [rng.standard_normal(s).astype(np.float32) for s in shapes]
    out = np.zeros(TASKS[name][3](shapes), np.float32)
    simulate = nki.simulate(module.kernel)
    # The simulator may run the kernel on another thread, so hook new threads too.
    threading.setprofile(profile)
    sys.setprofile(profile)
    try:
        simulate(*inputs, out)
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
    return calls[0]


if __name__ == "__main__":
    name, path = sys.argv[1:3]
    nonce = sys.stdin.readline().strip()
    sys.stdin.close()
    print(nonce + "ready", flush=True)
    try:
        verdict = {"ops": count(name, path)}
    except BaseException:
        verdict = {"error": traceback.format_exc()[-800:]}
    print(nonce + json.dumps(verdict))
