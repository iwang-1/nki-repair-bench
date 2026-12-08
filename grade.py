"""Runs inside the sandbox: simulate a candidate kernel on every case of a task."""

import importlib.util
import json
import sys
import traceback

import numpy as np
import nki

from tasks import TASKS, make_case


def grade(name, path):
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for i, shapes in enumerate(TASKS[name][1]):
        inputs, expected, out = make_case(name, i)
        result = np.asarray(nki.simulate(module.kernel)(*inputs, out))
        if result.shape != expected.shape or not np.allclose(result, expected, rtol=2e-3, atol=2e-3):
            worst = float(np.nanmax(np.abs(result - expected))) if result.shape == expected.shape else None
            return {"passed": False, "error": f"wrong output for input shapes {shapes}: "
                    f"result shape {result.shape}, expected {expected.shape}, max abs error {worst}"}
    return {"passed": True, "error": ""}


if __name__ == "__main__":
    name, path, nonce = sys.argv[1:4]
    try:
        verdict = grade(name, path)
    except BaseException:
        verdict = {"passed": False, "error": traceback.format_exc()[-1500:]}
    # The nonce stops a kernel's own prints from being read as the verdict.
    print(nonce + json.dumps(verdict))
