"""Runs inside the sandbox: simulate a candidate kernel on every case of a task."""

import importlib.util
import json
import sys
import traceback

import probes
from check import DEFAULT_PROTOCOL, PROTOCOLS, checkers, run, stress


def grade(name, path, protocol=DEFAULT_PROTOCOL):
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for case in checkers(name)["strict"]:
        if not run(module.kernel, name, **case):
            return {"passed": False, "error": f"wrong output for input shapes {case['shapes']} "
                    f"with {case['profile']} inputs (every output element must be written)"}
    if protocol == "strict-v2":
        for profile, shapes in probes.cases(name):
            try:
                diff = stress(module.kernel, name, shapes, profile)
            except Exception:
                return {"passed": False, "error": traceback.format_exc()[-1500:],
                        "probe": profile, "kind": "simulator error"}
            if diff:
                return {"passed": False, "error": f"wrong output for input shapes {shapes} "
                        f"with {profile} inputs: {diff}", "probe": profile, "kind": "wrong output"}
    return {"passed": True, "error": ""}


if __name__ == "__main__":
    name, path, nonce = sys.argv[1:4]
    try:
        verdict = grade(name, path, *sys.argv[4:])
    except BaseException:
        verdict = {"passed": False, "error": traceback.format_exc()[-1500:]}
    # The nonce stops a kernel's own prints from being read as the verdict.
    print(nonce + json.dumps(verdict))
