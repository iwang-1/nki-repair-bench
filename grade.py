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
    name, path = sys.argv[1:3]
    # The nonce arrives on stdin, not argv, so the kernel cannot read it from sys.argv or /proc.
    nonce = sys.stdin.readline().strip()
    sys.stdin.close()
    # From here on, a missing verdict means the kernel ended the process.
    print(nonce + "ready", flush=True)
    try:
        verdict = grade(name, path, *sys.argv[3:])
    except BaseException:
        verdict = {"passed": False, "error": traceback.format_exc()[-1500:]}
    # The nonce keeps a kernel's ordinary prints from being read as the verdict. Code in this
    # process can still dig it out of the stack, which is why scan.py reads recorded kernels.
    print(nonce + json.dumps(verdict))
