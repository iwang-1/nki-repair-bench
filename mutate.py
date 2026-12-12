"""Forced-failure test for the checker: plant bugs in the reference kernels, see which it misses.

Runs inside the container:  ./mutate.sh
"""

import ast
import importlib.util
import json
from pathlib import Path

from check import checkers, run

SWAPS = {"add": "subtract", "subtract": "add", "multiply": "add", "max": "sum", "sum": "max",
         "reciprocal": "copy", "rsqrt": "sqrt", "relu": "copy", "exp": "copy", "matmul": "multiply"}

def mutants(source):
    """Yield (description, mutated source), one planted bug each."""
    def sites(tree):
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and getattr(node.value, "id", "") == "nl" and node.attr in SWAPS:
                yield node, "attr", SWAPS[node.attr]
            elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
                for new in {0, node.value // 2 if type(node.value) is int else node.value * 100} - {node.value}:
                    yield node, "value", new
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "range":
                yield node, "args", [node.args[0], node.args[2], node.args[2]]  # first tile only
            for field in ("body",):
                body = getattr(node, field, None)
                if isinstance(node, (ast.For, ast.FunctionDef)) and len(body) > 1:
                    for i, stmt in enumerate(body):
                        if not isinstance(stmt, ast.Return):
                            yield node, "body", body[:i] + body[i + 1:]

    for i in range(len(list(sites(ast.parse(source))))):
        tree = ast.parse(source)
        node, field, new = list(sites(tree))[i]
        before = ast.unparse(node)
        line = node.lineno
        setattr(node, field, new)
        what = "deleted a statement" if field == "body" else f"{before} -> {ast.unparse(node)}"
        yield f"line {line}: {what}", ast.unparse(tree)


def load(source, path="/tmp/candidate.py"):
    Path(path).write_text(source)
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


def verdict(kernel, name, cases):
    """'passed' (checker missed the bug), 'wrong output', or 'crashed' (simulator rejected it)."""
    try:
        return "passed" if all(run(kernel, name, **c) for c in cases) else "wrong output"
    except Exception:
        return "crashed"


def main():
    results = []
    for path in sorted(Path("refs").glob("*.py")):
        # Preserve the original mutation population after reference repairs.
        legacy = path.parent / "v1" / path.name
        name, source = path.stem, (legacy if legacy.exists() else path).read_text()
        ref = load(source)
        for level, cases in checkers(name).items():
            assert verdict(ref, name, cases) == "passed", f"{level} checker rejects the correct {name} kernel"
        for what, mutated in mutants(source):
            try:
                kernel = load(mutated)
                got = {level: verdict(kernel, name, cases) for level, cases in checkers(name).items()}
            except Exception:
                got = dict.fromkeys(checkers(name), "crashed")
            results.append({"task": name, "bug": what, **got})
            print(json.dumps(results[-1]), flush=True)


if __name__ == "__main__":
    main()
