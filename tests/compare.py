"""Compare sliceloop outputs with a reference: JSON equal except timing
fields (wall times, solver runtime) and the code stamps (solution.json's
"sliceloop" and "inner_solver.version"), and files byte-identical by SHA-256."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

TIMING = ("wall", "seconds", "runtime", "time")


def strip_timings(o):
    if isinstance(o, dict):
        return {k: strip_timings(v) for k, v in o.items()
                if not any(t in k.lower() for t in TIMING)}
    if isinstance(o, list):
        return [strip_timings(v) for v in o]
    return o


def strip_stamps(o):
    """Drop what depends on the code's version, not on the computation."""
    if isinstance(o, dict) and "sliceloop" in o and "inner_solver" in o:
        o = {k: v for k, v in o.items() if k != "sliceloop"}
        o["inner_solver"] = {k: v for k, v in o["inner_solver"].items() if k != "version"}
    return o


def json_diff(a, b, path: str = "") -> list[str]:
    """Paths where a and b differ (empty: equal)."""
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'got' if k not in a else 'reference'}")
            else:
                out += json_diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b))
                for d in json_diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def assert_json_matches(reference: Path, got: Path) -> None:
    diffs = json_diff(strip_timings(strip_stamps(json.loads(reference.read_text()))),
                      strip_timings(strip_stamps(json.loads(got.read_text()))))
    assert not diffs, f"{got.name} differs from {reference}:\n  " + "\n  ".join(diffs[:20])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# What may differ between two runs that take the same path with different inner
# solvers (or solver versions).  Every key not named here is compared, so a new
# output key is part of the path until it is listed.
SOLVER_NUMBERS = ("optimal", "z", "y", "inner_solver", "sliceloop")
SOLVER_NUMBERS_HISTORY = ("inner_iterations", "primal_objective", "dual_objective", "duality_gap")


def _path_view(solution: dict) -> dict:
    s = strip_timings({k: v for k, v in solution.items() if k not in SOLVER_NUMBERS})
    s["constant_residuals"] = [{k: v for k, v in r.items() if k != "min_eigenvalue_F"}
                               for r in s.get("constant_residuals", [])]
    s["sampled_blocks"] = [{k: v for k, v in b.items() if k != "worst_inactive_min_eigenvalue_F"}
                           for b in s.get("sampled_blocks", [])]
    s["history"] = [{k: v for k, v in h.items() if k not in SOLVER_NUMBERS_HISTORY}
                    for h in s.get("history", [])]
    s["options"] = {k: v for k, v in s.get("options", {}).items() if k != "precision"}
    return s


def assert_same_path(reference: Path, got: Path, precision: str) -> None:
    """The run in `got` (a work dir) made the same decisions as the one in
    `reference` (a reference dir): the same status, the same active sets, tips,
    prunings and re-adds at every outer iteration, the same final active set,
    worst inactive points and seed, with the same options.  The solver's
    numbers (objectives, z, y, eigenvalues, iteration counts) are not compared.
    `precision` is the run's own options.precision (with sdpb the CLI rounds it
    up to whole limbs, with scone it does not)."""
    ref = json.loads((reference / "solution.json").read_text())
    new = json.loads((got / "solution.json").read_text())
    diffs = []
    if new.get("options", {}).get("precision") != precision:
        diffs.append(f"/options/precision: {new.get('options', {}).get('precision')!r}, "
                     f"expected {precision!r}")
    diffs += json_diff(_path_view(ref), _path_view(new))
    assert not diffs, (
        f"{got} took another path than {reference}:\n  " + "\n  ".join(diffs[:20])
        + "\nIf the result test passes, the optimum is still right: a different path "
          "(an extra tip, another pruning) changes the cost of the run, not its answer.")
    for name in ("binding_points.json", "block_scaling.json"):
        assert_json_matches(reference / name, got / name)
