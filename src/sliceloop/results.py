"""Read sliceloop's outputs, old and new.

load_solution returns a solution.json with the current key names, also when it
was written in an older format (older names of the blocks key, of history, halt
and option keys).  load_seed reads the active-set seed of --initial-active-from
from a solution.json or a binding_points.json in either format.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

LEGACY_BLOCKS_KEY = "cutting_plane_blocks"

_HISTORY_RENAMES = {
    "num_active_per_cp_block": "num_active_per_sampled_block",
    "tips_added_per_cp_block": "tips_added_per_sampled_block",
    "pruned_per_cp_block": "pruned_per_sampled_block",
    "readded_per_cp_block": "readded_per_sampled_block",
    "sdpb_iterations": "inner_iterations",
    "sdpb_terminate_reason": "inner_reason",
}
_HALT_RENAMES = {
    "terminateReason": "inner_reason",
    "sdpb_iterations": "inner_iterations",
    "primalObjective": "primal_objective",
    "dualObjective": "dual_objective",
}


def _rename(d: dict, renames: dict) -> dict:
    return {renames.get(k, k): v for k, v in d.items()}


def upgrade_solution(sol: dict) -> dict:
    """A solution dict with the current names (a copy; current files unchanged)."""
    if "status" in sol:
        if "halt" in sol and "cause" not in sol["halt"]:
            # Written before halts had a cause: only inner solves halted then.
            sol = {**sol, "halt": {"cause": "inner_solve", **sol["halt"]}}
        if "options" in sol:
            sol = {**sol, "options": _upgrade_options(sol["options"])}
        return sol
    sol = copy.deepcopy(sol)
    out: dict = {"status": "halted" if "halt" in sol else "optimal"}
    for k, v in sol.items():
        if k == LEGACY_BLOCKS_KEY:
            out["sampled_blocks"] = v
        elif k == "history":
            # Old histories hold only optimal solves (a non-optimal one halted first).
            out["history"] = [{**_rename(h, _HISTORY_RENAMES), "inner_status": "optimal"}
                              for h in v]
        elif k == "halt":
            out["halt"] = {"cause": "inner_solve", **_rename(v, _HALT_RENAMES),
                           "inner_status": "not_converged"}
        elif k == "options":
            out["options"] = _upgrade_options(v)
        else:
            out[k] = v
    return out


def _upgrade_options(o: dict) -> dict:
    o = dict(o)
    sched = o.pop("gap_tol_schedule", None)
    if sched is None and "dualityGapThreshold" in o:
        sched = [[o["dualityGapThreshold"], o.get("tol_tip", o.get("tol_rel", "1e-30"))]]
    for k in ("dualityGapThreshold", "tol_rel", "tol_tip", "gap_schedule"):
        o.pop(k, None)
    if sched is not None:
        o["plateaus"] = [{"duality_gap": str(g), "tol_tip": str(t)} for g, t in sched]
    if "procs_per_node" in o:
        o["procs"] = o.pop("procs_per_node")
    # Older options: write_seed ("True"/"False") is the seed item of write (the
    # others were always kept; intermediate PMPs were not recorded); seed_tol
    # is binding_tol; parallel_load said how the problem was loaded.
    if "write_seed" in o:
        keep = o.pop("write_seed") in (True, "True")
        o["write"] = [i for i in ("seed", "scaling", "pmp", "solver") if keep or i != "seed"]
    if "seed_tol" in o:
        o["binding_tol"] = o.pop("seed_tol")
    o.pop("parallel_load", None)
    return o


def load_solution(path: str | Path) -> dict:
    """solution.json, with the current names."""
    return upgrade_solution(json.loads(Path(path).read_text()))


def load_z(path: str | Path) -> list[str]:
    """z from a solution.json (any version) or a plain {"z": [...]}, as its
    decimal strings.  Raises ValueError without a non-empty z of strings (a
    halted run without a good solve, or an infeasible one, has none)."""
    data = json.loads(Path(path).read_text())
    z = data.get("z") if isinstance(data, dict) else None
    if not isinstance(z, list) or not z:
        raise ValueError(f"{path}: no non-empty 'z'")
    if not all(isinstance(v, str) for v in z):
        raise ValueError(f"{path}: z entries must be decimal strings, not JSON numbers")
    return z


def load_seed(path: str | Path) -> dict[str, list[int]]:
    """{block label: sorted final_active} from a solution.json or a
    binding_points.json (either key).  Blocks with an empty set are left out.
    Raises ValueError if the file has neither key."""
    data = json.loads(Path(path).read_text())
    key = next((k for k in ("sampled_blocks", LEGACY_BLOCKS_KEY) if k in data), None)
    if key is None:
        raise ValueError(f"{path}: no 'sampled_blocks' / '{LEGACY_BLOCKS_KEY}': "
                         f"not a solution.json or binding_points.json")
    return {b["label"]: sorted(b["final_active"])
            for b in data[key] if b.get("final_active")}
