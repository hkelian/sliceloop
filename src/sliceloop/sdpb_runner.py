"""Thin wrappers around pmp2sdp and sdpb, and readers of the output folder in
SDPB's layout (out.txt, y.txt, z.txt, c_minus_By), which scone writes too.

Subprocess-based.  No precision conversion happens here; pmp2sdp and sdpb
are responsible for that internally.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Optional, Sequence

from .inner import InnerSolverError


# The files of SDPB's --writeSolution (scone takes the same option).  The
# backends read y.txt and z.txt; an extra --writeSolution adds to them.
SOLUTION_FILES = ("x", "y", "z", "X", "Y")
SOLUTION_READ = frozenset({"y", "z"})


def write_solution(words: Sequence[str], solver: str) -> tuple[str, tuple[str, ...]]:
    """The --writeSolution list for `solver` (y and z, and what the extra
    words' own --writeSolution LIST adds, in SOLUTION_FILES order), and the
    extra words without that option."""
    lists, rest, i = [], [], 0
    while i < len(words):
        word = words[i]
        if word == "--writeSolution":
            if i + 1 >= len(words):
                raise ValueError(f"{solver} extra --writeSolution needs a list, e.g. x,y,z")
            lists.append(words[i + 1])
            i += 2
            continue
        if word.startswith("--writeSolution="):
            lists.append(word.split("=", 1)[1])
        else:
            rest.append(word)
        i += 1
    if len(lists) > 1:
        raise ValueError(f"{solver} extra --writeSolution given more than once")
    asked = {w for w in (lists[0].split(",") if lists else ()) if w}
    if asked - set(SOLUTION_FILES):
        raise ValueError(f"{solver} extra --writeSolution {lists[0]!r}: a list of "
                         f"{', '.join(SOLUTION_FILES)}, separated by commas")
    wanted = asked | SOLUTION_READ
    return ",".join(f for f in SOLUTION_FILES if f in wanted), tuple(rest)


class SDPBError(InnerSolverError):
    """Raised when pmp2sdp or sdpb fails (an InnerSolverError)."""


def run_pmp2sdp(
    pmp_json: str | Path,
    sdp_dir: str | Path,
    *,
    precision: int,
    verbosity: str = "regular",
    pmp2sdp_bin: str = "pmp2sdp",
    launch: Sequence[str] = (),
    stream_output: bool = False,
) -> None:
    """Convert a PMP JSON to an SDP directory via pmp2sdp, after the words of
    `launch` (a launcher such as mpirun -n N; none: pmp2sdp alone).

    If stream_output is True, the child's stdout/stderr inherit the parent
    terminal so progress is visible live; otherwise output is captured and
    surfaced only on failure.
    """
    cmd = [
        *launch,
        pmp2sdp_bin,
        f"--precision={precision}",
        f"--input={pmp_json}",
        f"--output={sdp_dir}",
        f"--verbosity={verbosity}",
    ]
    if stream_output:
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise SDPBError(
                f"pmp2sdp failed (exit {res.returncode}).\ncmd: {' '.join(cmd)}"
            )
        return
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise SDPBError(
            f"pmp2sdp failed (exit {res.returncode}).\n"
            f"cmd: {' '.join(cmd)}\nstderr:\n{res.stderr}"
        )


def run_sdpb(
    sdp_dir: str | Path,
    out_dir: str | Path,
    *,
    precision: int,
    duality_gap_threshold: float | str = 1e-30,
    max_iterations: int = 500,
    checkpoint_dir: Optional[str | Path] = None,
    initial_checkpoint_dir: Optional[str | Path] = None,
    write_solution: str = "y",
    procs_per_node: int = 1,
    extra_args: Optional[list[str]] = None,
    sdpb_bin: str = "sdpb",
    mpirun_bin: str = "mpirun",
    launch: Sequence[str] = (),
    stream_output: bool = False,
) -> dict:
    """Run sdpb on a pre-converted SDP directory: after the words of `launch`
    when given, else under `mpirun_bin -n procs_per_node` when that is above 1.

    Returns a dict parsed from out.txt with at least:
      terminateReason (str), primalObjective (str), dualObjective (str),
      dualityGap (str), primalError (str), dualError (str),
      Solver runtime (str), iterations (int from iterations.json).
    """
    sdp_dir = Path(sdp_dir)
    out_dir = Path(out_dir)

    base_cmd = [
        sdpb_bin,
        "-s", str(sdp_dir),
        f"--precision={precision}",
        f"--dualityGapThreshold={duality_gap_threshold}",
        f"--maxIterations={max_iterations}",
        "--outDir", str(out_dir),
        "--writeSolution", write_solution,
    ]
    if checkpoint_dir is not None:
        base_cmd += ["--checkpointDir", str(checkpoint_dir)]
    if initial_checkpoint_dir is not None:
        base_cmd += ["--initialCheckpointDir", str(initial_checkpoint_dir)]
    if extra_args:
        base_cmd += list(extra_args)

    if launch:
        cmd = [*launch] + base_cmd
    elif procs_per_node > 1:
        cmd = [mpirun_bin, "-n", str(procs_per_node)] + base_cmd
    else:
        cmd = base_cmd

    if stream_output:
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise SDPBError(
                f"sdpb failed (exit {res.returncode}).\ncmd: {' '.join(cmd)}"
            )
    else:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            tail = "\n".join(res.stdout.splitlines()[-30:])
            raise SDPBError(
                f"sdpb failed (exit {res.returncode}).\n"
                f"cmd: {' '.join(cmd)}\n"
                f"stdout tail:\n{tail}\nstderr:\n{res.stderr}"
            )

    return read_out_txt(out_dir / "out.txt", out_dir / "iterations.json")


_KV_RE = re.compile(r'^\s*([A-Za-z][A-Za-z0-9 _]*?)\s*=\s*(.+?)\s*;\s*$')


def read_out_txt(out_txt: Path, iterations_json: Path) -> dict:
    """Parse an out.txt in SDPB's layout (key = value;) into a dict, string
    values unquoted.  The iteration count is the number of records in
    iterations.json, if present.  scone writes the same layout."""
    info: dict = {}
    with open(out_txt) as f:
        for line in f:
            m = _KV_RE.match(line)
            if m:
                key, val = m.group(1).strip(), m.group(2).strip()
                # Strip enclosing quotes from string values.
                if val.startswith('"') and val.endswith('"'):
                    val = val[1:-1]
                info[key] = val
    if iterations_json.exists():
        import json as _json
        with open(iterations_json) as f:
            iters = _json.load(f)
        info["iterations"] = len(iters)
    return info


def read_y(out_dir: str | Path) -> list[str]:
    """y.txt: the N free variables (the normalization eliminates one of the
    N+1).  For the full vector use read_z."""
    return _read_vector(Path(out_dir) / "y.txt")


def read_z(out_dir: str | Path) -> list[str]:
    """z.txt: the full (N+1)-vector, rebuilt by the solver from y and the
    normalization, as number strings in the order z_0, ..., z_N."""
    return _read_vector(Path(out_dir) / "z.txt")


def read_c_minus_By(out_dir: str | Path) -> Optional[list]:
    """c_minus_By/c_minus_By.json: one packed upper-triangle block per PMP
    entry, in emit order (InnerResult.slack); None when the file is absent."""
    p = Path(out_dir) / "c_minus_By" / "c_minus_By.json"
    if not p.exists():
        return None
    import json as _json
    with open(p) as f:
        return _json.load(f)["c_minus_By"]


def _read_vector(path: Path) -> list[str]:
    with open(path) as f:
        header = f.readline().split()  # "<n> 1"
        n = int(header[0])
        return [f.readline().strip() for _ in range(n)]
