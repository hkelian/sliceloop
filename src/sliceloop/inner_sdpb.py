"""SDPB as the inner solver: pmp2sdp + sdpb, cold-started every outer iteration.

Folders under the work folder (cluster scripts know these names):
  sdp/       pmp2sdp output, rebuilt every solve
  sdp.ck/    sdpb checkpoints, wiped every solve
  sdpb_out/  sdpb's outDir (out.txt, iterations.json, y.txt, z.txt,
             c_minus_By/c_minus_By.json, and the other files that a
             --writeSolution in the extras asks for), wiped every solve; the last
             solve's stays for inspection.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .inner import InnerResult, Status
from .sdpb_runner import (
    read_c_minus_By, read_y, read_z, run_pmp2sdp, run_sdpb, write_solution,
)

# sdpb's SDP_Solver_Terminate_Reason for a converged solve; every other reason
# (maxComplementarity = diverged; maxIterations/maxRuntime = unfinished;
# jump / step too small = stalled; SIGTERM = killed) is not converged.  sdpb
# has no infeasibility verdict.
SDPB_OPTIMAL = "found primal-dual optimal solution"


@dataclass
class SdpbSolver:
    sdpb_bin: str = "sdpb"
    pmp2sdp_bin: str = "pmp2sdp"
    mpirun_bin: str = "mpirun"
    # sdpb's initialMatrixScalePrimal/Dual (X, Y start at this * I), unless
    # the extras give them.  Above sdpb's own default: starting
    # further out avoids the "beta->1" jam at degenerate optima, with the same
    # optimum.
    initial_matrix_scale: str = "1e30"
    # Raw flags forwarded verbatim to every sdpb call (e.g.
    # "--stepLengthReduction=0.9").  One naming a flag set above wins: sdpb
    # aborts on a duplicated scalar flag, so our copy is dropped.
    extra_args: Sequence[str] = ()
    # Words put before both pmp2sdp and sdpb on every call, e.g.
    # ("mpirun", "-n", "8") or a container's ("singularity", "exec", IMAGE,
    # "mpirun", "-n", "8"); the launcher then sets the processes.  Empty:
    # sdpb runs under mpirun_bin -n procs when procs > 1, pmp2sdp alone, so a
    # setup with its own pmp2sdp wrapper (pmp2sdp_bin) keeps working.
    launch: Sequence[str] = ()

    name = "sdpb"

    def __post_init__(self):
        self.extra_args = tuple(self.extra_args)
        self.launch = tuple(self.launch)
        for word in self.extra_args:
            if word.split("=", 1)[0] in ("--precision", "-p"):
                # The grid check must run at sdpb's precision.
                raise ValueError(f"sdpb extra {word!r}: sliceloop sets sdpb's precision "
                                 f"itself; use --precision")
        self._write_solution, self._other_extras = write_solution(self.extra_args, "sdpb")

    def version(self) -> str:
        try:
            res = subprocess.run([self.sdpb_bin, "--version"], capture_output=True,
                                 text=True, timeout=30)
            lines = (res.stdout or res.stderr).strip().splitlines()
            return lines[0].strip() if lines else "unknown"
        except Exception:
            return "unknown"

    def _scale(self, side: str) -> str:
        """The initialMatrixScale<side> sdpb gets: the extras' or ours."""
        name = f"--initialMatrixScale{side}"
        words = list(self.extra_args)
        for i, word in enumerate(words):
            if word.startswith(name + "="):
                return word.split("=", 1)[1]
            if word == name and i + 1 < len(words):
                return words[i + 1]
        return self.initial_matrix_scale

    def options_record(self) -> dict:
        primal, dual = self._scale("Primal"), self._scale("Dual")
        scale = ({"initial_matrix_scale": primal} if primal == dual else
                 {"initial_matrix_scale_primal": primal, "initial_matrix_scale_dual": dual})
        return {
            "sdpb_bin": self.sdpb_bin,
            "pmp2sdp_bin": self.pmp2sdp_bin,
            "mpirun_bin": self.mpirun_bin,
            **scale,
            "extra_args": list(self.extra_args),
            **({"launch": list(self.launch)} if self.launch else {}),
        }

    def working_precision(self, bits: int) -> int:
        # sdpb computes with GMP mpf, which rounds --precision up to whole
        # 64-bit limbs; the grid check runs at that same precision.  It costs
        # nothing: a number of `bits` bits already occupies whole limbs.
        return -(-bits // 64) * 64

    def check_options(self, *, gaps, precision: int, max_iterations: int,
                      procs: int) -> None:
        pass  # sdpb reports its own errors

    def output_paths(self, scratch_dir: Path) -> list[Path]:
        return [Path(scratch_dir) / name for name in ("sdp", "sdp.ck", "sdpb_out")]

    def check_programs(self, *, procs: int) -> None:
        # Only the first word of each command runs on this machine: a launcher
        # may run the programs elsewhere (inside a container, on other nodes).
        if self.launch:
            if shutil.which(self.launch[0]) is None:
                raise ValueError(f"cannot run {self.launch[0]!r}: not found or not "
                                 f"executable (the first word of --solver-launch)")
            return
        for program, flag in ((self.pmp2sdp_bin, "--pmp2sdp-bin"),
                              (self.mpirun_bin, "--mpirun-bin") if procs > 1
                              else (self.sdpb_bin, "--solver-bin")):
            if shutil.which(program) is None:
                raise ValueError(f"cannot run {program!r}: not found or not executable "
                                 f"(give its path with {flag})")

    def solve(self, pmp_path: Path, scratch_dir: Path, *, gap: float,
              precision: int, max_iterations: int, procs: int,
              want_slack: bool, verbose: bool) -> InnerResult:
        scratch_dir = Path(scratch_dir)
        # sdpb would resume from <sdpDir>.ck; every solve is a cold start,
        # so the checkpoint folder is wiped before each solve.
        sdp_dir, ck_dir, out_dir = self.output_paths(scratch_dir)

        if sdp_dir.exists():
            shutil.rmtree(sdp_dir)
        run_pmp2sdp(pmp_path, sdp_dir, precision=precision,
                    pmp2sdp_bin=self.pmp2sdp_bin, launch=self.launch,
                    stream_output=verbose)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        if ck_dir.exists():
            shutil.rmtree(ck_dir)
        extra_names = {a.split("=", 1)[0] for a in self._other_extras}
        scale_flags = [
            f"--initialMatrixScalePrimal={self.initial_matrix_scale}",
            f"--initialMatrixScaleDual={self.initial_matrix_scale}",
        ]
        info = run_sdpb(
            sdp_dir, out_dir,
            precision=precision,
            duality_gap_threshold=gap,
            max_iterations=max_iterations,
            write_solution=self._write_solution,
            procs_per_node=procs,
            checkpoint_dir=ck_dir,
            extra_args=[
                *(f for f in scale_flags if f.split("=", 1)[0] not in extra_names),
                *self._other_extras,
            ],
            sdpb_bin=self.sdpb_bin,
            mpirun_bin=self.mpirun_bin,
            launch=self.launch,
            stream_output=verbose,
        )

        reason = info.get("terminateReason", "?")
        result = InnerResult(
            status=Status.OPTIMAL if reason == SDPB_OPTIMAL else Status.NOT_CONVERGED,
            reason=reason,
            iterations=int(info.get("iterations", 0)),
            primal_objective=info.get("primalObjective", ""),
            dual_objective=info.get("dualObjective", ""),
            duality_gap=info.get("dualityGap", ""),
        )
        if result.status is not Status.OPTIMAL:
            # Not a converged optimum: its vectors mean nothing, and sdpb may
            # not have written them.
            return result
        result.z = read_z(out_dir)
        result.y = read_y(out_dir)
        if want_slack:
            # Best effort: a missing or malformed c_minus_By must never fail
            # the solve; the driver warns and skips pruning / the seed.
            try:
                result.slack = read_c_minus_By(out_dir)
                if result.slack is None:
                    result.slack_note = ("ValueError: sdpb wrote no c_minus_By "
                                         "(c_minus_By/c_minus_By.json absent)")
            except Exception as e:
                result.slack = None
                result.slack_note = f"{type(e).__name__}: {e}"
        return result
