"""scone as the inner solver: one `scone --pmp` call per solve, cold-started.

scone reads the intermediate PMP as it is (every polynomial a constant) and
writes SDPB's output folder, so the folder readers of sdpb_runner serve both
backends.  What differs from SDPB, and how it is handled here, follows scone
0.1.0's docs/SDPB.md, docs/OPTIONS.md and docs/OUTPUT.md ("How a run can end").

Files under the work folder:
  scone_out/         scone's --outDir (out.txt, iterations.json, y.txt, z.txt,
                     c_minus_By/c_minus_By.json, and the other files that a
                     --writeSolution in the extras asks for), wiped before every solve,
                     which also removes every stale-file case (an old out.txt
                     after exit 2 or 5, first-attempt files after scone's
                     second attempt).
  scone_report.txt   scone's standard output and error of the last solve:
                     its verdict and, when it is not solved, why (both runs
                     of a solve that is run again, below).

MPI (scone-mpi, `launch`): the words of `launch` (e.g. srun ... or mpirun
-n 2) go before the binary; --threads stays threads per process.  Process 0
alone prints and writes, so the folder and the report are read as without
MPI.  Two differences are handled here:
  - srun can return 143 for an early exit of process 0; its line "task 0:
    Exited with exit code N" then gives scone's own status.
  - scone-mpi does not make scone's second attempt itself: it ends after the
    first, with a NOTE that names the attempt it could not start.  Where that
    attempt is a command-line option (SECOND_ATTEMPTS), the solve is run once
    more with it, as plain scone would; otherwise it ends as it stands.

Precision: scone's --prec is the run's precision, unless the extras
give one ("--prec N": then sliceloop passes none of its own).  It is the
precision of reading the data, of its one-time change of variables and
of its final check, certificate and written files.  Its iterations run on its
own precision ladder (default double-double, then 192 bits), so neither
precision sharpens y; only a lower gap does.  --prec caps that ladder and must
exceed the cancellation depth scone reports by about 100 bits; too few bits
end the solve uncertified (a halt), not with a wrong bound.  sliceloop's
checks run at the run's precision, unrounded (working_precision).
"""
from __future__ import annotations

import collections
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .inner import InnerResult, InnerSolverError, Status
from .sdpb_runner import read_c_minus_By, read_out_txt, read_y, read_z, write_solution

# scone writes SDPB's words exactly for a certified optimum, and only then.
SCONE_OPTIMAL = "found primal-dual optimal solution"

# Options sliceloop sets or records (use its flags instead), those that change
# what counts as solved, and those that break the backend (other inputs or
# outputs, no solve).
FORBIDDEN_EXTRAS = {
    "--gap": "--duality-gap",
    "--maxit": "--max-iterations-inner", "--threads": "--procs",
    "--gap-rule": None, "--feas": None,
    "--pmp": None, "--cone": None, "--outDir": None, "-o": None, "--out": None,
    "--objectives": None, "--eval-y": None,
    "--dump-rows": None,
}

# scone's ranges (docs/OPTIONS.md; outside them it exits 2 before any work).
PREC_RANGE = (101, 16777216)
MAXIT_RANGE = (1, 1000000)
THREADS_RANGE = (1, 4096)

TAIL_LINES = 30

# scone-mpi's NOTE for a second attempt it could not start, by the words that
# name the attempt, and the option that makes the same run (scone's
# src/main.cpp, 0.2.0+mpi.test1).  Only the first match is acted on.
SECOND_ATTEMPTS = (
    ("with the file read as under --metric unitarity, could not be started",
     ("--metric", "unitarity")),
    ("(the same command line with --ortho gs computes the change of variables "
     "as that attempt would), could not be started", ("--ortho", "gs")),
)
SRUN_EXIT = re.compile(r"task 0: Exited with exit code (\d+)")


def _extra_prec(words: Sequence[str]) -> Optional[int]:
    """The value of "--prec N" in scone's extra words, or None."""
    prec = None
    for i, word in enumerate(words):
        if word.startswith("--prec="):
            raise ValueError(f"scone extra {word!r}: scone takes the value as the next "
                             f"word: --prec {word.split('=', 1)[1]}")
        if word == "--prec":
            value = words[i + 1] if i + 1 < len(words) else ""
            if not value.isdigit():
                raise ValueError(f"scone extra --prec needs a number of bits; got {value!r}")
            prec = int(value)
    return prec

@dataclass
class SconeSolver:
    scone_bin: str = "scone"
    # Words appended verbatim to every scone call (e.g. ("--qr", "gs"), or
    # ("--prec", "768") to run scone above the run's precision).
    extra_args: Sequence[str] = ()
    # Words put before the binary, to run it under MPI (e.g. ("mpirun", "-n",
    # "2", "--bind-to", "none")); empty runs it directly.
    launch: Sequence[str] = ()

    name = "scone"

    def __post_init__(self):
        self.extra_args = tuple(self.extra_args)
        self.launch = tuple(self.launch)
        for word in self.extra_args:
            opt = word.split("=", 1)[0]
            if opt in FORBIDDEN_EXTRAS:
                instead = FORBIDDEN_EXTRAS[opt]
                raise ValueError(
                    f"scone extra {word!r}: sliceloop "
                    + (f"sets {opt} itself; use {instead}" if instead
                       else f"does not allow {opt} (it changes the outcome or "
                            f"the files the backend reads)"))
        self._extra_prec = _extra_prec(self.extra_args)
        self._write_solution, self._other_extras = write_solution(self.extra_args, "scone")
        self._prec_used: Optional[int] = None

    def resolved_prec(self, precision: int) -> int:
        return self._extra_prec if self._extra_prec is not None else precision

    def version(self) -> str:
        try:
            res = subprocess.run([self.scone_bin, "--version"], capture_output=True,
                                 text=True, timeout=30)
            lines = (res.stdout or res.stderr).strip().splitlines()
            return lines[0].strip() if lines else "unknown"
        except Exception:
            return "unknown"

    def options_record(self) -> dict:
        record = {
            "scone_bin": self.scone_bin,
            # As passed to scone (None only if no solve ran and the extras
            # give none).
            "scone_prec": (str(self._prec_used) if self._prec_used is not None
                           else (str(self._extra_prec) if self._extra_prec is not None
                                 else None)),
            "extra_args": list(self.extra_args),
        }
        if self.launch:
            record["launch"] = list(self.launch)
        return record

    def working_precision(self, bits: int) -> int:
        return bits

    def check_options(self, *, gaps, precision: int, max_iterations: int,
                      procs: int) -> None:
        for g in gaps:
            if not 0 < g < 1:
                raise ValueError(f"scone needs every duality gap in (0, 1); got {g:g}")
        prec = self.resolved_prec(precision)
        if not PREC_RANGE[0] <= prec <= PREC_RANGE[1]:
            raise ValueError(f"scone's --prec must be in [{PREC_RANGE[0]}, {PREC_RANGE[1]}]; "
                             f"got {prec} (--precision, or --prec in --solver-extra)")
        if not MAXIT_RANGE[0] <= max_iterations <= MAXIT_RANGE[1]:
            raise ValueError(f"scone's --maxit must be in [{MAXIT_RANGE[0]}, {MAXIT_RANGE[1]}]; "
                             f"got {max_iterations} (--max-iterations-inner)")
        if not THREADS_RANGE[0] <= procs <= THREADS_RANGE[1]:
            raise ValueError(f"scone's --threads must be in [{THREADS_RANGE[0]}, "
                             f"{THREADS_RANGE[1]}]; got {procs} (--procs)")

    def output_paths(self, scratch_dir: Path) -> list[Path]:
        return [Path(scratch_dir) / "scone_out", Path(scratch_dir) / "scone_report.txt"]

    def check_programs(self, *, procs: int) -> None:
        first = self.launch[0] if self.launch else self.scone_bin
        if shutil.which(first) is None:
            raise ValueError(f"cannot run {first!r}: not found or not executable"
                             + ("" if self.launch else
                                " (give scone's program with --solver-bin)"))

    def solve(self, pmp_path: Path, scratch_dir: Path, *, gap: float,
              precision: int, max_iterations: int, procs: int,
              want_slack: bool, verbose: bool) -> InnerResult:
        scratch_dir = Path(scratch_dir)
        out_dir, report_path = self.output_paths(scratch_dir)
        prec = self.resolved_prec(precision)
        self._prec_used = prec
        # scone takes an option's value as the next word (--gap=1e-15 is refused).
        cmd = [
            *self.launch, self.scone_bin, "--pmp", str(pmp_path),
            "--gap", repr(float(gap)),
            *(() if self._extra_prec is not None else ("--prec", str(prec))),
            "--maxit", str(max_iterations),
            "--threads", str(procs),
            "--outDir", str(out_dir),
            "--writeSolution", self._write_solution,
            *self._other_extras,
        ]
        run = self._run(cmd, out_dir, report_path, verbose, append=False)
        if run.rc == 1 and run.second_attempt is not None:
            words = run.second_attempt
            print(f"[scone] the second attempt was not started under MPI; "
                  f"solving again with {' '.join(words)}", flush=True)
            run = self._run(cmd + list(words), out_dir, report_path, verbose,
                            append=True)
        return self._outcome(run, out_dir, report_path, want_slack)

    def _run(self, cmd: list, out_dir: Path, report_path: Path, verbose: bool,
             append: bool) -> "_Run":
        """One call of scone, out_dir wiped first; its report written to (or,
        append, added to) report_path."""
        if out_dir.exists():
            shutil.rmtree(out_dir)
        # One pipe for both streams, drained line by line to the end: the
        # verdict is on stdout, the infeasibility sentence and the NOTEs on
        # stderr, and a caller that reads neither until the end can hang
        # (docs/LIMITS.md).
        run = _Run(cmd=cmd, tail=collections.deque(maxlen=TAIL_LINES))
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
        except OSError as e:
            raise InnerSolverError(f"cannot run scone: {e}\ncmd: {' '.join(cmd)}") from e
        with open(report_path, "a" if append else "w") as report:
            if append:
                report.write(f"\n===== sliceloop: solved again: {' '.join(cmd)}\n\n")
            for line in proc.stdout:
                report.write(line)
                if verbose:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                self._scan(run, line)
        run.rc = proc.wait()
        if self.launch and run.rc not in (0, 1, 3) and run.launcher_exit is not None:
            run.rc = run.launcher_exit
        return run

    def _scan(self, run: "_Run", line: str) -> None:
        if not line.strip():
            return
        run.tail.append(line.rstrip("\n"))
        if line.rstrip().endswith("the problem is infeasible"):
            run.infeasible_line = line.strip()
        if self.launch:
            m = SRUN_EXIT.search(line)
            if m:
                run.launcher_exit = int(m.group(1))
            if "NOTE:" in line and run.second_attempt is None:
                for words, option in SECOND_ATTEMPTS:
                    if words in line and option[0] not in run.cmd:
                        run.second_attempt = option
                        break

    def _outcome(self, run: "_Run", out_dir: Path, report_path: Path,
                 want_slack: bool) -> InnerResult:
        rc, tail, cmd = run.rc, run.tail, run.cmd
        out_txt = out_dir / "out.txt"
        has_text = out_txt.exists() and out_txt.read_text().strip() != ""
        last = tail[-1].strip() if tail else ""

        def failure(what: str) -> InnerSolverError:
            return InnerSolverError(
                f"scone {what} (exit {rc}).\ncmd: {' '.join(cmd)}\n"
                f"report ({report_path}), last lines:\n" + "\n".join(tail))

        if rc == 3:
            return InnerResult(status=Status.INFEASIBLE,
                               reason=run.infeasible_line or last or "infeasible")
        if rc not in (0, 1):
            # 2 bad command line, 5 output not writable, negative or >= 128 a
            # signal (subprocess reports a signal as a negative code).
            raise failure("failed")
        if not has_text:
            if rc == 0:
                raise failure("ended without writing out.txt")
            # A run without a result: a refused file, a numerical ending
            # ("raise --prec", a variable linearly dependent, a block that
            # lost rank), or a second attempt that stopped before writing.
            # Not a crash: the run halts and keeps its last good iterate.
            print(f"[scone] no result; see {report_path}", flush=True)
            return InnerResult(status=Status.NOT_CONVERGED,
                               reason=f"no result (exit 1, empty out.txt): {last}")

        info = read_out_txt(out_txt, out_dir / "iterations.json")
        reason = info.get("terminateReason", "?")
        result = InnerResult(
            status=Status.NOT_CONVERGED,
            reason=reason,
            iterations=int(info.get("iterations", 0)),
            primal_objective=info.get("primalObjective", ""),
            dual_objective=info.get("dualObjective", ""),
            duality_gap=info.get("dualityGap", ""),
        )
        if rc == 1:
            # Not solved, in scone's own words ("not converged: ..."); we follow
            # its verdict, also for "the bounds are proved, the point is not
            # confirmed by the solver's own check".
            print(f"[scone] not solved: {reason!r}; see {report_path}", flush=True)
            return result
        if reason != SCONE_OPTIMAL:
            # Exit 0 with other words happens only under --gap-rule distance,
            # which the extras refuse.
            raise failure(f"exited 0 with terminateReason {reason!r}")

        result.status = Status.OPTIMAL
        result.z = read_z(out_dir)
        result.y = read_y(out_dir)
        if want_slack:
            # Best effort, as for SDPB: the driver warns and skips pruning /
            # the seed when the slack cannot be read.
            try:
                result.slack = read_c_minus_By(out_dir)
                if result.slack is None:
                    result.slack_note = ("ValueError: scone wrote no c_minus_By "
                                         "(c_minus_By/c_minus_By.json absent)")
            except Exception as e:
                result.slack = None
                result.slack_note = f"{type(e).__name__}: {e}"
        return result


@dataclass
class _Run:
    """What one scone call left: its exit status (scone's own, under a
    launcher that reports it), the report's last lines, and what was seen in
    the report."""
    cmd: list
    tail: collections.deque
    rc: int = 0
    infeasible_line: Optional[str] = None
    launcher_exit: Optional[int] = None
    second_attempt: Optional[tuple] = None
