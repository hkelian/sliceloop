"""The inner-solver interface: what the outer loop needs from one solve.

Each outer iteration hands the inner solver a constant-only PMP (one block per
imposed grid point, plus the constant blocks) and gets back an InnerResult.
The driver acts only on the result: it never opens a solver's files.  A
backend (inner_sdpb.SdpbSolver, inner_scone.SconeSolver) runs its solver,
reads its own output and converts it to this form.

This module imports no backend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable


class Status(Enum):
    """How one inner solve ended."""
    OPTIMAL = "optimal"              # converged to the requested gap
    NOT_CONVERGED = "not_converged"  # finished without converging (iteration limit, stall, ...)
    INFEASIBLE = "infeasible"        # proved the imposed problem infeasible


class InnerSolverError(RuntimeError):
    """The solver did not finish a solve (crash, bad command line, unwritable
    output).  An unconverged or infeasible solve is a Status, not an error."""


@dataclass
class InnerResult:
    """One inner solve, as the driver sees it.

    The defaults stand for a value the solver did not report.  Objectives are
    kept as the solver's strings, never parsed ("inf" is allowed).

    z, y and slack are filled only when status is OPTIMAL.

    slack: one entry per imposed block, in emit order (constant blocks first,
    then each sampled block's active grid points in ascending order).  For a
    PSD block of dimension d: the constraint matrix at the solution, as the
    d(d+1)/2 entries of its upper triangle stored column by column (LAPACK
    'U'), as decimal strings, in the coordinates of the emitted PMP (rescaled
    when block rescaling is on).  Known only up to a positive factor per block:
    the driver uses only its relative minimum eigenvalue.  None when not asked
    for, or when it could not be read (then slack_note says why).
    """
    status: Status
    reason: str = "?"
    iterations: int = 0
    primal_objective: str = ""
    dual_objective: str = ""
    duality_gap: str = ""
    z: list = field(default_factory=list)
    y: list = field(default_factory=list)
    slack: Optional[list] = None
    slack_note: Optional[str] = None


@runtime_checkable
class InnerSolver(Protocol):
    """A backend.  `precision` and `max_iterations` are passed to every
    backend; each documents how it maps them onto its own solver."""
    name: str

    def version(self) -> str:
        """The solver's version, best effort: never raises."""
        ...

    def options_record(self) -> dict:
        """The backend's own settings, for the run record."""
        ...

    def working_precision(self, bits: int) -> int:
        """The precision of sliceloop's own arithmetic (emitting the PMP,
        checking the grid) with this backend, when the run asks for `bits`.
        Called by the CLI; driver.solve() uses the precision it is
        given."""
        ...

    def check_options(self, *, gaps, precision: int, max_iterations: int,
                      procs: int) -> None:
        """Raise ValueError for a value the solver would refuse, so the CLI
        stops before the (slow) problem load."""
        ...

    def output_paths(self, scratch_dir: Path) -> list[Path]:
        """The files and folders solve() writes in scratch_dir: what a run
        removes at the end when it is not to keep the solver's files."""
        ...

    def check_programs(self, *, procs: int) -> None:
        """Raise ValueError naming a program the backend would start itself
        (the first word of each command line) that cannot be found, so the CLI
        stops before the (slow) problem load.  A program started under a
        launcher is not checked: it may exist only where the launcher runs it."""
        ...

    def solve(self, pmp_path: Path, scratch_dir: Path, *, gap: float,
              precision: int, max_iterations: int, procs: int,
              want_slack: bool, verbose: bool) -> InnerResult:
        """Solve the PMP at pmp_path.  scratch_dir is the run's work folder;
        the backend owns the names of the folders it creates there.  Raises
        InnerSolverError when the solver does not finish a solve."""
        ...
