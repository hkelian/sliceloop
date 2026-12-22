"""SLICE: Sampled Lazy Iterative Constraint Enforcement.

Solve max b·y s.t. F_j(x) >= 0 for every x of a chosen grid, by imposing the
constraint only at a growing finite subset of the grid points (per block): an
outer loop around an inner solver (sdpb or scone), with arb balls
(python-flint) at the run's precision for the violation check.
"""
from .problem import Problem, ConstantBlock, SampledBlock, load_problem
from .emit_pmp import write_intermediate_pmp
from .violation import F_matrix, min_eigenvalue, find_negative_tips
from .sdpb_runner import run_pmp2sdp, run_sdpb, read_y, read_z
from .inner import InnerSolver, InnerResult, InnerSolverError, Status
from .inner_sdpb import SdpbSolver
from .inner_scone import SconeSolver
from .driver import solve, DriverOptions, Plateau, SeedCheck
from .results import load_solution, load_seed
from .grid import load_problem_workers

__all__ = [
    "Problem", "ConstantBlock", "SampledBlock", "load_problem", "load_problem_workers",
    "write_intermediate_pmp",
    "F_matrix", "min_eigenvalue", "find_negative_tips",
    "run_pmp2sdp", "run_sdpb", "read_y", "read_z",
    "InnerSolver", "InnerResult", "InnerSolverError", "Status", "SdpbSolver", "SconeSolver",
    "solve", "DriverOptions", "Plateau", "SeedCheck", "load_solution", "load_seed",
]
