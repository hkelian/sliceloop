"""CLI entry point: sliceloop <problem_dir> [...]  (or python -m sliceloop)"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

from .driver import (WRITE_DEFAULT, WRITE_ITEMS, DriverOptions, EmptyProblemError, Plateau,
                     SeedCheck, SeedCheckError, solve)
from .inner_scone import SconeSolver
from .inner_sdpb import SdpbSolver
from .grid import load_problem_workers
from .problem import load_problem
from .results import load_seed, load_z
from .stamp import run_stamp


SOLVERS = ("sdpb", "scone")
# Exit status by run status (crashes: 1, from Python; a refused command line:
# 2, from argparse or _refuse).  3 for infeasible, as scone uses.
EXIT_CODES = {"optimal": 0, "infeasible": 3, "halted": 4}


class CommandLineError(SystemExit):
    """A command line sliceloop refuses: exit status 2, as argparse's own
    errors; str() is the message."""

    def __init__(self, message: str):
        super().__init__(2)
        self.message = message

    def __str__(self) -> str:
        return self.message


def _refuse(message: str) -> CommandLineError:
    """Print the refusal as argparse prints its errors and return the exception
    to raise (raise _refuse(...), so the control flow stays visible)."""
    message = message.removeprefix("error: ")
    print(f"sliceloop: error: {message}", file=sys.stderr, flush=True)
    return CommandLineError(message)


# Each backend's own flags (args attribute -> flag), refused with the other solver.
SDPB_FLAGS = {"pmp2sdp_bin": "--pmp2sdp-bin", "mpirun_bin": "--mpirun-bin"}
SCONE_FLAGS = {}
# Backends that take --solver-launch.
LAUNCH_SOLVERS = ("scone", "sdpb")


def _make_solver(args):
    """The inner solver from the command line; backend flags must match it."""
    if args.solver_launch is not None and args.solver not in LAUNCH_SOLVERS:
        raise _refuse(f"--solver-launch is not supported with --solver {args.solver} yet")
    if args.solver_launch is not None and args.mpirun_bin is not None:
        raise _refuse("--solver-launch and --mpirun-bin: give one (with --solver-launch, "
                      "its words run both pmp2sdp and sdpb)")
    for backend, flags in (("sdpb", SDPB_FLAGS), ("scone", SCONE_FLAGS)):
        if args.solver != backend:
            given = [f for k, f in flags.items() if getattr(args, k) is not None]
            if given:
                raise _refuse(f"{', '.join(given)}: {backend} flags, but --solver {args.solver}")
    program = args.solver_bin
    # --solver-extra is split as a shell would.
    extra = tuple(w for a in (args.solver_extra or ()) for w in shlex.split(a))
    try:
        if args.solver == "scone":
            return SconeSolver(
                scone_bin=program or SconeSolver.scone_bin,
                extra_args=extra,
                launch=tuple(shlex.split(args.solver_launch or "")),
            )
        defaults = SdpbSolver()
        return SdpbSolver(
            sdpb_bin=program or defaults.sdpb_bin,
            pmp2sdp_bin=args.pmp2sdp_bin or defaults.pmp2sdp_bin,
            mpirun_bin=args.mpirun_bin or defaults.mpirun_bin,
            extra_args=extra,
            launch=tuple(shlex.split(args.solver_launch or "")),
        )
    except ValueError as e:
        raise _refuse(f"error: {e}") from None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="sliceloop",
        allow_abbrev=False,     # only full names
        description="SLICE (Sampled Lazy Iterative Constraint Enforcement): "
                    "an outer loop around an inner solver (--solver: sdpb or scone) "
                    "for constraints imposed at chosen grid points.",
    )
    p.add_argument("problem_path", type=Path,
                   help="Directory containing problem.json (or path to a specific problem_*.json file)")
    p.add_argument("-w", "--work-dir", type=Path, required=True,
                   help="Working directory: solution.json, and what --write keeps.")
    p.add_argument("--solver", choices=list(SOLVERS), default="scone",
                   help="Inner solver (default: scone).")
    p.add_argument("--precision", type=int, default=512,
                   help="Precision in bits of sliceloop's own arithmetic (emitting the "
                        "PMP, checking the grid; default: 512). sdpb: also its computing "
                        "precision, rounded up to whole 64-bit limbs. scone: used as "
                        "given, and scone's --prec unless --solver-extra gives one.")
    p.add_argument("--duality-gap", type=float, default=1e-15, metavar="GAP",
                   help="Duality gap at which each inner solve stops (default: 1e-15; "
                        "sdpb: --dualityGapThreshold, scone: --gap, below 1).")
    p.add_argument("--procs", type=int, default=1,
                   help="Processes for every parallel part: the parallel load's "
                        "workers and the inner solver's (sdpb: MPI ranks, 1 = no "
                        "mpirun; scone: --threads, so the default runs it on one "
                        "thread).")
    p.add_argument("--solver-launch", type=str, default=None, metavar="WORDS",
                   help="Words put before the inner solver's programs on every call, "
                        "split as a shell would, to run them under a launcher such as "
                        "srun or mpirun. scone: e.g. --solver-launch=\"srun -N 2 -n 2 "
                        "--ntasks-per-node=1 --cpus-per-task=128 --kill-on-bad-exit=1\" "
                        "with --solver-bin scone-mpi; --procs stays the threads of each "
                        "process. sdpb: before both pmp2sdp and sdpb, e.g. "
                        "--solver-launch=\"mpirun -n 8\" or a container's \"singularity "
                        "exec sdpb.sif mpirun -n 8\"; it replaces --mpirun-bin, and the "
                        "launcher sets the processes.")
    p.add_argument("--solver-bin", type=str, default=None, metavar="PROGRAM",
                   help="The inner solver's program, a path or a name on PATH "
                        "(default: sdpb or scone). sdpb's second program is "
                        "--pmp2sdp-bin.")
    p.add_argument("--solver-extra", action="append", default=None, metavar="ARGS",
                   help="Words appended to every call of the inner solver, split as a "
                        "shell would; repeatable. Use the = form: --solver-extra=--quiet, "
                        "--solver-extra=\"--qr gs\" (scone), "
                        "--solver-extra=--stepLengthReduction=0.9 (sdpb). Options "
                        "sliceloop sets or that change the outcome or the output are "
                        "refused, except scone's --prec (e.g. --solver-extra=\"--prec "
                        "768\"): scone's precision is otherwise --precision. sdpb: "
                        "sliceloop gives --initialMatrixScalePrimal/Dual=1e30 (sdpb's "
                        "own default is 1e20) unless the extras give them.")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Stream the inner solver's output (sdpb / pmp2sdp, or scone's "
                        "report) and print per-block check diagnostics.")
    p.add_argument("--no-parallel-load", dest="parallel_load", action="store_false",
                   help="Load and check the grid in this process, not across --procs "
                        "workers (the default): same results, slower.")
    p.add_argument("--max-outer-iterations", type=int, default=50,
                   help="Stop after this many outer iterations (default 50): the run "
                        "then ends halted (exit 4), with solution.json written.")
    p.add_argument("--initial-active-from", type=Path, default=None,
                   help="A previous solution.json or binding_points.json (old or new "
                        "names). Each sampled block starts from the seed's final_active "
                        "of the block with the same label.")
    p.add_argument("--seed-fallback", choices=["empty", "defaults", "transfer"], default="empty",
                   help="Sampled blocks NOT in the seed: 'empty' (default) start with "
                        "no active points, the outer loop finds their tips; 'defaults' "
                        "use the block file's initial_active; 'transfer' take the seed's "
                        "points of another block (--transfer-from or --transfer-map), as "
                        "grid indices, so the two blocks' grids must be equal.")
    p.add_argument("--transfer-from", type=str, default=None, metavar="LABEL",
                   help="With --seed-fallback transfer: every block not in the seed "
                        "starts from the seed's points of block LABEL.")
    p.add_argument("--transfer-map", type=Path, default=None, metavar="FILE",
                   help="With --seed-fallback transfer: a JSON object {\"TARGET\": "
                        "\"SOURCE\", ...} naming the source of each block not in the "
                        "seed; \"*\" for every one not listed (otherwise they start "
                        "empty). A target that is in the seed or not in the problem is "
                        "refused.")
    p.add_argument("--seed-thin", type=int, default=None, metavar="N",
                   help="Thin the --initial-active-from seed as it is read: in each run "
                        "of consecutive points of a block keep every N-th and the last "
                        "(default 2; 0 or 1: off). The written binding_points.json stays "
                        "complete.")
    p.add_argument("--seed-check-at", type=Path, action="append", default=None, metavar="FILE",
                   help="Before the first solve, check the grid at FILE's z (a "
                        "solution.json, or {\"z\": [...]} of decimal strings) and add each "
                        "violated region's tip. Repeatable.")
    p.add_argument("--seed-check-extrapolate", type=Path, nargs=2, default=None,
                   metavar=("FAR", "NEAR"),
                   help="Before the first solve, after every --seed-check-at: the same "
                        "check at 2 z_NEAR - z_FAR, one step past NEAR towards this "
                        "problem, assuming equal steps (computed at --precision). FAR and "
                        "NEAR are the solution.json of the problems two steps and one step "
                        "away; nothing can check their order or spacing.")
    p.add_argument("--fill-negative-regions", type=int, default=0, metavar="W",
                   help="From the second check of a run on, add every point of a violated "
                        "region at most W points wide, not only its tip (default 0: tips "
                        "only). --k-add-per-block still caps the number of regions.")
    p.add_argument("--write", type=str, default=None, metavar="ITEMS",
                   help="What the work directory keeps besides solution.json, comma-"
                        "separated (default: " + ",".join(WRITE_DEFAULT) + "): seed = "
                        "binding_points.json after an optimal run, the binding active "
                        "points (see --binding-tol), ready for --initial-active-from; "
                        "scaling = block_scaling.json, the rescaling exponents; pmp = "
                        "pmp.json, the last iteration's PMP; solver = the solver's own "
                        "files (sdpb: sdp/, sdp.ck/, sdpb_out/; scone: scone_out/, "
                        "scone_report.txt); intermediate_pmp = intermediate/pmp.iter_<N>.json, "
                        "every iteration's PMP. An empty value keeps solution.json only.")

    # Backend flags default to None so that giving one with the other --solver
    # can be refused; the real defaults are the solver's.
    g_sdpb = p.add_argument_group("sdpb backend (--solver sdpb)")
    g_sdpb.add_argument("--pmp2sdp-bin", type=str, default=None, help="default: pmp2sdp")
    g_sdpb.add_argument("--mpirun-bin", type=str, default=None,
                        help="default: mpirun. Without --solver-launch, --procs > 1 runs "
                             "sdpb as MPIRUN_BIN -n PROCS sdpb, and pmp2sdp alone.")

    g_adv = p.add_argument_group(
        "advanced (the defaults are the validated ones)")
    g_adv.add_argument("--tol-tip", type=str, default="1e-30", metavar="TOL",
                   help="Tip-search tolerance (a decimal string, default 1e-30): a grid point "
                        "is violated when lambda_min of its rescaled block is below "
                        "-TOL, an ABSOLUTE bound in rescaled coordinates (under "
                        "--no-block-rescale: relative to the block's largest entry). Running at a lower "
                        "precision with relaxed sdpb thresholds (e.g. 1e-20 at 192 bits) "
                        "needs the same relaxation here.")
    g_adv.add_argument("--k-add-per-block", type=int, default=50,
                   help="Most tips added per block per outer iteration (default 50).")
    g_adv.add_argument("--in-run-prune", action=argparse.BooleanOptionalAction, default=True,
                   help="Drop active points whose slack has stayed inert (see "
                        "--prune-tol) for --prune-patience outer iterations, so every "
                        "inner solve stays small. A pruned point violated again is "
                        "re-added and kept; a converging iteration never prunes, so the "
                        "result is certified as without pruning. Default on.")
    g_adv.add_argument("--prune-patience", type=int, default=3,
                   help="Consecutive inert outer iterations before a point is pruned "
                        "(default 3). Higher prunes later.")
    g_adv.add_argument("--prune-tol", type=str, default="1e-4",
                   help="A point is inert when the smallest eigenvalue of its slack, "
                        "relative to the block, is above this (default 1e-4). Larger "
                        "prunes fewer; smaller prunes more, and more points come back.")
    g_adv.add_argument("--binding-tol", type=str, default="1e-3",
                   help="binding_points.json keeps a point when the smallest eigenvalue "
                        "of its slack, relative to the block, is at most this (default "
                        "1e-3). Larger keeps more.")
    g_adv.add_argument("--max-iterations-inner", type=int, default=500,
                   help="Iteration limit of each inner solve (default 500; sdpb: "
                        "--maxIterations; scone: --maxit, which holds for each entry of "
                        "its precision ladder, so a solve can make more in all).")
    g_adv.add_argument("--no-block-rescale", dest="block_rescale", action="store_false",
                   help="Do not rescale the blocks. By default every block is rescaled at "
                        "load by an exact power-of-2 congruence D M D so its diagonal is of "
                        "order one, its exponents in <work_dir>/block_scaling.json. For "
                        "comparison runs only (relative tip rule, unscaled slacks).")

    args = p.parse_args(argv)
    run_stamp()     # the code this run starts on, before the (long) load
    solver = _make_solver(args)

    # The precision of the run's own arithmetic is the backend's to say.
    _working = solver.working_precision(args.precision)
    if _working != args.precision:
        print(f"[precision] {args.precision} -> {_working} bits "
              f"(whole GMP limbs, matching {solver.name}'s actual precision)", flush=True)
        args.precision = _working

    # One plateau: a ramp of several is the library's, DriverOptions.plateaus.
    plateaus = [Plateau(args.duality_gap, args.tol_tip)]
    try:
        solver.check_options(gaps=[args.duality_gap], precision=args.precision,
                             max_iterations=args.max_iterations_inner, procs=args.procs)
    except ValueError as e:
        raise _refuse(f"error: {e}") from None

    initial_active_override = None
    if args.initial_active_from is not None:
        try:
            initial_active_override = load_seed(args.initial_active_from)
        except ValueError as e:
            raise _refuse(str(e)) from None
        print(f"[active-set seed] loaded seed from {args.initial_active_from}: "
              f"{len(initial_active_override)} block labels "
              f"(fallback={args.seed_fallback} for unmatched)")
    elif args.seed_thin is not None and args.seed_thin > 1:
        raise _refuse("error: --seed-thin thins the --initial-active-from seed; none given")

    transfer_map = _transfer_map(args)

    seed_checks = []
    try:
        for path in args.seed_check_at or []:
            seed_checks.append(SeedCheck("at", tuple(load_z(path)), (str(path),)))
        if args.seed_check_extrapolate is not None:
            a, b = args.seed_check_extrapolate
            seed_checks.append(SeedCheck("extrapolate", (tuple(load_z(a)), tuple(load_z(b))),
                                         (str(a), str(b))))
    except (OSError, ValueError) as e:
        raise _refuse(f"error: {e}") from None

    # Before the (slow) problem load, so that DriverOptions refuses bad values
    # at once.
    try:
        options = DriverOptions(
            precision=args.precision,
            plateaus=plateaus,
            max_iterations_inner=args.max_iterations_inner,
            max_outer_iterations=args.max_outer_iterations,
            k_add_per_block=args.k_add_per_block,
            solver=solver,
            procs=args.procs,
            write=_write_items(args),
            verbose=args.verbose,
            initial_active_override=initial_active_override,
            initial_active_from=(str(args.initial_active_from)
                                 if args.initial_active_from is not None else None),
            seed_fallback=args.seed_fallback,
            transfer_map=transfer_map,
            binding_tol=args.binding_tol,
            in_run_prune=args.in_run_prune,
            prune_patience=args.prune_patience,
            prune_tol=args.prune_tol,
            block_rescale=args.block_rescale,
            fill_negative_regions=args.fill_negative_regions,
            seed_checks=seed_checks,
            seed_thin=DriverOptions.seed_thin if args.seed_thin is None else args.seed_thin,
        )
    except ValueError as e:
        raise _refuse(f"error: {e}") from None

    # Last of the checks, so that a mistake in the command line is reported
    # first; still before the load.
    try:
        solver.check_programs(procs=args.procs)
    except ValueError as e:
        raise _refuse(f"error: {e}; the inner solver is {args.solver} "
                      f"(--solver: {', '.join(SOLVERS)})") from None

    _t_load = time.time()
    if args.parallel_load:
        problem = load_problem_workers(args.problem_path, args.precision,
                                       args.procs,
                                       rescale=args.block_rescale)
    else:
        problem = load_problem(args.problem_path)
    if args.verbose:
        how = ("parallel load+materialize" if args.parallel_load
               else "loaded problem (json)")
        print(f"[setup] {how} in {time.time() - _t_load:.1f}s", flush=True)

    try:
        sol = solve(problem, args.work_dir, options)
    except (EmptyProblemError, SeedCheckError) as e:
        raise _refuse(f"error: {e}") from None
    finally:
        if problem.grid is not None:
            problem.grid.close()
    print()
    halt = sol.get("halt")
    if sol["status"] == "halted" and halt.get("cause") == "max_outer_iterations":
        print(f"HALTED (not converged): reached --max-outer-iterations "
              f"{options.max_outer_iterations} before the grid was certified; "
              f"'Optimal' below is the last good iterate, not a converged bound.")
    elif sol["status"] == "halted":
        print(f"HALTED (not converged): the inner solver ended {halt['inner_status']} "
              f"({halt['inner_reason']!r}) at outer iter {halt['outer_iter']}; "
              f"'Optimal' below is the last good iterate, not a converged bound.")
    elif sol["status"] == "infeasible":
        print(f"INFEASIBLE: the inner solver proved the problem infeasible at outer "
              f"iter {halt['outer_iter']} ({halt['inner_reason']!r}).")
    print(f"Optimal:  {sol['optimal']}")
    print(f"Solution written to {args.work_dir / 'solution.json'}")
    return EXIT_CODES[sol["status"]]


def _transfer_map(args) -> dict | None:
    """--transfer-from / --transfer-map as one map, target -> source ("*": all);
    exactly one of them with --seed-fallback transfer, neither without."""
    given = [f for f, v in (("--transfer-from", args.transfer_from),
                            ("--transfer-map", args.transfer_map)) if v is not None]
    if args.seed_fallback != "transfer":
        if given:
            raise _refuse(f"{given[0]} needs --seed-fallback transfer")
        return None
    if len(given) != 1:
        raise _refuse("--seed-fallback transfer needs one of --transfer-from, --transfer-map")
    if args.initial_active_from is None:
        raise _refuse("--seed-fallback transfer copies points of the seed: give "
                      "--initial-active-from")
    if args.transfer_from is not None:
        return {"*": args.transfer_from}
    try:
        m = json.loads(args.transfer_map.read_text())
    except (OSError, ValueError) as e:
        raise _refuse(f"--transfer-map {args.transfer_map}: {e}") from None
    if not isinstance(m, dict) or not m or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in m.items()):
        raise _refuse(f"--transfer-map {args.transfer_map}: expected a non-empty JSON object "
                      f"of labels, {{\"TARGET\": \"SOURCE\", ...}}")
    return m


def _write_items(args) -> tuple[str, ...]:
    """--write's items (default WRITE_DEFAULT)."""
    if args.write is None:
        return tuple(WRITE_DEFAULT)
    items = [i.strip() for i in args.write.split(",") if i.strip()]
    unknown = [i for i in items if i not in WRITE_ITEMS]
    if unknown:
        raise _refuse(f"--write: unknown item(s) {', '.join(unknown)}; "
                      f"known: {', '.join(WRITE_ITEMS)}")
    return tuple(items)


if __name__ == "__main__":
    sys.exit(main())
