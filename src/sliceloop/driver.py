"""The SLICE outer loop: solve() and its options.

The driver talks to the inner solver only through inner.InnerSolver and opens
no solver file.  The inner solver is cold-started every outer iteration.
The output solution.json follows schema.json's "solution" entry.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

from . import arbnum
from .problem import Problem
from .emit_pmp import PmpWriter
from .grid import LocalGrid
from .inner import InnerResult, InnerSolver, Status
from .inner_scone import SconeSolver
from .stamp import run_stamp
from .violation import (
    parse_z,
    constant_block_residual,
    binding_active_sets,
    active_slack_min_eigs,
)


def _fmt(x) -> str:
    """A number for log lines: three significant digits."""
    return arbnum.text(x, 3)


class Plateau(NamedTuple):
    """One plateau of the outer loop: two different tolerances.

    duality_gap: ends one inner solve (the solver's duality-gap threshold).
    tol_tip:     the outer loop's: a grid point is added to the active set
                 only if lambda_min of F there is below -tol_tip (a decimal string).
                 Absolute in rescaled coordinates with block rescaling (the
                 default); relative to the block's largest entry without.
    max_iterations: a non-final plateau ends after this many outer iterations
                 even if tips remain (None: only when none remain).  The final
                 plateau always runs until the grid is certified.
    """
    duality_gap: float
    tol_tip: str
    max_iterations: Optional[int] = None


class SeedCheck(NamedTuple):
    """A grid check before the first solve, tips only: at z ("at"), or
    at 2 z_B - z_A ("extrapolate", z = (z_A, z_B)), computed at the run's
    precision.  Each z is the full vector of decimal strings, as in
    solution.json; sources name where they came from, for the record."""
    kind: str
    z: tuple
    sources: tuple = ()


# What a run leaves in its work folder besides solution.json, which it always
# writes; during the run the solver's files are always written and read.
WRITE_ITEMS = ("seed", "scaling", "pmp", "solver", "intermediate_pmp")
WRITE_DEFAULT = ("seed", "scaling", "pmp", "solver")


@dataclass
class DriverOptions:
    """The options of solve(); the CLI's flags map onto them (cli.py), and its
    help describes each.  Defaults are the validated ones."""
    # Bits of sliceloop's own arithmetic (emit, grid check), used as given: the
    # CLI passes solver.working_precision(--precision).
    precision: int = 512
    # Gaps strictly decreasing, tightest last; (duality_gap, tol_tip) pairs are
    # converted.  No ramp generator on purpose: pass the list you want.
    plateaus: Sequence[Plateau] = (Plateau(1e-15, "1e-30"),)
    max_outer_iterations: int = 50
    k_add_per_block: int = 50
    # The solver's own settings (binaries, extra flags) live on it.
    solver: InnerSolver = field(default_factory=SconeSolver)
    # For every parallel part: the parallel load's workers and the inner
    # solver's (sdpb: MPI ranks, 1 = no mpirun; scone: threads).
    procs: int = 1
    max_iterations_inner: int = 500            # per inner solve
    # Block rescaling, rescale.py.  When on, tol_tip is absolute in rescaled coordinates,
    # and so are c_minus_By, the residuals and the prune and seed slacks; z and
    # y are unchanged.  A parallel load must be made with the same flag (checked).
    block_rescale: bool = True
    verbose: bool = False                      # stream the inner solver's output live
    # Seed: label -> grid indices to start from.  It chooses which points are
    # imposed, not the inner solver's starting iterate.  Blocks whose
    # label is absent follow seed_fallback: "empty" (no point), "defaults"
    # (the block file's initial_active) or "transfer": another block's seed
    # points, as grid indices (so the two grids must be equal), by
    # transfer_map: target label -> source label, "*" standing for every
    # unmatched block not listed (unlisted ones without "*" start empty).
    initial_active_override: Optional[dict] = None
    initial_active_from: Optional[str] = None  # the seed's path, for the record only
    seed_fallback: str = "empty"
    transfer_map: Optional[dict] = None
    # Items of WRITE_ITEMS: seed = binding_points.json after an optimal run
    # (the active points whose slack's smallest relative eigenvalue is at most
    # binding_tol, _write_seed); scaling = block_scaling.json; pmp = the last
    # iteration's pmp.json; solver = the solver's own files (its
    # output_paths); intermediate_pmp = intermediate/pmp.iter_<N>.json.
    write: Sequence[str] = WRITE_DEFAULT
    binding_tol: str = "1e-3"
    # In-run pruning: _Pruning.
    in_run_prune: bool = True
    prune_patience: int = 3
    prune_tol: str = "1e-4"
    # Fewer outer iterations along a ladder.
    # Each is off by default, and solution.json names it only when it is on, so
    # a run without them writes what earlier versions wrote.
    # From the second check of a run on, a violated run at most this wide is
    # added whole; 0: tips only.
    fill_negative_regions: int = 0
    # Checks before the first solve, after seed_thin; the "at" ones first, in
    # order, then the "extrapolate" ones.
    seed_checks: Sequence[SeedCheck] = ()
    # Thin the seed's sets when read: in each run of consecutive indices keep
    # every seed_thin-th point and the last; 0 or 1: off.  Acts only on
    # a seed (initial_active_override).
    seed_thin: int = 2

    def __post_init__(self) -> None:
        """Normalize plateaus to a tuple of Plateau and validate them.
        Runs for library callers too, and fails before the (slow) problem load."""
        try:
            sched = tuple(Plateau(float(pl[0]), str(pl[1]), *pl[2:]) for pl in self.plateaus)
        except (TypeError, ValueError, IndexError) as e:
            raise ValueError(
                f"plateaus must be a sequence of (duality_gap, tol_tip[, max_iterations]): {e}"
            ) from None
        if not sched:
            raise ValueError("plateaus must be non-empty")
        gaps = [pl.duality_gap for pl in sched]
        if any(a <= b for a, b in zip(gaps, gaps[1:])):
            raise ValueError(
                f"plateau duality gaps must be strictly decreasing (tightest "
                f"last), got {gaps}"
            )
        for pl in sched:
            try:
                arbnum.parse_pair(pl.tol_tip, 53)
            except (TypeError, ValueError, AttributeError):
                raise ValueError(f"plateaus: bad tol_tip {pl.tol_tip!r}") from None
            if pl.max_iterations is not None and (
                    not isinstance(pl.max_iterations, int) or pl.max_iterations < 1):
                raise ValueError(f"plateaus: max_iterations must be a positive integer, "
                                 f"got {pl.max_iterations!r}")
        if sched[-1].max_iterations is not None:
            raise ValueError("plateaus: the final plateau runs until the grid is certified; "
                             "it takes no max_iterations")
        self.plateaus = sched
        if self.seed_fallback not in ("empty", "defaults", "transfer"):
            raise ValueError(f"seed_fallback must be 'empty', 'defaults' or 'transfer', "
                             f"got {self.seed_fallback!r}")
        if self.seed_fallback == "transfer":
            if self.initial_active_override is None:
                raise ValueError("seed_fallback 'transfer' copies points of the seed: give a seed")
            if not self.transfer_map or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in self.transfer_map.items()):
                raise ValueError("seed_fallback 'transfer' needs transfer_map, "
                                 "{target label or '*': source label}")
            self.transfer_map = dict(self.transfer_map)
        elif self.transfer_map is not None:
            raise ValueError("transfer_map is used only with seed_fallback 'transfer'")
        unknown = set(self.write) - set(WRITE_ITEMS)
        if unknown:
            raise ValueError(f"write: unknown item(s) {sorted(unknown)}; "
                             f"known: {', '.join(WRITE_ITEMS)}")
        self.write = tuple(i for i in WRITE_ITEMS if i in set(self.write))
        if self.max_outer_iterations < 1:
            raise ValueError(f"max_outer_iterations must be at least 1, got {self.max_outer_iterations}")
        if self.fill_negative_regions < 0:
            raise ValueError(f"fill_negative_regions must be 0 or more, got {self.fill_negative_regions}")
        if self.seed_thin < 0:
            raise ValueError(f"seed_thin must be 0 or more, got {self.seed_thin}")
        checks = []
        for c in self.seed_checks:
            c = SeedCheck(*c)
            n_z = {"at": 1, "extrapolate": 2}.get(c.kind)
            if n_z is None:
                raise ValueError(f"seed check kind must be 'at' or 'extrapolate', got {c.kind!r}")
            zs = (c.z,) if c.kind == "at" else tuple(c.z)
            if len(zs) != n_z or not all(len(z) for z in zs):
                raise ValueError(f"seed check {c.kind!r}: expected {n_z} non-empty z vector(s)")
            checks.append(c)
        self.seed_checks = tuple(checks)


def _report_block_rescale(problem: Problem, work_dir: Path, verbose: bool,
                          write: bool) -> None:
    """Print the rescaling diagnostics (per block when verbose, one aggregate
    line always, warnings always), run the [1/2, 2) diagonal gate (raises), and
    if `write`, write <work_dir>/block_scaling.json with every block's
    exponents so any consumer can un-scale: C = D^-1 ~C D^-1, D = diag(2^-e_a/2)."""
    lines, warnings = problem.rescale_summary()
    if verbose:
        for line in lines:
            print(line, flush=True)
    st = list(problem.rescale_stats.values())
    e_min = min(s["e_min"] for s in st)
    e_max = max(s["e_max"] for s in st)
    off = max(s["off_after_max"] for s in st)
    print(f"[block-rescale] {len(st)} blocks rescaled at materialization: exponents in "
          f"[{e_min}, {e_max}] bits (~10^{e_min * 0.30103:.0f}..10^{e_max * 0.30103:.0f}), "
          f"diagonal sups now in [1/2, 2), off-diagonal sup after <= {off:.3g}; tip "
          f"tolerance is ABSOLUTE in rescaled coordinates"
          + (f"; exponents in {work_dir / 'block_scaling.json'}" if write else ""), flush=True)
    for w in warnings:
        print(f"[block-rescale] WARNING: {w}", flush=True)
    if not write:
        return
    blocks = []
    for blk in problem.constant_blocks:
        blocks.append({"label": blk.label, "kind": "constant", "dim": blk.dim,
                       "exp": blk.scale_exp})
    for blk in problem.sampled_blocks:
        blocks.append({"label": blk.label, "kind": "sampled", "dim": blk.dim,
                       "n_grid": blk.n_grid, "exp": blk.scale_exp})
    with open(work_dir / "block_scaling.json", "w") as f:
        json.dump({
            "rule": "~M^n_ab = 2^-(e_a+e_b)/2 M^n_ab, e_a = 2*round(log2(max_n |M^n_aa|)/2); "
                    "exp[k] = [e_1..e_dim] per grid point (constant blocks: one list); "
                    "un-scale a block value C~ with C = D^-1 C~ D^-1, D = diag(2^-e_a/2)",
            "blocks": blocks,
        }, f)


class EmptyProblemError(ValueError):
    """Nothing to impose: no constant block and no active grid point.  No
    solver accepts an empty PMP (pmp2sdp asserts, scone refuses the file)."""


class SeedCheckError(ValueError):
    """A seed check's z does not belong to the problem (length, n.z)."""


class _SlackUnavailable(Exception):
    """The solve returned no slack; carries the backend's note verbatim."""


@dataclass
class IterationLog:
    iter: int
    gap_target: float
    num_active_per_sampled_block: list[int]
    tips_added_per_sampled_block: list[int]
    inner_status: str                    # Status value: always "optimal" (a non-optimal solve halts first)
    inner_reason: str                    # the inner solver's own words, verbatim
    inner_iterations: int
    primal_objective: str
    dual_objective: str
    duality_gap: str
    wall_seconds: float                  # the whole outer iteration
    wall_seconds_check: float = 0.0      # of which the grid check
    pruned_per_sampled_block: list[int] = field(default_factory=list)
    readded_per_sampled_block: list[int] = field(default_factory=list)  # tips that had been pruned
    filled_per_sampled_block: list[int] = field(default_factory=list)   # with fill_negative_regions


def solve(
    problem: Problem,
    work_dir: str | Path,
    options: DriverOptions | None = None,
) -> dict:
    """Run the SLICE outer loop.  Returns the solution dict.

    work_dir is created if absent and used for the intermediate PMP, the
    inner solver's own folders, and the final solution.json.
    """
    if options is None:
        options = DriverOptions()
    run_stamp()                     # taken now, written at the end
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    _set_aside_earlier_outputs(work_dir)
    if "intermediate_pmp" in options.write:
        (work_dir / "intermediate").mkdir(exist_ok=True)

    _prepare_numbers(problem, options, work_dir)
    grid = problem.grid if problem.grid is not None else LocalGrid(problem)
    seed, run_seed_thinning = _thinned_seed(problem, options)
    run = _Run(active=_initial_active_sets(problem, options, seed),
               pruning=_Pruning(problem, options),
               grid=grid,
               pmp_writer=PmpWriter(problem, precision=options.precision, grid=grid),
               seed_thinning=run_seed_thinning)

    schedule = list(options.plateaus)
    _seed_checks(problem, options, run, schedule[0])
    i_plateau = 0
    reset_pruning = True
    while i_plateau < len(schedule):
        plateau = schedule[i_plateau]
        if options.verbose and len(schedule) > 1:
            print(
                f"[plateau {i_plateau + 1}/{len(schedule)}] "
                f"gap_target={plateau.duality_gap:g} tol_tip={plateau.tol_tip}",
                flush=True,
            )
        n_iters, certified = _run_plateau(problem, options, work_dir, run, plateau,
                                          reset_pruning)
        if run.halt is not None:
            break
        # A plateau cut short by its max_iterations was only a cheaper start
        # for the same path: the pruning streaks carry on into the next one.
        reset_pruning = certified
        # A non-final plateau certified on its first iteration: its active set
        # already holds at this gap, so go straight to the final plateau.
        if i_plateau < len(schedule) - 1 and certified and n_iters == 1:
            if options.verbose:
                print(
                    f"[early finish] gap_target={plateau.duality_gap:g} converged with "
                    f"no tips on its first iter; jumping to final "
                    f"gap_target={schedule[-1][0]:g}",
                    flush=True,
                )
            i_plateau = len(schedule) - 1
        else:
            i_plateau += 1

    if options.in_run_prune:
        run.pruning.report()
    status = _run_status(run.halt)
    solution = _solution(problem, options, run, status, schedule)
    with open(work_dir / "solution.json", "w") as f:
        json.dump(solution, f, indent=2)
    if "seed" in options.write:
        _write_seed(problem, options, work_dir, run, status)
    _remove_unwritten(options, work_dir)
    return solution


# An earlier run's outputs in a reused work folder:
# the small results are kept one generation back, so a run that then fails
# loses nothing; the large files go.  Its solver files are cleared before each
# solve.  The caller has read any seed or check file from the folder already
# (the CLI reads them before solve(); the library takes them in memory).
EARLIER_KEPT = ("solution.json", "binding_points.json", "block_scaling.json")
EARLIER_REMOVED = ("pmp.json", "intermediate")


def _set_aside_earlier_outputs(work_dir: Path) -> None:
    kept = [n for n in EARLIER_KEPT if (work_dir / n).exists()]
    removed = [n for n in EARLIER_REMOVED if (work_dir / n).exists()]
    if kept:
        previous = work_dir / "previous"
        if previous.exists():
            shutil.rmtree(previous)
        previous.mkdir()
        for name in kept:
            (work_dir / name).rename(previous / name)
    for name in removed:
        path = work_dir / name
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    if kept or removed:
        print(f"[work-dir] an earlier run's outputs: "
              + (f"moved {', '.join(kept)} to {work_dir / 'previous'}" if kept else "")
              + ("; " if kept and removed else "")
              + (f"removed {', '.join(removed)}" if removed else ""), flush=True)


def _remove_unwritten(options: DriverOptions, work_dir: Path) -> None:
    """Remove what the run needed but options.write does not keep."""
    paths = []
    if "pmp" not in options.write:
        paths.append(work_dir / "pmp.json")
    if "solver" not in options.write:
        paths += options.solver.output_paths(work_dir)
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


@dataclass
class _Run:
    """The state the outer loop carries from one iteration to the next."""
    active: list[set[int]]               # per sampled block, the imposed grid indices
    pruning: "_Pruning"
    history: list[IterationLog] = field(default_factory=list)
    outer_iter: int = 0
    halt: Optional[dict] = None          # set when the run stops before certifying
    z: list = field(default_factory=list)       # z of the last good solve, exact balls
    # The last solve that ended optimal (its z, y go to solution.json, its
    # slack to the seed) and the active sets it was given.
    last_good: Optional[InnerResult] = None
    last_good_active: list = field(default_factory=list)
    grid: object = None                  # grid.py: where the sampled numbers live
    pmp_writer: Optional[PmpWriter] = None
    seed_thinning: Optional[dict] = None  # solution.json's record, when seed_thin is on
    seed_checks: list = field(default_factory=list)   # solution.json's records


def _prepare_numbers(problem: Problem, options: DriverOptions, work_dir: Path) -> None:
    """Set the working precision and have every number of the problem in
    memory at it (the grid check would otherwise re-parse strings each pass);
    report the block rescaling and write block_scaling.json.  A problem whose
    numbers are already converted (a parallel load, or materialize) must have
    been converted at the run's precision and rescaling."""
    arbnum.set_precision(options.precision)
    if problem.converted_at is not None:
        if (problem.converted_at, problem.rescaled) != (options.precision, options.block_rescale):
            raise ValueError(
                f"the problem's numbers were converted at {problem.converted_at} bits with "
                f"rescale={problem.rescaled}, the run asks for {options.precision} bits "
                f"with block_rescale={options.block_rescale}: load (or materialize) it "
                f"with the run's precision and rescaling")
    else:
        t_materialize = time.time()
        problem.materialize(options.precision, rescale=options.block_rescale)
        if options.verbose:
            print(f"[setup] materialized the numbers"
                  f"{' and rescaled the blocks' if options.block_rescale else ''} in "
                  f"{time.time() - t_materialize:.1f}s", flush=True)
    if options.block_rescale:
        _report_block_rescale(problem, work_dir, options.verbose, "scaling" in options.write)


def thin_runs(indices, every: int) -> list[int]:
    """In each run of consecutive indices keep every `every`-th point, from the
    first, and the run's last point."""
    keep: set[int] = set()
    run: list[int] = []
    for k in sorted(set(indices)) + [None]:
        if run and (k is None or k != run[-1] + 1):
            keep.update(run[::every])
            keep.add(run[-1])
            run = []
        if k is not None:
            run.append(k)
    return sorted(keep)


def _thinned_seed(problem: Problem, options: DriverOptions) -> tuple[Optional[dict], Optional[dict]]:
    """The seed as the run uses it, and the thinning record (None when off).
    Only the seed's sets are thinned, not the fallback's block defaults."""
    seed = options.initial_active_override
    if seed is None or options.seed_thin <= 1:
        return seed, None
    labels = {blk.label for blk in problem.sampled_blocks}
    thinned = {label: thin_runs(idxs, options.seed_thin) for label, idxs in seed.items()}
    read = sum(len(set(v)) for label, v in seed.items() if label in labels)
    kept = sum(len(v) for label, v in thinned.items() if label in labels)
    print(f"[active-set seed] thinned every {options.seed_thin}: {kept} of {read} points kept",
          flush=True)
    return thinned, {"every": options.seed_thin, "points_read": read, "points_kept": kept}


def _initial_active_sets(problem: Problem, options: DriverOptions,
                         seed: Optional[dict]) -> list[set[int]]:
    """Each sampled block's starting active set: the seed's final_active for a
    block whose label is in the seed; otherwise the block file's initial_active,
    nothing when a seed is given with seed_fallback "empty", or another block's
    seed points with "transfer" (_transfer_sources).  `seed` is the seed after
    thinning, so a transferred block takes its source's thinned points."""
    has_override = seed is not None
    override = seed or {}
    fallback = options.seed_fallback
    sources = _transfer_sources(problem, options, override) if fallback == "transfer" else {}
    active: list[set[int]] = []
    seed_log: list[str] = []
    for blk in problem.sampled_blocks:
        if blk.label in sources:
            idxs = override[sources[blk.label]]
            active.append(set(idxs))
            seed_log.append(f"{blk.label}: transfer({len(set(idxs))} from {sources[blk.label]})")
        elif blk.label in override:
            seed_idxs = override[blk.label]
            if seed_idxs and max(seed_idxs) >= blk.n_grid:
                raise ValueError(
                    f"active-set seed for block {blk.label!r} has index "
                    f"{max(seed_idxs)} >= block's n_grid={blk.n_grid}; "
                    f"grid mismatch — seed was produced for a different grid."
                )
            active.append(set(seed_idxs))
            seed_log.append(f"{blk.label}: seed({len(seed_idxs)})")
        elif has_override and fallback in ("empty", "transfer"):
            active.append(set())
            seed_log.append(f"{blk.label}: empty (unmatched in seed)")
        else:
            if blk.initial_active is None:
                raise ValueError(
                    f"sampled block {blk.label!r} has no initial active set: "
                    f"the block file omits 'initial_active' and problem.json has no "
                    f"'initial_active_override'. Supply --initial-active-from with a "
                    f"seed covering this label (unmatched blocks use --seed-fallback), "
                    f"or add either key to the inputs."
                )
            active.append(set(blk.initial_active))
            seed_log.append(f"{blk.label}: default({len(blk.initial_active)})")
    extra_seed_labels = set(override.keys()) - {blk.label for blk in problem.sampled_blocks}
    if extra_seed_labels:
        print(
            f"[active-set seed] WARNING: seed has labels not present in problem: "
            f"{sorted(extra_seed_labels)} (ignored)",
            flush=True,
        )
    if options.verbose and override:
        print("[active-set seed] per-block initial set:", flush=True)
        for line in seed_log:
            print(f"  {line}", flush=True)
    return active


def _transfer_sources(problem: Problem, options: DriverOptions, seed: dict) -> dict:
    """target label -> source label, for each block not in the seed that
    options.transfer_map gives a source.  Refuses a target that is not a block
    of the problem or is in the seed (a typo, or a block the seed covers), a
    source that is not in both the seed and the problem, and a source whose
    grid differs from its target's (the points are copied as indices)."""
    blocks = {blk.label: blk for blk in problem.sampled_blocks}
    targets = {k: v for k, v in options.transfer_map.items() if k != "*"}
    for target in targets:
        if target not in blocks:
            raise ValueError(f"transfer: {target!r} is not a sampled block of the problem")
        if target in seed:
            raise ValueError(f"transfer: {target!r} is in the seed; transfer fills only "
                             f"blocks the seed does not cover")
    default = options.transfer_map.get("*")
    sources = {label: targets.get(label, default) for label in blocks
               if label not in seed and targets.get(label, default) is not None}
    for target, source in sources.items():
        if source not in seed or source not in blocks:
            raise ValueError(f"transfer: the source {source!r} (for {target!r}) must be a block "
                             f"of both the seed and the problem")
        if blocks[source].grid_x != blocks[target].grid_x:
            raise ValueError(f"transfer: {source!r} and {target!r} have different grids; the "
                             f"points are copied as grid indices, so the grids must be equal")
    if options.verbose or sources:
        print(f"[active-set seed] transfer: {len(sources)} block(s) take another block's seed "
              f"points", flush=True)
    return sources


def _seed_check_z(problem: Problem, check: SeedCheck, precision: int) -> list:
    """The z of a seed check, exact at `precision`: parsed from the strings
    (never through a double), or 2 z_B - z_A rounded to it.  Refuses a z of the
    wrong length or off the normalization (n.z = 1): a file of another problem."""
    zs = [check.z] if check.kind == "at" else list(check.z)
    parsed = []
    for z in zs:
        if len(z) != problem.n_y:
            raise SeedCheckError(f"seed check {check.kind} {list(check.sources)}: z has "
                             f"{len(z)} entries, the problem {problem.n_y}")
        parsed.append(parse_z(z, precision))
    if check.kind == "at":
        z = parsed[0]
    else:
        z_a, z_b = parsed
        z = [arbnum.mid(2 * b - a) for a, b in zip(z_a, z_b)]
    n_dot_z = sum((arbnum.parse(n) * zi for n, zi in zip(problem.normalization, z)),
                  arbnum.parse("0"))
    if abs(arbnum.mid(n_dot_z) - 1) > arbnum.parse(_NORMALIZATION_TOL):
        raise SeedCheckError(f"seed check {check.kind} {list(check.sources)}: n.z = "
                         f"{arbnum.text(n_dot_z, 6)}, not 1: z of another problem?")
    return z


# A guard against a z from another problem, not a precision test: a solver's z
# meets n.z = 1 to far more digits.
_NORMALIZATION_TOL = "1e-20"


def _seed_checks(problem: Problem, options: DriverOptions, run: _Run,
                 plateau: Plateau) -> None:
    """Before the first solve: check the grid at each seed check's z, at the
    first plateau's tol_tip, and add the tips (never filled) to the active sets."""
    if not options.seed_checks or not problem.sampled_blocks:
        return
    tol = arbnum.parse(plateau.tol_tip)
    for check in sorted(options.seed_checks, key=lambda c: c.kind == "extrapolate"):
        t0 = time.time()
        z = _seed_check_z(problem, check, options.precision)
        results = run.grid.check(z, run.active, tol, options.k_add_per_block,
                                 options.block_rescale)
        added = []
        for j, result in enumerate(results):
            run.active[j].update(result.tips)
            added.append(len(result.tips))
        wall = time.time() - t0
        run.seed_checks.append({"kind": check.kind, "sources": [str(s) for s in check.sources],
                                "tips_added_per_sampled_block": added,
                                "wall_seconds": wall})
        print(f"[seed check] {check.kind} {' '.join(str(s) for s in check.sources)}: "
              f"tips_added={added}  ({wall:.1f}s)", flush=True)


class _Pruning:
    """In-run pruning: an active point whose slack stays inert (its smallest
    relative eigenvalue above prune_tol) for prune_patience consecutive outer
    iterations of a plateau is dropped.  A dropped point that the tip search
    adds back is protected from then on, so no point can cycle.  Never prunes
    on the iteration that certifies the grid, so the final active set is
    checked as without pruning."""

    def __init__(self, problem: Problem, options: DriverOptions):
        n = len(problem.sampled_blocks)
        self.problem = problem
        self.options = options
        self.tol = arbnum.parse(options.prune_tol)
        self.inert_streak: list[dict] = [dict() for _ in range(n)]  # index -> streak
        self.protected: list[set] = [set() for _ in range(n)]
        self.pruned_ever: list[set] = [set() for _ in range(n)]
        self.warned = False

    def new_plateau(self) -> None:
        """Streaks count within a plateau: y and the slack change regime when the
        gap tightens.  Protection persists across plateaus."""
        for d in self.inert_streak:
            d.clear()

    def observe(self, active: list[set[int]], inner_res: InnerResult) -> bool:
        """Update the streaks from the slack of the solve just made, indexed by
        the active sets that solve was given (so: before the tip search changes
        them).  False, with one warning per run, when the slack is missing or
        cannot be read: pruning then skips this iteration; the run goes on."""
        try:
            if inner_res.slack is None:
                raise _SlackUnavailable(inner_res.slack_note or "no slack")
            slacks = active_slack_min_eigs(
                len(self.problem.constant_blocks),
                self.problem.sampled_blocks, active, inner_res.slack)
            for j in range(len(self.problem.sampled_blocks)):
                for k in active[j]:
                    if slacks[j][k] > self.tol:
                        self.inert_streak[j][k] = self.inert_streak[j].get(k, 0) + 1
                    else:
                        self.inert_streak[j].pop(k, None)
            return True
        except Exception as e:
            if not self.warned:
                why = (str(e) if isinstance(e, _SlackUnavailable)
                       else f"{type(e).__name__}: {e}")
                print(f"[in-run-prune] WARNING: cannot classify "
                      f"the slack ({why}); skipping "
                      f"pruning (solve unaffected; further such warnings "
                      f"suppressed).", flush=True)
                self.warned = True
            return False

    def protect_readded(self, j: int, tips: Sequence[int]) -> int:
        """Protect the tips of block j that were pruned before; their count."""
        n = 0
        for k in tips:
            if k in self.pruned_ever[j]:
                self.protected[j].add(k)
                n += 1
        return n

    def prune(self, active: list[set[int]]) -> list[int]:
        """Drop the points inert for prune_patience iterations (fresh tips have
        no streak; protected points stay).  Per block, how many were dropped."""
        pruned = [0] * len(active)
        for j in range(len(active)):
            drop = [
                k for k, c in self.inert_streak[j].items()
                if c >= self.options.prune_patience
                and k in active[j]
                and k not in self.protected[j]
            ]
            for k in drop:
                active[j].discard(k)
                self.inert_streak[j].pop(k, None)
                self.pruned_ever[j].add(k)
            pruned[j] = len(drop)
        return pruned

    def report(self) -> None:
        n_pruned_ever = sum(len(p) for p in self.pruned_ever)
        n_readded = sum(len(p) for p in self.protected)
        thrash_pct = 100 * n_readded / max(n_pruned_ever, 1)
        print(f"[in-run-prune] pruned {n_pruned_ever} distinct points; "
              f"{n_readded} were later re-added then protected "
              f"(thrash {n_readded}/{n_pruned_ever} = {thrash_pct:.1f}%); "
              f"net removed {n_pruned_ever - n_readded}.  Low thrash => the "
              f"prune_tol/prune_patience threshold was well chosen.", flush=True)


def _run_plateau(problem: Problem, options: DriverOptions, work_dir: Path,
                 run: _Run, plateau: Plateau, reset_pruning: bool = True) -> tuple[int, bool]:
    """Outer iterations at one plateau until one adds no tip (the grid is
    certified at this gap), the plateau's max_iterations is reached, or the run
    halts.  Returns how many were made and whether the last one certified."""
    if options.in_run_prune and reset_pruning:
        run.pruning.new_plateau()
    n_iters = 0
    while True:
        if run.outer_iter >= options.max_outer_iterations:
            run.halt = _halt_at_limit(run, options, plateau.duality_gap)
            return n_iters, False
        certified = _outer_iteration(problem, options, work_dir, run, plateau)
        if run.halt is not None:
            return n_iters, False
        run.outer_iter += 1
        n_iters += 1
        if certified:
            return n_iters, True
        if plateau.max_iterations is not None and n_iters >= plateau.max_iterations:
            return n_iters, False


def _outer_iteration(problem: Problem, options: DriverOptions, work_dir: Path,
                     run: _Run, plateau: Plateau) -> bool:
    """One outer iteration: emit the PMP of the active sets, solve it, check
    every inactive grid point against its z, add the tips, prune.  True when no
    tip was added (the grid is certified).  Sets run.halt instead when the
    solve did not end optimal."""
    solver = options.solver
    gap_target = plateau.duality_gap
    t0 = time.time()

    if not problem.constant_blocks and not any(run.active):
        raise EmptyProblemError(
            f"outer iteration {run.outer_iter}: nothing to impose (no constant "
            f"block and no active grid point)"
            + (": the seed leaves every sampled block empty; use "
               "--seed-fallback defaults, or a seed with points"
               if run.outer_iter == 0 and options.initial_active_override is not None
               else ""))

    pmp_path = work_dir / "pmp.json"
    run.pmp_writer.write(run.active, pmp_path)
    if "intermediate_pmp" in options.write:
        shutil.copy(pmp_path, work_dir / "intermediate" / f"pmp.iter_{run.outer_iter}.json")

    if options.verbose:
        print(f"[iter {run.outer_iter:3d}] gap_target={gap_target:g} -- running {solver.name} --", flush=True)
    # Only the newest slack is ever used, so the previous one is released
    # before solving: peak memory holds one slack.
    if run.last_good is not None:
        run.last_good.slack = None
    solved_active = [frozenset(a) for a in run.active]
    inner_res = solver.solve(
        pmp_path, work_dir,
        gap=gap_target,
        precision=options.precision,
        max_iterations=options.max_iterations_inner,
        procs=options.procs,
        want_slack=options.in_run_prune or "seed" in options.write,
        verbose=options.verbose,
    )
    if inner_res.status is not Status.OPTIMAL:
        # Its z is no optimum: nothing can be built on it.  last_good stays the
        # previous solve, which solution.json reports.
        run.halt = _halt_from_inner(inner_res, run.outer_iter, gap_target, solver.name)
        return False
    run.last_good = inner_res
    run.last_good_active = solved_active
    run.z = parse_z(inner_res.z, options.precision)

    # The slack is indexed by the active sets just solved: read it before the
    # tip search changes them.
    can_prune = options.in_run_prune and run.pruning.observe(run.active, inner_res)

    tips_added, filled, readded, wall_check = _add_tips(problem, options, run, plateau)
    certified = sum(tips_added) == 0

    # Never on the certifying iteration, so the final active set is the one
    # the grid was checked against.
    pruned = [0] * len(problem.sampled_blocks)
    if can_prune and not certified:
        pruned = run.pruning.prune(run.active)

    wall = time.time() - t0
    log = IterationLog(
        iter=run.outer_iter,
        gap_target=gap_target,
        num_active_per_sampled_block=[len(a) for a in run.active],
        tips_added_per_sampled_block=tips_added,
        inner_status=inner_res.status.value,
        inner_reason=inner_res.reason,
        inner_iterations=inner_res.iterations,
        primal_objective=inner_res.primal_objective,
        dual_objective=inner_res.dual_objective,
        duality_gap=inner_res.duality_gap,
        wall_seconds=wall,
        wall_seconds_check=wall_check,
        pruned_per_sampled_block=pruned,
        readded_per_sampled_block=readded,
        filled_per_sampled_block=filled,
    )
    run.history.append(log)
    pruned_str = (f"  pruned={pruned}  readded={readded}"
                  if options.in_run_prune else "")
    filled_str = f"  filled={filled}" if options.fill_negative_regions else ""
    print(
        f"[iter {run.outer_iter:3d}] gap_target={gap_target:g}  "
        f"active={log.num_active_per_sampled_block}  "
        f"tips_added={tips_added}{filled_str}{pruned_str}  "
        f"inner_iters={log.inner_iterations}  "
        f"dualObj={(inner_res.dual_objective or '?')[:30]}  "
        f"wall={wall:.1f}s (check={wall_check:.2f}s)",
        flush=True,
    )
    return certified


def _add_tips(problem: Problem, options: DriverOptions, run: _Run,
              plateau: Plateau) -> tuple[list[int], list[int], list[int], float]:
    """Check every inactive grid point of every sampled block against run.z
    and add each block's tips (the most negative point of each violated run,
    at most k_add_per_block) to its active set, and from the second check on,
    with fill_negative_regions, the rest of each such run that is narrow enough
    (the first check after a seed meets wide, passing runs).  Per block:
    tips added, points filled, how many of both had been pruned before; and the
    time the check took."""
    tol = arbnum.parse(plateau.tol_tip)
    fill_width = options.fill_negative_regions if run.outer_iter >= 1 else 0
    tips_added = [0] * len(problem.sampled_blocks)
    filled = [0] * len(problem.sampled_blocks)
    readded = [0] * len(problem.sampled_blocks)
    t_check = time.time()
    if options.verbose:
        print(f"[iter {run.outer_iter:3d}] check positivity:", flush=True)
    results = run.grid.check(run.z, run.active, tol,
                             options.k_add_per_block,
                             options.block_rescale,   # absolute tolerance if rescaled
                             fill_width)
    for j, (blk, result) in enumerate(zip(problem.sampled_blocks, results)):
        if options.verbose:
            tips_str = " ".join(
                f"({k},{_fmt(lam_v)})" for k, lam_v in result.tips_with_lam
            ) or "-"
            print(
                f"  {blk.label:20s} n_active={len(run.active[j]):4d}  "
                f"inactive={result.n_inactive:4d}  "
                f"chol_pass={result.n_cholesky_pass}/{result.n_inactive}  "
                f"scale={_fmt(result.scale_max)}  "
                f"worst λ_min={_fmt(result.worst_lam)} @ k={result.worst_k}  "
                f"runs={result.n_runs}  tips_added=[{tips_str}]"
                + (f"  filled={len(result.filled)}" if fill_width else ""),
                flush=True,
            )
        if result.tips:
            new = result.tips + result.filled
            if options.in_run_prune:
                readded[j] = run.pruning.protect_readded(j, new)
            run.active[j].update(new)
            tips_added[j] = len(result.tips)
            filled[j] = len(result.filled)
    return tips_added, filled, readded, time.time() - t_check


def _halt_from_inner(inner_res: InnerResult, outer_iter: int, gap_target: float,
                     solver_name: str) -> dict:
    """The halt record of a solve that did not end optimal, and its message."""
    halt = {
        "cause": "inner_solve",
        "outer_iter": outer_iter,
        "gap_target": gap_target,
        "inner_status": inner_res.status.value,
        "inner_reason": inner_res.reason,
        "inner_iterations": inner_res.iterations,
        "primal_objective": inner_res.primal_objective,
        "dual_objective": inner_res.dual_objective,
    }
    if inner_res.status is Status.INFEASIBLE:
        # Every imposed point is a point of the full problem, so the full
        # problem is infeasible: a result, not a failure.
        print(
            f"[INFEASIBLE] iter {outer_iter}: {solver_name} proved the "
            f"imposed problem infeasible ({inner_res.reason!r}), so the "
            f"full problem is infeasible.  Details under 'halt' in "
            f"solution.json.",
            flush=True,
        )
    else:
        last_good_msg = (f"keeping the last good iterate (iter {outer_iter - 1})"
                         if outer_iter > 0
                         else "no good iterate exists (first solve)")
        print(
            f"[HALT] iter {outer_iter}: {solver_name} ended "
            f"{inner_res.status.value} ({inner_res.reason!r}) — "
            f"NOT a converged optimum; stopping the outer loop, "
            f"{last_good_msg}.  Details under 'halt' in solution.json.",
            flush=True,
        )
    return halt


def _halt_at_limit(run: _Run, options: DriverOptions, gap_target: float) -> dict:
    """The halt record when max_outer_iterations is reached: the inner fields
    describe the last solve, which was optimal."""
    last = run.last_good
    print(
        f"[HALT] iter {run.outer_iter}: reached max_outer_iterations="
        f"{options.max_outer_iterations} before the grid was certified; "
        f"keeping the last good iterate (iter {run.outer_iter - 1}).  "
        f"Details under 'halt' in solution.json.",
        flush=True,
    )
    return {
        "cause": "max_outer_iterations",
        "outer_iter": run.outer_iter,
        "gap_target": gap_target,
        "inner_status": Status.OPTIMAL.value,
        "inner_reason": last.reason,
        "inner_iterations": last.iterations,
        "primal_objective": last.primal_objective,
        "dual_objective": last.dual_objective,
    }


def _run_status(halt: Optional[dict]) -> str:
    """optimal: the final plateau certified the grid.  infeasible: a solve
    proved the imposed problem, hence the full one, infeasible.  halted:
    anything else that stopped the run."""
    if halt is None:
        return "optimal"
    if halt["inner_status"] == Status.INFEASIBLE.value:
        return "infeasible"
    return "halted"


def _solution(problem: Problem, options: DriverOptions, run: _Run, status: str,
              schedule: list[Plateau]) -> dict:
    """The content of solution.json (schema.json, "solution")."""
    solver = options.solver
    # Residuals need a z, and mean nothing for an infeasible problem.
    constant_residuals = []
    sampled = []
    if run.z and status != "infeasible":
        constant_residuals = [
            {
                "label": blk.label,
                "min_eigenvalue_F": arbnum.text(constant_block_residual(blk, run.z)),
            }
            for blk in problem.constant_blocks
        ]
        residuals = run.grid.residuals(run.z, run.active)
        for j, (blk, (worst, worst_k)) in enumerate(zip(problem.sampled_blocks, residuals)):
            sampled.append({
                "label": blk.label,
                "final_active": sorted(run.active[j]),
                "worst_inactive_min_eigenvalue_F": arbnum.text(worst),
                "worst_inactive_k": worst_k,
            })

    if status == "infeasible" or run.last_good is None:
        optimal = None if status == "infeasible" else ""
        z_out, y_out = [], []
    else:
        # When halted: the last good iterate's objective, not a bound.
        last = run.last_good
        optimal, z_out, y_out = last.dual_objective, last.z, last.y
    solution = {
        "status": status,
        "optimal": optimal,
        "z": z_out,
        "y": y_out,
        "constant_residuals": constant_residuals,
        "sampled_blocks": sampled,
        "history": [_history_entry(log, options) for log in run.history],
        "options": {
            "precision": str(options.precision),
            "plateaus": [{"duality_gap": str(pl.duality_gap), "tol_tip": pl.tol_tip,
                          **({"max_iterations": str(pl.max_iterations)}
                             if pl.max_iterations is not None else {})}
                         for pl in schedule],
            "block_rescale": str(options.block_rescale),
            "k_add_per_block": str(options.k_add_per_block),
            "max_outer_iterations": str(options.max_outer_iterations),
            "max_iterations_inner": str(options.max_iterations_inner),
            "in_run_prune": str(options.in_run_prune),
            "prune_patience": str(options.prune_patience),
            "prune_tol": options.prune_tol,
            "write": list(options.write),
            "binding_tol": options.binding_tol,
            "seed_fallback": options.seed_fallback,
            **({"transfer_map": dict(options.transfer_map)}
               if options.seed_fallback == "transfer" else {}),
            "initial_active_from": options.initial_active_from,
            "procs": str(options.procs),
            **({"fill_negative_regions": str(options.fill_negative_regions)}
               if options.fill_negative_regions else {}),
            **({"seed_thin": str(options.seed_thin)}
               if options.seed_thin > 1 and options.initial_active_override is not None else {}),
        },
        "inner_solver": {
            "name": solver.name,
            "version": solver.version(),
            "options": solver.options_record(),
        },
        "sliceloop": run_stamp(),
    }
    if run.seed_thinning is not None:
        solution["seed_thinning"] = run.seed_thinning
    if run.seed_checks:
        solution["seed_checks"] = run.seed_checks
    if run.halt is not None:
        solution["halt"] = run.halt
    return solution


def _history_entry(log: IterationLog, options: DriverOptions) -> dict:
    """One history entry of solution.json; filled_per_sampled_block only when
    fill_negative_regions is on."""
    entry = dict(log.__dict__)
    if not options.fill_negative_regions:
        del entry["filled_per_sampled_block"]
    return entry


def _write_seed(problem: Problem, options: DriverOptions, work_dir: Path,
                run: _Run, status: str) -> None:
    """binding_points.json: the active points that bind at the last solve
    (smallest relative eigenvalue of their slack at most binding_tol), for
    --initial-active-from.  Best effort: solution.json is already written, so
    a failure here only warns."""
    if run.halt is not None:
        why = ("max_outer_iterations reached" if run.halt["cause"] == "max_outer_iterations"
               else repr(run.halt["inner_reason"]))
        print(f"[seed] skipping binding_points.json: run {status} ({why}) at iter "
              f"{run.halt['outer_iter']}", flush=True)
        return
    last = run.last_good
    try:
        if last is None or last.slack is None:
            note = last.slack_note if last is not None else "no solve"
            print(f"[seed] WARNING: no slack from the last solve "
                  f"({note}) — skipping binding_points.json", flush=True)
        elif [set(a) for a in run.last_good_active] != [set(a) for a in run.active]:
            # The certifying iteration adds and prunes nothing, so this guards
            # the pairing of slack and active sets only.
            print("[seed] WARNING: the final active set differs from the one "
                  "the last solve was given — skipping binding_points.json",
                  flush=True)
        else:
            binding = binding_active_sets(
                len(problem.constant_blocks), problem.sampled_blocks,
                [set(a) for a in run.last_good_active], last.slack,
                arbnum.parse(options.binding_tol))
            seed = {
                "sampled_blocks": [
                    {"label": blk.label, "final_active": b}
                    for blk, b in zip(problem.sampled_blocks, binding)
                ],
                "binding_tol": options.binding_tol,
                "source": "binding active points: rel-min-eig(slack) <= binding_tol",
            }
            with open(work_dir / "binding_points.json", "w") as f:
                json.dump(seed, f, indent=2)
            n_act = sum(len(a) for a in run.active)
            n_bind = sum(len(b) for b in binding)
            print(f"[seed] wrote {work_dir / 'binding_points.json'}: kept {n_bind}/{n_act} "
                  f"binding (tol={options.binding_tol}, pruned {n_act - n_bind}, "
                  f"{100 * (n_act - n_bind) / max(n_act, 1):.1f}%)", flush=True)
    except Exception as e:
        print(f"[seed] WARNING: failed to write binding_points.json ({type(e).__name__}: "
              f"{e}); solve is unaffected (solution.json already written)",
              flush=True)
