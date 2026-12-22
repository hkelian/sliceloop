"""The driver alone: the toy run replayed from recorded inner solves (no sdpb
needed), and the failure paths made by editing the recording."""
from __future__ import annotations

import copy
import dataclasses
import json
from decimal import Decimal

import pytest

from compare import assert_json_matches, sha256
from conftest import REFERENCE
from replay import ReplaySolver, load_recording, run_cli, skip_program_checks
from test_toy import ARGS, OUTPUTS, _make

from sliceloop.inner import InnerSolverError
from sliceloop.inner_sdpb import SdpbSolver
from sliceloop.sdpb_runner import SDPBError

RECORDS, SOLVER = load_recording(REFERENCE / "toy" / "inner_replay.json")


def _not_converged(rec, reason="maxIterations exceeded"):
    rec = copy.deepcopy(rec)
    rec.update(status="not_converged", reason=reason, z=[], y=[], slack=None)
    return rec


def _run(tmp_path, records, monkeypatch, *extra):
    solver = ReplaySolver(records, SOLVER["name"], SOLVER["options"])
    work = tmp_path / "work"
    code = run_cli([_make(tmp_path), "-w", work, *ARGS, *extra], solver, monkeypatch)
    return code, work, solver


def _solution(work):
    return json.loads((work / "solution.json").read_text())


def test_replay_matches_reference(tmp_path, monkeypatch):
    code, work, solver = _run(tmp_path, RECORDS, monkeypatch)
    assert code == 0
    assert solver.calls == len(RECORDS)
    for name in OUTPUTS:
        assert_json_matches(REFERENCE / "toy" / name, work / name)
    assert sha256(work / "pmp.json") == (REFERENCE / "toy" / "pmp.sha256").read_text().strip()


def test_halt_on_first_solve(tmp_path, monkeypatch, capsys):
    code, work, _ = _run(tmp_path, [_not_converged(RECORDS[0])], monkeypatch)
    sol = _solution(work)
    assert code == 4 and sol["status"] == "halted"
    assert sol["halt"]["outer_iter"] == 0
    assert sol["halt"]["inner_status"] == "not_converged"
    assert sol["halt"]["inner_reason"] == "maxIterations exceeded"
    assert sol["optimal"] == "" and sol["z"] == [] and sol["y"] == []
    assert sol["history"] == [] and sol["sampled_blocks"] == []
    assert not (work / "binding_points.json").exists()
    assert "HALTED" in capsys.readouterr().out


def test_halt_keeps_last_good_iterate(tmp_path, monkeypatch):
    records = [RECORDS[0], _not_converged(RECORDS[1], "dual step too small")]
    code, work, solver = _run(tmp_path, records, monkeypatch)
    sol = _solution(work)
    assert code == 4 and solver.calls == 2 and sol["status"] == "halted"
    assert sol["halt"]["outer_iter"] == 1
    assert sol["halt"]["inner_reason"] == "dual step too small"
    assert sol["optimal"] == RECORDS[0]["dual_objective"]
    assert sol["z"] == RECORDS[0]["z"] and sol["y"] == RECORDS[0]["y"]
    assert len(sol["history"]) == 1
    assert not (work / "binding_points.json").exists()


def test_infeasible_is_a_result(tmp_path, monkeypatch, capsys):
    infeasible = _not_converged(RECORDS[1], "primal infeasible")
    infeasible["status"] = "infeasible"
    code, work, solver = _run(tmp_path, [RECORDS[0], infeasible], monkeypatch)
    sol = _solution(work)
    assert code == 3 and solver.calls == 2
    assert sol["status"] == "infeasible" and sol["optimal"] is None
    assert sol["z"] == [] and sol["constant_residuals"] == [] and sol["sampled_blocks"] == []
    assert sol["halt"]["inner_status"] == "infeasible" and sol["halt"]["outer_iter"] == 1
    assert not (work / "binding_points.json").exists()
    assert "INFEASIBLE" in capsys.readouterr().out


def test_missing_slack_warns_once_and_completes(tmp_path, monkeypatch, capsys):
    records = copy.deepcopy(RECORDS)
    for rec in records:
        rec.update(slack=None, slack_note="ValueError: test: no slack")
    code, work, solver = _run(tmp_path, records, monkeypatch)
    out = capsys.readouterr().out
    assert code == 0 and solver.calls == len(RECORDS)
    assert out.count("[in-run-prune] WARNING") == 1
    assert "ValueError: test: no slack" in out
    assert _solution(work)["optimal"] == RECORDS[-1]["dual_objective"]
    assert "halt" not in _solution(work)
    assert not (work / "binding_points.json").exists()


def test_malformed_slack_warns_once_and_completes(tmp_path, monkeypatch, capsys):
    records = copy.deepcopy(RECORDS)
    for rec in records:
        rec["slack"] = rec["slack"][:-1]          # one block short
    code, work, _ = _run(tmp_path, records, monkeypatch)
    out = capsys.readouterr().out
    assert code == 0
    assert out.count("[in-run-prune] WARNING") == 1
    assert "[seed] WARNING: failed to write binding_points.json" in out
    assert _solution(work)["optimal"] == RECORDS[-1]["dual_objective"]
    assert not (work / "binding_points.json").exists()


def test_solver_error_propagates(tmp_path, monkeypatch):
    class Crashing(ReplaySolver):
        def solve(self, *a, **kw):
            raise SDPBError("sdpb failed (exit 134)")

    with pytest.raises(InnerSolverError, match="exit 134"):
        run_cli([_make(tmp_path), "-w", tmp_path / "work", *ARGS],
                Crashing([]), monkeypatch)


def test_sdpb_backend_failure_is_an_sdpb_error(tmp_path):
    pmp = tmp_path / "pmp.json"
    pmp.write_text("{}")
    with pytest.raises(SDPBError) as e:
        SdpbSolver(pmp2sdp_bin="false").solve(
            pmp, tmp_path, gap=1e-30, precision=256, max_iterations=10, procs=1,
            want_slack=True, verbose=False)
    assert isinstance(e.value, InnerSolverError)


def test_help_lists_current_names_only(capsys):
    from sliceloop.cli import main
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for flag in ("--duality-gap", "--procs", "--solver", "--solver-bin", "--solver-extra",
                 "--no-parallel-load", "--tol-tip", "FAR NEAR"):
        assert flag in out


def test_only_full_names(tmp_path):
    from sliceloop.cli import main
    with pytest.raises(SystemExit):
        main([str(tmp_path), "-w", str(tmp_path / "w"), "--k-add", "3"])


def test_sdpb_flags_refused_with_another_solver(tmp_path, monkeypatch):
    import sliceloop.cli as cli
    monkeypatch.setattr(cli, "SOLVERS", ("sdpb", "other"))
    with pytest.raises(SystemExit, match="--pmp2sdp-bin"):
        cli.main([str(tmp_path), "-w", str(tmp_path / "w"),
                  "--solver", "other", "--pmp2sdp-bin", "x"])


def test_plateaus_accept_pairs():
    from sliceloop import DriverOptions, Plateau
    o = DriverOptions(plateaus=[(1e-10, "1e-20"), (1e-30, "1e-30")])
    assert o.plateaus == (Plateau(1e-10, "1e-20"), Plateau(1e-30, "1e-30"))
    with pytest.raises(ValueError, match="strictly decreasing"):
        DriverOptions(plateaus=[(1e-30, "1e-30"), (1e-10, "1e-20")])


def test_plateaus_take_a_cap_except_the_last():
    from sliceloop import DriverOptions, Plateau
    o = DriverOptions(plateaus=[(1e-8, "1e-16", 2), (1e-30, "1e-30")])
    assert o.plateaus[0] == Plateau(1e-8, "1e-16", 2) and o.plateaus[1].max_iterations is None
    with pytest.raises(ValueError, match="final plateau"):
        DriverOptions(plateaus=[(1e-8, "1e-16"), (1e-30, "1e-30", 2)])
    with pytest.raises(ValueError, match="positive integer"):
        DriverOptions(plateaus=[(1e-8, "1e-16", 0), (1e-30, "1e-30")])


def test_a_capped_plateau_keeps_the_path(tmp_path, monkeypatch):
    """A first plateau capped at one outer iteration: that solve at the loose
    gap, the rest at the final one, the same path and results as one plateau
    (the replayed solves do not depend on the gap); the cap is recorded."""
    import sliceloop.cli as cli
    real_solve = cli.solve
    monkeypatch.setattr(cli, "solve", lambda problem, work_dir, options: real_solve(
        problem, work_dir, dataclasses.replace(
            options, plateaus=[(1e-8, "1e-30", 1), options.plateaus[0]])))
    code, work, solver = _run(tmp_path, RECORDS, monkeypatch)
    assert code == 0
    assert solver.gaps == [1e-8, 1e-30, 1e-30]
    sol = _solution(work)
    assert sol["options"]["plateaus"] == [
        {"duality_gap": "1e-08", "tol_tip": "1e-30", "max_iterations": "1"},
        {"duality_gap": "1e-30", "tol_tip": "1e-30"}]
    ref = json.loads((REFERENCE / "toy" / "solution.json").read_text())
    for key in ("status", "optimal", "z", "y", "sampled_blocks"):
        assert sol[key] == ref[key]


def test_the_cli_takes_one_gap_and_one_tolerance(tmp_path):
    from sliceloop.cli import main
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), "-w", str(tmp_path / "w"), "--duality-gap", "1e-8", "1e-15"])
    assert e.value.code == 2


def test_load_solution_reads_old_files_with_current_names():
    from sliceloop import load_solution
    old = load_solution(REFERENCE / "legacy" / "solution.json")
    new = load_solution(REFERENCE / "toy" / "solution.json")
    assert old["status"] == new["status"] == "optimal"
    for key in ("optimal", "z", "y", "constant_residuals"):
        assert old[key] == new[key]
    # The old file's eigenvalue came from mpmath, the reference's from arb:
    # the same number up to the last few of its ~76 digits.
    lam = "worst_inactive_min_eigenvalue_F"
    assert len(old["sampled_blocks"]) == len(new["sampled_blocks"])
    for o, n in zip(old["sampled_blocks"], new["sampled_blocks"]):
        assert {k: v for k, v in o.items() if k != lam} == {k: v for k, v in n.items() if k != lam}
        assert abs(Decimal(o[lam]) - Decimal(n[lam])) <= Decimal("1e-70") * abs(Decimal(n[lam]))
    strip = lambda h: {k: v for k, v in h.items() if "wall" not in k}
    assert [strip(h) for h in old["history"]] == [strip(h) for h in new["history"]]
    for key in ("plateaus", "procs", "precision", "prune_tol", "block_rescale"):
        assert old["options"][key] == new["options"][key]
    assert "gap_tol_schedule" not in old["options"]


def test_load_solution_upgrades_an_old_halt():
    from sliceloop.results import upgrade_solution
    sol = upgrade_solution({"optimal": "", "cutting_plane_blocks": [], "history": [],
                            "halt": {"outer_iter": 2, "terminateReason": "maxIterations exceeded",
                                     "sdpb_iterations": 500, "primalObjective": "1",
                                     "dualObjective": "2", "gap_target": 1e-30}})
    assert sol["status"] == "halted"
    assert sol["halt"] == {"cause": "inner_solve",
                           "outer_iter": 2, "inner_reason": "maxIterations exceeded",
                           "inner_iterations": 500, "primal_objective": "1",
                           "dual_objective": "2", "gap_target": 1e-30,
                           "inner_status": "not_converged"}


def test_load_seed_reads_both_keys(tmp_path):
    from sliceloop import load_seed
    assert (load_seed(REFERENCE / "legacy" / "solution.json")
            == load_seed(REFERENCE / "toy" / "solution.json"))
    (tmp_path / "x.json").write_text("{}")
    with pytest.raises(ValueError, match="sampled_blocks"):
        load_seed(tmp_path / "x.json")


def test_max_outer_iterations_halts_with_outputs(tmp_path, monkeypatch, capsys):
    """Reaching the outer-iteration limit ends the run halted (exit 4) with
    solution.json written and the last good iterate kept, not with a crash."""
    code, work, solver = _run(tmp_path, RECORDS, monkeypatch, "--max-outer-iterations", "1")
    sol = _solution(work)
    assert code == 4 and solver.calls == 1 and sol["status"] == "halted"
    assert sol["halt"]["cause"] == "max_outer_iterations"
    assert sol["halt"]["outer_iter"] == 1 and sol["halt"]["inner_status"] == "optimal"
    assert sol["halt"]["inner_reason"] == RECORDS[0]["reason"]
    assert sol["optimal"] == RECORDS[0]["dual_objective"] and sol["z"] and sol["y"]
    assert len(sol["history"]) == 1
    assert not (work / "binding_points.json").exists()
    assert "max-outer-iterations 1" in capsys.readouterr().out


def test_max_outer_iterations_below_one_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="max_outer_iterations must be at least 1"):
        _run(tmp_path, RECORDS, monkeypatch, "--max-outer-iterations", "0")


def test_load_solution_gives_a_cause_to_older_halts():
    from sliceloop.results import upgrade_solution
    halt = {"outer_iter": 0, "gap_target": 1e-30, "inner_status": "not_converged",
            "inner_reason": "x", "inner_iterations": 1, "primal_objective": "",
            "dual_objective": ""}
    sol = {"status": "halted", "halt": halt}
    assert upgrade_solution(sol)["halt"]["cause"] == "inner_solve"
    assert "cause" not in sol["halt"]          # the caller's dict is left alone


def test_a_refused_command_line_exits_2(tmp_path, capsys):
    from sliceloop.cli import main
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), "-w", str(tmp_path / "w"), "--seed-thin", "2"])
    assert e.value.code == 2
    assert "sliceloop: error: --seed-thin" in capsys.readouterr().err


# --- what the work folder keeps (--write) -----------------------------------

def _args_without_write():
    i = ARGS.index("--write")
    return ARGS[:i] + ARGS[i + 2:]


def test_write_keeps_only_what_is_asked(tmp_path, monkeypatch):
    code, work, _ = _run(tmp_path, RECORDS, monkeypatch, "--write", "seed")
    assert code == 0
    assert sorted(p.name for p in work.iterdir()) == ["binding_points.json", "solution.json"]
    assert _solution(work)["options"]["write"] == ["seed"]


def test_write_nothing_but_the_solution(tmp_path, monkeypatch):
    code, work, _ = _run(tmp_path, RECORDS, monkeypatch, "--write=")
    assert code == 0
    assert [p.name for p in work.iterdir()] == ["solution.json"]


WRITE_REFUSALS = [(["--write", "seed,checkpoints"], "unknown item.*checkpoints")]


@pytest.mark.parametrize("extra, match", WRITE_REFUSALS)
def test_write_refusals(tmp_path, monkeypatch, extra, match):
    with pytest.raises(SystemExit, match=match) as e:
        run_cli([_make(tmp_path), "-w", tmp_path / "w", *_args_without_write(), *extra],
                ReplaySolver([]), monkeypatch)
    assert e.value.code == 2


def test_old_option_keys_are_read_with_their_new_names(tmp_path):
    from sliceloop import load_solution
    sol = json.loads((REFERENCE / "toy" / "solution.json").read_text())
    o = dict(sol["options"])
    o.pop("write"), o.pop("binding_tol")
    sol["options"] = {**o, "write_seed": "False", "seed_tol": "1e-4", "parallel_load": "True"}
    (tmp_path / "old.json").write_text(json.dumps(sol))
    got = load_solution(tmp_path / "old.json")["options"]
    assert got["write"] == ["scaling", "pmp", "solver"] and got["binding_tol"] == "1e-4"
    assert "parallel_load" not in got and "write_seed" not in got and "seed_tol" not in got


def test_numbers_converted_at_another_precision_are_refused(tmp_path):
    from sliceloop import DriverOptions, load_problem, solve
    problem = load_problem(_make(tmp_path))
    problem.materialize(200, rescale=True)
    with pytest.raises(ValueError, match="converted at 200 bits"):
        solve(problem, tmp_path / "w", DriverOptions(precision=256, solver=ReplaySolver([])))


def test_library_with_grid_workers_takes_the_cli_path(tmp_path):
    """The library with the command line's load (load_problem_workers, the
    check on worker processes): the toy's path and results, and the workers
    stopped by the with block."""
    from sliceloop import DriverOptions, Plateau, load_problem_workers, solve
    precision = SdpbSolver().working_precision(200)   # what the command line runs at
    options = DriverOptions(
        precision=precision, plateaus=[Plateau(1e-30, "1e-30")], k_add_per_block=3, procs=2,
        prune_patience=3, prune_tol="1e-3", binding_tol="1e-3", seed_thin=0, fill_negative_regions=0,
        solver=ReplaySolver(RECORDS, SOLVER["name"], SOLVER["options"]))
    with load_problem_workers(_make(tmp_path), precision, options.procs, rescale=True) as problem:
        sol = solve(problem, tmp_path / "work", options)
        workers = problem.grid._procs
    assert workers and not any(p.is_alive() for p in workers)
    ref = json.loads((REFERENCE / "toy" / "solution.json").read_text())
    for key in ("status", "optimal", "z", "y", "sampled_blocks"):
        assert sol[key] == ref[key]


# --- a reused work folder ------------------------------------------------------

def test_a_reused_work_folder_keeps_the_earlier_results_in_previous(tmp_path, monkeypatch):
    # One patch context per run: run_cli wraps cli.solve, and a second wrap
    # would call the first run's (spent) replay solver.
    with monkeypatch.context() as m:
        _, work, _ = _run(tmp_path, RECORDS, m)
    first = (work / "solution.json").read_text()
    (work / "intermediate" / "stale.json").write_text("{}")
    with monkeypatch.context() as m:
        code, work, _ = _run(tmp_path, RECORDS, m)
    assert code == 0
    assert sorted(p.name for p in (work / "previous").iterdir()) == \
        ["binding_points.json", "block_scaling.json", "solution.json"]
    assert (work / "previous" / "solution.json").read_text() == first
    assert not (work / "intermediate" / "stale.json").exists()
    for name in OUTPUTS:
        assert_json_matches(REFERENCE / "toy" / name, work / name)


def test_a_seed_from_the_work_folder_is_read_before_it_moves(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    work.mkdir()
    (work / "binding_points.json").write_text(
        json.dumps({"sampled_blocks": [{"label": "toy", "final_active": []}]}))
    (work / "pmp.json").write_text("{}")
    with pytest.raises(SystemExit, match="nothing to impose"):
        run_cli([_make(tmp_path), "-w", work, *ARGS, "--initial-active-from",
                 work / "binding_points.json"], ReplaySolver([]), monkeypatch)
    assert (work / "previous" / "binding_points.json").exists()
    assert not (work / "pmp.json").exists()
    assert "[work-dir]" in capsys.readouterr().out
