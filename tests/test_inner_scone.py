"""The scone backend without scone: a fake binary (fake_scone.py) plays each
way a scone run can end, and the CLI's scone options are checked before any
solve.  About a second; needs neither scone nor sdpb."""
from __future__ import annotations

import json
import shutil
import os
import stat
import sys

import pytest

from conftest import TESTS
from replay import ReplaySolver, run_cli, skip_program_checks
from test_toy import ARGS, _make

from sliceloop.inner import InnerSolverError, Status
from sliceloop.inner_scone import SCONE_OPTIMAL, SconeSolver
from sliceloop.inner_sdpb import SdpbSolver

OUT_OPTIMAL = f'''terminateReason = "{SCONE_OPTIMAL}";
primalObjective = 1.25;
dualObjective   = 1.2499;
dualityGap      = 4e-5;
primalError     = 1e-40;
dualError       = 0;
Solver runtime  = 0;
'''
OUT_NOT_SOLVED = '''terminateReason = "not converged: no certificate, no upper bound is established";
primalObjective = inf;
dualObjective   = 1.2;
dualityGap      = inf;
primalError     = 1e-10;
dualError       = 0;
Solver runtime  = 0;
'''
SLACK = [["1", "0", "2"], ["3"]]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Returns play(scenario) -> (SconeSolver on the fake, argv log path)."""
    wrapper = tmp_path / "bin" / "scone"
    wrapper.parent.mkdir()
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{TESTS / "fake_scone.py"}" "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "argv.log"
    scenario = tmp_path / "scenario.json"
    monkeypatch.setenv("FAKE_SCONE_LOG", str(log))
    monkeypatch.setenv("FAKE_SCONE_SCENARIO", str(scenario))

    def play(sc, **solver_kw):
        scenario.write_text(json.dumps(sc))
        return SconeSolver(scone_bin=str(wrapper), **solver_kw), log
    return play


def _solve(solver, tmp_path, *, gap=1e-15, precision=320, want_slack=True, verbose=False):
    pmp = tmp_path / "pmp.json"
    pmp.write_text("{}")
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return solver.solve(pmp, work, gap=gap, precision=precision, max_iterations=500,
                        procs=3, want_slack=want_slack, verbose=verbose)


def _argv(log):
    return json.loads(log.read_text().splitlines()[-1])


# --- the command line ---------------------------------------------------------

def test_command_line(fake, tmp_path):
    solver, log = fake({"out_txt": OUT_OPTIMAL, "c_minus_By": SLACK},
                       extra_args=("--qr", "gs"))
    _solve(solver, tmp_path)
    work = tmp_path / "work"
    assert _argv(log) == [
        "--pmp", str(tmp_path / "pmp.json"), "--gap", "1e-15", "--prec", "320",
        "--maxit", "500", "--threads", "3", "--outDir", str(work / "scone_out"),
        "--writeSolution", "y,z", "--qr", "gs"]


@pytest.mark.parametrize("extra, want", [
    ((), "y,z"),
    (("--writeSolution", "x,y,z"), "x,y,z"),
    (("--writeSolution=X,x",), "x,y,z,X"),
    (("--qr", "gs", "--writeSolution", ""), "y,z"),
    (("--writeSolution", "Y,z"), "y,z,Y")])
def test_write_solution(fake, tmp_path, extra, want):
    """The extras' --writeSolution adds files to the y and z the backend reads;
    scone gets one --writeSolution."""
    solver, log = fake({"out_txt": OUT_OPTIMAL}, extra_args=extra)
    _solve(solver, tmp_path)
    argv = _argv(log)
    assert argv.count("--writeSolution") == 1
    assert not any(w.startswith("--writeSolution=") for w in argv)
    assert argv[argv.index("--writeSolution") + 1] == want


@pytest.mark.parametrize("extra, match", [
    (("--writeSolution", "x,w"), "a list of"),
    (("--writeSolution",), "needs a list"),
    (("--writeSolution", "x", "--writeSolution=X"), "more than once")])
@pytest.mark.parametrize("cls", [SconeSolver, SdpbSolver])
def test_write_solution_refused(cls, extra, match):
    with pytest.raises(ValueError, match=match):
        cls(extra_args=extra)


@pytest.mark.parametrize("precision, extra, want", [
    (320, (), "320"), (1024, (), "1024"), (320, ("--prec", "400"), "400"),
    (500, ("--qr", "gs", "--prec", "768"), "768")])
def test_prec(fake, tmp_path, precision, extra, want):
    """scone's --prec is the run's precision, unless the extras give one;
    the command line then has that one only."""
    solver, log = fake({"out_txt": OUT_OPTIMAL}, extra_args=extra)
    _solve(solver, tmp_path, precision=precision)
    argv = _argv(log)
    assert argv.count("--prec") == 1
    assert argv[argv.index("--prec") + 1] == want
    assert solver.options_record()["scone_prec"] == want


def test_stale_output_folder_is_wiped(fake, tmp_path):
    stale = tmp_path / "work" / "scone_out" / "stale.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("old")
    solver, _ = fake({"out_txt": OUT_OPTIMAL})
    _solve(solver, tmp_path)
    assert not stale.exists()


# --- how a run ends -------------------------------------------------------------

def test_optimal(fake, tmp_path):
    solver, _ = fake({"out_txt": OUT_OPTIMAL, "c_minus_By": SLACK, "iterations": 7,
                      "stdout": ["result: optimal ..."]})
    r = _solve(solver, tmp_path)
    assert r.status is Status.OPTIMAL and r.reason == SCONE_OPTIMAL
    assert r.iterations == 7
    assert (r.primal_objective, r.dual_objective, r.duality_gap) == ("1.25", "1.2499", "4e-5")
    assert r.z == ["1", "0.5", "-1.25"] and r.y == ["0.5", "-1.25"]
    assert r.slack == SLACK and r.slack_note is None
    assert "result: optimal" in (tmp_path / "work" / "scone_report.txt").read_text()


def test_slack_only_when_asked(fake, tmp_path):
    solver, _ = fake({"out_txt": OUT_OPTIMAL, "c_minus_By": SLACK})
    assert _solve(solver, tmp_path, want_slack=False).slack is None


def test_missing_slack_gives_a_note(fake, tmp_path):
    solver, _ = fake({"out_txt": OUT_OPTIMAL, "c_minus_By": None})
    r = _solve(solver, tmp_path)
    assert r.status is Status.OPTIMAL and r.slack is None and "c_minus_By" in r.slack_note


def test_not_solved_keeps_scones_words_and_inf(fake, tmp_path):
    solver, _ = fake({"exit": 1, "out_txt": OUT_NOT_SOLVED, "c_minus_By": SLACK})
    r = _solve(solver, tmp_path)
    assert r.status is Status.NOT_CONVERGED
    assert r.reason == "not converged: no certificate, no upper bound is established"
    assert r.primal_objective == "inf" and r.duality_gap == "inf"
    assert r.z == [] and r.y == [] and r.slack is None


def test_no_result_is_a_halt_not_a_crash(fake, tmp_path):
    solver, _ = fake({"exit": 1, "out_txt": "",
                      "stdout": ["variable 41 ... rank deficient at 320 bits (raise --prec)."]})
    r = _solve(solver, tmp_path)
    assert r.status is Status.NOT_CONVERGED
    assert r.reason.startswith("no result (exit 1, empty out.txt): variable 41")


def test_infeasible_reason_from_stderr(fake, tmp_path):
    line = "blocks 1 and 2: nothing satisfies both: the problem is infeasible"
    solver, _ = fake({"exit": 3, "out_txt": "", "stdout": ["read 2 blocks"],
                      "stderr": [line]})
    r = _solve(solver, tmp_path)
    assert r.status is Status.INFEASIBLE and r.reason == line
    assert line in (tmp_path / "work" / "scone_report.txt").read_text()


@pytest.mark.parametrize("sc", [
    {"exit": 2, "stderr": ["unknown option '--foo'"]},
    {"exit": 5, "stderr": ["cannot write DIR/out.txt: Permission denied"]},
    {"exit": "SIGTERM"},
    {"exit": 0, "out_txt": ""},
    {"exit": 0, "out_txt": OUT_NOT_SOLVED},
], ids=["bad-command-line", "unwritable", "signal", "exit0-empty", "exit0-other-reason"])
def test_failures_raise(fake, tmp_path, sc):
    solver, _ = fake(sc)
    with pytest.raises(InnerSolverError) as e:
        _solve(solver, tmp_path)
    for line in sc.get("stderr", []):
        assert line in str(e.value)


def test_verbose_echoes_and_still_records(fake, tmp_path, capsys):
    solver, _ = fake({"out_txt": OUT_OPTIMAL, "stdout": ["[dd] it 1"], "stderr": ["read"]})
    _solve(solver, tmp_path, verbose=True)
    out = capsys.readouterr().out
    assert "[dd] it 1" in out and "read" in out
    assert "[dd] it 1" in (tmp_path / "work" / "scone_report.txt").read_text()


def test_version(fake):
    solver, _ = fake({})
    assert solver.version() == "scone 0.1.0 (fake)"
    assert SconeSolver(scone_bin="/nonexistent/scone").version() == "unknown"


# --- under a launcher (scone-mpi) ----------------------------------------------

NOTE_METRIC = ("NOTE: a second attempt on this file, with the file read as under --metric "
               "unitarity, could not be started: under MPI the program does not start that "
               "attempt itself (...). The run ends as it stands above.")


@pytest.fixture
def launched(fake, tmp_path, monkeypatch):
    """Returns play(scenario, *launcher options) -> (SconeSolver under the fake
    launcher, scone's argv log, the launcher's log)."""
    llog = tmp_path / "launch.log"
    monkeypatch.setenv("FAKE_LAUNCH_LOG", str(llog))

    def play(sc, *opts, **solver_kw):
        launch = (sys.executable, str(TESTS / "fake_launch.py"), *opts)
        solver, log = fake(sc, launch=launch, **solver_kw)
        return solver, log, llog
    return play


def test_launch_goes_before_the_binary(launched, tmp_path):
    solver, log, llog = launched({"out_txt": OUT_OPTIMAL, "c_minus_By": SLACK}, "-n", "2")
    r = _solve(solver, tmp_path)
    assert r.status is Status.OPTIMAL
    assert json.loads(llog.read_text()) == ["-n", "2"]
    assert _argv(log)[:2] == ["--pmp", str(tmp_path / "pmp.json")]
    assert solver.options_record()["launch"][-2:] == ["-n", "2"]


def test_no_launch_is_not_recorded(fake):
    solver, _ = fake({})
    assert "launch" not in solver.options_record()


@pytest.mark.parametrize("sc, status", [
    ({"exit": 3, "out_txt": "", "stderr": ["the problem is infeasible"]}, Status.INFEASIBLE),
    ({"exit": 1, "out_txt": OUT_NOT_SOLVED}, Status.NOT_CONVERGED),
], ids=["infeasible", "not-solved"])
def test_srun_passes_0_1_3(launched, tmp_path, sc, status):
    solver, _, _ = launched(sc, "--as-srun")
    assert _solve(solver, tmp_path).status is status


def test_srun_143_gives_scones_own_status(launched, tmp_path):
    solver, _, _ = launched({"exit": 2, "stderr": ["unknown option '--foo'"]}, "--as-srun")
    with pytest.raises(InnerSolverError, match=r"failed \(exit 2\)") as e:
        _solve(solver, tmp_path)
    assert "unknown option '--foo'" in str(e.value)


def test_second_attempt_under_mpi_is_run_again(launched, tmp_path):
    first = {"exit": 1, "out_txt": OUT_NOT_SOLVED, "stdout": ["first report"],
             "stderr": [NOTE_METRIC]}
    solver, log, llog = launched(
        {**first, "metric_unitarity": {"out_txt": OUT_OPTIMAL, "c_minus_By": SLACK,
                                       "stdout": ["second report"]}}, "-n", "2")
    r = _solve(solver, tmp_path)
    assert r.status is Status.OPTIMAL and r.slack is not None
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 2 and calls[1] == calls[0] + ["--metric", "unitarity"]
    assert len(llog.read_text().splitlines()) == 2      # both under the launcher
    report = (tmp_path / "work" / "scone_report.txt").read_text()
    assert report.index("first report") < report.index("solved again") \
        < report.index("second report")


def test_second_attempt_is_run_once(launched, tmp_path):
    first = {"exit": 1, "out_txt": OUT_NOT_SOLVED, "stderr": [NOTE_METRIC]}
    solver, log, _ = launched({**first, "metric_unitarity": first})
    assert _solve(solver, tmp_path).status is Status.NOT_CONVERGED
    assert len(log.read_text().splitlines()) == 2


@pytest.mark.parametrize("extra, launch", [
    (("--metric", "all"), True),     # the metric is the user's choice
    ((), False),                     # without a launcher the NOTE is scone's own end
], ids=["metric-given", "no-launcher"])
def test_second_attempt_not_run_again(fake, launched, tmp_path, extra, launch):
    sc = {"exit": 1, "out_txt": OUT_NOT_SOLVED, "stderr": [NOTE_METRIC]}
    solver, log = (launched(sc, extra_args=extra)[:2] if launch
                   else fake(sc, extra_args=extra))
    assert _solve(solver, tmp_path).status is Status.NOT_CONVERGED
    assert len(log.read_text().splitlines()) == 1


# --- precision and ranges -----------------------------------------------------

def test_working_precision():
    assert SdpbSolver().working_precision(400) == 448
    assert SdpbSolver().working_precision(320) == 320
    assert SconeSolver().working_precision(400) == 400


@pytest.mark.parametrize("kw, match", [
    (dict(gaps=[1e-15, 1.0]), "gap"),
    (dict(max_iterations=0), "maxit"),
    (dict(procs=0), "threads"),
    (dict(precision=50), "--precision"),  # scone's --prec would be 50
])
def test_check_options(kw, match):
    args = dict(gaps=[1e-15], precision=320, max_iterations=500, procs=1) | kw
    if match is None:
        SconeSolver().check_options(**args)
    else:
        with pytest.raises(ValueError, match=match):
            SconeSolver().check_options(**args)
    SdpbSolver().check_options(**args)  # sdpb checks nothing up front


def test_scone_prec_range():
    with pytest.raises(ValueError, match="--prec"):
        SconeSolver(extra_args=("--prec", "100")).check_options(
            gaps=[1e-15], precision=320, max_iterations=500, procs=1)


@pytest.mark.parametrize("extra, match", [
    (("--prec=768",), "--prec 768"), (("--prec",), "number of bits"),
    (("--prec", "many"), "number of bits")])
def test_extra_prec_must_be_a_number(extra, match):
    with pytest.raises(ValueError, match=match):
        SconeSolver(extra_args=extra)


@pytest.mark.parametrize("extra", [("--precision=1024",), ("-p", "1024")])
def test_sdpb_extra_refuses_a_precision(extra):
    with pytest.raises(ValueError, match="--precision"):
        SdpbSolver(extra_args=extra)


@pytest.mark.parametrize("extra", [["--gap", "1e-3"], ["--outDir=x"],
                                   ["--gap-rule", "distance"], ["--threads", "4"]])
def test_forbidden_extras(extra):
    with pytest.raises(ValueError, match=extra[0].split("=")[0]):
        SconeSolver(extra_args=extra)


# --- the command line of sliceloop ----------------------------------------------

def _capture_options(monkeypatch):
    import sliceloop.cli as cli
    seen = {}

    def fake_solve(problem, work_dir, options):
        seen["options"] = options
        return {"status": "optimal", "optimal": "0"}
    monkeypatch.setattr(cli, "solve", fake_solve)
    skip_program_checks(monkeypatch)
    return cli, seen


def test_cli_builds_a_scone_solver(tmp_path, monkeypatch):
    cli, seen = _capture_options(monkeypatch)
    code = cli.main([str(_make(tmp_path)), "-w", str(tmp_path / "w"), *ARGS,
                     "--solver", "scone", "--solver-bin", "/x/scone",
                     "--solver-extra=--qr gs", "--solver-extra", "--prec 900", "--procs", "2",
                     "--solver-launch=mpirun -n 2 --bind-to none"])
    o = seen["options"]
    assert code == 0
    assert isinstance(o.solver, SconeSolver)
    assert (o.solver.scone_bin, o.solver.extra_args) == \
        ("/x/scone", ("--qr", "gs", "--prec", "900"))
    assert o.solver.resolved_prec(200) == 900
    assert o.solver.launch == ("mpirun", "-n", "2", "--bind-to", "none")
    assert o.precision == 200 and o.procs == 2   # not rounded for scone


SOLVER_BIN_CASES = [
    ("sdpb", ["--solver-bin", "/x/sdpb"], "sdpb_bin", "/x/sdpb"),
    ("scone", ["--solver-bin", "/x/scone"], "scone_bin", "/x/scone"),
    ("sdpb", [], "sdpb_bin", "sdpb"),
    ("scone", [], "scone_bin", "scone"),
]


@pytest.mark.parametrize("solver, argv, attr, want", SOLVER_BIN_CASES)
def test_cli_solver_bin(tmp_path, monkeypatch, solver, argv, attr, want):
    cli, seen = _capture_options(monkeypatch)
    cli.main([str(_make(tmp_path)), "-w", str(tmp_path / "w"), *ARGS,
              "--solver", solver, *argv])
    assert getattr(seen["options"].solver, attr) == want


def test_sdpb_initial_matrix_scale(tmp_path, monkeypatch):
    """sliceloop's 1e30 unless --solver-extra gives the scale; the record
    says what sdpb got."""
    assert SdpbSolver().options_record()["initial_matrix_scale"] == "1e30"
    both = SdpbSolver(extra_args=("--initialMatrixScalePrimal=1e20",
                                  "--initialMatrixScaleDual", "1e20"))
    assert both.options_record()["initial_matrix_scale"] == "1e20"
    one = SdpbSolver(extra_args=("--initialMatrixScaleDual=1e10",)).options_record()
    assert (one["initial_matrix_scale_primal"], one["initial_matrix_scale_dual"]) == \
        ("1e30", "1e10")
    with pytest.raises(SystemExit):   # the option is gone: --solver-extra instead
        _capture_options(monkeypatch)[0].main(
            [str(_make(tmp_path)), "-w", str(tmp_path / "w"), *ARGS,
             "--initial-matrix-scale", "1e20"])


def test_cli_solver_extra_goes_to_sdpb(tmp_path, monkeypatch):
    cli, seen = _capture_options(monkeypatch)
    cli.main([str(_make(tmp_path)), "-w", str(tmp_path / "w"), *ARGS,
              "--solver-extra=--stepLengthReduction=0.9"])
    assert seen["options"].solver.extra_args == ("--stepLengthReduction=0.9",)


def test_cli_sdpb_still_rounds(tmp_path, monkeypatch):
    cli, seen = _capture_options(monkeypatch)
    cli.main([str(_make(tmp_path)), "-w", str(tmp_path / "w"), *ARGS])
    assert isinstance(seen["options"].solver, SdpbSolver)
    assert seen["options"].precision == 256


REFUSALS = [
    (["--solver", "sdpb", "--solver-launch", "mpirun", "--mpirun-bin", "m"],
     "--solver-launch and --mpirun-bin"),
    (["--solver", "scone", "--pmp2sdp-bin", "x"], "--pmp2sdp-bin"),
    (["--pmp2sdp-bin", "y"], "--pmp2sdp-bin"),
    (["--solver", "scone", "--duality-gap", "1"], "gap"),
    (["--solver", "scone", "--procs", "0"], "threads"),
    (["--solver", "scone", "--solver-extra=--gap 1e-3"], "--duality-gap"),
]


@pytest.mark.parametrize("argv, match", REFUSALS)
def test_cli_refuses_before_loading(tmp_path, argv, match):
    from sliceloop.cli import main
    # The problem path does not exist: the refusal must come before the load.
    with pytest.raises(SystemExit, match=match):
        main([str(tmp_path / "no_such_problem"), "-w", str(tmp_path / "w"), *argv])


def test_empty_seed_is_refused_before_any_solve(tmp_path, monkeypatch):
    """The toy has no constant block: a seed with no points leaves nothing to
    impose, which sdpb's pmp2sdp and scone both reject."""
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"sampled_blocks": [{"label": "f", "final_active": []}]}))
    solver = ReplaySolver([])  # fails if the driver ever calls it
    with pytest.raises(SystemExit, match="nothing to impose.*seed-fallback defaults"):
        run_cli([_make(tmp_path), "-w", tmp_path / "w", *ARGS,
                 "--initial-active-from", seed], solver, monkeypatch)
    assert solver.calls == 0


def test_help_lists_the_scone_flags(capsys):
    from sliceloop.cli import main
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for flag in ("--solver-bin", "--solver-extra", "--solver-launch", "scone"):
        assert flag in out


def test_check_programs(tmp_path):
    """The programs a backend starts itself must exist; one under a launcher is
    not looked for (it may exist only where the launcher runs it)."""
    true = shutil.which("true")
    SconeSolver(scone_bin=true).check_programs(procs=1)
    with pytest.raises(ValueError, match="cannot run '/x/scone'.*--solver-bin"):
        SconeSolver(scone_bin="/x/scone").check_programs(procs=1)
    SconeSolver(scone_bin="/x/scone", launch=(true, "-n", "2")).check_programs(procs=1)
    with pytest.raises(ValueError, match="cannot run 'no-such-launcher'"):
        SconeSolver(scone_bin=true, launch=("no-such-launcher",)).check_programs(procs=1)
    SdpbSolver(sdpb_bin=true, pmp2sdp_bin=true).check_programs(procs=1)
    SdpbSolver(sdpb_bin="/x/sdpb", pmp2sdp_bin=true, mpirun_bin=true).check_programs(procs=4)
    with pytest.raises(ValueError, match="cannot run '/x/sdpb'.*--solver-bin"):
        SdpbSolver(sdpb_bin="/x/sdpb", pmp2sdp_bin=true).check_programs(procs=1)
    with pytest.raises(ValueError, match="cannot run '/x/pmp2sdp'.*--pmp2sdp-bin"):
        SdpbSolver(sdpb_bin=true, pmp2sdp_bin="/x/pmp2sdp").check_programs(procs=1)


def test_a_missing_program_is_refused_before_loading(tmp_path):
    from sliceloop.cli import main
    # The problem path does not exist: the refusal must come before the load.
    with pytest.raises(SystemExit, match="cannot run '/x/scone'") as e:
        main([str(tmp_path / "no_such_problem"), "-w", str(tmp_path / "w"),
              "--solver", "scone", "--solver-bin", "/x/scone"])
    assert e.value.code == 2


def test_scone_is_the_default_solver(tmp_path, monkeypatch):
    from sliceloop import DriverOptions
    assert isinstance(DriverOptions().solver, SconeSolver)
    cli, seen = _capture_options(monkeypatch)
    cli.main([str(_make(tmp_path)), "-w", str(tmp_path / "w"), "--precision", "200"])
    assert isinstance(seen["options"].solver, SconeSolver)
    assert seen["options"].precision == 200


def test_the_cli_and_the_library_have_the_same_defaults(tmp_path, monkeypatch):
    """One default for both (R2): a CLI run with no option builds the library's
    DriverOptions(), the solver aside (its program comes from the command line)."""
    import dataclasses
    from sliceloop import DriverOptions
    cli, seen = _capture_options(monkeypatch)
    cli.main([str(_make(tmp_path)), "-w", str(tmp_path / "w")])
    library = DriverOptions()
    differ = {f.name: (getattr(seen["options"], f.name), getattr(library, f.name))
              for f in dataclasses.fields(DriverOptions)
              if f.name != "solver" and getattr(seen["options"], f.name) != getattr(library, f.name)}
    assert differ == {}
    assert (library.prune_tol, library.k_add_per_block, library.seed_thin) == ("1e-4", 50, 2)


# --- sdpb under a launcher ----------------------------------------------

def _sdpb_commands(monkeypatch, tmp_path, solver, procs):
    """The commands one sdpb solve runs, without running them (the solve then
    reads an unconverged out.txt and returns)."""
    import subprocess as sp
    import sliceloop.sdpb_runner as runner
    cmds = []
    monkeypatch.setattr(runner.subprocess, "run",
                        lambda cmd, *a, **kw: cmds.append(list(cmd)) or sp.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(runner, "read_out_txt",
                        lambda *a: {"terminateReason": "maxIterations exceeded"})
    solver.solve(tmp_path / "pmp.json", tmp_path, gap=1e-15, precision=256,
                 max_iterations=10, procs=procs, want_slack=False, verbose=False)
    return cmds


def test_sdpb_write_solution(tmp_path, monkeypatch):
    """As with scone: the extras' --writeSolution adds to y and z, and sdpb
    gets one (it aborts on a repeated flag)."""
    solver = SdpbSolver(extra_args=("--stepLengthReduction=0.9",
                                    "--writeSolution=X,x"))
    sdpb = _sdpb_commands(monkeypatch, tmp_path, solver, procs=1)[1]
    assert sum(w.startswith("--writeSolution") for w in sdpb) == 1
    assert sdpb[sdpb.index("--writeSolution") + 1] == "x,y,z,X"
    assert "--stepLengthReduction=0.9" in sdpb
    sdpb = _sdpb_commands(monkeypatch, tmp_path, SdpbSolver(), procs=1)[1]
    assert sdpb[sdpb.index("--writeSolution") + 1] == "y,z"


def test_sdpb_without_launch_runs_mpirun_before_sdpb_only(tmp_path, monkeypatch):
    cmds = _sdpb_commands(monkeypatch, tmp_path, SdpbSolver(mpirun_bin="mpi"), procs=4)
    assert [c[0] for c in cmds] == ["pmp2sdp", "mpi"]
    assert cmds[1][:4] == ["mpi", "-n", "4", "sdpb"]
    cmds = _sdpb_commands(monkeypatch, tmp_path, SdpbSolver(), procs=1)
    assert [c[0] for c in cmds] == ["pmp2sdp", "sdpb"]


def test_sdpb_launch_goes_before_both_programs(tmp_path, monkeypatch):
    launch = ("singularity", "exec", "sdpb.sif", "mpirun", "-n", "8")
    solver = SdpbSolver(launch=launch)
    cmds = _sdpb_commands(monkeypatch, tmp_path, solver, procs=8)
    assert [c[:7] for c in cmds] == [[*launch, "pmp2sdp"], [*launch, "sdpb"]]
    assert solver.options_record()["launch"] == list(launch)
    assert "launch" not in SdpbSolver().options_record()


def test_sdpb_launch_checks_only_the_launcher(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda p: "/bin/x" if p == "singularity" else None)
    SdpbSolver(launch=("singularity", "exec", "i.sif")).check_programs(procs=8)
    with pytest.raises(ValueError, match="'srun'.*first word of --solver-launch"):
        SdpbSolver(launch=("srun",)).check_programs(procs=8)


def test_cli_sdpb_takes_solver_launch(tmp_path, monkeypatch):
    cli, seen = _capture_options(monkeypatch)
    cli.main([str(_make(tmp_path)), "-w", str(tmp_path / "w"), "--solver", "sdpb",
              "--solver-launch=mpirun -n 2 --bind-to none"])
    assert seen["options"].solver.launch == ("mpirun", "-n", "2", "--bind-to", "none")
