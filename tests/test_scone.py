"""End to end with scone as the inner solver, against the SDPB references.

There are no scone references: scone's trailing digits differ between machines
and compilers, so its runs are compared with what SDPB recorded in the
references (reference/toy/), in two kinds of test:

- the result: the run ends optimal, and the interval [dual, primal] of its
  last inner solve overlaps the SDPB reference's (each holds the optimum of the
  final imposed problem: scone's by its certificate, SDPB's to its residuals);
- the path (compare.assert_same_path): the same decisions at every outer
  iteration, the same final active set and seed.  A different path with a
  correct result is a change of cost to look at, not a wrong answer.

The toy also runs under MPI when scone-mpi (a binary named scone-mpi or
scone-mpi-*, or $SLICELOOP_SCONE_MPI) and mpirun are found, on 2 processes.

Needs scone ($SLICELOOP_SCONE, else scone on PATH).  Measured numbers:
reference/toy/README.md.
"""
from __future__ import annotations

import json
import os
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from compare import assert_same_path, sha256
from conftest import REFERENCE, SCONE, TESTS, load_toy_generator, needs_scone, run_sliceloop

pytestmark = needs_scone

# Every option whose default may change is given here, so a change of default cannot change the path
# the references record.
PINNED = ["--prune-patience", "3", "--prune-tol", "1e-3", "--binding-tol", "1e-3", "--seed-thin", "0",
          "--fill-negative-regions", "0"]
TOY_ARGS = ["--solver", "scone", "--precision", "200", "--duality-gap", "1e-30",
            "--k-add-per-block", "3", "--write", "seed,scaling,pmp,solver,intermediate_pmp", "--no-parallel-load", *PINNED]


def last_solve_interval(solution: dict) -> tuple[Decimal, Decimal]:
    last = solution["history"][-1]
    a, b = Decimal(last["primal_objective"]), Decimal(last["dual_objective"])
    return min(a, b), max(a, b)


def assert_same_result(reference: Path, got: Path) -> None:
    ref = json.loads((reference / "solution.json").read_text())
    new = json.loads((got / "solution.json").read_text())
    assert new["status"] == "optimal", f"scone run ended {new['status']!r}"
    (r0, r1), (n0, n1) = last_solve_interval(ref), last_solve_interval(new)
    assert n0 <= r1 and r0 <= n1, (
        f"the last solve's [dual, primal] intervals do not overlap: "
        f"scone [{n0}, {n1}], SDPB reference [{r0}, {r1}]")
    assert n0 <= Decimal(new["optimal"]) <= n1


# ---------------------------------------------------------------------------
# Toy
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def toy_scone_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("toy_scone")
    load_toy_generator().main(tmp / "problem")
    run_sliceloop(tmp / "problem", "-w", tmp / "work", *TOY_ARGS, "--solver-bin", SCONE)
    return tmp / "work"


def test_toy_result(toy_scone_run):
    assert_same_result(REFERENCE / "toy", toy_scone_run)


def test_toy_path(toy_scone_run):
    # scone runs at exactly 200 bits, the SDPB reference at 256 (whole limbs),
    # so the intermediate PMPs are formatted differently and are not compared.
    assert_same_path(REFERENCE / "toy", toy_scone_run, precision="200")


def test_toy_records_scone(toy_scone_run):
    inner = json.loads((toy_scone_run / "solution.json").read_text())["inner_solver"]
    assert inner["name"] == "scone"
    assert inner["version"].startswith("scone ")
    assert inner["options"] == {"scone_bin": SCONE, "scone_prec": "200", "extra_args": []}
    assert (toy_scone_run / "scone_report.txt").exists()


def _scone_mpi() -> str | None:
    if os.environ.get("SLICELOOP_SCONE_MPI"):
        return os.environ["SLICELOOP_SCONE_MPI"]
    if shutil.which("scone-mpi"):
        return "scone-mpi"
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if os.path.isdir(d):
            found = sorted(f for f in os.listdir(d) if f.startswith("scone-mpi-"))
            if found:
                return found[-1]
    return None


SCONE_MPI = _scone_mpi()
MPI_LAUNCH = ["mpirun", "-n", "2", "--bind-to", "none"]


@pytest.fixture(scope="module")
def toy_scone_mpi_run(tmp_path_factory):
    if SCONE_MPI is None or not shutil.which("mpirun"):
        pytest.skip("needs scone-mpi and mpirun")
    tmp = tmp_path_factory.mktemp("toy_scone_mpi")
    load_toy_generator().main(tmp / "problem")
    run_sliceloop(tmp / "problem", "-w", tmp / "work", *TOY_ARGS,
                  "--solver-bin", SCONE_MPI, "--solver-launch", " ".join(MPI_LAUNCH))
    return tmp / "work"


def test_toy_under_mpi(toy_scone_mpi_run):
    assert_same_result(REFERENCE / "toy", toy_scone_mpi_run)
    assert_same_path(REFERENCE / "toy", toy_scone_mpi_run, precision="200")
    inner = json.loads((toy_scone_mpi_run / "solution.json").read_text())["inner_solver"]
    assert inner["options"]["launch"] == MPI_LAUNCH
    assert "MPI: 2 processes" in (toy_scone_mpi_run / "scone_report.txt").read_text()
