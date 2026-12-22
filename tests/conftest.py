"""Shared helpers.  Tests that run a solver need it on PATH (sdpb and
pmp2sdp, or scone) and are skipped otherwise.  The scone tests run the program
named by $SLICELOOP_SCONE (a path or a name on PATH, e.g. scone-0.1.0 on a
machine that keeps only version-named builds), else scone."""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
REPO = TESTS.parent
REFERENCE = TESTS / "reference"

needs_sdpb = pytest.mark.skipif(
    not (shutil.which("sdpb") and shutil.which("pmp2sdp")),
    reason="sdpb and pmp2sdp must be on PATH")

SCONE = os.environ.get("SLICELOOP_SCONE") or "scone"

needs_scone = pytest.mark.skipif(
    not shutil.which(SCONE), reason=f"{SCONE} not found (set $SLICELOOP_SCONE or put scone on PATH)")


def load_example_generator(name: str):
    """examples/<name>/make_problem.py as a module (it is not part of the package)."""
    spec = importlib.util.spec_from_file_location(
        f"{name}_make_problem", REPO / "examples" / name / "make_problem.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_toy_generator():
    """examples/toy/make_problem.py as a module."""
    return load_example_generator("toy")


def run_sliceloop(*args, check: bool = True) -> subprocess.CompletedProcess:
    """Run the CLI as a user would (python -m sliceloop ...)."""
    res = subprocess.run([sys.executable, "-m", "sliceloop", *map(str, args)],
                         capture_output=True, text=True)
    if check and res.returncode != 0:
        raise AssertionError(f"sliceloop exited {res.returncode}\n"
                             f"stdout:\n{res.stdout[-3000:]}\nstderr:\n{res.stderr[-3000:]}")
    return res
