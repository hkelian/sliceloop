"""Which code produced a result: the package version and, from a checkout of
this repository, the git commit.

The version alone does not pin the code while it is a development version,
and private commit hashes will not exist in the public repository, so both are
recorded.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

_PACKAGE_DIR = Path(__file__).resolve().parent


def package_version() -> str:
    try:
        from importlib.metadata import version
        return version("sliceloop")
    except Exception:
        return "unknown"


def git_describe() -> Optional[str]:
    """`git describe --always --dirty` of this repository, or None when the
    package is not imported from a checkout of it (an install inside another
    repository must not stamp that one's commit)."""
    root = _PACKAGE_DIR.parent.parent              # src/sliceloop -> repository
    try:
        top = subprocess.run(["git", "-C", str(_PACKAGE_DIR), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, timeout=10)
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root:
            return None
        pyproject = root / "pyproject.toml"
        if not pyproject.exists() or 'name = "sliceloop"' not in pyproject.read_text():
            return None
        res = subprocess.run(["git", "-C", str(root), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=10)
        return res.stdout.strip() or None if res.returncode == 0 else None
    except Exception:
        return None


_STAMP: Optional[dict] = None


def run_stamp() -> dict:
    """The stamp of the code this process runs: taken at the first call and
    kept, so a run that outlives a reinstall of the checkout is stamped with
    the code it started on (the CLI and solve() call this at their start)."""
    global _STAMP
    if _STAMP is None:
        _STAMP = {"version": package_version(), "git": git_describe()}
    return dict(_STAMP)
