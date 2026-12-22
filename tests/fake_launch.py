"""A stand-in for an MPI launcher, for tests of SconeSolver.launch.

    python fake_launch.py [--as-srun] [-n N] PROGRAM ARGS...

Appends its own options (as one JSON line) to $FAKE_LAUNCH_LOG, runs PROGRAM
ARGS with its output passed through, and returns the program's status; with
--as-srun a status other than 0, 1 and 3 comes back as srun returns an early
exit of process 0: 143, with srun's line naming the program's own.
"""
import json
import os
import subprocess
import sys

argv = sys.argv[1:]
opts = []
while argv and argv[0].startswith("-"):
    opts.append(argv.pop(0))
    if opts[-1] == "-n":
        opts.append(argv.pop(0))
with open(os.environ["FAKE_LAUNCH_LOG"], "a") as f:
    f.write(json.dumps(opts) + "\n")
rc = subprocess.run(argv).returncode
if "--as-srun" in opts and rc not in (0, 1, 3):
    print(f"srun: error: node1: task 0: Exited with exit code {rc}", file=sys.stderr, flush=True)
    sys.exit(143)
sys.exit(rc)
