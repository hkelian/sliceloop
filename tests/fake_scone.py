"""A stand-in for scone, for tests of the scone backend without scone.

Run through a small sh wrapper that tests/test_inner_scone.py writes into a
temporary folder.  It appends its argv (as one JSON line) to $FAKE_SCONE_LOG
and plays the scenario in the JSON file $FAKE_SCONE_SCENARIO:

  exit        exit status (default 0); "SIGTERM" kills itself with that signal
  stdout      lines written to standard output
  stderr      lines written to standard error
  out_txt     text of <outDir>/out.txt; null leaves it out ("" writes it empty)
  vectors     write y.txt and z.txt (default true when out_txt has text)
  c_minus_By  the list written to c_minus_By/c_minus_By.json; null writes none
  iterations  number of records in iterations.json (default 3)
  metric_unitarity  a scenario played instead when argv has --metric
              unitarity (a solve run again, as under MPI)
"""
import json
import os
import signal
import sys
from pathlib import Path

argv = sys.argv[1:]
with open(os.environ["FAKE_SCONE_LOG"], "a") as f:
    f.write(json.dumps(argv) + "\n")
sc = json.loads(Path(os.environ["FAKE_SCONE_SCENARIO"]).read_text())
if "metric_unitarity" in sc and "--metric" in argv \
        and argv[argv.index("--metric") + 1] == "unitarity":
    sc = sc["metric_unitarity"]

if "--version" in argv:
    print("scone 0.1.0 (fake)")
    sys.exit(0)

out = Path(argv[argv.index("--outDir") + 1])
out.mkdir(parents=True, exist_ok=True)
for line in sc.get("stdout", []):
    print(line, flush=True)
for line in sc.get("stderr", []):
    print(line, file=sys.stderr, flush=True)

text = sc.get("out_txt")
if text is not None:
    if text.strip():
        if sc.get("vectors", True):
            (out / "y.txt").write_text("2 1\n0.5\n-1.25\n")
            (out / "z.txt").write_text("3 1\n1\n0.5\n-1.25\n")
        if sc.get("c_minus_By") is not None:
            (out / "c_minus_By").mkdir(exist_ok=True)
            (out / "c_minus_By" / "c_minus_By.json").write_text(
                json.dumps({"c_minus_By": sc["c_minus_By"]}))
        (out / "iterations.json").write_text(
            json.dumps([{"iteration": i} for i in range(sc.get("iterations", 3))]))
    (out / "out.txt").write_text(text)

code = sc.get("exit", 0)
if code == "SIGTERM":
    os.kill(os.getpid(), signal.SIGTERM)
sys.exit(code)
