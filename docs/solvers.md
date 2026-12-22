# Inner solvers

SLICE solves each outer iteration's problem with an inner solver, chosen by `--solver`: [scone](https://github.com/andreaguerr/scone) (the default) or [SDPB](https://github.com/davidsd/sdpb).
Both read the same intermediate PMP (every polynomial a constant) and write the same output folder (`out.txt`, `y.txt`, `z.txt`, `c_minus_By`), so the outer loop is the same with either.

```sh
sliceloop my_problem -w work --procs 8                  # scone
sliceloop my_problem -w work --solver sdpb --procs 8    # sdpb
```

On the problems we tested scone takes exactly sdpb's path (the same active sets, tips and prunings at every outer iteration, the same final active set and seed) and ends within the duality gap of sdpb's optimum, three to five times faster.
The defaults (`--duality-gap`, `--tol-tip`) are the same for both.

## scone

Install it by its own instructions (version 0.1.0 or later), then put the `scone` binary on `PATH` (a link is enough) or pass `--solver-bin PATH`.
SLICE runs `scone --pmp` once per solve.

- **Precision.** scone computes its iterations on its own precision ladder (about 106, then 192 bits), whatever `--precision` says.
  `--precision` is then SLICE's own precision (the digits of the PMP, the grid check), used as given, and scone's `--prec`, the precision at which it reads the PMP, makes its one-time change of variables and checks its final point.
  It must exceed the cancellation depth in scone's report (`cancellation depth of the basis ~ 2^N`) by about 100 bits; with too few, scone does not certify and the run halts.
  When scone's report asks for a higher `--prec`, raise `--precision`, or scone's alone with `--solver-extra="--prec 768"`.
- **Threads.** `--procs N` becomes `--threads N`; no `mpirun`.
  The default of 1 runs scone on one thread.
- **Files.** `scone_out/` in the work folder (wiped before every solve) and `scone_report.txt`, scone's report of the last solve: its verdict and, when it does not certify, why.
  `-v` shows the report as it runs.
- **How a solve ends.** scone certifies an optimum or says why not.
  Any uncertified end (scone's exit status 1, with its sentence verbatim in `inner_reason`, or no result at all) is `not_converged`: the run halts (exit 4) and the message points to `scone_report.txt`. scone reports infeasibility (exit 3, run status `infeasible`) only when the file shows the contradiction as it is read; a problem that is infeasible in any other way ends as `not_converged`, so the run halts, as with sdpb.
- **Equality pairs** (two opposite 1×1 blocks stating an equality) are read as an equality only when the normalization is a unit vector; with another one scone usually ends without a certificate where sdpb reports an optimum.
- **Options.** `--max-iterations-inner` is scone's `--maxit`, which holds for each stage of its ladder, so a solve can take more iterations in all.
  Other scone options go through `--solver-extra` (repeatable, split as a shell would; use the `=` form: `--solver-extra=--quiet`, `--solver-extra="--qr gs"`).
  Options SLICE sets itself (`--gap`, `--maxit`, `--threads`) or that change the outcome or the output (`--gap-rule`, `--feas`, `--outDir`, …) are refused there; `--prec N` is allowed and replaces SLICE's own.
  `--writeSolution LIST` adds files to the `y` and `z` that SLICE reads, e.g. `--solver-extra="--writeSolution x,y,z"` for the multipliers `x_<j>.txt`, one file per block of the inner problem (so per active point; `X` and `Y` add two more each), which can be many files on every solve.
  They land in `scone_out/`, which holds the last solve only; it is kept at the end unless `--write` leaves out `solver`.
- **MPI (`scone-mpi`).** `--solver-launch WORDS` puts a launcher before the binary on every call, to spread one solve over several processes with an MPI build of scone, e.g. on a cluster, inside the job's allocation:

  ```sh
  sliceloop my_problem -w work --procs 128 \
      --solver-bin scone-mpi \
      --solver-launch="srun -N 2 -n 2 --ntasks-per-node=1 --cpus-per-task=128 --kill-on-bad-exit=1"
  ```

  or `--solver-launch="mpirun -n 2 --bind-to none"` (without `--bind-to none` Open MPI can pin every thread of a process to one core).
  `--procs` stays the threads of each process.
  Give srun `--kill-on-bad-exit=1`, or a process that stops leaves the others waiting until the time limit.
  Under srun an early exit of scone reads 143; SLICE takes scone's own status from srun's line "task 0: Exited with exit code N". scone-mpi does not make scone's second attempt itself: when it ends uncertified with a note naming an attempt that a command-line option makes (`--metric unitarity`, `--ortho gs`), SLICE solves once more with that option, as plain scone would, and `scone_report.txt` holds both reports.
- `solution.json` records `inner_solver: {"name": "scone", "version": "scone 0.1.0", "options": {"scone_bin", "scone_prec", "extra_args"}}`, and `"launch"` when `--solver-launch` is given.

## SDPB

`sdpb` and `pmp2sdp` (SDPB 3) must be on `PATH`, or given with `--solver-bin` and `--pmp2sdp-bin`, and `mpirun` for `--procs` > 1.
Each solve runs `pmp2sdp`, then `sdpb`; the work folder keeps `sdp/`, `sdp.ck/` and `sdpb_out/` with `--write`'s `solver`.

- **Precision.** `--precision` is sdpb's computing precision, rounded up to whole 64-bit limbs, and the check runs at exactly that precision. sdpb's `--precision` (`-p`) is therefore refused in `--solver-extra`.
- **Processes.** `--procs N` > 1 runs `mpirun -n N sdpb`; `pmp2sdp` runs alone.
  With `--solver-launch` the launcher goes before both programs and sets the processes itself, e.g. `--solver-launch="mpirun -n 8"`.
- **Extra options.** `--solver-extra=--stepLengthReduction=0.9`, for example; aggressive values (about 0.95 and above) can fail on hard problems.
  If an extra names an option SLICE also passes, the extra wins.
  That is how to change sdpb's initial matrix scale: SLICE gives `--initialMatrixScalePrimal/Dual=1e30` (sdpb's own default is `1e20`; the larger start removes a plateau of slow steps, about 25 % fewer inner iterations, optimum unchanged), and `--solver-extra="--initialMatrixScalePrimal=1e20 --initialMatrixScaleDual=1e20"` gives sdpb's.
  `--writeSolution LIST` adds files to the `y` and `z` that SLICE reads, as with scone (above); they land in `sdpb_out/`.
- **Error thresholds.** SLICE does not pass `--primalErrorThreshold` / `--dualErrorThreshold`, so sdpb's defaults (`1e-30`) apply. sdpb stops on the gap and both errors together, so a loose gap with tight error thresholds stays expensive: on a small test problem a `1e-3`, `1e-10`, `1e-15` schedule of gaps took 515 sdpb iterations against 273 for `1e-15` alone (the same optimum), and on a larger problem 67 % more outer iterations and 38 % more time.
  A schedule of gaps would pay with sdpb only if the error thresholds followed the gap.
- **Lower precision.** Running sdpb at 200 bits instead of 300 agreed to about 40 digits but saved only about 4 %: per-block overhead and MPI synchronization dominate the cost of the arithmetic.

### sdpb in a container (Singularity, Docker)

Give the container's command as the launcher: its words go before both `pmp2sdp` and `sdpb`, so both run inside the container.

```sh
sliceloop <problem_dir> --solver sdpb \
    --solver-launch="singularity exec --bind $PWD /path/to/sdpb_3.1.0.sif mpirun -n 8"
# docker:
#   --solver-launch="docker run --rm -v $PWD:$PWD -w $PWD sdpb:3.1.0 mpirun -n 8"
```

- The work folder must have the same absolute path inside the container (Singularity binds `$HOME` and `$PWD` by default; Docker needs `-v $PWD:$PWD -w $PWD`).
  Bind `$TMPDIR` too if the folder lives there.
- Only the launcher's first word (`singularity`, `docker`) has to exist on the host; SLICE checks it before loading the problem.
- Without `--solver-launch`, `--mpirun-bin` and `--pmp2sdp-bin` each take one program, so a container needs a wrapper script for each (one that runs `mpirun` in the container, used with `--procs` ≥ 2, and one that runs `pmp2sdp`).
