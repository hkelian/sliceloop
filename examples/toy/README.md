# Toy example (smoke test)

The outer_limits toy problem, $f_1 = 1 + x^4$, $f_2 = x^2 + x^4/12$, with one sampled block of 20 grid points.
Needs scone (on `PATH`, or give `--solver-bin`), or `sdpb` and `pmp2sdp` on `PATH` with `--solver sdpb`.
Its generator needs mpmath (`pip install mpmath`, or the `dev` extra).

```sh
cd examples/toy
python3 make_problem.py                     # writes problem/
sliceloop problem --work-dir work --precision 200 \
    --duality-gap 1e-30 --k-add-per-block 3
```

Expected, with either solver: 3 outer iterations, final `dualObjective` ≈ 1.84028… (the binding-constraint value at the grid point closest to the true optimum at $x \approx 1.0425$).

`make_problem_mathematica.wl` writes the same problem into `problem_mma/` through `wolfram/SliceWrite.wl`:

```sh
wolframscript -file make_problem_mathematica.wl
```
