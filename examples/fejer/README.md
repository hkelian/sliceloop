# Fejér's cosine problem

How large can the first coefficient of a nonnegative cosine polynomial be?

$$
\text{maximize } a_1 \quad \text{subject to} \quad
p(x) = 1 + a_1 \cos x + a_2 \cos 2x + \dots + a_K \cos Kx \ \ge 0
\quad \forall x \in [0, \pi].
$$

The answer is known exactly: $a_1^* = 2\cos\big(\pi/(K+2)\big)$ (Fejér, Egerváry and Szász), so a run can be checked to many digits.
The functions $\cos kx$ are not polynomials in $x$; SLICE imposes $p(x_k) \ge 0$ on a uniform grid of $[0, \pi]$, starting cold from $4K+1$ evenly spread points.
Its generator needs mpmath (`pip install mpmath`, or the `dev` extra).

```sh
cd examples/fejer
python3 make_problem.py                       # K = 4, 1000 points; writes problem/
sliceloop problem --work-dir work --precision 256
```

Expected: 8 outer iterations and an optimum of 1.7320529…, just above the exact $2\cos(\pi/6) = \sqrt3 = 1.7320508\ldots$ The grid imposes fewer constraints than the whole interval, so its optimum is a little higher, and the excess shrinks as the grid gets denser (`--grid N`):

| grid points | optimum | above $\sqrt3$ | outer iterations |
|---|---|---|---|
| 100 | 1.7322689 | 2.2 × 10⁻⁴ | 4 |
| 1000 | 1.7320529 | 2.1 × 10⁻⁶ | 8 |
| 10000 | 1.73205083 | 2.1 × 10⁻⁸ | 11 |

The excess falls as the square of the spacing: the optimal $p(x)$ touches zero at $x = \pi/2$ and $5\pi/6$, generally between two grid points, and `binding_points.json` holds the grid points around these two contacts.
A real problem would put more points where contacts are expected.
`--K` changes the degree; the exact answer holds for every $K$.

## The iterations

![The outer iterations of the default run](iterations.png)

Each panel is one outer iteration: $p(x)$ at that iteration's coefficients, the grid points imposed in its solve (filled), the tips the check then adds (red circles) and the points pruned after it (crosses); the grid is the row of ticks along the bottom, and an inset zooms on the most negative dip when it is too small to see.
The two dips are found at once; what takes eight iterations is closing them, tip by tip, from $-1.6 \times 10^{-2}$ to $-10^{-5}$.

With `--fill-negative-regions 20` the third check adds both violated regions whole, and the run ends after 4 iterations instead of 8, at the same optimum, with 39 points imposed instead of 10:

![The same run with --fill-negative-regions 20](iterations_fill20.png)

Made with [../plot_iterations.py](../plot_iterations.py) (needs matplotlib), which runs the problem itself:

```sh
python3 ../plot_iterations.py problem iterations.png --ymax 1
python3 ../plot_iterations.py problem iterations_fill20.png --ymax 1 --fill 20
```
