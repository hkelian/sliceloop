# A Bessel positivity problem

$$
\text{maximize } z_1 \quad \text{subject to} \quad
1 + z_1 J_0(x) + z_2 J_0(2x) + \dots + z_K J_0(Kx) \ \ge 0
\quad \forall x \in [0, X].
$$

No change of variable turns the Bessel functions $J_0(kx)$ into polynomials, so the constraint can only be imposed at points: SLICE imposes it on a uniform grid of $[0, X]$, starting cold from $4K+1$ evenly spread points.
Its generator needs mpmath (`pip install mpmath`, or the `dev` extra).

```sh
cd examples/bessel
python3 make_problem.py                       # K = 4, 2000 points on [0, 40]; writes problem/
sliceloop problem --work-dir work --precision 256
```

Expected: 9 outer iterations and an optimum of 3.3025087.
The solution touches zero near $x \approx 3.9$ and $5.0$, where the binding points of `binding_points.json` sit.

**Why $X = 40$ is enough.** Since $|J_0(x)| \le \sqrt{2/(\pi x)}$, with the optimal $z$ the sum $\sum_k z_k J_0(kx)$ cannot reach $-1$ beyond $x \approx 20$: the constraint holds there by itself, so $[0, 40]$ gives the problem on $[0, \infty)$.
Extending the same grid to $[0, 80]$ or $[0, 160]$ changes the optimum by less than $10^{-15}$.
(On $[0, \infty)$ in general, one would map it to a finite interval and impose the point at infinity as a constant block.)

**An exact check.** With one term, `--K 1`, the optimum is $1/|J_0(j_{1,1})| = 2.4828719\ldots$, where $j_{1,1} = 3.8317\ldots$ is the first zero of $J_1$ and $J_0$ is smallest.
On the grid the optimum is a little higher, and closer as the grid gets denser (`--grid N`, on $[0, 40]$):

| grid points | optimum | above exact | outer iterations |
|---|---|---|---|
| 100 | 2.5318753 | 4.9 × 10⁻² | 2 |
| 1000 | 2.4830547 | 1.8 × 10⁻⁴ | 2 |
| 10000 | 2.4828725 | 5.7 × 10⁻⁷ | 2 |

## The iterations

![The outer iterations of the default run](iterations.png)

Each panel is one outer iteration: the constraint at that iteration's $z$, the grid points imposed in its solve (filled), the tips the check then adds (red circles) and the points pruned after it (crosses); the grid is the row of ticks along the bottom, and an inset zooms on the most negative dip when it is too small to see.
The first solves overshoot and the constraint dips below zero all along $[0, 40]$; once those tips are imposed, everything beyond $x \approx 6$ goes slack and is pruned, and the run ends on the two contacts.

With `--fill-negative-regions 20` the run ends after 6 iterations instead of 9, at the same optimum, with 44 points imposed instead of 9:

![The same run with --fill-negative-regions 20](iterations_fill20.png)

Made with [../plot_iterations.py](../plot_iterations.py) (needs matplotlib), which runs the problem itself:

```sh
python3 ../plot_iterations.py problem iterations.png --ymax 3
python3 ../plot_iterations.py problem iterations_fill20.png --ymax 3 --fill 20
```
