# Shishkin and Bakhvalov Meshes for Singularly Perturbed Problems

Finite-difference solvers on **layer-adapted meshes** for convection-diffusion
and reaction-diffusion problems whose solutions contain very thin boundary or
interior layers. The project compares the **uniform**, **Shishkin** and
**Bakhvalov** meshes with **upwind** and **central** difference schemes on three
ODEs and four 2D PDEs with known exact solutions.

![Mesh node distributions](results/figures/mesh_distribution.png)

## The problem

When a small parameter $0 < \varepsilon \ll 1$ multiplies the highest
derivative, for example

$$-\varepsilon u'' + b(x)\,u' + c(x)\,u = f(x),$$

the solution changes by $O(1)$ over a region of width $O(\varepsilon)$.
A uniform mesh with $N$ intervals cannot resolve that region unless
$N \gtrsim 1/\varepsilon$, and central differences produce wild oscillations.

Layer-adapted meshes concentrate nodes inside the layer:

- **Shishkin mesh** – piecewise uniform. Half of the intervals go into
  $[0, \tau]$ with $\tau = \min\{\tfrac12,\ \sigma\,a\ln N\}$, where $a$ is the
  layer width scale, and the other half go into $[\tau, 1]$.
- **Bakhvalov mesh** – graded. It uses $x = -\sigma a \ln(1 - t/q)$ inside the
  layer, continued by its tangent line through $(1, 1)$, so the mesh function
  is $C^1$.

The goal is **ε-uniform convergence**: the error bound must not depend on
$\varepsilon$. The plots and tables therefore report the error maximised over
all tested ε (from $10^{-2}$ to $10^{-8}$),

$$E^N = \max_{\varepsilon}\ \max_i\ |u(x_i) - u_i^N|.$$

## Model problems

All problems have exact solutions, so every error reported here is a true error.

| Key | Equation | Exact solution | Layer |
|---|---|---|---|
| `ode1` | $-\varepsilon u'' - 2u' = 0$, $u(0)=1,\ u(1)=0$ | $\dfrac{e^{-2x/\varepsilon}-e^{-2/\varepsilon}}{1-e^{-2/\varepsilon}}$ | $x=0$ |
| `ode2` | $-\varepsilon u'' + 2(2x-1)u' + 4u = 0$, $u(0)=u(1)=1$ | $e^{-2x(1-x)/\varepsilon}$ | $x=0$ and $x=1$ |
| `ode3` | $-\varepsilon u'' - (x-\tfrac12)u' = 0$, $u(0)=1,\ u(1)=0$ | $\tfrac12 - \dfrac{\operatorname{erf}((x-\frac12)/\sqrt{2\varepsilon})}{2\operatorname{erf}(1/(2\sqrt{2\varepsilon}))}$ | $x=\tfrac12$, width $O(\sqrt\varepsilon)$ |
| `poisson_peak` | $-\Delta u = f$ | $e^{-\alpha((x-\frac12)^2+(y-\frac12)^2)}$ | peak at the centre |
| `poisson_corner` | $-\Delta u = f$ | $2e\alpha\,x(1-x)\,y(1-y)\,e^{-\alpha(x^2+y^2)}$ | peak near $(0,0)$ |
| `cd_left` | $-\varepsilon\Delta u - 2u_x = f$ | $U_1(x)\sin\pi y$ | along $x=0$ |
| `cd_interior` | $-\varepsilon\Delta u - (x-\tfrac12)u_x = f$ | $U_3(x)\sin\pi y$ | along $x=\tfrac12$ |

$U_1$ and $U_3$ are the exact solutions of `ode1` and `ode3`. The 2D
convection-diffusion problems use $f = \varepsilon\pi^2 u$, which makes
$U(x)\sin\pi y$ an exact solution (method of manufactured solutions).

## Results

### 1D: ε-uniform error versus N

![ODE convergence](results/figures/ode_convergence.png)

The ε-uniform error $E^N$ for `ode1`, over ε = 1e-2 … 1e-8:

| Mesh / scheme | N = 64 | N = 256 | N = 1024 | Observed order |
|---|---|---|---|---|
| Uniform / central | 2.4e+04 | 1.5e+03 | 9.5e+01 | diverges |
| Uniform / upwind | 2.0e-01 | 1.1e-01 | 2.0e-01 | no convergence |
| Shishkin / upwind | 4.4e-02 | 1.5e-02 | 4.9e-03 | $\approx N^{-1}\ln N$ |
| Bakhvalov / upwind | 3.3e-02 | 8.0e-03 | 2.0e-03 | $N^{-1}$ |
| Shishkin / central | 2.2e-03 | 2.4e-04 | 2.3e-05 | $\approx (N^{-1}\ln N)^2$ |
| Bakhvalov / central | 1.1e-03 | 7.1e-05 | 4.3e-06 | $N^{-2}$ |

These observed orders match the classical theory (see Linß, 2010):

- The uniform mesh is not ε-uniform with either scheme.
- Shishkin meshes lose a logarithmic factor.
- Bakhvalov meshes achieve the optimal rate.

The full tables for every problem are in
[`results/tables/summary.md`](results/tables/summary.md), and every individual
run is in `results/tables/*_errors.csv`.

![ODE solutions](results/figures/ode_solutions.png)

### 2D

![PDE convergence](results/figures/pde_convergence.png)

![PDE solutions with mesh](results/figures/pde_solutions.png)

## Repository layout

```
├── src/spfdm/
│   ├── meshes.py        uniform / Shishkin / Bakhvalov meshes for left, right, both-end and interior layers
│   ├── solvers_1d.py    tridiagonal FD assembly (central, upwind, forward, backward) + banded O(N) solve
│   ├── solvers_2d.py    vectorised sparse 5-point scheme on tensor-product meshes
│   ├── problems.py      the 7 model problems with exact solutions
│   ├── analysis.py      convergence studies, observed rates, ε-uniform error tables
│   └── plotting.py      the figures in results/figures
├── scripts/run_experiments.py   regenerates every figure and table
├── tests/               166 tests: mesh validity, exactness of solutions, convergence orders
└── results/             generated figures (PNG) and tables (CSV, Markdown)
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/run_experiments.py           # all figures and tables (about 1 minute)
python scripts/run_experiments.py --quick   # small grids, a few seconds
python -m pytest                            # run the test suite
```

You can also install the package with `pip install -e .` and use it directly:

```python
from spfdm import PROBLEMS_1D, solve_1d, error_norms

x, u, u_exact = solve_1d(PROBLEMS_1D["ode1"], n=128, eps=1e-6, mesh="bakhvalov", scheme="upwind")
print(error_norms(u, u_exact))   # {'max_error': ..., 'rms_error': ...}
```

## Changes from the original notebooks

This code consolidates 11 exploratory notebooks. Reviewing them turned up
several issues, which are fixed here:

- **ODE 2 central scheme:** the convection term was divided by
  $2(h_i + h_{i+1})$ instead of $h_i + h_{i+1}$, which halved the convection,
  so the central-scheme errors were wrong.
- **ODE 2 exact solution:** $e^{-2x(1-x)/\varepsilon}$ was labelled an
  approximation. Substituting it into the equation shows it is exact.
- **ODE 1 Shishkin parameter:** the solver passed `k=1.0` while the mesh
  function defaulted to `k=2.0`, so the parameter actually used was not the
  one documented.
- **Interior-layer meshes:** the turning-point layer of ODE 3 has width
  $O(\sqrt\varepsilon)$, not $O(\varepsilon)$. Meshes sized with
  $\varepsilon\ln N$ left part of the layer on the coarse mesh for small ε.
- **Corner-peak Poisson source term:** in the $p''$ term of the Laplacian,
  $\partial_{xx}[x(1-x)]$ was coded as $+2$ instead of $-2$, and the
  exponential factor was multiplied in twice. Both are corrected, and the
  source is now verified against the exact solution in the tests.
- **Centre-peak Poisson boundary conditions:** zero Dirichlet data was imposed
  although the exact solution is not zero on the boundary. Exact boundary
  values are now used.
- **2D convection-diffusion "exact" solutions:** the old ones were heuristic
  approximations, and in `pde5` the mesh was refined at the inflow side, away
  from the layer. They are replaced by exact manufactured solutions.
- **Robustness:** the `1e-10 * I` regularisation and the bare `except:` blocks
  are removed. Failures now surface instead of being hidden.
- **Speed:** the 1D dense $O(N^3)$ solve is replaced by a banded $O(N)$ solve,
  which is 21× faster at N = 512, 107× at N = 1024 and 2500× at N = 4096.
  The Python loops that assembled the 2D matrices are replaced by array
  operations. A complete 1D study (882 solves, N up to 1024) now runs in about
  1.5 s.

## References

- N. S. Bakhvalov, *Towards optimization of methods for solving boundary value
  problems in the presence of boundary layers*, Zh. Vychisl. Mat. i Mat. Fiz.
  9 (1969).
- G. I. Shishkin, *Grid Approximation of Singularly Perturbed Elliptic and
  Parabolic Equations*, Ural Branch of the Russian Academy of Sciences (1992).
- H.-G. Roos, M. Stynes, L. Tobiska, *Robust Numerical Methods for Singularly
  Perturbed Differential Equations*, 2nd ed., Springer (2008).
- T. Linß, *Layer-Adapted Meshes for Reaction-Convection-Diffusion Problems*,
  Lecture Notes in Mathematics 1985, Springer (2010).

## License

MIT – see [LICENSE](LICENSE).
