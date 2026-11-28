import numpy as np
import pytest

from spfdm.analysis import convergence_study_1d, solve_1d, solve_2d
from spfdm.problems import PROBLEMS_1D, PROBLEMS_2D
from spfdm.solvers_1d import assemble_tridiagonal

EPS = [1e-2, 1e-4, 1e-6, 1e-8]


# --------------------------------------------------------------------------
# the "exact" solutions really are exact
# --------------------------------------------------------------------------
@pytest.mark.parametrize("key", PROBLEMS_1D)
def test_1d_exact_solution_satisfies_ode(key):
    p = PROBLEMS_1D[key]
    eps = 0.05  # moderate eps so finite differences of u are accurate
    x = np.linspace(0.02, 0.98, 200)
    d = 1e-4
    u = lambda s: p.exact(s, eps)  # noqa: E731
    du = (u(x + d) - u(x - d)) / (2 * d)
    d2u = (u(x + d) - 2 * u(x) + u(x - d)) / d**2
    terms = [-eps * d2u, p.b(x, eps) * du, p.c(x, eps) * u(x), -p.f(x, eps)]
    residual = sum(terms)
    # relative to the size of the individual terms (FD truncation is O(d^2 u''''))
    scale = np.max(np.abs(terms), axis=0) + 1e-300
    assert np.max(np.abs(residual) / scale) < 1e-5
    assert p.exact(np.array([0.0]), eps)[0] == pytest.approx(p.g0)
    assert p.exact(np.array([1.0]), eps)[0] == pytest.approx(p.g1, abs=1e-12)


@pytest.mark.parametrize("key", PROBLEMS_2D)
def test_2d_source_term_matches_exact_solution(key):
    p = PROBLEMS_2D[key]
    par = 50.0 if p.param == "alpha" else 0.05
    g = np.linspace(0.05, 0.95, 40)
    X, Y = np.meshgrid(g, g)
    d = 1e-4
    u = lambda A, B: p.exact(A, B, par)  # noqa: E731
    lap = (u(X + d, Y) + u(X - d, Y) + u(X, Y + d) + u(X, Y - d) - 4 * u(X, Y)) / d**2
    ux = (u(X + d, Y) - u(X - d, Y)) / (2 * d)
    uy = (u(X, Y + d) - u(X, Y - d)) / (2 * d)
    lhs = -p.k(par) * lap + p.b1(X, Y, par) * ux + p.b2(X, Y, par) * uy + p.c(X, Y, par) * u(X, Y)
    scale = max(1.0, np.max(np.abs(p.f(X, Y, par))))
    assert np.max(np.abs(lhs - p.f(X, Y, par))) / scale < 1e-4


# --------------------------------------------------------------------------
# solver correctness
# --------------------------------------------------------------------------
def test_banded_solver_matches_dense_solve():
    p = PROBLEMS_1D["ode2"]
    eps, n = 1e-3, 64
    x, u, _ = solve_1d(p, n, eps, "shishkin", "upwind")
    lo, di, up, rhs = assemble_tridiagonal(x, eps, p.b(x[1:-1], eps), p.c(x[1:-1], eps),
                                           p.f(x[1:-1], eps), "upwind")
    A = np.diag(di) + np.diag(lo[1:], -1) + np.diag(up[:-1], 1)
    rhs[0] -= lo[0] * p.g0
    rhs[-1] -= up[-1] * p.g1
    np.testing.assert_allclose(np.linalg.solve(A, rhs), u[1:-1], rtol=1e-10, atol=1e-12)


def test_upwind_matrix_is_m_matrix():
    """Simple upwinding gives non-positive off-diagonals and diagonal dominance."""
    p = PROBLEMS_1D["ode3"]
    eps = 1e-6
    x = p.mesh("bakhvalov", 128, eps)
    lo, di, up, _ = assemble_tridiagonal(x, eps, p.b(x[1:-1], eps), p.c(x[1:-1], eps),
                                         p.f(x[1:-1], eps), "upwind")
    assert np.all(lo <= 0) and np.all(up <= 0)
    assert np.all(di + lo + up >= -1e-9)


def _uniform_rate(df, mesh, scheme):
    e = df[(df["mesh"] == mesh) & (df["scheme"] == scheme)].groupby("N")["max_error"].max()
    return np.log2(e.values[-2] / e.values[-1]), e.values[-1]


@pytest.mark.parametrize("key", PROBLEMS_1D)
def test_eps_uniform_convergence_1d(key):
    """Theory: upwind is eps-uniformly O(N^-1) on Bakhvalov and O(N^-1 ln N) on Shishkin."""
    df = convergence_study_1d(PROBLEMS_1D[key], EPS, [128, 256, 512],
                              meshes=("shishkin", "bakhvalov"), schemes=("upwind",))
    rate_b, err_b = _uniform_rate(df, "bakhvalov", "upwind")
    rate_s, err_s = _uniform_rate(df, "shishkin", "upwind")
    assert rate_b > 0.9 and err_b < 1e-2
    assert rate_s > 0.7 and err_s < 2e-2


def test_central_scheme_on_uniform_mesh_is_not_eps_uniform():
    df = convergence_study_1d(PROBLEMS_1D["ode1"], EPS, [64, 128],
                              meshes=("uniform",), schemes=("central",))
    assert df["max_error"].max() > 1.0  # oscillations blow up for eps << h


def test_poisson_is_second_order_on_uniform_mesh():
    p = PROBLEMS_2D["poisson_peak"]
    errs = [np.abs(np.subtract(*solve_2d(p, n, 10.0, "uniform", "central")[2:])).max()
            for n in (16, 32, 64)]
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(rates > 1.8)


def test_2d_reduces_to_1d_profile():
    """cd_left is U1(x) sin(pi y): the 2D upwind error stays close to the 1D one."""
    eps, n = 1e-4, 64
    _, _, U, Ue = solve_2d(PROBLEMS_2D["cd_left"], n, eps, "bakhvalov", "upwind")
    _, u, ue = solve_1d(PROBLEMS_1D["ode1"], n, eps, "bakhvalov", "upwind")
    assert np.abs(U - Ue).max() < 2 * np.abs(u - ue).max()
