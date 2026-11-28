"""Five-point finite-difference solver on tensor-product meshes of the unit square

    -k * (u_xx + u_yy) + b1(x, y) * u_x + b2(x, y) * u_y + c(x, y) * u = f(x, y)

with Dirichlet data ``u = g`` on the boundary.

Every first derivative is discretised exactly like the 1D solver in
:mod:`spfdm.solvers_1d` (central / upwind / forward / backward), and the
sparse matrix is assembled with array operations - no Python loops over
grid points.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .solvers_1d import SCHEMES


def _directional_coeffs(h, coef_diff, b, scheme):
    """Neighbour/centre weights for ``-coef_diff * u'' + b * u'`` along one axis.

    ``h`` is the 1D spacing vector of the axis, ``b`` the convection
    coefficient broadcast to the interior grid (last axis = this axis).
    Returns ``(minus, centre, plus)`` arrays.
    """
    hl, hr = h[:-1], h[1:]
    hbar = 0.5 * (hl + hr)
    minus = -coef_diff / (hl * hbar) + 0.0 * b
    plus = -coef_diff / (hr * hbar) + 0.0 * b
    centre = coef_diff / (hl * hbar) + coef_diff / (hr * hbar) + 0.0 * b

    if scheme == "central":
        minus = minus - b / (hl + hr)
        plus = plus + b / (hl + hr)
        return minus, centre, plus

    if scheme == "backward":
        use_backward = np.ones_like(b, dtype=bool)
    elif scheme == "forward":
        use_backward = np.zeros_like(b, dtype=bool)
    else:  # upwind
        use_backward = b >= 0
    bb = np.where(use_backward, b, 0.0)
    bf = np.where(use_backward, 0.0, b)
    return minus - bb / hl, centre + bb / hl - bf / hr, plus + bf / hr


def solve_pde(x, y, k, b1, b2, c, f, g, scheme="upwind"):
    """Solve on the tensor mesh ``x`` (columns) by ``y`` (rows).

    Parameters
    ----------
    x, y : 1D arrays of mesh nodes on [0, 1] including both end points.
    k : float, diffusion coefficient.
    b1, b2, c, f : callables ``fun(X, Y)`` (or constants).
    g : callable ``g(X, Y)`` giving the Dirichlet boundary values.
    scheme : one of ``SCHEMES``.

    Returns
    -------
    U : array of shape ``(len(y), len(x))`` with ``U[j, i] = u(x_i, y_j)``.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X, Y = np.meshgrid(x, y)
    U = np.zeros_like(X)

    # boundary values
    G = _eval(g, X, Y)
    U[0, :], U[-1, :], U[:, 0], U[:, -1] = G[0, :], G[-1, :], G[:, 0], G[:, -1]

    Xi, Yi = X[1:-1, 1:-1], Y[1:-1, 1:-1]
    my, mx = Xi.shape
    B1 = _eval(b1, Xi, Yi)
    B2 = _eval(b2, Xi, Yi)
    C = _eval(c, Xi, Yi)
    F = _eval(f, Xi, Yi)

    west, cx, east = _directional_coeffs(np.diff(x), k, B1, scheme)
    # y-direction: work on transposed arrays so the axis is last
    south_t, cy_t, north_t = _directional_coeffs(np.diff(y), k, B2.T, scheme)
    south, cy, north = south_t.T, cy_t.T, north_t.T
    centre = cx + cy + C

    # Dirichlet contributions -> right-hand side
    rhs = F.copy()
    rhs[:, 0] -= west[:, 0] * U[1:-1, 0]
    rhs[:, -1] -= east[:, -1] * U[1:-1, -1]
    rhs[0, :] -= south[0, :] * U[0, 1:-1]
    rhs[-1, :] -= north[-1, :] * U[-1, 1:-1]

    idx = np.arange(mx * my).reshape(my, mx)
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [centre.ravel()]
    for coef, sl_self, sl_nb in (
        (west, np.s_[:, 1:], np.s_[:, :-1]),
        (east, np.s_[:, :-1], np.s_[:, 1:]),
        (south, np.s_[1:, :], np.s_[:-1, :]),
        (north, np.s_[:-1, :], np.s_[1:, :]),
    ):
        rows.append(idx[sl_self].ravel())
        cols.append(idx[sl_nb].ravel())
        vals.append(coef[sl_self].ravel())

    A = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(mx * my, mx * my),
    )
    U[1:-1, 1:-1] = spsolve(A, rhs.ravel()).reshape(my, mx)
    return U


def _eval(fun, X, Y):
    val = fun(X, Y) if callable(fun) else fun
    return np.broadcast_to(np.asarray(val, dtype=float), X.shape).copy()
