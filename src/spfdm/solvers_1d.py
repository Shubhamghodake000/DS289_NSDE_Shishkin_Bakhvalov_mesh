"""Finite-difference solvers for linear two-point boundary value problems

    -eps * u''(x) + b(x) * u'(x) + c(x) * u(x) = f(x),   0 < x < 1,
    u(0) = g0,  u(1) = g1,

on an arbitrary (non-uniform) mesh.

The diffusion term always uses the standard three-point formula for
non-uniform meshes.  The convection term can be discretised with one of

* ``"central"``  - (u_{i+1} - u_{i-1}) / (h_i + h_{i+1})
* ``"forward"``  - (u_{i+1} - u_i) / h_{i+1}
* ``"backward"`` - (u_i - u_{i-1}) / h_i
* ``"upwind"``   - backward where b >= 0, forward where b < 0
  (the simple upwind scheme; it yields an M-matrix and is the scheme
  for which Shishkin/Bakhvalov meshes give eps-uniform convergence)

The resulting tridiagonal system is assembled with vectorised NumPy and
solved in O(N) with a banded LU factorisation.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

SCHEMES = ("central", "upwind", "forward", "backward")


def assemble_tridiagonal(x, eps, b, c, f, scheme="upwind"):
    """Return ``(lower, diag, upper, rhs)`` for the interior equations.

    ``b``, ``c`` and ``f`` are arrays evaluated at the interior nodes
    ``x[1:-1]``.  Row ``k`` corresponds to node ``i = k + 1``.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
    h = np.diff(x)
    hl, hr = h[:-1], h[1:]  # h_i = x_i - x_{i-1}, h_{i+1} = x_{i+1} - x_i
    hbar = 0.5 * (hl + hr)

    # -eps u''
    lower = -eps / (hl * hbar)
    upper = -eps / (hr * hbar)
    diag = eps / (hl * hbar) + eps / (hr * hbar) + c

    # b u'
    if scheme == "central":
        lower = lower - b / (hl + hr)
        upper = upper + b / (hl + hr)
    else:
        if scheme == "backward":
            use_backward = np.ones_like(b, dtype=bool)
        elif scheme == "forward":
            use_backward = np.zeros_like(b, dtype=bool)
        else:  # upwind
            use_backward = b >= 0
        bb = np.where(use_backward, b, 0.0)
        bf = np.where(use_backward, 0.0, b)
        lower = lower - bb / hl
        diag = diag + bb / hl - bf / hr
        upper = upper + bf / hr

    return lower, diag, upper, np.array(f, dtype=float, copy=True)


def solve_bvp(x, eps, b, c, f, g0, g1, scheme="upwind"):
    """Solve the BVP on mesh ``x`` and return the nodal solution ``u``.

    ``b``, ``c``, ``f`` are callables of ``x`` (vectorised).
    """
    x = np.asarray(x, dtype=float)
    xi = x[1:-1]
    bi = _eval(b, xi)
    ci = _eval(c, xi)
    fi = _eval(f, xi)
    lower, diag, upper, rhs = assemble_tridiagonal(x, eps, bi, ci, fi, scheme)

    # move Dirichlet data to the right-hand side
    rhs[0] -= lower[0] * g0
    rhs[-1] -= upper[-1] * g1

    m = xi.size
    ab = np.zeros((3, m))
    ab[0, 1:] = upper[:-1]
    ab[1, :] = diag
    ab[2, :-1] = lower[1:]
    u_int = solve_banded((1, 1), ab, rhs)

    u = np.empty_like(x)
    u[0], u[-1] = g0, g1
    u[1:-1] = u_int
    return u


def _eval(fun, x):
    """Evaluate a coefficient that may be a callable or a constant."""
    val = fun(x) if callable(fun) else fun
    return np.broadcast_to(np.asarray(val, dtype=float), x.shape).copy()
