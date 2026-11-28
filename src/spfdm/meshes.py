"""Layer-adapted meshes on [0, 1]: uniform, Shishkin and Bakhvalov.

Every mesh generator returns ``N + 1`` strictly increasing nodes with
``x[0] == 0`` and ``x[-1] == 1``.

A layer is described by two things:

* its *location* - ``"left"`` (x = 0), ``"right"`` (x = 1), ``"both"``
  (x = 0 and x = 1) or ``"interior"`` (x = 1/2);
* its *width scale* ``a`` - the length over which the solution decays,
  e.g. ``a = eps / beta`` for an exponential layer ``exp(-beta * x / eps)``.

Both layer-adapted meshes are built from a one-sided version that refines
towards the origin of an interval ``[0, L]``; the two-sided and interior
versions are obtained by mirroring and shifting.

References
----------
* G. I. Shishkin, *Grid approximation of singularly perturbed elliptic and
  parabolic equations*, 1992.
* N. S. Bakhvalov, *Towards optimization of methods for solving boundary
  value problems in the presence of boundary layers*, 1969.
* T. Linss, *Layer-Adapted Meshes for Reaction-Convection-Diffusion
  Problems*, Lecture Notes in Mathematics 1985, Springer, 2010.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

MESH_TYPES = ("uniform", "shishkin", "bakhvalov")
LAYER_TYPES = ("left", "right", "both", "interior")


# --------------------------------------------------------------------------
# one-sided building blocks on [0, L], refined towards 0
# --------------------------------------------------------------------------
def shishkin_one_sided(n: int, a: float, sigma: float = 2.0, length: float = 1.0) -> np.ndarray:
    """Piecewise-uniform Shishkin mesh with ``n`` intervals on ``[0, length]``.

    Half of the intervals are placed uniformly in ``[0, tau]`` and the other
    half uniformly in ``[tau, length]``, with transition point

        tau = min(length / 2, sigma * a * ln(n)).
    """
    _check_n(n, even=True)
    tau = min(length / 2.0, sigma * a * np.log(n))
    half = n // 2
    fine = np.linspace(0.0, tau, half + 1)
    coarse = np.linspace(tau, length, n - half + 1)[1:]
    return np.concatenate([fine, coarse])


def bakhvalov_one_sided(
    n: int, a: float, sigma: float = 2.0, q: float = 0.5, length: float = 1.0
) -> np.ndarray:
    """Bakhvalov mesh with ``n`` intervals on ``[0, length]``.

    The nodes are ``x_i = phi(i / n)`` with the mesh-generating function

        chi(t) = -sigma * a * ln(1 - t / q),         0 <= t <= tau,
        phi(t) = chi(tau) + chi'(tau) * (t - tau),   tau <= t <= 1,

    where ``tau`` is chosen so that the tangent line hits ``(1, length)``;
    this makes ``phi`` continuously differentiable (the classical
    Bakhvalov construction).  When the layer is too wide for this
    construction (``sigma * a >= q * length``) the mesh is uniform.
    """
    _check_n(n)
    A = sigma * a
    t = np.arange(n + 1) / n
    if A >= q * length:
        return length * t

    def chi(s):
        return -A * np.log1p(-s / q)

    def dchi(s):
        return A / (q - s)

    def tangent_gap(s):
        return chi(s) + dchi(s) * (1.0 - s) - length

    tau = brentq(tangent_gap, 0.0, q * (1.0 - 1e-14), xtol=1e-15, maxiter=500)
    x = np.where(t <= tau, chi(np.minimum(t, tau)), chi(tau) + dchi(tau) * (t - tau))
    x[0], x[-1] = 0.0, length
    return x


# --------------------------------------------------------------------------
# public mesh API on [0, 1]
# --------------------------------------------------------------------------
def uniform_mesh(n: int) -> np.ndarray:
    """``n`` equal intervals on [0, 1]."""
    _check_n(n)
    return np.linspace(0.0, 1.0, n + 1)


def shishkin_mesh(n: int, a: float, layer: str = "left", sigma: float = 2.0) -> np.ndarray:
    """Shishkin mesh on [0, 1] for a layer of width scale ``a``."""
    return _assemble(shishkin_one_sided, n, a, layer, sigma=sigma)


def bakhvalov_mesh(
    n: int, a: float, layer: str = "left", sigma: float = 2.0, q: float = 0.5
) -> np.ndarray:
    """Bakhvalov mesh on [0, 1] for a layer of width scale ``a``."""
    return _assemble(bakhvalov_one_sided, n, a, layer, sigma=sigma, q=q)


def make_mesh(kind: str, n: int, a: float = 1.0, layer: str = "left", **params) -> np.ndarray:
    """Dispatch on ``kind`` in ``MESH_TYPES``."""
    if kind == "uniform":
        return uniform_mesh(n)
    if kind == "shishkin":
        return shishkin_mesh(n, a, layer, **params)
    if kind == "bakhvalov":
        return bakhvalov_mesh(n, a, layer, **params)
    raise ValueError(f"unknown mesh type {kind!r}; expected one of {MESH_TYPES}")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _assemble(one_sided, n: int, a: float, layer: str, **params) -> np.ndarray:
    if layer == "left":
        return one_sided(n, a, length=1.0, **params)
    if layer == "right":
        return (1.0 - one_sided(n, a, length=1.0, **params))[::-1]
    if layer in ("both", "interior"):
        _check_n(n, divisible_by=4 if one_sided is shishkin_one_sided else 2)
        half = one_sided(n // 2, a, length=0.5, **params)  # refined at 0, on [0, 1/2]
        if layer == "both":  # refine at 0 and at 1
            return np.concatenate([half, (1.0 - half)[::-1][1:]])
        # interior: refine at 1/2 from both sides
        left = (0.5 - half)[::-1]
        right = 0.5 + half[1:]
        return np.concatenate([left, right])
    raise ValueError(f"unknown layer type {layer!r}; expected one of {LAYER_TYPES}")


def _check_n(n: int, even: bool = False, divisible_by: int = 1) -> None:
    if int(n) != n or n < 2:
        raise ValueError(f"number of intervals must be an integer >= 2, got {n}")
    if even and n % 2:
        raise ValueError(f"number of intervals must be even, got {n}")
    if n % divisible_by:
        raise ValueError(f"number of intervals must be divisible by {divisible_by}, got {n}")
