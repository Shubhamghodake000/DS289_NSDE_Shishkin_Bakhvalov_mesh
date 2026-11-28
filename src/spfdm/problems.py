"""Model problems with known exact solutions.

1D (singularly perturbed two-point BVPs, parameter ``eps``)
-----------------------------------------------------------
* ``ode1`` - layer at x = 0          : -eps u'' - 2 u' = 0
* ``ode2`` - layers at x = 0 and 1   : -eps u'' + 2(2x - 1) u' + 4 u = 0
* ``ode3`` - interior layer at x = 1/2: -eps u'' - (x - 1/2) u' = 0

2D (unit square, Dirichlet data from the exact solution)
--------------------------------------------------------
* ``poisson_peak``    - -Lap u = f, Gaussian peak at the centre (parameter ``alpha``)
* ``poisson_corner``  - -Lap u = f, steep peak near the corner (0, 0) (parameter ``alpha``)
* ``cd_left``         - -eps Lap u - 2 u_x = f, boundary layer along x = 0
* ``cd_interior``     - -eps Lap u - (x - 1/2) u_x = f, interior layer along x = 1/2

The 2D convection-diffusion solutions are ``U(x) sin(pi y)`` where ``U`` is
the exact solution of the corresponding 1D problem, so they are *exact*
(method of manufactured solutions) rather than asymptotic approximations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.special import erf

from .meshes import make_mesh

Array = np.ndarray


# ==========================================================================
# 1D
# ==========================================================================
@dataclass(frozen=True)
class Problem1D:
    key: str
    title: str
    equation: str  # LaTeX
    b: Callable[[Array, float], Array]
    c: Callable[[Array, float], Array]
    f: Callable[[Array, float], Array]
    exact: Callable[[Array, float], Array]
    g0: float
    g1: float
    layer: str
    layer_scale: Callable[[float], float]

    def mesh(self, kind: str, n: int, eps: float, **params) -> Array:
        return make_mesh(kind, n, self.layer_scale(eps), self.layer, **params)


def _u_ode1(x, eps):
    # (exp(-2x/eps) - exp(-2/eps)) / (1 - exp(-2/eps)), written to avoid overflow
    e1 = np.exp(-2.0 / eps)
    return (np.exp(-2.0 * x / eps) - e1) / (1.0 - e1)


def _u_ode2(x, eps):
    return np.exp(-2.0 * x * (1.0 - x) / eps)


def _u_ode3(x, eps):
    s = np.sqrt(2.0 * eps)
    return 0.5 - erf((x - 0.5) / s) / (2.0 * erf(0.5 / s))


_zero = lambda x, eps: np.zeros_like(x)  # noqa: E731

ODE1 = Problem1D(
    key="ode1",
    title="Boundary layer at x = 0",
    equation=r"-\varepsilon u'' - 2u' = 0,\quad u(0)=1,\ u(1)=0",
    b=lambda x, eps: -2.0 * np.ones_like(x),
    c=_zero,
    f=_zero,
    exact=_u_ode1,
    g0=1.0,
    g1=0.0,
    layer="left",
    layer_scale=lambda eps: eps / 2.0,
)

ODE2 = Problem1D(
    key="ode2",
    title="Boundary layers at x = 0 and x = 1",
    equation=r"-\varepsilon u'' + 2(2x-1)u' + 4u = 0,\quad u(0)=u(1)=1",
    b=lambda x, eps: 2.0 * (2.0 * x - 1.0),
    c=lambda x, eps: 4.0 * np.ones_like(x),
    f=_zero,
    exact=_u_ode2,
    g0=1.0,
    g1=1.0,
    layer="both",
    layer_scale=lambda eps: eps / 2.0,
)

ODE3 = Problem1D(
    key="ode3",
    title="Interior (turning-point) layer at x = 1/2",
    equation=r"-\varepsilon u'' - (x-\tfrac12)u' = 0,\quad u(0)=1,\ u(1)=0",
    b=lambda x, eps: 0.5 - x,
    c=_zero,
    f=_zero,
    exact=_u_ode3,
    g0=1.0,
    g1=0.0,
    layer="interior",
    layer_scale=lambda eps: np.sqrt(eps),  # erf layer has width O(sqrt(eps))
)

PROBLEMS_1D = {p.key: p for p in (ODE1, ODE2, ODE3)}


# ==========================================================================
# 2D
# ==========================================================================
@dataclass(frozen=True)
class Problem2D:
    key: str
    title: str
    equation: str  # LaTeX
    param: str  # "eps" or "alpha"
    k: Callable[[float], float]
    b1: Callable[[Array, Array, float], Array]
    b2: Callable[[Array, Array, float], Array]
    c: Callable[[Array, Array, float], Array]
    f: Callable[[Array, Array, float], Array]
    exact: Callable[[Array, Array, float], Array]
    x_layer: str | None
    y_layer: str | None
    layer_scale: Callable[[float], float]
    default_params: tuple = field(default_factory=tuple)

    def mesh(self, kind: str, n: int, p: float, **params) -> tuple[Array, Array]:
        a = self.layer_scale(p)
        x = make_mesh(kind if self.x_layer else "uniform", n, a, self.x_layer or "left", **params)
        y = make_mesh(kind if self.y_layer else "uniform", n, a, self.y_layer or "left", **params)
        return x, y


_zero2 = lambda X, Y, p: np.zeros_like(X)  # noqa: E731


# --- Gaussian peak at the centre -------------------------------------------
def _u_peak(X, Y, alpha):
    return np.exp(-alpha * ((X - 0.5) ** 2 + (Y - 0.5) ** 2))


def _f_peak(X, Y, alpha):
    r2 = (X - 0.5) ** 2 + (Y - 0.5) ** 2
    return 4.0 * alpha * (1.0 - alpha * r2) * np.exp(-alpha * r2)


# --- peak near the corner (0, 0) -------------------------------------------
def _corner_amplitude(alpha):
    # x(1-x) e^{-alpha x^2} peaks at about e^{-1/2} / sqrt(2 alpha); this factor
    # normalises the 2D peak to roughly 1 so that absolute errors are meaningful
    return 2.0 * np.e * alpha


def _u_corner(X, Y, alpha):
    return _corner_amplitude(alpha) * X * (1 - X) * Y * (1 - Y) * np.exp(-alpha * (X**2 + Y**2))


def _f_corner(X, Y, alpha):
    """-Laplacian of ``_u_corner`` (derived by hand, verified in the tests).

    With p(s) = s(1 - s) and E = exp(-alpha (x^2 + y^2)), up to the amplitude:
        u_xx = p(y) E [p''(x) - 2 alpha p(x) - 4 alpha x p'(x) + 4 alpha^2 x^2 p(x)]
    """
    E = _corner_amplitude(alpha) * np.exp(-alpha * (X**2 + Y**2))

    def second(s):  # bracket term for one direction
        p, dp, d2p = s * (1 - s), 1 - 2 * s, -2.0
        return d2p - 2 * alpha * p - 4 * alpha * s * dp + 4 * alpha**2 * s**2 * p

    uxx = Y * (1 - Y) * E * second(X)
    uyy = X * (1 - X) * E * second(Y)
    return -(uxx + uyy)


# --- convection-diffusion, manufactured from the 1D solutions --------------
def _sin_y(Y):
    return np.sin(np.pi * Y)


POISSON_PEAK = Problem2D(
    key="poisson_peak",
    title="Poisson: Gaussian peak at the centre",
    equation=r"-\Delta u = f,\quad u = e^{-\alpha((x-\frac12)^2+(y-\frac12)^2)}",
    param="alpha",
    k=lambda alpha: 1.0,
    b1=_zero2,
    b2=_zero2,
    c=_zero2,
    f=_f_peak,
    exact=_u_peak,
    x_layer="interior",
    y_layer="interior",
    layer_scale=lambda alpha: 1.0 / np.sqrt(alpha),
    default_params=(1e1, 1e2, 1e3, 1e4),
)

POISSON_CORNER = Problem2D(
    key="poisson_corner",
    title="Poisson: steep peak near the corner (0, 0)",
    equation=r"-\Delta u = f,\quad u = 2e\alpha\,x(1-x)\,y(1-y)\,e^{-\alpha(x^2+y^2)}",
    param="alpha",
    k=lambda alpha: 1.0,
    b1=_zero2,
    b2=_zero2,
    c=_zero2,
    f=_f_corner,
    exact=_u_corner,
    x_layer="left",
    y_layer="left",
    layer_scale=lambda alpha: 1.0 / np.sqrt(alpha),
    default_params=(1e1, 1e2, 1e3, 1e4),
)

CD_LEFT = Problem2D(
    key="cd_left",
    title="Convection-diffusion: boundary layer along x = 0",
    equation=r"-\varepsilon\Delta u - 2u_x = f,\quad u = U_1(x)\sin(\pi y)",
    param="eps",
    k=lambda eps: eps,
    b1=lambda X, Y, eps: -2.0 * np.ones_like(X),
    b2=_zero2,
    c=_zero2,
    f=lambda X, Y, eps: eps * np.pi**2 * _u_ode1(X, eps) * _sin_y(Y),
    exact=lambda X, Y, eps: _u_ode1(X, eps) * _sin_y(Y),
    x_layer="left",
    y_layer=None,
    layer_scale=lambda eps: eps / 2.0,
    default_params=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6),
)

CD_INTERIOR = Problem2D(
    key="cd_interior",
    title="Convection-diffusion: interior layer along x = 1/2",
    equation=r"-\varepsilon\Delta u - (x-\tfrac12)u_x = f,\quad u = U_3(x)\sin(\pi y)",
    param="eps",
    k=lambda eps: eps,
    b1=lambda X, Y, eps: 0.5 - X,
    b2=_zero2,
    c=_zero2,
    f=lambda X, Y, eps: eps * np.pi**2 * _u_ode3(X, eps) * _sin_y(Y),
    exact=lambda X, Y, eps: _u_ode3(X, eps) * _sin_y(Y),
    x_layer="interior",
    y_layer=None,
    layer_scale=lambda eps: np.sqrt(eps),
    default_params=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6),
)

PROBLEMS_2D = {p.key: p for p in (POISSON_PEAK, POISSON_CORNER, CD_LEFT, CD_INTERIOR)}
