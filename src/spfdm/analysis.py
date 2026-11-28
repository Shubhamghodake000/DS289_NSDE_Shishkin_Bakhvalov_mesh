"""Convergence studies: run solvers over (mesh, scheme, parameter, N) and tabulate errors."""

from __future__ import annotations

import time
from itertools import product

import numpy as np
import pandas as pd

from .meshes import MESH_TYPES
from .problems import Problem1D, Problem2D
from .solvers_1d import solve_bvp
from .solvers_2d import solve_pde


# --------------------------------------------------------------------------
# single solves
# --------------------------------------------------------------------------
def solve_1d(problem: Problem1D, n: int, eps: float, mesh: str = "shishkin", scheme: str = "upwind"):
    """Return ``(x, u_numerical, u_exact)``."""
    x = problem.mesh(mesh, n, eps)
    u = solve_bvp(
        x,
        eps,
        lambda s: problem.b(s, eps),
        lambda s: problem.c(s, eps),
        lambda s: problem.f(s, eps),
        problem.g0,
        problem.g1,
        scheme,
    )
    return x, u, problem.exact(x, eps)


def solve_2d(problem: Problem2D, n: int, p: float, mesh: str = "shishkin", scheme: str = "upwind"):
    """Return ``(x, y, U_numerical, U_exact)``."""
    x, y = problem.mesh(mesh, n, p)
    U = solve_pde(
        x,
        y,
        problem.k(p),
        lambda X, Y: problem.b1(X, Y, p),
        lambda X, Y: problem.b2(X, Y, p),
        lambda X, Y: problem.c(X, Y, p),
        lambda X, Y: problem.f(X, Y, p),
        lambda X, Y: problem.exact(X, Y, p),
        scheme,
    )
    X, Y = np.meshgrid(x, y)
    return x, y, U, problem.exact(X, Y, p)


def error_norms(u, u_exact):
    """Discrete max norm and root-mean-square norm of the nodal error."""
    e = np.abs(np.asarray(u) - np.asarray(u_exact))
    return {"max_error": float(e.max()), "rms_error": float(np.sqrt(np.mean(e**2)))}


# --------------------------------------------------------------------------
# studies
# --------------------------------------------------------------------------
def convergence_study_1d(problem, eps_values, n_values, meshes=MESH_TYPES, schemes=("upwind", "central")):
    rows = []
    for mesh, scheme, eps, n in product(meshes, schemes, eps_values, n_values):
        t0 = time.perf_counter()
        _, u, ue = solve_1d(problem, n, eps, mesh, scheme)
        rows.append(
            dict(problem=problem.key, mesh=mesh, scheme=scheme, eps=eps, N=n,
                 seconds=time.perf_counter() - t0, **error_norms(u, ue))
        )
    return add_rates(pd.DataFrame(rows), ["problem", "mesh", "scheme", "eps"])


def convergence_study_2d(problem, params, n_values, meshes=MESH_TYPES, schemes=("upwind",)):
    rows = []
    for mesh, scheme, p, n in product(meshes, schemes, params, n_values):
        t0 = time.perf_counter()
        _, _, U, Ue = solve_2d(problem, n, p, mesh, scheme)
        rows.append(
            dict(problem=problem.key, mesh=mesh, scheme=scheme, **{problem.param: p}, N=n,
                 seconds=time.perf_counter() - t0, **error_norms(U, Ue))
        )
    return add_rates(pd.DataFrame(rows), ["problem", "mesh", "scheme", problem.param])


def add_rates(df: pd.DataFrame, group_cols) -> pd.DataFrame:
    """Add the observed order ``log(e_N / e_2N) / log(2N / N)`` per group."""
    df = df.sort_values([*group_cols, "N"]).reset_index(drop=True)

    def rate(g):
        e, n = g["max_error"].to_numpy(), g["N"].to_numpy()
        r = np.full(e.shape, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            r[1:] = np.log(e[:-1] / e[1:]) / np.log(n[1:] / n[:-1])
        return pd.Series(r, index=g.index)

    df["rate"] = df.groupby(group_cols, group_keys=False)[["max_error", "N"]].apply(rate)
    return df


def uniform_error_table(df: pd.DataFrame, param: str = "eps") -> pd.DataFrame:
    """Parameter-uniform error  E^N = max over the parameter of the max-norm error.

    A method is *parameter-uniformly convergent* when E^N -> 0 as N grows;
    this is the quantity Shishkin/Bakhvalov meshes are designed to control.
    """
    t = (
        df.groupby(["mesh", "scheme", "N"])["max_error"].max()
        .unstack("N")
        .sort_index()
    )
    t.columns = [f"N={n}" for n in t.columns]
    return t


def to_markdown(df: pd.DataFrame, floatfmt: str = ".2e") -> str:
    """Small dependency-free markdown table writer (pandas' needs `tabulate`)."""
    cols = [str(c) for c in df.columns]
    idx_names = [n or "" for n in (df.index.names if df.index.nlevels > 1 else [df.index.name])]
    header = "| " + " | ".join(idx_names + cols) + " |"
    sep = "|" + "|".join(["---"] * (len(idx_names) + len(cols))) + "|"
    lines = [header, sep]
    for idx, row in df.iterrows():
        idx_vals = list(idx) if isinstance(idx, tuple) else [idx]
        vals = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(map(str, idx_vals + vals)) + " |")
    return "\n".join(lines)
