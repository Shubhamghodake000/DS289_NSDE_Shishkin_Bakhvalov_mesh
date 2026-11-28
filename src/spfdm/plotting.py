"""Publication-style figures for the experiments (matplotlib, no seaborn needed)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import solve_1d, solve_2d  # noqa: E402
from .meshes import make_mesh  # noqa: E402

# Fixed colour per mesh (identity never depends on what else is plotted)
MESH_COLORS = {"uniform": "#257de0", "shishkin": "#f47230", "bakhvalov": "#00a888"}
MESH_MARKERS = {"uniform": "o", "shishkin": "s", "bakhvalov": "^"}
SCHEME_STYLES = {"upwind": "-", "central": "--", "forward": ":", "backward": "-."}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelcolor": TEXT,
        "axes.edgecolor": "#bbbbbb",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
    })


# --------------------------------------------------------------------------
def plot_mesh_distribution(path, n=32, eps_boundary=1e-2, eps_interior=1e-4):
    """Node positions of the three meshes for each layer location.

    The interior (turning-point) layer has width O(sqrt(eps)), so a smaller
    eps is used for that row; at eps = 1e-2 it is wide enough that both
    adapted meshes correctly fall back to the uniform mesh.
    """
    set_style()
    layers = [("left", f"Layer at x = 0  (ODE1, ε = {eps_boundary:g})", eps_boundary / 2),
              ("both", f"Layers at x = 0 and x = 1  (ODE2, ε = {eps_boundary:g})", eps_boundary / 2),
              ("interior", f"Interior layer at x = 1/2  (ODE3, ε = {eps_interior:g})",
               np.sqrt(eps_interior))]
    fig, axes = plt.subplots(len(layers), 1, figsize=(9, 5.4), sharex=True)
    for ax, (layer, title, a) in zip(axes, layers):
        for row, kind in enumerate(("uniform", "shishkin", "bakhvalov")):
            x = make_mesh(kind, n, a, layer)
            ax.vlines(x, row - 0.32, row + 0.32, color=MESH_COLORS[kind], linewidth=1.2)
        ax.set_yticks([0, 1, 2], ["Uniform", "Shishkin", "Bakhvalov"])
        ax.set_ylim(-0.6, 2.6)
        ax.set_title(title, loc="left")
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlabel("x")
    axes[-1].set_xlim(0, 1)
    fig.suptitle(f"Mesh nodes, N = {n}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_solutions_1d(path, problems, n=32, eps=1e-2, scheme="upwind"):
    """Exact solution vs. numerical solutions on the three meshes."""
    set_style()
    fig, axes = plt.subplots(1, len(problems), figsize=(4.2 * len(problems), 3.6))
    for ax, prob in zip(np.atleast_1d(axes), problems):
        xf = np.linspace(0, 1, 4001)
        ax.plot(xf, prob.exact(xf, eps), color=TEXT, linewidth=1.4, label="Exact", zorder=1)
        for kind in ("uniform", "shishkin", "bakhvalov"):
            x, u, _ = solve_1d(prob, n, eps, kind, scheme)
            ax.plot(x, u, linestyle="none", marker=MESH_MARKERS[kind], color=MESH_COLORS[kind],
                    markersize=5, markeredgecolor="white", markeredgewidth=0.6,
                    label=kind.capitalize(), zorder=2)
        ax.set_title(f"{prob.key.upper()}: {prob.title}", loc="left", fontsize=10)
        ax.set_xlabel("x")
    np.atleast_1d(axes)[0].set_ylabel("u(x)")
    np.atleast_1d(axes)[0].legend(loc="best")
    fig.suptitle(f"Numerical vs exact solution ({scheme} scheme, N = {n}, ε = {eps:g})",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_uniform_convergence(path, studies, titles, param="eps", schemes=("upwind", "central"),
                             ncols=None):
    """Parameter-uniform error  max_p ||u - u^N||_inf  versus N, one panel per problem."""
    set_style()
    k = len(studies)
    ncols = ncols or k
    nrows = int(np.ceil(k / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.7 * nrows), squeeze=False)
    handles = {}
    for ax, df, title, par in zip(axes.flat, studies, titles,
                                  param if isinstance(param, (list, tuple)) else [param] * k):
        lowest_start = np.inf
        for scheme in schemes:
            for kind in ("uniform", "shishkin", "bakhvalov"):
                sub = df[(df["mesh"] == kind) & (df["scheme"] == scheme)]
                if sub.empty:
                    continue
                e = sub.groupby("N")["max_error"].max()
                lowest_start = min(lowest_start, e.values[0])
                label = f"{kind.capitalize()} mesh, {scheme} scheme"
                (h,) = ax.loglog(e.index, e.values, linestyle=SCHEME_STYLES[scheme],
                                 color=MESH_COLORS[kind], marker=MESH_MARKERS[kind],
                                 markersize=5, label=label)
                handles.setdefault(label, h)
        # reference slopes start together below the lowest curve and fan out
        n = np.array(sorted(df["N"].unique()), dtype=float)
        for order, ls in ((1, (0, (1, 2))), (2, (0, (4, 2)))):
            ref = 0.25 * lowest_start * (n / n[0]) ** (-order)
            ax.loglog(n, ref, color=MUTED, linewidth=1, linestyle=ls)
            ax.annotate(f"O(N⁻{'¹' if order == 1 else '²'})", (n[-1], ref[-1]), color=MUTED,
                        fontsize=8, xytext=(4, 0), textcoords="offset points", va="center")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("N")
        ax.set_ylabel(f"max over {'ε' if par == 'eps' else 'α'} of max-norm error")
        ax.set_xscale("log", base=2)
        ax.margins(x=0.12)
    for ax in list(axes.flat)[k:]:
        ax.set_visible(False)
    fig.tight_layout(rect=(0, 0.07 if nrows == 1 else 0.05, 1, 1))
    # matplotlib fills legend columns first: mesh-major order -> one row per scheme
    order = [f"{k.capitalize()} mesh, {s} scheme"
             for k in ("uniform", "shishkin", "bakhvalov") for s in schemes]
    labels = [lab for lab in order if lab in handles]
    fig.legend([handles[lab] for lab in labels], labels, loc="lower center", ncol=3, fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)


def plot_solutions_2d(path, problems_params, n=32, mesh="bakhvalov", scheme="upwind"):
    """Numerical solution with the layer-adapted mesh lines drawn on top."""
    set_style()
    k = len(problems_params)
    fig, axes = plt.subplots(1, k, figsize=(3.9 * k, 3.8))
    for ax, (prob, p) in zip(np.atleast_1d(axes), problems_params):
        x, y, U, Ue = solve_2d(prob, n, p, mesh, scheme)
        xf, yf = np.linspace(0, 1, 301), np.linspace(0, 1, 301)
        Xf, Yf = np.meshgrid(xf, yf)
        im = ax.pcolormesh(Xf, Yf, prob.exact(Xf, Yf, p), cmap="Blues", shading="auto", rasterized=True)
        ax.vlines(x, 0, 1, color="#f47230", linewidth=0.35, alpha=0.8)
        ax.hlines(y, 0, 1, color="#f47230", linewidth=0.35, alpha=0.8)
        err = np.abs(U - Ue).max()
        sym = "ε" if prob.param == "eps" else "α"
        ax.set_title(f"{prob.title.split(': ')[1]}\n{sym} = {p:g}, max error {err:.1e}",
                     loc="left", fontsize=9.5)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    np.atleast_1d(axes)[0].set_ylabel("y")
    fig.suptitle(f"Exact solutions with the {mesh.capitalize()} mesh (N = {n}) overlaid",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)
