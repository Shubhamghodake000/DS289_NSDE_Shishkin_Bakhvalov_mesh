#!/usr/bin/env python3
"""Regenerate every figure and table in ``results/``.

Usage
-----
    python scripts/run_experiments.py            # full run (about 1-2 minutes)
    python scripts/run_experiments.py --quick    # small grids, a few seconds
    python scripts/run_experiments.py --only 1d  # just the ODE experiments
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run without installing the package

import pandas as pd  # noqa: E402

from spfdm.analysis import (  # noqa: E402
    convergence_study_1d,
    convergence_study_2d,
    to_markdown,
    uniform_error_table,
)
from spfdm.plotting import (  # noqa: E402
    plot_mesh_distribution,
    plot_solutions_1d,
    plot_solutions_2d,
    plot_uniform_convergence,
)
from spfdm.problems import PROBLEMS_1D, PROBLEMS_2D  # noqa: E402

EPS_1D = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small grids for a fast smoke test")
    ap.add_argument("--only", choices=("1d", "2d"), help="run only the 1D or the 2D experiments")
    ap.add_argument("--out", type=Path, default=ROOT / "results", help="output folder (default: results/)")
    args = ap.parse_args(argv)

    fig_dir = args.out / "figures"
    tab_dir = args.out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    n_1d = (16, 32, 64, 128) if args.quick else (16, 32, 64, 128, 256, 512, 1024)
    n_2d = (8, 16, 32) if args.quick else (16, 32, 64, 128, 256)
    summary = []

    if args.only in (None, "1d"):
        t0 = time.perf_counter()
        plot_mesh_distribution(fig_dir / "mesh_distribution.png")
        probs = list(PROBLEMS_1D.values())
        plot_solutions_1d(fig_dir / "ode_solutions.png", probs)

        studies = []
        for prob in probs:
            df = convergence_study_1d(prob, EPS_1D, n_1d)
            df.to_csv(tab_dir / f"{prob.key}_errors.csv", index=False)
            table = uniform_error_table(df)
            summary.append(f"### {prob.key.upper()}: {prob.title}\n\n$${prob.equation}$$\n\n"
                           f"{to_markdown(table)}\n")
            studies.append(df)
        plot_uniform_convergence(
            fig_dir / "ode_convergence.png", studies,
            [f"{p.key.upper()}: {p.title}" for p in probs],
        )
        print(f"1D experiments done in {time.perf_counter() - t0:.1f} s")

    if args.only in (None, "2d"):
        t0 = time.perf_counter()
        probs = list(PROBLEMS_2D.values())
        studies = []
        for prob in probs:
            # pure diffusion: upwind and central coincide, report the 5-point scheme once
            schemes = ("central",) if prob.param == "alpha" else ("upwind", "central")
            params = prob.default_params[:3] if args.quick else prob.default_params
            df = convergence_study_2d(prob, params, n_2d, schemes=schemes)
            df.to_csv(tab_dir / f"{prob.key}_errors.csv", index=False)
            table = uniform_error_table(df, prob.param)
            summary.append(f"### {prob.key}: {prob.title}\n\n$${prob.equation}$$\n\n"
                           f"{to_markdown(table)}\n")
            studies.append(df)
        plot_uniform_convergence(
            fig_dir / "pde_convergence.png", studies, [p.title for p in probs],
            param=[p.param for p in probs], ncols=2,
        )
        plot_solutions_2d(
            fig_dir / "pde_solutions.png",
            [(PROBLEMS_2D["poisson_peak"], 1e3), (PROBLEMS_2D["poisson_corner"], 1e3),
             (PROBLEMS_2D["cd_left"], 1e-2), (PROBLEMS_2D["cd_interior"], 1e-3)],
            n=16 if args.quick else 32,
        )
        print(f"2D experiments done in {time.perf_counter() - t0:.1f} s")

    (tab_dir / "summary.md").write_text(
        "# Parameter-uniform max-norm errors\n\n"
        "Each entry is the largest max-norm nodal error over all parameter values tested "
        "for that N.\n\n" + "\n".join(summary)
    )
    print(f"Figures -> {fig_dir}\nTables  -> {tab_dir}")


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    main()
