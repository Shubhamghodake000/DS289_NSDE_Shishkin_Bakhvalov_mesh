"""spfdm - finite differences on layer-adapted (Shishkin / Bakhvalov) meshes
for singularly perturbed ODEs and PDEs."""

from .analysis import (
    convergence_study_1d,
    convergence_study_2d,
    error_norms,
    solve_1d,
    solve_2d,
    uniform_error_table,
)
from .meshes import (
    LAYER_TYPES,
    MESH_TYPES,
    bakhvalov_mesh,
    make_mesh,
    shishkin_mesh,
    uniform_mesh,
)
from .problems import PROBLEMS_1D, PROBLEMS_2D
from .solvers_1d import SCHEMES, solve_bvp
from .solvers_2d import solve_pde

__version__ = "1.0.0"

__all__ = [
    "LAYER_TYPES", "MESH_TYPES", "SCHEMES", "PROBLEMS_1D", "PROBLEMS_2D",
    "uniform_mesh", "shishkin_mesh", "bakhvalov_mesh", "make_mesh",
    "solve_bvp", "solve_pde", "solve_1d", "solve_2d", "error_norms",
    "convergence_study_1d", "convergence_study_2d", "uniform_error_table",
]
