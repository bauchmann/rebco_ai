"""3D surface-current solvers for thin superconducting sheets: a stream function T on triangulated surfaces.
Being ported from ``striation/surfT*.py`` of the research code (see docs/dev/ROADMAP.md, Phase 3)."""

from . import mortar
from .mesh import SurfaceMesh, annulus_mesh, join_meshes, rect_mesh
from .model import Model3D

MU0 = 4e-7 * 3.141592653589793

__all__ = ["MU0", "Model3D", "SurfaceMesh", "annulus_mesh", "join_meshes", "mortar", "rect_mesh"]
