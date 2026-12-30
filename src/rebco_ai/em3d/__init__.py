"""3D surface-current solvers for thin superconducting sheets: a stream function T on triangulated surfaces.
Being ported from ``striation/surfT*.py`` of the research code (see docs/dev/ROADMAP.md, Phase 3)."""

from . import mortar
from .boundary import BoundaryField3D, box_surface, sphere_surface
from .mesh import SurfaceMesh, annulus_mesh, join_meshes, rect_mesh
from .model import Model3D

MU0 = 4e-7 * 3.141592653589793

__all__ = ["MU0", "BoundaryField3D", "Model3D", "SurfaceMesh", "annulus_mesh", "box_surface", "join_meshes", "mortar", "rect_mesh", "sphere_surface"]
