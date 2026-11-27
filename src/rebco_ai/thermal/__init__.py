"""Heat conduction: nodal finite elements in enthalpy form (``fem``), thin layers between non-matching meshes
(``interface``), small structured meshes (``mesh``). 2D cross-sections per unit length, axisymmetric models and 3D
models (lines, shells on triangles, tetrahedra) are the same code."""

from .fem import Block, HeatModel, Links, Robin
from .interface import Interface, axi_width, edge_edge, edge_face, face_face

__all__ = ["Block", "HeatModel", "Interface", "Links", "Robin", "axi_width", "edge_edge", "edge_face", "face_face"]
