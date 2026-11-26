"""Heat conduction: nodal finite elements in enthalpy form (``fem``), thin layers between non-matching meshes
(``interface``), small structured meshes (``mesh``). 2D cross-sections per unit length and axisymmetric models
are tested; the same code takes 3D blocks, whose interfaces come with the 3D solvers."""

from .fem import Block, HeatModel, Links, Robin
from .interface import Interface, axi_width, edge_edge

__all__ = ["Block", "HeatModel", "Interface", "Links", "Robin", "axi_width", "edge_edge"]
