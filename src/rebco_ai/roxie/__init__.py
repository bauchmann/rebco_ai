"""ROXIE input read into the toolkit's objects, for users who have magnets in ROXIE's format.

A translation and nothing else (DECISIONS D60): no physics here, and nothing in the toolkit imports this. Needs the
``roxie`` extra (``pip install rebco_ai[roxie]``), which is CERN's ``roxie-api`` for the file formats.
"""

from .errors import RoxieNotSupported
from .iron import IronGeometry, read_bhdata, read_iron
from .read import RoxieCoil, RoxieMagnet, copper_wire, read_cadata, read_coil
from .view import write_quench_3d_viewer, write_transient_viewer, write_viewer

__all__ = ["IronGeometry", "RoxieCoil", "RoxieMagnet", "RoxieNotSupported", "copper_wire", "read_bhdata", "read_cadata", "read_coil", "read_iron", "write_quench_3d_viewer", "write_transient_viewer", "write_viewer"]
