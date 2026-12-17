"""ROXIE input read into the toolkit's objects, for users who have magnets in ROXIE's format.

A translation and nothing else (DECISIONS D58): no physics here, and nothing in the toolkit imports this. Needs the
``roxie`` extra (``pip install rebco_ai[roxie]``), which is CERN's ``roxie-api`` for the file formats.
"""

from .read import RoxieCoil, RoxieNotSupported, read_cadata, read_coil

__all__ = ["RoxieCoil", "RoxieNotSupported", "read_cadata", "read_coil"]
