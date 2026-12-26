"""Dissolved in 0.122.0 (DECISIONS D66): the reader of ROXIE's files is ``rebco_ai.io.roxie``, the coil and magnet objects
are ``rebco_ai.coils.Coil`` and ``Magnet``, the cable description is ``rebco_ai.conductors.rutherford``, the pages are
``rebco_ai.post.roxie_view``. The old names answer here, with a warning, until the end of January 2027."""

from .._moved import moved_names

_TABLE = {
    "Conductor": ("rebco_ai.conductors.rutherford", "Conductor"),
    "IronGeometry": ("rebco_ai.io.roxie", "IronGeometry"),
    "RoxieCoil": ("rebco_ai.coils.coil", "Coil"),
    "RoxieMagnet": ("rebco_ai.coils.coil", "Magnet"),
    "RoxieNotSupported": ("rebco_ai.io.roxie", "RoxieNotSupported"),
    "copper_wire": ("rebco_ai.conductors.rutherford", "copper_wire"),
    "read_bhdata": ("rebco_ai.io.roxie", "read_bhdata"),
    "read_cadata": ("rebco_ai.io.roxie", "read_cadata"),
    "read_coil": ("rebco_ai.io.roxie", "read_coil"),
    "read_iron": ("rebco_ai.io.roxie", "read_iron"),
    "write_quench_3d_viewer": ("rebco_ai.post.roxie_view", "write_quench_3d_viewer"),
    "write_transient_viewer": ("rebco_ai.post.roxie_view", "write_transient_viewer"),
    "write_viewer": ("rebco_ai.post.roxie_view", "write_viewer"),
}

__getattr__ = moved_names(__name__, _TABLE, "0.122.0")
