"""Split in 0.122.0 (DECISIONS D66): reading is ``rebco_ai.io.roxie``, the coil objects are ``rebco_ai.coils.coil``, the
cable description is ``rebco_ai.conductors.rutherford``. The old names answer here, with a warning, until the end of January 2027."""

from .._moved import moved_names

_TABLE = {
    "Conductor": ("rebco_ai.conductors.rutherford", "Conductor"),
    "RoxieCoil": ("rebco_ai.coils.coil", "Coil"),
    "RoxieMagnet": ("rebco_ai.coils.coil", "Magnet"),
    "_dynamics": ("rebco_ai.coils.coil", "_dynamics"),
    "_symmetric_part": ("rebco_ai.coils.coil", "_symmetric_part"),
    "_unfold": ("rebco_ai.coils.coil", "_unfold"),
    "copper_wire": ("rebco_ai.conductors.rutherford", "copper_wire"),
    "read_cadata": ("rebco_ai.io.roxie", "read_cadata"),
    "read_coil": ("rebco_ai.io.roxie", "read_coil"),
}

__getattr__ = moved_names(__name__, _TABLE, "0.122.0")
