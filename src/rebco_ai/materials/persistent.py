"""Moved to ``rebco_ai.conductors.strand`` in 0.122.0 (DECISIONS D60, D66, D67). This path imports that module, with a warning,
until 0.124.0."""

from .._moved import moved

moved(__name__, "rebco_ai.conductors.strand", "0.122.0", "0.124.0")
