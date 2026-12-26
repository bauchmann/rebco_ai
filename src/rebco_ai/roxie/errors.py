"""``RoxieNotSupported`` is ``rebco_ai.io.roxie.RoxieNotSupported`` since 0.122.0; this path answers, with a warning, until the end of
January 2027."""

from .._moved import moved_names

__getattr__ = moved_names(__name__, {"RoxieNotSupported": ("rebco_ai.io.roxie", "RoxieNotSupported")}, "0.122.0")
