"""Conductor and material laws: critical current, n-value, thermal and electrical properties.

Data shipped with the package is in ``data/`` (see ``data/README.md`` for sources and licences).
"""

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


class SelfFieldMismatchWarning(UserWarning):
    """A critical-current fit used against its kind: a RAW fit (Ic against the applied field) in a model with the
    self field on counts the self field twice; a SELF-FIELD-CORRECTED fit in a model without it misses it
    (DECISIONS D26). Filter it with ``warnings.simplefilter("ignore", SelfFieldMismatchWarning)`` once the choice
    is deliberate."""
