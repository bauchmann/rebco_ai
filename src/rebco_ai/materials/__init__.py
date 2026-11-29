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


class MaterialRangeWarning(UserWarning):
    """A material law evaluated where it has no data and holds its edge value or continues it (DECISIONS D30,
    D36): the thermal conductivity of Hastelloy above 200 K (Python shows that once per place in the code that
    triggers it); a ``SenatoreFit`` above its Bmax or below its lowest temperature (once per fit object). Filter it
    with ``warnings.simplefilter("ignore", MaterialRangeWarning)`` once that is understood."""
