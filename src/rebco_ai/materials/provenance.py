"""Where a material law comes from and where it is valid.

Every law in ``rebco_ai.materials`` carries a ``Source`` and implements ``info()``, a plain dict that the run
report prints (docs/user/DOCUMENTATION_STANDARD.md, item 4). A law without a stated source and validity
range is not accepted into this package.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Source:
    citation: str  # what to cite: paper, dataset or standard reference
    validity: str  # range of T, B, angle the law is fitted or tabulated on
    url: str = ""  # DOI or URL
    notes: str = ""  # known limits, extrapolation rules, traps


class Documented:
    """Mixin: ``info()`` returns the law's name, parameters and source for the run report."""

    source: Source = None

    def params(self):
        """Scalar parameters to print. Default: public float/int/str/bool attributes."""
        return {k: v for k, v in vars(self).items() if not k.startswith("_") and isinstance(v, (int, float, str, bool))}

    def info(self):
        d = dict(law=type(self).__name__, parameters=self.params())
        if self.source is not None:
            d["source"] = asdict(self.source)
        return d
