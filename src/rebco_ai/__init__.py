"""rebco_ai: screening currents, coupling currents, AC loss and heat transport in REBCO conductors."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("rebco_ai")
except PackageNotFoundError:
    __version__ = "0+unknown"
