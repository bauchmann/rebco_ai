"""Modules that have moved (DECISIONS D60 step 2, D67): the old path still imports, and says where the module is now.

An old path is kept for two releases. Its module is the NEW module itself, not a copy, so that a class imported by
the old path is the same class."""

import importlib
import sys
import warnings


class MovedWarning(FutureWarning):
    """An import by a path that will go. A FutureWarning, so that it is shown without any setting."""


def moved(old, new, since, until):
    """Called by the module left at the old path: warn at the line that imported it and hand out the new module."""
    warnings.warn(f"{old} is {new} since rebco_ai {since}; the old path is removed in {until}. Change the import.",
                  MovedWarning, stacklevel=3)  # fmt: skip
    module = importlib.import_module(new)
    sys.modules[old] = module
    return module
