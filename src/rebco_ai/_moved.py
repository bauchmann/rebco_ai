"""Modules that have moved (DECISIONS D60 step 2, D67): the old path still imports, and says where the module is now.

An old path is kept until ``UNTIL``, a date and not a count of releases (DECISIONS D68: the releases of the
reorganisation came several a day, and "two releases" would have been over before a user saw the warning). Its module is the NEW module itself, not a copy, so that a class imported by
the old path is the same class."""

import importlib
import sys
import warnings

#: Until when the old paths and names answer. The owner, 2026-12-26: "keep the old import paths until end of January".
UNTIL = "the end of January 2027"


class MovedWarning(FutureWarning):
    """An import by a path that will go. A FutureWarning, so that it is shown without any setting."""


def moved(old, new, since, until=UNTIL):
    """Called by the module left at the old path: warn at the line that imported it and hand out the new module."""
    warnings.warn(f"{old} is {new} since rebco_ai {since}; the old path is kept until {until}. Change the import.",
                  MovedWarning, stacklevel=3)  # fmt: skip
    module = importlib.import_module(new)
    sys.modules[old] = module
    return module


def moved_name(old_module, old_name, new_module, new_name, since, until=UNTIL, stacklevel=3):
    """For a module's ``__getattr__``: one name that has moved (and may have a new name). Warns at the line that asked."""
    warnings.warn(f"{old_module}.{old_name} is {new_module}.{new_name} since rebco_ai {since}; the old name is kept until "
                  f"{until}. Change the import.", MovedWarning, stacklevel=stacklevel)  # fmt: skip
    return getattr(importlib.import_module(new_module), new_name)


def moved_names(old_module, table, since, until=UNTIL):
    """A ``__getattr__`` for a module whose names went to several modules: table = {old name: (new module, new name)}."""

    def __getattr__(name):
        if name in table:
            return moved_name(old_module, name, *table[name], since, until, stacklevel=3)
        raise AttributeError(f"module {old_module!r} has no attribute {name!r}")

    return __getattr__
