"""Shared machinery for reference tests.

A reference test runs a simulation whose result has been confirmed (by measurement, by an independent
code, or by an analytical solution) and compares selected quantities with explicit tolerances.
Policy: docs/dev/TESTING.md.
"""

import os
from pathlib import Path

import numpy as np
import pytest

REFERENCE_DATA = Path(os.environ.get("REBCO_REFERENCE_DATA", Path(__file__).parents[2] / "reference_data"))


@pytest.fixture
def reference_data():
    """Directory with the private reference data (fetched from EOS in CI, a local copy on the Mac)."""
    if not REFERENCE_DATA.is_dir():
        pytest.skip(f"reference data not found at {REFERENCE_DATA}; set REBCO_REFERENCE_DATA")
    return REFERENCE_DATA


def assert_close(name, actual, expected, rtol, atol=0.0):
    """Compare one quantity, with a message that names it and reports the worst deviation."""
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    err = np.abs(actual - expected)
    bound = atol + rtol * np.abs(expected)
    if not np.all(err <= bound):
        i = np.unravel_index(np.argmax(err - bound), err.shape) if err.ndim else ()
        raise AssertionError(
            f"{name}: worst deviation {err[i]:.3e} at index {i} exceeds atol={atol:g} + rtol={rtol:g}*|ref| "
            f"(actual {actual[i]!r}, reference {expected[i]!r})"
        )
