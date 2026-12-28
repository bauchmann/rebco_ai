"""A cable's twist pitch and contact resistances stored with the cable (DECISIONS D70, question 4)."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.coils.coil import _dynamics, _symmetric_part
from rebco_ai.conductors.rutherford import cable_network
from rebco_ai.em2d.strands import band_conductance
from rebco_ai.io.roxie import read_coil

DATA = Path(__file__).parent / "data" / "roxie"


def test_the_cable_holds_its_own_network():
    """``Coil.with_cable(twist_pitch=, Rc=, Ra=)`` stores them in the conductors; ``dynamics`` reads them there and
    gives the states it gave with the same numbers as arguments, to the last bit. An argument overrides the stored
    value; a coil read from a ROXIE input has none (the conductor table does not hold them) and so no interstrand
    currents."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    assert all(c.Rc is None and c.twist_pitch is None for c in coil.conductor.values())
    own = coil.with_cable(twist_pitch=0.1, Rc=50e-6, Ra=10e-6)
    assert all((c.twist_pitch, c.Rc, c.Ra) == (0.1, 50e-6, 10e-6) for c in own.conductor.values()) and coil.conductor is not own.conductor
    drive, kw = (lambda t: min(t, 1.0)), dict(strands=(1, 4), tau=0.01)
    ts = np.linspace(0, 1.2, 7)
    run = lambda c, **k: _dynamics(c, *_symmetric_part(c), drive, **kw, **k).run(ts, order=2)[-1]
    a, b = run(coil, twist_pitch=0.1, Rc=50e-6, Ra=10e-6), run(own)
    assert np.array_equal(a["i"], b["i"]) and np.abs(a["i"]).max() > 0 and np.array_equal(a["B"], b["B"])
    assert np.abs(run(coil)["i"]).max() == 0.0  # no Rc anywhere: no interstrand currents
    c = run(own, Rc=5e-6)  # the argument overrides the cable's own
    assert np.abs(c["i"]).max() > 2.0 * np.abs(a["i"]).max()
    cd = next(iter(own.conductor.values()))
    assert np.array_equal(cable_network(cd), band_conductance(cd.strands, 0.1, 50e-6, 10e-6)) and cable_network(next(iter(coil.conductor.values()))) is None
    one = coil.with_cable(blocks=[min(coil.conductor)], Rc=1e-5, twist_pitch=0.1)
    assert sum(c.Rc is not None for c in one.conductor.values()) == 1
    with pytest.raises(ValueError, match="with_cable sets"):
        coil.with_cable(strands=3)
    with pytest.raises(ValueError, match="no twist pitch"):
        cable_network(next(iter(coil.with_cable(Rc=1e-5).conductor.values())))
