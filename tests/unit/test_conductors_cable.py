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


def test_rutherford_answers_in_the_cables_measure_and_a_new_type_gives_its_network():
    """``Rutherford.of(row)``: the strand's answers times the number of strands. Ic of the cable is N Ic of the
    strand (which is the row's Jc times its ``area_sc``, to rounding); the electric field at the cable's current I
    is the strand's at I / N with the slope divided by N; the network is ``band_conductance`` of the cable's own
    twist pitch, Rc and Ra, and an argument of ``of`` replaces a stored one. A further cable type (a rope) is a
    subclass with its own ``network()``: the base's is None, strands insulated from each other."""
    from rebco_ai.conductors.strand import Strand
    from rebco_ai.conductors.strand_cables import Rutherford, StrandCable

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw").with_cable(twist_pitch=0.1, Rc=50e-6, Ra=10e-6)
    cd = next(iter(coil.conductor.values()))
    cab = Rutherford.of(cd, n=30.0)
    B, N = np.array([2.0, 5.0, 8.0]), cd.strands
    assert cab.strands == N and cab.envelope is cd.cable and cab.n == 30.0 and cab.n_of == "strand"
    assert cab.area_sc == pytest.approx(cd.area_sc, rel=1e-13) and cab.area_cu == pytest.approx(cd.area_cu, rel=1e-13)
    Ic = cab.critical(B)
    assert np.allclose(Ic, cd.jc(B, cd.T) * cd.area_sc, rtol=1e-13) and np.all(Ic > 0)
    I = 1.05 * Ic
    E, dE, share = cab.electric_field(I, B)
    Es, dEs, shs = cab.strand.electric_field(I / N, B)
    assert np.array_equal(E, Es) and np.array_equal(dE, dEs / N) and np.array_equal(share, shs) and np.all(E > cab.strand.Ec * 0.5)
    h = 1e-6 * I
    assert np.allclose((cab.electric_field(I + h, B)[0] - cab.electric_field(I - h, B)[0]) / (2 * h), dE, rtol=1e-6)
    assert np.array_equal(cab.network(), band_conductance(N, 0.1, 50e-6, 10e-6)) and np.array_equal(cab.network(8), band_conductance(8, 0.1, 50e-6, 10e-6))
    assert np.array_equal(Rutherford.of(cd, Rc=5e-6).network(), band_conductance(N, 0.1, 5e-6, 10e-6))
    assert cab.info()["type"] == "Rutherford" and cab.info()["Rc"] == 50e-6 and cab.info()["strand"]["type"] == "Strand"
    assert cab.magnetisation() is not None and cab.heat().cv(np.array([4.0]))[0] > 0.0

    class Rope(StrandCable):
        kind = "rope"

        def network(self, strands=None):
            n = self.strands if strands is None else strands
            return 1e3 * (np.eye(n) - 1.0 / n)  # every strand to every other: rows sum to zero, as a network's must

    rope = Rope(Strand.of(cd), 7)
    assert StrandCable(Strand.of(cd), 7).network() is None and np.allclose(rope.network().sum(axis=1), 0.0, atol=1e-12)
    assert rope.critical(B) == pytest.approx(7 * rope.strand.critical(B)) and rope.info()["type"] == "Rope"
    with pytest.raises(ValueError, match="at least one strand"):
        StrandCable(Strand.of(cd), 0)
