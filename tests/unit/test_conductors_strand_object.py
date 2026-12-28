"""``conductors.strand.Strand``: a round composite strand as one object (DECISIONS D70, step 2)."""

import numpy as np
import pytest

from rebco_ai.coils.cross_section import CableEnvelope
from rebco_ai.conductors.rutherford import Conductor, copper_wire
from rebco_ai.conductors.strand import FilamentMagnetisation, Strand
from rebco_ai.materials import cryo
from rebco_ai.materials.lts import NbTi
from rebco_ai.quench.strands import current_sharing

JC = NbTi.published("lhc_outer", 3e9)
D, CU_SC = 0.825e-3, 1.95


def strand(**kw):
    return Strand(JC, D, CU_SC, filament_diameter=6e-6, filament_twist=15e-3, rrr=150.0, T=1.9, **kw)


def test_the_answers_of_a_strand():
    """Each answer against what the models compute today from the pieces: Ic = Jc(B, T) x the superconductor's
    area (B floored at 1 mT), the field against ``current_sharing`` (sharp and power law, signed here), the time
    constant against the formula of ``Coil.dynamics``, the heat law against the mixture by cross-section."""
    s = strand()
    A = 0.25 * np.pi * D**2
    assert s.area_sc == pytest.approx(A / (1 + CU_SC)) and s.area_cu == pytest.approx(A * CU_SC / (1 + CU_SC)) and not s.normal
    B, T = np.array([0.0, 2.0, 8.0]), np.array([1.9, 4.2, 4.2])
    Ic = s.critical(B, T)
    assert np.allclose(Ic, JC(np.maximum(B, 1e-3), T) * s.area_sc, rtol=1e-14) and Ic[2] < Ic[1]
    assert np.allclose(s.critical(B), JC(np.maximum(B, 1e-3), np.full(3, 1.9)) * s.area_sc, rtol=1e-14)  # T None: its own
    rho = cryo.fit("copper", "rho")(T, 150.0, B)
    I = np.array([-0.5, 1.5, 3.0]) * Ic
    for n in (None, 40.0):
        E, dE, share = strand(n=n).electric_field(I, B, T)
        Er, dEr = current_sharing(I, Ic, rho, s.area_cu, n=n)
        assert np.allclose(E, np.sign(I) * Er, rtol=1e-12, atol=1e-300) and np.allclose(dE, dEr, rtol=1e-12)
        assert share[0] == pytest.approx(1.0, abs=1e-6) and 0.3 < share[2] < 0.45  # at 3 Ic a third stays in the superconductor (more with a power law: it carries above Ic)
    assert isinstance(s.magnetisation(), FilamentMagnetisation)
    tau = s.coupling_time(B, T)
    assert np.allclose(tau, 4e-7 * np.pi * 0.5 * (15e-3 / (2 * np.pi)) ** 2 / 2.0 / rho, rtol=1e-14) and 1e-3 < tau[0] < 1.0
    h = s.heat()
    f_sc = 1.0 / (1 + CU_SC)
    Tq = np.array([4.0, 20.0, 100.0])
    assert np.allclose(h.cv(Tq), (1 - f_sc) * cryo.fit("copper", "cv")(Tq) + f_sc * cryo.fit("nbti", "cv")(Tq, 0.0, superconducting=False), rtol=1e-3)  # a law's cv is read from its tabulated enthalpy
    assert np.allclose(h.k(Tq, 1.0), (1 - f_sc) * cryo.fit("copper", "k")(Tq, 150.0, 1.0), rtol=1e-12)
    assert s.info()["type"] == "Strand"


def test_a_strand_without_superconductor_and_from_a_conductor_row():
    """A copper wire: no critical current, the matrix alone, no magnetisation and no coupling time. ``Strand.of``
    takes a row of the conductor table."""
    env = CableEnvelope(15.1e-3, 1.36e-3, 1.6e-3)
    c = Conductor("outer", env, 36, D, CU_SC, 6e-6, 1.9, JC, 0.0, rrr=120.0)
    s = Strand.of(c, n=30.0)
    assert (s.diameter, s.cu_sc, s.rrr, s.T, s.n, s.name) == (D, CU_SC, 120.0, 1.9, 30.0, "outer")
    assert s.area_sc * c.strands == pytest.approx(c.area_sc) and s.area_cu * c.strands == pytest.approx(c.area_cu)
    w = Strand.of(copper_wire("busbar", 4e-3, 1e-3, T=4.2, rrr=50.0))
    assert w.normal and np.all(w.critical(np.array([1.0, 5.0])) == 0.0) and w.magnetisation() is None and w.coupling_time(1.0) is None
    E, dE, share = w.electric_field(np.array([-100.0, 100.0]), np.array([1.0, 1.0]), np.array([20.0, 20.0]))
    r = cryo.fit("copper", "rho")(20.0, 50.0, 1.0) / (4e-3 * 1e-3)
    assert np.allclose(E, [-100.0 * r, 100.0 * r], rtol=1e-12) and np.allclose(dE, r, rtol=1e-12) and np.all(share == 0.0)
