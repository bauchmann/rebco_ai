"""The one law of a superconductor with a metal in parallel (``conductors.parallel``; DECISIONS D70, step 1)."""

import numpy as np
import pytest

from rebco_ai.conductors.parallel import parallel_law
from rebco_ai.conductors.sheet import PowerLaw, PowerLawCu
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.quench.strands import current_sharing


def bisect(J, Jc, g, n, Ec):
    """An independent solve: the 60 bisections the strands' ``current_sharing`` had until 0.122.12."""
    a = np.abs(J)
    lo, hi = np.zeros_like(a), a / g
    for _ in range(200):
        E = 0.5 * (lo + hi)
        over = Jc * (E / Ec) ** (1.0 / n) + g * E > a
        hi, lo = np.where(over, E, hi), np.where(over, lo, E)
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("Ec", [1e-4, 1e-5])
def test_the_law_against_an_independent_solve_for_both_criteria(Ec):
    """From a hundredth of Jc to a thousand Jc, both signs: the field to 1e-10 of an independent bisection, the
    slope to 1e-6 of a centred difference, the superconductor's share 1 below Jc and gone far above. Tolerances:
    the Newton iteration stops at 1e-12 in ln e; the difference quotient is second order in a step of 1e-6."""
    Jc, g, n = 2.0e4, 3.0e6, 25.0
    J = np.r_[np.geomspace(1e-2, 1e3, 41), -np.geomspace(1e-2, 1e3, 41)] * Jc
    E, dE, share = parallel_law(J, Jc, g, n, Ec)
    assert np.allclose(E, np.sign(J) * bisect(J, Jc, g, n, Ec), rtol=1e-10, atol=0)
    h = 1e-6 * np.abs(J)
    num = (parallel_law(J + h, Jc, g, n, Ec)[0] - parallel_law(J - h, Jc, g, n, Ec)[0]) / (2 * h)
    assert np.allclose(dE, num, rtol=1e-6)
    assert share[0] == pytest.approx(1.0, abs=1e-9) and share[40] < 2e-3 and np.all(np.diff(share[:41]) <= 1e-15)
    # the balance itself
    assert np.allclose(Jc * (np.abs(E) / Ec) ** (1 / n) + g * np.abs(E), np.abs(J), rtol=1e-11)


def test_limits_and_the_two_callers():
    """No metal: the bare power law. No critical current: the metal alone. J = 0: no field and no slope. The sheet
    law and the strands' current sharing are this function (the strands' of |I|, as before)."""
    Jc, n, Ec = 2.0e4, 25.0, 1e-4
    J = np.array([-1.5, 0.3, 0.9, 1.2]) * Jc
    E, dE, share = parallel_law(J, Jc, 0.0, n, Ec)
    Ep, dEp = PowerLaw(KcConst(Jc), n).E(J, np.full(4, Jc))
    assert np.allclose(E, Ep, rtol=1e-10) and np.allclose(dE, dEp, rtol=1e-9) and np.allclose(share, 1.0)
    E, dE, share = parallel_law(J, 0.0, 5.0, n, Ec)
    assert np.allclose(E, J / 5.0, rtol=1e-12) and np.allclose(dE, 0.2) and np.all(share == 0.0)
    E, dE, _ = parallel_law(np.zeros(2), Jc, 5.0, n, Ec)
    assert np.all(E == 0.0) and np.all(dE < 1e-200)
    Es, dEs = PowerLawCu(KcConst(Jc), n, g_cu=3e6).E(J, np.full(4, Jc))
    Eq, dEq, _ = parallel_law(J, Jc, 3e6, n, Ec)
    assert np.array_equal(Es, Eq) and np.array_equal(dEs, dEq)
    rho, A = 2e-10, 1e-6
    Ei, dEi = current_sharing(J, Jc, rho, A, n=n)
    Eq, dEq, _ = parallel_law(np.abs(J), Jc, A / rho, n, 1e-5)
    assert np.array_equal(Ei, Eq) and np.array_equal(dEi, dEq)
    Ei, dEi = current_sharing(J, Jc, rho, A)  # no n: the superconductor up to Ic, the matrix the rest
    assert np.allclose(Ei, rho / A * np.maximum(np.abs(J) - Jc, 0.0))


def test_what_a_model_asks_of_a_law():
    """``sheet.depends_on_field`` and ``sheet.parallel_conductance``: the two questions ``Model2D`` and ``Model3D``
    answered inline (D70). A law that says nothing about the field is taken to depend on it, in 2D and in 3D alike:
    until 0.122.13 the 3D model took the opposite and left such a law without its self field."""
    from rebco_ai.conductors import sheet
    from rebco_ai.conductors.sheet import Ohmic, OhmicT, Stabilised
    from rebco_ai.em3d import Model3D, rect_mesh
    from rebco_ai.materials.critical_current import KcKim

    class Silent:  # a user's law: no ``field_dependent``, no ``kc_model``
        def kc(self, Bt, Bn, T=None):
            return np.full(np.shape(Bt), 1e4)

        def E(self, K, kc, aux=None):
            return 1e-6 * K, np.full(np.shape(K), 1e-6)

    assert sheet.depends_on_field(Silent()) and not sheet.depends_on_field(Ohmic(1e-6))
    assert not sheet.depends_on_field(PowerLaw(KcConst(1e4), 25.0)) and sheet.depends_on_field(PowerLaw(KcKim(1e4, 0.1), 25.0))
    mesh = rect_mesh(np.linspace(0.0, 4e-3, 3), np.linspace(0.0, 4e-3, 3))
    assert Model3D(mesh, Silent()).self_field and not Model3D(mesh, Ohmic(1e-6)).self_field
    g = np.array([1.0, 2.0])
    assert sheet.parallel_conductance(PowerLaw(KcConst(1e4), 25.0), g) == 0.0
    assert sheet.parallel_conductance(PowerLawCu(KcConst(1e4), 25.0, g_cu=3e6), g) == 3e6
    assert sheet.parallel_conductance(Stabilised(KcConst(1e4), 25.0, 40e-6, 100.0, 20.0), g) is g
    assert sheet.parallel_conductance(OhmicT.copper(40e-6, 100.0, 20.0), g) == 0.0  # its aux is a resistance, and it has no superconductor
