"""The network of thermal nodes (``thermal.lumped``) against quadratures of the same material laws."""

import numpy as np

from rebco_ai.materials import cryo
from rebco_ai.thermal.lumped import Builder, current_sharing

CU, RHO = cryo.fit("copper", "cv"), cryo.fit("copper", "rho")
KAP_K, KAP_CV = cryo.fit("kapton", "k"), cryo.fit("kapton", "cv")
A_CU, A_SC, RRR, B = 15e-6, 9e-6, 150.0, 5.0
nbti = lambda T, ix: cryo.fit("nbti", "cv")(T, B, superconducting=False)
copper = lambda T, ix: CU(T)


def test_hot_spot_against_the_miits_integral():
    """One adiabatic cable at constant current above its critical temperature: the time to reach a temperature is
    integral of C(T) A_cu / rho(T) dT over I^2. From 10 K to about 300 K in 400 second-order steps, the temperature
    agrees with the time the quadrature gives for it to 2e-3 (the step error; the heat capacity alone rises a
    thousandfold on the way, which a lagged heat capacity would not survive)."""
    b = Builder()
    b.nodes(1, [(copper, A_CU), (nbti, A_SC)])
    net = b.build()
    I = 12000.0
    heat = lambda T: (RHO(T, RRR, B) / A_CU * I**2, np.zeros(1))
    Tq = np.geomspace(10.0, 320.0, 20001)
    f = (A_CU * CU(Tq) + A_SC * nbti(Tq, None)) * A_CU / RHO(Tq, RRR, B) / I**2
    tq = np.r_[0.0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(Tq))]
    t_end = float(np.interp(300.0, Tq, tq))
    st = net.start(10.0)
    for t in np.linspace(0, t_end, 401)[1:]:
        st = net.step(st, t, heat)
    assert abs(st["T"][0] / 300.0 - 1) < 2e-3
    assert 0.05 < t_end < 2.0  # tenths of a second for an LHC-like cable at 12 kA: the order ROXIE's MIITs give


def test_a_resolved_layer_against_the_conductivity_integral():
    """Two cables with a polyimide layer between them, one heated and one on a bath. In the steady state the heat flow
    is (width / thickness) x integral of k dT across the layer exactly; with nodes through the thickness the network
    approaches it (6 nodes: 1e-3 here), while one link at the mean temperature is off by several per cent when the
    two sides are tens of kelvin apart. Before the steady state the total enthalpy rises by exactly the heat put in less
    the heat to the bath (1e-9: the step is implicit in the enthalpy)."""
    w, d, P = 15e-3, 0.25e-3, 120.0
    k = lambda T: KAP_K(T)
    cv = lambda T, ix: KAP_CV(T)

    def steady(n):
        b = Builder()
        c = b.nodes(2, [(copper, A_CU)])
        b.layer(c[:1], c[1:], k, cv, d, w, n=n)
        b.bath(c[1:], 1e6, 4.0)
        net = b.build()
        st = net.start(4.0)
        for t in np.geomspace(1e-3, 1e4, 60):
            st = net.step(st, t, np.r_[P, np.zeros(net.n - 1)], order=1)
        return st["T"][0]

    Tq = np.linspace(4.0, 200.0, 200001)
    flow = w / d * np.r_[0.0, np.cumsum(0.5 * (k(Tq[1:]) + k(Tq[:-1])) * np.diff(Tq))]
    exact = float(np.interp(P, flow, Tq))
    assert 20.0 < exact < 150.0
    err = {n: abs(steady(n) / exact - 1) for n in (0, 1, 3, 6)}
    assert err[6] < 1e-3 and err[3] < 5e-3 and err[0] > 3 * err[3] and err[0] > 0.01

    b = Builder()
    c = b.nodes(2, [(copper, A_CU), (nbti, A_SC)])
    b.layer(c[:1], c[1:], k, cv, d, w, n=3)
    net = b.build()
    st = net.start(4.0)
    Pv = np.r_[P, np.zeros(net.n - 1)]
    for t in np.linspace(0, 0.5, 26)[1:]:
        st = net.step(st, t, Pv)
    assert abs(st["H"].sum() / (P * 0.5) - 1) < 1e-9 and st["T"][0] > st["T"][2] > st["T"][1] >= 4.0


def test_current_sharing_laws():
    """The sharp law: no field below Ic, the matrix's resistance for the excess. The power law tends to it for a large
    exponent, is below it everywhere above Ic (the superconductor carries more than Ic there), and its slope is the
    derivative of its field (1e-5, central difference)."""
    rho, I = 3e-10, np.array([500.0, 999.0, 1500.0, 4000.0])
    E0, dE0 = current_sharing(I, 1000.0, rho, A_CU)
    assert np.all(E0[:2] == 0) and np.allclose(E0[2:], rho / A_CU * np.array([500.0, 3000.0])) and np.allclose(dE0, [0, 0, rho / A_CU, rho / A_CU])
    E, dE = current_sharing(I, 1000.0, rho, A_CU, n=40)
    assert np.all(E[2:] < E0[2:]) and E[0] < 1e-12  # at 1.5 Ic the superconductor still carries 1.18 Ic for n = 40
    assert np.all(current_sharing(I, 1000.0, rho, A_CU, n=2000)[0][2:] > 0.98 * E0[2:])
    h = 1e-3
    fd = (current_sharing(I + h, 1000.0, rho, A_CU, n=40)[0] - current_sharing(I - h, 1000.0, rho, A_CU, n=40)[0]) / (2 * h)
    assert np.abs(dE[1:] - fd[1:]).max() < 1e-5 * fd[1:].max()
    assert current_sharing(2000.0, 0.0, rho, A_CU, n=40)[0] == rho / A_CU * 2000.0  # no superconductor left: the matrix alone
