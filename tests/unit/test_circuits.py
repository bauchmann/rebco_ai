"""Networks around a magnet (``rebco_ai.circuits``) against closed forms, the windings as lumped inductors."""

import numpy as np

from rebco_ai.circuits import (
    C,
    Diode,
    L,
    LumpedWindings,
    Network,
    R,
    Switch,
    V,
    Winding,
    bdf,
    cliq,
    energy_extraction,
    esc,
)


def test_bdf_coefficients():
    """Exact for a parabola on unequal steps (order 2) and for a line (order 1)."""
    t = np.array([0.0, 0.3, 0.5])
    for order, f, df in ((2, lambda x: 3 * x * x - x + 2, lambda x: 6 * x - 1), (1, lambda x: 4 * x + 1, lambda x: 4.0)):
        a = bdf(t[2] - t[1], t[1] - t[0], order)
        assert abs(a[0] * f(t[2]) + a[1] * f(t[1]) + a[2] * f(t[0]) - df(t[2])) < 1e-12


def test_series_rlc_discharge():
    """A charged capacitor onto a winding (lumped L) and a resistor: the underdamped closed form. Tolerance 2e-3 of the
    peak current: BDF2 with 400 steps per period (its phase error is second order in the step)."""
    Lm, Cc, Rr, U0 = 0.1, 1e-3, 0.5, 100.0
    net = Network([Winding("m", "a", "0"), R("r", "a", "b", Rr), C("c", "b", "0", Cc, U0)])
    w0, al = 1 / np.sqrt(Lm * Cc), Rr / (2 * Lm)
    wd = np.sqrt(w0 * w0 - al * al)
    t = np.linspace(0, 3 * 2 * np.pi / wd, 1201)
    out = LumpedWindings([[Lm]]).run(net, t)
    I = np.array([o["Iw"][0] for o in out])
    ref = U0 / (wd * Lm) * np.exp(-al * t) * np.sin(wd * t)
    assert np.abs(I - ref).max() < 2e-3 * np.abs(ref).max()
    # the energy: what the capacitor had is in the capacitor, the inductor and the resistor's heat (1 % : rectangle rule)
    vc = net.state["vc"]["c"][0]
    assert abs(0.5 * Cc * vc**2 + 0.5 * Lm * I[-1] ** 2 + out[-1]["energy"]["r"] - 0.5 * Cc * U0**2) < 1e-2 * 0.5 * Cc * U0**2


def test_energy_extraction_with_crowbar():
    """The converter holds the current; at the switch time the current passes to the dump resistor and decays as
    exp(-R t / L), returning through the crowbar diode. 1e-3: BDF2 at 200 steps per time constant."""
    Lm, Rd, I0 = 0.1, 0.05, 1000.0
    net = energy_extraction(Rd, 0.1, I0, V_source=0.0)
    t = np.r_[np.linspace(0, 0.1, 6), 0.1 + np.linspace(0, 3 * Lm / Rd, 601)[1:]]
    out = LumpedWindings([[Lm]]).run(net, t)
    I = np.array([o["Iw"][0] for o in out])
    assert abs(I[5] / I0 - 1) < 1e-4  # held before: only the micro-ohms of the closed switches
    ref = I0 * np.exp(-(Rd + 1e-9 + 1e-6) * (t[5:] - 0.1) / Lm)
    assert np.abs(I[5:] - ref).max() < 1e-3 * I0
    assert out[-1]["on"]["crowbar"] and abs(out[-1]["I"]["dump"] - I[-1]) < 1e-6 * I0
    assert abs(out[-1]["energy"]["dump"] / (0.5 * Lm * I0**2 * (1 - np.exp(-6.0))) - 1) < 1e-2


def test_cliq_on_two_coupled_halves():
    """A CLIQ unit across one half of a short-circuited magnet of two equal halves (L each, mutual M): the unit sees
    the two halves in parallel through the crowbar with their fluxes opposed, L_eq = (L - M) / 2, so it rings at
    1 / sqrt(L_eq C) with the peak current U0 sqrt(C / L_eq), half of it added to one half's current and half taken
    from the other's; the sum of the two halves' flux is untouched. 1 %: the leads' and crowbar's small resistances."""
    Lh, M, Cc, U0, I0 = 0.02, 0.012, 0.05, 500.0, 10000.0
    net = cliq(Cc, U0, 0.0, I0, R_cliq=1e-4, R_crowbar=1e-6)
    Leq = (Lh - M) / 2
    w = 1 / np.sqrt(Leq * Cc)
    t = np.linspace(0, 2 * np.pi / w, 801)
    out = LumpedWindings([[Lh, M], [M, Lh]]).run(net, t)
    I = np.array([o["Iw"] for o in out])
    d = 0.5 * (I[:, 0] - I[:, 1])
    assert abs(np.abs(d).max() / (0.5 * U0 * np.sqrt(Cc / Leq)) - 1) < 1e-2
    k = int(np.abs(d[:300]).argmax())
    assert abs(t[k] / (0.5 * np.pi / w) - 1) < 1e-2  # the first peak a quarter period in
    assert np.abs(0.5 * (I[:, 0] + I[:, 1]) - I0).max() < 2e-3 * I0  # the common current stays: R_crowbar is small
    assert np.sign(I[k, 0] - I0) == -np.sign(I[k, 1] - I0)


def test_two_windings_in_series_through_a_bare_node():
    """Two coupled halves in series, their joint connected to nothing else, are one winding of L = sum(M). Exact, so the
    tolerances are for round-off: 1e-12 of the current, 1e-8 V at the joint (7e-15 and 2e-10 V measured). With the
    nodes' potentials eliminated they were 2e-5 and 1 V: 8 kA times the round-off of the 1e12 ohm that ``gmin`` is."""
    M, I0, t = np.array([[8e-3, 3e-3], [3e-3, 8e-3]]), 8000.0, np.linspace(0, 0.02, 21)
    two = LumpedWindings(M).run(Network([Winding("up", "a", "tap", I0), Winding("low", "tap", "0", I0), R("dump", "0", "a", 0.02)]), t)
    one = LumpedWindings([[M.sum()]]).run(Network([Winding("m", "a", "0", I0), R("dump", "0", "a", 0.02)]), t)
    assert max(np.abs(p["Iw"] - q["Iw"][0]).max() for p, q in zip(two, one, strict=True)) < 1e-12 * I0
    assert max(abs(p["V"]["tap"] - 0.5 * q["V"]["a"]) for p, q in zip(two[1:], one[1:], strict=True)) < 1e-8


def test_diode_blocks_and_conducts():
    """A sine source on a resistor through a diode: the current is the positive half wave minus the threshold."""
    net = Network([V("s", "a", "0", lambda t: 10.0 * np.sin(2 * np.pi * t)), Diode("d", "a", "b", vf=0.7, r_on=1e-3), R("r", "b", "0", 2.0), Winding("w", "b", "0")])
    t = np.linspace(0, 1, 201)
    out = LumpedWindings([[1e9]]).run(net, t, order=1)  # a winding that carries nothing
    i = np.array([o["I"]["r"] for o in out[1:]])
    ref = np.maximum(10.0 * np.sin(2 * np.pi * t[1:]) - 0.7, 0.0) / 2.001
    assert np.abs(i - ref).max() < 1e-3 * ref.max() + 1e-8


def test_netlist_and_spice():
    net = cliq(0.05, 500.0, 0.01, 1e4)
    rows = net.netlist()
    assert [r["kind"] for r in rows] == ["Winding", "Winding", "R", "C", "R", "Switch"] and rows[3]["value"] == "0.05 F, 500 V"
    sp = net.spice(M=[[0.02, 0.012], [0.012, 0.02]])
    assert "LA a tap 0.02 IC=10000" in sp and "KAB LA LB 0.6" in sp and sp.rstrip().endswith(".end")
    assert "Lx a 0 0.5 IC=2" in Network([L("x", "a", "0", 0.5, 2.0), Switch("s", "a", "0", closed=True)]).spice()


def test_esc_discharge_on_coupled_coils():
    """A capacitor fired onto a coil coupled to a free-wheeling magnet. Seen from the capacitor the coil has the
    inductance L2 - M^2 / L1 (the magnet keeps its flux through the crowbar), so the coil's current peaks a quarter
    period of that in, at U0 sqrt(C / L_eff) less the leads' damping, and the magnet's current has then dropped by
    M / L1 of it. After the peak the free-wheel diode holds the capacitor at minus its threshold and resistive drop. 2 %: the crowbar's
    and leads' resistances and the diode thresholds, which the closed form leaves out."""
    L1, L2, M, Cc, U0, I0 = 0.05, 2e-3, 6e-3, 0.05, 400.0, 5000.0
    net = esc(Cc, U0, 0.0, I0, R_esc=1e-4, R_crowbar=1e-5, V_crowbar=0.0, V_diode=0.7)
    Leff = L2 - M * M / L1
    w = 1 / np.sqrt(Leff * Cc)
    t = np.linspace(0, 4 * 0.5 * np.pi / w, 1601)
    out = LumpedWindings([[L1, M], [M, L2]]).run(net, t)
    I = np.array([o["Iw"] for o in out])
    k = int(I[:, 1].argmax())
    assert abs(I[k, 1] / (U0 * np.sqrt(Cc / Leff)) - 1) < 2e-2 and abs(t[k] / (0.5 * np.pi / w) - 1) < 2e-2
    assert abs((I0 - I[k, 0]) / (M / L1 * I[k, 1]) - 1) < 2e-2  # the flux of the short-circuited magnet is kept
    assert out[-1]["on"]["freewheel1"] and I[-1, 1] > 0.9 * I[k, 1]
    assert abs(net.state["vc"]["cap1"][0] / -(0.7 + 0.5e-3 * I[-1, 1]) - 1) < 1e-2  # threshold and the diode's resistance
    assert [r["name"] for r in esc(0.05, 400.0, 0.0, 1e3, n_coils=2).netlist()].count("esc2") == 1


def test_a_network_closes_the_circuits_of_a_sheet_model():
    """One network for both kinds of field model. On two coupled rings of the sheet model (``Model2D``): a resistor
    given as a row (``Diagonal``) and the same resistor as a network element give the same currents (1e-9), and a
    capacitor discharged into a ring rings at 1 / sqrt(L C) (2 % at 200 backward Euler steps per period, which also
    damp it)."""
    from rebco_ai.circuits import Diagonal
    from rebco_ai.conductors.sheet import Ohmic
    from rebco_ai.em2d import Model2D, Sheet

    a, w, rho, Rext = 0.2, 4e-3, 1e-7, 3e-4
    sheets = [Sheet((k * 5e-3, a - 0.5 * w), (k * 5e-3, a + 0.5 * w), Ohmic(rho), group=k, ne=1) for k in range(2)]
    m = Model2D(sheets, [dict(circuit=k, weight=1.0) for k in range(2)], metric="axi")
    m.linear = "direct"
    drive = lambda t: np.array([1e4 * t, 0.0])
    kw = dict(currents=drive, dt0=1e-3, growth=1.0, record_all=True, scheme="euler")
    ref = m.run_circuit(Diagonal({1: (1.0, Rext, 0.0)}, m.nc), 0.05, **kw)
    net = Network([Winding("ring", "a", "0"), R("ext", "a", "0", Rext)]).rows_for({"ring": 1}, m.nc)
    out = m.run_circuit(net, 0.05, **kw)
    I, Ir = np.array([o["I"][1] for o in out]), np.array([o["I"][1] for o in ref])
    assert len(I) == len(Ir) and np.abs(I - Ir).max() < 1e-9 * np.abs(Ir).max() and np.abs(Ir).max() > 0

    Cc, U0, L1 = 2.0, 1.0, m.M[1, 1]
    period = 2 * np.pi * np.sqrt(L1 * Cc)
    m2 = Model2D([Sheet((k * 5e-3, a - 0.5 * w), (k * 5e-3, a + 0.5 * w), Ohmic(1e-12), group=k, ne=1) for k in range(2)], [dict(circuit=k, weight=1.0) for k in range(2)], metric="axi")
    m2.linear = "direct"
    net = Network([Winding("ring", "a", "0"), C("c", "a", "0", Cc, U0)]).rows_for({"ring": 1}, m2.nc)
    out = m2.run_circuit(net, 1.0 * period, currents=lambda t: np.zeros(2), dt0=period / 200, growth=1.0, record_all=True, scheme="euler")
    t, I = np.array([o["t"] for o in out]), np.array([o["I"][1] for o in out])
    k = int(np.abs(I[: len(I) // 2]).argmax())
    assert abs(t[k] / (0.25 * period) - 1) < 0.02 and abs(abs(I[k]) / (U0 * np.sqrt(Cc / L1)) - 1) < 0.05


def test_diodes_start_as_the_windings_currents_leave_them():
    """A magnet at current on its crowbar diode: the diode conducts from the start. It used to start blocking, and
    the first step of a field model had to push the magnet's current through 1e9 ohm before the diode could be
    opened; with a saturating yoke in the loop that step did not converge (LHC dipole at 11.85 kA, 2026-12-20).
    Without current the diode blocks as before, and a diode against the current stays blocking."""
    from rebco_ai.circuits import Diode

    make = lambda i0, a="0", b="x": Network([Winding("magnet", "a", "0", i0), Diode("crowbar", a, b, 0.7), R("crowbar_r", "x", "a", 0.5e-3)])
    assert make(11850.0).state["on"] == {"crowbar": True}
    assert make(0.0).state["on"] == {"crowbar": False}
    assert make(11850.0, "x", "0").state["on"] == {"crowbar": False}
    net = make(100.0)
    U0, Z, _ = net.thevenin(1e-3, bdf(1e-3))
    assert abs(U0[0] + 0.7) < 1e-9 and abs(Z[0, 0] - (0.5e-3 + 1e-6)) < 1e-9  # the winding sees the threshold and the two resistances


def test_a_capacitor_and_an_inductor_of_the_network_under_the_default_scheme():
    """A capacitor discharged into a lossless ring, and the same with an inductor of twice the ring's inductance in
    series, by the default scheme (BDF2): the current's first zero is at half the period 2 pi sqrt(L C) to 0.2 %
    and its peak U0 sqrt(C / L) to 1 % at 100 steps per period, and the peak's error quarters with half the step
    (measured: -2.1, -0.50, -0.12 % at 50, 100, 200 steps; second order, where Euler has -9.2, -4.8, -2.4 %).

    Until 0.122.24 the network was handed its own last state with the BDF2 step's Euler length h / a0, so every rate
    in it was a0 = 3/2 too large: the half period came out sqrt(1.5) = 1.2248 times too long and the peak 1.22
    times too high, at any step (ALGORITHMS dup. 34). Only runs with scheme="euler" were right, which is what the
    test above uses."""
    from rebco_ai.circuits import L
    from rebco_ai.conductors.sheet import Ohmic
    from rebco_ai.em2d import Model2D, Sheet

    a, w, Cc, U0 = 0.2, 4e-3, 2.0, 1.0

    def ring(n, series):
        m = Model2D([Sheet((k * 5e-3, a - 0.5 * w), (k * 5e-3, a + 0.5 * w), Ohmic(1e-12), group=k, ne=1) for k in range(2)], [dict(circuit=k, weight=1.0) for k in range(2)], metric="axi")
        m.linear = "direct"
        Lt = m.M[1, 1] * (3.0 if series else 1.0)
        period = 2 * np.pi * np.sqrt(Lt * Cc)
        el = [Winding("ring", "a", "0"), L("x", "a", "b", 2.0 * m.M[1, 1]), C("c", "b", "0", Cc, U0)] if series else [Winding("ring", "a", "0"), C("c", "a", "0", Cc, U0)]
        out = m.run_circuit(Network(el).rows_for({"ring": 1}, m.nc), period, currents=lambda t: np.zeros(2), dt0=period / n, growth=1.0, record_all=True)
        t, I = np.array([o["t"] for o in out]), np.array([o["I"][1] for o in out])
        s = np.flatnonzero(np.sign(I[1:-1]) != np.sign(I[2:]))[0] + 1
        half = t[s] - I[s] * (t[s + 1] - t[s]) / (I[s + 1] - I[s])
        return half / (0.5 * period) - 1, np.abs(I[: len(I) // 2]).max() / (U0 * np.sqrt(Cc / Lt)) - 1

    for series in (False, True):
        (_, p50), (h100, p100) = ring(50, series), ring(100, series)
        assert abs(h100) < 2e-3 and abs(p100) < 0.01 and abs(p100) < 0.3 * abs(p50)
