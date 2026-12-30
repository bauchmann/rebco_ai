"""Circuits with free currents (``Model2D.step_net``, ``step_circ``, ``run_circuit``, ``circuits``): against
the old code (tests/unit/data/em2d_circuit_reference.json, old-code commit 291f50c) and, independently of it,
against L-R networks the tests assemble themselves, the network's own Jacobians, and the energy books.

Tolerance against the old code: as in test_em2d_model.py. The old code solves every Newton system densely, this
one iteratively to 1e-6 of the true residual, and Newton stops at 1e-8 of the current scale. States are compared
to 1e-6 of their largest value in the run, with floors for quantities that vanish (1e-11 A; 1e-12 V, which is
1e-8 of Ec times a turn length of order 1 m). The step sequence is the reference's by construction.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.circuits import Diagonal, DiodeString, TurnLadder, turn_contact_resistance
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em2d import MU0, Model2D, Sheet
from rebco_ai.kernels import log2d, ring
from rebco_ai.materials.critical_current import KcConst, KcKim

REF = json.loads((Path(__file__).parent / "data" / "em2d_circuit_reference.json").read_text())
QUARTER = log2d.Images(((1, 1, 1.0), (-1, 1, -1.0), (1, -1, 1.0), (-1, -1, -1.0)))


def ladder_model():
    """quarter of a small double racetrack with the turn length lumped: 6 turns, a copper ring soldered to turn 0,
    a separate closed copper ring, a lumped end inductance (make_em2d_circuit_reference.py, case A)"""
    N, rin, pitch, w, gap, Ls = 6, 15e-3, 0.3e-3, 4e-3, 4e-3, 0.3
    law = PowerLaw(KcKim(), n=25.0)
    x = rin + (np.arange(N) + 0.5) * pitch
    P = 2 * Ls + 2 * np.pi * x
    y0, y1 = gap / 2, gap / 2 + w
    sheets = [Sheet((x[k], y0), (x[k], y1), law, group=k, ne=10, grade=0.6) for k in range(N)]
    groups = [dict(circuit=k, weight=1.0, ell=float(P[k])) for k in range(N)]
    cu = Ohmic(3e-10 / 0.5e-3)
    for i in range(2):
        sheets.append(Sheet((rin - 1e-3 + (i + 0.5) * 0.5e-3, y0), (rin - 1e-3 + (i + 0.5) * 0.5e-3, y1), cu, group=0, ne=4))
    xr = rin + N * pitch + 1e-3
    groups.append(dict(circuit=N, weight=1.0, ell=float(2 * Ls + 2 * np.pi * xr)))
    sheets.append(Sheet((xr, y0), (xr, y1), cu, group=N, ne=4))
    m = Model2D(sheets, groups, images=QUARTER)
    r = np.arange(N + 1)
    m.Llump[:, :] = 2e-7 * np.exp(-np.abs(r[:, None] - r[None, :]) / 3.0)
    m.Llump[N, :] = m.Llump[:, N] = 0.0
    return m, N, turn_contact_resistance(2e-7, w, P)


def pancake_model(law=None):
    """half of a 2 x 6-turn no-insulation double pancake, every turn a circuit (case B)"""
    nt, w, r0, pitch = 6, 4e-3, 0.02, 0.15e-3
    law = PowerLaw(KcKim(), n=25.0) if law is None else law
    r = r0 + np.arange(nt) * pitch
    sheets = [Sheet((0.2e-3, r[j]), (0.2e-3 + w, r[j]), law, group=j, ne=12, grade=0.5) for j in range(nt)]
    m = Model2D(sheets, [dict(circuit=j, weight=1.0) for j in range(nt)], images=log2d.Images.half_even_x(), metric="axi")
    return m, nt, turn_contact_resistance(1e-8, w, 2 * np.pi * r)


def compare(got, steps, keys=("x", "u", "I", "z", "V")):
    assert len(got) == len(steps)
    scale = {k: max(np.max(np.abs(s[k]), initial=0.0) for s in steps) for k in keys}
    for a, b in zip(got, steps, strict=True):
        assert a["t"] == pytest.approx(b["t"], abs=1e-12)
        for k in keys:
            floor = 1e-12 if k in ("u", "V") else 1e-11
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-6 * scale[k] + floor, err_msg=f"{k} at t = {b['t']}")
        # powers to 1e-5, with the same floor as the state they are computed from (1e-6 of the largest value of
        # the run): the power of a blocking diode, 1e-8 W beside 6 W, is set by a current below that floor and
        # moves by several percent with the path Newton takes
        for k, v in (b.get("P", {}) if "P" in a else {}).items():
            pmax = max(abs(s["P"][k]) for s in steps)
            assert a["P"][k] == pytest.approx(v, rel=1e-5, abs=1e-6 * pmax + 1e-12)


# ------------------------------------------------------------------ against the old code
@pytest.mark.parametrize("linear", ["krylov", "direct"])
def test_cartesian_ladder_charge_and_extraction_match_the_old_code(linear):
    """Charge through the contacts, hold, then open the supply into a resistor and a diode string, where the
    terminal current becomes an unknown. Lumped turn lengths, a lumped inductance, a soldered copper ring and a
    closed one: every term of the circuit rows. Three calls of run_circuit that continue from each other."""
    m, N, R = ladder_model()
    m.linear = linear
    ref = REF["ladder_cart"]
    np.testing.assert_allclose(m.inductance_uniform(), ref["L_uniform"], rtol=1e-10)
    IT = lambda t: 400.0 * min(t / 0.5, 1.0)
    net = TurnLadder(m.nc, range(N), R, loops=[N], mult=2, I_T=IT)
    out = m.run_circuit(net, 0.5, dt0=5e-3, growth=1.3, dt_max=0.1, record_all=True, scheme="euler")[1:]
    out += m.run_circuit(net, 1.5, t_start=0.5, state=m.last, dt0=1e-2, growth=1.3, dt_max=0.3, record_all=True, scheme="euler")[1:]
    net.extract(1e-4, DiodeString(1e-3, 1e-6))
    out += m.run_circuit(net, 2.5, t_start=1.5, state=dict(m.last, z=[IT(1.5)]), dt0=1e-3, growth=1.3, dt_max=0.2, record_all=True, scheme="euler")[1:]
    compare(out, ref["steps"])
    assert m.stats["direct_solves" if linear == "direct" else "gmres"] > 0
    # the terminal current after the switch is a result: it starts at the supply's value and decays
    zs = np.array([r["z"][0] for r in out if len(r["z"])])
    assert 100.0 < zs[0] < 400.0 and np.all(np.diff(zs) < 0.0) and zs[-1] < 1.0


def test_step_circ_is_the_same_newton_system_as_the_ladder_in_supply_mode():
    m, N, R = ladder_model()
    IT = lambda t: 400.0 * min(t / 0.5, 1.0)
    x, u, I, t = np.zeros(m.N), np.zeros(m.ng), np.zeros(m.nc), 0.0
    got = []
    for s in REF["ladder_cart_circ"]["steps"]:
        tn = s["t"]
        free = {k: (1.0, float(R[k]), -float(R[k]) * IT(tn)) for k in range(N)}
        free[N] = (1.0, 0.0, 0.0)
        x, u, I, V, info = m.step_circ(x, t, tn, np.full(m.nc, np.nan), free, I, x_guess=x, u0=u, I_guess=I)
        assert info["ok"]
        t = tn
        got.append(dict(t=t, x=x, u=u, I=I, V=V))
    compare(got, REF["ladder_cart_circ"]["steps"], keys=("x", "u", "I", "V"))
    compare(got, REF["ladder_cart"]["steps"][:8], keys=("x", "u", "I", "V"))


@pytest.mark.parametrize("linear", ["krylov", "direct"])
def test_axisymmetric_no_insulation_pancake_matches_the_old_code(linear):
    """Finite turn-to-turn contact resistance in axisymmetry, R_k = rho_ct / (w 2 pi r_k): charge, hold, and a
    decay after the terminals are opened (I_T = 0)."""
    m, nt, R = pancake_model()
    m.linear = linear
    ref = REF["pancake_ni_contact"]
    np.testing.assert_allclose(R, ref["R"], rtol=1e-12)
    IT = lambda t: 200.0 * min(t / 2.0, 1.0) if t <= 4.0 else 0.0
    net = TurnLadder(m.nc, range(nt), R, mult=2, I_T=IT)
    out = m.run_circuit(net, 2.0, dt0=0.02, growth=1.3, dt_max=0.25, record_all=True, scheme="euler")[1:]
    out += m.run_circuit(net, 4.0, t_start=2.0, state=m.last, dt0=0.02, growth=1.3, dt_max=0.5, record_all=True, scheme="euler")[1:]
    out += m.run_circuit(net, 4.0 + 1e-3, t_start=4.0, state=m.last, dt0=1e-3, growth=1.0, record_all=True, scheme="euler")[1:]
    out += m.run_circuit(net, 8.0, t_start=4.0 + 1e-3, state=m.last, dt0=5e-3, growth=1.4, dt_max=1.0, record_all=True, scheme="euler")[1:]
    compare(out, ref["steps"])
    I_end_of_ramp = next(r["I"] for r in out if abs(r["t"] - 2.0) < 1e-9)
    assert np.all(I_end_of_ramp < 200.0) and np.all(I_end_of_ramp > 20.0)  # the turns lag the terminal current


# ------------------------------------------------------------------ the network's own pieces
def test_diode_string_and_its_slope():
    d = DiodeString(0.0305, 7.8e-15)
    v, g = d.V(4.0)
    assert v == pytest.approx(0.0305 * np.log1p(4.0 / 7.8e-15), abs=1e-12)
    assert g == pytest.approx((d.V(4.0 + 1e-6)[0] - d.V(4.0 - 1e-6)[0]) / 2e-6, rel=1e-6)
    v0, g0 = d.V(-1e-16)
    assert v0 < 0.0 and g0 == pytest.approx(d.V(0.0)[1])  # continued with the slope at zero


@pytest.mark.parametrize("mode", ["supply", "extract"])
def test_ladder_rows_have_the_jacobians_they_return(mode):
    rng = np.random.default_rng(3)
    nc = 5
    net = TurnLadder(nc, [0, 1, 3], [1e-6, 2e-6, 3e-6], loops=[4], mult=2, I_T=lambda t: 7.0 * t)
    z = np.zeros(0)
    if mode == "extract":
        net.extract(0.3, DiodeString())
        z = np.array([2.5])
    assert net.free == [0, 1, 3, 4] and net.nz == len(z)
    V, I = rng.normal(size=nc), rng.normal(size=nc) * 10
    r, jV, jI, jz = net.rows(1.3, 0.1, V, I, z, z)
    assert r.shape == (4 + len(z),)
    for k in range(nc):
        e = np.zeros(nc)
        e[k] = 1e-6
        np.testing.assert_allclose((net.rows(1.3, 0.1, V + e, I, z, z)[0] - net.rows(1.3, 0.1, V - e, I, z, z)[0]) / 2e-6, jV[:, k], atol=1e-9)
        np.testing.assert_allclose((net.rows(1.3, 0.1, V, I + e, z, z)[0] - net.rows(1.3, 0.1, V, I - e, z, z)[0]) / 2e-6, jI[:, k], atol=1e-9)
    if mode == "extract":
        fd = (net.rows(1.3, 0.1, V, I, z + 1e-6, z)[0] - net.rows(1.3, 0.1, V, I, z - 1e-6, z)[0]) / 2e-6
        np.testing.assert_allclose(fd, jz[:, 0], rtol=1e-6, atol=1e-9)
        assert net.terminal_current(0.0, z) == 2.5
    assert net.terminal_voltage(V) == pytest.approx(2 * (V[0] + V[1] + V[3]))
    with pytest.raises(ValueError, match="only once"):
        TurnLadder(3, [0, 1], 1e-6, loops=[1])


def test_contact_heat_of_the_ladder_goes_to_the_turn_or_is_split_with_the_next_one():
    """R_k (I_T - I_k)^2 of ONE copy: by default into turn k; "split": half into turn k and half into the next
    turn of the ladder, the last contact into its own turn. Loops and other circuits get nothing; nothing is
    lost or made."""
    I, R, turns = np.array([1.0, 2.0, 0.5, 4.0, 9.0]), np.array([1e-6, 2e-6, 3e-6]), [0, 1, 3]
    mk = lambda **kw: TurnLadder(5, turns, R, loops=[4], mult=2, I_T=lambda t: 7.0 * t, **kw)
    P = R * (7.0 - I[turns]) ** 2
    np.testing.assert_allclose(mk(contact_heat="split").heat(1.0, I, []), [P[0] / 2, P[0] / 2 + P[1] / 2, 0.0, P[1] / 2 + P[2], 0.0], rtol=1e-14)
    np.testing.assert_allclose(mk().heat(1.0, I, []), [P[0], P[1], 0.0, P[2], 0.0], rtol=1e-14)
    assert mk(contact_heat=None).heat(1.0, I, []) is None
    for kw in ({}, dict(contact_heat="split")):
        assert 2 * mk(**kw).heat(1.0, I, []).sum() == pytest.approx(mk().power(1.0, I, [])["contacts"], rel=1e-14)  # power: both copies
    share = np.zeros((3, 5))
    share[:, 2], share[0, 0] = 0.25, 0.5  # a quarter of every contact into circuit 2, half of the first into turn 0
    np.testing.assert_allclose(mk(contact_heat=share).heat(1.0, I, []), [P[0] / 2, 0.0, P.sum() / 4, 0.0, 0.0], rtol=1e-14)
    net = mk()
    net.extract(0.3)
    assert net.heat(0.0, I, [5.0]).sum() == pytest.approx(float(np.sum(R * (5.0 - I[turns]) ** 2)))  # the terminal current is z
    assert mk().describe()["contact_heat"] == "turn" and mk(contact_heat=None).describe()["contact_heat"] == "none"
    assert mk(contact_heat=share).describe()["contact_heat"] == "array"
    with pytest.raises(ValueError, match="'split', 'turn', None or an array"):
        mk(contact_heat="next")
    with pytest.raises(ValueError, match=r"shape \(len\(turns\), nc\) = \(3, 5\)"):
        mk(contact_heat=np.zeros((5, 3)))
    with pytest.raises(ValueError, match="at most 1 in sum"):
        mk(contact_heat=np.full((3, 5), 0.3))


def test_a_contact_resistance_that_follows_the_temperature():
    """R(T) per contact; the temperature of a contact is that of the conductor it heats (its own turn, or the
    mean of the two turns it is split between), handed over per circuit by the time loop."""
    area = 4e-3 * 2 * np.pi * np.array([0.02, 0.021, 0.022])
    R = turn_contact_resistance(lambda T: 1e-10 * T, 4e-3, 2 * np.pi * np.array([0.02, 0.021, 0.022]))
    np.testing.assert_allclose(R(np.array([10.0, 20.0, 40.0])), 1e-10 * np.array([10.0, 20.0, 40.0]) / area, rtol=1e-14)
    mk = lambda **kw: TurnLadder(5, [0, 1, 3], R, loops=[4], I_T=lambda t: 7.0, **kw)
    net = mk(T0=20.0)
    np.testing.assert_allclose(net.R, 2e-9 / area, rtol=1e-14)
    Tc = np.array([10.0, 30.0, np.nan, 50.0, 99.0])  # circuit 2 has no sheets, circuit 4 is a loop
    net.set_temperature(Tc)
    np.testing.assert_allclose(net.T_contact, [10.0, 30.0, 50.0])
    np.testing.assert_allclose(net.R, 1e-10 * np.array([10.0, 30.0, 50.0]) / area, rtol=1e-14)
    I = np.array([1.0, 2.0, 0.0, 4.0, 0.0])
    assert net.power(0.0, I, [])["contacts"] == pytest.approx(float(np.sum(net.R * (7.0 - I[[0, 1, 3]]) ** 2)))
    split = mk(T0=[20.0, 20.0, 20.0], contact_heat="split")
    split.set_temperature(Tc)
    np.testing.assert_allclose(split.T_contact, [20.0, 40.0, 50.0])  # between turns 0 and 1, 1 and 3; the last on its own
    cold = mk(T0=20.0, contact_heat=None)
    cold.set_temperature(Tc)
    np.testing.assert_allclose(cold.T_contact, [10.0, 30.0, 50.0])  # heats nothing, but sits on its turn
    assert net.describe()["contact_resistance_follows_temperature"] and not TurnLadder(5, [0, 1], 1e-6).describe()["contact_resistance_follows_temperature"]
    fixed = TurnLadder(5, [0, 1, 3], [1e-6, 2e-6, 3e-6])
    fixed.set_temperature(Tc)
    np.testing.assert_allclose(fixed.R, [1e-6, 2e-6, 3e-6])  # a constant R stays what it is
    with pytest.raises(ValueError, match="needs T0"):
        mk()
    with pytest.raises(ValueError, match="one finite, non-negative resistance per turn"):
        TurnLadder(5, [0, 1, 3], lambda T: np.ones(2), T0=20.0)
    share = np.zeros((3, 5))
    share[:, 2] = 1.0
    with pytest.raises(ValueError, match="a circuit that has no sheets"):
        mk(T0=20.0, contact_heat=share).set_temperature(Tc)


def test_network_heat_is_spread_over_the_surface_of_each_circuit():
    """``Model2D.network_heat``: element powers in the units of the sheet loss (W in axisymmetry, W/m in a
    Cartesian model), uniform per surface within a circuit, and adding up to what the network deposits there:
    sum_e p_e ell_e = P_c, with a lumped turn length ell as well as without."""

    class Net:
        def __init__(self, P):
            self.P = P

        def heat(self, t, I, z):
            return self.P

    m, nt, _ = pancake_model()
    P = np.arange(1.0, nt + 1)
    P[2] = 0.0
    p = m.network_heat(Net(P), 0.0, None, None)
    ec = m.gc[m.sheet_group][m.esheet]
    np.testing.assert_allclose(np.bincount(ec, weights=p), P, rtol=1e-13)
    for c in range(nt):
        assert np.ptp((p / m.hw)[ec == c]) <= 1e-12 * np.max(p / m.hw)  # uniform per surface: hw is 2 pi r h here
    assert m.network_heat(Net(None), 0.0, None, None) is None and m.network_heat(object(), 0.0, None, None) is None
    with pytest.raises(ValueError, match=r"one power per circuit \(6\)"):
        m.network_heat(Net(np.ones(3)), 0.0, None, None)
    # Cartesian, two turns of different lumped length, the second made of two tapes in parallel
    law = PowerLaw(KcConst(6e4), n=25.0)
    sh = [Sheet((0.0, y), (4e-3, y), law, group=g, ne=5, grade=0.5) for y, g in ((0.0, 0), (2e-4, 1), (3e-4, 1))]
    mc = Model2D(sh, [dict(circuit=0, weight=1.0, ell=0.3), dict(circuit=1, weight=1.0, ell=0.7)])
    pc = mc.network_heat(Net(np.array([2.0, 5.0])), 0.0, None, None)  # W
    ecc = mc.gc[mc.sheet_group][mc.esheet]
    np.testing.assert_allclose(np.bincount(ecc, weights=pc * mc.ell_e), [2.0, 5.0], rtol=1e-13)
    np.testing.assert_allclose(np.bincount(ecc, weights=pc), [2.0 / 0.3, 5.0 / 0.7], rtol=1e-13)  # W/m of turn
    assert pc[mc.esheet == 1].sum() == pytest.approx(pc[mc.esheet == 2].sum())  # the two tapes of turn 1 share it


def test_contact_resistance_helper():
    assert turn_contact_resistance(1e-8, 4e-3, 2 * np.pi * 0.05) == pytest.approx(1e-8 / (4e-3 * 2 * np.pi * 0.05))


# ------------------------------------------------------------------ L-R networks assembled by the test
def test_ohmic_ring_decays_with_the_right_time_constant():
    """A single-element band short-circuited on itself is a one-degree-of-freedom L/R circuit. L is the model's
    own M[0, 0] (the ring kernel), R is derived here from sheet physics alone: resistivity times circumference
    over width. Without the 2 pi r weight on the resistive term R would be off by the circumference.
    Against implicit Euler's own solution I_n = I_0 / (1 + R dt / L)^n, which the solver must reproduce for a
    linear law, and against the exponential."""
    a, w, rho, I0 = 0.4, 2e-3, 1e-6, 100.0
    m = Model2D([Sheet((0.0, a - 0.5 * w), (0.0, a + 0.5 * w), Ohmic(rho), group=0, ne=1)], [dict(circuit=0, weight=1.0)], metric="axi")
    L = float(m.M[0, 0])
    R = rho * (2.0 * np.pi * a) / w
    tau = L / R
    assert tau == pytest.approx(MU0 * a * (np.log(8 * a / (w * np.exp(-1.5))) - 2.0) / R, rel=1e-3)
    dt = 0.05 * tau
    x, I, t = m.Uinc @ np.array([I0]), np.array([I0]), 0.0
    for k in range(20):
        x, _, I, V, info = m.step_circ(x, t, t + dt, np.array([np.nan]), {0: (1.0, 0.0, 0.0)}, I)
        t += dt
        assert info["ok"] and abs(V[0]) < 1e-12
        assert I[0] == pytest.approx(I0 / (1.0 + dt / tau) ** (k + 1), rel=1e-9)
    assert I[0] == pytest.approx(I0 * np.exp(-t / tau), rel=0.03)


@pytest.mark.parametrize("linear", ["krylov", "direct"])
def test_coupled_pancake_stack_decay_spectrum(linear):
    """Four coaxial shorted bands left to decay from a current in one of them. The reference is assembled here
    from the ring kernel and from R = rho (2 pi a) / w, not from model.M, so Dx^T P Dx, the mu0 and the
    per-element weight are all on trial. With one element per band the unknowns are the band currents, the
    discrete system is exactly M dI/dt + R I = 0, and implicit Euler gives I_{n+1} = (M + dt R)^{-1} M I_n."""
    N, a, w, dz, rho = 4, 0.3, 4e-3, 6e-3, 2e-7
    sheets = [Sheet((k * dz, a - 0.5 * w), (k * dz, a + 0.5 * w), Ohmic(rho), group=k, ne=1) for k in range(N)]
    m = Model2D(sheets, [dict(circuit=k, weight=1.0) for k in range(N)], metric="axi")
    m.linear = linear
    Mref = MU0 * ring.potential_matrix_axi(m.E, order=12) / np.outer(m.h, m.h)  # K = I / h on a one-element band
    Rref = np.diag(rho * (2.0 * np.pi * a) / m.h)
    assert np.max(np.abs(m.M / Mref - 1.0)) < 1e-12
    assert np.min(np.abs(Mref[0, 1:] / Mref[0, 0])) > 0.3  # genuinely coupled
    lam = np.sort(np.linalg.eigvals(np.linalg.solve(Mref, Rref)).real)
    assert lam[0] > 0.0 and lam[-1] / lam[0] > 3.0  # several decay modes, well separated
    dt = 0.2 / lam[-1]
    I = np.array([1000.0, 0.0, 0.0, 0.0])
    x, Iref, t = m.Uinc @ I, I.copy(), 0.0
    step = np.linalg.solve(Mref + dt * Rref, Mref)
    free = {k: (1.0, 0.0, 0.0) for k in range(N)}
    for _ in range(25):
        x, _, I, _, info = m.step_circ(x, t, t + dt, np.full(N, np.nan), free, I)
        t += dt
        Iref = step @ Iref
        assert info["ok"]
        assert np.max(np.abs(I - Iref)) < (1e-7 if linear == "direct" else 1e-5) * np.max(np.abs(Iref))
    assert np.max(np.abs(I)) < 0.5 * 1000.0


def test_resistor_rows_and_a_prescribed_neighbour():
    """Two coupled rings: ring 0 carries a prescribed ramp, ring 1 is closed through an external resistor in
    series with its own. For a linear law: (L11 + dt (R1 + Rext)) I1' = L11 I1 - L10 (I0' - I0)."""
    a, w, rho, Rext = 0.2, 4e-3, 1e-7, 3e-4
    sheets = [Sheet((k * 5e-3, a - 0.5 * w), (k * 5e-3, a + 0.5 * w), Ohmic(rho), group=k, ne=1) for k in range(2)]
    m = Model2D(sheets, [dict(circuit=k, weight=1.0) for k in range(2)], metric="axi")
    m.linear = "direct"
    R1 = rho * 2 * np.pi * a / w
    net = Diagonal({1: (1.0, Rext, 0.0)}, m.nc)
    out = m.run_circuit(net, 0.05, currents=lambda t: np.array([1e4 * t, 0.0]), dt0=1e-3, growth=1.0, record_all=True, scheme="euler")
    I1 = 0.0
    for r0, r1 in pairwise(out):
        dt = r1["t"] - r0["t"]
        I1 = (m.M[1, 1] * I1 - m.M[1, 0] * 1e4 * dt) / (m.M[1, 1] + dt * (R1 + Rext))
        assert r1["I"][0] == pytest.approx(1e4 * r1["t"], rel=1e-12)
        assert r1["I"][1] == pytest.approx(I1, rel=1e-8)
        assert r1["V"][1] == pytest.approx(-Rext * I1, rel=1e-8)  # the row itself
    assert out[-1]["I"][1] < 0.0  # Lenz
    assert out[-1]["Enet"]["resistors"] > 0.0


def test_free_circuits_need_no_prescribed_value_and_the_others_do():
    m, nt, R = pancake_model(Ohmic(1e-6))
    net = TurnLadder(m.nc, range(nt - 1), R[:-1], I_T=lambda t: 1.0)
    x, u, I, z = np.zeros(m.N), np.zeros(m.ng), np.zeros(m.nc), np.zeros(0)
    with pytest.raises(ValueError, match="finite"):
        m.step_net(x, 0.0, 0.1, np.full(m.nc, np.nan), net, I, z)
    presc = np.full(m.nc, np.nan)
    presc[nt - 1] = 3.0
    _, _, I, _, _, info = m.step_net(x, 0.0, 0.1, presc, net, I, z)
    assert info["ok"] and I[nt - 1] == pytest.approx(3.0, abs=1e-9)
    with pytest.raises(ValueError, match="unknowns z"):
        m.run_circuit(net, 1.0, state=dict(x=x, u=u, I=I, z=np.zeros(2)), scheme="euler")


# ------------------------------------------------------------------ the time loop and its books
def test_energy_books_of_a_charge_and_a_discharge_close():
    """No-insulation pancake, charged through its contacts and then left with open terminals. In axisymmetry
    the lumped length is 1, so implicit Euler's energy identity holds to solver tolerance:
        energy through the terminals = sheet loss + change of magnetic energy + numerical dissipation,
    and the network's book ties the terminals to the supply: U I_T = sum_k V_k I_k + contact loss, at every
    step. After the discharge the stored energy has gone into the contacts and the sheets."""
    m, nt, R = pancake_model(PowerLaw(KcConst(6e4), n=25.0))
    m.linear = "direct"
    IT = lambda t: 150.0 * min(t / 2.0, 1.0) if t <= 3.0 else 0.0
    net = TurnLadder(m.nc, range(nt), R, mult=2, I_T=IT)
    out = m.run_circuit(net, 10.0, breakpoints=[2.0, 3.0], record=[3.0, 10.0], dt0=5e-3, growth=1.2, dt_max=lambda t: 0.1 if t < 3.0 else 0.4, scheme="euler")
    tr = m.trace
    assert [r["t"] for r in out] == [3.0, 10.0]
    for r in out:
        assert r["Wsrc"] == pytest.approx(r["Q"] + r["W"] + r["Dnum"], rel=1e-7)
    t, V, I = tr["t"], tr["V"], tr["I"]
    for k in range(1, len(t)):
        U = net.terminal_voltage(V[k])
        assert U * IT(t[k]) == pytest.approx(2 * float(V[k] @ I[k]) + tr["P"][k]["contacts"], rel=1e-9, abs=1e-12)
    charged, end = out
    assert end["W"] < 0.02 * charged["W"]
    # What the contacts and the sheets take on the discharge is the field energy that goes: the trapezoid books of
    # the second-order scheme (the default), on the same steps: measured 3.5e-3 apart (3.8e-4 at half the steps),
    # asserted 1e-2. The terminal current jumps at 3 s, and the step after a breakpoint books the network by the
    # end-point rule (0.122.47). Until then the trapezoid went across the jump, which hid part of the excess that
    # the trapezoid book of an EULER run has on a decay (KNOWN_ISSUES, 0.15.0): this assertion was made on the
    # Euler run above and held to 3 % by that cancellation; without it Euler's trapezoid book is 9.6 % high here,
    # which is why the documentation says to quote Q with "euler" and Qtr, Enet with "bdf2".
    m2 = pancake_model(PowerLaw(KcConst(6e4), n=25.0))[0]
    m2.linear = "direct"
    c2, e2 = m2.run_circuit(TurnLadder(m2.nc, range(nt), R, mult=2, I_T=IT), 10.0, breakpoints=[2.0, 3.0], record=[3.0, 10.0], dt0=5e-3, growth=1.2, dt_max=lambda t: 0.1 if t < 3.0 else 0.4)
    released = (e2["Enet"]["contacts"] - c2["Enet"]["contacts"]) + (e2["Qtr"] - c2["Qtr"])
    assert released == pytest.approx(c2["W"] - e2["W"], rel=1e-2)
    assert m.energy_circuits(charged["x"], charged["I"]) * 2 == pytest.approx(charged["W"])
    assert m.energy(charged["x"]) == pytest.approx(charged["W"], rel=1e-12)  # ell = 1: the mirror image is the copy


def test_an_event_switches_the_network_inside_one_run():
    """Opening the supply into a dump resistor as an event of one run gives what two runs joined by hand give."""
    IT = lambda t: 100.0 * min(t / 1.0, 1.0)
    diode = DiodeString(0.03, 1e-12)

    def build():
        m, nt, R = pancake_model()
        return m, TurnLadder(m.nc, range(nt), R, mult=2, I_T=IT)

    m1, net1 = build()
    seen = {}

    def switch(state):
        seen.update(t=state["t"], I=state["I"].copy())
        net1.extract(0.01, diode)
        return [IT(state["t"])]

    out1 = m1.run_circuit(net1, 1.6, events={1.2: switch}, breakpoints=[1.0], record=[1.2, 1.6], dt0=0.01, dt_max=0.1, scheme="euler")
    m2, net2 = build()
    m2.run_circuit(net2, 1.2, breakpoints=[1.0], dt0=0.01, dt_max=0.1, scheme="euler")
    net2.extract(0.01, diode)
    out2 = m2.run_circuit(net2, 1.6, t_start=1.2, state=dict(m2.last, z=[100.0]), record=[1.6], dt0=0.01, dt_max=0.1, scheme="euler")
    assert seen["t"] == pytest.approx(1.2) and len(out1) == 2 and len(out1[0]["z"]) == 1
    np.testing.assert_allclose(out1[-1]["I"], out2[-1]["I"], rtol=1e-9)
    np.testing.assert_allclose(out1[-1]["z"], out2[-1]["z"], rtol=1e-9)
    assert 0.0 < out1[-1]["z"][0] < 100.0
    assert out1[-1]["Enet"]["ee"] > 0.0 and out1[-1]["Enet"]["diode"] > 0.0
    assert net1.describe()["mode"] == "extract"


def test_error_driven_steps_follow_a_decay():
    """A linear two-ring decay with error-driven steps: fewer steps than the fixed grid for the same accuracy,
    judged against the matrix exponential."""
    a, w, rho = 0.1, 4e-3, 5e-8
    sheets = [Sheet((k * 6e-3, a - 0.5 * w), (k * 6e-3, a + 0.5 * w), Ohmic(rho), group=k, ne=1) for k in range(2)]
    m = Model2D(sheets, [dict(circuit=k, weight=1.0) for k in range(2)], metric="axi")
    m.linear = "direct"
    R = np.diag(rho * 2 * np.pi * a / m.h)
    lam, T = np.linalg.eig(np.linalg.solve(m.M, R))
    I0 = np.array([500.0, 0.0])
    t_end = 3.0 / lam.real.min()
    exact = (T @ np.diag(np.exp(-lam * t_end)) @ np.linalg.solve(T, I0)).real
    state = dict(x=m.Uinc @ I0, u=np.zeros(2), I=I0)
    net = Diagonal({0: (1.0, 0.0, 0.0), 1: (1.0, 0.0, 0.0)}, m.nc)
    err, steps = [], []
    for rtol in (1e-3, 1e-5):
        out = m.run_circuit(net, t_end, state=state, record=[t_end], dt0=1e-4 * t_end, lte=dict(rtol=rtol, atol=10.0 * rtol), scheme="euler")
        err.append(np.max(np.abs(out[-1]["I"] - exact)) / np.max(np.abs(exact)))
        steps.append(m.nsteps)
        # the loss is the energy that left, in the trapezoid book to second order
        assert m.last["Qtr"] == pytest.approx(0.5 * float(I0 @ m.M @ I0) - out[-1]["W"], rel=0.02 if rtol == 1e-3 else 0.002)
    # a per-step tolerance: the global error is a multiple of it, and falls with it at first order in the step
    assert err[0] < 0.1 and err[1] < 0.2 * err[0]
    assert 20 < steps[0] < steps[1] < 3000


def test_lumped_turn_length_with_the_return_leg_as_an_image():
    """With the return leg as an x-image, ell is the conductor length of the whole turn (both legs): ell = 2 m
    gives the inductance of 1 m of a go-and-return line, (mu0 / pi) ln(d / gmd), and the circuit voltage for a
    current ramp is that inductance times dI/dt."""
    w, d = 4e-3, 0.1
    m = Model2D([Sheet((d / 2, -w / 2), (d / 2, w / 2), PowerLaw(KcConst(1e5)), group=0, ne=40)], [dict(circuit=0, weight=1.0, ell=2.0)],
                images=log2d.Images.half_odd_x())  # fmt: skip
    L = 4e-7 * np.log(d / (w * np.exp(-1.5)))
    assert m.inductance_uniform()[0, 0] == pytest.approx(L, rel=1e-3)
    np.testing.assert_allclose(m.Vu, [[-2.0]])
    m.Llump[0, 0] = 0.5 * L
    x = m.Uinc @ np.array([1.0])
    assert m.energy_circuits(x, np.array([1.0])) == pytest.approx(0.5 * 1.5 * L, rel=1e-3)
