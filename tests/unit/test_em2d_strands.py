"""Strands as coupled line currents and dipoles (``em2d.strands``): kernels, the interfilament loop of one strand,
the interstrand network of one cable against M.N. Wilson's formula, dense against compressed."""

import numpy as np
import pytest

from rebco_ai.coils.cross_section import line_field, line_harmonics
from rebco_ai.em2d.strands import (
    MU0,
    StrandDynamics,
    StrandOperators,
    band_conductance,
    dipole_harmonics,
    reduced_conductance,
)
from rebco_ai.kernels.log2d import Images


def _cable(N, h, y0=0.0):
    n, w = N // 2, N / 4 * h
    x = np.r_[(np.arange(n) + 0.5) * w / n, w - (np.arange(n) + 0.5) * w / n] - w / 2
    return np.c_[x, np.r_[np.full(n, h / 4), np.full(n, -h / 4)] + y0], w


@pytest.mark.parametrize("images", [None, Images.quarter_odd(), Images.sector(4, mirror=1)])
def test_kernels_are_those_of_line_currents(images):
    """A moment is a pair of opposite line currents, its images the images of the pair; B <- i is ``line_field``;
    A <- m is the transpose of B <- i (reciprocity). The pair is 1e-7 m apart with 1e7 A: its field carries the
    rounding of that difference, 1e-16 x 1e7 x (1e-7 m / distance), so 1e-5 is asked, not rounding."""
    rng = np.random.default_rng(1)
    xy, m, i = rng.uniform(0.01, 0.05, (30, 2)), rng.normal(size=(30, 2)), rng.normal(size=30)
    o = StrandOperators(xy, 4e-4, images=images)
    d = 1e-7
    off = 0.5 * d * np.c_[-m[:, 1], m[:, 0]]
    pts, cur = np.r_[xy + off, xy - off], np.r_[np.full(30, 1 / d), np.full(30, -1 / d)]
    ref = []
    for k in range(30):
        own = np.zeros(60, bool)
        own[[k, 30 + k]] = True
        ref.append(np.ravel(line_field(xy[k : k + 1], pts, cur, images=images, own=0)) - np.ravel(line_field(xy[k : k + 1], pts[own], cur[own], own=0)))
    ref = np.array(ref)
    assert np.abs(o.B_of_m(m) - ref).max() < 1e-5 * np.abs(ref).max()
    ref = np.array(line_field(xy, xy, i, images=images)).T
    assert np.abs(o.B_of_i(i) - ref).max() < 1e-12 * np.abs(ref).max()
    assert np.abs(o._am.dense - o._bi.dense.T).max() < 1e-12 * np.abs(o._am.dense).max()
    assert np.abs(o._mm.dense - o._mm.dense.T).max() < 1e-12 * np.abs(o._mm.dense).max()
    h1, h2 = dipole_harmonics(xy, m, 0.017, images=images, nmax=8), line_harmonics(pts, cur, 0.017, images=images, nmax=8)
    assert np.abs(h1 - h2).max() < 1e-7 * np.abs(h2).max()


def test_one_free_strand_has_the_time_constant_given():
    """M = -(2 tau / mu0) dB/dt in a ramp, the loss mu0 M^2 area / (2 tau), and a decay with tau once the ramp stops:
    implicit Euler's (1 + dt/tau)^-n exactly, which is e^-1 to first order in dt/tau."""
    a, tau, rate = 4e-4, 0.02, 0.5
    sd = StrandDynamics(StrandOperators([[0.0, 0.0]], a), lambda t: (np.array([[0.0, rate * min(t, 1.0)]]), np.zeros(1)), tau=tau)
    n = 400
    out = sd.run(np.linspace(0.0, 1.2, 6 * n + 1))
    M = np.array([s["m_if"][0, 1] for s in out]) / (np.pi * a * a)
    Mref = -2 * tau / MU0 * rate
    assert abs(M[5 * n] / Mref - 1) < 1e-9
    assert abs(out[5 * n]["P_if"][0] / (Mref**2 * MU0 / (2 * tau) * np.pi * a * a) - 1) < 1e-9
    dt = 1.2 / (6 * n)
    assert abs(M[5 * n + n // 10] / M[5 * n] - (1 + dt / tau) ** -(n // 10)) < 1e-6  # the Newton tolerance, 1e-9 of 0.5 T, on a decaying M


@pytest.mark.parametrize("N,tau_ms", [(16, 2.913), (28, 10.261)])
def test_one_cable_against_wilson_and_its_own_modes(N, tau_ms):
    """The network of one band in a field ramp across the broad face. Steady moment against Wilson's
    Lp N (N - 1) w^2 / (120 Rc) dB/dt: 0.6 % and 1.7 % above it for 16 and 28 strands (the discrete contacts; 3 % asked).
    The slowest decay against the largest eigenvalue of T L (``docs/dev/lts_dynamics/iscc_network.py``), 0.5 % asked
    for a step of tau / 200."""
    Lp, Rc, h = 0.1, 100e-6, 2e-3
    xy, w = _cable(N, h)
    T = band_conductance(N, Lp, Rc)
    assert np.abs(T - T.T).max() < 1e-12 * np.abs(T).max() and np.abs(T.sum(axis=0)).max() < 1e-9 * np.abs(T).max()
    sd = StrandDynamics(StrandOperators(xy, h / 4), lambda t: (np.c_[np.zeros(N), np.full(N, min(t, 1.0))], -xy[:, 0] * min(t, 1.0)), cables=[(np.arange(N), T)])
    tau = 1e-3 * tau_ms
    ts = np.r_[np.linspace(0, 1, 201), 1 + np.linspace(0, 10 * tau, 2001)[1:]]
    out = sd.run(ts)
    mom = np.array([s["i"] @ xy[:, 0] for s in out])
    assert abs(mom[200] / (Lp * N * (N - 1) * w * w / (120 * Rc)) - 1) < 0.03
    assert abs(out[200]["i"].sum()) < 1e-9 * np.abs(out[200]["i"]).max()
    assert abs(out[200]["P_is"][0] + out[200]["i"] @ xy[:, 0] * -1.0) < 1e-9 * out[200]["P_is"][0]  # P = -i . dA/dt
    assert abs((ts[1600] - ts[800]) / np.log(mom[800] / mom[1600]) / tau - 1) < 5e-3


def test_a_stack_dense_compressed_and_with_two_currents_per_cable():
    """Eight cables with interfilament currents in a field ramp at 60 degrees. Compressed (blocks to 1e-9) against
    dense: 1e-7 asked of fields and currents. Two current patterns per cable (``reduced_conductance``, Wilson's model
    with inductances) against the full network: the cables' moments within 1 % in the ramp (measured 0.3 %)."""
    N, h, nc = 16, 2e-3, 8
    cabs = [_cable(N, h, 1.2 * h * j)[0] for j in range(nc)]
    xy = np.concatenate(cabs)
    n = len(xy)
    T = band_conductance(N, 0.1, 100e-6, 20e-6)
    Tr = reduced_conductance(T, np.c_[-cabs[0][:, 0], cabs[0][:, 1]])
    bx, by = np.cos(np.pi / 3), np.sin(np.pi / 3)
    src = lambda t: (np.c_[np.full(n, bx * min(t, 0.1)), np.full(n, by * min(t, 0.1))], (xy[:, 1] * bx - xy[:, 0] * by) * min(t, 0.1))
    res = {}
    for name, c, TT in (("dense", None, T), ("hmat", dict(tol=1e-9, leaf=16), T), ("two", None, Tr)):
        sd = StrandDynamics(StrandOperators(xy, h / 4, compress=c), src, tau=5e-3, cables=[(np.arange(N) + j * N, TT) for j in range(nc)])
        res[name] = sd.run(np.linspace(0, 0.15, 31))
        assert sd.stats["gmres_fail"] == 0
    for k in (10, 20, 30):
        a, b, c = (res[q][k] for q in ("dense", "hmat", "two"))
        for q in ("B", "i", "m_if"):
            assert np.abs(a[q] - b[q]).max() < 1e-7 * np.abs(a[q]).max()
        if k <= 20:
            assert abs((c["i"] @ xy[:, 0]) / (a["i"] @ xy[:, 0]) - 1) < 0.01


def test_second_order_steps_and_step_control():
    """One cable and interfilament currents in a field that rises as sin^2 and stays. Against a reference with 6400
    BDF2 steps the moment at the end of the rise is wrong by a factor ~4 less for each halving of the BDF2 step and ~2
    less for implicit Euler (orders 2 and 1; 3 and 1.6 asked). The controlled run, with a LOCAL tolerance of 1e-5 per
    step, ends 6.9e-4 from the reference in 350 steps (2e-3 asked; 3.5e-3 at 1e-4 in 172, 1.9e-2 at 1e-3 in 85: the
    accumulated error is some 20 to 70 times the tolerance), and its harmonics are those of the currents as line
    currents. (Until 0.122.8 the tolerance at a block's largest entry was 2 rtol, not rtol: 287, 141 and 70 steps for
    1.1e-3, 5.6e-3 and 3.6e-2. The same error per step taken.)"""
    N, h = 16, 2e-3
    xy, _ = _cable(N, h)
    f = lambda t: np.sin(0.5 * np.pi * min(t, 0.05) / 0.05) ** 2
    src = lambda t: (np.c_[np.zeros(N), np.full(N, f(t))], -xy[:, 0] * f(t))
    mk = lambda: StrandDynamics(StrandOperators(xy, h / 4), src, tau=4e-3, cables=[(np.arange(N), band_conductance(N, 0.1, 100e-6))])
    val = lambda s: np.r_[s["i"] @ xy[:, 0], s["m_if"][:, 1].sum()]
    ref = val(mk().run(np.linspace(0, 0.05, 6401), order=2)[-1])
    err = {o: [np.abs(val(mk().run(np.linspace(0, 0.05, n + 1), order=o)[-1]) / ref - 1).max() for n in (50, 100, 200)] for o in (1, 2)}
    assert err[2][0] / err[2][1] > 3 and err[2][1] / err[2][2] > 3 and err[1][0] / err[1][1] > 1.6 and err[2][2] < 0.02 * err[1][2]
    sd = mk()
    out = sd.run_adaptive(0.08, breaks=[0.05], dt0=1e-4, rtol=1e-5)
    k = next(q for q in out if abs(q["t"] - 0.05) < 1e-12)
    assert np.abs(val(k) / ref - 1).max() < 2e-3 and len(out) < 400 and out[-1]["t"] == 0.08
    assert out[-1]["E_is"] > 0 and out[-1]["E_if"] > 0
    hm = sd.harmonics(k, 0.01, 6, origin=(0.03, 0.01))
    from rebco_ai.coils.cross_section import line_harmonics

    assert np.abs(hm["is"] - line_harmonics(xy - np.array([0.03, 0.01]), k["i"], 0.01, nmax=6)).max() < 1e-12 * np.abs(hm["is"]).max()
    assert np.abs(hm["if"] - dipole_harmonics(xy - np.array([0.03, 0.01]), k["m_if"], 0.01, nmax=6)).max() < 1e-12 * np.abs(hm["if"]).max()


def test_a_discharge_through_a_resistor():
    """A cable of 16 strands as one turn pair of a circuit: +I in one cable, -I in another 30 mm away, 2 m long, with
    a dump resistor. Without coupling currents the current decays as exp(-R t / L) with L = length x linkage per
    ampere (1e-3 asked: BDF2 with 200 steps per time constant). With interfilament and interstrand currents the
    decay starts faster (they shield the field change: the differential inductance is lower, as LEDET finds) and the
    energy book closes: stored energy = heat in the resistor + coupling losses, to 1 %."""
    from rebco_ai.em2d.strands import Circuit

    N, h, length, Rd, I0 = 16, 2e-3, 2.0, 2e-4, 1000.0
    a, _ = _cable(N, h)
    xy = np.r_[a, a + np.array([0.03, 0.0])]
    cur = np.r_[np.full(N, 1.0 / N), np.full(N, -1.0 / N)]
    ops = StrandOperators(xy, h / 4)
    unit = (ops.B_of_i(cur), ops.A_of_i(cur))
    L = length * cur @ unit[1]
    tauL = L / Rd
    ts = np.linspace(0, 3 * tauL, 601)
    mk = lambda **kw: StrandDynamics(ops, unit=unit, drive=Circuit(length, R=Rd, I_start=I0), I_unit=1.0, weights=cur, **kw)
    out = mk().run(ts, order=2)
    Ic = np.array([s["I"] for s in out])
    assert np.abs(Ic / (I0 * np.exp(-ts / tauL)) - 1).max() < 1e-3
    T = band_conductance(N, 0.1, 20e-6)
    sd = mk(tau=0.2 * tauL, cables=[(np.arange(N), T), (N + np.arange(N), T)])
    out = sd.run(ts, order=2)
    Ic = np.array([s["I"] for s in out])
    assert Ic[20] < 0.997 * I0 * np.exp(-ts[20] / tauL)  # 0.7 % lower after a tenth of the time constant
    heat = np.trapezoid(Rd * Ic**2, ts)
    left = 0.5 * L * Ic[-1] ** 2
    assert abs((heat + length * (out[-1]["E_if"] + out[-1]["E_is"]) + left) / (0.5 * L * I0**2) - 1) < 0.01
    assert length * (out[-1]["E_if"] + out[-1]["E_is"]) > 0.01 * 0.5 * L * I0**2  # 1.8 % here


def test_points_that_are_cells():
    """Points that stand for a piece of cable: uniformly magnetised polygons to each other where they are close.
    A square's own mean field is mu0 M / 2 and any cell's two demagnetising factors add up to one (rounding: closed
    forms). Cell to cell against the mean of point dipoles on 60 x 61 sample points, 1e-3 asked (7e-5 measured: the
    sampling). The mean field of a line current over a cell is the transpose of the potential of the cell's moment at
    the line (rounding). A pair farther than ``near`` cell sizes keeps its point kernel, and the compressed operator
    gives the dense one's products."""

    def rect(c, a, b, ang=0.0):
        co, si = np.cos(ang), np.sin(ang)
        return np.array([[-a / 2, -b / 2], [a / 2, -b / 2], [a / 2, b / 2], [-a / 2, b / 2]]) @ np.array([[co, si], [-si, co]]) + c

    def samp(c, n):
        u = (np.arange(n) + 0.5) / n
        U, V = (x[..., None] for x in np.meshgrid(u, u))
        return ((1 - U) * (1 - V) * c[0] + U * (1 - V) * c[1] + U * V * c[2] + (1 - U) * V * c[3]).reshape(-1, 2)

    xy = np.array([[0.0, 0.0], [3e-3, 0.5e-3], [40e-3, 10e-3]])
    cells = np.array([rect(xy[0], 2e-3, 2e-3), rect(xy[1], 3e-3, 1e-3, 0.3), rect(xy[2], 3e-3, 1e-3, 0.3)])
    o = StrandOperators(xy, 1e-3, cells=cells)
    ar, M, Bi, Am = o.cell_area, o._mm.to_dense(), o._bi.to_dense(), o._am.to_dense()
    assert np.allclose(ar, [4e-6, 3e-6, 3e-6], rtol=1e-12)
    assert np.allclose(M[:2, :2] * ar[0] / MU0, 0.5 * np.eye(2), atol=1e-12)
    ev = np.linalg.eigvalsh(M[2:4, 2:4]) * ar[1] / MU0
    assert abs(ev.sum() - 1) < 1e-12 and 0.2 < ev.min() < 0.3  # 3 : 1, the smaller factor across the long side
    assert np.allclose(M[2:4, 0:2], M[0:2, 2:4].T, rtol=1e-12, atol=0)
    ps, pt = samp(cells[0], 60), samp(cells[1], 61)
    d = pt[:, None, :] - ps[None, :, :]
    r2 = (d**2).sum(-1)
    txx, txy = ((d[..., 0] ** 2 - d[..., 1] ** 2) / r2**2).mean(), (2 * d[..., 0] * d[..., 1] / r2**2).mean()
    ref = MU0 / (2 * np.pi) * np.array([[txx, txy], [txy, -txx]])
    assert np.abs(M[2:4, 0:2] - ref).max() < 1e-3 * np.abs(ref).max()
    d1 = pt - xy[0]
    refb = MU0 / (2 * np.pi) * np.array([(-d1[:, 1] / (d1**2).sum(-1)).mean(), (d1[:, 0] / (d1**2).sum(-1)).mean()])
    assert np.abs(Bi[2:4, 0] - refb).max() < 1e-3 * np.abs(refb).max()
    assert np.allclose(Bi[2:4, 0], Am[0, 2:4], rtol=1e-12, atol=0)
    assert o._mm.near[4:6, 0:2].nnz == 0 and o._mm.near[0:2, 4:6].nnz == 0
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 0.05, (300, 2))
    cells = np.array([rect(p, 1.5e-3, 1e-3, a) for p, a in zip(xy, rng.uniform(0, 3, 300), strict=True)])
    im = Images.quarter_odd()
    od, oc = (StrandOperators(xy + 1e-3, 5e-4, images=im, cells=cells + 1e-3, compress=c) for c in (None, dict(tol=1e-9)))
    m, i = rng.normal(size=(300, 2)), rng.normal(size=300)
    for f, v in (("B_of_m", m), ("B_of_i", i), ("A_of_m", m)):
        a, b = getattr(od, f)(v), getattr(oc, f)(v)
        assert np.abs(a - b).max() < 1e-7 * np.abs(a).max()
