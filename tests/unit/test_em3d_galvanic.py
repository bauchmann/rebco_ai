"""Current that passes between conductors and in and out of them: electrodes on sheets and on a volume
conductor, and the contact between a sheet and a volume (``Model3D(volume=, contacts=[(k, "volume", rho)],
electrodes=[...])``).

The formulation is the sheets' (K = grad T x n + grad psi with a potential V) lifted to the volume:
J = curl T + grad psi, V on its nodes, the same exact mortar form on the contact face. The research code has no
counterpart, so the references are closed forms: Ohm's law for a bar and a strip, a transmission-line model of
a lap joint solved in one dimension, and the conservation of charge and of energy.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import Model3D, mortar, rect_mesh
from rebco_ai.em3d.volume import TetMesh, box_tets
from rebco_ai.materials.critical_current import KcConst

RHO, W, HB, GAP = 2e-9, 4e-3, 1e-3, 50e-6  # copper, width, bar height, tape above the bar
A, LO, B = 10e-3, 20e-3, 10e-3  # free tape, overlap, free bar
FAR = lambda: rect_mesh(np.linspace(-1e-4, 1e-4, 3), np.linspace(-1e-4, 1e-4, 3), transform=lambda p: p + np.array([0.5, 0.0, 0.0]))
balance = lambda r: (r["Wsrc"] + r["Wext"] - r["Q"] - r["Qc"] - r["Qv"] - r["W"] - r["Dnum"]) / r["Wsrc"]


def test_copper_bar_between_two_electrodes():
    """100 A ramped in 1 ms into one end face of a 20 x 4 x 2 mm bar, the other grounded. At the end of the ramp
    the voltage is three times I R (inductive) and the current crowds to the surface; later U = I R to rounding
    with a uniform current. Implicit Euler's energy identity holds throughout."""
    L, h, I0 = 20e-3, 2e-3, 100.0
    bar = TetMesh(*box_tets(np.linspace(0, L, 11), np.linspace(0, W, 3), np.linspace(0, h, 3)), RHO)
    m = Model3D(FAR(), Ohmic(1e-6), volume=bar, electrodes=[dict(name="in", volume_nodes=lambda p: p[:, 0] < 1e-9),
                                                             dict(name="out", volume_nodes=lambda p: p[:, 0] > L - 1e-9, ground=True)])  # fmt: skip
    # psi on the bar's nodes but one; V on its nodes with one unknown for the fed face and none for the grounded one;
    # the sheet far away has neither
    assert (m.npsi, m.nV) == (len(bar.p) - 1, len(bar.p) - 18 + 1)
    out = m.run(None, 30e-3, breakpoints=[1e-3], record=[1e-3, 30e-3], dt_max=1e-3, electrode_currents=lambda t: np.array([I0 * min(t / 1e-3, 1.0)]), scheme="euler")
    R = RHO * L / (W * h)
    early, late = out
    assert early["electrode_potential"]["in"] > 2.0 * I0 * R and early["Jvol"][:, 0].std() > 0.03 * I0 / (W * h)
    assert late["electrode_potential"]["in"] == pytest.approx(I0 * R, rel=1e-8) and late["electrode_potential"]["out"] == 0.0
    np.testing.assert_allclose(late["Jvol"][:, 0], I0 / (W * h), rtol=1e-8)
    assert np.abs(late["Jvol"][:, 1:]).max() < 1e-8 * I0 / (W * h)
    assert float(late["x"] @ (m.Rvol @ late["x"])) == pytest.approx(I0**2 * R, rel=1e-8)
    assert abs(balance(early)) < 1e-9 and abs(balance(late)) < 1e-9


def test_ohmic_strip_between_two_electrodes():
    Rs, L, I0 = 1e-5, 20e-3, 100.0
    strip = rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 13))
    m = Model3D(strip, Ohmic(Rs), electrodes=[dict(name="in", sheet_nodes=lambda p: p[:, 1] < 1e-9), dict(name="out", sheet_nodes=lambda p: p[:, 1] > L - 1e-9, ground=True)])
    r = m.run(None, 30e-3, breakpoints=[1e-3], record=[30e-3], dt_max=1e-3, electrode_currents=lambda t: np.array([I0 * min(t / 1e-3, 1.0)]), scheme="euler")[-1]
    assert r["electrode_potential"]["in"] == pytest.approx(I0 * Rs * L / W, rel=1e-8)
    K = m.K(r["x"])
    np.testing.assert_allclose(K[:, 1], I0 / W, rtol=1e-8)
    assert abs(balance(r)) < 1e-8
    assert m.stats["newton"] < 12  # a steady state is recognised by its residual: no iteration after the transient
    # what cannot be solved is refused
    with pytest.raises(ValueError, match="nowhere to go"):
        Model3D(strip, Ohmic(Rs), electrodes=[dict(name="in", sheet_nodes=lambda p: p[:, 1] < 1e-9)])
    with pytest.raises(ValueError, match="needs a volume"):
        Model3D(strip, Ohmic(Rs), electrodes=[dict(name="in", volume_nodes=[0])])
    with pytest.raises(ValueError, match="no electrode that carries"):
        Model3D(strip, Ohmic(Rs)).run(None, 1e-3, electrode_currents=lambda t: np.array([1.0]), scheme="euler")


def line_model(r1, r2, g, a, Lo, b, n=4000):
    """Two resistive lines, 1 on [-a, Lo] and 2 on [0, Lo + b], joined on [0, Lo] by a conductance g per length;
    1 A into line 1 at -a, line 2 grounded at Lo + b. Returns the potential at the feed (the resistance)."""
    h = (a + Lo + b) / n
    x = -a + h * np.arange(n + 1)
    on1, on2 = x <= Lo + 1e-12, x >= -1e-12
    i1, i2 = -np.ones(n + 1, int), -np.ones(n + 1, int)
    i1[on1] = np.arange(on1.sum())
    i2[on2] = on1.sum() + np.arange(on2.sum())
    N = int(on1.sum() + on2.sum())
    Am = sp.lil_matrix((N, N))
    for k in range(n):
        for idx, r in ((i1, r1), (i2, r2)):
            if idx[k] >= 0 and idx[k + 1] >= 0:
                c = 1.0 / (r * h)
                Am[idx[k], idx[k]] += c
                Am[idx[k + 1], idx[k + 1]] += c
                Am[idx[k], idx[k + 1]] -= c
                Am[idx[k + 1], idx[k]] -= c
    both = np.nonzero(on1 & on2)[0]
    wts = np.full(len(both), h)
    wts[[0, -1]] *= 0.5
    for k, wk in zip(both, wts, strict=True):
        Am[i1[k], i1[k]] += g * wk
        Am[i2[k], i2[k]] += g * wk
        Am[i1[k], i2[k]] -= g * wk
        Am[i2[k], i1[k]] -= g * wk
    rhs = np.zeros(N)
    rhs[i1[0]] = 1.0
    keep = np.setdiff1d(np.arange(N), [i2[n]])
    V = np.zeros(N)
    V[keep] = spla.spsolve(Am.tocsr()[keep][:, keep], rhs[keep])
    return float(V[i1[0]])


def joint(law, rho_c, ny=30, **kw):
    strip = rect_mesh(np.linspace(0, W, 5), np.linspace(-A, LO, ny + 1), transform=lambda p: p + np.array([0.0, 0.0, GAP]))
    bar = TetMesh(*box_tets(np.linspace(0, W, 5), np.linspace(0.0, LO + B, ny + 1), np.linspace(-HB, 0.0, 3)), RHO)
    return Model3D(strip, law, volume=bar, contacts=[(0, "volume", rho_c)],
                   electrodes=[dict(name="lead", sheet_nodes=lambda p: p[:, 1] < -A + 1e-9), dict(name="ground", volume_nodes=lambda p: p[:, 1] > LO + B - 1e-9, ground=True)], **kw)  # fmt: skip


@pytest.mark.parametrize("transfer_length", [5e-3, 2e-3])
def test_lap_joint_against_the_transmission_line(transfer_length):
    """An ohmic tape soldered over 20 mm on a copper bar: current into the tape's free end, out of the bar's.
    The terminal voltage against two resistive lines joined by the contact's conductance: measured -0.01 % and
    -0.03 % (transfer lengths of 5 and 2 mm; 1 mm elements along). All of the current crosses the contact, and
    the contact's area is the overlap exactly."""
    Rs, I0 = 1e-5, 100.0
    r1, r2 = Rs / W, RHO / (W * HB)
    g = 1.0 / (transfer_length**2 * (r1 + r2))
    m = joint(Ohmic(Rs), W / g)
    assert m.contacts[0]["area"] == pytest.approx(W * LO, rel=1e-12)
    r = m.run(None, 60e-3, breakpoints=[2e-3], record=[60e-3], dt_max=2e-3, electrode_currents=lambda t: np.array([I0 * min(t / 2e-3, 1.0)]), scheme="euler")[-1]
    assert r["electrode_potential"]["lead"] == pytest.approx(I0 * line_model(r1, r2, g, A, LO, B), rel=2e-3)
    assert r["contact_net_current"][0] == pytest.approx(I0, rel=1e-9)
    assert abs(balance(r)) < 1e-7 and r["Qc"] > 0.0 and r["Qv"] > 0.0 and r["Q"] > 0.0


@pytest.mark.parametrize("path", ["dense", "compressed"])
def test_superconducting_tape_soldered_on_a_copper_bar(path):
    """The same joint with a superconducting tape at 0.7 Ic. The tape has no resistance, so the current stays in
    it and leaves towards its end: with a line of zero resistance the transferred current density goes as
    cosh(y / lambda), lambda = sqrt(rho_c h / rho) = 12.2 mm, and the last quarter of the overlap takes
    1 - sinh(0.75 Lo / lambda) / sinh(Lo / lambda) = 36.8 % of it. Measured 37.3 % (the line model has no
    thickness in the bar and no edge effect at the tape's end)."""
    rho_c, Kc = 3e-10, 2.5e4
    I0 = 0.7 * Kc * W
    m = joint(PowerLaw(KcConst(Kc), n=25.0), rho_c, **({} if path == "dense" else dict(compress=dict(tol=1e-8))))
    out = m.run(None, 0.2, breakpoints=[0.05], record=[0.05, 0.2], dt_max=0.005, electrode_currents=lambda t: np.array([I0 * min(t / 0.05, 1.0)]), scheme="euler")
    lam = np.sqrt(rho_c * HB / RHO)
    q = m.contacts[0]["quad"]
    y = q["Ek"] @ np.concatenate([m.mesh.p[:, 1], m.vol.p[:, 1]])
    for r in out:
        j = mortar.transfer_density(q, r["potential_all"], rho_c)
        assert r["contact_net_current"][0] == pytest.approx(I0 * min(r["t"] / 0.05, 1.0), rel=1e-8)
        assert abs(balance(r)) < 1e-7
    share = float(j[y > 0.75 * LO] @ q["w"][y > 0.75 * LO]) / out[-1]["contact_net_current"][0]
    assert share == pytest.approx(1.0 - np.sinh(0.75 * LO / lam) / np.sinh(LO / lam), rel=0.025)
    assert out[-1]["Q"] < 1e-3 * out[-1]["Qv"]  # the tape stays superconducting: the loss is in the copper and the contact
    assert m.nrej == 0 and m.stats["gmres_failures"] == 0 and np.max(out[-1]["K"] / out[-1]["kc"]) < 1.0
