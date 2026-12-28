"""Heat conduction coupled to the 3D current model (``quench.sheets3d.Conduction``, ``Model3D.run(thermal=)``).

What is checked: that the books chain (the loss of the sheets, of the contacts and of the volume conductor is,
step by step, the heat that the thermal model receives, and what it receives is what it stores), the two
directions of the coupling against closed forms, and a normal zone that travels along a tape against the same
laws in one dimension (the research code's ``val_nzpv_tape.py``).
"""

import itertools

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from rebco_ai.conductors.sheet import Ohmic, Stabilised
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.em3d.volume import TetMesh, box_tets
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials import thermal as HM
from rebco_ai.materials.critical_current import KcConst, KcLinearT
from rebco_ai.post.report import RunReport
from rebco_ai.quench.sheets3d import Conduction
from rebco_ai.thermal import Block, HeatModel

FAR = lambda: rect_mesh(np.linspace(-1e-4, 1e-4, 3), np.linspace(-1e-4, 1e-4, 3), transform=lambda p: p + np.array([0.5, 0.0, 0.0]))


# ------------------------------------------------------------------------------------------- a normal zone
W, L, T0, TC, IC0, F_I, T_CU, T_HA = 4e-3, 60e-3, 4.2, 92.0, 800.0, 0.9, 40e-6, 50e-6
T_CS = T0 + (1 - F_I) * (TC - T0)
TAPE = HM.Layup([(T_CU, HM.Copper(100.0)), (T_HA, HM.Hastelloy())])
LAW = Stabilised(KcLinearT(KcConst(IC0 / W), T0, TC, floor=1e-6), 25.0, T_CU, 100.0, T0)
hot_spot = lambda x: T0 + (T_CS + 10.0 - T0) * 0.5 * (1 + np.tanh((8e-3 - np.abs(x)) / 0.5e-3))


def front(x, T):
    """Half the distance between the two outermost crossings of the current-sharing temperature."""
    o = np.argsort(x)
    x, T = x[o], T[o]
    hot = np.flatnonzero(T > T_CS)
    i, j = hot.max(), hot.min()
    xr = x[i] + (T[i] - T_CS) / (T[i] - T[i + 1]) * (x[i + 1] - x[i])
    xl = x[j] - (T[j] - T_CS) / (T[j] - T[j - 1]) * (x[j] - x[j - 1])
    return 0.5 * (xr - xl)


def normal_zone_1d(nx, dt, nsteps):
    """The same laws on a line: heat conduction along the tape with the generation E(T) I / (w t) of a current
    that is uniform across the width, Kc(T) (E/Ec)^(1/n) + g_cu(T) E = I / w."""
    x = np.linspace(-L / 2, L / 2, nx + 1)
    e = np.column_stack([np.arange(nx), np.arange(1, nx + 1)])
    m = HeatModel(np.column_stack([x, 0 * x, 0 * x]), [Block(e, TAPE, weight=W * (T_CU + T_HA))])
    lv = np.bincount(e.ravel(), weights=np.repeat(m.blocks[0].vol / 2, 2), minlength=m.N)
    I = F_I * IC0

    def G(T):
        z = np.zeros_like(T)
        return LAW.E(np.full_like(T, I / W), LAW.kc(z, z, T), LAW.aux(z, z, T))[0] * I / (W * (T_CU + T_HA))

    def qfun(T):
        g = G(T)
        return g * lv, (G(T + 1e-3) - g) / 1e-3 * lv

    T, out = hot_spot(x), []
    for _ in range(nsteps):
        T, _ = m.step(T, dt, qfun=qfun)
        out.append((front(x, T), T.max()))
    return np.array(out)


def test_normal_zone_along_a_tape_against_the_same_laws_in_one_dimension(tmp_path):
    """A 4 mm tape (40 um of copper, 50 um of Hastelloy) at 0.9 Ic0 between two electrodes, Kc linear in T up
    to 92 K, a hot spot of 16 mm: the normal zone runs out both ways. Without a field dependence the current
    stays uniform across the width, so the coupled 3D model must give the front of the 1D one with the same
    step: the speed (2.62 m/s) to 3e-5, the front's position to 6 um on elements of 500 um, the peak
    temperature to 3 mK. The loss book of the sheet is the thermal model's source to rounding, and what it
    receives it stores."""
    nx, dt, nsteps, I = 120, 2e-5, 150, F_I * IC0
    ref = normal_zone_1d(nx, dt, nsteps)
    sh = rect_mesh(np.linspace(-L / 2, L / 2, nx + 1), np.linspace(0, W, 3))
    m = Model3D(sh, LAW, electrodes=[dict(name="in", sheet_nodes=lambda p: p[:, 0] < -L / 2 + 1e-9),
                                     dict(name="out", sheet_nodes=lambda p: p[:, 0] > L / 2 - 1e-9, ground=True)])  # fmt: skip
    th = Conduction.on_model(m, {0: (TAPE, T_CU + T_HA)}, T0=hot_spot(sh.p[:, 0]), dT_max=1e9)
    psi = I / W * sh.p[:, 0]  # the uniform current as the starting state: K = grad psi
    x0 = spla.lsqr(m.Ppsi, psi - psi[np.argmin(np.abs(m.Ppsi).sum(axis=1))], atol=1e-14, btol=1e-14)[0]
    np.testing.assert_allclose(m.K(x0), np.tile([I / W, 0.0, 0.0], (sh.Ne, 1)), atol=1e-6 * I / W)
    mid = np.abs(sh.p[:, 1] - W / 2) < 1e-12
    got = []
    with RunReport("em3d_quench_test", purpose="a normal zone along a tape", path=tmp_path / "nz.html") as rep:
        r = m.run(None, nsteps * dt, dt_max=dt, x0=x0, electrode_currents=lambda t: np.array([I]), thermal=th, record=[nsteps * dt], report=rep,
                  callback=lambda model, x, t: got.append((front(sh.p[mid, 0], model.thermal.Tn[mid]), model.thermal.Tn.max())), scheme="euler")[-1]  # fmt: skip
    got = np.array(got)
    assert m.nsteps == nsteps and m.nrej == 0
    t = dt * np.arange(1, nsteps + 1)
    sel = (ref[:, 0] > 9e-3) & (ref[:, 0] < 0.45 * L)
    v_ref, v = np.polyfit(t[sel], ref[sel, 0], 1)[0], np.polyfit(t[sel], got[sel, 0], 1)[0]
    assert 2.4 < v_ref < 2.8 and v == pytest.approx(v_ref, rel=3e-4)  # the research code: 2.6256 m/s on elements of 0.4 mm
    assert np.max(np.abs(got[:, 0] - ref[:, 0])) < 2e-5
    assert np.max(np.abs(got[:, 1] - ref[:, 1])) < 0.01
    assert th.energy["source"] == pytest.approx(r["Q"], rel=1e-12)
    assert th.energy["stored"] == pytest.approx(th.energy["source"], rel=1e-9) and th.energy["unheated"] == 0.0
    assert r["temperature"].shape == (sh.Ne,) and r["temperature"].max() == pytest.approx(got[-1, 1], abs=0.5)
    assert np.ptp(r["temperature_nodes"][np.abs(sh.p[:, 0]) < 1e-9]) < 0.01  # uniform across the width (18.4 K)
    names = [s_["name"] for s_ in rep.rec["scalars"]]
    assert "[thermal] highest temperature reached" in names and "thermal coupling" in rep.rec["inputs"]


def test_transfer_between_the_electromagnetic_mesh_and_a_heat_mesh_of_its_own():
    """``mesh_transfer``: the mean of the heat mesh's nodal functions over each electromagnetic triangle. Two
    triangulations of one rectangle that do not match (7 x 5 against 13 x 4 cells): the rows of W and Wn sum to
    one, so a load is conserved to round-off; a temperature that is linear on the surface is carried to the
    triangles' centroids exactly; the field's mean over a heat element of a constant is the constant; and a
    heat mesh that covers only part of the surface is refused."""
    from rebco_ai.quench.sheets3d import mesh_transfer

    em = rect_mesh(np.linspace(0, 1e-2, 6), np.linspace(0, 3e-2, 8))
    he = rect_mesh(np.linspace(0, 1e-2, 5), np.linspace(0, 3e-2, 14))
    tr = mesh_transfer(em.p[:, :2], em.t, he.p[:, :2], he.t)
    W, Wn, Wb = tr["W"], tr["Wn"], tr["Wb"]
    assert W.shape == (em.Ne, he.N) and Wn.shape == (em.N, he.N) and Wb.shape == (he.Ne, em.Ne)
    for A in (W, Wn, Wb):
        np.testing.assert_allclose(np.asarray(A.sum(axis=1)).ravel(), 1.0, rtol=1e-12)
    P = np.random.default_rng(0).random(em.Ne)
    assert (W.T @ P).sum() == pytest.approx(P.sum(), rel=1e-13)
    lin = lambda q: 3.0 + 200.0 * q[:, 0] - 70.0 * q[:, 1]
    np.testing.assert_allclose(W @ lin(he.p), lin(em.cent), rtol=1e-12)
    with pytest.raises(ValueError, match="covers"):
        mesh_transfer(em.p[:, :2], em.t, he.p[:, :2], he.t[: he.Ne // 2])


def test_normal_zone_with_a_heat_mesh_of_its_own():
    """The normal zone of the test above with the tape's heat on a triangulation of its own
    (``Conduction.on_model(heat_mesh=)``, docs/dev/DECOUPLED_MESHES.md).

    The SAME triangulation as a separate mesh: the coupled run is the element-for-element one (front and peak
    temperature to 1e-9 relative; the transfer of a matching mesh is the triangles' own mean). Then the currents
    on HALF the elements along (60) with the heat on twice as many (240): the front is that of the one-dimensional
    reference on 240, speed to 1e-4 (measured 3e-6), position to 1.6 um, peak temperature to 0.5 mK. The current
    is uniform here whatever its mesh, so this tests the transfer and the heat mesh, not what a coarse
    electromagnetic mesh costs where the current redistributes (QUENCH_YARDSTICK.md has that). The sheet's loss
    book is the heat's source to rounding and what the heat model receives it stores."""
    dt, nsteps, I = 2e-5, 150, F_I * IC0

    def run(nx_em, nx_heat, own=True):
        sh = rect_mesh(np.linspace(-L / 2, L / 2, nx_em + 1), np.linspace(0, W, 3))
        he = rect_mesh(np.linspace(-L / 2, L / 2, nx_heat + 1), np.linspace(0, W, 3))
        m = Model3D(sh, LAW, electrodes=[dict(name="in", sheet_nodes=lambda p: p[:, 0] < -L / 2 + 1e-9),
                                         dict(name="out", sheet_nodes=lambda p: p[:, 0] > L / 2 - 1e-9, ground=True)])  # fmt: skip
        if own:
            th = Conduction.on_model(m, {0: (TAPE, T_CU + T_HA)}, T0=hot_spot(he.p[:, 0]), dT_max=1e9,
                                     heat_mesh={0: dict(p=he.p, t=he.t, chart=he.p[:, :2], chart_em=sh.p[:, :2])})  # fmt: skip
        else:
            th = Conduction.on_model(m, {0: (TAPE, T_CU + T_HA)}, T0=hot_spot(sh.p[:, 0]), dT_max=1e9)
        psi = I / W * sh.p[:, 0]
        x0 = spla.lsqr(m.Ppsi, psi - psi[np.argmin(np.abs(m.Ppsi).sum(axis=1))], atol=1e-14, btol=1e-14)[0]
        mid = np.abs(he.p[:, 1] - W / 2) < 1e-12
        got = []
        r = m.run(None, nsteps * dt, dt_max=dt, x0=x0, electrode_currents=lambda t: np.array([I]), thermal=th, record=[nsteps * dt],
                  callback=lambda model, x, t: got.append((front(he.p[mid, 0], model.thermal.Tn[mid]), model.thermal.Tn.max())), scheme="euler")[-1]  # fmt: skip
        return np.array(got), th, r

    a, th_a, _ = run(120, 120, own=False)
    b, th_b, r_b = run(120, 120)
    assert th_b.heat.N == th_a.heat.N and 0 in th_b.transfer
    np.testing.assert_allclose(b, a, rtol=1e-9)
    assert th_b.energy["source"] == pytest.approx(r_b["Q"], rel=1e-12)
    c, th_c, r_c = run(60, 240)
    ref = normal_zone_1d(240, dt, nsteps)
    t = dt * np.arange(1, nsteps + 1)
    sel = (ref[:, 0] > 9e-3) & (ref[:, 0] < 0.45 * L)
    v_ref, v = np.polyfit(t[sel], ref[sel, 0], 1)[0], np.polyfit(t[sel], c[sel, 0], 1)[0]
    assert v == pytest.approx(v_ref, rel=1e-4) and np.max(np.abs(c[:, 0] - ref[:, 0])) < 1e-5 and np.max(np.abs(c[:, 1] - ref[:, 1])) < 0.01
    assert th_c.energy["source"] == pytest.approx(r_c["Q"], rel=1e-12) and th_c.energy["stored"] == pytest.approx(th_c.energy["source"], rel=1e-9)
    assert th_c.energy["unheated"] == 0.0 and r_c["temperature"].shape == (2 * 60 * 2,)


# ------------------------------------------------------------------------------------------- the books
GAP, A_, LO, B_, HB = 50e-6, 10e-3, 20e-3, 10e-3, 1e-3


def joint(rho_c=2e-9):
    """An ohmic tape soldered on a copper-like bar; current into the tape's free end, out of the bar's."""
    strip = rect_mesh(np.linspace(0, W, 5), np.linspace(-A_, LO, 25), transform=lambda p: p + np.array([0.0, 0.0, GAP]))
    bar = TetMesh(*box_tets(np.linspace(0, W, 5), np.linspace(0.0, LO + B_, 21), np.linspace(-HB, 0.0, 3)), 2e-9)
    return Model3D(strip, Ohmic(1e-5), volume=bar, contacts=[(0, "volume", rho_c)],
                   electrodes=[dict(name="lead", sheet_nodes=lambda p: p[:, 1] < -A_ + 1e-9), dict(name="ground", volume_nodes=lambda p: p[:, 1] > LO + B_ - 1e-9, ground=True)])  # fmt: skip


CURRENT = lambda t: np.array([100.0 * min(t / 2e-3, 1.0)])


@pytest.mark.parametrize("scheme", ["euler", "bdf2"])
def test_losses_of_sheet_contact_and_volume_are_the_heat_source(scheme):
    """A tape on a bar with a contact between them, all three heated: the thermal model's source is the sum of
    the three loss books (the rectangle books with implicit Euler, the trapezoid books with BDF2), and it is
    stored. The contact's heat goes half to each side."""
    m = joint()
    th = Conduction.on_model(m, {0: (HM.Const(k=100.0, cv=2e3), 1e-4)}, volume=HM.Const(k=400.0, cv=1e3), T0=4.0, contacts={0: dict(h=5e3, gap=2 * GAP)}, dT_max=1e9)
    assert th.heat.ifaces[0].area.sum() == pytest.approx(m.contacts[0]["area"], rel=1e-12)
    r = m.run(None, 20e-3, breakpoints=[2e-3], record=[20e-3], dt_max=2e-3, electrode_currents=CURRENT, thermal=th, scheme=scheme)[-1]
    loss = r["Q"] + r["Qc"] + r["Qv"] if scheme == "euler" else r["Qtr"] + r["Qctr"] + r["Qvtr"]
    assert r["Qc"] > 0.01 * loss and r["Qv"] > 0.01 * loss and r["Q"] > 0.01 * loss
    assert th.energy["source"] == pytest.approx(loss, rel=1e-10)
    assert th.energy["stored"] == pytest.approx(th.energy["source"], rel=1e-9) and th.energy["unheated"] == 0.0
    # the stored heat is the capacities times the mean temperature rise (constant cv): tape and bar
    Te = th.T_elem
    stored = 2e3 * 1e-4 * float(m.mesh.area @ (Te[: m.mesh.Ne] - 4.0)) + 1e3 * float(m.vol.vol @ (Te[m.mesh.Ne :] - 4.0))
    assert stored == pytest.approx(th.energy["stored"], rel=1e-9)
    assert Te[: m.mesh.Ne].max() > Te[m.mesh.Ne :].max() > 4.0  # the thin tape is the hotter of the two


def test_what_has_no_thermal_model_is_booked_as_unheated():
    """Without a heat block for the bar its loss and its half of the contact's go nowhere, and are booked."""
    m = joint()
    th = Conduction.on_model(m, {0: (HM.Const(k=100.0, cv=2e3), 1e-4)}, T0=4.0, dT_max=1e9)
    r = m.run(None, 20e-3, breakpoints=[2e-3], record=[20e-3], dt_max=2e-3, electrode_currents=CURRENT, thermal=th, scheme="euler")[-1]
    assert th.energy["source"] == pytest.approx(r["Q"] + 0.5 * r["Qc"], rel=1e-10)
    assert th.energy["unheated"] == pytest.approx(r["Qv"] + 0.5 * r["Qc"], rel=1e-10)
    assert r["temperature_volume"] == pytest.approx(4.0)
    with pytest.raises(ValueError, match="has no heat block"):
        Conduction.on_model(m, {0: (HM.Const(k=100.0, cv=2e3), 1e-4)}, T0=4.0, contacts={0: dict(h=5e3, gap=2 * GAP)})
    with pytest.raises(ValueError, match="give gap"):
        Conduction.on_model(m, {0: (HM.Const(k=100.0, cv=2e3), 1e-4)}, volume=HM.Const(k=400.0, cv=1e3), contacts={0: dict(h=5e3)})


# ------------------------------------------------------------------------------------------- the feedback
def bar_model():
    Lb, a = 0.02, 2e-3
    bar = TetMesh(*box_tets(np.linspace(0, Lb, 11), np.linspace(0, a, 3), np.linspace(0, a, 3)), 1e-8)
    m = Model3D(FAR(), Ohmic(1e-6), volume=bar, electrodes=[dict(name="in", volume_nodes=lambda p: p[:, 0] < 1e-9),
                                                            dict(name="out", volume_nodes=lambda p: p[:, 0] > Lb - 1e-9, ground=True)])  # fmt: skip
    return m, Lb, a


def test_resistivity_of_the_volume_follows_its_temperature():
    """A bar between two electrodes at constant current, adiabatic, cv constant, rho = rho0 (1 + alpha (T - T0)):
    the current density stays uniform, so every step dt of the coupled implicit scheme is
    (T_new - T0 + 1/alpha) (1 - dt alpha rho0 J^2 / cv) = T_old - T0 + 1/alpha, and the voltage is
    rho(T) J L. The fixed point is iterated to 1e-7 K here."""
    m, Lb, a = bar_model()
    rho0, alpha, cv, I, T0_, dt, n = 1e-8, 0.05, 2e5, 400.0, 10.0, 2e-3, 12  # 500 K/s at the start
    J = I / a**2
    th = Conduction.on_model(m, {}, volume=HM.Const(k=400.0, cv=cv), T0=T0_, rho_volume=lambda T: rho0 * (1 + alpha * (T - T0_)), couple_tol=1e-7, couple_it=30, dT_max=1e9)
    out = m.run(None, 1e-3 + n * dt, breakpoints=[1e-3], dt_max=dt, record_all=True, electrode_currents=lambda t: np.array([I * min(t / 1e-3, 1.0)]), thermal=th, scheme="euler")
    later = [r for r in out if r["t"] > 1e-3 + 1e-12]  # constant current from here on
    assert len(later) >= n
    u = later[0]["temperature_volume"].mean() - T0_ + 1 / alpha
    for r0, r in itertools.pairwise(later):
        u = u / (1 - (r["t"] - r0["t"]) * alpha * rho0 * J**2 / cv)
        Tv = r["temperature_volume"]
        # uniform to 4e-5 K: the ramp of 1 ms left a trace of the skin effect in the heating
        assert np.ptp(Tv) < 2e-4 and Tv.mean() == pytest.approx(T0_ - 1 / alpha + u, abs=1e-5)
        assert r["electrode_potential"]["in"] == pytest.approx(rho0 * (1 + alpha * (Tv.mean() - T0_)) * J * Lb, rel=1e-5)
    assert later[-1]["temperature_volume"].mean() > T0_ + 5.0
    assert th.energy["source"] == pytest.approx(out[-1]["Qv"], rel=1e-10)
    assert m.stats["volume_resistivity_updates"] > n


def test_run_ends_at_the_hot_spot_limit_and_a_big_jump_is_redone():
    m, _, _ = bar_model()
    th = Conduction.on_model(m, {}, volume=HM.Const(k=400.0, cv=2e5), T0=10.0, T_stop=14.0, dT_max=0.5)
    out = m.run(None, 1.0, breakpoints=[1e-3], dt_max=20e-3, electrode_currents=lambda t: np.array([400.0 * min(t / 1e-3, 1.0)]), thermal=th, scheme="euler")
    # 0.5 K per ms at 400 A: the steps grow from the corner at 1 ms until one would move more than 2 dT_max = 1 K
    assert m.stopped is not None and "T_stop" in m.stopped["reason"] and m.nrej >= 1
    assert 14.0 <= out[-1]["temperature_volume"].max() < 15.0 and out[-1]["t"] < 0.05
    assert np.max(np.diff(m.trace["Tmax"])) <= 1.0 + 1e-9


# ------------------------------------------------------------------------------------------- endless strips
def endless(ny=16, law=None):
    Lp = 8e-3
    mesh = rect_mesh(np.linspace(-1e-3, 1e-3, 5), np.linspace(0.0, Lp, ny + 1), periodic=True)
    return Model3D(mesh, law or Ohmic(1e-4), images=periodic_images(Lp, 4, axis=1)), Lp


def test_heat_crosses_a_periodic_seam():
    """The heat model of an endless strip: the nodes at the end of the period ARE those at its start, and the
    elements across the seam keep their own geometry (``Block(coords=)``). A temperature wave along the strip
    decays at the rate of the endless strip, k (2 pi / L)^2 / cv (-1.0 % on 16 cells: second order); and
    moving the wave by half a period moves the answer with it to rounding, which an open or a misplaced seam
    would not do. Until 0.46.0 ``on_model`` refused a mesh with a seam (its elements there did not lie on the
    triangles)."""
    m, Lp = endless()
    k, cv = 400.0, 2e4
    th = Conduction.on_model(m, shells={0: (HM.Const(k=k, cv=cv), 50e-6)}, T0=20.0)
    heat = th.heat
    assert heat.N == 5 * 16 and heat.blocks[0].vol.sum() == pytest.approx(2e-3 * Lp * 50e-6, rel=1e-12)
    y = heat.p[:, 1]
    dt, n = 2e-6, 20
    out = []
    for shift in (0.0, 0.5 * Lp):
        T = 20.0 + np.cos(2 * np.pi * (y - shift) / Lp + 0.7)
        for _ in range(n):
            T, info = heat.step(T, dt)
            assert info["ok"]
        out.append(T)
    amp = 2.0 * np.mean((out[0] - 20.0) * np.cos(2 * np.pi * y / Lp + 0.7))
    rate = (amp ** (-1.0 / n) - 1.0) / dt
    assert rate == pytest.approx(k / cv * (2 * np.pi / Lp) ** 2, rel=0.02)
    assert np.mean(out[0]) == pytest.approx(20.0, abs=1e-12)  # nothing leaves through the seam
    # the same wave half a period further: the same answer half a period further (the mesh repeats every two cells)
    order = np.lexsort((heat.p[:, 0], np.round(np.mod(y + 0.5 * Lp, Lp) / Lp * 16)))
    np.testing.assert_allclose(out[1][order], out[0][np.lexsort((heat.p[:, 0], np.round(y / Lp * 16)))], rtol=0, atol=1e-11)


def test_endless_strip_heated_by_its_transport_current():
    """Currents and heat coupled on a periodic cell: an ohmic strip carrying a steady current warms uniformly
    at I^2 R per period over its heat capacity, the heat model stores exactly the loss, and the strip stays
    isothermal along and across the seam."""
    Rs, w, t_cu, cv, I = 1e-4, 2e-3, 50e-6, 2e4, 20.0
    m, Lp = endless(law=Ohmic(Rs))
    th = Conduction.on_model(m, shells={0: (HM.Const(k=400.0, cv=cv), t_cu)}, T0=20.0, dT_max=5.0)
    tau = 4e-7 * np.pi * w / Rs
    r = m.run(None, 400 * tau, currents=lambda t: np.array([I * min(t / (5 * tau), 1.0)]), breakpoints=[5 * tau], dt_max=20 * tau, thermal=th, record=[400 * tau])[-1]
    P = I**2 * Rs * Lp / w  # W per period, the current uniform across the strip
    assert th.energy["source"] == pytest.approx(r["Qtr"], rel=1e-9) and th.energy["stored"] == pytest.approx(th.energy["source"], rel=1e-9)
    assert r["Qtr"] == pytest.approx(P * (400 - 2.5) * tau, rel=0.01)
    dT = r["Qtr"] / (cv * w * Lp * t_cu)
    assert np.ptp(th.Tn) < 1e-6 * dT and th.Tn.mean() == pytest.approx(20.0 + dT, rel=1e-9)


def test_the_two_cuts_of_a_newton_update_on_a_stabilised_tape():
    """``Model3D.cut_rule``: "carried" (the default: the update against max(Kc, the current carried)) and "share"
    (``Model2D``'s: the superconductor's share of the update against Kc). Below Kc both measure the whole update
    against Kc; on a tape whose copper carries a thousand Kc neither cuts an update of ten Kc; the convergence
    measure is the same under both. (On the quench tests the two take the same Newton iterations.)"""
    m = Model3D(rect_mesh(np.linspace(0.0, W, 3), np.linspace(0.0, 4e-3, 5)), LAW)
    m.set_temperature(np.full(m.mesh.Ne, T0))
    kc = float(m.kc[0])
    x0 = np.linspace(1.0, 2.0, m.N)
    k0 = np.linalg.norm(m.g(x0), axis=1)
    live = k0 > 1e-9 * k0.max()
    xs = dict(below=x0 * 0.2 * kc / k0.max(), quenched=x0 * 1e3 * kc / k0[live].min())  # every live element below Kc; above 1000 Kc
    dx = x0 * 10.0 * kc / k0.max()  # an update of ten Kc where it is largest
    out = {}
    for rule in ("carried", "share"):
        m.cut_rule = rule
        out[rule] = {k: m._update_size(m.g(dx), x) for k, x in xs.items()}
    assert out["carried"]["below"][1] == pytest.approx(10.0, rel=1e-6) and out["share"]["below"][1] == pytest.approx(10.0, rel=1e-3)
    assert out["carried"]["quenched"][1] <= 1e-2 * (1 + 1e-9) and out["share"]["quenched"][1] < 1e-2
    assert out["share"]["quenched"][0] == out["carried"]["quenched"][0]
