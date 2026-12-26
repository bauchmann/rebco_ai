"""Permanent magnets in the FEM-BEM iron solver (``materials.bh.PermanentMagnet`` as the law of a mesh region).

A magnet is H = nu (B - Br): one known source term in the finite elements, nothing new in the boundary elements.
There is no research-code reference (its 2D solver had no magnets), so every test is against something
independent of the implementation:

  * closed forms: a transversely magnetised rod (B = Br / (1 + mu_r) inside, a line dipole outside), a sphere
    magnetised along the axis (2 Br / (2 + mu_r) inside, a dipole outside), a Halbach cylinder (Br ln(Ro / Ri)
    in the bore, times sin(2 pi / M) / (2 pi / M) for M segments);
  * the same magnet as its surface currents, K = Br / mu0 on the faces parallel to the magnetisation, next to
    a saturating iron plate, computed by the part of the code that existed before (sheets and iron);
  * energy: the magnet's own field energy in closed form, and implicit Euler's identity for a current ramped
    next to a magnet.

Tolerances are discretisation errors of P1 elements on the meshes used, measured at two refinements and
falling at second order (numbers in the comments, MacBook ARM); the meshes here are the coarser ones.
"""

import numpy as np
import pytest

from rebco_ai.benchmarks import hts14
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import MU0, Model2D, Sheet
from rebco_ai.em2d.iron import Iron, IronMesh, PermanentMagnet, axi_ball_mesh, disc_mesh
from rebco_ai.kernels import log2d
from rebco_ai.materials.bh import BHCurve
from rebco_ai.materials.critical_current import KcConst, KcKim
from rebco_ai.post.report import RunReport
from rebco_ai.thermal import mesh as tmesh

SC = PowerLaw(KcConst(1e5), n=25.0)


def no_current(metric, iron, at=(0.5, 0.3)):
    """a model whose only sheet is far away and carries nothing: the magnets alone"""
    m = Model2D([Sheet(at, (at[0], at[1] + 1e-3), SC, group=0, ne=1)], [dict(circuit=0, weight=1.0)], metric=metric, iron=iron)
    return m, m.iron_state(np.zeros(m.N))


def boundary(tri):
    count = {}
    for a, b, c in tri:
        for i, j in ((a, b), (b, c), (c, a)):
            count[min(i, j), max(i, j)] = count.get((min(i, j), max(i, j)), 0) + 1
    return np.array([k for k, v in count.items() if v == 1])


@pytest.mark.parametrize("mu_r", [1.0, 1.05])
def test_transversely_magnetised_rod(mu_r):
    """Inside: uniform, B = Br / (1 + mu_r) along the magnetisation (demagnetising factor 1/2). Outside: the
    line dipole B = B_in (R / r)^2 (sin 2 phi, -cos 2 phi). Field energy per length Br^2 pi R^2 / (2 mu0 (1 + mu_r)).
    Measured: inside 4e-4, outside 1.6e-3, energy 2e-3 on this mesh; four times smaller on one twice as fine."""
    R, Br = 0.01, 1.2
    fe = Iron(disc_mesh(R, nr=16, nt=64), PermanentMagnet((0.0, Br), mu_r=mu_r))
    m, st = no_current("cart", fe)
    assert st["converged"] and st["its"] == 1  # linear: one Newton step
    B_in = Br / (1.0 + mu_r)
    bx, by = fe.B_iron(st)
    assert np.ptp(by) < 1e-10 and np.abs(bx).max() < 1e-10 and by.mean() == pytest.approx(B_in, rel=1e-3)
    px, py = np.array([0.02, 0.0, 0.03, -0.015]), np.array([0.0, 0.025, 0.03, 0.02])
    ox, oy = fe.B_points(st, px, py)
    r2, phi = px**2 + py**2, np.arctan2(py, px)
    ex, ey = B_in * R**2 / r2 * np.sin(2 * phi), -B_in * R**2 / r2 * np.cos(2 * phi)
    assert np.max(np.hypot(ox - ex, oy - ey) / np.hypot(ex, ey)) < 4e-3
    assert fe.iron_energy_correction(st) == pytest.approx(Br**2 * np.pi * R**2 / (2.0 * MU0 * (1.0 + mu_r)), rel=5e-3)
    assert m.energy_total(np.zeros(m.N), st) == pytest.approx(fe.iron_energy_correction(st))  # no currents: the magnet's own energy
    # where the magnet works: B along its axis, and the demagnetising field mu0 H = (B - Br) / mu_r
    wp = fe.magnet_working_point(st)[0]
    assert wp["B_parallel_T"][1] == pytest.approx(B_in, rel=1e-3)
    assert wp["mu0_H_parallel_T"][0] == pytest.approx((B_in - Br) / mu_r, rel=2e-3) and wp["mu0_H_parallel_T"][0] < 0.0
    hx, hy = fe.H_iron(st)
    assert MU0 * hy.mean() == pytest.approx((B_in - Br) / mu_r, rel=2e-3) and np.abs(hx).max() * MU0 < 1e-9


@pytest.mark.parametrize("mu_r", [1.0, 1.05])
def test_sphere_magnetised_along_the_axis(mu_r):
    """Axisymmetric. Inside B = 2 Br / (2 + mu_r) (demagnetising factor 1/3); outside the dipole: on the axis
    B_z = B_in (R / z)^3, in the equatorial plane -B_in (R / r)^3 / 2. Measured: -0.46 % outside on this mesh,
    -0.12 % on one twice as fine. Inside only the volume mean is read: per-triangle fields near the axis are
    first order (see ``em2d.iron``)."""
    R, Br = 0.01, 1.2
    fe = Iron(axi_ball_mesh(R, nr=16, nt=32), PermanentMagnet((Br, 0.0), mu_r=mu_r), metric="axi")
    m, st = no_current("axi", fe)
    B_in = 2.0 * Br / (2.0 + mu_r)
    bz, _ = fe.B_iron(st)
    off_axis = fe.mesh.p[fe.mesh.tri, 1].mean(axis=1) > 0.3 * R
    assert np.average(bz[off_axis], weights=fe.tvol[off_axis]) == pytest.approx(B_in, rel=2e-3)
    oz, orr = fe.B_points(st, np.array([0.02, 0.03, 0.0, 0.0]), np.array([1e-9, 1e-9, 0.02, 0.03]))
    exact = B_in * np.array([(R / 0.02) ** 3, (R / 0.03) ** 3, -0.5 * (R / 0.02) ** 3, -0.5 * (R / 0.03) ** 3])
    np.testing.assert_allclose(oz, exact, rtol=8e-3)
    assert np.abs(orr).max() < 1e-3 * B_in
    assert m.field_at(np.zeros(m.N), 0.02, 0.0, iron_state=st)[0][0] == pytest.approx(exact[0], rel=8e-3)  # the model's own post-processing


def halbach_ring(M=None, nr=4, nt=96, Ri=0.02, Ro=0.03, Br=1.1):
    """M None: the magnetisation turns continuously, direction 2 theta. M segments: uniform in each."""
    me = disc_mesh(Ro, nr=nr, nt=nt, R_in=Ri)
    if M is None:
        return Iron(me, PermanentMagnet(lambda x, y: Br * np.column_stack([np.cos(2 * np.arctan2(y, x)), np.sin(2 * np.arctan2(y, x))])))
    cen = me.p[me.tri].mean(axis=1)
    seg = np.floor((np.arctan2(cen[:, 1], cen[:, 0]) % (2 * np.pi)) / (2 * np.pi / M)).astype(int)
    ang = 2.0 * (np.arange(M) + 0.5) * 2 * np.pi / M
    return Iron(IronMesh(me.p, me.tri, me.iface, [], region=seg), {k: PermanentMagnet((Br * np.cos(ang[k]), Br * np.sin(ang[k]))) for k in range(M)})


def test_halbach_cylinder():
    """A ring magnetised in the direction 2 theta makes the uniform dipole field Br ln(Ro / Ri) in its bore and
    none outside (Halbach 1980). In M uniformly magnetised segments the field at the centre is that times
    sin(2 pi / M) / (2 pi / M). Measured: -1.5e-3 (continuous) and -1.3e-3 (segments) on this mesh, four times
    smaller on one twice as fine."""
    Ri, Ro, Br = 0.02, 0.03, 1.1
    B0 = Br * np.log(Ro / Ri)
    px, py = np.array([0.0, 0.01, 0.0, -0.012, 0.05, 0.0]), np.array([0.0, 0.0, 0.015, 0.008, 0.0, 0.06])
    fe = halbach_ring()
    _, st = no_current("cart", fe)
    bx, by = fe.B_points(st, px, py)
    np.testing.assert_allclose(bx[:4], B0, rtol=3e-3)  # uniform across the bore
    assert np.ptp(bx[:4]) < 1e-4 * B0 and np.abs(by[:4]).max() < 3e-3 * B0 and np.hypot(bx[4:], by[4:]).max() < 1e-4 * B0
    for M in (8, 16):
        fe = halbach_ring(M)
        _, st = no_current("cart", fe)
        bx, by = fe.B_points(st, px, py)
        assert bx[0] == pytest.approx(B0 * np.sin(2 * np.pi / M) / (2 * np.pi / M), rel=3e-3) and abs(by[0]) < 1e-6 * B0
        assert len(fe.magnet_regions) == M and set(fe.magnet_working_point(st)) == set(range(M))
    assert np.ptp(bx[:4]) > 1e-3 * B0  # sixteen segments: no longer uniform off the centre


def magnet_and_plate(n=12, Br=1.3):
    """a block magnetised along y next to a thin iron plate, 1 mm apart"""
    pm, tm, _ = tmesh.rectangle(0.0, 0.01, -0.01, 0.01, n, 2 * n)
    pi_, ti, _ = tmesh.rectangle(0.011, 0.013, -0.02, 0.02, max(n // 3, 2), 4 * n)
    full = IronMesh(np.vstack([pm, pi_]), np.vstack([tm, ti + len(pm)]), np.vstack([boundary(tm), boundary(ti) + len(pm)]), [],
                    region=np.concatenate([np.ones(len(tm), int), np.zeros(len(ti), int)]))  # fmt: skip
    return full, IronMesh(pi_, ti, boundary(ti), [])


def test_a_magnet_is_its_surface_currents_also_next_to_saturating_iron():
    """A block with mu_r = 1 magnetised along y is two current sheets of +-Br / mu0 on its faces at constant x.
    Next to an iron plate that the magnet drives to 2.3 T (the benchmark's B-H curve, ten Newton iterations),
    the magnet as a region of the finite-element mesh and the magnet as sheet currents with the plate alone,
    which is the path the code had before, give the same field in the air: within 0.43 % at six points
    including the 1 mm gap (0.11 % on a mesh twice as fine)."""
    Br = 1.3
    full, plate = magnet_and_plate()
    bh = hts14.bh_curve()
    pts = (np.array([0.0105, 0.005, -0.01, 0.04, 0.0105, 0.02]), np.array([0.0, 0.02, 0.0, 0.01, 0.015, 0.03]))
    fe = Iron(full, {0: bh, 1: PermanentMagnet((0.0, Br))})
    _, st = no_current("cart", fe, at=(0.2, 0.2))
    b_magnet = fe.B_points(st, *pts)
    sheets = [Sheet((0.0, -0.01), (0.0, 0.01), SC, group=0, ne=40), Sheet((0.01, -0.01), (0.01, 0.01), SC, group=1, ne=40)]
    fe2 = Iron(plate, bh)
    m2 = Model2D(sheets, [dict(circuit=0, weight=1.0), dict(circuit=1, weight=1.0)], iron=fe2)
    x = m2.Uinc @ np.array([Br / MU0 * 0.02, -Br / MU0 * 0.02])
    st2 = m2.iron_state(x)
    fx, fy = log2d.field_matrix(pts[0], pts[1], m2.E)
    rx, ry = fe2.B_points(st2, *pts)
    b_sheets = (MU0 * (fx @ (m2.Dx @ x)) + rx, MU0 * (fy @ (m2.Dx @ x)) + ry)
    assert st["converged"] and st["its"] > 5 and np.sqrt(st["b2"][full.region == 0].max()) > 2.0  # the plate is saturated
    assert np.sqrt(st["b2"][full.region == 0].max()) == pytest.approx(np.sqrt(st2["b2"].max()), rel=1e-3)
    assert np.max(np.hypot(b_magnet[0] - b_sheets[0], b_magnet[1] - b_sheets[1]) / np.hypot(*b_sheets)) < 0.01


def tape_by_magnet(scale=None, law=SC, n=6):
    full, _ = magnet_and_plate(n=n)
    fe = Iron(full, {0: BHCurve.linear(500.0), 1: PermanentMagnet((0.0, 1.3), mu_r=1.05)}, magnet_scale=scale)
    return Model2D([Sheet((-0.006, -0.004), (-0.006, 0.004), law, group=0, ne=24, grade=0.5)], [dict(circuit=0, weight=1.0)], iron=fe), fe


def test_energy_of_a_current_ramped_next_to_a_magnet():
    """The magnet's field is in the energy (-1/2 int H . Br on top of 1/2 int A J), and the work of the supply
    on a tape next to it goes into loss, field energy and implicit Euler's numerical dissipation.
    The energy of the current in the magnet's field, K . A_magnet, is eight times the supply's work here, and
    the energy formula holds half of it on the sheets (through A) and half in the magnet (through H): two
    discretisations of one quantity. The identity therefore closes to their difference, 2.6e-4 of that
    interaction energy on this mesh and a quarter of it on a mesh twice as fine; with linear iron and no
    magnet it closes to 1e-9. A static magnet does not change the currents: the supply's work is the same."""
    defect = []
    for n in (6, 12):
        m, fe = tape_by_magnet(n=n)
        st0 = m.iron_state(np.zeros(m.N))
        W0 = m.energy_total(np.zeros(m.N), st0)
        assert W0 > 0.0 and W0 == pytest.approx(fe.iron_energy_correction(st0))
        r = m.run(lambda t: np.array([300.0 * min(t, 1.0)]), 1.0, record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0), scheme="euler")[-1]
        interaction = float((m.Dx @ r["x"]) @ fe.Ar_sheets(st0)) * m.n_copies
        assert abs(interaction) > 5 * r["Wsrc"] > 0.0 and r["Q"] > 0.0
        defect.append((r["Wsrc"] - r["Q"] - (r["Wtot"] - W0) - r["Dnum"]) / interaction)
        if n == 6:
            plain = Model2D(m.sheets, m.groups, iron=Iron(magnet_and_plate(n=6)[0], {0: BHCurve.linear(500.0), 1: PermanentMagnet((0.0, 0.0), mu_r=1.05)}))
            rp = plain.run(lambda t: np.array([300.0 * min(t, 1.0)]), 1.0, record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0), scheme="euler")[-1]
            assert rp["Wsrc"] == pytest.approx(r["Wsrc"], rel=1e-9) and rp["Wsrc"] == pytest.approx(rp["Q"] + rp["Wtot"] + rp["Dnum"], rel=1e-7)
    assert abs(defect[0]) < 1e-3 and abs(defect[1]) < abs(defect[0]) / 3.0


def test_a_static_magnet_induces_nothing_and_a_ramped_one_does():
    """The magnet is there from the start: a conductor that carries no current keeps none (it was cooled in
    the field), while its critical current sees the field (Kc 19 to 29 % below its zero-field value).
    With ``magnet_scale`` the remanence is ramped instead, and the tape screens the rising field and
    dissipates: the same magnet at the end, a different conductor."""
    kim = PowerLaw(KcKim(Jc0=1e11, B0=0.1), n=25.0)
    m, fe = tape_by_magnet(law=kim)
    st = m.iron_state(np.zeros(m.N))
    bx, by = fe.B_sheets(st)
    assert 0.1 < np.hypot(bx, by).mean() < 0.5
    out = m.run(lambda t: np.array([0.0]), 1.0, record=[1.0], dt_max=0.25, scheme="euler")[-1]
    assert np.abs(out["x"]).max() < 1e-9 and out["Q"] == 0.0
    assert m.kc.max() < 0.85 * kim.kc(np.zeros(1), np.zeros(1), None)[0]  # measured: 0.71 to 0.81 of the zero-field value
    mz, _ = tape_by_magnet(scale=lambda t: min(t, 1.0), law=kim)
    assert mz.iron.magnet_factor(0.25) == 0.25 and np.abs(mz.iron.B_sheets(mz.iron_state(np.zeros(mz.N), t=0.0))[0]).max() == 0.0
    oz = mz.run(lambda t: np.array([0.0]), 1.0, record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0), scheme="euler")[-1]
    assert np.abs(oz["x"]).max() > 1.0 and oz["Q"] > 0.0 and abs(oz["I"][0]) < 1e-9  # screening currents, no net current
    assert np.sqrt(mz.iron.state["b2"]).max() == pytest.approx(np.sqrt(st["b2"]).max(), rel=0.05)  # the same magnet (plus the tape's small field)


def test_regions_materials_and_the_report(tmp_path):
    full, plate = magnet_and_plate(n=6)
    with pytest.raises(ValueError, match="give a material for each"):
        Iron(full, BHCurve.linear(500.0))
    with pytest.raises(ValueError, match=r"no material for the mesh regions \[1\]"):
        Iron(full, {0: BHCurve.linear(500.0)})
    with pytest.raises(ValueError, match="one integer per triangle"):
        IronMesh(plate.p, plate.tri, plate.iface, [], region=[0, 1])
    with pytest.raises(ValueError, match="recoil permeability"):
        PermanentMagnet((0.0, 1.0), mu_r=0.0)
    bad = Iron(disc_mesh(0.01, nr=3, nt=12), PermanentMagnet(lambda x, y: np.ones(3)))
    with pytest.raises(ValueError, match="must return an array"):
        no_current("cart", bad)
    full.save(tmp_path / "mesh.npz")
    again = IronMesh.load(tmp_path / "mesh.npz")
    np.testing.assert_array_equal(again.region, full.region)
    assert np.all(IronMesh(plate.p, plate.tri, plate.iface).region == 0)
    info = PermanentMagnet((0.0, 1.3), mu_r=1.05, source="data sheet X").info()
    assert info["remanence_T"] == [0.0, 1.3] and info["mu_r"] == 1.05 and "data sheet X" in info["source"]["citation"]
    m, _ = tape_by_magnet()
    with RunReport("magnet_test", purpose="a tape next to a magnet and an iron plate", path=tmp_path / "magnet.html") as rep:
        m.run(lambda t: np.array([100.0 * t]), 0.2, record=[0.2], dt_max=0.1, report=rep, scheme="euler")
    roles = [mt["role"] for mt in rep.rec["materials"]]
    assert any("permanent magnet" in r for r in roles) and any("iron" in r for r in roles)
    iron = rep.rec["geometry"][0]["params"]["iron"]
    assert iron["regions"] == {"0": "linear iron", "1": "permanent magnet"} and iron["magnet_regions"] == [1]
    names = {s_["name"]: s_["value"] for s_ in rep.rec["scalars"]}
    key = next(k for k in names if "lowest mu0 H along the magnetisation" in k)
    assert names[key] < 0.0
