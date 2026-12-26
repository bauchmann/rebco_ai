"""Anisotropic iron in the 3D solver (``em3d.iron.Iron3D`` with ``materials.bh.AnisotropicBH`` and
``LaminatedBH``): closed forms on a sphere, the isotropic limits, the tangent, and the compressed path's
Cholesky factorisation."""

import numpy as np
import pytest

from rebco_ai.em3d.iron import MU0, Iron3D
from rebco_ai.em3d.volume import annulus_tets, delaunay_ball
from rebco_ai.materials.bh import AnisotropicBH, BHCurve, LaminatedBH, parallel

R = 0.05
HD = np.concatenate([[0.0], np.logspace(0.5, 7.2, 90)])
STEEL = BHCurve(MU0 * HD + 2.0 * (2 / np.pi) * np.arctan(np.pi * 2000 * MU0 * HD / 4.0), HD, source="made up for the test: smooth, saturating at 2 T")


@pytest.fixture(scope="module")
def ball():
    return delaunay_ball(R, n_shells=5)


@pytest.mark.parametrize("axis", [(0.0, 0.0, 1.0), (0.3, -0.5, 0.8)])
def test_anisotropic_sphere_in_a_uniform_field(ball, axis):
    """A sphere with mu_r = 300 along e and 3 across it in a field that is along neither: H inside is uniform
    with 3 H0_i / (mu_i + 2) on the principal axes. -0.29 % along and 0.1 to 0.16 % across on 5 shells (-0.11 %
    and 0.04 to 0.06 % on 8), the same for an axis along z and for a skew one. One Newton step."""
    e = np.array(axis) / np.linalg.norm(axis)
    fe = Iron3D(*ball, AnisotropicBH(BHCurve.linear(300.0), BHCurve.linear(3.0), e))
    H0 = np.array([4e3, -2e3, 1e4])
    st = fe.solve(np.tile(H0, (fe.nt, 1)))
    assert st.converged and st.it <= 2
    H = np.average(fe.H_iron(st), axis=0, weights=fe.vol)
    Ha, H0a = H @ e, H0 @ e
    assert Ha == pytest.approx(3.0 * H0a / 302.0, rel=5e-3)
    np.testing.assert_allclose(H - Ha * e, 3.0 * (H0 - H0a * e) / 5.0, rtol=0, atol=3e-3 * np.linalg.norm(H0 - H0a * e))
    B = fe.B_iron(st)
    np.testing.assert_allclose(np.average(B, axis=0, weights=fe.vol) @ e, 300.0 * MU0 * Ha, rtol=1e-12)


def test_towers_that_point_at_the_centre(ball):
    """The axis from a point: mu_r = 4 along the radius, 12 across. Outside, the ball is the dipole of an
    isotropic one with mu_r = 8 (the potential inside goes like r^2 cos(theta)); the same mesh with mu_r = 8
    gives the same field at two points to 1 %, and both are within 2.5 % of the dipole (the polyhedron's
    missing volume, as for the isotropic sphere)."""
    Hs = lambda fe: np.tile([0.0, 0.0, 1e4], (fe.nt, 1))
    X = np.array([[0.0, 0.0, 3 * R], [4 * R, 0.0, 0.0]])
    fa = Iron3D(*ball, AnisotropicBH(BHCurve.linear(4.0), BHCurve.linear(12.0), {"from_point": (0.0, 0.0, 0.0)}))
    fi = Iron3D(*ball, BHCurve.linear(8.0))
    Ba, Bi = fa.field_at(fa.solve(Hs(fa)), X), fi.field_at(fi.solve(Hs(fi)), X)
    mom = 4 / 3 * np.pi * R**3 * 3.0 * 7.0 / 10.0 * 1e4
    ref = np.array([MU0 * 2 * mom / (4 * np.pi * (3 * R) ** 3), -MU0 * mom / (4 * np.pi * (4 * R) ** 3)])
    np.testing.assert_allclose(Ba[:, 2], Bi[:, 2], rtol=1e-2)
    np.testing.assert_allclose(Ba[:, 2], ref, rtol=2.5e-2)


def test_isotropic_limits_and_regions(ball):
    """Equal linear curves along and across are isotropic iron (the potential to 1e-12, through the general
    assembly with B and dB/dH per tetrahedron against the scalar one). One law given per region is that law;
    two regions with two laws are solved together; a region without a law is refused."""
    p, tet = ball
    Hs = np.tile([2e3, 0.0, 1e4], (Iron3D(p, tet, BHCurve.linear(50.0)).nt, 1))
    a = Iron3D(p, tet, BHCurve.linear(50.0)).solve(Hs)
    b = Iron3D(p, tet, AnisotropicBH(BHCurve.linear(50.0), BHCurve.linear(50.0), (1.0, 2.0, 3.0))).solve(Hs)
    assert np.abs(a.psi - b.psi).max() < 1e-12 * np.abs(a.psi).max()
    upper = (p[tet].mean(axis=1)[:, 2] > 0).astype(int)
    lam = LaminatedBH(STEEL, 0.78, (0.0, 0.0, 1.0))
    one, two = Iron3D(p, tet, lam), Iron3D(p, tet, {0: lam, 1: lam}, region=upper)
    Hbig = 40.0 * Hs
    s1, s2 = one.solve(Hbig), two.solve(Hbig)
    assert s1.converged and np.abs(s1.psi - s2.psi).max() < 1e-12 * np.abs(s1.psi).max()
    mixed = Iron3D(p, tet, {0: lam, 1: parallel(STEEL, 0.78)}, region=upper)
    s3 = mixed.solve(Hbig)
    assert s3.converged and mixed.info()["laws"] == {"0": lam.name, "1": parallel(STEEL, 0.78).name}
    Bz = mixed.B_iron(s3)[:, 2]
    assert np.average(Bz[upper == 1], weights=mixed.vol[upper == 1]) > 1.05 * np.average(Bz[upper == 0], weights=mixed.vol[upper == 0])  # across the plates less
    with pytest.raises(ValueError, match="regions"):
        Iron3D(p, tet, lam, region=upper)
    with pytest.raises(ValueError, match="no material"):
        Iron3D(p, tet, {0: lam}, region=upper)


@pytest.mark.parametrize("kind", ["separable", "laminated"])
def test_tangent_is_exact_symmetric_and_factorised_by_cholesky(ball, kind):
    """A saturated sphere of plates in an oblique field. The assembled interior block is the derivative of the
    residual (central difference along a random direction with a step of 1e-7 of the potential: 3e-10; with a
    step of 1e-6 some tetrahedra straddle a breakpoint of the table and the difference is 2e-5 off) and
    symmetric to rounding. The compressed path, whose preconditioner factorises that
    block as symmetric positive definite, converges without a missed linear solve to the dense path's
    potential (1e-6), in the same number of Newton iterations."""
    law = AnisotropicBH.laminated(STEEL, 0.78, (0.0, 0.6, 0.8), coupled=kind == "laminated")
    fe = Iron3D(*ball, law)
    Hs = np.tile([1e6, 0.0, 2e6], (fe.nt, 1))
    st = fe.solve(Hs)
    assert st.converged and np.linalg.norm(fe.B_iron(st), axis=1).max() > 2.0
    K, _ = fe._fem(st.psi)
    v, h = np.random.default_rng(0).standard_normal(fe.nv) * np.abs(st.psi).max(), 1e-7
    fd = (fe._fem(st.psi + h * v)[1] - fe._fem(st.psi - h * v)[1]) / (2 * h)
    assert np.linalg.norm(K @ v - fd) < 1e-7 * np.linalg.norm(fd)
    assert abs(K - K.T).max() < 1e-14 * abs(K).max()
    hm = Iron3D(*ball, law, bem="hmat")
    sh = hm.solve(Hs)
    assert sh.converged and hm.stats.get("gmres_fail", 0) == 0 and abs(sh.it - st.it) <= 1
    assert np.abs(sh.psi - st.psi).max() < 1e-6 * np.abs(st.psi).max()


def test_barrel_of_plates_takes_as_many_newton_iterations_as_isotropic_iron():
    """A barrel (inner radius 0.28 m, outer 0.44 m, 0.6 m long) of plates stacked along z, iron fraction 0.78,
    in an axial field that takes the isotropic packed barrel to 1.7 T: the flux crosses the plates. The stack's
    law and the separable one converge in 4 Newton iterations where the isotropic curve takes 11 (asserted: no
    more than the isotropic curve's plus two), and the barrel carries 1.28 T instead of 1.68 T (the gaps are in
    series; at a quarter of the field, 0.32 against 0.58 T). Flux purely across the plates: the two laws agree."""
    p, tet = annulus_tets(0.28, 0.44, 0.6, n_az=16, n_rad=2, n_z=6, z0=-0.3)
    H0 = 4e5
    its, bz = {}, {}
    for name, law in (("iso", parallel(STEEL, 0.78)), ("lam", LaminatedBH(STEEL, 0.78, (0.0, 0.0, 1.0))), ("sep", AnisotropicBH.laminated(STEEL, 0.78, (0.0, 0.0, 1.0), coupled=False))):
        fe = Iron3D(p, tet, law)
        st = fe.solve(np.tile([0.0, 0.0, H0], (fe.nt, 1)))
        assert st.converged
        its[name], bz[name] = st.it, float(np.average(fe.B_iron(st)[:, 2], weights=fe.vol))
    assert 1.5 < bz["iso"] < 2.3
    assert its["lam"] <= its["iso"] + 2 and its["sep"] <= its["iso"] + 2
    assert bz["lam"] < 0.8 * bz["iso"] and bz["sep"] == pytest.approx(bz["lam"], rel=1e-3)


@pytest.mark.parametrize("plates", [False, True])
def test_barrel_round_a_current_loop_against_the_axisymmetric_solver(plates):
    """A barrel (0.20 < r < 0.30 m, 0.24 m long, mu_r = 1000) round a loop of radius 0.1 m, in 3D and as an
    axisymmetric 2D model: two formulations (scalar potential and B(H) here, vector potential and H(B) there)
    and, with plates stacked along z, the two forms of ``LaminatedBH``. The iron's reaction field at four
    points agrees to 1.8 % solid and 1.9 % laminated on 24 x 3 x 8 cells (asserted at 3 %; 0.4 % on
    48 x 5 x 14). The plates lower the reaction on the axis by 31 %. This is also the case of a yoke round a
    solenoid that needs NO cut: the barrel's cross-section does not go round the loop's, no closed path in the
    iron links the current, and the source's surface potential is single valued."""
    from rebco_ai.conductors.sheet import Ohmic
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.em2d.iron import Iron, axi_torus_mesh
    from rebco_ai.kernels.segments import circular_loop

    a, I, solid = 0.1, 2000.0, BHCurve.linear(1000.0)
    zr = np.array([[0.0, 0.0], [0.05, 0.0], [0.0, 0.15], [0.2, 0.1]])
    m = Model2D([Sheet((-0.005, a), (0.005, a), Ohmic(1e-12), group=0, ne=4)], [dict(circuit=0, weight=1.0)], metric="axi",
                iron=Iron(axi_torus_mesh(0.20, 0.30, -0.12, 0.12, nr=8, nz=20), LaminatedBH(solid, 0.78, (1.0, 0.0)) if plates else solid, metric="axi"))  # fmt: skip
    bz2, br2 = m.iron.B_points(m.iron_state(m.Uinc @ np.array([I])), zr[:, 0], zr[:, 1])
    fe = Iron3D(*annulus_tets(0.20, 0.30, 0.24, n_az=24, n_rad=3, n_z=8, z0=-0.12), LaminatedBH(solid, 0.78, (0.0, 0.0, 1.0)) if plates else solid)
    st = fe.solve(circular_loop(a, n=720).B(fe.cen) * I / MU0)
    B3 = fe.field_at(st, np.column_stack([zr[:, 1], np.zeros(4), zr[:, 0]]))
    assert st.converged
    np.testing.assert_allclose(B3[:, 2], bz2, rtol=0.03)
    assert B3[3, 0] == pytest.approx(br2[3], rel=0.03)
    assert bz2[0] == pytest.approx(1.933e-4 if plates else 2.813e-4, rel=2e-3)
