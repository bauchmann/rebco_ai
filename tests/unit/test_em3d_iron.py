"""Iron and permanent magnets in 3D (``em3d.iron.Iron3D``) and their coupling to the sheets
(``Model3D(iron=)``): spheres with exact answers, and a ring round a sphere, whose added inductance has a
series."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import binom, eval_legendre

from rebco_ai.circuits import Diagonal
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import Model3D, annulus_mesh, rect_mesh
from rebco_ai.em3d.iron import MU0, Iron3D, halbach_remanence
from rebco_ai.em3d.volume import annulus_tets, box_tets, delaunay_ball
from rebco_ai.kernels.segments import circular_loop, self_inductance
from rebco_ai.materials.bh import BHCurve
from rebco_ai.materials.critical_current import KcKim
from rebco_ai.post.report import RunReport

R = 0.05
STEEL = BHCurve(np.array([0.0, 0.6, 1.2, 1.5, 1.7, 1.9, 2.05, 2.2]), np.array([0.0, 100, 300, 1000, 3000, 1e4, 3e4, 1e5]), source="made up for the test: a saturating curve")


@pytest.fixture(scope="module")
def ball():
    return delaunay_ball(R, n_shells=6)


def test_curve_inverted_for_the_scalar_potential():
    """mu(H) and its slope are those of the 2D solver's nu(B^2), inverted: H(B(H)) = H, and the slope is the
    derivative."""
    for h in (1.0, 100.0, 500.0, 5e3, 2e5, 5e6):
        mu, dmu = STEEL.mu_of_H(np.array([h]))
        assert float(STEEL.H_of_B(mu[0] * h)) == pytest.approx(h, rel=1e-12)
        if h not in (100.0,):  # not at a breakpoint of the table, where the slope jumps
            num = (STEEL.mu_of_H(np.array([h * 1.0001]))[0][0] - STEEL.mu_of_H(np.array([h * 0.9999]))[0][0]) / (2e-4 * h)
            assert dmu[0] == pytest.approx(num, rel=1e-5, abs=1e-18)
    lin = BHCurve.linear(1000.0)
    np.testing.assert_allclose(lin.mu_of_H(np.array([0.0, 10.0, 1e6]))[0], 1000.0 * MU0, rtol=1e-12)


@pytest.mark.parametrize("mur", [100.0, 5000.0])
def test_permeable_sphere_in_a_uniform_field(ball, mur):
    """H inside is 3 H0 / (mu_r + 2), outside the sphere is a dipole. -0.17 % inside; the dipole is 1.35 % low,
    which is the volume that the inscribed polyhedron lacks (1.2 %). The same at mu_r = 100 and 5000: no loss of
    accuracy at high permeability."""
    fe = Iron3D(*ball, BHCurve.linear(mur))
    assert fe.n_bodies == 1 and fe.vol.sum() == pytest.approx(4 / 3 * np.pi * R**3, rel=0.015)
    H0 = 1e4
    st = fe.solve(np.tile([0.0, 0.0, H0], (fe.nt, 1)))
    assert st.converged and st.it <= 2
    assert float(np.average(fe.H_iron(st)[:, 2], weights=fe.vol)) == pytest.approx(3.0 / (mur + 2.0) * H0, rel=4e-3)
    mom = 4 / 3 * np.pi * R**3 * 3.0 * (mur - 1) / (mur + 2) * H0
    B = fe.field_at(st, np.array([[0.0, 0.0, 3 * R], [4 * R, 0.0, 0.0]]))
    assert B[0, 2] == pytest.approx(MU0 * 2 * mom / (4 * np.pi * (3 * R) ** 3), rel=0.02)
    assert B[1, 2] == pytest.approx(-MU0 * mom / (4 * np.pi * (4 * R) ** 3), rel=0.02)
    assert abs(B[0, 0]) + abs(B[0, 1]) < 1e-3 * abs(B[0, 2])


def test_saturating_sphere_against_the_demagnetisation_relation(ball):
    """B inside a sphere of a saturating steel: H_in + M / 3 = H0 with M from the curve. -0.17 % in the linear
    part, -0.06 % at 5 T; Newton with backtracking converges to 1e-10 in up to 12 iterations."""
    fe = Iron3D(*ball, STEEL)
    for H0 in (1e5, 2e6):
        st = fe.solve(np.tile([0.0, 0.0, H0], (fe.nt, 1)), tol=1e-10)
        assert st.converged and st.res < 1e-10
        f = lambda Hi, H0=H0: Hi + (STEEL.mu_of_H(np.array([Hi]))[0][0] * Hi / MU0 - Hi) / 3.0 - H0
        Hx = brentq(f, 1e-9, 3 * H0 + 1e4)
        assert float(np.average(fe.B_iron(st)[:, 2], weights=fe.vol)) == pytest.approx(STEEL.mu_of_H(np.array([Hx]))[0][0] * Hx, rel=4e-3)


def test_uniformly_magnetised_sphere(ball):
    """A sphere of remanence Br and mu_r = 1: B = 2/3 Br inside, uniform; outside the dipole of its moment."""
    p, t = ball
    Br = np.zeros((len(t), 3))
    Br[:, 2] = 1.2
    pm = Iron3D(p, t, BHCurve.linear(1.0), Br=Br, mu_r_magnet=1.0)
    st = pm.solve(np.zeros((pm.nt, 3)), tol=1e-11)
    Bin = pm.B_iron(st)
    assert float(np.average(Bin[:, 2], weights=pm.vol)) == pytest.approx(0.8, rel=3e-3) and np.abs(Bin[:, :2]).mean() < 1e-3 * 1.2
    mom = 4 / 3 * np.pi * R**3 * 1.2 / MU0
    B = pm.field_at(st, np.array([[0.0, 0.0, 3 * R], [4 * R, 0.0, 0.0]]))
    assert B[0, 2] == pytest.approx(MU0 * mom * 2 / (4 * np.pi * (3 * R) ** 3), rel=0.02)
    assert B[1, 2] == pytest.approx(-MU0 * mom / (4 * np.pi * (4 * R) ** 3), rel=0.02)
    np.testing.assert_allclose(pm.magnetisation(st)[:, 2], 1.2 / MU0, rtol=1e-9)  # mu_r = 1: M is the remanence


def test_field_is_minus_the_gradient_of_the_potential_and_the_operator_is_checked_for_size(ball):
    fe = Iron3D(*ball, BHCurve.linear(500.0))
    st = fe.solve(lambda X: np.tile([2e3, 0.0, 1e4], (len(X), 1)))
    X = np.array([[0.08, 0.02, 0.03], [-0.03, 0.09, -0.01], [0.0, 0.0, 0.12]])
    d = 1e-6
    num = np.column_stack([-(fe.potential_at(st, X + d * e) - fe.potential_at(st, X - d * e)) / (2 * d) for e in np.eye(3)])
    np.testing.assert_allclose(fe.field_at(st, X), MU0 * num, rtol=1e-6, atol=1e-9 * np.abs(num).max() * MU0)
    op = fe.field_operator(X, dtype=np.float64)
    np.testing.assert_allclose(fe.field_from(op, st), fe.field_at(st, X), rtol=1e-12)
    with pytest.raises(MemoryError, match="field operator"):
        fe.field_operator(np.zeros((1000, 3)), max_bytes=1e6)
    # two bodies: the surface potential of the source has a constant on each
    p2, t2 = delaunay_ball(0.02, n_shells=3, center=(0.2, 0.0, 0.0))
    p1, t1 = ball
    two = Iron3D(np.vstack([p1, p2]), np.vstack([t1, t2 + len(p1)]), BHCurve.linear(100.0))
    assert two.n_bodies == 2 and two.solve(np.tile([0.0, 0.0, 1e4], (two.nt, 1))).converged


def ring_and_sphere(mur, n_shells=6, **kw):
    """A thin ohmic ring (one unknown: the current round its hole) round a sphere at its centre."""
    fe = Iron3D(*delaunay_ball(0.01, n_shells=n_shells), BHCurve.linear(mur))
    return Model3D(annulus_mesh(0.014, 0.016, nr=1, nt=96), Ohmic(1e-4), iron=fe, **kw), fe


def test_ring_round_a_sphere_gains_the_inductance_of_the_series():
    """The sphere answers every multipole l of the ring's field with (mu_r - 1) l / (mu_r l + l + 1) of it, which
    adds mu0 pi a sum_k beta_l c_k (l + 1) (R / a)^(2l + 1) int_0^1 P_l to the inductance of a loop of radius a
    (l = 2k + 1, c_k = binom(-1/2, k)): 18.5 nH on 67.8 nH here. The model: -0.59 % (the polyhedron's volume;
    -2.66 % with 4 shells, +0.05 % with 8. With the magnetisation's potential along the ring, as before the
    boundary elements' was built: -3.39 %, -0.93 %, -0.16 %).
    The iron's flux through the HOLE is the line integral of its vector potential along the ring; the flux
    through the ring's own surface alone gave -1.3 nH: an iron core that LOWERED the inductance.
    A sphere of mu_r = 1 adds +0.082 % of the ring's own inductance: the discrete traces of the source are not
    exactly compatible, so the boundary elements have a small field of their own there, whose flux through a
    hemisphere on the ring is 0.079 %. The potential now reports it; the magnetisation's, which is zero at
    mu_r = 1, did not (-0.017 % then, from the ring's own surface alone). Tolerance 0.1 %."""
    a, Rs = 0.015, 0.01
    m, fe = ring_and_sphere(1000.0)
    e = np.ones(1)
    dL = float(m.iron_flux(fe.solve(m.iron_source(e)))[0][0])
    series = 0.0
    for k in range(8):
        l_ = 2 * k + 1
        x = np.linspace(0.0, 1.0, 20001)
        series += (999.0 * l_ / (1000.0 * l_ + l_ + 1)) * binom(-0.5, k) * (l_ + 1) * (Rs / a) ** (2 * l_ + 1) * np.trapezoid(eval_legendre(l_, x), x)
    assert dL == pytest.approx(MU0 * np.pi * a * series, rel=0.03) and dL > 0.2 * float(e @ m.Mv(e))
    m1, fe1 = ring_and_sphere(1.0, n_shells=4)
    assert abs(float(m1.iron_flux(fe1.solve(m1.iron_source(e)))[0][0])) < 1e-3 * float(e @ m1.Mv(e))


def test_coupled_decay_and_reciprocity():
    """The ring's current decays with L0 + dL: every implicit-Euler step of the coupled run is
    I / (1 + R dt / (L0 + dL)), to 1e-8 (the iron is linear and the ring has one mode, so the secant of the
    iron-sheet iteration is exact: 3 passes per step, 6 without it). And the iron links a coil and the ring
    symmetrically: its flux through the ring per ampere in the coil is its flux through the coil's disc per
    ampere in the ring, to 0.4 %."""
    m, fe = ring_and_sphere(1000.0, n_shells=4)
    e = np.ones(1)
    L0, Rr = float(e @ m.Mv(e)), float(m.resistive(e)[0][0])
    dL = float(m.iron_flux(fe.solve(m.iron_source(e)))[0][0])
    dt, n = 2e-6, 12
    out = m.run(None, n * dt, dt_max=dt, x0=np.array([1.0]), record_all=True, scheme="euler")
    I = np.array([r["x"][0] for r in out])
    np.testing.assert_allclose(I, (1 + Rr * dt / (L0 + dL)) ** -np.arange(n + 1.0), rtol=1e-8)
    assert m.stats["iron_passes"] == 3 * n and out[-1]["iron"].converged and out[-1]["B_iron"].shape == (m.mesh.Ne, 3)
    slow, _ = ring_and_sphere(1000.0, n_shells=4)
    slow.iron_accelerate = False
    slow.run(None, 2 * dt, dt_max=dt, x0=np.array([1.0]), scheme="euler")
    assert slow.stats["iron_passes"] > 1.5 * 3 * 2
    # the work of the iron's field on the current is its share of the energy the ring gave up
    r = out[-1]
    assert r["Wiron"] + r["Wext"] + r["Wsrc"] == pytest.approx(r["Q"] + r["W"] - 0.5 * L0 + r["Dnum"], rel=1e-6)
    coil = circular_loop(0.02, center=(0.0, 0.0, 0.012), n=180)
    mc, fc = ring_and_sphere(1000.0, n_shells=4, sources=[coil])
    phi_ring = float(mc.iron_flux(fc.solve(mc.iron_source(np.zeros(1), source_currents=[1.0])))[0][0])
    st = fc.solve(mc.iron_source(e))
    rg, wg = np.polynomial.legendre.leggauss(24)
    rr, th = 0.01 * (rg + 1), (np.arange(48) + 0.5) * 2 * np.pi / 48
    X = np.array([[r_ * np.cos(a_), r_ * np.sin(a_), 0.012] for r_ in rr for a_ in th])
    phi_coil = float(np.sum(0.01 * wg * rr * mc.field_at(np.zeros(1), X, iron_state=st)[:, 2].reshape(24, 48).mean(axis=1)) * 2 * np.pi)
    assert phi_ring == pytest.approx(phi_coil, rel=0.01) and phi_ring > 0


def test_superconducting_strip_next_to_an_iron_block(tmp_path):
    """A strip with Kc(B) in a field ramp, an iron block beside it: the iron concentrates the field on the strip
    (its B at the strip adds to the applied one, and Kc sees it), the iron's state is in the records and gives
    the field anywhere, the strip's loss differs from the one without iron, and the run report shows the iron."""
    law = lambda: PowerLaw(KcKim(2.5e4, 0.05), n=25.0)
    strip = lambda: rect_mesh(np.linspace(-2e-3, 2e-3, 7), np.linspace(-6e-3, 6e-3, 13))
    p, t = box_tets(np.linspace(-4e-3, 4e-3, 4), np.linspace(-6e-3, 6e-3, 5), np.linspace(1.5e-3, 7.5e-3, 4))
    fe = Iron3D(p, t, STEEL)
    field = lambda t_: np.array([0.0, 0.0, 0.03 * min(t_ / 0.05, 1.0)])
    m = Model3D(strip(), law(), iron=fe)
    with RunReport("em3d_iron_test", purpose="a strip next to an iron block", path=tmp_path / "iron.html") as rep:
        r = m.run(field, 0.05, dt_max=0.005, record=[0.05], report=rep)[-1]
    html = (tmp_path / "iron.html").read_text()
    assert "[iron] largest |B| in a tetrahedron" in html and "Surface of the iron" in html and "iron coupling" in html
    r0 = Model3D(strip(), law()).run(field, 0.05, dt_max=0.005, record=[0.05])[-1]
    assert r["iron"].converged and np.abs(r["B_iron"][:, 2]).max() > 0.2 * 0.03
    assert abs(r["Qtr"] / r0["Qtr"] - 1.0) > 0.05 and np.all(np.isfinite(r["x"]))
    X = np.array([[0.0, 0.0, -5e-3]])
    with_iron = m.field_at(r["x"], X, B=field(0.05), iron_state=r["iron"])
    assert abs(with_iron[0, 2] - m.field_at(r["x"], X, B=field(0.05))[0, 2]) > 1e-4
    assert m.stats["iron_passes"] >= 10 and m.nrej == 0
    # electrodes beside iron are a model since 0.122.51 (``test_em3d_iron_potential.py``), a volume conductor in ``test_em3d_iron_volume.py``
    me = Model3D(strip(), law(), iron=fe, electrodes=[dict(name="a", sheet_nodes=lambda q: q[:, 1] < -6e-3 + 1e-9), dict(name="b", sheet_nodes=lambda q: q[:, 1] > 6e-3 - 1e-9, ground=True)])
    assert me.npsi > 0 and me._iron_psi is not None and m._iron_psi is None


def _halbach_2d(ri, ro, Br, mur):
    """Infinitely long dipole Halbach cylinder with recoil permeability mur: the potential is f(r) cos(theta)
    with f = A r in the bore, c r ln r + a r + b / r in the magnet (c = Br / (mu0 mur)) and D / r outside;
    continuity of the potential and of B_r at both radii. Returns the bore field and D (the dipole left
    outside, which vanishes for mur = 1, where the bore field is Br ln(ro / ri))."""
    c = Br / (MU0 * mur)
    M = np.array([[ri, -ri, -1 / ri, 0.0], [-MU0, MU0 * mur, -MU0 * mur / ri**2, 0.0], [0.0, ro, 1 / ro, -1 / ro], [0.0, MU0 * mur, -MU0 * mur / ro**2, MU0 / ro**2]])
    A, _, _, D = np.linalg.solve(M, [c * ri * np.log(ri), -Br * np.log(ri), -c * ro * np.log(ro), -Br * np.log(ro)])
    return -MU0 * A, D


@pytest.mark.parametrize("nseg,mur", [(0, 1.0), (16, 1.0), (0, 1.05)])
def test_halbach_cylinder_against_the_closed_form(nseg, mur):
    """A dipole Halbach cylinder ten outer radii long: the bore field of the infinite one, Br ln(ro / ri), times
    sin(a) / a with a = 2 pi / nseg for wedges, and the exact two-dimensional solution with a recoil
    permeability (which takes 2.4 % off). Measured: -0.74 %, -0.60 %, -0.72 % on this mesh, -0.47 % with twice
    the elements round and along; the rest is the finite length. Tolerance 1.2 %."""
    ri, ro, L, Br = 0.008, 0.012, 0.12, 1.2
    p, t = annulus_tets(ri, ro, L, n_az=48, n_rad=2, z0=-L / 2, z_layers=[(0.15, 8), (0.7, 8), (0.15, 8)])
    fe = Iron3D(p, t, BHCurve.linear(1.0), Br=halbach_remanence(p[t].mean(axis=1), Br, nseg=nseg), mu_r_magnet=mur)
    st = fe.solve(np.zeros((fe.nt, 3)), tol=1e-10)
    B = fe.field_at(st, np.array([[0.0, 0.0, 0.0], [0.002, 0.001, 0.0], [0.03, 0.0, 0.0], [0.0, 0.03, 0.0]]))
    ideal, D = _halbach_2d(ri, ro, Br, mur)
    assert _halbach_2d(ri, ro, Br, 1.0)[0] == pytest.approx(Br * np.log(ro / ri), rel=1e-12)
    ideal *= 1.0 if not nseg else np.sin(2 * np.pi / nseg) / (2 * np.pi / nseg)
    assert B[0, 0] == pytest.approx(ideal, rel=0.012)
    assert B[1, 0] == pytest.approx(B[0, 0], rel=3e-3)  # the bore field is uniform (0.12 % a quarter of the bore out)
    assert np.abs(B[:2, 1:]).max() < 0.01 * ideal
    if mur == 1.0:  # nothing outside (7e-5 T measured, from the ends)
        assert np.abs(B[2:]).max() < 5e-4 * ideal
    else:  # the dipole the recoil permeability leaves outside: +6.5 % and -21 % measured a quarter of the length out
        assert B[2, 0] == pytest.approx(MU0 * D / 0.03**2, rel=0.25)
        assert B[3, 0] == pytest.approx(-MU0 * D / 0.03**2, rel=0.25)


def test_coil_in_a_circuit_round_an_iron_sphere():
    """A source coil closed by a network sees the iron in its own voltage: the iron's flux through the coil,
    from the moments of the iron's tetrahedra against the coil's field (reciprocity). Round a sphere of
    mu_r = 1000 the coil gains the inductance of the multipole series (within 3 %: the polyhedron's volume),
    the same route gives the iron's flux through the coil per ampere in a ring as the ring's flux per ampere
    in the coil (1 %), and a voltage step on the coil through a resistor charges it with L1 + dL: every
    implicit-Euler step to 1e-6. Until 0.44.0's tests the network step also counted the sources' own flux
    twice when iron was present."""
    a, Rs = 0.02, 0.01
    coil = circular_loop(a, n=180, name="coil")
    L1 = self_inductance(coil, 0.3e-3)
    fe = Iron3D(*delaunay_ball(Rs, n_shells=4), BHCurve.linear(1000.0))
    m = Model3D(annulus_mesh(0.014, 0.016, nr=1, nt=96), Ohmic(1e3), iron=fe, sources=[coil], lumped_inductance=[[L1]])
    st = fe.solve(m.iron_source(np.zeros(1), source_currents=[1.0]))
    dL = float(m.iron_flux_sources(st)[0])
    series = 0.0
    for k in range(8):
        l_ = 2 * k + 1
        x = np.linspace(0.0, 1.0, 20001)
        series += (999.0 * l_ / (1000.0 * l_ + l_ + 1)) * binom(-0.5, k) * (l_ + 1) * (Rs / a) ** (2 * l_ + 1) * np.trapezoid(eval_legendre(l_, x), x)
    assert dL == pytest.approx(MU0 * np.pi * a * series, rel=0.04)
    e = np.ones(1)
    assert float(m.iron_flux_sources(fe.solve(m.iron_source(e)))[0]) == pytest.approx(float(m.iron_flux(st)[0][0]), rel=0.01)
    R1, V0, L = 2e-3, 0.01, L1 + dL
    dt, n = 0.05 * L / R1, 10
    out = m.run(None, n * dt, dt_max=dt, record_all=True, scheme="euler", dt_corner=False, network=Diagonal({0: (1.0, R1, -V0)}, m.nc))
    I = [0.0]
    for _ in range(n):
        I.append((I[-1] + V0 * dt / L) / (1.0 + R1 * dt / L))
    np.testing.assert_allclose([r["circuit_current"][0] for r in out], I, rtol=1e-6, atol=1e-9 * V0 / R1)


def test_a_linear_solve_that_misses_its_tolerance_by_rounding_is_not_redone_densely(monkeypatch):
    """GMRES on the surface unknowns is asked for 1e-11 and is judged on the true residual, which it misses by
    rounding in about a third of the solves (1.1e-11 to 1.9e-11 measured). Until 0.56.0 each such solve was
    thrown away and the Schur complement formed densely: 5 of 12 Newton iterations on a brick of 23 040
    tetrahedra, and 91 s instead of 30 s on a ring of 82 944. Here GMRES is made to report a miss every time:
    its iterate is taken (far below what the Newton iteration needs), the result is the same to 1e-9, and an
    iterate that is really wrong still goes to the dense solve."""
    import rebco_ai.em3d.iron as iron_module

    p, t = box_tets(np.linspace(-0.02, 0.02, 9), np.linspace(-0.015, 0.015, 7), np.linspace(-0.01, 0.01, 6))
    steel = BHCurve(np.array([0.0, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0, 2.4]), np.array([0.0, 60.0, 150.0, 400.0, 1500.0, 8000.0, 30000.0, 3.4e5]))
    Hs = lambda Y: np.tile(5e5 * np.array([1.0, 0.3, 0.2]), (len(Y), 1))
    Xp = np.array([[0.0, 0.0, 0.03], [0.03, 0.005, 0.004]])
    fe = Iron3D(p, t, steel)
    assert len(fe.inner) > 0
    ref = fe.field_at(fe.solve(Hs), Xp)
    gmres = iron_module.fgmres_continued  # the package's GMRES since 0.122.1; scipy's before

    def missed(scale):
        def solve(*a, **k):
            y, its, _, rel, n = gmres(*a, **k)
            return scale * y, its, False, rel, n

        return solve

    monkeypatch.setattr(iron_module, "fgmres_continued", missed(1.0))
    fe.stats.update(gmres_fallbacks=0, gmres_near=0)
    st = fe.solve(Hs)
    assert st.converged and fe.stats["gmres_fallbacks"] == 0 and fe.stats["gmres_near"] == st.it
    assert np.abs(fe.field_at(st, Xp) - ref).max() < 1e-9 * np.abs(ref).max()
    monkeypatch.setattr(iron_module, "fgmres_continued", missed(0.0))
    st = fe.solve(Hs)
    assert st.converged and fe.stats["gmres_fallbacks"] == st.it
    assert np.abs(fe.field_at(st, Xp) - ref).max() < 1e-9 * np.abs(ref).max()


def test_bodies_that_touch_with_nodes_of_their_own_are_refused():
    """Two boxes side by side, each with its own nodes: their common face would be boundary of both, with every
    boundary element collocated on its twin (the 2D solver's case gave a wrong field without a sign). Refused;
    the same two boxes as one conforming mesh are one body."""
    p1, t1 = box_tets(np.linspace(0.0, 0.1, 3), np.linspace(0.0, 0.1, 3), np.linspace(0.0, 0.1, 3))
    p2, t2 = box_tets(np.linspace(0.1, 0.2, 3), np.linspace(0.0, 0.1, 3), np.linspace(0.0, 0.1, 3))
    with pytest.raises(ValueError, match="bodies that touch are"):
        Iron3D(np.vstack([p1, p2]), np.vstack([t1, t2 + len(p1)]), BHCurve.linear(100.0))
    p, t = box_tets(np.linspace(0.0, 0.2, 5), np.linspace(0.0, 0.1, 3), np.linspace(0.0, 0.1, 3))
    assert Iron3D(p, t, BHCurve.linear(100.0)).n_bodies == 1


def test_field_at_many_points_goes_through_the_tree():
    """``Iron3D.field_at``: up to 2e7 pairs of points and boundary unknowns the dense operator in chunks, above
    it the tree (0.116.0; 29 s against 0.2 s for 30 000 points and 5414 boundary triangles). On a sphere with
    1378 boundary triangles and 12 000 points outside it, the tree is within 1e-6 of the largest field of the
    dense operator (measured 2e-7 at the default opening angle 0.05), "auto" is the tree there and the dense
    operator on 100 points."""
    fe = Iron3D(*delaunay_ball(R, n_shells=7), BHCurve.linear(500.0))
    st = fe.solve(np.tile([2e3, 0.0, 1e4], (fe.nt, 1)))
    rng = np.random.default_rng(0)
    X = rng.standard_normal((12000, 3))
    X = X / np.linalg.norm(X, axis=1)[:, None] * rng.uniform(1.02 * R, 5 * R, len(X))[:, None]
    assert len(X) * (fe.nb + fe.nt) > 2e7
    dense, tree, auto = fe.field_at(st, X[:3000], method="dense"), fe.field_at(st, X, method="tree"), fe.field_at(st, X)
    big = np.abs(dense).max()
    assert 0.0 < np.abs(tree[:3000] - dense).max() < 1e-6 * big
    assert np.array_equal(auto, tree)
    assert np.array_equal(fe.field_at(st, X[:100]), fe.field_at(st, X[:100], method="dense"))
    with pytest.raises(ValueError, match="method"):
        fe.field_at(st, X[:10], method="fast")
