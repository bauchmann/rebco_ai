"""The 3D iron's compressed, iterative path (``Iron3D(bem="hmat")``, ``docs/dev/IRON_BEM_COMPRESSED.md``, D32):
the H-matrices of the single and double layer against the dense ones, with mirror and sector images; the sphere
and the Halbach cylinder against their closed forms; the dense path against the compressed one with mirrors and
with a sector (matching and non-matching cut faces), linear and saturating; the GMRES count bounded under
refinement; a GMRES miss counted, and refused when it does not halve the residual."""

import warnings

import numpy as np
import pytest

from rebco_ai.em3d import iron as iron_mod
from rebco_ai.em3d.iron import MU0, Iron3D, _double, halbach_remanence
from rebco_ai.em3d.iron_bem import DOUBLE, SINGLE, BEMHMatrix
from rebco_ai.em3d.volume import annulus_tets, box_tets, delaunay_ball
from rebco_ai.kernels.tri3d import DUNAVANT7, _tri_pot
from rebco_ai.linalg.hmat_point import combine_images, mirror_images, sector_images
from rebco_ai.materials.bh import BHCurve

STEEL = BHCurve(np.array([0.0, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0, 2.4]), np.array([0.0, 60.0, 150.0, 400.0, 1500.0, 8000.0, 30000.0, 3.4e5]))
X = np.array([[0.0, 0.0, 0.03], [0.004, 0.003, 0.002], [0.05, 0.01, 0.004], [-0.02, 0.045, -0.012], [0.012, -0.03, 0.02]])


def ring_sector(n, nphi, r=(0.02, 0.04), z=(-0.008, 0.012), slide=0.0):
    """A sector of a ring, 2 pi / n wide; ``slide`` moves the nodes in r on the second cut face only (non-matching
    cut faces)."""
    q, t = box_tets(np.linspace(*r, 4), np.linspace(0.0, 2 * np.pi / n, nphi + 1), np.linspace(*z, 4))
    r0, r1 = r
    q[:, 0] += slide * (q[:, 1] / (2 * np.pi / n)) * (r1 - r0) * np.sin(np.pi * (q[:, 0] - r0) / (r1 - r0))
    return np.column_stack([q[:, 0] * np.cos(q[:, 1]), q[:, 0] * np.sin(q[:, 1]), q[:, 2]]), t


BRICK = (np.linspace(-0.02, 0.02, 9), np.linspace(-0.015, 0.015, 7), np.linspace(0.0, 0.01, 4))
GEOMETRIES = {
    "ball": (lambda: delaunay_ball(0.05, n_shells=7), None),
    "brick, odd mirror in z": (lambda: box_tets(*BRICK), mirror_images("z", signs=[-1.0])),
    "brick, even mirror in z": (lambda: box_tets(*BRICK), mirror_images("z", signs=[1.0])),
    "quarter ring, antiperiodic": (lambda: ring_sector(4, 5), sector_images(4)),
    "quarter ring with an odd mirror in z": (lambda: ring_sector(4, 5, z=(0.0, 0.012)), combine_images(sector_images(4), mirror_images("z", signs=[-1.0]))),
}


@pytest.mark.parametrize("geom", list(GEOMETRIES))
def test_compressed_layers_against_the_dense_ones(geom):
    """Products with random vectors to a few times the ACA tolerance (measured 0.2 to 0.5 of it), and the free term
    (the unsigned row sum, a second operator applied once and kept nowhere) to the tolerance 1e-6 (measured
    2.6e-7 at worst, on the ball). The entries are the
    dense path's own: the double layer exactly, the single layer to 1e-10 (the 7-point rule beyond ten triangle
    sizes in place of the exact formula's floor)."""
    make, images = GEOMETRIES[geom]
    fe = Iron3D(*make(), STEEL, images=images)
    geo = dict(cen=fe.cen, V=fe.V, nrm=fe.n, area=fe.area, tnode=fe.tnode, nb=fe.nb)
    Dn = sum(sg * _double(fe.cen, np.ascontiguousarray(fe.V @ R.T + t), np.ascontiguousarray(fe.n @ R.T), fe.area, fe.tnode, fe.nb, DUNAVANT7) for R, t, sg in fe.images)
    rng = np.random.default_rng(1)
    for tol in (1e-4, 1e-7):
        SH, DH = BEMHMatrix(SINGLE, geo, fe.images, tol=tol, leaf=32), BEMHMatrix(DOUBLE, geo, fe.images, tol=tol, leaf=32)
        x, y = rng.standard_normal(fe.nt), rng.standard_normal(fe.nb)
        assert np.linalg.norm(SH @ x - fe.S @ x) < 3 * tol * np.linalg.norm(fe.S @ x)
        assert np.linalg.norm(DH @ y - Dn @ y) < 3 * tol * np.linalg.norm(Dn @ y)
    I = rng.choice(fe.nt, 40, replace=False)
    np.testing.assert_allclose(SH.block(I, np.arange(fe.nt)), fe.S[I], rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(DH.block(I, np.arange(fe.nb)), Dn[I], rtol=1e-12, atol=1e-14 * np.abs(Dn).max())
    fh = Iron3D(*make(), STEEL, images=images, bem="hmat")
    ce = (fe.Bpsi + Dn).sum(axis=1)  # P's rows sum to one
    assert np.abs(fh._ce - ce).max() < 1e-6


def yoke(h):
    """The yoke of ``docs/dev/profile_3d/time_iron.py``: 300 x 230 x 240 mm with a through hole of 96 x 170 mm."""
    edges = lambda a, b: np.linspace(a, b, max(2, round((b - a) / h)) + 1)
    xe = np.unique(np.concatenate([edges(-0.15, -0.048), edges(-0.048, 0.048), edges(0.048, 0.15)]))
    ye = np.unique(np.concatenate([edges(-0.115, -0.085), edges(-0.085, 0.085), edges(0.085, 0.115)]))
    return box_tets(xe, ye, edges(-0.12, 0.12), keep=lambda c: ~((np.abs(c[:, 0]) < 0.048) & (np.abs(c[:, 1]) < 0.085)))


def test_the_double_layer_of_a_body_with_flat_faces():
    """On flat faces the double layer vanishes between coplanar triangles, on whole sub-blocks, and ACA with partial
    pivoting met its stopping test with rows it had never visited still wrong: the yoke's double layer came out
    1.7e-3 wrong at leaf 32 (3.5e-4 at 64) at a tolerance of 1e-6, the same at any tolerance, while every test on a
    sphere or a small brick passed. A sample of unused rows is now checked in full before a block is accepted:
    1.0e-7 (measured)."""
    fe = Iron3D(*yoke(0.015), STEEL)
    geo = dict(cen=fe.cen, V=fe.V, nrm=fe.n, area=fe.area, tnode=fe.tnode, nb=fe.nb)
    Dn = _double(fe.cen, fe.V, fe.n, fe.area, fe.tnode, fe.nb, DUNAVANT7)
    y = np.random.default_rng(0).standard_normal(fe.nb)
    for leaf in (32, 64):
        DH = BEMHMatrix(DOUBLE, geo, fe.images, tol=1e-6, leaf=leaf)
        assert np.linalg.norm(DH @ y - Dn @ y) < 1e-6 * np.linalg.norm(Dn @ y)


def test_the_exact_triangle_potential_has_a_far_field_floor_the_quadrature_does_not():
    """Why the compressed single layer switches to the 7-point rule beyond ten triangle sizes: the exact formula
    loses digits to cancellation with distance (measured 3e-11 at 300 sizes, 2e-9 at 3000), while the 7-point rule
    is right to 1e-13 from 30 sizes on and agrees with the exact one to 4e-12 at ten."""
    V = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.003, 0.008, 0.0]])
    c, A = V.mean(axis=0), 0.5 * np.linalg.norm(np.cross(V[1] - V[0], V[2] - V[0]))
    d = np.array([0.3, 0.5, 0.81]) / np.linalg.norm([0.3, 0.5, 0.81])
    q7 = lambda x: sum(w * A / np.linalg.norm(x - (a * V[0] + b * V[1] + g * V[2])) for a, b, g, w in DUNAVANT7)
    rel = {k: abs(_tri_pot(*(c + k * 0.01 * d), V) / q7(c + k * 0.01 * d) - 1.0) for k in (10, 30, 3000)}
    assert rel[10] < 2e-11 and rel[30] < 1e-12
    assert rel[3000] > 1e-10  # the floor: if this ever fails, the formula was made stable and the switch can go


def _lin_sphere(n_shells, mur, bem):
    fe = Iron3D(*delaunay_ball(0.05, n_shells=n_shells), BHCurve.linear(mur), bem=bem)
    return fe, fe.solve(lambda Y: np.tile([0.0, 0.0, 1e5], (len(Y), 1)))


@pytest.mark.parametrize("mur", [1.05, 10.0, 1000.0])
def test_sphere_against_the_closed_form_and_the_dense_path(mur):
    """A permeable sphere in a uniform field: B inside 3 mu_r / (mu_r + 2) mu0 H0, to the same 0.3 % as the dense
    path (that is the mesh); psi equal to the dense path's to 1e-7 of itself (measured 4e-10 to 2e-8), q to 1e-5
    (measured 4e-6: q is a triangle's constant and takes the ACA error undamped). The Robin term's calibration
    finds the sphere's 1 / a (measured 0.999 of it). GMRES iterations per linear solve do not grow with the mesh
    (measured 4 at 992 and at 2236 triangles): the preconditioned spectrum lies in [1, 2) on a sphere."""
    counts = []
    for ns in (6, 9):
        _fd, sd = _lin_sphere(ns, mur, "dense")
        fh, sh = _lin_sphere(ns, mur, "hmat")
        assert sh.converged
        Bin = fh.B_iron(sh)[:, 2].mean()
        assert Bin == pytest.approx(3 * mur / (mur + 2) * MU0 * 1e5, rel=3e-3)
        assert np.abs(sh.psi - sd.psi).max() < 1e-7 * np.abs(sd.psi).max()
        assert np.abs(sh.q - sd.q).max() < 1e-5 * np.abs(sd.q).max()
        assert fh.robin[0]["gamma"] == pytest.approx(fh.robin[0]["sphere"], rel=0.01)
        assert fh.stats.get("gmres_fail", 0) == 0
        counts.append(fh.stats["gmres"] / fh.stats["linear"])
    assert max(counts) <= 8 and counts[1] <= counts[0] + 1


def test_saturating_sphere_dense_against_compressed():
    """Far into saturation (|B| above 2 T in the sphere): the inexact Newton converges to the same state, within
    two Newton iterations of the dense path's count."""
    p, t = delaunay_ball(0.05, n_shells=6)
    Hs = lambda Y: np.tile([0.0, 0.0, 3e6], (len(Y), 1))
    fd, fh = Iron3D(p, t, STEEL), Iron3D(p, t, STEEL, bem="hmat")
    sd, sh = fd.solve(Hs), fh.solve(Hs)
    assert sd.converged and sh.converged and abs(sd.it - sh.it) <= 2
    assert np.linalg.norm(fh.B_iron(sh), axis=1).max() > 2.0
    assert np.abs(sh.psi - sd.psi).max() < 1e-6 * np.abs(sd.psi).max()


CASES = {  # mesh, images, source field H (A/m per unit amplitude): with the symmetry of the images
    "brick, odd mirror in z, field along z": (lambda: box_tets(*BRICK), mirror_images("z", signs=[-1.0]), lambda Y: np.tile([0.0, 0.0, 1.0], (len(Y), 1))),
    "an eighth of a brick: odd x, even y and z": (lambda: box_tets(np.linspace(0, 0.02, 5), np.linspace(0, 0.015, 4), np.linspace(0, 0.01, 4)),
                                                    mirror_images("xyz", signs=[-1.0, 1.0, 1.0]), lambda Y: np.tile([1.0, 0.0, 0.0], (len(Y), 1))),
    "quarter ring, quadrupole": (lambda: ring_sector(4, 5), sector_images(4),
                                 lambda Y: np.column_stack([Y[:, 1] * (1 + Y[:, 2] / 0.03), Y[:, 0] * (1 + Y[:, 2] / 0.03), Y[:, 0] * Y[:, 1] / 0.03]) / 0.03),
    "quarter ring, non-matching cut faces": (lambda: ring_sector(4, 5, slide=0.15), sector_images(4),
                                             lambda Y: np.column_stack([Y[:, 1], Y[:, 0], np.zeros(len(Y))]) / 0.03),
    "a third of a ring, periodic": (lambda: ring_sector(3, 5, slide=0.1), sector_images(3, antiperiodic=False),
                                    lambda Y: np.column_stack([Y[:, 0], Y[:, 1], -2 * Y[:, 2] + 0.015]) / 0.03),
    "an eighth of a ring: a quarter with an odd mirror": (lambda: ring_sector(4, 5, z=(0.0, 0.012)), combine_images(sector_images(4), mirror_images("z", signs=[-1.0])),
                                                           lambda Y: np.column_stack([Y[:, 1] * Y[:, 2], Y[:, 0] * Y[:, 2], Y[:, 0] * Y[:, 1]]) / 0.03**2),
}  # fmt: skip


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("steel", ["linear", "saturating"])
def test_dense_against_compressed_with_images(case, steel):
    """Mirrors and sectors (with matching and with non-matching cut faces, periodic and antiperiodic, a sector
    with a mirror): the reaction field in the air and the reduced potential to 1e-5 of themselves at the default
    tolerance 1e-6 (measured below 1e-6), the potential in the iron to 1e-6; ties and held nodes as in the dense
    path; no GMRES miss."""
    make, images, Hdir = CASES[case]
    bh, H0 = (BHCurve.linear(500.0), 1e4) if steel == "linear" else (STEEL, 2.5e6)
    p, t = make()
    fd, fh = Iron3D(p, t, bh, images=images), Iron3D(p, t, bh, images=images, bem="hmat")
    assert len(fh.ties) == len(fd.ties) and np.array_equal(fh.held, fd.held)
    Hs = lambda Y: H0 * Hdir(Y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sd, sh = fd.solve(Hs), fh.solve(Hs)
    assert sd.converged and sh.converged and abs(sd.it - sh.it) <= 2
    Bd, Bh = fd.field_at(sd, X), fh.field_at(sh, X)
    assert np.abs(Bh - Bd).max() < 1e-5 * np.abs(Bd).max()
    assert np.abs(fh.potential_at(sh, X) - fd.potential_at(sd, X)).max() < 1e-5 * np.abs(fd.potential_at(sd, X)).max()
    assert np.abs(sh.psi - sd.psi).max() < 1e-6 * np.abs(sd.psi).max()


@pytest.mark.parametrize("nseg,mur", [(0, 1.05), (16, 1.0)])
def test_halbach_cylinder_compressed(nseg, mur):
    """The Halbach cylinder of ``test_em3d_iron.py`` (a magnet: mu_r 1.05 or 1, where the exterior map is as large
    as the interior one and the preconditioner's spectrum is at its widest): the bore field of the closed form
    within the same 1.2 % (the mesh and the finite length), and the dense path's to 3e-5 of the bore field
    (measured 1.2e-5 at the default tolerance 1e-6: the bore field of a magnet is the difference of the fields of
    its inner and outer surface charges, and the compression error of each reaches it amplified)."""
    ri, ro, L, Br = 0.008, 0.012, 0.12, 1.2
    p, t = annulus_tets(ri, ro, L, n_az=48, n_rad=2, z0=-L / 2, z_layers=[(0.15, 8), (0.7, 8), (0.15, 8)])
    Brem = halbach_remanence(p[t].mean(axis=1), Br, nseg=nseg)
    fd, fh = (Iron3D(p, t, BHCurve.linear(1.0), Br=Brem, mu_r_magnet=mur, bem=b) for b in ("dense", "hmat"))
    sd, sh = fd.solve(np.zeros((fd.nt, 3)), tol=1e-10), fh.solve(np.zeros((fh.nt, 3)), tol=1e-10)
    assert sh.converged
    P = np.array([[0.0, 0.0, 0.0], [0.002, 0.001, 0.0]])
    Bd, Bh = fd.field_at(sd, P), fh.field_at(sh, P)
    ideal = Br * np.log(ro / ri) * (1.0 if not nseg else np.sin(2 * np.pi / nseg) / (2 * np.pi / nseg))
    if mur == 1.0:
        assert Bh[0, 0] == pytest.approx(ideal, rel=0.012)
    assert np.abs(Bh - Bd).max() < 3e-5 * abs(Bd[0, 0])
    assert fh.stats["gmres"] / fh.stats["linear"] < 20


def test_a_gmres_miss_is_counted_and_a_useless_one_refused(monkeypatch):
    """GMRES's info is never discarded. A solution that misses the tolerance but still cuts the scaled residual
    below half is warned about, counted in ``stats["gmres_fail"]`` and taken (Newton converges with it); one that
    does not is refused with an error instead of being handed to Newton silently."""
    p, t = delaunay_ball(0.05, n_shells=5)
    Hs = lambda Y: np.tile([0.0, 0.0, 1e5], (len(Y), 1))
    real = iron_mod.fgmres_continued  # the package's GMRES since 0.122.1; scipy's before

    def partial(*a, **k):
        y, its, _, rel, n = real(*a, **k)
        return 0.7 * y, its, False, rel, n

    fe = Iron3D(p, t, BHCurve.linear(100.0), bem="hmat")
    monkeypatch.setattr(iron_mod, "fgmres_continued", partial)
    with pytest.warns(RuntimeWarning, match="GMRES missed its tolerance"):
        st = fe.solve(Hs, maxit=60)
    assert st.converged and fe.stats["gmres_fail"] >= 1
    monkeypatch.setattr(iron_mod, "fgmres_continued", lambda *a, **k: (np.zeros_like(a[2]), 1, False, 1.0, 1))
    with pytest.raises(RuntimeError, match="did not halve the residual"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fe.solve(Hs)


def test_bem_option_is_checked():
    with pytest.raises(ValueError, match="bem must be"):
        Iron3D(*delaunay_ball(0.05, n_shells=3), STEEL, bem="mlfmm")


def test_yoke_with_a_hole_dense_against_compressed():
    """The yoke at 15 mm (4264 boundary triangles) in the field of a loop through its hole, mu_r 1000: the field
    in the bore and psi equal to the dense path's to 1e-5 (they were 1e-3 and 6e-4 apart, independent of the
    tolerance, before the ACA guard of ``test_the_double_layer_of_a_body_with_flat_faces``); a few GMRES
    iterations per linear solve."""
    from rebco_ai.kernels.segments import circular_loop

    p, t = yoke(0.015)
    coil = circular_loop(0.04, center=(0.0, 0.0, 0.0), axis=1, n=180)
    Hs = lambda Y: 3e5 * coil.B(Y) / MU0
    fd, fh = Iron3D(p, t, BHCurve.linear(1000.0)), Iron3D(p, t, BHCurve.linear(1000.0), bem="hmat")
    sd, sh = fd.solve(Hs), fh.solve(Hs)
    assert sh.converged and fh.stats.get("gmres_fail", 0) == 0
    P = np.random.default_rng(0).uniform([-0.04, -0.07, -0.1], [0.04, 0.07, 0.1], (20, 3))
    Bd, Bh = fd.field_at(sd, P), fh.field_at(sh, P)
    assert np.abs(Bh - Bd).max() < 1e-5 * np.abs(Bd).max()
    assert np.abs(sh.psi - sd.psi).max() < 1e-5 * np.abs(sd.psi).max()
    assert fh.stats["gmres"] / fh.stats["linear"] <= 6


@pytest.mark.parametrize("switch", [("REBCO_AI_PARTITION_SPLIT", "both"), ("REBCO_AI_ACA_GUARD", "probe")])
def test_the_switches_of_the_measurements_give_the_same_operator(switch, monkeypatch):
    """The split order of the partition and the guard of the ACA are arguments of the one partition and the one
    ACA (``linalg.hmat.partition``, ``linalg.aca``), and an environment variable sets them for the measurement
    that decides between them: with the other split order the blocks differ and the single layer of the brick
    is the dense one to the same tolerance (measured 0.3 of it either way); so it is with the weaker guard on
    a body this small (the guard's own case is the yoke's double layer, above)."""
    make, images = GEOMETRIES["brick, odd mirror in z"]
    fe = Iron3D(*make(), STEEL, images=images)
    geo = dict(cen=fe.cen, V=fe.V, nrm=fe.n, area=fe.area, tnode=fe.tnode, nb=fe.nb)
    x = np.random.default_rng(1).standard_normal(fe.nt)
    own = BEMHMatrix(SINGLE, geo, fe.images, tol=1e-6, leaf=32)
    monkeypatch.setenv(*switch)
    other = BEMHMatrix(SINGLE, geo, fe.images, tol=1e-6, leaf=32)
    for H in (own, other):
        assert np.linalg.norm(H @ x - fe.S @ x) < 3e-6 * np.linalg.norm(fe.S @ x)
    if switch[0] == "REBCO_AI_PARTITION_SPLIT":
        assert (other.nlr, other.ndn) != (own.nlr, own.ndn)  # other blocks
