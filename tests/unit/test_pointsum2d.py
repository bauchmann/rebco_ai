"""The compiled direct sums of ``kernels.pointsum2d`` against the matrices they replace (``log2d.field_matrix``,
``potential_points``, ``ring.field_matrix_axi``, ``psi_points_axi``, the iron's ``_rep_matrices_grad`` and
``_rep_values``), entry by entry: with K the identity, every column of the result IS a column of the old matrix.

Tolerances. The closed forms are the same, but two things are not bit-identical. (1) The subtended angle is one
atan2 instead of the difference of two arctangents, which cancel far from a segment: the old entry there is good
to eps relative to its own neighbours, i.e. eps d / L relative to itself, and the new one to eps. (2) In
axisymmetry K and E come from the arithmetic-geometric mean, not from scipy's polynomials: a few ulps. The entries
are asked to agree to 1e-11 relative to themselves plus 1e-12 of the largest entry of their column, "themselves"
being the sum over the image terms of the magnitude of the field vector (of |A|): a component, or a sum of images
that cancel, is only good to eps relative to that, in the old code too.
On a source point that falls on a Gauss node (a band's midpoint at odd order) the ring field is NaN, in both: the
point is NaN in both (``test_a_point_on_a_gauss_node_is_nan_not_zero``).
"""

import numpy as np
import pytest
from scipy.special import ellipe, ellipkm1

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em2d import MU0, Model2D, Sheet
from rebco_ai.em2d.fieldmap import FieldMap
from rebco_ai.em2d.iron import Iron, axi_torus_mesh, disc_mesh
from rebco_ai.kernels import log2d, pointsum2d, ring
from rebco_ai.materials.bh import BHCurve


def entrywise(new, old, mag=None, rel=1e-11, scale=1e-12):
    """|new - old| <= rel |entry| + scale (largest entry of the column). For a field component, |entry| is the
    magnitude of the field vector of that entry (``mag``): a component can be a small difference of two terms of
    the size of the vector, and is then only good to eps relative to the vector, in the old code too."""
    new, old = np.asarray(new), np.asarray(old)
    # the ring field is NaN on a source point that falls on one of its Gauss nodes; the sum spreads it over the
    # point's row (0 x NaN), as old @ K does
    bad = np.isnan(old).any(axis=1, keepdims=True)
    assert np.all(np.isnan(new) == np.broadcast_to(bad, new.shape)), "NaN where the old matrix has none, or a value where it is NaN"
    ok = ~np.broadcast_to(bad, new.shape)
    new, old = np.where(ok, new, 0.0), np.where(ok, old, 0.0)
    mag = np.abs(old) if mag is None else np.where(ok, mag, 0.0)
    big = np.max(np.abs(mag), axis=0, keepdims=True)
    err = np.abs(new - old)
    assert np.all(err <= rel * mag + scale * big), np.max(err / (rel * mag + scale * big))


def cart_mag(px, py, F, images):
    """Per entry, the sum over the image terms of |B| and of |A|: what the rounding of a sum of images scales with."""
    images = log2d.NO_IMAGES if images is None else images
    mb = ma = 0.0
    for t in images.images_of(F):
        G = np.column_stack(t[:4])
        mb = mb + np.hypot(*log2d.field_matrix(px, py, G))
        ma = ma + np.abs(log2d.potential_points(px, py, G))
    return mb, ma


def axi_mag(pz, pr, F, images, order, graded):
    mb = mp = 0.0
    for sz, _ in ring.axi_terms(images):
        G = ring._mirror_z(F, sz)
        mb = mb + np.hypot(*ring.field_matrix_axi(pz, pr, G, order=order, graded=graded))
        mp = mp + np.abs(ring.psi_points_axi(pz, pr, G))
    return mb, mp


def segments(rng, ne, r0=0.01, r1=0.03, lmin=1e-4, lmax=2e-3):
    x0, y0 = rng.uniform(-0.02, 0.02, ne), rng.uniform(r0, r1, ne)
    th, L = rng.uniform(0, np.pi, ne), rng.uniform(lmin, lmax, ne)
    return np.column_stack([x0, y0, x0 + L * np.cos(th), y0 + L * np.sin(th)])


def points(F, rng, n):
    """Random points, the segments' end points and midpoints (on a source), and points a hair off them."""
    mid = 0.5 * (F[:, :2] + F[:, 2:])
    t = F[:, 2:] - F[:, :2]
    off = mid + 1e-7 * np.column_stack([-t[:, 1], t[:, 0]])
    P = np.vstack([np.column_stack([rng.uniform(-0.04, 0.04, n), rng.uniform(0.0, 0.05, n)]), F[:3, :2], mid[:3], off[:3], [[0.0, 0.0], [0.3, 0.2]]])
    return P[:, 0], P[:, 1]


def test_elliptic_integrals_by_the_agm_match_scipy():
    rng = np.random.default_rng(0)
    kp2 = np.concatenate([10.0 ** rng.uniform(-15, 0, 3000), rng.uniform(0.0, 0.8, 1000)])
    K, E = np.array([pointsum2d.ellip_ke(p) for p in kp2]).T
    np.testing.assert_allclose(K, ellipkm1(kp2), rtol=2e-15)
    np.testing.assert_allclose(E, ellipe(1.0 - kp2), rtol=1e-14)


@pytest.mark.parametrize("images", [None, log2d.Images.quarter_odd(), log2d.Images.sector(4, mirror=-1)], ids=["none", "quarter_odd", "sector"])
def test_cartesian_field_and_potential_entry_by_entry(images):
    rng = np.random.default_rng(1)
    F = segments(rng, 40)
    F[0] = [0.0, 0.02, 0.001, 0.02]  # two collinear neighbours: the side average on their line
    F[1] = [0.001, 0.02, 0.002, 0.02]
    px, py = points(F, rng, 150)
    bx, by, A = pointsum2d.cart_field(px, py, F, np.eye(len(F)), images=images, potential=True)
    ox, oy = log2d.field_matrix(px, py, F, images=images)
    mb, ma = cart_mag(px, py, F, images)
    entrywise(bx, ox, mb)
    entrywise(by, oy, mb)
    entrywise(A, log2d.potential_points(px, py, F, images=images), ma)
    K = rng.standard_normal((len(F), 3))  # several states at once, and one state as a vector
    gx, _, _ = pointsum2d.cart_field(px, py, F, K, images=images)
    np.testing.assert_allclose(gx, ox @ K, rtol=0, atol=1e-13 * np.abs(ox @ K).max())
    vx, _, _ = pointsum2d.cart_field(px, py, F, K[:, 1], images=images)
    np.testing.assert_allclose(vx, gx[:, 1], rtol=1e-15, atol=0)


@pytest.mark.parametrize("graded", [True, False])
@pytest.mark.parametrize("images", [None, log2d.Images.half_even_x(), log2d.Images.half_odd_x()], ids=["none", "even", "odd"])
def test_axisymmetric_field_and_psi_entry_by_entry(images, graded):
    rng = np.random.default_rng(2)
    F = segments(rng, 30, r0=0.002)
    F[0] = [0.001, 1e-4, 0.002, 1e-4]  # a band next to the axis
    px, py = points(F, rng, 120)
    if images is not None:
        px = np.abs(px)
    py = np.concatenate([py[:-6], np.zeros(6)])  # points on the axis
    for order in (8, 5):
        bz, br, psi = pointsum2d.axi_field(px, py, F, np.eye(len(F)), images=images, order=order, graded=graded, psi=True)
        oz, orr = ring.field_matrix_axi(px, py, F, order=order, images=images, graded=graded)
        mb, mp = axi_mag(px, py, F, images, order, graded)
        entrywise(bz, oz, mb)
        entrywise(br, orr, mb)
    entrywise(psi, ring.psi_points_axi(px, py, F, images=images), mp)


def test_axisymmetric_far_field_has_no_noise_floor_on_a_long_thin_solenoid():
    """Bands of 1 mm at a radius of 1 m, points up to 2 m away: where the line-current split would leave a floor
    of eps (d / a)^2 if it were not switched off (parent CLAUDE.md), the entries must still agree to 1e-11."""
    z = np.linspace(0.0, 0.2, 201)
    F = np.column_stack([z[:-1], np.full(200, 1.0), z[1:], np.full(200, 1.0)])
    pz = np.concatenate([np.linspace(-2.0, 2.0, 40), np.full(5, 0.1005)])
    pr = np.concatenate([np.full(40, 0.5), [1.0, 1.0005, 0.999, 0.0, 2.0]])
    bz, br, psi = pointsum2d.axi_field(pz, pr, F, np.eye(len(F)), psi=True)
    oz, orr = ring.field_matrix_axi(pz, pr, F)
    entrywise(bz, oz, np.hypot(oz, orr))
    entrywise(br, orr, np.hypot(oz, orr))
    entrywise(psi, ring.psi_points_axi(pz, pr, F))


def test_cartesian_iron_reaction_against_its_matrices():
    m = Model2D([Sheet((0.08, -0.01), (0.08, 0.01), Ohmic(1e-9), group=0, ne=8)], [dict(circuit=0, weight=1.0)],
                images=log2d.Images.half_odd_x(), iron=Iron(disc_mesh(0.05, nr=4, nt=32, x0=0.0, y0=0.0, R_in=0.03), BHCurve.linear(500.0), images=log2d.Images.half_odd_x()))  # fmt: skip
    fe = m.iron
    sts = [m.iron_state(m.Uinc @ np.array([I])) for I in (100.0, -250.0)]
    rng = np.random.default_rng(3)
    px, py = rng.uniform(0.0, 0.12, 200), rng.uniform(-0.08, 0.08, 200)
    bx, by, A = pointsum2d.iron_cart_field(fe, sts, px, py, potential=True)
    (Gqx, Gqy), (GAx, GAy) = fe._rep_matrices_grad(px, py)
    Rq, RA = fe._rep_values(px, py)
    for k, st in enumerate(sts):
        Ag = st["A"][fe.gnodes]
        for new, old in ((bx[:, k], Gqx @ st["q"] + GAx @ Ag), (by[:, k], Gqy @ st["q"] + GAy @ Ag), (A[:, k], Rq @ st["q"] + RA @ Ag)):
            np.testing.assert_allclose(new, old, rtol=0, atol=1e-12 * np.abs(old).max())


def test_field_map_equals_the_matrix_evaluation_with_iron_and_images():
    """The whole map, Cartesian with a mirror and iron, against the products of the old matrices."""
    images = log2d.Images.half_odd_x()
    m = Model2D([Sheet((0.08, -0.01), (0.08, 0.01), Ohmic(1e-9), group=0, ne=12)], [dict(circuit=0, weight=1.0)], images=images,
                iron=Iron(disc_mesh(0.05, nr=4, nt=32), BHCurve.linear(300.0), images=images))  # fmt: skip
    m.Bext = lambda t: (0.0, 0.01 * t)
    xs = [m.Uinc @ np.array([I]) for I in (100.0, 400.0)]
    fm = FieldMap(m, n_max=40)
    got = fm.evaluate_frames([(1.0, xs[0]), (2.0, xs[1])])
    ox, oy = log2d.field_matrix(fm.px, fm.py, m.E, images=images)
    oA = log2d.potential_points(fm.px, fm.py, m.E, images=images)
    (Gqx, Gqy), (GAx, GAy) = m.iron._rep_matrices_grad(fm.px[fm.air], fm.py[fm.air])
    Rq, RA = m.iron._rep_values(fm.px[fm.air], fm.py[fm.air])
    for (t, x), f in zip([(1.0, xs[0]), (2.0, xs[1])], got, strict=True):
        K = m.Dx @ x
        st = m.iron_state(x, t)
        Ag = st["A"][m.iron.gnodes]
        wx, wy, wA = MU0 * (ox @ K) + 0.0, MU0 * (oy @ K) + 0.01 * t, MU0 * (oA @ K) + m.metric.A_uniform(0.0, 0.01 * t, fm.px, fm.py)
        wx[fm.air] += Gqx @ st["q"] + GAx @ Ag
        wy[fm.air] += Gqy @ st["q"] + GAy @ Ag
        wA[fm.air] += Rq @ st["q"] + RA @ Ag
        air = (fm.tri < 0).reshape(fm.ny, fm.nx)
        for key, w in (("Bx", wx), ("By", wy), ("A", wA)):
            np.testing.assert_allclose(f[key][air], w.reshape(fm.ny, fm.nx)[air], rtol=0, atol=1e-12 * np.abs(w).max())


def test_axisymmetric_field_at_and_psi_at_equal_the_matrices():
    images = log2d.Images.half_even_x()
    m = Model2D([Sheet((0.0, 0.05), (0.02, 0.05), Ohmic(1e-12), group=0, ne=16), Sheet((0.0, 0.052), (0.02, 0.052), Ohmic(1e-12), group=0, ne=16)],
                [dict(circuit=0, weight=1.0)], metric="axi", images=images)  # fmt: skip
    x = m.Uinc @ np.array([300.0, -200.0])
    pz, pr = np.linspace(0.0, 0.1, 50), np.concatenate([np.zeros(5), np.linspace(0.01, 0.2, 45)])
    K = m.Dx @ x
    oz, orr = ring.field_matrix_axi(pz, pr, m.E, images=images)
    bz, br = m.field_at(x, pz, pr)
    np.testing.assert_allclose(bz, MU0 * (oz @ K), rtol=0, atol=1e-12 * np.abs(MU0 * (oz @ K)).max())
    np.testing.assert_allclose(br, MU0 * (orr @ K), rtol=0, atol=1e-12 * np.abs(MU0 * (oz @ K)).max())
    psi = MU0 * (ring.psi_points_axi(pz, pr, m.E, images=images) @ K)
    np.testing.assert_allclose(m.psi_at(x, pz, pr), psi, rtol=0, atol=1e-12 * np.abs(psi).max())


def test_cartesian_field_at_with_iron_images_and_applied_field():
    images = log2d.Images.half_odd_x()
    m = Model2D([Sheet((0.08, -0.01), (0.08, 0.01), Ohmic(1e-9), group=0, ne=10)], [dict(circuit=0, weight=1.0)], images=images,
                iron=Iron(disc_mesh(0.05, nr=4, nt=32), BHCurve.linear(300.0), images=images))  # fmt: skip
    m.Bext = lambda t: (0.0, 0.02 * t)
    x = m.Uinc @ np.array([500.0])
    rng = np.random.default_rng(4)
    px, py = rng.uniform(0.06, 0.12, 60), rng.uniform(-0.05, 0.05, 60)
    st = m.iron_state(x, 1.5)
    ox, oy = log2d.field_matrix(px, py, m.E, images=images)
    ix, iy = m.iron.B_points(st, px, py)
    bx, by = m.field_at(x, px, py, t=1.5, iron_state=st)
    np.testing.assert_allclose(bx, MU0 * (ox @ (m.Dx @ x)) + ix, rtol=0, atol=1e-12 * np.abs(by).max())
    np.testing.assert_allclose(by, MU0 * (oy @ (m.Dx @ x)) + iy + 0.03, rtol=0, atol=1e-12 * np.abs(by).max())
    m.aext = lambda t, u, v: 0.05 * t * v  # A_z = B_x y: a uniform B_x
    bx2, by2 = m.field_at(x, px, py, t=1.5, iron_state=st)
    np.testing.assert_allclose(bx2 - bx, 0.075, rtol=1e-6)
    np.testing.assert_allclose(by2 - by, 0.0, atol=1e-8)
    with pytest.raises(NotImplementedError):
        m.bz_axis(x, [0.0])


def test_axisymmetric_map_with_iron_against_the_matrices():
    """The map with axisymmetric iron against the matrices it was built from until 0.115.1 (the sheets': to
    rounding; the iron's: ``Iron._rep_matrices_grad``, from which the compiled sum is 1e-11 of the largest
    field here, asserted at 1e-8, the matrices' own differenced remainder moving by 9e-10 with its step)."""
    m = Model2D([Sheet((-0.02, 0.05), (0.02, 0.05), Ohmic(1e-12), group=0, ne=16)], [dict(circuit=0, weight=1.0)], metric="axi",
                iron=Iron(axi_torus_mesh(0.07, 0.09, -0.03, 0.03, nr=3, nz=8), BHCurve.linear(200.0), metric="axi"))  # fmt: skip
    x = m.Uinc @ np.array([500.0])
    fm = FieldMap(m, n_max=24)
    f = fm.evaluate(x)
    st = m.iron_state(x)
    K = m.Dx @ x
    oz, _ = m.metric.B(fm.px, fm.py, m.E, m.images)
    wz = MU0 * (oz @ K)
    (Gqx, _), (GAx, _) = m.iron._rep_matrices_grad(fm.px[fm.air], fm.py[fm.air])
    wz[fm.air] += Gqx @ st["q"] + GAx @ st["A"][m.iron.gnodes]
    air = (fm.tri < 0).reshape(fm.ny, fm.nx)
    np.testing.assert_allclose(f["Bx"][air], wz.reshape(fm.ny, fm.nx)[air], rtol=0, atol=1e-8 * np.abs(wz).max())


def test_a_point_on_a_gauss_node_is_nan_not_zero():
    """The midpoint of a band is a node of the 5-point rule: the field there is NaN, as ``ring.field_matrix_axi @ K``
    gives it, and the other points are untouched. Under numba's default error model the division by zero raised
    inside the prange, the exception was lost, and the point came back as 0: a plausible, wrong number."""
    F = np.array([[0.001, 1e-4, 0.002, 1e-4], [0.0, 0.01, 0.001, 0.011], [0.003, 0.02, 0.004, 0.02]])
    K = np.array([1.0, -2.0, 0.5])
    pz, pr = np.array([0.0015, 0.004]), np.array([1e-4, 0.01])
    bz, _, _ = pointsum2d.axi_field(pz, pr, F, K, order=5)
    oz, _ = ring.field_matrix_axi(pz, pr, F, order=5)
    assert np.isnan(bz[0]) and np.isnan((oz @ K)[0])
    np.testing.assert_allclose(bz[1], (oz @ K)[1], rtol=1e-12)


def test_axisymmetric_iron_reaction_at_points_compiled_against_the_matrices():
    """``iron_axi_field`` (0.98.0) against ``Iron.B_points``, which forms the points x edges matrices with
    ``ring.seg_field_axi`` and ``ring.dl_linear_axi``: a coil inside a barrel with two end plates (nonlinear
    steel), points on the axis, in the bore, close to the iron (a twentieth of an edge from a plate) and outside
    the yoke. Asked: 1e-7 of the largest reaction field (measured 6e-10, which is the OLD routine's own: its
    differenced remainder moves by 9e-10 with its step, and at its better steps it is within 1e-10 of the
    compiled sum on 2000 far pairs; the near pairs are the same routine in both). And the whole of
    ``Model2D.field_at`` on that model equals sheets plus this."""
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.em2d.iron import Iron, IronMesh, axi_torus_mesh
    from rebco_ai.kernels.pointsum2d import iron_axi_field
    from rebco_ai.materials.bh import BHCurve

    mesh = IronMesh.merge([axi_torus_mesh(0.40, 0.46, -0.3, 0.3, nr=3, nz=20), axi_torus_mesh(0.05, 0.46, 0.31, 0.37, nr=14, nz=3),
                           axi_torus_mesh(0.05, 0.46, -0.37, -0.31, nr=14, nz=3)])  # fmt: skip
    B = np.array([0.0, 0.5, 1.0, 1.5, 1.8, 2.0, 2.2])
    H = np.array([0.0, 80.0, 250.0, 1500.0, 9000.0, 3.0e4, 1.6e5])
    sheets = [Sheet((-0.26, 0.25 + 0.002 * k), (0.26, 0.25 + 0.002 * k), None, group=0, ne=40) for k in range(4)]
    m = Model2D(sheets, [dict(circuit=0, weight=1.0)], metric="axi", iron=Iron(mesh, BHCurve(B, H), metric="axi"), source_only=True)
    x = m.uniform_state([8e5])
    st = m.iron_state(x)
    rng = np.random.default_rng(4)
    z = np.concatenate([np.linspace(-0.3, 0.3, 7), rng.uniform(-0.29, 0.29, 60), np.full(4, 0.3085), rng.uniform(-0.6, 0.6, 20)])
    r = np.concatenate([np.zeros(7), rng.uniform(0.01, 0.38, 60), np.linspace(0.1, 0.4, 4), np.full(20, 0.6)])
    ref = m.iron.B_points(st, z, r)
    new = iron_axi_field(m.iron, st, z, r)
    scale = max(np.abs(ref[0]).max(), np.abs(ref[1]).max())
    assert scale > 0.01  # tesla: the yoke matters
    assert np.abs(new[0] - ref[0]).max() < 1e-7 * scale and np.abs(new[1] - ref[1]).max() < 1e-7 * scale
    bz, br = m.field_at(x, z, r, iron_state=st)
    bs = Model2D(sheets, [dict(circuit=0, weight=1.0)], metric="axi", source_only=True).field_at(x, z, r)
    assert np.abs(bz - bs[0] - new[0]).max() < 1e-12 * np.abs(bz).max() and np.abs(br - bs[1] - new[1]).max() < 1e-12 * np.abs(bz).max()
    assert len(iron_axi_field(m.iron, st, np.zeros(0), np.zeros(0))[0]) == 0


def test_axisymmetric_iron_reaction_potential_compiled_against_the_matrices():
    """``iron_axi_psi`` (0.115.1) against ``Iron.A_points`` on the case of the test above: points on the axis,
    in the bore, a twentieth of an edge from a plate and outside the yoke. Asked: 1e-7 of the largest reaction
    potential. And ``Model2D.psi_at`` is the sheets' potential plus this."""
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.em2d.iron import Iron, IronMesh, axi_torus_mesh
    from rebco_ai.kernels.pointsum2d import iron_axi_psi
    from rebco_ai.materials.bh import BHCurve

    mesh = IronMesh.merge([axi_torus_mesh(0.40, 0.46, -0.3, 0.3, nr=3, nz=20), axi_torus_mesh(0.05, 0.46, 0.31, 0.37, nr=14, nz=3),
                           axi_torus_mesh(0.05, 0.46, -0.37, -0.31, nr=14, nz=3)])  # fmt: skip
    B = np.array([0.0, 0.5, 1.0, 1.5, 1.8, 2.0, 2.2])
    H = np.array([0.0, 80.0, 250.0, 1500.0, 9000.0, 3.0e4, 1.6e5])
    sheets = [Sheet((-0.26, 0.25 + 0.002 * k), (0.26, 0.25 + 0.002 * k), None, group=0, ne=40) for k in range(4)]
    m = Model2D(sheets, [dict(circuit=0, weight=1.0)], metric="axi", iron=Iron(mesh, BHCurve(B, H), metric="axi"), source_only=True)
    x = m.uniform_state([8e5])
    st = m.iron_state(x)
    rng = np.random.default_rng(4)
    z = np.concatenate([np.linspace(-0.3, 0.3, 7), rng.uniform(-0.29, 0.29, 60), np.full(4, 0.3085), rng.uniform(-0.6, 0.6, 20)])
    r = np.concatenate([np.zeros(7), rng.uniform(0.01, 0.38, 60), np.linspace(0.1, 0.4, 4), np.full(20, 0.6)])
    ref, new = m.iron.A_points(st, z, r), iron_axi_psi(m.iron, st, z, r)
    assert np.abs(ref).max() > 1e-3 and np.abs(new - ref).max() < 1e-7 * np.abs(ref).max()
    assert np.all(new[:7] == 0.0)  # psi = r A_theta on the axis
    bare = Model2D(sheets, [dict(circuit=0, weight=1.0)], metric="axi", source_only=True).psi_at(x, z, r)
    assert np.abs(m.psi_at(x, z, r, iron_state=st) - bare - new).max() < 1e-12 * np.abs(ref).max()
    assert len(iron_axi_psi(m.iron, st, np.zeros(0), np.zeros(0))) == 0
