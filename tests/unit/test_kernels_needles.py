"""The extruded rule for pairs of long, thin triangles (``kernels.needles``), re-implemented from the description of
the htsbem code's needle elements, against that description's reference values and verification protocol:

  * six categories of pairs on a structured strip (a common long edge, a common short edge, a common vertex, side
    by side, stacked at half a width, end to end) at aspect ratios 10, 100, 1000: an independent adaptive
    quadrature of the exact inner potential (tolerance 1e-13), to 1e-10; at 10 000 the rule's own values;
  * the value does not depend on the order of the vertices or of the pair;
  * and what the general rules of ``tri3d`` make of the same pairs, which is why the rule is needed.
"""

import itertools

import numpy as np
import pytest

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em3d import Model3D, operators, rect_mesh
from rebco_ai.em3d.mesh import graded_nodes
from rebco_ai.kernels import needles, tri3d
from rebco_ai.materials.critical_current import KcConst

# aspect: {category: value}; lengths in metres, L = 1 (the note's section 9; at 10 000 its rule's values)
REFERENCE = {
    10: dict(A=1.168900581272144e-02, B=5.619807852016073e-03, C=2.917865444768222e-03, D=8.357164293757428e-03, E=1.535437231826249e-02, F=1.287424003404019e-03),
    100: dict(A=1.932845699422212e-04, B=5.876107747439936e-05, C=2.953746942715595e-05, D=2.209643585964075e-04, E=3.018194281168086e-04, F=1.287645629621583e-05),
    1000: dict(A=2.700301934108098e-06, B=5.905307679091143e-07, C=2.954306932029067e-07, D=3.726932416487202e-06, E=4.547656324944058e-06, F=1.287647847991740e-07),
    10000: dict(A=3.467829199156990e-08, B=5.908295898538923e-09, C=2.954314441817522e-09, D=5.260191849901528e-08, E=6.082146713663933e-08, F=1.287647870175519e-09),
}  # fmt: skip


def cases(ar, L=1.0):
    """The six pair categories of a structured strip of elements L x L / ar."""
    h = L / ar
    v0, v1, v2, v3 = np.array([0.0, 0, 0]), np.array([L, 0, 0]), np.array([L, h, 0]), np.array([0.0, h, 0])
    ex, ey, ez = np.array([L, 0, 0]), np.array([0, h, 0]), np.array([0, 0, 0.5 * h])
    quad = lambda *v: np.array(v)
    return {"A": (quad(v0, v1, v2), quad(v0, v2, v3)), "B": (quad(v0, v1, v2), quad(v1, v1 + ex, v2)), "C": (quad(v0, v1, v2), quad(v2, v2 + ex, v2 + ex + ey)),
            "D": (quad(v0, v1, v2), quad(v3 + ey, v2 + ey, v2 + 2 * ey)), "E": (quad(v0, v1, v2), quad(v0 + ez, v1 + ez, v2 + ez)),
            "F": (quad(v0, v1, v2), quad(v0 + 2 * ex, v1 + 2 * ex, v2 + 2 * ex))}  # fmt: skip


@pytest.mark.parametrize("ar", list(REFERENCE))
def test_six_categories_against_the_reference_values(ar):
    """Measured: 5.2e-12 at most (side by side at aspect 1000: the separated rule aims at 1e-12 per panel); the rule's
    own published values to 1e-15."""
    for cat, (t1, t2) in cases(ar).items():
        assert needles.needle_pair(t1, t2) == pytest.approx(REFERENCE[ar][cat], rel=1e-10), cat


def test_value_does_not_depend_on_the_order():
    """All vertex orders of both triangles and both orders of the pair, at aspect 100: 2.8e-12 measured (the choice
    of the parallel edges carries a margin on every comparison, so that it follows the geometry, not the storage)."""
    for cat, (t1, t2) in cases(100).items():
        vals = [needles.needle_pair(a[list(p)], b[list(q)]) for a, b in ((t1, t2), (t2, t1)) for p in itertools.permutations(range(3)) for q in itertools.permutations(range(3))]
        assert (max(vals) - min(vals)) / abs(vals[0]) < 1e-10, cat
    skew = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.3, 0.7, 0]]), np.array([[2.0, 0.1, 0.3], [2.5, 1.0, 0.1], [3.0, 0.2, 1.0]])
    assert np.isnan(needles.needle_pair(*skew))  # no parallel edges: not this rule's pair


def test_what_the_general_rules_make_of_the_same_pairs():
    """Why the rule is needed, and not for needles only. The general rules as the near field routes them (the outer
    triangle cut 4 x 4 if the centroids are closer than half a size, else the 7-point rule), against the reference:
    a common short edge -2.7 % at aspect 10 and -5.6 % at 100; side by side +0.2 % at 1000. And at aspect 3, with the
    extruded rule as the reference (the outer triangle cut 64 x 64 converges to it: 3e-6), still -0.9 %."""
    def routed(t1, t2):
        P, T, I, J = np.vstack([t1, t2]), np.array([[0, 1, 2], [3, 4, 5]]), np.array([0]), np.array([1])
        d = np.linalg.norm(t1.mean(axis=0) - t2.mean(axis=0))
        diam = min(max(np.linalg.norm(t[(k + 1) % 3] - t[k]) for k in range(3)) for t in (t1, t2))
        return (tri3d.pair_integrals_subdivided(P, T, I, J, 4) if d < 0.5 * diam else tri3d.pair_integrals(P, T, I, J))[0]

    err = {(ar, cat): routed(*cases(ar)[cat]) / REFERENCE[ar][cat] - 1.0 for ar in (10, 100, 1000) for cat in "ABCDEF"}
    assert err[10, "B"] == pytest.approx(-0.027, abs=0.002) and err[100, "B"] == pytest.approx(-0.056, abs=0.003)
    assert err[1000, "D"] == pytest.approx(2.1e-3, abs=3e-4) and err[1000, "E"] == pytest.approx(2.0e-3, abs=3e-4)
    assert abs(err[1000, "F"]) < 1e-5  # end to end, one element apart: smooth, the 7-point rule is enough
    t1, t2 = cases(3)["B"]
    rule = needles.needle_pair(t1, t2)
    assert routed(t1, t2) / rule - 1.0 == pytest.approx(-0.0092, abs=0.001)
    P, T = np.vstack([t1, t2]), np.array([[0, 1, 2], [3, 4, 5]])
    assert tri3d.pair_integrals_subdivided(P, T, np.array([0]), np.array([1]), 64)[0] == pytest.approx(rule, rel=1e-5)
    assert np.allclose(needles.aspect(P, T), 3.0 * (1.0 + 1.0 / 9.0))  # l_max^2 / (2 A): the hypotenuse is the longest edge


def test_near_field_with_the_extruded_rule():
    """``NearField(extruded=True)`` (``Model3D(pair_rule="extruded")``): on a mesh of elements 1 x 20 mm every near
    pair has a needle and parallel edges, and is the rule's value; the matrix stays symmetric (to 1e-11, the order
    independence) and differs from the classic one where that is wrong. On an ordinary mesh only the pairs that
    share a vertex are replaced."""
    mesh = rect_mesh(np.linspace(-2e-3, 2e-3, 5), np.linspace(0.0, 0.2, 11))
    assert needles.aspect(mesh.p, mesh.t).min() > 19.0
    cl = operators.NearField(mesh).rows(0, mesh.Ne)[0]
    nf = operators.NearField(mesh, extruded=True)
    I, J, ex, _, _ = nf.rows(0, mesh.Ne)[0]
    assert nf.n_extruded == len(I) and np.array_equal(I, cl[0])
    k = np.arange(0, len(I), 97)
    np.testing.assert_allclose(ex[k], [needles.needle_pair(mesh.p[mesh.t[i]], mesh.p[mesh.t[j]]) for i, j in zip(I[k], J[k], strict=True)], rtol=1e-12)
    P = np.zeros((mesh.Ne, mesh.Ne))
    P[I, J] = ex
    assert np.abs(P - P.T).max() < 1e-10 * np.abs(P).max()
    assert 1e-3 < np.abs(ex / cl[2] - 1.0).max() < 0.1
    iso = rect_mesh(np.linspace(0.0, 4e-3, 5), np.linspace(0.0, 6e-3, 7))
    nfi = operators.NearField(iso, extruded=True)
    Ii, Ji, _, _, _ = nfi.rows(0, iso.Ne)[0]
    touch = needles.touching_pairs(iso.p, iso.t, Ii, Ji)
    assert nfi.n_extruded == int(touch.sum()) and 0 < touch.sum() < len(Ii)
    with pytest.raises(ValueError, match="pair_rule"):
        Model3D(iso, PowerLaw(KcConst(1e4), n=25.0), pair_rule="other")


def test_long_tape_on_needles_against_the_isotropic_mesh():
    """A tape of 4 x 48 mm in a field ramp: rows of 0.5 mm at the ends growing by 1.6 to elements of aspect 17 in the
    middle (256 triangles) against 0.5 mm everywhere (1536). The loss on the needles is 0.26 % off with the classic
    pair rule and 0.04 % with the extruded one."""
    xe = np.linspace(-2e-3, 2e-3, 9)
    law = lambda: PowerLaw(KcConst(2e4), n=25.0)
    field = lambda t: np.array([0.0, 0.0, 0.03 * min(t, 1.0)])
    run = lambda ye, rule: Model3D(rect_mesh(xe, ye), law(), pair_rule=rule).run(field, 1.0, dt_max=0.05, record=[1.0])[-1]["Qtr"]
    ye = graded_nodes(0.048, 0.5e-3, 1.6)
    assert (len(ye) - 1) % 2 == 0 and np.allclose(ye, 0.048 - ye[::-1]) and np.diff(ye).min() == pytest.approx(0.5e-3)
    ref = run(np.linspace(0.0, 0.048, 97), "extruded")
    assert run(ye, "extruded") == pytest.approx(ref, rel=1.5e-3)
    assert abs(run(ye, "classic") / ref - 1.0) > 1.5e-3


def test_identical_needles_one_above_the_other():
    """Two tapes 0.1 to 1 mm apart with the same mesh: a needle and its copy in the next tape. There the closest
    approach and a cusp of the slices coincide to rounding, the graded panels between the two split points have no
    width, and until 0.50.1 the order of such a panel divided by zero. Reference: the general rule with the outer
    triangle cut 128 x 128 (it converges to the extruded value: 6e-4, 1e-5, 2e-8, 2e-10 at 4, 16, 64, 128)."""
    t1 = np.array([[-0.002, 0.3275671, 0.0], [-0.0015, 0.3275671, 0.0], [-0.002, 0.34904194, 0.0]])
    area = np.full(2, 0.5 * np.linalg.norm(np.cross(t1[1] - t1[0], t1[2] - t1[0])))
    for dz, coarse in ((1e-4, 1.01e-2), (3e-4, 1.01e-2), (1e-3, 5.3e-3)):
        t2 = t1 + np.array([0.0, 0.0, dz])
        P, T = np.vstack([t1, t2]), np.array([[0, 1, 2], [3, 4, 5]])
        v = needles.needle_pair(t1, t2)
        ref = tri3d.pair_integrals_subdivided(P, T, np.array([0]), np.array([1]), 128, area)[0]
        assert v == pytest.approx(ref, rel=2e-9)
        # what the fix replaces on such pairs: the general rule is 0.5 to 1 % high
        assert tri3d.pair_integrals(P, T, np.array([0]), np.array([1]), area)[0] / v - 1.0 == pytest.approx(coarse, rel=0.05)


def test_stack_of_needle_tapes_by_row_ranges_and_compressed():
    """A stack of three tapes 0.3 mm apart on needles. The near field by ranges of rows (as the compressed operator
    builds it) must be the near field of all rows at once: until 0.50.1 it was not. A pair of stacked needles
    raised a division by zero inside the parallel loop, numba ended that thread's share of the loop without a
    word, and the rest of the output was whatever the memory held (the compressed inductance was wrong by a
    factor of 1e7, and every run on such a stack collapsed). Then the compressed operator against the dense one."""
    from rebco_ai.em3d.mesh import join_meshes

    w = 4e-3
    ye = graded_nodes(0.192, w / 4, 1.6)
    mesh = join_meshes([rect_mesh(np.linspace(-w / 2, w / 2, 5), ye, transform=lambda p, k=k: p + np.array([0.0, 0.0, 0.3e-3 * k])) for k in range(3)])
    whole = operators.near_field(mesh, None, 4.0, extruded=True)[0]
    assert np.all(np.isfinite(whole[2])) and np.all(whole[2] > 0.0)
    nf = operators.NearField(mesh, None, 4.0, extruded=True)
    parts = [nf.rows(a, min(mesh.Ne, a + 50))[0] for a in range(0, mesh.Ne, 50)]
    assert np.array_equal(np.concatenate([p[0] for p in parts]), whole[0])
    assert np.concatenate([p[2] for p in parts]) == pytest.approx(whole[2], rel=1e-10)
    # every pair of the near field took the extruded rule, and none is far from the general rule's value
    classic = operators.near_field(mesh, None, 4.0, extruded=False)[0]
    assert np.abs(whole[2] / classic[2] - 1.0).max() < 0.1
    law = PowerLaw(KcConst(2e4), n=25.0)
    dense = Model3D(mesh, law, pair_rule="extruded")
    comp = Model3D(mesh, law, pair_rule="extruded", compress=dict(tol=1e-9))
    x = np.random.default_rng(0).normal(size=dense.N)
    assert np.linalg.norm(comp.Mv(x) - dense.M @ x) < 1e-7 * np.linalg.norm(dense.M @ x)
    assert np.linalg.eigvalsh(dense.M).min() > 0.0


def test_points_that_stand_for_a_needle_in_the_far_field():
    """``needles.sub_points``: an ordinary triangle is its centroid; a needle is q points on its median with weights
    that sum to one and put the area where a split rectangle has it (linearly along the length). Two needles of
    0.5 x 100 mm, 40 to 105 mm apart: the centroid's point value is 3 to 15 % off the exact integral, eight points
    a few parts in a million (what is left is the width, which the points on the median ignore)."""
    t1 = np.array([[0.0, 0.0, 0.0], [0.5e-3, 0.0, 0.0], [0.0, 0.1, 0.0]])
    area = 0.5 * 0.5e-3 * 0.1
    for off, point in (([0.0, 0.14, 0.0], 6.4e-2), ([0.0, 0.0, 0.05], 0.15), ([0.03, 0.2, 0.01], 2.7e-2)):
        P, T = np.vstack([t1, t1 + np.array(off)]), np.array([[0, 1, 2], [3, 4, 5]])
        exact = needles.needle_pair(P[:3], P[3:])
        ptr, Y, W, A0, A1 = needles.sub_points(P, T, 8)
        assert ptr.tolist() == [0, 8, 16] and np.allclose([W[:8].sum(), W[8:].sum()], 1.0)
        assert np.allclose(A0[0], [0.25e-3, 0.0, 0.0]) and np.allclose(A1[0], [0.0, 0.1, 0.0])  # from the short edge's midpoint to the apex
        assert np.allclose(W[:8] @ Y[:8], P[:3].mean(axis=0), atol=1e-12)  # the weighted points have the triangle's centroid
        assert abs(area * area * needles.sub_kernel(ptr, Y, W, [0], [1])[0] / exact - 1.0) < 5e-6
        assert abs(area * area / np.linalg.norm(off) / exact - 1.0) == pytest.approx(point, rel=0.05)
    # an ordinary triangle keeps its centroid
    P = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ptr, Y, W, A0, A1 = needles.sub_points(P, np.array([[0, 1, 2]]), 8)
    assert ptr.tolist() == [0, 1] and np.allclose(Y[0], [1 / 3, 1 / 3, 0.0]) and W[0] == 1.0 and np.allclose(A0, A1)
    # the distance of two segments (either may be a point)
    P0, P1 = np.array([[0.0, 0, 0], [0.0, 0, 0], [0.0, 0, 0], [0.0, 0, 0]]), np.array([[1.0, 0, 0], [1.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0]])
    Q0, Q1 = np.array([[0.5, 2.0, 0], [2.0, 1.0, 0], [0.2, 0.0, 3.0], [3.0, 4.0, 0]]), np.array([[0.5, 5.0, 0], [3.0, 1.0, 0], [0.8, 0.0, 3.0], [3.0, 4.0, 0]])
    assert needles.segment_distance(P0, P1, Q0, Q1) == pytest.approx([2.0, np.sqrt(2.0), 3.0, 5.0], rel=1e-12)


def test_far_field_that_knows_the_needle():
    """``compress=dict(needle_far=q)``: the far field takes a needle as q points along its length, so only the
    needles that overlap are near (``docs/dev/NEEDLE_FAR_FIELD.md``). On a stack of four tapes on needles, against
    the matrix with EVERY pair integrated exactly: the operator to 5e-6 (the point far field: 3e-7 with three
    times the near pairs), the loss of a field ramp to 5e-6."""
    from rebco_ai.em3d.mesh import join_meshes

    w = 4e-3
    ye = graded_nodes(0.384, w / 4, 1.6)
    mesh = join_meshes([rect_mesh(np.linspace(-w / 2, w / 2, 5), ye, transform=lambda p, k=k: p + np.array([0.0, 0.0, 0.3e-3 * k])) for k in range(4)])
    law = PowerLaw(KcConst(2e4), n=25.0)
    field = lambda t: np.array([0.0, 0.0, 0.05 * min(t, 1.0)])
    exact = Model3D(mesh, law, pair_rule="extruded", near_factor=1e4)
    x = np.random.default_rng(0).normal(size=exact.N)
    Mx = exact.M @ x
    point = Model3D(mesh, law, pair_rule="extruded", compress=dict(tol=1e-8))
    needle = Model3D(mesh, law, pair_rule="extruded", compress=dict(tol=1e-8, needle_far=8))
    assert np.linalg.norm(point.Mv(x) - Mx) < 2e-6 * np.linalg.norm(Mx)
    assert np.linalg.norm(needle.Mv(x) - Mx) < 5e-6 * np.linalg.norm(Mx)
    # against the default far field, which since D42 is six points per triangle and exact within 2 edges (it was one
    # point and 4 edges, with three times the needle far field's pairs): 0.54 of its pairs now
    assert needle.cop.n_near < 0.6 * point.cop.n_near and needle.cop.megabytes() < 0.8 * point.cop.megabytes()
    re, rn = (m.run(field, 1.0, dt_max=0.1, record=[1.0])[-1] for m in (exact, needle))
    assert rn["Qtr"] == pytest.approx(re["Qtr"], rel=5e-6) and needle.stats["gmres_failures"] == 0  # measured 1.2e-6
    assert np.abs(needle.Mn - needle.Mn.T).max() < 1e-12 * np.abs(needle.Mn).max()


def test_preconditioner_pairs_beyond_the_needle_near_field():
    """With the needle far field a pair is near by the needles' WIDTH, and the preconditioner, which held the near
    pairs only, lost the needles of the other tapes of the same row: metres long, a millimetre apart, and what a
    row's current distribution is decided by. ``NearField.beyond`` gives it the pairs within its reach (pc_store
    lengths) that are not near, with the far field's value. Here: the two sets together are exactly the pairs
    within the reach, once each; a far value is the exact integral to 2e-3 at worst (it is what the operator holds
    for the pair); and the preconditioner has the pattern of the point far field's, with which GMRES takes as many
    iterations (358 against 366 on six tapes of 3 m; on 24 tapes of 14 m: see docs/dev/PERFORMANCE.md)."""
    from rebco_ai.em3d.mesh import join_meshes

    w = 4e-3
    ye = graded_nodes(1.0, w / 4, 1.6)
    mesh = join_meshes([rect_mesh(np.linspace(-w / 2, w / 2, 5), ye, transform=lambda p, k=k: p + np.array([0.0, 0.0, 0.3e-3 * k])) for k in range(3)])
    nf = operators.NearField(mesh, None, extruded=True, needle_far=8)
    Ne, c, diam = mesh.Ne, mesh.cent, mesh.diam
    reach = 2.0
    (I, J, _ex, _pt, d), (Ib, Jb, vb, db) = nf.rows(0, Ne)[0], nf.beyond(0, Ne, reach)[0]
    k = d < reach * np.maximum(diam[I], diam[J])
    got = np.concatenate([I[k] * Ne + J[k], Ib * Ne + Jb])
    D = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
    want = np.nonzero((D < reach * np.maximum(diam[:, None], diam[None, :])) & ~np.eye(Ne, dtype=bool))
    assert len(Ib) > 0.3 * len(got) and len(np.unique(got)) == len(got)  # measured: half of them are beyond the near field
    assert np.array_equal(np.sort(got), np.sort(want[0] * Ne + want[1]))
    np.testing.assert_allclose(db, D[Ib, Jb], rtol=1e-12)
    P = operators.laplace_dense(mesh, operators.Images(None), near_factor=1e4, extruded=True)  # every pair by the exact rule
    Pc = P[next(iter(P))] if isinstance(P, dict) else P
    dev = np.abs(vb / Pc[Ib, Jb] - 1.0)
    assert dev.max() < 5e-3 and np.median(dev) < 1e-4  # measured 1.8e-3 at worst, 2e-5 in the median
    law = PowerLaw(KcConst(2e4), n=25.0)
    point = Model3D(mesh, law, pair_rule="extruded", compress=dict(tol=1e-8))
    needle = Model3D(mesh, law, pair_rule="extruded", compress=dict(tol=1e-8, needle_far=8, pc_factor=reach))
    assert needle.cop.n_near < 0.5 * point.cop.n_near and point.pc_factor == reach
    assert sum(len(p[0]) for p in needle.cop.pairs) == sum(len(p[0]) for p in point.cop.pairs) == len(got)
    assert (needle.Mn != 0).nnz == (point.Mn != 0).nnz
    field = lambda t: np.array([0.0, 0.0, 0.05 * min(t, 1.0)])
    rp, rn = (m.run(field, 1.0, dt_max=0.1, record=[1.0])[-1] for m in (point, needle))
    assert rn["Qtr"] == pytest.approx(rp["Qtr"], rel=5e-6) and needle.stats["gmres_failures"] == 0
    assert needle.stats["gmres"] < 1.15 * point.stats["gmres"]
    # the default reach with the needle far field is one length: a fraction of the pairs, about as many iterations
    lean = Model3D(mesh, law, pair_rule="extruded", compress=dict(tol=1e-8, needle_far=8))
    assert lean.pc_factor == 1.0 and sum(len(p[0]) for p in lean.cop.pairs) < 0.5 * len(got)
    rl = lean.run(field, 1.0, dt_max=0.1, record=[1.0])[-1]
    assert rl["Qtr"] == pytest.approx(rp["Qtr"], rel=5e-6) and lean.stats["gmres_failures"] == 0
    assert lean.stats["gmres"] < 1.3 * point.stats["gmres"]


def test_translated_pairs_are_computed_once_and_only_copied_where_they_are_translates():
    """``needle_pairs`` computes one pair of every set of translates and copies its value. On three tapes of
    needles, 24 rows of 12 mm: the same values as with every pair computed (to rounding: a translate's coordinates
    differ in the last bits), from four tenths of these randomly chosen pairs. A mesh with one node moved by 1e-10 of a width has pairs
    with the same key that are NOT translates (the key rounds to 2^-30 of a width): they are found and computed
    themselves, and the values are again those of every pair computed.
    The recognition works on the mesh itself, in compiled loops (0.55.2): as array expressions on the pairs'
    vertex coordinates it held a kilobyte per pair and was the memory peak of the set-up."""
    from rebco_ai.em3d.mesh import join_meshes

    w = 4e-3
    mesh = join_meshes([rect_mesh(np.linspace(-w / 2, w / 2, 5), np.linspace(0.0, 0.288, 25), transform=lambda p, k=k: p + np.array([0.0, 0.0, 0.3e-3 * k])) for k in range(3)])
    P, T = mesh.p.copy(), mesh.t
    rng = np.random.default_rng(3)
    I, J = rng.integers(0, mesh.Ne, 20000), rng.integers(0, mesh.Ne, 20000)
    keep = I != J
    I, J = I[keep], J[keep]
    for moved in (False, True):
        if moved:
            P[T[100, 0], 0] += 1e-10 * (w / 4)  # below the key's resolution (9e-10 of a width), above the tolerance of a copy (1e-12)
        full = needles.needle_pairs(P, T, I, J, dedup=False)
        fast = needles.needle_pairs(P, T, I, J)
        ok = np.isfinite(full)
        assert ok.sum() > 0.9 * len(I) and np.array_equal(ok, np.isfinite(fast))
        np.testing.assert_allclose(fast[ok], full[ok], rtol=1e-10)  # measured 3e-12: a translate's coordinates differ in the last bits
        h = needles._pair_keys(np.ascontiguousarray(P), np.ascontiguousarray(T, np.int64), I, J, 1.0 / (2.0**-30 * (w / 4)), needles._HASH)
        _, first, inv = np.unique(h, return_index=True, return_inverse=True)
        bad = needles._not_translates(np.ascontiguousarray(P), np.ascontiguousarray(T, np.int64), I, J, first[inv], w / 4)
        assert len(first) < 0.5 * len(I)  # measured 0.41 of these random pairs (the near pairs of a set-up repeat far more often)
        assert bad.any() == moved  # only the moved node makes pairs that share a key without being translates
