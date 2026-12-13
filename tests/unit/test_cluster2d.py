"""Clustered post-processing in 2D (``kernels.cluster2d``, DECISIONS D56): the field and potential at many
points by a hierarchy of boxes over the points, against the direct sums of ``kernels.pointsum2d``."""

import numpy as np
import pytest

from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.fieldmap import FieldMap, locate
from rebco_ai.em2d.iron import Iron, IronMesh, axi_torus_mesh, disc_mesh
from rebco_ai.kernels import cluster2d as cl
from rebco_ai.kernels import log2d
from rebco_ai.kernels import pointsum2d as ps
from rebco_ai.materials.bh import BHCurve


def winding(ns, seed=0):
    """short segments round three circles about (1, 1), two columns of random densities"""
    rng = np.random.default_rng(seed)
    th, rad = rng.uniform(0, 2 * np.pi, ns), rng.choice([0.3, 0.32, 0.5], ns)
    c, t = np.column_stack([rad * np.cos(th) + 1.0, rad * np.sin(th) + 1.0]), np.column_stack([-np.sin(th), np.cos(th)])
    return np.hstack([c - 0.002 * t, c + 0.002 * t]), rng.standard_normal((ns, 2))


def grid(n, lo=0.0):
    X, Y = np.meshgrid(np.linspace(0.0, 2.0, n) + 1e-4, np.linspace(lo, 2.0, n) + 1e-4)
    return X.ravel(), Y.ravel()


def rel(got, ref):
    return max(np.abs(g - r).max() / np.abs(r).max() for g, r in zip(got, ref, strict=True))


@pytest.mark.parametrize("metric", ["cart", "axi"])
def test_sheets_against_the_direct_sum_at_the_tolerance_asked(metric):
    """400 segments (bands) round three circles, 6400 points, two columns, with a mirror image: the field and
    the potential within the tolerance of the direct sum, relative to the largest value, at 1e-4, 1e-6 and
    1e-9, and the order follows the tolerance (7, 9, 13). The near field is the
    direct sum's own, so nothing is lost next to the conductor."""
    F, K = winding(400)
    px, py = grid(80, lo=0.02)
    img = log2d.Images.half_even_x() if hasattr(log2d.Images, "half_even_x") else None
    if metric == "cart":
        ref = ps.cart_field(px, py, F, K, images=img, potential=True)
        run = lambda tol, info: cl.cart_field(px, py, F, K, images=img, potential=True, tol=tol, info=info)
    else:
        ref = ps.axi_field(px, py, F, K, images=img, psi=True)
        run = lambda tol, info: cl.axi_field(px, py, F, K, images=img, psi=True, tol=tol, info=info)
    for tol, p in ((1e-4, 7), (1e-6, 9), (1e-9, 13)):
        info = {}
        got = run(tol, info)
        assert info["order"] == p == cl.order_for(tol)
        assert rel(got, ref) < tol
        assert info["node_pairs"] + info["near_pairs"] < 0.8 * len(px) * len(F) * (2 if img is not None else 1)  # fewer kernel evaluations than the direct sum
    one = (cl.cart_field if metric == "cart" else cl.axi_field)(px, py, F, K[:, 0], images=img, tol=1e-6)
    assert one[0].shape == px.shape and np.abs(one[0] - ref[0][:, 0]).max() < 1e-6 * np.abs(ref[0]).max()


def test_few_points_and_points_on_a_line():
    """Fewer points than a leaf holds: no box is divided, every pair is the direct sum's (equal to rounding).
    Points on a line (the axis of an axisymmetric model, where ``bz_axis`` evaluates): the direction without
    extent has one node and is never divided; 5000 points on the axis within 1e-8 (2.6e-9: the worst placed
    source, in line with the points, is what the order is chosen for)."""
    F, K = winding(200)
    px, py = grid(8, lo=0.02)
    np.testing.assert_allclose(cl.axi_field(px, py, F, K, psi=True)[0], ps.axi_field(px, py, F, K, psi=True)[0], rtol=1e-13, atol=1e-16)
    z = np.linspace(0.0, 2.0, 5000)
    info = {}
    got = cl.axi_field(z, np.zeros_like(z), F, K, psi=True, tol=1e-8, info=info)
    ref = ps.axi_field(z, np.zeros_like(z), F, K, psi=True)
    assert np.abs(got[0] - ref[0]).max() < 1e-8 * np.abs(ref[0]).max() and np.all(got[1] == 0.0)
    # the bands are all at least 0.5 m from the axis: after three halvings no box has a source near, nothing is
    # divided further, and 1e4 node evaluations stand for the direct sum's 1e6 pairs
    assert info["boxes"] < 30 and info["near_pairs"] == 0 and info["node_pairs"] < 0.02 * len(z) * len(F)


def barrel_model(nz=60):
    mesh = IronMesh.merge([axi_torus_mesh(0.40, 0.46, -0.3, 0.3, nr=4, nz=nz), axi_torus_mesh(0.05, 0.46, 0.31, 0.37, nr=nz * 2 // 3, nz=4),
                           axi_torus_mesh(0.05, 0.46, -0.37, -0.31, nr=nz * 2 // 3, nz=4)])  # fmt: skip
    sheets = [Sheet((-0.26, 0.25 + 0.002 * k), (0.26, 0.25 + 0.002 * k), None, group=0, ne=40) for k in range(4)]
    m = Model2D(sheets, [dict(circuit=0, weight=1.0)], metric="axi", iron=Iron(mesh, BHCurve.linear(500.0), metric="axi"), source_only=True)
    x = m.uniform_state([8e5])
    return m, x, m.iron_state(x)


def air_points(n):
    Z, R = np.meshgrid(np.linspace(-0.8, 0.8, 2 * n), np.linspace(0.0, 0.8, n))
    z, r = Z.ravel(), R.ravel()
    air = ~(((np.abs(z) < 0.3) & (r > 0.4) & (r < 0.46)) | ((np.abs(z) > 0.31) & (np.abs(z) < 0.37) & (r > 0.05) & (r < 0.46)))
    return z[air], r[air]


def test_axisymmetric_iron_against_the_direct_sums():
    """The iron's reaction (single and double layer, far pairs compiled, near pairs by ``ring.dl_linear_axi``)
    at 9190 points from the axis to outside a barrel with end plates, two states at once: field and potential
    within 1e-7 of ``pointsum2d.iron_axi_field`` and ``iron_axi_psi`` (measured 2.5e-9 and 7e-10; the order is one
    above the sheets': the double layer is a dipole's field)."""
    m, _, st = barrel_model()
    z, r = air_points(70)
    st2 = dict(st, q=0.5 * st["q"], A=-2.0 * st["A"])
    info = {}
    bz, br, psi = cl.iron_axi_field(m.iron, [st, st2], z, r, tol=1e-7, info=info)
    assert info["order"] == cl.order_for(1e-7) + 1 and info["double_layer_pairs_by_the_near_routine"] > 0
    for k, s in enumerate((st, st2)):
        rz, rr = ps.iron_axi_field(m.iron, s, z, r)
        rp = ps.iron_axi_psi(m.iron, s, z, r)
        big = np.abs(rz).max()
        assert np.abs(bz[:, k] - rz).max() < 1e-7 * big and np.abs(br[:, k] - rr).max() < 1e-7 * big
        assert np.abs(psi[:, k] - rp).max() < 1e-7 * np.abs(rp).max()
    only = cl.iron_axi_field(m.iron, [st], z, r, field=False, tol=1e-7)
    assert np.all(only[0] == 0.0) and np.abs(only[2][:, 0] - psi[:, 0]).max() < 1e-12 * np.abs(psi).max()


def test_cartesian_iron_against_the_direct_sum():
    """A disc with 200 boundary edges beside a sheet, 9900 points outside it, with a mirror: (Bx, By, A_z) within
    1e-7 of ``pointsum2d.iron_cart_field``."""
    m = Model2D([Sheet((0.1, 0.02), (0.1, 0.04), None, group=0, ne=8)], [dict(circuit=0, weight=1.0)], iron=Iron(disc_mesh(0.05, nr=6, nt=200, y0=0.08), BHCurve.linear(300.0)),
                source_only=True)  # fmt: skip
    st = m.iron_state(m.uniform_state([1e4]))
    X, Y = np.meshgrid(np.linspace(-0.3, 0.3, 100), np.linspace(-0.2, 0.4, 100))
    out = np.hypot(X.ravel(), Y.ravel() - 0.08) > 0.0502
    px, py = X.ravel()[out], Y.ravel()[out]
    assert rel(cl.iron_cart_field(m.iron, [st], px, py, potential=True, tol=1e-7), ps.iron_cart_field(m.iron, [st], px, py, potential=True)) < 1e-7


def test_model_switches_to_the_clustered_sums_on_many_points_and_not_on_few():
    """``field_at``, ``psi_at`` and the field map of a model with iron: on 37 000 points (above 20 000 points
    and 2e7 pairs) the clustered sums are used and agree with the direct ones (``post_tol = None``) to 1e-8 of
    the largest value; on 2000 points the direct sum is used either way and the result is the same number."""
    m, x, st = barrel_model(nz=120)
    assert m.post_tol == 1e-8 and cl.worth(37000, m.iron.Nb) and not cl.worth(2000, m.iron.Nb) and not cl.worth(37000, 100)
    z, r = air_points(140)
    assert len(z) > 30000
    b, p = m.field_at(x, z, r, iron_state=st), m.psi_at(x, z, r, iron_state=st)
    few = m.field_at(x, z[:2000], r[:2000], iron_state=st)
    m.post_tol = None
    b0, p0 = m.field_at(x, z, r, iron_state=st), m.psi_at(x, z, r, iron_state=st)
    big = np.abs(b0[0]).max()
    assert 0.0 < np.abs(b[0] - b0[0]).max() < 1e-8 * big and np.abs(b[1] - b0[1]).max() < 1e-8 * big and np.abs(p - p0).max() < 1e-8 * np.abs(p0).max()
    assert np.array_equal(few[0], m.field_at(x, z[:2000], r[:2000], iron_state=st)[0])
    m.post_tol = 1e-8
    fm = FieldMap(m, bounds=(-0.8, 0.8, 0.0, 0.8), n_max=280, budget=1e15, budget_axi_iron=1e15)
    f = fm.evaluate(x, iron_state=st)  # the map takes the same path: its air points against field_at and psi_at
    a = fm.air
    assert len(a) > 30000
    bz, _ = m.field_at(x, fm.px[a], fm.py[a], iron_state=st)
    assert np.abs(f["Bx"].ravel()[a] - bz).max() < 1e-12 * np.abs(bz).max()
    assert np.abs(f["A"].ravel()[a] - m.psi_at(x, fm.px[a], fm.py[a], iron_state=st)).max() < 1e-12 * np.abs(f["A"]).max()


def test_triangle_search_by_buckets_equals_the_search_over_all_triangles():
    """``fieldmap.locate``: the triangle holding each point and its barycentric coordinates, the lowest index
    where a point lies on an edge, as the search over all pairs gave (which took longer than the field itself
    on a fine map: 25.6 s for 151 200 points and 21 860 triangles, reported by a project)."""
    mesh = IronMesh.merge([axi_torus_mesh(0.40, 0.46, -0.3, 0.3, nr=3, nz=30), disc_mesh(0.03, nr=5, nt=24, x0=0.0, y0=0.6)])
    X, Y = np.meshgrid(np.linspace(-0.4, 0.4, 161), np.linspace(0.3, 0.7, 81))  # grid lines through mesh nodes: points on edges
    px, py = X.ravel(), Y.ravel()
    tri, bary = locate(px, py, mesh.p, mesh.tri)
    X0 = mesh.p[mesh.tri]
    d1, d2 = X0[:, 1] - X0[:, 0], X0[:, 2] - X0[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    r0 = np.column_stack([px, py])[:, None, :] - X0[None, :, 0, :]
    u = (r0[..., 0] * d2[None, :, 1] - r0[..., 1] * d2[None, :, 0]) / det[None, :]
    v = (d1[None, :, 0] * r0[..., 1] - d1[None, :, 1] * r0[..., 0]) / det[None, :]
    inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
    ref = np.where(inside.any(axis=1), inside.argmax(axis=1), -1)
    assert np.array_equal(tri, ref) and (ref >= 0).sum() > 300
    k = np.nonzero(ref >= 0)[0]
    np.testing.assert_allclose(bary[k], np.column_stack([1.0 - u[k, ref[k]] - v[k, ref[k]], u[k, ref[k]], v[k, ref[k]]]), atol=1e-14)
    np.testing.assert_allclose(np.einsum("nk,nkc->nc", bary[k], mesh.p[mesh.tri[ref[k]]]), np.column_stack([px[k], py[k]]), atol=1e-12)
