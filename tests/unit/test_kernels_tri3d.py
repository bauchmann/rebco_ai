"""The 1/r integrals on flat triangles in 3D (``kernels.tri3d``): the near field of every surface-current solver.

Independent of the implementation: the potential of a triangle against direct quadrature (points off the
plane), against the polar formula int R(theta) dtheta (a point on the triangle, where the integrand is
singular) and against the point-charge limit; the double integral over a triangle with itself against its
closed form (Eibert and Hansen 1995: 3/4 a^3 ln 3 for an equilateral triangle of side a); pairs of triangles
against a product rule on fine subdivisions of both.
Against the research code: its values on a random mesh, to 2e-9. Not closer, because its quadrature weights
had ten digits and summed to 1 - 4e-10; here they are exact.

How accurate the 7-point outer rule is depends on how close the two triangles are; the numbers asserted below
were measured (MacBook ARM) and are what a solver has to know to decide which pairs need subdividing.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.kernels import tri3d

REF = json.loads((Path(__file__).parent / "data" / "kernels_tri3d_reference.json").read_text())
TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.8, 0.0]])


def rule(v, ns):
    """points and weights (summing to the area) of the 7-point rule on an ns x ns subdivision of v"""
    A = 0.5 * np.linalg.norm(np.cross(v[1] - v[0], v[2] - v[0]))
    pts, w = [], []
    for ia in range(ns):
        for ja in range(ns - ia):
            for up in range(2):
                if up and ja == ns - ia - 1:
                    continue
                c = [(ia + 1, ja + 1), (ia, ja + 1), (ia + 1, ja)] if up else [(ia, ja), (ia + 1, ja), (ia, ja + 1)]
                for q in tri3d.DUNAVANT7:
                    s = (q[0] * c[0][0] + q[1] * c[1][0] + q[2] * c[2][0]) / ns
                    t = (q[0] * c[0][1] + q[1] * c[1][1] + q[2] * c[2][1]) / ns
                    pts.append(v[0] + s * (v[1] - v[0]) + t * (v[2] - v[0]))
                    w.append(q[3] * A / ns**2)
    return np.array(pts), np.array(w)


def test_quadrature_rule_is_exact_to_degree_five():
    q = tri3d.DUNAVANT7
    assert q[:, 3].sum() == pytest.approx(1.0, abs=1e-15) and np.allclose(q[:, :3].sum(axis=1), 1.0, atol=1e-15)
    # int over the unit triangle of x^a y^b = a! b! / (a + b + 2)!, times 2 for the mean
    from math import factorial

    for a in range(6):
        for b in range(6 - a):
            exact = 2.0 * factorial(a) * factorial(b) / factorial(a + b + 2)
            assert float(q[:, 3] @ (q[:, 1] ** a * q[:, 2] ** b)) == pytest.approx(exact, rel=1e-13)
    assert abs(float(q[:, 3] @ (q[:, 1] ** 6)) / (2.0 * factorial(6) / factorial(8)) - 1.0) > 1e-4  # and not to degree six


def test_potential_of_a_triangle_off_its_plane():
    """Against direct quadrature, at points from far away to a twentieth of the triangle's size above it."""
    pts, w = rule(TRI, 64)
    r = np.array([[0.3, 0.2, 2.0], [1.5, -0.4, 0.5], [0.4, 0.3, 0.2], [0.4, 0.3, 0.05], [-0.2, 0.9, -0.1], [3.0, 3.0, 0.0]])
    direct = np.array([float(w @ (1.0 / np.linalg.norm(pts - x, axis=1))) for x in r])
    np.testing.assert_allclose(tri3d.tri_potential(r, TRI), direct, rtol=2e-6)  # the direct rule is the limit: 1e-6 at the closest point
    np.testing.assert_allclose(tri3d.tri_potential(r[[0, 1, 5]], TRI), direct[[0, 1, 5]], rtol=1e-11)
    assert tri3d.tri_potential(r[0], TRI) == pytest.approx(direct[0], rel=1e-11)  # one point
    # far away it is the area over the distance
    far = TRI.mean(axis=0) + 300.0 * np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    assert tri3d.tri_potential(far, TRI) == pytest.approx(0.4 / 300.0, rel=1e-5)


def test_potential_at_a_point_on_the_triangle():
    """For a point inside the triangle, int dS / r = int_0^2pi R(theta) dtheta with R the distance to the
    boundary along the ray: a smooth, periodic function with three kinks."""
    c = 0.5 * TRI[0] + 0.3 * TRI[1] + 0.2 * TRI[2]
    th = np.linspace(0.0, 2.0 * np.pi, 400001)
    d = np.column_stack([np.cos(th), np.sin(th)])
    R = np.full(len(th), np.inf)
    for k in range(3):
        a, e = TRI[k, :2], TRI[(k + 1) % 3, :2] - TRI[k, :2]
        den = d[:, 0] * e[1] - d[:, 1] * e[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = ((a[0] - c[0]) * e[1] - (a[1] - c[1]) * e[0]) / den
            u = ((a[0] - c[0]) * d[:, 1] - (a[1] - c[1]) * d[:, 0]) / den
        hit = (s > 0.0) & (u >= -1e-12) & (u <= 1.0 + 1e-12)
        R = np.where(hit, np.minimum(R, s), R)
    polar = float(np.sum(0.5 * (R[1:] + R[:-1]) * np.diff(th)))
    assert tri3d.tri_potential(c, TRI) == pytest.approx(polar, rel=1e-8)
    # continuous through the plane, and at an edge and a vertex it is finite
    assert tri3d.tri_potential(c + [0.0, 0.0, 1e-7], TRI) == pytest.approx(polar, rel=1e-6)
    edge, vertex = 0.5 * (TRI[0] + TRI[1]), TRI[2]
    for x in (edge, vertex):
        assert tri3d.tri_potential(x, TRI) == pytest.approx(tri3d.tri_potential(x + [0.0, 0.0, 1e-7], TRI), rel=1e-5)


def test_rigid_motion_and_scale():
    rng = np.random.default_rng(2)
    Qm, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    shift = rng.normal(size=3)
    r = rng.normal(size=(6, 3))
    r[0] = TRI.mean(axis=0)
    moved = tri3d.tri_potential(r @ Qm.T + shift, TRI @ Qm.T + shift)
    np.testing.assert_allclose(moved, tri3d.tri_potential(r, TRI), rtol=1e-11)
    np.testing.assert_allclose(tri3d.tri_potential(3.0 * r, 3.0 * TRI), 3.0 * tri3d.tri_potential(r, TRI), rtol=1e-12)


def test_self_integral_against_its_closed_form():
    """int_T int_T dS dS' / r. The subdivided quadrature converges to the closed form as 1 / ns^2: 3.8e-4 at
    ns = 4 (the research code's setting for its diagonal), 2.4e-5 at 16."""
    a = 0.7
    P = np.array([[0, 0, 0], [a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0.3, 0.9, 0.4], [2.0, 0.1, -0.3]], float)
    T = np.array([[0, 1, 2], [0, 1, 3], [1, 4, 3]])
    exact = tri3d.self_integral_exact(P, T)
    assert exact[0] == pytest.approx(0.75 * a**3 * np.log(3.0), rel=1e-14)
    err = [np.max(np.abs(tri3d.self_integrals(P, T, ns) / exact - 1.0)) for ns in (2, 4, 8, 16)]
    assert err[1] < 4e-4 and err[3] < 2.5e-5
    for e0, e1 in pairwise(err):
        assert 3.5 < e0 / e1 < 4.5  # second order in 1 / ns
    assert np.all(tri3d.self_integrals(P, T, 4) > exact)  # from above
    np.testing.assert_allclose(tri3d.self_integral_exact(2.0 * P, T), 8.0 * exact, rtol=1e-13)  # a length cubed


@pytest.mark.parametrize("case,gap,tol7,tol4", [("apart", 5.0, 5e-9, 1e-11), ("apart", 1.0, 3e-6, 2e-9), ("apart", 0.3, 4e-5, 1e-7),
                                                ("stacked", 1.0, 5e-5, 2e-8), ("stacked", 0.3, 3e-4, 1e-6), ("stacked", 0.1, 5e-3, 3e-5),
                                                ("edge", 0.0, 5e-3, 4e-4)])  # fmt: skip
def test_pairs_against_fine_subdivision(case, gap, tol7, tol4):
    """Two triangles in one plane ``gap`` sizes apart, stacked ``gap`` sizes above each other, or sharing an
    edge. Reference: the outer triangle cut 48 x 48 (itself checked against a product rule on both triangles
    where they are apart). Measured error of the 7-point outer rule: 2e-9 at 5 sizes, 1.4e-6 at 1, 1.7e-5 at
    0.3; stacked 2.4e-5, 1.3e-4, 2.2e-3 at 1, 0.3, 0.1 sizes; 2.4e-3 for a shared edge. Cut 4 x 4: 100 to 10000
    times smaller, 1.9e-4 for a shared edge."""
    if case == "apart":
        other = TRI + np.array([1.0 + gap, 0.1, 0.0])
    elif case == "stacked":
        other = TRI + np.array([0.05, 0.03, gap])
    else:
        other = np.array([[1, 0, 0], [0.2, 0.8, 0], [1.3, 0.9, 0.2]], float)
    P, T = np.vstack([TRI, other]), np.array([[0, 1, 2], [3, 4, 5]])
    ref = tri3d.pair_integrals_subdivided(P, T, [0], [1], ns=48)[0]
    if gap >= 0.3:
        (pi, wi), (pj, wj) = rule(TRI, 16), rule(other, 16)
        assert float(wi @ (1.0 / np.linalg.norm(pi[:, None] - pj[None], axis=2)) @ wj) == pytest.approx(ref, rel=2e-7)
    p7 = tri3d.pair_integrals(P, T, [0, 1], [1, 0])
    assert abs(p7[0] / ref - 1.0) < tol7 and abs(p7[1] / ref - 1.0) < 2.5 * tol7  # either triangle as the outer one
    assert abs(tri3d.pair_integrals_subdivided(P, T, [0], [1], ns=4)[0] / ref - 1.0) < tol4
    assert tri3d.pair_integrals_subdivided(P, T, [0], [1], ns=1)[0] == pytest.approx(p7[0], rel=1e-13)


def test_values_of_the_research_code():
    P, T, I, J = np.array(REF["P"]), np.array(REF["T"]), np.array(REF["I"]), np.array(REF["J"])
    np.testing.assert_allclose(tri3d.tri_potential(np.array(REF["points"]), P[T[0]]), REF["potential"], rtol=1e-13)  # no quadrature in it
    np.testing.assert_allclose(tri3d.pair_integrals(P, T, I, J), REF["pairs"], rtol=2e-9)
    np.testing.assert_allclose(tri3d.pair_integrals_subdivided(P, T, I, J, ns=4), REF["pairs_sub4"], rtol=2e-9)
    np.testing.assert_allclose(tri3d.self_integrals(P, T, ns=4), REF["self4"], rtol=2e-9)
    # ... and the research code's weights were short by 4e-10, which is all of the difference
    ratio = tri3d.pair_integrals(P, T, I, J) / np.array(REF["pairs"]) - 1.0
    assert np.all(ratio > 2e-10) and np.all(ratio < 6e-10)
    assert np.allclose(tri3d.triangle_areas(P, T), 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1))
