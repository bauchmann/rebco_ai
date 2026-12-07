"""Solid harmonics (``kernels.solid``) and the local expansions of a segment, a triangle and a tetrahedron
(``kernels.local3d``).

References: 1 / r itself (the addition theorem, a Taylor step); its Cartesian derivatives by an independent
recurrence in exact rational arithmetic; brute-force quadrature of the elements with rules far beyond what the
distance needs. Tolerances are stated with the measured values.
"""

from fractions import Fraction

import numpy as np
import pytest
from scipy.special import roots_jacobi, roots_legendre

from rebco_ai.kernels import local3d, solid
from rebco_ai.kernels.tet3d import tet_rule
from rebco_ai.kernels.tri3d import tri_potential

P = 10


def cartesian_derivatives_of_inverse_r(r, order):
    """All d^alpha (1 / |x|) at x = r, |alpha| <= order, as {alpha: value}: d^alpha (1 / r) = p_alpha(x) / r^(2 n + 1)
    with the polynomial p from p_(alpha + e_i) = r^2 d_i p_alpha - (2 n + 1) x_i p_alpha, in exact fractions."""
    polys = {(0, 0, 0): {(0, 0, 0): Fraction(1)}}
    for n in range(order):
        for al in [a for a in polys if sum(a) == n]:
            for i in range(3):
                be = tuple(al[c] + (c == i) for c in range(3))
                if be in polys:
                    continue
                new = {}
                for mono, co in polys[al].items():
                    if mono[i]:  # r^2 d_i
                        low = tuple(mono[c] - (c == i) for c in range(3))
                        for j in range(3):
                            k = tuple(low[c] + 2 * (c == j) for c in range(3))
                            new[k] = new.get(k, 0) + co * mono[i]
                    k = tuple(mono[c] + (c == i) for c in range(3))
                    new[k] = new.get(k, 0) - (2 * n + 1) * co
                polys[be] = new
    rr = float(np.linalg.norm(r))
    return {al: sum(float(co) * r[0] ** m[0] * r[1] ** m[1] * r[2] ** m[2] for m, co in p.items()) / rr ** (2 * sum(al) + 1) for al, p in polys.items()}


def per_degree(a, b):
    """Largest error of each degree's coefficients, relative to the largest coefficient of that degree."""
    return np.array([np.abs(a[solid.ncx(n - 1) : solid.ncx(n)] - b[solid.ncx(n - 1) : solid.ncx(n)]).max() / np.abs(b[solid.ncx(n - 1) : solid.ncx(n)]).max()
                     for n in range(solid._degree(b) + 1)])  # fmt: skip


def test_addition_theorem_and_local_expansion():
    """1 / |x - y| = sum conj(Y(y)) T(x) for |y| < |x| (to round-off with 30 degrees at |y| / |x| = 0.17), and the
    local expansion of a point charge reproduces 1 / r at an offset of 0.07 of the distance to 2e-12 with degree 10
    (the truncation is 0.07^11 = 2e-13 times a binomial)."""
    rng = np.random.default_rng(0)
    y, x = 0.2 * rng.normal(size=3), rng.normal(size=3)
    x *= 2.0 / np.linalg.norm(x)
    _, m, _ = solid._index(30)
    s = np.sum(np.where(m == 0, 1, 2) * (np.conj(solid.regular(y, 30)) * solid.irregular(x, 30)).real)
    assert s == pytest.approx(1.0 / np.linalg.norm(x - y), rel=1e-13)
    x0, src = np.array([0.3, -0.2, 0.5]), np.array([1.0, 0.7, -0.4])
    L = solid.irregular(src - x0, P)
    h = 0.05 * rng.normal(size=(6, 3))
    val = solid.real_basis(h, P) @ solid.to_real(L)
    np.testing.assert_allclose(val, 1.0 / np.linalg.norm(x0 + h - src, axis=1), rtol=2e-11)
    np.testing.assert_allclose(solid.from_real(solid.to_real(L)), L, rtol=1e-15, atol=0)  # a copy of the numbers


def test_every_cartesian_derivative_of_inverse_r_to_order_10():
    """The coefficients turned into Cartesian derivatives against the derivatives of 1 / r from an independent
    recurrence in exact fractions: all 286 of them to order 10, to 1e-12 of the largest of each order (measured
    3e-15), and back again."""
    x0, src = np.array([0.3, -0.2, 0.5]), np.array([1.0, 0.7, -0.4])
    L = solid.irregular(src - x0, P)
    D, al = solid.cartesian(L), solid.multi_indices(P)
    assert len(al) == 286 and [tuple(a) for a in al[:4]] == [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    ref = cartesian_derivatives_of_inverse_r(x0 - src, P)
    ref = np.array([ref[tuple(int(c) for c in a)] for a in al])
    for n in range(P + 1):
        k = al.sum(axis=1) == n
        np.testing.assert_allclose(D[k], ref[k], rtol=0, atol=1e-12 * np.abs(ref[k]).max())
    np.testing.assert_allclose(solid.from_cartesian(D, P), L, rtol=0, atol=1e-13 * np.abs(L).max())
    assert np.abs(solid.cartesian(solid.from_cartesian(ref, P)) - ref).max() < 1e-12 * np.abs(ref).max()  # harmonic: nothing is lost


def test_derivatives_and_primitive_of_coefficients():
    """dx, dy, dz of the coefficients are the coefficients of the derivative (compared through the Cartesian
    form, 2e-15), the primitive undoes the gradient to the last bit but one, and the curl of a gradient is zero to round-off."""
    L = solid.irregular(np.array([0.7, 0.9, -0.9]), P) + 0.3 * solid.irregular(np.array([-1.1, 0.2, 0.6]), P)
    D, al = solid.cartesian(L), solid.multi_indices(P)
    pos = {tuple(a): j for j, a in enumerate(al)}
    g = solid.grad(L)
    for c, d in enumerate((solid.dx(L), solid.dy(L), solid.dz(L))):
        np.testing.assert_array_equal(d, g[c])
        Dc = solid.cartesian(d)
        want = np.array([D[pos[tuple(a + np.eye(3, dtype=int)[c])]] for a in solid.multi_indices(P - 1)])
        np.testing.assert_allclose(Dc, want, rtol=0, atol=1e-13 * np.abs(want).max())
    np.testing.assert_allclose(solid.primitive(g, L[0]), L, rtol=1e-14, atol=0)  # the m = n terms go through (gx + i gy): one rounding
    assert np.abs(solid.curl(g)).max() < 1e-14 * np.abs(g).max()
    with pytest.raises(ValueError, match="not the number of coefficients"):
        solid.dz(np.zeros(7, complex))


def brute_triangle(x0, v, n=60):
    x1, w1 = roots_jacobi(n, 1, 0)
    x2, w2 = roots_legendre(n)
    u, t = np.meshgrid((x1 + 1) / 2, (x2 + 1) / 2, indexing="ij")
    y = v[0] + u[..., None] * (v[1] - v[0]) + (t * (1 - u))[..., None] * (v[2] - v[0])
    area = 0.5 * np.linalg.norm(np.cross(v[1] - v[0], v[2] - v[0]))
    return 2 * area * np.einsum("ij,ijk->k", np.outer(w1, w2) / 8, solid.irregular(y - x0, P))


TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.3, 0.8, 0.2]])
TET = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.3, 0.8, 0.2], [0.2, 0.3, 0.9]])
DIRECTION = np.array([0.48, 0.64, 0.6])


@pytest.mark.parametrize("d", [0.5, 1.0, 3.0, 10.0, 100.0])
def test_triangle_against_brute_force(d):
    """All degrees to 10 at 0.5 to 100 sizes from the centroid, against a 3600-point rule: 7e-14 up to 10 sizes,
    4e-12 at 100 (degree 0: the closed form's cancellation, which grows like the distance squared). With the
    tolerance at 1e-6 the error stays under it (measured 2e-8 at worst): the plan is on the safe side."""
    x0 = TRI.mean(axis=0) + d * DIRECTION
    ref = brute_triangle(x0, TRI)
    assert per_degree(local3d.triangle_local(x0, TRI, P, 1e-12), ref).max() < 1e-11
    assert per_degree(local3d.triangle_local(x0, TRI, P, 1e-6), ref).max() < 1e-6


def test_triangle_very_near_and_against_the_gauss_order():
    """At 0.01 and 0.001 of the size above the triangle no rule on the triangle is a reference; the closed form
    for degree 0 is (``tri_potential``), and for the rest the convergence against the tolerance, which sets the
    number of Gauss points and the halving of the edges: 1e-6 against 1e-13 differ by less than 1e-6 in every
    degree, 1e-10 by less than 1e-10. A point 0.02 from an edge in its plane likewise."""
    n = np.cross(TRI[1] - TRI[0], TRI[2] - TRI[0])
    n /= np.linalg.norm(n)
    for x0 in (TRI.mean(axis=0) + 0.01 * n, TRI.mean(axis=0) - 0.001 * n, 0.5 * (TRI[0] + TRI[1]) + 0.02 * np.cross(TRI[1] - TRI[0], n)):
        best = local3d.triangle_local(x0, TRI, P, 1e-13)
        assert best[0].real == pytest.approx(tri_potential(x0, TRI), rel=1e-14)
        for tol in (1e-6, 1e-10):
            assert per_degree(local3d.triangle_local(x0, TRI, P, tol), best).max() < tol
        # the gradient from the coefficients against a difference of the closed form
        e, g = 1e-6, solid.cartesian(best)[1:4]
        fd = [(tri_potential(x0 + e * np.eye(3)[c], TRI) - tri_potential(x0 - e * np.eye(3)[c], TRI)) / (2 * e) for c in range(3)]
        np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-8)


def test_segment_against_brute_force_and_the_logarithm():
    """Degree 0 is ln((R1 + R2 + L) / (R1 + R2 - L)); all degrees against a composite rule of 25 600 points, at
    0.01 to 10 lengths: 3e-12 allowed, 1e-12 measured at worst (10 lengths, degree 10)."""
    a, b = np.zeros(3), np.array([1.0, 0.2, -0.1])
    xg, wg = np.polynomial.legendre.leggauss(400)
    Ls = np.linalg.norm(b - a)
    for d in (0.01, 0.1, 1.0, 10.0):
        x0 = 0.3 * (b - a) + d * np.array([0.1, -0.5, 0.7])
        ref = sum((wg / 128 * Ls) @ solid.irregular(a + ((xg[:, None] + 1) / 2 + k) / 64 * (b - a) - x0, P) for k in range(64))
        W = local3d.segment_local(x0, a, b, P, 1e-12)
        assert per_degree(W, ref).max() < 3e-12
        R1, R2 = np.linalg.norm(x0 - a), np.linalg.norm(x0 - b)
        assert W[0].real == pytest.approx(np.log((R1 + R2 + Ls) / (R1 + R2 - Ls)), rel=1e-13)
        assert per_degree(local3d.segment_local(x0, a, b, P, 1e-6), ref).max() < 3e-6


@pytest.mark.parametrize("d", [1.0, 3.0, 10.0])
def test_tetrahedron_against_brute_force(d):
    """All degrees to 10 against a 27 000-point rule: 2e-13 at 1 and 3 sizes, 4e-12 at 10 (degree 1: two levels of
    cancellation, faces and edges); 3e-10 with the tolerance at 1e-6. Either orientation of the vertices."""
    B, w = tet_rule(30)
    x0 = TET.mean(axis=0) + d * np.array([0.5, 0.6, 0.62])
    ref = abs(np.linalg.det(TET[1:] - TET[0])) / 6 * w @ solid.irregular(B @ TET - x0, P)
    assert per_degree(local3d.tet_local(x0, TET, P, 1e-12), ref).max() < 3e-11
    assert per_degree(local3d.tet_local(x0, TET[[0, 2, 1, 3]], P, 1e-6), ref).max() < 1e-6


def test_gauss_plan():
    """More points need a smaller rho; with a cancellation the one- and two-point rules are not offered beyond
    what their order allows."""
    _, _, off, rho = local3d.gauss_plan(9, 1e-10)
    assert list(np.diff(off)) == list(local3d.GAUSS_POINTS) and np.all(np.diff(rho) < 0) and rho[-1] < 4.5
    assert np.isinf(local3d.gauss_plan(9, 1e-10, cancel=2)[3][0])


def test_rotation_of_the_real_coefficients():
    """``rotate_real``: f(x0 + h) = sum c_k b_k(h) = sum c'_k b_k(Q h) for random coefficients to degree 10, one
    rotation for all and one per point, a proper one and one with a mirror: 1e-13 of the value (measured 3e-15).
    The identity returns the coefficients and Q^T undoes Q, both to 1e-11 of each degree's largest (the
    coefficients of one degree differ by factorials; measured 2e-13)."""
    rng = np.random.default_rng(3)
    deg, n = 10, 6
    c = rng.standard_normal((n, 2, (deg + 1) ** 2)) + 1j * rng.standard_normal((n, 2, (deg + 1) ** 2))
    Qs = np.linalg.qr(rng.standard_normal((n, 3, 3)))[0]
    h = rng.standard_normal((n, 3))
    for Q in (Qs[0], Qs, np.eye(3)):
        c2 = solid.rotate_real(c, Q)
        f, f2 = (np.einsum("nak,nk->na", a, solid.real_basis(b, deg)) for a, b in ((c, h), (c2, h @ Q.T if Q.ndim == 2 else np.einsum("nab,nb->na", Q, h))))
        assert np.abs(f - f2).max() < 1e-13 * np.abs(f).max()
        back = solid.rotate_real(c2, np.swapaxes(Q, -1, -2))
        assert np.abs(back - c).max() < 1e-11 * np.abs(c).max()
    assert np.abs(solid.rotate_real(c, np.eye(3)) - c).max() < 1e-11 * np.abs(c).max()
    assert not np.iscomplexobj(solid.rotate_real(c.real, Qs))
    with pytest.raises(ValueError, match="orthonormal"):
        solid.rotate_real(c, 1.1 * np.eye(3))
    with pytest.raises(ValueError, match="Q must be"):
        solid.rotate_real(c, Qs[:3])
