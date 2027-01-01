"""The field and its derivatives to order 8 at points (``em3d.derivatives``), exact path.

References, all independent of solid harmonics:
* closed forms differentiated by truncated power-series arithmetic (``Jet``: the closed form is evaluated on
  polynomials in the offset, so every mixed derivative to order 8 comes out exactly): a straight segment, a
  polygonal loop, the dipole of a uniformly magnetised sphere, a flat sheet with a uniform current as a
  quadrature of segments across its width;
* the package's own field evaluations at order 0 (``SheetField.at_points``, ``tet3d.field``,
  ``Iron3D.field_at``) and their central differences at order 1, as a sanity check only;
* Maxwell's equations on the returned tensors.
Tolerances are stated with the measured values.
"""

from functools import cache
from math import factorial

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.em3d import derivatives as dv
from rebco_ai.em3d.field import SheetField
from rebco_ai.em3d.iron import Iron3D
from rebco_ai.em3d.volume import TetMesh, VolumeModel, box_tets, delaunay_ball
from rebco_ai.kernels import solid
from rebco_ai.kernels.segments import Coil, circular_loop
from rebco_ai.linalg.hmat_point import mirror_images, sector_images
from rebco_ai.materials.bh import BHCurve
from rebco_ai.post.report import RunReport

ORDER = 8


class Jet:
    """f(x0 + h) as a polynomial in h = (hx, hy, hz) to total degree N: c[j] multiplies h^alpha_j, alpha in the
    order of ``solid.multi_indices(N)``. Sums, products and real powers of such polynomials, truncated: a closed
    form evaluated on them gives every derivative of it at x0, d^alpha f = alpha! c[alpha]. The product is the
    plain sum over the pairs of exponents (not an FFT: its error would be relative to the largest coefficient, and
    the coefficients of 1 / f span 20 decades)."""

    def __init__(self, c, N):
        self.c, self.N = c, N

    @staticmethod
    @cache
    def table(N):
        al = solid.multi_indices(N)
        pos = {tuple(a): j for j, a in enumerate(al)}
        deg = al.sum(axis=1)
        ia, ib = np.nonzero(deg[:, None] + deg[None, :] <= N)
        ic = np.array([pos[tuple(al[i] + al[j])] for i, j in zip(ia, ib, strict=True)])
        fac = np.array([factorial(a) * factorial(b) * factorial(c) for a, b, c in al], float)
        return ia, ib, ic, fac, len(al)

    @classmethod
    def variables(cls, x0, N):
        out = []
        for a in range(3):
            c = np.zeros(cls.table(N)[4])
            c[0], c[1 + a] = x0[a], 1.0
            out.append(cls(c, N))
        return out

    def __add__(self, o):
        if isinstance(o, Jet):
            return Jet(self.c + o.c, self.N)
        c = self.c.copy()
        c[0] += o
        return Jet(c, self.N)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.c, self.N)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, Jet):
            ia, ib, ic, _, n = self.table(self.N)
            return Jet(np.bincount(ic, weights=self.c[ia] * o.c[ib], minlength=n), self.N)
        return Jet(self.c * o, self.N)

    __rmul__ = __mul__

    def __pow__(self, p):
        f0 = self.c[0]
        g = self * (1.0 / f0) - 1.0
        one = Jet(np.zeros_like(self.c), self.N) + 1.0
        out, term, co = one, one, 1.0
        for k in range(1, self.N + 1):
            co *= (p - k + 1) / k
            term = term * g
            out = out + term * co
        return out * f0**p

    def __truediv__(self, o):
        return self * (o**-1.0) if isinstance(o, Jet) else self * (1.0 / o)

    def derivatives(self):
        return self.table(self.N)[3] * self.c


def segment_field_jets(x0, a, b, current, N=ORDER):
    """B of a straight segment a -> b, the closed form of ``kernels.segments``, on jets about x0: 3 jets."""
    X = Jet.variables(x0, N)
    r1 = [X[c] - a[c] for c in range(3)]
    r2 = [X[c] - b[c] for c in range(3)]
    R1 = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]) ** 0.5
    R2 = (r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]) ** 0.5
    f = (R1 + R2) / (R1 * R2 * (R1 * R2 + r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2])) * (1e-7 * current)
    le = b - a
    return [f * (r1[(c + 2) % 3] * le[(c + 1) % 3] - r1[(c + 1) % 3] * le[(c + 2) % 3]) for c in range(3)]


def jets_to_array(jets, order=ORDER):
    return np.array([j.derivatives() for j in jets])


def assert_orders(D, ref, rtol, order=ORDER, start=0):
    """Every derivative of each order within rtol[k] of the largest reference derivative of that order."""
    al = solid.multi_indices(order).sum(axis=1)
    rtol = np.broadcast_to(rtol, (order + 1,))
    worst = []
    for k in range(start, order + 1):
        sc = np.abs(ref[..., al == k]).max()
        worst.append(np.abs(D[..., al == k] - ref[..., al == k]).max() / sc)
        assert worst[-1] < rtol[k], f"order {k}: {worst[-1]:.3g} (allowed {rtol[k]:.3g})"
    return worst


def icosphere(n):
    """A sphere of radius 1 in 20 n^2 triangles with outward normals."""
    t = (1 + 5**0.5) / 2
    p = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    pts = [(i * p[a] + j * p[b] + (n - i - j) * p[c]) / n for a, b, c in ConvexHull(p).simplices for i in range(n + 1) for j in range(n + 1 - i)]
    pts = np.unique(np.round(np.array(pts), 9), axis=0)
    pts /= np.linalg.norm(pts, axis=1)[:, None]
    f = ConvexHull(pts).simplices
    v = pts[f]
    flip = np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v.mean(axis=1)) < 0
    f[flip] = f[flip][:, ::-1]
    return pts, f


def dipole_derivatives(X, m, order=ORDER):
    """B of a point dipole m at the origin and its derivatives at X, (n, 3, N), from the closed form on jets."""
    out = []
    for x0 in X:
        x = Jet.variables(x0, order)
        r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
        mr = x[0] * m[0] + x[1] * m[1] + x[2] * m[2]
        out.append(jets_to_array([(x[c] * mr * 3.0 * r2**-2.5 - r2**-1.5 * m[c]) * 1e-7 for c in range(3)], order))
    return np.array(out)


# ------------------------------------------------------------------------------------------- closed forms
def test_straight_segment_all_orders():
    """One finite segment against its closed form on jets: B and all 165 derivatives per component to order 8,
    at 0.05 to 20 lengths from it, beside it and beyond its end. 1e-10 of the largest of each order (measured
    4e-12 at worst), with tol = 1e-12."""
    a, b = np.array([0.1, -0.2, 0.05]), np.array([0.5, 0.1, 0.3])
    L = np.linalg.norm(b - a)
    X = np.array([0.5 * (a + b) + 0.05 * L * np.array([0.6, 0.0, -0.8]), a + 0.3 * (b - a) + L * np.array([0.0, 1.0, 0.2]), b + 0.4 * (b - a) + 0.1 * L * np.array([1.0, 0.0, 0.0]),
                  a + 20.0 * L * np.array([0.3, -0.5, 0.8])])  # fmt: skip
    r = dv.field_derivatives(dv.Sources().add_segments(a, b, 250.0), X, order=ORDER, tol=1e-12)
    u = (b - a) / L
    assert r.valid.all() and r.info["segments"] == 1
    assert r.dmin[0] == pytest.approx(np.linalg.norm(np.cross(X[0] - a, u)), rel=1e-12) and r.dmin[2] == pytest.approx(np.linalg.norm(X[2] - b), rel=1e-12)
    D = r.cartesian()
    for i, x0 in enumerate(X):
        assert_orders(D[i], jets_to_array(segment_field_jets(x0, a, b, 250.0)), 1e-10)
    np.testing.assert_allclose(r.B, 250.0 * Coil(a[None], b[None], 1.0).B(X), rtol=1e-12, atol=1e-18)  # one component is zero by position
    np.testing.assert_allclose(r.derivative(2, 1, 3), D[:, :, list(map(tuple, r.indices)).index((2, 1, 3))], rtol=0, atol=0)


def test_polygonal_loop_on_its_axis_and_the_circle():
    """A regular polygon of N sides on its axis: Bz = (mu0 I N / 2 pi) a s / ((a^2 + z^2) sqrt(a^2 + s^2 + z^2)),
    a the apothem and s half a side, differentiated in z to order 8 on jets: 1e-10 (measured 1e-12). The other
    components vanish with all their z derivatives. With 720 sides it is the circle's mu0 I R^2 / 2 (R^2 + z^2)^1.5
    to the polygon's own 1e-5 (pi^2 / 3 N^2 = 6e-6 at order 0)."""
    R, cur = 0.05, 100.0
    X = np.array([[0.0, 0.0, 0.02], [0.0, 0.0, -0.11], [0.0, 0.0, 0.0]])
    al = solid.multi_indices(ORDER)
    zonly = np.nonzero((al[:, 0] == 0) & (al[:, 1] == 0))[0]
    for N in (8, 720):
        coil = circular_loop(R, n=N)
        r = dv.field_derivatives(dv.coil_sources(coil, cur), X, order=ORDER, tol=1e-12)
        D = r.cartesian()
        rc = R * np.sqrt(2.0 * np.pi / (N * np.sin(2.0 * np.pi / N)))  # ``circular_loop`` keeps the circle's area
        a, s = rc * np.cos(np.pi / N), rc * np.sin(np.pi / N)
        for i, x0 in enumerate(X):
            z = Jet.variables(x0, ORDER)[2]
            ref = ((z * z + a * a) ** -1.0 * (z * z + (a * a + s * s)) ** -0.5 * (2e-7 * cur * N * a * s)).derivatives()[zonly]
            circ = ((z * z + R * R) ** -1.5 * (2e-7 * np.pi * cur * R * R)).derivatives()[zonly]
            for k in range(ORDER + 1):
                sc = max(abs(ref[k]), abs(circ[k]), 1e-7 * cur / R * factorial(k) / R**k)
                assert abs(D[i, 2, zonly[k]] - ref[k]) < 1e-10 * sc
                assert abs(D[i, :2, zonly[k]]).max() < 1e-10 * sc
                if N == 720:
                    assert abs(D[i, 2, zonly[k]] - circ[k]) < 1e-5 * (k + 1) ** 2 * sc


def test_flat_sheet_with_a_uniform_current():
    """A rectangle 20 x 4 mm with K along x, in 64 triangles: the discrete source IS the sheet, so the result is
    exact. Reference: the closed form of a segment on jets, integrated across the width by Gauss-Legendre in 8
    panels of 20 points. Points 0.4 to 25 mm from the sheet, above it and off its edge: 1e-11 of the largest of
    each order (measured 1e-12), except the point 0.5 mm above the middle of the sheet, where the REFERENCE loses
    its digits (filaments whose high derivatives cancel: 6e-8 at order 8, and it moves with the number of
    filaments; 1e-6 allowed). The result does not depend on the mesh, there too: 64 against 16 triangles, 1e-10
    (measured 1e-11)."""
    a, b, K0 = 0.02, 0.004, 3.0e4
    X = np.array([[0.011, 0.0017, 0.0005], [0.004, 0.003, -0.002], [0.023, 0.0055, 0.0004], [0.03, -0.01, 0.025]])
    res = []
    for nx, ny in ((8, 4), (4, 2)):
        m = rect_mesh(np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1))
        res.append(dv.field_derivatives(dv.sheet_sources(m, np.tile([K0, 0.0, 0.0], (m.Ne, 1))), X, order=ORDER, tol=1e-12, guard=0.0).cartesian())
    xg, wg = np.polynomial.legendre.leggauss(20)
    for i, x0 in enumerate(X):
        ref = np.zeros((3, len(solid.multi_indices(ORDER))))
        for p in range(8):
            for x, w in zip(xg, wg, strict=True):
                y = (p + 0.5 * (x + 1.0)) * b / 8
                ref += jets_to_array(segment_field_jets(x0, np.array([0.0, y, 0.0]), np.array([a, y, 0.0]), K0 * w * b / 16))
        assert_orders(res[0][i], ref, 1e-6 if i == 0 else 1e-11)
        assert_orders(res[1][i], res[0][i], 1e-10)


def test_sphere_with_the_current_of_a_uniform_magnetisation():
    """K = M z^ x n on a sphere is the dipole 4/3 pi R^3 M outside. On 1280 flat triangles (longest edge h = 0.155 R)
    the source is a polyhedron: against the dipole of ITS volume, at 12 h from the surface, order 0 to 4e-5 and
    order 8 to 1 % (measured 1e-5 and 3e-3: the discretisation, which the tolerance of the evaluation, 1e-9,
    does not touch). At 4 h the orders up to 4 are within 2 % (measured 1.0 % at order 4) and order 8 is not
    (16 %): the default guard gives order k from k sizes and refuses the orders above."""
    p, f = icosphere(8)
    v = p[f]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    h = np.linalg.norm(v - np.roll(v, 1, axis=1), axis=2).max(axis=1)
    vol = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6
    src = dv.Sources().add_triangles(v, np.cross([0.0, 0.0, 1.0], n))
    d = np.random.default_rng(3).normal(size=(12, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    r = dv.field_derivatives(src, d * (1 + 12 * h.mean()), order=ORDER, tol=1e-9)
    assert r.valid.all() and r.near.min() > 10.0
    ref = dipole_derivatives(r.x, np.array([0.0, 0.0, vol]))
    worst = np.max([assert_orders(r.cartesian()[i], ref[i], np.geomspace(4e-5, 1e-2, ORDER + 1)) for i in range(len(d))], axis=0)
    assert worst[0] > 1e-6 and worst[8] > 1e-3  # it IS the discretisation: far above the tolerance of 1e-9
    r4 = dv.field_derivatives(src, d * (1 + 4 * h.mean()), order=ORDER, tol=1e-9, guard=0.0)
    ref4 = dipole_derivatives(r4.x, np.array([0.0, 0.0, vol]))
    w4 = np.max([assert_orders(r4.cartesian()[i], ref4[i], [2e-2] * 5 + [1.0] * 4) for i in range(len(d))], axis=0)
    assert w4[8] > 0.03
    with pytest.warns(UserWarning, match="refused"):
        rg = dv.field_derivatives(src, d * (1 + 4 * h.mean()), order=ORDER, tol=1e-9)
    assert rg.valid[:, :4].all() and not rg.valid[:, 5:].any() and np.isfinite(rg.cartesian()[:, :, :20]).all() and np.isnan(rg.coef[:, :, 25:]).all()


# ------------------------------------------------------------------------- the three models, and their sum
def stream_function_current(mesh):
    q = mesh.p - 0.5 * (mesh.p.min(axis=0) + mesh.p.max(axis=0))
    T = np.cos(0.5 * np.pi * q[:, 0] / 0.01) * np.cos(0.5 * np.pi * q[:, 1] / 0.002) * (1.0 + 20.0 * q[:, 0]) * 1e3
    return mesh.current_density(T)  # divergence-free, nothing leaves through the rim


def test_sheets_with_images_against_the_field_evaluation_and_maxwell():
    """A strip with a current from a stream function (zero on the rim) and two mirror planes. Order 0 against
    ``SheetField.at_points`` (which integrates by a 7-point rule beyond 4 sizes: 1e-7; measured 7e-9; 1e-9 within
    4 sizes, where both are exact); order 1 against its central difference (1e-5: the difference's own error); all
    orders: div B, curl B and the Laplacian of every component vanish to 1e-9 of the largest derivative of the
    order (measured 9e-12 for the curl, which is not zero term by term; div and Laplacian are round-off, 1e-15)."""
    m = rect_mesh(np.linspace(-0.01, 0.01, 17), np.linspace(-0.002, 0.002, 5), transform=lambda p: p + np.array([0.015, 0.004, 0.003]))
    K, img = stream_function_current(m), mirror_images("xz", signs=(-1.0, 1.0))
    X = np.array([[0.015, 0.0045, 0.0034], [0.02, 0.01, 0.02], [0.3, 0.2, 0.5], [0.012, 0.0031, 0.00301], [0.001, 0.004, 0.001]])
    r = dv.field_derivatives(dv.sheet_sources(m, K, img), X, order=ORDER, tol=1e-10, guard=0.0)
    sf = SheetField(m, img)
    B = sf.at_points(K, X)
    assert np.all(np.abs(r.B - B) < 1e-7 * np.abs(B).max(axis=1)[:, None])
    assert np.abs(r.B[3] - B[3]).max() < 1e-9 * np.abs(B[3]).max() and r.near[3] < 0.01 and r.dmin[3] == pytest.approx(1e-5, rel=1e-9)
    G, e = r.gradient(), 2e-6
    for c in range(3):
        fd = (sf.at_points(K, X[:3] + e * np.eye(3)[c]) - sf.at_points(K, X[:3] - e * np.eye(3)[c])) / (2 * e)
        assert np.all(np.abs(G[:3, :, c] - fd) < 1e-5 * np.abs(G[:3]).max(axis=(1, 2))[:, None])
    res = r.residuals()
    assert max(res["div"].max(), res["curl"].max(), res["laplace"].max()) < 1e-9
    # the symmetry itself: on the plane z = 0 (s = +1: no flux crosses it) Bz vanishes; on x = 0 (s = -1) By and Bz
    rs = dv.field_derivatives(dv.sheet_sources(m, K, img), np.array([[0.01, 0.003, 0.0], [0.0, 0.003, 0.002]]), order=2, tol=1e-10, guard=0.0)
    assert abs(rs.B[0, 2]) < 1e-12 * np.abs(rs.B[0]).max() and np.abs(rs.B[1, 1:]).max() < 1e-12 * np.abs(rs.B[1]).max()
    # the expansion evaluated at an offset of a tenth of the distance to the sheet is the field there (0.1^9 times a binomial)
    h = 0.1 * r.dmin[:, None] * np.array([0.6, -0.48, 0.64])
    assert np.all(np.abs(r.taylor(h) - sf.at_points(K, X + h))[:3] < 1e-6 * np.abs(B[:3]).max(axis=1)[:, None])  # at_points' rule again: 1e-7
    assert r.tensor(3).shape == (5, 3, 3, 3, 3) and np.allclose(r.tensor(3), r.tensor(3).transpose(0, 1, 3, 2, 4), rtol=0, atol=0)


def test_volume_conductor_real_and_complex():
    """A copper ball in a field ramp and at 50 Hz. Order 0 against ``tet3d.field`` within 10 sizes, where it is
    exact (1e-9; measured 6e-13); order 1 against its central difference; Maxwell on all orders outside the
    conductor to 1e-8 (the currents are solenoidal and closed: curl B = 0; measured 3e-14). The complex amplitudes
    give real and imaginary parts that are the two real evaluations."""
    p, t = delaunay_ball(0.02, 3)
    model = VolumeModel(TetMesh(p, t, 1.0 / 5.65e7))
    x = model.steady_ramp(dBdt=[2.0, 0.0, 1.0])
    X = np.array([[0.03, 0.02, 0.015], [0.0, 0.0, 0.0215], [0.05, -0.02, 0.1]])
    r = model.field_derivatives(x, X, order=ORDER, tol=1e-10, guard=0.0)
    B = model.field_at(x, X)
    np.testing.assert_allclose(r.B, B, rtol=0, atol=1e-9 * np.abs(B).max())
    G, e = r.gradient(), 1e-6
    for c in range(3):
        fd = (model.field_at(x, X + e * np.eye(3)[c]) - model.field_at(x, X - e * np.eye(3)[c])) / (2 * e)
        assert np.all(np.abs(G[:, :, c] - fd) < 1e-5 * np.abs(G).max(axis=(1, 2))[:, None])
    res = r.residuals()
    assert max(res["div"].max(), res["curl"].max(), res["laplace"].max()) < 1e-8
    xc = model.frequency(50.0, B=[0.0, 0.0, 1e-3])
    rc = model.field_derivatives(xc, X, order=3, tol=1e-10, B=[0.0, 0.0, 1e-3], guard=0.0)
    re, im = model.field_derivatives(xc.real, X, order=3, tol=1e-10, guard=0.0), model.field_derivatives(xc.imag, X, order=3, tol=1e-10, guard=0.0)
    np.testing.assert_allclose(rc.coef[:, :, 1:], re.coef[:, :, 1:] + 1j * im.coef[:, :, 1:], rtol=1e-12, atol=0)
    np.testing.assert_allclose(rc.B, model.field_at(xc, X, B=[0.0, 0.0, 1e-3]), rtol=0, atol=1e-9 * np.abs(rc.B).max())
    assert np.iscomplexobj(rc.cartesian()) and rc.cartesian().shape == (3, 3, 20)


def brute_iron_field(fe, st, X, sub=24):
    """B of the iron's boundary data by brute force: every boundary triangle in sub^2 pieces, each a point dipole
    phi n dS and a point charge q dS at its centroid. No reduction, no closed form."""
    phi = (st.psi[fe.bnodes] + st.u)[fe.tnode]
    lam = np.array([[(i + (1 + k) / 3) / sub, (j + (1 + k) / 3) / sub] for i in range(sub) for j in range(sub - i) for k in range(2 if j < sub - i - 1 else 1)])
    lam = np.column_stack([1 - lam.sum(axis=1), lam])  # (sub^2, 3) barycentric centroids of the pieces
    Y = np.einsum("sk,tkc->tsc", lam, fe.V).reshape(-1, 3)
    w = np.repeat(fe.area / sub**2, len(lam))
    mom = (np.einsum("sk,tk->ts", lam, phi)[:, :, None] * fe.n[:, None, :]).reshape(-1, 3) * w[:, None]
    q = np.repeat(st.q, len(lam)) * w
    out = np.zeros_like(X)
    for i, x in enumerate(X):
        r = x - Y
        d = np.linalg.norm(r, axis=1)
        # H = -grad [ (1 / 4 pi) sum mom . r / d^3 - (1 / 4 pi) sum q / d ]
        out[i] = (np.sum(3 * r * np.einsum("ij,ij->i", mom, r)[:, None] / d[:, None] ** 5 - mom / d[:, None] ** 3, axis=0) - np.sum(q[:, None] * r / d[:, None] ** 3, axis=0)) / (4 * np.pi)
    return MU0 * out


def test_iron_reaction_as_sheet_currents_and_charges():
    """The iron's field in the air, -grad (double layer of phi - single layer of q), computed as the field of the
    sheet current grad phi x n and of the charges q. A permeable sphere in a uniform field:
    * far (3 R, 4 R) it is ``Iron3D.field_at`` to 1e-7 (measured 2e-9: that one's 7-point rule);
    * 0.35 of an element from the surface it is the brute-force sum over 576 pieces per triangle to 1e-3 (the
      brute force's own error, which falls as the square of the pieces' size: 9.6e-4, 2.4e-4, 6.1e-5 with 144, 576
      and 2304 pieces), where ``field_at`` is 2.8 and 7.3 % off (its 7-point rule for the double layer:
      KNOWN_ISSUES);
    * the dipole 4 pi R^3 (mu_r - 1) / (mu_r + 2) H0 and its derivatives to order 8 at 3 R: 2.0 to 2.1 % in every
      order, the volume the inscribed polyhedron lacks (3 % allowed);
    * Maxwell on all orders to 1e-9 (measured 7e-15: grad phi x n is solenoidal because phi is continuous)."""
    R, mur, H0 = 0.05, 1000.0, 1e4
    fe = Iron3D(*delaunay_ball(R, n_shells=5), BHCurve.linear(mur))
    st = fe.solve(np.tile([0.0, 0.0, H0], (fe.nt, 1)))
    X = np.array([[0.0, 0.0, 3 * R], [4 * R, 0.01, 0.0], [0.03, 0.03, 0.035], [0.0, 0.03, 0.045]])
    r = dv.iron_field_derivatives(fe, st, X, order=ORDER, tol=1e-10, guard=0.0)
    B = fe.field_at(st, X)
    np.testing.assert_allclose(r.B[:2], B[:2], rtol=0, atol=1e-7 * np.abs(B[:2]).max())
    assert 0.3 < r.near[2] < 0.45 and 0.3 < r.near[3] < 0.45
    brute = brute_iron_field(fe, st, X[2:])
    np.testing.assert_allclose(r.B[2:], brute, rtol=0, atol=1e-3 * np.abs(brute).max())
    assert np.abs(B[2:] - brute).max() > 0.02 * np.abs(brute).max()
    res = r.residuals()
    assert max(res["div"].max(), res["curl"].max(), res["laplace"].max()) < 1e-9
    mom = 4 * np.pi * R**3 * (mur - 1) / (mur + 2) * H0
    assert_orders(r.cartesian()[0], dipole_derivatives(X[:1], np.array([0.0, 0.0, mom]))[0], 0.03)


def test_model_with_sheets_coil_iron_and_uniform_field(tmp_path):
    """``Model3D.field_derivatives`` is the sum ``field_at`` makes: sheets with a mirror, a coil, the iron's
    reaction and a uniform field, at order 0 to 1e-7 of the field (``field_at``'s rules); and into a run report,
    with the warning when points were refused."""
    img = mirror_images("z", signs=[1.0])
    m = rect_mesh(np.linspace(-0.01, 0.01, 9), np.linspace(-0.002, 0.002, 3), transform=lambda p: p + np.array([0.0, 0.0, 0.03]))
    p, t = box_tets(np.linspace(-0.01, 0.01, 4), np.linspace(-0.006, 0.006, 3), np.linspace(0.0, 0.008, 3))
    fe = Iron3D(p, t, BHCurve.linear(300.0), images=img)
    coil = circular_loop(0.04, center=(0.0, 0.0, 0.0), n=90)
    model = Model3D(m, Ohmic(1e-4), images=img, sources=[coil], iron=fe)
    x = np.zeros(model.N)
    x[: model.nT] = 50.0 * np.random.default_rng(1).normal(size=model.nT)
    Bu, cur = np.array([0.0, 0.0, 0.2]), np.array([150.0])
    st = fe.solve(model.iron_source(x, B=Bu, source_currents=cur))
    X = np.array([[0.0, 0.0, 0.07], [0.02, 0.01, 0.05], [0.004, 0.001, 0.0299]])
    r = model.field_derivatives(x, X, order=4, tol=1e-9, B=Bu, source_currents=cur, iron_state=st, guard=0.0)
    B = model.field_at(x, X, B=Bu, source_currents=cur, iron_state=st)
    np.testing.assert_allclose(r.B[:2], B[:2], rtol=0, atol=1e-7 * np.abs(B).max())
    assert r.info["triangles"] == 2 * (m.Ne + fe.nt) and r.info["segments"] == 90
    rep = RunReport("field_derivatives", "the field's derivatives at three points, one of them too near a sheet", path=tmp_path / "fd.html")
    with pytest.warns(UserWarning, match="refused"):
        rr = model.field_derivatives(x, X, order=4, tol=1e-9, B=Bu, source_currents=cur, iron_state=st)
    rr.report(rep)
    assert not rr.valid[2, 1:].any() and rr.valid[2, 0] and rr.valid[:2].all()


def test_sector_images_turn_the_current_with_the_geometry():
    """A sheet in one sector of four, the current changing sign from sector to sector (a quadrupole's symmetry):
    the images are rotated copies with the current turned and signed (``Images.T``). Order 0 against
    ``SheetField.at_points`` with the same images (1e-7: its 7-point rule); the field has the symmetry itself,
    B(g x) = -R B(x) for the quarter turn g, in every order (checked on B and on the gradient, 1e-11); and on
    the axis the field vanishes."""
    img = sector_images(4, antiperiodic=True)
    m = rect_mesh(np.linspace(-0.004, 0.004, 5), np.linspace(-0.01, 0.01, 9), transform=lambda p: np.column_stack([0.03 + 0.2 * p[:, 0], p[:, 0], p[:, 1]]))
    K = stream_function_current(m)
    Rq = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    X = np.array([[0.012, 0.004, 0.003], [0.05, 0.02, -0.004], [0.0, 0.0, 0.002]])
    r = dv.field_derivatives(dv.sheet_sources(m, K, img), np.vstack([X, X @ Rq.T]), order=3, tol=1e-10, guard=0.0, relative_to="sum")
    assert r.info["triangles"] == 4 * m.Ne
    B = SheetField(m, img).at_points(K, X[:2])
    assert np.all(np.abs(r.B[:2] - B) < 1e-7 * np.abs(B).max(axis=1)[:, None])
    scale = np.abs(r.B[:2]).max()
    np.testing.assert_allclose(r.B[3:5], -r.B[:2] @ Rq.T, rtol=0, atol=1e-11 * scale)
    G = r.gradient()
    np.testing.assert_allclose(G[3:5], -np.einsum("ab,nbc,dc->nad", Rq, G[:2], Rq), rtol=0, atol=1e-11 * np.abs(G[:2]).max())
    assert np.abs(r.B[2]).max() < 1e-11 * scale


# ----------------------------------------------------------------------------------------------- refusal
def test_points_on_and_near_the_sources_are_refused():
    """A point on a sheet, on a segment, inside a tetrahedron: NaN in every order, ``near`` = 0, counted. A point
    1.5 sizes from a sheet: orders 0 and 1 given, 2 and above NaN with the default guard (order k from k sizes);
    with guard=0 all given; with one number g, order k from g k sizes. The warning says how many and how near."""
    m = rect_mesh(np.linspace(0, 0.02, 9), np.linspace(0, 0.005, 3))
    h = m.diam.max()
    src = dv.sheet_sources(m, np.tile([1e4, 0.0, 0.0], (m.Ne, 1))) + dv.Sources().add_segments([0.0, 0.0, 0.05], [0.0, 0.1, 0.05], 10.0)
    p, t = box_tets(np.array([0.0, 0.01]), np.array([0.0, 0.01]), np.array([0.1, 0.11]))
    src = src + dv.Sources().add_tets(p[t], np.tile([0.0, 0.0, 1e6], (len(t), 1)))
    X = np.array([[0.0101, 0.0021, 0.0], [0.0, 0.03, 0.05], [0.0031, 0.0042, 0.1053], [0.01, 0.002, 1.5 * h], [0.01, 0.002, 0.03]])
    with pytest.warns(UserWarning, match=r"3 on an element") as rec:
        r = dv.field_derivatives(src, X, order=4, tol=1e-8)
    assert "order 0: 3" in str(rec[0].message) and "order 2: 4" in str(rec[0].message)
    assert not r.valid[:3].any() and np.isnan(r.coef[:3]).all() and np.all(r.near[:3] == 0.0) and np.all(r.dmin[:3] < 1e-12)
    assert list(r.valid[3]) == [True, True, False, False, False] and r.near[3] == pytest.approx(1.5, rel=1e-9) and r.dmin[3] == pytest.approx(1.5 * h, rel=1e-9)
    assert np.isfinite(r.coef[3, :, :4]).all() and np.isnan(r.coef[3, :, 4:]).all() and r.valid[4].all()
    assert r.info["refused"] == [3, 3, 4, 4, 4] and r.info["on_a_source"] == 3
    r0 = dv.field_derivatives(src, X[3:], order=4, tol=1e-8, guard=0.0)
    assert r0.valid.all() and np.isfinite(r0.coef).all()
    np.testing.assert_allclose(r0.coef[0, :, :4], r.coef[3, :, :4], rtol=1e-12, atol=0)
    with pytest.warns(UserWarning):
        assert list(dv.field_derivatives(src, X[3:4], order=4, tol=1e-8, guard=0.5).valid[0]) == [True, True, True, True, False]
    with pytest.raises(ValueError, match="guard needs 5 values"):
        dv.field_derivatives(src, X, order=4, guard=[0.0, 1.0])
    with pytest.raises(ValueError, match="method"):
        dv.field_derivatives(src, X, order=4, method="fft")


# ------------------------------------------------------------------------------- the tree, and the far-field seam
def mixed_sources():
    """720 triangles of a sphere with a smooth solenoidal current and a charge, 384 tetrahedra of a block with a
    current, a loop of 60 segments: every kind of element, 1164 of them."""
    p, f = icosphere(6)
    v = 0.05 * p[f]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    cen = v.mean(axis=1)
    src = dv.Sources().add_triangles(v, np.cross([0.3, 0.0, 1.0], n) * (1.0 + 4.0 * cen[:, :1]) * 1e4, 2e3 * cen[:, 2] / 0.05)
    pt, tt = box_tets(np.linspace(0.08, 0.12, 5), np.linspace(-0.02, 0.02, 5), np.linspace(-0.01, 0.03, 5))
    ct = pt[tt].mean(axis=1)
    src = src + dv.Sources().add_tets(pt[tt], np.column_stack([-(ct[:, 1]), ct[:, 0] - 0.1, 0.0 * ct[:, 0]]) * 1e8)
    return src + dv.coil_sources(circular_loop(0.09, center=(0.0, 0.0, -0.08), n=60), 800.0)


def order_errors(r, ref):
    """Per order the largest error of the coefficients over the points, relative to the largest coefficient of
    that order at the point; and the same divided by the point's cancellation."""
    e = np.stack([np.abs(r.coef[:, :, k * k : (k + 1) ** 2] - ref.coef[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2)) / np.abs(ref.coef[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2))
                  for k in range(r.order + 1)], axis=1)  # fmt: skip
    return e.max(axis=0), (e / ref.cancellation()).max(axis=0)


def test_tree_against_direct_per_order_and_tolerance():
    """The multipole tree against the direct sum (at 1e-11) on every kind of element, at
    80 points from 0.1 to 6 radii away, orders 0 to 8, with the tolerance relative to the SUM (one pass).
    * The statement of the tolerance: the error of an order is below 2 tol x (sum of the contributions in absolute
      value), i.e. relative to the order's largest coefficient below 2 tol x ``cancellation()``. Asserted with
      that factor 2 at tol = 1e-4, 1e-6, 1e-8 (measured 0.19 tol at worst: the bound is not sharp).
    * Plainly relative, it is within 30 tol in every order here (the cancellation is 2 to 2100 at these points,
      median 13; measured 18 tol at worst, order 8, and 0.06 tol for the field), and it falls with the tolerance: convergence against the order of the
      multipoles, which the tolerance sets.
    * The distances and the refusal of points are those of the direct sum, to round-off."""
    src = mixed_sources()
    rng = np.random.default_rng(5)
    d = rng.normal(size=(80, 3))
    X = d / np.linalg.norm(d, axis=1)[:, None] * rng.uniform(0.055, 0.3, size=80)[:, None]
    X = X[(np.abs(X - np.array([0.1, 0.0, 0.01])).max(axis=1) > 0.022)]  # not inside the block
    worst = {}
    ref = dv.field_derivatives(src, X, order=ORDER, tol=1e-11, guard=0.0)
    for tol in (1e-4, 1e-6, 1e-8):
        r = dv.field_derivatives(src, X, order=ORDER, tol=tol, guard=0.0, method="tree", relative_to="sum")
        plain, scaled = order_errors(r, ref)
        assert scaled.max() < 2.0 * tol, f"tol {tol}: {scaled / tol}"
        assert plain.max() < 30.0 * tol, f"tol {tol}: {plain / tol}"
        worst[tol] = plain.max()
        np.testing.assert_allclose(r.dmin, ref.dmin, rtol=1e-12)
        np.testing.assert_allclose(r.near, ref.near, rtol=1e-12)
        assert np.all(np.abs(np.log(r.sum_abs / ref.sum_abs)) < np.log(2.5))  # a far cell counts as one charge: measured 0.48 to 1.3
    assert worst[1e-8] < 0.03 * worst[1e-6] < 0.03**2 * worst[1e-4]
    with pytest.warns(UserWarning, match="refused"):
        rg, dg = dv.field_derivatives(src, X, order=4, tol=1e-6, method="tree"), dv.field_derivatives(src, X, order=4, tol=1e-6)
    np.testing.assert_array_equal(rg.valid, dg.valid)
    assert rg.info["tree"]["p"] == 16 and rg.info["tree"]["cells_per_point"] > 5 and rg.info["method"] == "tree"


@pytest.mark.parametrize("opt", [dict(p=8, leaf=4), dict(p=20, leaf=64), dict(p=12, leaf=1)])
def test_tree_settings_change_the_cost_not_the_result(opt):
    """Low multipole degree with small leaves, high degree with large ones, one element per leaf: the same result
    within the tolerance statement (2 tol x cancellation), because a cell that cannot meet it at its degree is
    opened, down to the elements themselves. Order 0 as well, where only the field is asked."""
    src = mixed_sources()
    X = np.array([[0.0, 0.0, 0.07], [0.15, 0.05, 0.02], [-0.3, 0.2, 0.1], [0.06, 0.0, -0.075], [0.0, 0.0, 0.0]])
    for order in (0, ORDER):
        ref = dv.field_derivatives(src, X, order=order, tol=1e-10, guard=0.0)
        r = dv.field_derivatives(src, X, order=order, tol=1e-7, guard=0.0, method="tree", tree=opt, relative_to="sum")
        assert order_errors(r, ref)[1].max() < 2e-7
    assert r.info["tree"]["p"] == opt["p"]


def test_far_field_of_point_sources_with_the_near_correction():
    """The seam for an outside far field: ``far=`` gets every element as point sources (7 per triangle, 27 per
    tetrahedron, 4 per segment) and returns their local expansions; the elements near each point are corrected by
    exact minus the same rule. With the reference ``point_sum`` in that place the result is the direct sum's to the
    tolerance statement (measured 0.04 tol), from 0.11 to 25 element sizes away; a far field that returns the wrong shape is an error."""
    src = mixed_sources()
    X = np.array([[0.0, 0.0, 0.0512], [0.15, 0.05, 0.02], [-0.3, 0.2, 0.1], [0.06, 0.0, -0.075], [0.125, 0.0, 0.01]])
    ref = dv.field_derivatives(src, X, order=ORDER, tol=1e-10, guard=0.0)
    seen = {}

    def far(Y, W, Xp, P):
        seen.update(points=len(Y), P=P)
        return dv.point_sum(Y, W, Xp, P)

    r = dv.field_derivatives(src, X, order=ORDER, tol=1e-8, guard=0.0, far=far)
    assert seen == dict(points=7 * 720 + 27 * 384 + 4 * 60, P=ORDER + 1) and r.info["far_point_sources"] == seen["points"]
    assert order_errors(r, ref)[1].max() < 2e-8 and r.sum_abs is None
    np.testing.assert_allclose(r.dmin, ref.dmin, rtol=1e-12)
    # without the correction the point sources alone are wrong near the elements: that is what the correction is for
    raw = dv._field_coefficients(dv.point_sum(*dv.point_sources(src), X, ORDER + 1))
    assert np.abs(raw[0, :, 0] - ref.coef[0, :, 0]).max() > 1e-3 * np.abs(ref.coef[0, :, 0]).max()
    with pytest.raises(ValueError, match="far= returned the shape"):
        dv.field_derivatives(src, X, order=2, far=lambda Y, W, Xp, P: np.zeros((len(Xp), 4, 3)))
    with pytest.raises(ValueError, match="cannot be combined"):
        dv.field_derivatives(src, X, order=2, far=far, method="tree")


def test_models_pass_the_method_through():
    """``VolumeModel.field_derivatives(method="tree")``, complex amplitudes included, against the direct sum."""
    p, t = delaunay_ball(0.02, 3)
    model = VolumeModel(TetMesh(p, t, 1.0 / 5.65e7))
    xc = model.frequency(50.0, B=[0.0, 0.0, 1e-3])
    X = np.array([[0.03, 0.02, 0.015], [0.05, -0.02, 0.1], [0.0, 0.0, 0.3]])
    a, b = model.field_derivatives(xc, X, order=5, tol=1e-9, guard=0.0), model.field_derivatives(xc, X, order=5, tol=1e-7, guard=0.0, method="tree")
    for part in (np.real, np.imag):
        assert np.abs(part(b.coef) - part(a.coef)).max() < 1e-6 * np.abs(part(a.coef)).max()
        for k in range(6):
            blk = slice(k * k, (k + 1) ** 2)
            assert np.abs(part(b.coef[:, :, blk]) - part(a.coef[:, :, blk])).max() < 1e-5 * np.abs(part(a.coef[:, :, blk])).max()


def test_tolerance_relative_to_each_derivative():
    """The default, relative_to="value": every order at every point within tol of ITS largest derivative, whatever
    cancels. On the mixed sources, 80 points, against the direct sum at 1e-12 (relative to the sum): at tol = 1e-6
    and 1e-8, direct and tree, the worst error of any order is below tol (measured 0.01 tol: the bound it works to
    is on the safe side by that much), where the one-pass tolerance of the sum leaves 18 tol at order 8. ``error_bound`` is what was asked or better
    wherever ``tolerance_not_reached`` counts nothing, and it bounds the measured error. The second pass is taken
    by the points that need it only."""
    src = mixed_sources()
    rng = np.random.default_rng(5)
    d = rng.normal(size=(80, 3))
    X = d / np.linalg.norm(d, axis=1)[:, None] * rng.uniform(0.055, 0.3, size=80)[:, None]
    X = X[(np.abs(X - np.array([0.1, 0.0, 0.01])).max(axis=1) > 0.022)]
    ref = dv.field_derivatives(src, X, order=ORDER, tol=1e-12, guard=0.0, relative_to="sum")
    size = dv._order_size(ref.coef, ORDER)
    for tol in (1e-6, 1e-8):
        for method in ("direct", "tree"):
            r = dv.field_derivatives(src, X, order=ORDER, tol=tol, guard=0.0, method=method)
            err = np.stack([np.abs(r.coef[:, :, k * k : (k + 1) ** 2] - ref.coef[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2)) for k in range(ORDER + 1)], axis=1) / size
            assert err.max() < tol, f"{method} at {tol}: {err.max(axis=0) / tol}"
            assert r.info["tolerance_not_reached"] == [0] * (ORDER + 1) and r.error_bound.max() <= tol and np.all(err <= r.error_bound + 1e-13)
            assert r.info["relative_to"] == "value" and 2 <= r.info["passes"] <= 3 and len(X) < r.info["point_evaluations"] <= 2 * len(X)
    one = dv.field_derivatives(src, X, order=ORDER, tol=1e-6, guard=0.0, method="tree", relative_to="sum")
    assert one.info["passes"] == 1 and one.error_bound.max() > 1e-6  # and it says so
    with pytest.raises(ValueError, match="relative_to"):
        dv.field_derivatives(src, X, order=2, relative_to="each")


def test_an_order_that_vanishes_has_no_relative_tolerance():
    """At the centre of a loop every odd derivative of B vanishes: the bound of those orders is infinite and they
    are counted as not reached, the even ones are within tol, and the values of the odd ones are zero to 1e-12 of
    the scale mu0 I k! / R^(k+1) of their order."""
    R, cur = 0.05, 100.0
    r = dv.field_derivatives(dv.coil_sources(circular_loop(R, n=96), cur), np.zeros((1, 3)), order=6, tol=1e-9)
    assert r.info["tolerance_not_reached"] == [0, 1, 0, 1, 0, 1, 0] and np.all(np.isinf(r.error_bound[0, 1::2])) and r.error_bound[0, ::2].max() <= 1e-9
    D, al = r.cartesian()[0], r.indices.sum(axis=1)
    for k in (1, 3, 5):
        assert np.abs(D[:, al == k]).max() < 1e-12 * 4e-7 * np.pi * cur * factorial(k) / R ** (k + 1)
    assert D[2, 0] == pytest.approx(4e-7 * np.pi * cur / (2 * R), rel=2e-4)  # the polygon of 96 sides with the circle's area


def test_the_field_of_segments_alone_is_taken_in_closed_form():
    """Order 0 of sources that are segments only (0.122.63, from a magnet study's timings: 136 times faster than
    the defaults were on 996 points and 14 510 segments). A loop of 240 segments, 1 kA, 40 points inside.

    - The default method is "auto" and takes "closed" here: B is ``Coil.B`` times the current (1e-15 T of
      13 mT), the direct sum's and the tree's to their own tolerance (1e-9 of the largest asked; 1.4e-11 and
      3e-12 measured).
    - What comes with it is what the direct sum gives: the distance to the nearest segment (1e-15 m), ``near``
      infinite off the segments, a point ON a segment refused (NaN, counted, a warning) and that segment left
      out. ``sum_abs`` is the sum of the segments' fields in absolute value, at least |B|; ``error_bound`` the
      round-off their cancellation leaves, below 1e-13 here, so no point misses the tolerance.
    - A complex current gives the two parts. A uniform field is added.
    - "auto" is the direct sum for any order above 0, and for triangles; "closed" asked for there is refused."""
    coil = circular_loop(0.05, n=240)
    X = np.random.default_rng(0).uniform(-0.03, 0.03, (40, 3))
    src = dv.coil_sources(coil, 1000.0)
    a = dv.field_derivatives(src, X, order=0)
    d = dv.field_derivatives(src, X, order=0, method="direct")
    t = dv.field_derivatives(src, X, order=0, method="tree")
    big = np.abs(d.B).max()
    assert a.info["method"] == "closed" and d.info["method"] == "direct" and a.info["passes"] == 1 and a.info["kernel_evaluations"] == 40 * 240
    np.testing.assert_allclose(a.B, 1000.0 * coil.B(X), atol=1e-15)
    np.testing.assert_allclose(a.B, d.B, atol=1e-9 * big)
    np.testing.assert_allclose(a.B, t.B, atol=1e-9 * big)
    np.testing.assert_allclose(a.dmin, d.dmin, atol=1e-15)
    assert np.all(np.isinf(a.near)) and a.valid.all() and a.coef.shape == (40, 3, 1) and a.sum_abs.shape == (40, 1)
    assert np.all(a.sum_abs[:, 0] >= np.abs(a.B).max(axis=1)) and a.error_bound.max() < 1e-13 and a.info["tolerance_not_reached"] == [0]
    on = np.vstack([X[:2], 0.5 * (coil.S0[5] + coil.S1[5])])
    with pytest.warns(UserWarning):
        r = dv.field_derivatives(src, on, order=0)
    assert np.all(np.isnan(r.B[2])) and r.valid.ravel().tolist() == [True, True, False] and r.info["on_a_source"] == 1 and r.info["refused"] == [1] and r.near[2] == 0.0
    np.testing.assert_allclose(r.B[:2], a.B[:2], atol=1e-18)
    cx = dv.Sources().add_segments(coil.S0, coil.S1, (1000.0 - 500.0j) * coil.I).add_uniform([0.0, 0.1, 0.0])
    c = dv.field_derivatives(cx, X, order=0)
    np.testing.assert_allclose(c.B, (1.0 - 0.5j) * a.B + np.array([0.0, 0.1, 0.0]), atol=1e-15)
    assert dv.field_derivatives(src, X[:3], order=1).info["method"] == "direct"
    tri = dv.Sources().add_triangles(np.array([[[0.0, 0.0, 0.1], [0.01, 0.0, 0.1], [0.0, 0.01, 0.1]]]), c=np.array([[1.0, 0.0, 0.0]]))
    assert dv.field_derivatives(tri, X[:3], order=0).info["method"] == "direct"
    for bad in (dict(sources=src, order=1), dict(sources=tri, order=0), dict(sources=src + tri, order=0)):
        with pytest.raises(ValueError, match="closed"):
            dv.field_derivatives(X=X[:3], method="closed", **bad)


def test_the_field_on_a_conductor_of_segments_without_the_segments_own():
    """``Coil.B`` is the closed form of B alone and equals the B that comes with A (``segment_AB``, 1e-18 T).
    ``field_on_segments`` gives the field at the middle of every segment from all the others: on a loop of 240
    segments the same at each (1e-15 of it), along the axis, 12.99 mT for 1 kA on 50 mm (the curvature's field,
    mu0 I / (4 pi rho) (ln(8 rho / ds) + 0.78)); with ``own`` only those segments'."""
    from rebco_ai.kernels.segments import field_on_segments, segment_AB

    coil = circular_loop(0.05, n=240)
    X = np.random.default_rng(1).uniform(-0.03, 0.03, (20, 3))
    np.testing.assert_allclose(coil.B(X), segment_AB(coil.S0, coil.S1, coil.I, np.ascontiguousarray(X), True)[1], atol=1e-18)
    at, B = field_on_segments(coil.S0, coil.S1, 1000.0 * coil.I)
    np.testing.assert_allclose(at, 0.5 * (coil.S0 + coil.S1), atol=0.0)
    ds = 2.0 * np.pi * 0.05 / 240
    assert np.ptp(B[:, 2]) < 1e-14 and np.abs(B[:, :2]).max() < 1e-15
    assert B[0, 2] == pytest.approx(12.986e-3, abs=2e-6) and B[0, 2] == pytest.approx(1e-7 * 1000.0 / 0.05 * (np.log(8.0 * 0.05 / ds) + 0.78), rel=2e-3)
    at3, B3 = field_on_segments(coil.S0, coil.S1, 1000.0 * coil.I, own=[3, 7, 100])
    np.testing.assert_allclose(B3, B[[3, 7, 100]], atol=1e-18)
    assert at3.shape == (3, 3)


def test_a_tree_kept_between_calls_gives_the_fresh_trees_numbers():
    """``KeptTree`` (0.122.64): the tree of ``method="tree"`` built once and reused for other densities on the
    same elements, as the steps of a transient are. Every kind of element (720 triangles, 384 tetrahedra, 60
    segments), 12 points, orders 0 to 4.

    - The first call builds it; a call with other densities on the same elements reuses it, and so does one with
      the same densities. Each result is the fresh tree's to round-off (1e-12 of each coefficient's largest
      asked; equal bit for bit on the Mac, which another processor's arithmetic need not repeat, the moments
      being summed in another routine), and ``info["tree"]["kept"]`` says so.
    - Other elements (the triangles moved by 1 um), or other settings of the tree, build it anew, again with the
      fresh tree's numbers.
    - A complex source keeps a tree for each part: two built, then two reused.
    - A tree built without the unit moments gives the same numbers after ``set_densities`` (it integrates
      again). Anything but a ``KeptTree`` for ``keep`` is refused."""
    base = mixed_sources()
    X = np.random.default_rng(5).normal(size=(12, 3)) * 0.05 + np.array([0.3, 0.1, 0.2])

    def with_densities(f, shift=0.0):
        s = dv.Sources().add_triangles(base.tri_v + shift, base.tri_c * f, base.tri_q * (2.0 - f)).add_tets(base.tet_v, base.tet_c * (1.0 + f))
        return s.add_segments(base.seg_v[:, 0], base.seg_v[:, 1], base.seg_i * f**2)

    keep = dv.KeptTree()
    for step, (f, shift, built, reused) in enumerate(((1.0, 0.0, 1, 0), (0.6, 0.0, 1, 1), (0.6, 0.0, 1, 2), (0.3, 1e-6, 2, 2), (0.3, 1e-6, 2, 3))):
        src = with_densities(f, shift)
        kept = dv.field_derivatives(src, X, order=4, method="tree", keep=keep)
        fresh = dv.field_derivatives(src, X, order=4, method="tree")
        assert np.all(np.abs(kept.coef - fresh.coef).max(axis=(0, 1)) <= 1e-12 * np.abs(fresh.coef).max(axis=(0, 1)))
        assert (keep.built, keep.reused) == (built, reused) and kept.info["tree"]["kept"] and not fresh.info["tree"]["kept"]
    assert keep.megabytes() > fresh.info["tree"]["megabytes"]
    other = dv.field_derivatives(src, X, order=4, method="tree", keep=keep, tree=dict(p=12))
    assert keep.built == 3
    ref = dv.field_derivatives(src, X, order=4, method="tree", tree=dict(p=12)).coef
    assert np.all(np.abs(other.coef - ref).max(axis=(0, 1)) <= 1e-12 * np.abs(ref).max(axis=(0, 1)))
    cplx, kc = dv.Sources().add_segments(base.seg_v[:, 0], base.seg_v[:, 1], base.seg_i * (1.0 - 0.5j)), dv.KeptTree()
    a = dv.field_derivatives(cplx, X, order=2, method="tree", keep=kc)
    b = dv.field_derivatives(cplx, X, order=2, method="tree", keep=kc)
    assert (kc.built, kc.reused) == (2, 2) and np.array_equal(a.coef, b.coef)
    ref = dv.field_derivatives(cplx, X, order=2, method="tree").coef
    assert np.all(np.abs(a.coef - ref).max(axis=(0, 1)) <= 1e-12 * np.abs(ref).max(axis=(0, 1)))
    from rebco_ai.em3d.fieldtree import FieldTree

    t = FieldTree(dv._arrays(with_densities(1.0), False))
    t.set_densities(dv._arrays(with_densities(0.6), False))
    assert np.array_equal(t.M, FieldTree(dv._arrays(with_densities(0.6), False)).M) and t.U is None
    with pytest.raises(ValueError, match="KeptTree"):
        dv.field_derivatives(base, X, order=0, method="tree", keep={})


def test_auto_takes_the_tree_for_many_points_on_many_triangles():
    """``method="auto"`` (0.122.64): the tree from ``TREE_POINTS`` points on ``TREE_ELEMENTS`` triangles and
    tetrahedra, the direct sum below either and with ``far=``. 2880 triangles of a sphere with a current and a
    charge, 500 points outside, order 2: "tree" is taken and gives the direct sum's numbers to the tolerance
    (each order's error below 1e-8 of its largest coefficient at the point); with 499 points, or with 720
    triangles, "direct"."""
    p, f = icosphere(12)
    v = 0.05 * p[f]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    cen = v.mean(axis=1)
    src = dv.Sources().add_triangles(v, np.cross([0.3, 0.0, 1.0], n) * (1.0 + 4.0 * cen[:, :1]) * 1e4, 2e3 * cen[:, 2] / 0.05)
    assert len(v) >= dv.TREE_ELEMENTS
    u = np.random.default_rng(7).normal(size=(dv.TREE_POINTS, 3))
    X = u / np.linalg.norm(u, axis=1)[:, None] * np.random.default_rng(8).uniform(0.08, 0.2, (dv.TREE_POINTS, 1))
    auto = dv.field_derivatives(src, X, order=2)
    ref = dv.field_derivatives(src, X, order=2, method="direct", tol=1e-11)
    assert auto.info["method"] == "tree" and order_errors(auto, ref)[0].max() < 1e-8
    assert dv.field_derivatives(src, X[:-1], order=0).info["method"] == "direct"
    assert dv.field_derivatives(mixed_sources(), X, order=0).info["method"] == "direct"
    assert dv.field_derivatives(src, X, order=0, far=dv.point_sum).info["method"].startswith("far=")
