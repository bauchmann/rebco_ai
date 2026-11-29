"""The measurements behind ``em3d.derivatives``: run it to reproduce the numbers quoted in the module,
DECISIONS D33, KNOWN_ISSUES and PERFORMANCE.

    python field_derivatives_convergence.py rules     the error constants of the point rules (C_TRI7, C_TET27, C_TET64)
    python field_derivatives_convergence.py edges     the edge integrals against their tolerance, near and far
    python field_derivatives_convergence.py sphere    the discretisation: orders 0 to 8 near a triangulated sphere

One thread is enough; nothing here takes more than a minute.
"""

import sys
import time
from math import comb

import numpy as np
from scipy.spatial import ConvexHull

from rebco_ai.em3d import derivatives as dv
from rebco_ai.kernels import local3d, solid
from rebco_ai.kernels.tet3d import tet_rule
from rebco_ai.kernels.tri3d import DUNAVANT7

P = 10
np.set_printoptions(linewidth=220, formatter=dict(float=lambda v: f"{v:.1e}"))


def per_degree(a, b):
    return np.array([np.abs(a[solid.ncx(n - 1) : solid.ncx(n)] - b[solid.ncx(n - 1) : solid.ncx(n)]).max() / np.abs(b[solid.ncx(n - 1) : solid.ncx(n)]).max() for n in range(P + 1)])


def rules():
    """err(degree n, eta sizes) = c C(n + m + 1, m + 1) eta^-(m+1) for a rule of degree m: c per degree, the worst of
    random elements and directions. The reference is the edge method, whose degrees 0 and 1 lose digits far away
    (closed forms): read c from the degrees 4 and above."""
    rng = np.random.default_rng(1)
    print("triangles, 7-point rule of degree 5: c per degree")
    for eta in (5, 10, 20, 40):
        worst = np.zeros(P + 1)
        for _ in range(40):
            v = rng.normal(size=(3, 3))
            h = max(np.linalg.norm(v[i] - v[j]) for i in range(3) for j in range(i))
            d = rng.normal(size=3)
            x0 = v.mean(0) + eta * h * d / np.linalg.norm(d)
            area = 0.5 * np.linalg.norm(np.cross(v[1] - v[0], v[2] - v[0]))
            q = area * DUNAVANT7[:, 3] @ solid.irregular(DUNAVANT7[:, :3] @ v - x0, P)
            worst = np.maximum(worst, per_degree(q, local3d.triangle_local(x0, v, P, 1e-13)))
        print(f"  eta {eta:3d}", worst * eta**6 / np.array([comb(n + 6, 6) for n in range(P + 1)]))
    for nr, m in ((3, 5), (4, 7)):
        B, w = tet_rule(nr)
        print(f"tetrahedra, {nr**3}-point rule of degree {m}: c per degree")
        for eta in (5, 10, 20):
            worst = np.zeros(P + 1)
            for _ in range(20):
                v = rng.normal(size=(4, 3))
                h = max(np.linalg.norm(v[i] - v[j]) for i in range(4) for j in range(i))
                d = rng.normal(size=3)
                x0 = v.mean(0) + eta * h * d / np.linalg.norm(d)
                q = abs(np.linalg.det(v[1:] - v[0])) / 6 * w @ solid.irregular(B @ v - x0, P)
                worst = np.maximum(worst, per_degree(q, local3d.tet_local(x0, v, P, 1e-13)))
            print(f"  eta {eta:3d}", worst * eta ** (m + 1) / np.array([comb(n + m + 1, m + 1) for n in range(P + 1)]))


def edges():
    """The triangle's expansion at tolerances 1e-4 to 1e-12 against 1e-14, per degree, from 0.01 to 1000 sizes."""
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.3, 0.8, 0.2]])
    n = np.cross(v[1] - v[0], v[2] - v[0])
    n /= np.linalg.norm(n)
    for d in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        x0 = v.mean(0) + d * (0.6 * n + 0.8 * (v[1] - v[0]) / np.linalg.norm(v[1] - v[0]))
        best = local3d.triangle_local(x0, v, P, 1e-14)
        for tol in (1e-4, 1e-8, 1e-12):
            print(f"d {d:7.2f} tol {tol:.0e}", per_degree(local3d.triangle_local(x0, v, P, tol), best))


def icosphere(n):
    t = (1 + 5**0.5) / 2
    p = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    pts = [(i * p[a] + j * p[b] + (n - i - j) * p[c]) / n for a, b, c in ConvexHull(p).simplices for i in range(n + 1) for j in range(n + 1 - i)]
    pts = np.unique(np.round(np.array(pts), 9), axis=0)
    pts /= np.linalg.norm(pts, axis=1)[:, None]
    f = ConvexHull(pts).simplices
    v = pts[f]
    flip = np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v.mean(1)) < 0
    f[flip] = f[flip][:, ::-1]
    return pts, f


def sphere(order=8):
    """K = z^ x n on a unit sphere of flat triangles against the dipole of the polyhedron's volume: the median
    over 40 points of the error of each order, relative to the largest derivative of that order, at d element
    sizes (mean longest edge h) from the surface."""
    for n in (6, 12, 24):
        p, f = icosphere(n)
        v = p[f]
        nrm = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        h = np.max(np.linalg.norm(v - np.roll(v, 1, axis=1), axis=2), axis=1).mean()
        src = dv.Sources().add_triangles(v, np.cross([0, 0, 1.0], nrm))
        vol = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6
        print(f"{len(f)} triangles, h = {h:.3f} R, volume {vol / (4 / 3 * np.pi) - 1:+.2%}")
        rng = np.random.default_rng(3)
        for ratio in (0.5, 1, 2, 3, 4, 6, 8, 12):
            d = rng.normal(size=(40, 3))
            X = d / np.linalg.norm(d, axis=1)[:, None] * (1 + ratio * h)
            t0 = time.time()
            r = dv.field_derivatives(src, X, order=order, tol=1e-9, guard=0.0)
            el = time.time() - t0
            # the dipole: psi = -(m / 4 pi) d/dz (1 / r), B = -mu0 grad psi
            L = solid.irregular(-X, order + 2)
            ex = dv.MU0 * vol / (4 * np.pi) * np.moveaxis(solid.to_real(solid.grad(solid.dz(L))), 0, 1)
            err = [np.median(np.abs(r.coef[:, :, k * k : (k + 1) ** 2] - ex[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2)) / np.abs(ex[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2))) for k in range(order + 1)]
            print(f"  d/h {ratio:5.1f}", np.array(err), f"{el:.2f} s, {r.info['kernel_evaluations'] / len(f) / 40:.0f} kernel evaluations per pair")


if __name__ == "__main__":
    dict(rules=rules, edges=edges, sphere=sphere)[sys.argv[1] if len(sys.argv) > 1 else "sphere"]()
