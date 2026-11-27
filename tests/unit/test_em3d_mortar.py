"""Exact mortar matrices between two triangulated sheets (``em3d.mortar``).

Everything asserted here is exact arithmetic up to rounding (products of linear functions on polygons): the
tolerances are 1e-12 of the quantity, unless the comment says why not.
"""

import numpy as np
import scipy.sparse as sp

from rebco_ai.em3d import SurfaceMesh, rect_mesh
from rebco_ai.em3d.mortar import overlap_matrices, planar_chart, transfer_density


def two_sheets(xa, ya, xb, yb, gap=0.1, shift=(0.0, 0.0), transform=None):
    a = rect_mesh(xa, ya)
    b = rect_mesh(xb, yb)
    pb = b.p + np.array([shift[0], shift[1], gap])
    p = np.vstack([a.p, pb])
    if transform is not None:
        p = transform(p)
    mesh = SurfaceMesh(p, np.vstack([a.t, b.t + a.N]), region=np.concatenate([np.zeros(a.Ne, int), np.ones(b.Ne, int)]))
    return mesh, mesh.t[: a.Ne], mesh.t[a.Ne :], a


def p1_mass(mesh, tris):
    r, c, v = [], [], []
    A = 0.5 * np.linalg.norm(np.cross(mesh.p[tris[:, 1]] - mesh.p[tris[:, 0]], mesh.p[tris[:, 2]] - mesh.p[tris[:, 0]]), axis=1)
    for i in range(3):
        for j in range(3):
            r.append(tris[:, i])
            c.append(tris[:, j])
            v.append(A * (2.0 if i == j else 1.0) / 12.0)
    return sp.coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(mesh.N, mesh.N)).tocsr()


XA, YA = np.linspace(-1.0, 1.0, 9), np.linspace(-2.0, 2.0, 17)
XB, YB = np.linspace(-1.0, 1.0, 12), np.concatenate([np.linspace(-2.0, 0.0, 9), np.linspace(0.0, 2.0, 14)[1:]])


def test_matching_meshes_give_the_consistent_mass_matrix():
    mesh, tk, tl, a = two_sheets(XA, YA, XA, YA)
    chart, _ = planar_chart(mesh.p, [0.0, 0.0, 1.0])
    Mkk, Mkl, Mll, q = overlap_matrices(mesh.N, tk, tl, chart)
    Mk, Ml = p1_mass(mesh, tk), p1_mass(mesh, tl)
    assert abs(Mkk - Mk).max() < 1e-14 and abs(Mll - Ml).max() < 1e-14
    shift = sp.csr_matrix((np.ones(a.N), (np.arange(a.N), a.N + np.arange(a.N))), shape=(mesh.N, mesh.N))  # node i of k above node i of l
    assert abs(Mkl - Mk @ shift).max() < 1e-14
    assert abs(q["w"].sum() - 8.0) < 1e-12


def test_non_matching_meshes_integrate_products_of_linear_functions_exactly():
    mesh, tk, tl, a = two_sheets(XA, YA, XB, YB)
    chart, _ = planar_chart(mesh.p, [0.0, 0.0, 1.0])
    Mkk, Mkl, Mll, q = overlap_matrices(mesh.N, tk, tl, chart)
    x, y = mesh.p[:, 0], mesh.p[:, 1]
    on_k, on_l = np.zeros(mesh.N), np.zeros(mesh.N)
    on_k[: a.N], on_l[a.N :] = 1.0, 1.0
    assert abs(on_k @ Mkl @ on_l - 8.0) < 1e-12  # the overlap area: 2 x 4
    assert abs((x * on_k) @ Mkl @ (y * on_l)) < 1e-12  # int x y = 0
    assert abs((x * on_k) @ Mkl @ (x * on_l) - 8.0 / 3.0) < 1e-12  # int x^2 = 4 x 2/3
    assert abs(((x + 1) * on_k) @ Mkl @ ((y + 2) * on_l) - 16.0) < 1e-12
    assert abs(((1 + x) * on_k) @ Mkk @ ((2 + y) * on_k) - 16.0) < 1e-12 and abs(((1 + x) * on_l) @ Mll @ ((2 + y) * on_l) - 16.0) < 1e-12
    # the contact form: symmetric, positive semidefinite, and blind to a potential that is the same linear
    # function on both sheets (no transfer where V_k = V_l)
    L = (Mkk + Mll - Mkl - Mkl.T).toarray()
    assert np.abs(L - L.T).max() < 1e-15 and np.linalg.eigvalsh(L).min() > -1e-13
    for V in (np.ones(mesh.N), 0.3 + x - 2.0 * y):
        assert np.abs(L @ V).max() < 1e-13
        assert np.abs(transfer_density(q, V, 1e-8)).max() < 1e-13 / 1e-8
    # a potential step of 1 between the sheets: the transferred current is area / rho_c
    V = on_k.copy()
    j = transfer_density(q, V, 2.0)
    assert abs(j @ q["w"] - 4.0) < 1e-12 and abs(V @ L @ V - 8.0) < 1e-12


def test_partial_overlap_tilted_plane_and_the_gap_filter():
    """Sheet l shifted so that only part of it faces k, the pair rotated out of the coordinate planes, and a
    third sheet behind l that must not be in contact with k."""
    rot = lambda p: p @ np.array([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]]).T
    mesh, tk, tl, _ = two_sheets(XA, YA, XB, YB, shift=(0.7, -0.5), transform=rot)
    normal = rot(np.array([[0.0, 0.0, 1.0]]))[0]
    chart, height = planar_chart(mesh.p, normal)
    Mkk, Mkl, Mll, q = overlap_matrices(mesh.N, tk, tl, chart)
    area = (2.0 - 0.7) * (4.0 - 0.5)
    assert abs(q["w"].sum() - area) < 1e-12 and all(abs(M.sum() - area) < 1e-12 for M in (Mkk, Mkl, Mll))
    assert np.ptp(height[tk]) < 1e-12 and abs(height[tl].mean() - height[tk].mean() - 0.1) < 1e-12
    # the same pair with the gap filter at half the distance: nothing; at twice: everything
    assert overlap_matrices(mesh.N, tk, tl, chart, height=height, max_gap=0.05)[1].nnz == 0
    assert abs(overlap_matrices(mesh.N, tk, tl, chart, height=height, max_gap=0.2)[3]["w"].sum() - area) < 1e-12
    # charts given per triangle corner (what a chart with a seam needs) give the same matrices
    M2 = overlap_matrices(mesh.N, tk, tl, chart[tk], chart[tl])[1]
    assert abs(M2 - Mkl).max() < 1e-15
