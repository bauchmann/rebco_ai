"""The trees behind the 3D field paths that were direct sums until 0.85.0 (``em3d.field.PointTree``):
``SheetField.at_points``, ``TetField`` (the volume conductor's field) and ``IronFieldTree`` (the iron's field
operator). The references are the direct sums they replace, which stay available: ``at_points(method="direct")``,
``tet3d.field`` and the dense ``Iron3D.field_operator``. Tolerances are the measured errors with a margin of
two to five; each is stated where it is asserted.
"""

import numpy as np
import pytest
from test_em3d_field import CASES, smooth_current

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.em3d.field import PointTree, SheetField, TetField, _direct
from rebco_ai.em3d.iron import Iron3D, IronFieldTree
from rebco_ai.em3d.operators import Images
from rebco_ai.em3d.volume import TetMesh, box_tets, delaunay_ball
from rebco_ai.kernels import tet3d, tri3d
from rebco_ai.linalg.hmat_point import mirror_images
from rebco_ai.materials.bh import BHCurve
from rebco_ai.materials.critical_current import KcConst


def test_point_tree_against_the_direct_sums():
    """Currents and charges with dipoles on random sources in a box, theta 0.05: below 1e-6 of
    the largest value."""
    rng = np.random.default_rng(3)
    Y, X = rng.uniform(-1, 1, (4000, 3)), rng.uniform(-2, 2, (500, 3))
    C, q, P = rng.normal(size=(4000, 3)), rng.normal(size=4000), rng.normal(size=(4000, 3))
    tree = PointTree(Y, leaf=16)
    ref = _direct(X, Y, C)
    assert np.abs(tree.cross(C, X, 0.05) - ref).max() < 1e-6 * np.abs(ref).max()
    r = X[:, None, :] - Y[None, :, :]
    d = np.linalg.norm(r, axis=2)
    pr = np.einsum("ijc,jc->ij", r, P)
    E = np.einsum("ij,ijc->ic", q[None, :] / d**3, r) + np.einsum("ij,ijc->ic", 3.0 * pr / d**5, r) - np.einsum("ij,jc->ic", 1.0 / d**3, P)
    assert np.abs(tree.scalar(q, P, X, 0.05) - E).max() < 1e-6 * np.abs(E).max()


def exact_at_points(mesh, images, K, X):
    """B at the points X as the sum of the exact field of every triangle of every image."""
    img, v = Images(images), [mesh.p[mesh.t[:, k]] for k in range(3)]
    I, J = np.divmod(np.arange(len(X) * mesh.Ne), mesh.Ne)
    B = np.zeros((len(X), 3))
    for m in range(img.n):
        con = -np.cross(K[J] @ img.T[m].T, tri3d.potential_gradient(X[I], *(vk[J] @ img.R[m].T + img.t[m] for vk in v)))
        for k in range(3):
            B[:, k] += np.bincount(I, weights=con[:, k], minlength=len(X))
    return MU0 / (4.0 * np.pi) * B


@pytest.mark.parametrize("name", list(CASES))
def test_sheet_field_at_points_by_the_tree_against_the_direct_sum(name):
    """Points everywhere round the sheet and within 0.01 of a centroid (a twentieth of a triangle), with images:
    the tree (points_theta 0.05) is the direct sum to 1.4e-8 to 4.3e-8 of the largest field; the near pairs, kept per point
    set, give the same on the second call; few points take the direct sum."""
    make, images = CASES[name]
    mesh = make()
    K = smooth_current(mesh)
    rng = np.random.default_rng(1)
    X = np.vstack([rng.uniform(mesh.p.min(0) - 0.5, mesh.p.max(0) + 0.5, (600, 3)), mesh.cent[:200] + rng.normal(scale=0.01, size=(200, 3)),
                   mesh.cent[200:260] + 1e-6 * mesh.n[200:260]])  # fmt: skip
    f = SheetField(mesh, images)
    ref = f.at_points(K, X, method="direct")
    tree = f.at_points(K, X, method="tree")
    assert np.abs(tree[:800] - ref[:800]).max() < 1e-7 * np.abs(ref).max()  # measured 1.4e-8 (flat) to 4.3e-8 (periodic)
    # 1e-6 off the sheet, over the 7-point rule's centroid point: both sums cancel a point term 1e12 times the
    # field, and are 1.3e-6 to 1.9e-6 (tree) and 2e-6 to 5e-6 (direct) off the exact field there (measured)
    exact = exact_at_points(mesh, images, K, X[800:])
    assert np.abs(tree[800:] - exact).max() < 5e-6 * np.abs(exact).max()
    assert np.array_equal(f.at_points(K, X, method="tree"), tree)
    assert np.array_equal(f.at_points(K, X[:5]), f.at_points(K, X[:5], method="direct"))
    with pytest.raises(ValueError, match="method"):
        f.at_points(K, X, method="fmm")


@pytest.mark.parametrize("thin", [False, True])
def test_tet_field_against_the_exact_direct_sum(thin):
    """Points far, near, at centroids and near nodes, inside the conductor too: the defaults (8 points, near_factor
    4, theta 0.05) are 2.2e-7 to 2.3e-7 of the largest field (measured); one point at the centroid is its own
    quadrupole, 2e-4 at near_factor 4 (the sheet field's at_centroids is 2e-4 to 3e-4)."""
    z = np.linspace(0.0, 1e-3, 2) if thin else np.linspace(0.0, 0.01, 4)
    p, t = box_tets(np.linspace(0.0, 0.06, 13), np.linspace(0.0, 0.05, 11), z)
    rng = np.random.default_rng(0)
    cen = p[t].mean(1)
    J = np.column_stack([np.sin(40 * cen[:, 1]), np.cos(30 * cen[:, 0]), 0.2 * np.sin(50 * cen[:, 2])]) + 0.3 * rng.standard_normal((len(t), 3))
    X = np.vstack([rng.uniform([-0.02, -0.02, -0.02], [0.08, 0.07, 0.03], (400, 3)), cen[:200] + rng.normal(scale=1e-3, size=(200, 3)), cen[200:260],
                   p[:60] + 1e-4 * rng.normal(size=(60, 3))])  # fmt: skip
    ref = tet3d.field(p, t, J, X)
    scale = np.abs(ref).max()
    assert np.abs(TetField(p, t).at(J, X) - ref).max() < 2e-6 * scale
    assert np.abs(TetField(p, t, far_points=1, near_factor=4.0).at(J, X) - ref).max() < 6e-4 * scale
    with pytest.raises(ValueError, match="far_points"):
        TetField(p, t, far_points=4)


def test_model_volume_field_by_the_tree():
    """``Model3D.volume_field``: a strip 1 mm over a 0.5 mm plate, tree against direct sum at the strip's
    centroids: 2.6e-7 of the largest field (measured)."""
    strip = rect_mesh(2e-3 * np.sin(0.5 * np.pi * np.linspace(-1, 1, 9)), np.linspace(-6e-3, 6e-3, 13), transform=lambda p: p + np.array([0.0, 0.0, 1e-3]))
    vol = TetMesh(*box_tets(np.linspace(-4e-3, 4e-3, 9), np.linspace(-8e-3, 8e-3, 11), np.linspace(-5e-4, 0.0, 2)), 2e-9)
    m = Model3D(strip, PowerLaw(KcConst(2e4), n=25.0), volume=vol)
    x = np.random.default_rng(2).normal(size=m.N)
    m.volume_field = "direct"
    ref = m._volume_field(x, strip.cent)
    m.volume_field = "tree"
    assert np.abs(m._volume_field(x, strip.cent) - ref).max() < 3e-6 * np.abs(ref).max()
    m.volume_field = "fast"
    with pytest.raises(ValueError, match="volume_field"):
        m._volume_field(x, strip.cent)


def test_iron_field_operator_as_a_tree_against_the_dense_one():
    """A ball, points from 0.2 % of its radius off the surface to six radii: the tree (theta 0.05, exact single
    layer within 2 edges) is the dense operator in float64 to 2.9e-9 of the largest field (measured), below the
    float32 the dense operator is stored in (1.2e-7); "auto" is dense below dense_bytes."""
    R = 0.05
    fe = Iron3D(*delaunay_ball(R, n_shells=4), BHCurve.linear(500.0))
    st = fe.solve(lambda X: np.tile([2e3, 0.0, 1e4], (len(X), 1)) + 1e4 * np.column_stack([X[:, 1], X[:, 2], X[:, 0]]) / R)
    rng = np.random.default_rng(0)
    d = rng.normal(size=(900, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    X = d * np.concatenate([R * (1.0 + rng.uniform(0.002, 0.05, 300)), R * rng.uniform(1.05, 1.5, 300), R * rng.uniform(1.5, 6, 300)])[:, None]
    ref = fe.field_from(fe.field_operator(X, dtype=np.float64), st)
    op = fe.field_operator(X, method="tree")
    assert isinstance(op, IronFieldTree) and op.n_near > 0
    assert np.abs(fe.field_from(op, st) - ref).max() < 1e-8 * np.abs(ref).max()
    assert isinstance(fe.field_operator(X, method="auto", dense_bytes=1e3), IronFieldTree)
    assert isinstance(fe.field_operator(X, method="auto"), tuple)


@pytest.mark.parametrize("planes, signs", [("x", [1.0]), ("xy", [-1.0, 1.0])])
def test_iron_field_tree_with_mirror_images(planes, signs):
    """A brick meshed as a half or a quarter with even and odd mirrors: the tree carries the images with their
    signs as the dense operator does: 5.9e-9 (half) and 1.3e-8 (quarter) of the largest field (measured)."""
    images = mirror_images(planes, signs=signs)
    p, t = box_tets(np.linspace(0.0, 0.03, 4), np.linspace(0.0, 0.02, 3), np.linspace(-0.01, 0.01, 4))
    fe = Iron3D(p, t, BHCurve.linear(500.0), images=images)
    st = fe.solve(lambda Y: np.tile([3e3, 2e3, 1e4], (len(Y), 1)))
    rng = np.random.default_rng(5)
    X = np.vstack([rng.uniform([0.032, -0.05, -0.05], [0.1, 0.05, 0.05], (300, 3)), rng.uniform([-0.03, -0.02, 0.0105], [0.03, 0.02, 0.013], (300, 3))])
    ref = fe.field_from(fe.field_operator(X, dtype=np.float64), st)
    assert np.abs(fe.field_from(fe.field_operator(X, method="tree"), st) - ref).max() < 5e-8 * np.abs(ref).max()
