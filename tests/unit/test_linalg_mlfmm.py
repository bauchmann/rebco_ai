"""linalg.mlfmm (Project-Rat's MLFMM as the far field, a prototype): the contract of MLFMM_FARFIELD.md section 3,
checked against PointHMatrix at a tight tolerance. Needs a RAT build (REBCO_RAT = .../prefix/run_rat.sh; on lxplus
through docs/dev/profile_3d/with_rat.py); skipped without one. REBCO_RAT_DEVICE: cpu (default) or gpu.

Tolerance: num_exp 8 reaches e_max of a few 1e-6 in the benchmark (fp32 and fp64 alike), so 1e-4 against an
H-matrix at 1e-10 leaves a factor of ten for the geometry; a broken contract (a missing image, a wrong weight, a
mask dropping real pairs) is an O(1) error on the affected entries.
"""

import os
import sys

import numpy as np
import pytest

from rebco_ai.linalg.hmat_point import PointHMatrix, mirror_images, periodic_images, sector_images

needs_rat = pytest.mark.skipif(not os.environ.get("REBCO_RAT"), reason="no RAT build (REBCO_RAT)")
DEVICE = os.environ.get("REBCO_RAT_DEVICE", "cpu")


@pytest.fixture
def fake_rat(tmp_path):
    """``tests/unit/fake_rat.py`` behind a run_rat.sh-like executable: RAT's protocol and mask, the direct sum."""
    sh = tmp_path / "run_rat.sh"
    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{os.path.join(os.path.dirname(__file__), "fake_rat.py")}" "$@"\n')
    sh.chmod(0o755)
    return str(sh)


IMAGES = {
    "identity": lambda: None,
    "periodic": lambda: periodic_images(0.06, 1, axis=2),
    "mirror_odd": lambda: mirror_images("z", signs=[-1.0]),
    "sector": lambda: [(R, t, w) for R, t, w in sector_images(4, antiperiodic=True)],
}


def needles(n, rng, length=2e-3):
    """n elements, each 1 to 5 sub-points on a segment of the given length, weights equal."""
    X = points(n, rng)
    cnt = rng.integers(1, 6, n)
    ptr = np.concatenate([[0], np.cumsum(cnt)])
    Y, W = [], []
    for x, c in zip(X, cnt, strict=True):
        u = rng.standard_normal(3)
        u /= np.linalg.norm(u)
        s = (np.arange(c) - 0.5 * (c - 1)) * (length / c)
        Y.append(x + s[:, None] * u)
        W.append(np.full(c, 1.0 / c))
    return X, (ptr, np.vstack(Y), np.concatenate(W))


def emax(Y, R):
    return float(np.max(np.linalg.norm(Y - R, axis=1)) / np.max(np.linalg.norm(R, axis=1)))


def points(n, rng):
    X = rng.uniform([0.0, 0.0, 0.01], [0.05, 0.05, 0.05], (n, 3))
    return X


@needs_rat
@pytest.mark.parametrize(
    "kind",
    ["identity", "periodic", "mirror_odd", "mirror_even", "sector"],
)
def test_against_hmat(kind):
    from rebco_ai.linalg.mlfmm import MlfmmPointOperator

    rng = np.random.default_rng(3)
    X = points(3000, rng)
    imgs = {
        "identity": None,
        "periodic": periodic_images(0.06, 1, axis=2),
        "mirror_odd": mirror_images("z", signs=[-1.0]),
        "mirror_even": mirror_images("z", signs=[1.0]),
        "sector": [(R, t, w) for R, t, w in sector_images(4, antiperiodic=True)],
    }[kind]
    if kind == "sector":
        X = X + np.array([0.08, 0.0, 0.0])  # off the axis
    Q = rng.standard_normal((len(X), 3))
    ref = PointHMatrix(X, imgs, tol=1e-10).apply(Q)
    op = MlfmmPointOperator(X, imgs, device=DEVICE, num_exp=8, prec="fp64")
    try:
        Y = op.apply(Q)
        Y1 = op.apply(Q[:, 1])  # one column, and a second product on the same tree
    finally:
        op.close()
    assert emax(Y, ref) < 1e-4
    assert emax(Y1[:, None], ref[:, 1:2]) < 1e-4


@needs_rat
def test_close_points_are_scaled_past_the_mask():
    """Pairs 0.3 um apart: inside RAT's 1 um mask unless the coordinates are scaled (F2)."""
    from rebco_ai.linalg.mlfmm import MlfmmPointOperator

    rng = np.random.default_rng(4)
    X = points(500, rng) * 1e-4  # a cube of 5 um: neighbours well under 1 um apart
    Q = rng.standard_normal((len(X), 3))
    ref = PointHMatrix(X, None, tol=1e-10).apply(Q)
    op = MlfmmPointOperator(X, None, device=DEVICE, num_exp=8, prec="fp64")
    try:
        assert op.scale > 1.0
        assert emax(op.apply(Q), ref) < 1e-4
    finally:
        op.close()


def test_refuses_what_it_does_not_cover():
    from rebco_ai.linalg.mlfmm import MlfmmPointOperator

    X = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]])
    with pytest.raises(ValueError):  # an element without a sub-point
        MlfmmPointOperator(X, None, sub=(np.array([0, 1, 1, 3]), X, np.ones(3)))
    with pytest.raises(ValueError):  # two sub-points of one element at the same place
        MlfmmPointOperator(X, None, sub=(np.array([0, 2, 3, 4]), np.vstack([X[:1], X]), np.ones(4)))
    with pytest.raises(ValueError):  # on the mirror plane with an even weight: zero distance to its own image
        MlfmmPointOperator(X, mirror_images("z", signs=[1.0]))


@needs_rat
def test_sheet_operator_with_mlfmm_far_field():
    """CompressedInductance(far="mlfmm") against far="hmat": the same near correction, so the same M v."""
    from rebco_ai.em3d.cables import stack_cable
    from rebco_ai.em3d.compressed import CompressedInductance
    from rebco_ai.em3d.operators import Images

    mesh, info = stack_cable(4, 4e-3, 3e-4, 20e-3, nz=20, nu=6)
    img = Images(periodic_images(info["period"], 1, axis=2) if "period" in info else None)
    v = np.random.default_rng(5).standard_normal(mesh.N)
    a = CompressedInductance(mesh, img, tol=1e-10).apply(v)
    cop = CompressedInductance(mesh, img, far="mlfmm", far_options=dict(device=DEVICE, num_exp=8, large_ilist=1, prec="fp64"))
    try:
        b = cop.apply(v)
    finally:
        for _C, H, *_ in [*cop.group.values(), *cop.cross]:
            H.close()
    assert np.linalg.norm(b - a) / np.linalg.norm(a) < 1e-5


def _volume_mesh():
    from rebco_ai.em3d.volume import TetMesh, box_tets

    xe, ye = np.linspace(-6e-3, 6e-3, 9), np.linspace(-8e-3, 8e-3, 11)
    return TetMesh(*box_tets(xe, ye, np.linspace(-1e-3, 0.0, 3)), 2e-9)


@needs_rat
def test_volume_operator_with_mlfmm_far_field():
    """VolumeInductance(far="mlfmm") against far="hmat": the bulk T-formulation's L v (no images; D34 point 3)."""
    from rebco_ai.em3d.volume import VolumeInductance

    mesh = _volume_mesh()
    X = np.random.default_rng(6).standard_normal((mesh.ndof, 2))
    a = VolumeInductance(mesh, tol=1e-10).apply(X)
    op = VolumeInductance(mesh, far="mlfmm", far_options=dict(device=DEVICE, num_exp=8, large_ilist=1, prec="fp64"))
    try:
        b = op.apply(X)
        b0 = op.apply(X[:, 0])
    finally:
        op.H.close()
    assert np.linalg.norm(b - a) / np.linalg.norm(a) < 1e-5
    assert np.linalg.norm(b0 - a[:, 0]) / np.linalg.norm(a[:, 0]) < 1e-5


@needs_rat
def test_mixed_operator_with_mlfmm_far_field():
    """MixedCompressed(far="mlfmm") against far="hmat": sheets above a volume conductor, with periodic images."""
    from rebco_ai.em3d.mesh import rect_mesh
    from rebco_ai.em3d.mixed import MixedCompressed

    sheet = rect_mesh(np.linspace(-2e-3, 2e-3, 7), np.linspace(-6e-3, 6e-3, 13), transform=lambda p: p + np.array([0.0, 0.0, 1e-3]))
    vol = _volume_mesh()
    imgs = periodic_images(0.02, 1, axis=1)
    K = np.random.default_rng(7).standard_normal((sheet.Ne + vol.Nt, 3))
    a = MixedCompressed(sheet, vol, imgs, tol=1e-10).apply_currents(K)
    mc = MixedCompressed(sheet, vol, imgs, far="mlfmm", far_options=dict(device=DEVICE, num_exp=8, large_ilist=1, prec="fp64"))
    try:
        b = mc.apply_currents(K)
    finally:
        for _C, H, _c in mc.group.values():
            H.close()
    assert np.linalg.norm(b - a) / np.linalg.norm(a) < 1e-5


@pytest.mark.parametrize("kind", list(IMAGES))
def test_contract_with_the_direct_sum(kind, fake_rat):
    """F1, F2, F4 on our side, against RAT's protocol with the direct sum in place of the MLFMM: exact to rounding."""
    from rebco_ai.linalg.mlfmm import MlfmmPointOperator

    rng = np.random.default_rng(8)
    X = points(400, rng) + (np.array([0.08, 0.0, 0.0]) if kind == "sector" else 0.0)
    Q = rng.standard_normal((len(X), 4))  # two products: three channels and one
    ref = PointHMatrix(X, IMAGES[kind](), tol=1e-12).apply(Q)
    op = MlfmmPointOperator(X, IMAGES[kind](), rat=fake_rat, device="cpu")
    try:
        assert emax(op.apply(Q), ref) < 1e-9
    finally:
        op.close()


@pytest.mark.parametrize("kind", list(IMAGES))
@pytest.mark.parametrize("shrink", [1.0, 1e-4])
def test_subpoints_with_the_direct_sum(kind, shrink, fake_rat):
    """F3: elements of 1 to 5 sub-points against PointHMatrix(sub=). shrink 1e-4: the same set in a cube of 5 um,
    sub-points of one element 0.04 to 0.1 um apart, inside RAT's mask unless F2 counts them; their pairs are
    subtracted afterwards, which is right only if RAT kept them."""
    from rebco_ai.linalg.mlfmm import MlfmmPointOperator

    rng = np.random.default_rng(9)
    X, sub = needles(300, rng)
    X, sub = X * shrink, (sub[0], sub[1] * shrink, sub[2])
    if kind == "sector":
        X, sub = X + np.array([0.08, 0.0, 0.0]), (sub[0], sub[1] + np.array([0.08, 0.0, 0.0]), sub[2])
    Q = rng.standard_normal((len(X), 3))
    ref = PointHMatrix(X, IMAGES[kind](), tol=1e-12, sub=sub).apply(Q)
    op = MlfmmPointOperator(X, IMAGES[kind](), sub=sub, rat=fake_rat, device="cpu")
    try:
        assert emax(op.apply(Q), ref) < 1e-9
        assert shrink == 1.0 or op.scale > 1e3
    finally:
        op.close()


@needs_rat
@pytest.mark.parametrize("kind", ["identity", "periodic"])
def test_subpoints_against_hmat(kind):
    """F3 with RAT itself."""
    from rebco_ai.linalg.mlfmm import MlfmmPointOperator

    rng = np.random.default_rng(10)
    X, sub = needles(2000, rng)
    Q = rng.standard_normal((len(X), 3))
    ref = PointHMatrix(X, IMAGES[kind](), tol=1e-10, sub=sub).apply(Q)
    op = MlfmmPointOperator(X, IMAGES[kind](), sub=sub, device=DEVICE, num_exp=8, large_ilist=1, prec="fp64")
    try:
        assert emax(op.apply(Q), ref) < 1e-4
    finally:
        op.close()


def test_sheet_operator_with_far_points_through_the_direct_sum(fake_rat):
    """CompressedInductance(far_points=6, far="mlfmm") against far="hmat": the sub-points of 0.73.0 through F3, on a
    periodic stack, with the stand-in for RAT. Same near correction, so the same M v to the compression's level."""
    from rebco_ai.em3d.cables import stack_cable
    from rebco_ai.em3d.compressed import CompressedInductance
    from rebco_ai.em3d.operators import Images

    mesh, info = stack_cable(4, 4e-3, 3e-4, 20e-3, nz=10, nu=4)
    img = Images(periodic_images(info["period"], 1, axis=2) if "period" in info else None)
    v = np.random.default_rng(11).standard_normal(mesh.N)
    opts = dict(far_points=6, near_factor=2.0)
    a = CompressedInductance(mesh, img, tol=1e-12, **opts).apply(v)
    cop = CompressedInductance(mesh, img, far="mlfmm", far_options=dict(rat=fake_rat, device="cpu"), **opts)
    try:
        b = cop.apply(v)
    finally:
        for _C, H, *_ in [*cop.group.values(), *cop.cross]:
            H.close()
    assert np.linalg.norm(b - a) / np.linalg.norm(a) < 1e-8
