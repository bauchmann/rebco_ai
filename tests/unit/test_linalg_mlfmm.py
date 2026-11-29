"""linalg.mlfmm (Project-Rat's MLFMM as the far field, a prototype): the contract of MLFMM_FARFIELD.md section 3,
checked against PointHMatrix at a tight tolerance. Needs a RAT build (REBCO_RAT = .../prefix/run_rat.sh; on lxplus
through docs/dev/profile_3d/with_rat.py); skipped without one. REBCO_RAT_DEVICE: cpu (default) or gpu.

Tolerance: num_exp 8 reaches e_max of a few 1e-6 in the benchmark (fp32 and fp64 alike), so 1e-4 against an
H-matrix at 1e-10 leaves a factor of ten for the geometry; a broken contract (a missing image, a wrong weight, a
mask dropping real pairs) is an O(1) error on the affected entries.
"""

import os

import numpy as np
import pytest

from rebco_ai.linalg.hmat_point import PointHMatrix, mirror_images, periodic_images, sector_images

needs_rat = pytest.mark.skipif(not os.environ.get("REBCO_RAT"), reason="no RAT build (REBCO_RAT)")
DEVICE = os.environ.get("REBCO_RAT_DEVICE", "cpu")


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
    with pytest.raises(NotImplementedError):
        MlfmmPointOperator(X, None, sub=(np.arange(4), X, np.ones(3)))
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
