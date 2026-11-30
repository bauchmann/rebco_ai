"""``SheetField.at_centroids`` on a device (``em3d.field_gpu``, ``field=dict(device=...)``).

The GPU walks the tree in pre-order with skip indices, a warp in lockstep. "batched" runs that walk on the host,
so these tests check the pre-order, the skip indices and the per-point bookkeeping (images, far_points,
needle_far) without a GPU: it takes the CPU walk's decisions in the CPU walk's order, so its B equals the CPU's to
rounding (asserted to 1e-14 of the largest field; 0 on ARM). On a GPU (marked ``gpu``; run in a GPU job with
``docs/dev/profile_3d/gpu_check.py``) the order of the sums differs: B to 1e-12 of the largest field, a run's loss
to 1e-7 and the same Newton counts within 2 and GMRES counts within one per Newton iteration (a stopping test on its
threshold; this holds for "batched" too, which on x86_64 is not the CPU's walk to the bit).
"""

import numpy as np
import pytest

from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.em3d.cables import stack_cable
from rebco_ai.em3d.field import SheetField
from rebco_ai.em3d.field_gpu import preorder
from rebco_ai.linalg.hmat_point import mirror_images, periodic_images
from rebco_ai.materials.critical_current import KcKim
from rebco_ai.materials.sheet import PowerLaw

XE, YE = np.sin(0.5 * np.pi * np.linspace(-1, 1, 9)), np.linspace(-3.0, 3.0, 21)


def _gpu():
    try:
        import cupy

        cupy.cuda.Device().compute_capability  # noqa: B018  (raises without a device)
        return True
    except Exception:  # noqa: BLE001
        return False


def _cases():
    stack, info = stack_cable(3, 2e-3, 1e-4, 12e-3, nz=8, nu=8, parallel="all")
    per = periodic_images(info["period"], 2, axis=2)
    return [("flat", rect_mesh(XE, YE), None, {}),
            ("mirror", rect_mesh(XE, YE, transform=lambda p: p + np.array([0.0, 0.0, 0.03])), mirror_images("z", signs=[-1.0]), {}),
            ("far_points", rect_mesh(XE, YE), periodic_images(6.0, 1, axis=1), dict(far_points=3)),
            ("stack", stack, per, {}),
            ("needles", stack, per, dict(needle_far=4))]  # fmt: skip


def _K(mesh, seed=0):
    K = np.random.default_rng(seed).normal(size=(mesh.Ne, 3))
    return K - np.einsum("ij,ij->i", K, mesh.n)[:, None] * mesh.n


def test_preorder_is_the_cpu_walk_order():
    kids = np.array([[1, 2], [3, 4], [-1, -1], [-1, -1], [-1, -1]])
    order, skip = preorder(kids)
    assert order.tolist() == [0, 2, 1, 4, 3]  # the second child first, as _tree_eval pops it
    assert skip.tolist() == [5, 2, 5, 4, 5]


def _compare(kind, tol):
    for name, mesh, images, kw in _cases():
        K = _K(mesh)
        ref = SheetField(mesh, images, **kw).at_centroids(K)
        f = SheetField(mesh, images, device=kind, gpu_min=0, **kw)
        assert f.device == kind and f.info()["device"] == kind
        err = np.abs(f.at_centroids(K) - ref).max() / np.abs(ref).max()
        assert err < tol, (name, err)


def test_batched_walk_is_the_cpu_field():
    _compare("batched", 1e-14)


@pytest.mark.gpu
def test_gpu_field_is_the_cpu_field():
    if not _gpu():
        pytest.skip("no GPU")
    _compare("gpu", 1e-12)


def test_gpu_below_the_size_gate_is_the_cpu_path():
    f = SheetField(rect_mesh(XE, YE), device="gpu")  # 320 triangles, below FIELD_GPU_MIN: no cupy needed
    assert f.device is None and "gpu_min" in f.device_note and f._dev is None


def _kim_run(compress, field=None):
    strip = rect_mesh(XE * 2e-3, np.linspace(0.0, 8e-3, 9))
    m = Model3D(strip, PowerLaw(KcKim(Jc0=1e10, B0=20e-3, alpha=0.7, k=0.3, delta=2e-6), n=25.0), images=periodic_images(8e-3, 2, axis=1),
                compress=compress, field=field)  # fmt: skip
    return m, m.run(lambda t: np.array([0.0, 0.0, MU0 * 2.4e4 * min(t, 0.5)]), 0.6, dt_max=0.1, breakpoints=[0.5], record=[0.5, 0.6])


@pytest.mark.parametrize("kind", ["batched", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_run_with_the_device_field_matches_the_cpu_field(kind):
    if kind == "gpu" and not _gpu():
        pytest.skip("no GPU")
    mc, oc = _kim_run(dict(tol=1e-8))
    comp = dict(tol=1e-8, device="gpu", gpu_min=0) if kind == "gpu" else dict(tol=1e-8)
    md, od = _kim_run(comp, field=dict(device=kind, gpu_min=0))
    assert md.field.device == kind and mc.field.device is None
    # the same counts within a stopping test on its threshold: on lxplus (x86_64) the batched run's Newton or GMRES count
    # differed from the CPU's (job 20261130_162109_p2_field_tests_082d5b), though on ARM it is the same to the bit
    assert abs(md.stats["newton"] - mc.stats["newton"]) <= 2 and abs(md.stats["gmres"] - mc.stats["gmres"]) <= mc.stats["newton"]
    for a, b in zip(oc, od, strict=True):
        assert b["Qtr"] == pytest.approx(a["Qtr"], rel=1e-7)
