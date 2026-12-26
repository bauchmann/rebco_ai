"""Vectors resident on a device through a whole operator product and the flexible GMRES (``linalg.device``, 0.93.0).

The resident path is written once against an array library; with numpy and scipy.sparse (``device="batched",
resident=True``) it runs here, with cupy on a GPU node (the tests marked ``gpu``). The reference is the CPU path of
the same model. Tolerances: the operator to 1e-12 (the batched far product differs from the compiled one by
summation order only); a run to 1e-9 in its books and the same iteration counts, since every vector is the same to
rounding. On a GPU the iteration counts may differ by one where a stopping test sits on its threshold.
"""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.em3d.volume import TetMesh, VolumeModel, box_tets
from rebco_ai.kernels.segments import circular_loop
from rebco_ai.linalg import device
from rebco_ai.linalg.gmres import fgmres
from rebco_ai.materials.critical_current import KcConst

LAW = PowerLaw(KcConst(1.0), n=25.0, Ec=MU0)
rel = lambda a, r: float(np.max(np.abs(np.asarray(a) - np.asarray(r))) / np.max(np.abs(r)))


def _gpu():
    try:
        import cupy

        cupy.cuda.Device().compute_capability  # noqa: B018  (raises without a device)
        return True
    except Exception:  # noqa: BLE001
        return False


def _strip_run(compress):
    xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, 9))
    B = lambda t: np.array([0.0, 0.0, MU0 * 2.0 * min(t, 0.3)])
    m = Model3D(rect_mesh(xe, np.linspace(-4.0, 4.0, 21)), LAW, compress=compress)
    return m, m.run(B, 0.4, breakpoints=[0.3], record=[0.3, 0.4], dt_max=0.02, scheme="bdf2")


def _plate():
    xe, ye, ze = np.linspace(0.0, 0.12, 10), np.linspace(0.0, 0.10, 9), np.linspace(0.0, 0.012, 3)
    hole = lambda q: ~((q[:, 0] > 0.02) & (q[:, 0] < 0.06) & (q[:, 1] > 0.02) & (q[:, 1] < 0.06))
    m = TetMesh(*box_tets(xe, ye, ze, keep=hole), 1.0 / 3.526e7, holes=[((0.04, 0.04, 0.0), (0.0, 0.0, 1.0))])
    return m, [circular_loop(0.05, center=(0.06, 0.05, 0.03), n=360)]


def test_fgmres_in_another_array_library_is_the_same_iteration():
    rng = np.random.default_rng(1)
    A = np.eye(60) * 4 + rng.normal(size=(60, 60)) * 0.3
    b = rng.normal(size=60)
    P = np.linalg.inv(np.diag(np.diag(A)))
    ref = fgmres(lambda v: A @ v, lambda v: P @ v, b, 1e-10, 60)
    again = fgmres(lambda v: A @ v, lambda v: P @ v, b, 1e-10, 60, xp=np)
    assert np.array_equal(ref[0], again[0]) and ref[1:] == again[1:] and ref[2]


@pytest.mark.parametrize("kind", ["batched", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_sheet_run_resident_matches_the_cpu_path(kind):
    if kind == "gpu" and not _gpu():
        pytest.skip("no GPU")
    mc, oc = _strip_run(dict(tol=1e-8))
    mr, orr = _strip_run(dict(tol=1e-8, device=kind, resident=True, gpu_min=0))
    assert mr._res is not None and mc._res is None
    x = np.random.default_rng(0).normal(size=mc.N + mc.nt)
    assert rel(mr.Mv(x), mc.Mv(x)) < 1e-12  # measured 3e-16 (batched)
    assert mr.nsteps == mc.nsteps and abs(mr.stats["gmres"] - mc.stats["gmres"]) <= (0 if kind == "batched" else mc.stats["newton"])
    for a, b in zip(oc, orr, strict=True):
        assert b["Qtr"] == pytest.approx(a["Qtr"], rel=1e-9) and b["W"] == pytest.approx(a["W"], rel=1e-9)
        np.testing.assert_allclose(b["T"], a["T"], rtol=0, atol=1e-9 * np.abs(a["T"]).max())
    if kind == "gpu":
        assert device.transfers["to_device_calls"] > 0


@pytest.mark.parametrize("kind", ["batched", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_volume_resident_matches_the_cpu_path(kind):
    if kind == "gpu" and not _gpu():
        pytest.skip("no GPU")
    m, src = _plate()
    cpu = VolumeModel(m, sources=src, compress=dict(tol=1e-8, near_factor=2.0), nq=2)  # nq=2: the near integrals were half the test
    res = VolumeModel(m, sources=src, compress=dict(tol=1e-8, near_factor=2.0, device=kind, resident=True, gpu_min=0), nq=2)
    assert res._res is not None and cpu._res is None
    x = np.random.default_rng(0).normal(size=(m.ndof, 2))
    assert rel(res.op.apply_resident(res._res["backend"].to(x)).get() if kind == "gpu" else res.op.apply_resident(x), cpu.op.apply(x)) < 1e-12
    assert rel(res.Lv(x[:, 0]), cpu.Lv(x[:, 0])) < 1e-12
    for f in (50.0, 200.0):
        assert res.power(res.frequency(f, source_currents=[1.0], tol=1e-10)) == pytest.approx(cpu.power(cpu.frequency(f, source_currents=[1.0], tol=1e-10)), rel=1e-9)
    T = 0.02
    run = lambda mod: mod.run(T / 4, source_currents=lambda t: [np.sin(2 * np.pi * t / T)], dt_max=T / 20, rtol=1e-4, scheme="bdf3", record=[T / 4])  # a quarter period: the batched product with numpy is slow
    rc, rr = run(cpu), run(res)
    assert res.stats["steps"] == cpu.stats["steps"] and rr[-1]["Q"] == pytest.approx(rc[-1]["Q"], rel=1e-8)
    assert abs(res.stats["gmres"] - cpu.stats["gmres"]) <= (0 if kind == "batched" else cpu.stats["steps"])


def test_gpu_below_the_size_gate_runs_on_the_cpu():
    """device="gpu" on a model smaller than gpu_min is the CPU path, without asking for cupy at all."""
    m, src = _plate()
    small = VolumeModel(m, sources=src, compress=dict(tol=1e-8, device="gpu"), nq=2)
    assert small._res is None and small.op.H.device is None and "gpu_min" in small.device_note
    assert device.choose_device("gpu", 10**6) == ("gpu", None) and device.choose_device(None, 10) == (None, None)
    assert device.choose_device("gpu", 100, gpu_min=50)[0] == "gpu" and device.choose_device("batched", 1)[0] == "batched"


@pytest.mark.gpu
def test_fused_gpu_product_is_the_compiled_one():
    """``to_device("gpu")``'s fused kernels (``linalg.hmat_gpu``) against the compiled CPU product: free space and a
    symmetric periodic image set (blocks stored once, transposed on the fly), float32 and float64 factors, 1 and 3
    columns. Atomic sums: equal to rounding, 1e-12 of the largest entry."""
    if not _gpu():
        pytest.skip("no GPU")
    from rebco_ai.linalg.hmat_point import PointHMatrix, periodic_images

    rng = np.random.default_rng(3)
    X = rng.uniform(size=(6000, 3)) * [1.0, 1.0, 0.1]
    for images in (None, periodic_images(1.0, 2, axis=0)):
        for fd in ("float32", "float64"):
            H = PointHMatrix(X, images, tol=1e-5, far_dtype=fd)
            Q = rng.normal(size=(len(X), 3))
            ref = H.apply(Q)
            H.to_device("gpu")
            assert H._fused is not None and "fused" in H.info()["device"]
            for q, r in ((Q, ref), (Q[:, 0], ref[:, 0])):
                np.testing.assert_allclose(H.apply(q), r, rtol=0, atol=1e-12 * np.abs(r).max())
                np.testing.assert_allclose(H.apply_resident(device.Backend("gpu").to(q)).get(), r, rtol=0, atol=1e-12 * np.abs(r).max())
            H.to_device("gpu", kernel="batched")
            np.testing.assert_allclose(H.apply(Q), ref, rtol=0, atol=1e-12 * np.abs(ref).max())
