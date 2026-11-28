"""The H-matrix of the 3D point kernel with images (``linalg.hmat_point``): the far field of the 3D solvers.

Against the dense matrix it stands for, on points that fill a thin slab (sheets in a winding), for the image
sets the solvers use: none, a periodic chain, mirrors with even and odd weights. The research code's two
classes are compared in ``docs/dev/PERFORMANCE.md`` (same products to the ACA tolerance; set-up 4 to 5 times
faster, half the memory), not here.
"""

import numpy as np
import pytest

from rebco_ai.linalg.hmat_point import PointHMatrix, mirror_images, periodic_images

RNG = np.random.default_rng(1)
N = 1500
X = np.column_stack([RNG.uniform(0.01, 1.0, N), RNG.uniform(0.01, 0.3, N), RNG.uniform(0.0, 4.0, N)])
X[:30, 0] = 1e-3  # close to the mirror plane x = 0: with an odd weight their rows nearly vanish
Q = RNG.normal(size=(N, 3))
SETS = {"none": None, "periodic": periodic_images(4.0, 2), "mirror odd even": mirror_images("xy", signs=[-1, 1]), "mirror odd": mirror_images("x", signs=[-1]),
        "one-sided chain": [(np.eye(3), np.array([0.0, 0.0, 4.0 * k]), 1.0) for k in range(3)]}  # fmt: skip


def dense(images):
    K = np.zeros((N, N))
    for R, t, w in images or [(np.eye(3), np.zeros(3), 1.0)]:
        D = np.linalg.norm(X[:, None] - (X @ np.asarray(R).T + t)[None], axis=2)
        if np.allclose(R, np.eye(3)) and np.allclose(t, 0.0):
            np.fill_diagonal(D, np.inf)
        K += w / D
    return K


@pytest.mark.parametrize("name", list(SETS))
def test_product_against_the_dense_matrix(name):
    K = dense(SETS[name])
    ref = K @ Q
    H = PointHMatrix(X, SETS[name], tol=1e-7)
    assert H.sym == (name != "one-sided chain")  # a set that holds every inverse is stored once
    assert np.linalg.norm(H.apply(Q) - ref) < 3e-7 * np.linalg.norm(ref)  # measured 5e-8 to 8e-8
    assert np.linalg.norm(H.apply(Q[:, 0]) - ref[:, 0]) < 3e-7 * np.linalg.norm(ref[:, 0])  # one density
    full = PointHMatrix(X, SETS[name], tol=1e-7, sym=False, threads=1)
    assert np.linalg.norm(full.apply(Q) - ref) < 3e-7 * np.linalg.norm(ref)
    if H.sym:
        assert H.info()["megabytes"] < 0.6 * full.info()["megabytes"]
    assert (H.storage + H.dense_entries) * 8 < 0.8 * N * N * 8 or N < 2000  # it compresses once N is not tiny


def test_tolerance_and_threads():
    K = dense(SETS["periodic"])
    ref = K @ Q
    err = [np.linalg.norm(PointHMatrix(X, SETS["periodic"], tol=tol).apply(Q) - ref) / np.linalg.norm(ref) for tol in (1e-4, 1e-7, 1e-10)]
    assert err[0] < 1e-3 and err[1] < 1e-6 and err[2] < 1e-9 and err[0] > 10 * err[1] > 100 * err[2]
    a = PointHMatrix(X, SETS["periodic"], threads=1).apply(Q)
    b = PointHMatrix(X, SETS["periodic"], threads=4)
    Qbig = np.tile(Q, (1, 8))  # enough work for the threaded product to be used
    np.testing.assert_allclose(b.apply(Qbig)[:, :3], a, rtol=0, atol=1e-12 * np.abs(a).max())


def test_image_sets_and_refusals():
    assert len(periodic_images(2.0, 3)) == 7 and periodic_images(2.0, 1, axis=0)[0][1].tolist() == [-2.0, 0.0, 0.0]
    m = mirror_images("xz", signs=[-1, 1])
    assert len(m) == 4 and sorted(w for _, _, w in m) == [-1.0, -1.0, 1.0, 1.0] and np.allclose(m[3][0], np.diag([-1.0, 1.0, -1.0]))
    with pytest.raises(ValueError, match="identity exactly once"):
        PointHMatrix(X, [(np.eye(3), np.array([0.0, 0.0, 1.0]), 1.0)])
    with pytest.raises(ValueError, match="inverse of each image"):
        PointHMatrix(X, SETS["one-sided chain"], sym=True)
    info = PointHMatrix(X).info()
    assert info["points"] == N and info["images"] == 1 and info["symmetric_storage"] and info["low_rank_blocks"] > 0


@pytest.mark.parametrize("name", list(SETS))
def test_batched_product_is_the_compiled_one(name):
    """The product as batched matrix products over groups of blocks of one shape (``batches``, ``apply_batched``):
    the form for an array library on a GPU, which no machine of the tests has. With numpy it must be the
    compiled product to rounding, for stored-once (symmetric) and full storage, one density and several; the
    scattered sum goes through the caller's function when one is given (cupy's is not ``add.at``)."""
    for kw in ({}, dict(sym=False)):
        H = PointHMatrix(X, SETS[name], tol=1e-7, **kw)
        bt = H.batches()
        ref = H.apply(Q)
        assert sum(len(g[0]) for g in bt["low"]) == H.nlr and sum(len(g[0]) for g in bt["dense"]) == H.ndn
        np.testing.assert_allclose(H.apply_batched(Q, bt), ref, rtol=0, atol=1e-12 * np.abs(ref).max())
        np.testing.assert_allclose(H.apply_batched(Q[:, 0]), ref[:, 0], rtol=0, atol=1e-12 * np.abs(ref).max())
    calls = []

    def scatter(Y, idx, v):
        calls.append(v.shape)
        np.add.at(Y, idx, v)

    np.testing.assert_allclose(H.apply_batched(Q, bt, scatter_add=scatter), ref, rtol=0, atol=1e-12 * np.abs(ref).max())
    assert len(calls) >= len(bt["low"]) + len(bt["dense"])


def test_product_on_a_device():
    """``to_device``: where ``apply`` runs. "batched" is the GPU's product with numpy in cupy's place, and is the
    compiled product to rounding; "gpu" on a machine without cupy or without a device is an error that says so,
    not a quiet run on the CPU (on one that has both, it is the compiled product too: run on an H100 through the
    job box, 1.8e-15, ``docs/dev/PERFORMANCE.md``)."""
    H = PointHMatrix(X, SETS["mirror odd even"], tol=1e-7)
    ref = H.apply(Q)
    assert H.device is None and "device" not in H.info()
    assert H.to_device("batched") is H and H.info()["device"] == "batched"
    for q in (Q, Q[:, 0], np.asfortranarray(Q)):
        want = ref if q.ndim == 2 else ref[:, 0]
        got = H.apply(q)
        assert isinstance(got, np.ndarray) and got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(ref).max())
    H.to_device(None)
    assert H.device is None and np.array_equal(H.apply(Q), ref)
    with pytest.raises(ValueError, match="device is None"):
        H.to_device("cuda")
    try:
        import cupy

        cupy.cuda.Device().use()
        have = True
    except Exception:  # noqa: BLE001  (no cupy, no driver, no device)
        have = False
    if have:
        np.testing.assert_allclose(H.to_device("gpu").apply(Q), ref, rtol=0, atol=1e-12 * np.abs(ref).max())
        assert H.info()["device"].startswith("gpu: ")
    else:
        with pytest.raises(RuntimeError, match="no GPU can be used here"):
            H.to_device("gpu")
        assert H.device is None


def test_points_with_sub_points():
    """``PointHMatrix(sub=...)``: a point may stand for an element with extent, as a few weighted sub-points; the
    kernel is the sum over them, and the clusters' boxes are those of the sub-points. Against the kernel summed
    by hand, with a mirror image; without sub-points the matrix is the plain point kernel (the other tests)."""
    rng = np.random.default_rng(3)
    N, q = 300, 4
    C = rng.uniform(0.0, 1.0, size=(N, 3)) * np.array([1.0, 0.2, 0.05]) + np.array([0.0, 0.0, 0.1])
    half = rng.uniform(0.02, 0.08, size=N)  # every point is a little rod along x
    s = np.linspace(-1.0, 1.0, q)
    Y = (C[:, None, :] + (half[:, None] * s[None, :])[:, :, None] * np.array([1.0, 0.0, 0.0])).reshape(-1, 3)
    W = np.tile(np.array([0.1, 0.4, 0.4, 0.1]), N)
    ptr = np.arange(0, N * q + 1, q)
    images = mirror_images("z", signs=[-1.0])
    K = np.zeros((N, N))
    for R, t, sg in images:
        Yj = Y @ np.asarray(R).T + t
        d = np.linalg.norm(Y[:, None, :] - Yj[None, :, :], axis=2)
        with np.errstate(divide="ignore"):
            k = np.where(d > 0, W[:, None] * W[None, :] / d, 0.0).reshape(N, q, N, q).sum(axis=(1, 3))
        if np.allclose(R, np.eye(3)):
            np.fill_diagonal(k, 0.0)
        K += sg * k
    H = PointHMatrix(C, images, leaf=16, tol=1e-9, sub=(ptr, Y, W))
    v = rng.normal(size=(N, 2))
    assert np.linalg.norm(H.apply(v) - K @ v) < 1e-7 * np.linalg.norm(K @ v)
    assert H.n_sub == N * q and H.info()["low_rank_blocks"] > 0
    plain = PointHMatrix(C, images, leaf=16, tol=1e-9)
    assert plain.n_sub == N and np.linalg.norm(plain.apply(v) - K @ v) > 1e-3 * np.linalg.norm(K @ v)  # the rods are not points
