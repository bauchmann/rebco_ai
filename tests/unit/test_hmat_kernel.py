"""The H-matrix product kernel (``linalg.hmat``: ``_matvec_serial``, ``_matvec_threads``, ``product``) against a
product made block by block in numpy from the same stored factors and near blocks, on several shapes: 1 and 3
columns, serial and threaded (with the size threshold lowered so that the threads really run), a symmetric
(half-stored) operator, an image term (rows and columns on different points) and the 3D point kernel with images.
Also the float32 factors (D40) and the thread helper."""

import numpy as np
import pytest

from rebco_ai.linalg import hmat, threads
from rebco_ai.linalg.hmat import KernelHMatrix
from rebco_ai.linalg.hmat_point import PointHMatrix


def reference(H, Q, N):
    """K Q in the permuted order from the stored blocks, numpy only."""
    nd = Q.shape[1]
    Y = np.zeros((N, nd))
    rs, re, cs, ce, kk, uo, vo = H.lr
    for b in range(len(rs)):
        m, n, k = re[b] - rs[b], ce[b] - cs[b], kk[b]
        U = H.Uf[uo[b] : uo[b] + m * k].reshape(m, k).astype(float)
        V = H.Vf[vo[b] : vo[b] + n * k].reshape(n, k).astype(float)
        Y[rs[b] : re[b]] += U @ (V.T @ Q[cs[b] : ce[b]])
        if H.lr_tr[b]:
            Y[cs[b] : ce[b]] += V @ (U.T @ Q[rs[b] : re[b]])
    ds, de, dcs, dce, off = H.dn
    for b in range(len(ds)):
        m, n = de[b] - ds[b], dce[b] - dcs[b]
        D = H.Df[off[b] : off[b] + m * n].reshape(m, n)
        Y[ds[b] : de[b]] += D @ Q[dcs[b] : dce[b]]
        if H.dn_tr[b]:
            Y[dcs[b] : dce[b]] += D.T @ Q[ds[b] : de[b]]
    return Y


def _cart_kernel(X, Yp):
    def k(I, J):
        d = X[I][:, None, :] - Yp[J][None, :, :]
        return -0.5 * np.log((d**2).sum(-1) + 1e-6)

    return k


def _operators():
    rng = np.random.default_rng(3)
    X = rng.uniform(0.0, 1.0, (1500, 2))
    Ym = X * np.array([1.0, -1.0]) + np.array([0.0, -0.05])  # a mirror image: rows and columns differ
    pts = np.column_stack([rng.uniform(0, 4e-3, 2000), np.repeat(np.arange(10) * 0.3e-3, 200), rng.uniform(0, 2e-2, 2000)])
    mirror = [(np.eye(3), np.zeros(3), 1.0), (np.diag([1.0, -1.0, 1.0]), np.array([0.0, -1e-3, 0.0]), -1.0)]
    return {
        "sym": (KernelHMatrix(X, _cart_kernel(X, X), leaf=32, tol=1e-8, sym=True), 1500),
        "image": (KernelHMatrix(X, _cart_kernel(X, Ym), Y=Ym, leaf=32, tol=1e-8), 1500),
        "point": (PointHMatrix(pts, tol=1e-7, far_dtype="float64"), 2000),
        "point_images": (PointHMatrix(pts, mirror, tol=1e-7, far_dtype="float64"), 2000),
    }


OPS = _operators()


@pytest.mark.parametrize("name", sorted(OPS))
@pytest.mark.parametrize("nd", [1, 3])
@pytest.mark.parametrize("nth", [1, 3, 8])
def test_kernel_equals_blockwise_numpy(name, nd, nth):
    """The kernel's sums differ from numpy's only in order: 1e-13 of the largest entry."""
    H, N = OPS[name]
    rng = np.random.default_rng(nd)
    Q = np.ascontiguousarray(rng.standard_normal((N, nd)))
    args = (N, Q, nd, *H.lr, H.lr_tr, H.Uf, H.Vf, H.kmax, *H.dn, H.dn_tr, H.Df)
    ref = reference(H, Q, N)
    got = hmat._matvec_serial(*args) if nth == 1 else hmat._matvec_threads(*args, nth)
    assert np.abs(got - ref).max() <= 1e-13 * np.abs(ref).max()


@pytest.mark.parametrize("nd", [1, 3])
def test_threaded_apply_equals_serial(monkeypatch, nd):
    """Through ``apply``, with the size threshold lowered so that the threaded path is taken."""
    H, N = OPS["point_images"]
    Q = np.random.default_rng(5).standard_normal((N, nd))
    H.threads = 1
    a = H.apply(Q)
    monkeypatch.setattr(hmat, "PAR_MIN_ENTRIES", 0)
    H.threads = 4
    b = H.apply(Q)
    assert np.abs(a - b).max() <= 1e-13 * np.abs(a).max()


def test_split_is_balanced_and_contiguous():
    cost = np.random.default_rng(0).uniform(0.0, 10.0, 1000)
    bounds = hmat._split(cost, 8)
    assert bounds[0] == 0 and bounds[-1] == 1000 and np.all(np.diff(bounds) >= 0)
    sums = [cost[bounds[c] : bounds[c + 1]].sum() for c in range(8)]
    assert max(sums) - min(sums) <= 2 * cost.max()
    assert list(hmat._split(np.zeros(0), 4)) == [0, 0, 0, 0, 0]


def test_float32_factors():
    """float32 factors, float64 sums: the product within 1e-6 of the float64 one (relative, the largest entry),
    a tenth of the 1e-5 that makes them the default; half the bytes of the factors."""
    rng = np.random.default_rng(1)
    pts = rng.uniform(0.0, 1.0, (3000, 3))
    H64 = PointHMatrix(pts, tol=1e-5, far_dtype="float64")
    H32 = PointHMatrix(pts, tol=1e-5)
    assert H32.far_dtype == "float32" and H64.far_dtype == "float64"
    assert PointHMatrix(pts[:500], tol=1e-7).far_dtype == "float64"  # below FP32_MIN_TOL the default stays float64
    assert H32.Uf.nbytes * 2 == H64.Uf.nbytes
    for nd in (1, 3):
        Q = rng.standard_normal((3000, nd))
        a, b = H64.apply(Q), H32.apply(Q)
        assert np.abs(a - b).max() <= 1e-6 * np.abs(a).max()
        assert b.dtype == np.float64
    with pytest.raises(ValueError, match="far_dtype"):
        PointHMatrix(pts[:200], far_dtype="float16")


def test_kernel_hmatrix_float32_option():
    X = np.random.default_rng(2).uniform(0.0, 1.0, (1200, 2))
    a = KernelHMatrix(X, _cart_kernel(X, X), leaf=32, tol=1e-7, sym=True)
    b = KernelHMatrix(X, _cart_kernel(X, X), leaf=32, tol=1e-7, sym=True, far_dtype="float32")
    assert a.far_dtype == "float64" and b.far_dtype == "float32"
    Q = np.random.default_rng(4).standard_normal(1200)
    ya, yb = a.apply(Q), b.apply(Q)
    assert np.abs(ya - yb).max() <= 1e-6 * np.abs(ya).max()


def test_default_threads():
    import numba as nb

    n = threads.default_threads()
    assert 1 <= n <= nb.get_num_threads()
    assert n <= threads.physical_cores()
    assert threads.resolve(None) == n and threads.resolve(3) == 3 and threads.resolve(0) == 1
