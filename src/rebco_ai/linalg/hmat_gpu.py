"""The H-matrix product of ``hmat_point.PointHMatrix`` as two CUDA kernels (cupy RawKernel), 0.93.0.

Why: the batched product (``PointHMatrix.apply_batched`` with cupy) groups the blocks by shape and makes a few
kernel launches per group. An operator has hundreds of shapes, so a product was hundreds of launches: measured on
an lxplus GPU node 27 ms at 4000 points and 60 ms at 120 000, nearly independent of the size (job
``20261130_104605_r5_prod_sizes_3b06db``). Here one launch covers all low-rank blocks (a CUDA block per H-matrix
block) and one all stored blocks, reading the same flat factors as the compiled CPU product (``hmat._lowrank``,
``hmat._near``): the float32 factors stay float32 on the device (sums in float64), and nothing is padded.

The sums into Y are atomic, so their order (and the last bit) varies from run to run; the product equals the CPU's
to rounding (tested in a GPU job, ``tests/unit/test_device_resident.py``).
"""

import numpy as np

from .device import CUDA_THREADS

_SRC = r"""
extern "C" __global__ void lowrank_FT(const int nd, const int* __restrict__ rs_a, const int* __restrict__ re_a,
        const int* __restrict__ cs_a, const int* __restrict__ ce_a, const int* __restrict__ k_a,
        const long long* __restrict__ uo_a, const long long* __restrict__ vo_a, const unsigned char* __restrict__ tr_a,
        const FT* __restrict__ U, const FT* __restrict__ V, const double* __restrict__ X, double* __restrict__ Y)
{
    extern __shared__ double sh[];
    const int b = blockIdx.x;
    const int rs = rs_a[b], cs = cs_a[b], k = k_a[b];
    const int m = re_a[b] - rs, n = ce_a[b] - cs;
    const long long uo = uo_a[b], vo = vo_a[b];
    const bool tr = tr_a[b] != 0;
    double* tv = sh;            /* V^T x[cs], (k, nd) */
    double* tu = sh + k * nd;   /* U^T x[rs], (k, nd), for a block stored once */
    for (int p = threadIdx.x; p < k * nd; p += blockDim.x) {
        const int q = p % k, d = p / k;
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += (double)V[vo + (long long)j * k + q] * X[(long long)(cs + j) * nd + d];
        tv[p] = s;
        if (tr) {
            double t = 0.0;
            for (int i = 0; i < m; ++i) t += (double)U[uo + (long long)i * k + q] * X[(long long)(rs + i) * nd + d];
            tu[p] = t;
        }
    }
    __syncthreads();
    for (int p = threadIdx.x; p < m * nd; p += blockDim.x) {
        const int i = p / nd, d = p % nd;
        const FT* u = U + uo + (long long)i * k;
        double s = 0.0;
        for (int q = 0; q < k; ++q) s += (double)u[q] * tv[d * k + q];
        atomicAdd(Y + (long long)(rs + i) * nd + d, s);
    }
    if (tr) {
        for (int p = threadIdx.x; p < n * nd; p += blockDim.x) {
            const int j = p / nd, d = p % nd;
            const FT* v = V + vo + (long long)j * k;
            double s = 0.0;
            for (int q = 0; q < k; ++q) s += (double)v[q] * tu[d * k + q];
            atomicAdd(Y + (long long)(cs + j) * nd + d, s);
        }
    }
}
"""

_SRC_DENSE = r"""
extern "C" __global__ void dense(const int nd, const int* __restrict__ rs_a, const int* __restrict__ re_a,
        const int* __restrict__ cs_a, const int* __restrict__ ce_a, const long long* __restrict__ do_a,
        const unsigned char* __restrict__ tr_a, const double* __restrict__ D, const double* __restrict__ X, double* __restrict__ Y)
{
    const int b = blockIdx.x;
    const int rs = rs_a[b], cs = cs_a[b];
    const int m = re_a[b] - rs, n = ce_a[b] - cs;
    const long long o = do_a[b];
    for (int p = threadIdx.x; p < m * nd; p += blockDim.x) {
        const int i = p / nd, d = p % nd;
        const double* row = D + o + (long long)i * n;
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += row[j] * X[(long long)(cs + j) * nd + d];
        atomicAdd(Y + (long long)(rs + i) * nd + d, s);
    }
    if (tr_a[b]) {
        for (int p = threadIdx.x; p < n * nd; p += blockDim.x) {
            const int j = p % n, d = p / n;
            double s = 0.0;
            for (int i = 0; i < m; ++i) s += D[o + (long long)i * n + j] * X[(long long)(rs + i) * nd + d];
            atomicAdd(Y + (long long)(cs + j) * nd + d, s);
        }
    }
}
"""

THREADS = CUDA_THREADS


class FusedProduct:
    """The product of an H-matrix ``H`` (``PointHMatrix``) on the GPU: its blocks copied once, as stored."""

    def __init__(self, H, cupy):
        cp = self.cp = cupy
        ft = "float" if H.Uf.dtype == np.float32 else "double"
        self._low = cp.RawKernel(_SRC.replace("FT", ft).replace("lowrank_float", "lowrank_f32").replace("lowrank_double", "lowrank_f64"),
                                 "lowrank_f32" if ft == "float" else "lowrank_f64")  # fmt: skip
        self._dense = cp.RawKernel(_SRC_DENSE, "dense")
        rs, re, cs, ce, kk, uo, vo = H.lr
        i32 = lambda a: cp.asarray(np.ascontiguousarray(a, np.int32))
        i64 = lambda a: cp.asarray(np.ascontiguousarray(a, np.int64))
        self.lr = (i32(rs), i32(re), i32(cs), i32(ce), i32(kk), i64(uo), i64(vo), cp.asarray(H.lr_tr.astype(np.uint8)))
        self.U, self.V = cp.asarray(H.Uf), cp.asarray(H.Vf)
        ds, de, dcs, dce, off = H.dn
        self.dn = (i32(ds), i32(de), i32(dcs), i32(dce), i64(off), cp.asarray(H.dn_tr.astype(np.uint8)))
        self.D = cp.asarray(H.Df)
        self.nlr, self.ndn, self.kmax, self.N = H.nlr, H.ndn, max(H.kmax, 1), H.N
        self.perm, self.iperm = cp.asarray(H.perm), cp.asarray(H.iperm)
        self.nbytes = self.U.nbytes + self.V.nbytes + self.D.nbytes

    def __call__(self, Q):
        """K Q for Q (N,) or (N, nd) on the device, in the original order of the points; the result stays there."""
        cp = self.cp
        one = Q.ndim == 1
        Xp = cp.ascontiguousarray((Q[:, None] if one else Q)[self.perm], dtype=cp.float64)
        nd = Xp.shape[1]
        Y = cp.zeros((self.N, nd))
        if self.nlr:
            self._low((self.nlr,), (THREADS,), (np.int32(nd), *self.lr, self.U, self.V, Xp, Y), shared_mem=2 * self.kmax * nd * 8)
        if self.ndn:
            self._dense((self.ndn,), (THREADS,), (np.int32(nd), *self.dn, self.D, Xp, Y))
        Y = Y[self.iperm]
        return Y[:, 0] if one else Y
