"""``SheetField.at_centroids`` on a GPU (``field=dict(device="gpu")``, Phase 2 of audit R5).

The field at the centroids is a fixed linear map of K: the targets, the tree over the point sources and the near
pairs are set once. An evaluation is four fused CUDA kernels (cupy RawKernel, as ``linalg.hmat_gpu``), with K sent
to the device and B returned (the conductor law runs on the host):

1. ``sources``: the point source of every tree point, (area w T[m] K[tri]), one thread per point;
2. ``moments``: J0 and J1 of every tree node, one CUDA block per node, reduced in the block;
3. ``walk``: the Barnes-Hut walk, one thread per target, the targets in the tree's spatial order so that a warp
   holds neighbours. The tree is laid out in pre-order with a skip index per node (the node after its subtree), so
   a walk needs no stack. The 32 threads of a warp step through the union of their walks in lockstep: the warp
   takes the smallest node any of them is waiting for, and only the threads waiting for it act on it. Every
   thread makes exactly the decisions of the CPU walk (``field._tree_eval``: the same opening test, the same
   monopole and first-moment terms, the same direct sums with the same self exclusion); only the order of the
   sums differs. Node data and leaf points are read once per warp, as a broadcast;
4. ``near``: the exact-minus-point correction over the stored near pairs (``field._near_apply``), one warp per
   target row, the float32 kernel values read as stored, sums in float64; it also scales B by mu0 / 4 pi.

So the GPU's B equals the CPU's to rounding, not to the tree's accuracy (the plan had recorded interaction lists
per target leaf; a lockstep walk over the pre-order makes the same decisions without storing them).

``kind="batched"``: the same pre-order walk compiled for the host (``_walk_preorder``), with the CPU's moments and
near part: how a machine without a GPU tests the pre-order and skip indices the GPU walks.
"""

import numba as nb
import numpy as np

from ..linalg.device import CUDA_THREADS

THREADS = CUDA_THREADS

_SRC = r"""
extern "C" __global__ void sources(const int npt, const int* __restrict__ ptri, const int* __restrict__ pm,
        const double* __restrict__ coef, const double* __restrict__ T, const double* __restrict__ K, double* __restrict__ C)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npt) return;
    const int t = ptri[p];
    const double* R = T + 9 * pm[p];
    const double c = coef[p], k0 = K[3 * t], k1 = K[3 * t + 1], k2 = K[3 * t + 2];
    for (int a = 0; a < 3; ++a) C[3 * p + a] = c * (R[3 * a] * k0 + R[3 * a + 1] * k1 + R[3 * a + 2] * k2);
}

extern "C" __global__ void moments(const int* __restrict__ st, const int* __restrict__ en, const double* __restrict__ cen,
        const double* __restrict__ Y, const double* __restrict__ C, double* __restrict__ J)
{
    __shared__ double sh[12 * (NTHREADS / 32)];
    const int k = blockIdx.x;
    const double c0 = cen[3 * k], c1 = cen[3 * k + 1], c2 = cen[3 * k + 2];
    double a[12];
    for (int q = 0; q < 12; ++q) a[q] = 0.0;
    for (int j = st[k] + threadIdx.x; j < en[k]; j += blockDim.x) {
        const double d[3] = {Y[3 * j] - c0, Y[3 * j + 1] - c1, Y[3 * j + 2] - c2};
        for (int c = 0; c < 3; ++c) {
            const double v = C[3 * j + c];
            a[c] += v;
            for (int e = 0; e < 3; ++e) a[3 + 3 * c + e] += v * d[e];
        }
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int q = 0; q < 12; ++q) {
        double v = a[q];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) sh[12 * w + q] = v;
    }
    __syncthreads();
    if (threadIdx.x < 12) {
        double v = 0.0;
        for (int q = 0; q < (int)(blockDim.x >> 5); ++q) v += sh[12 * q + threadIdx.x];
        J[12 * k + threadIdx.x] = v;
    }
}

extern "C" __global__ void walk(const int nt, const int nn, const int* __restrict__ tord, const double* __restrict__ X,
        const int* __restrict__ st, const int* __restrict__ en, const int* __restrict__ skip, const unsigned char* __restrict__ leaf,
        const double* __restrict__ cen, const double* __restrict__ rad, const double th2, const double* __restrict__ J,
        const double* __restrict__ Y, const double* __restrict__ C, const int* __restrict__ pself, double* __restrict__ B)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = g < nt;
    const int i = live ? tord[g] : -1;
    const double x0 = live ? X[3 * i] : 0.0, x1 = live ? X[3 * i + 1] : 0.0, x2 = live ? X[3 * i + 2] : 0.0;
    int ptr = live ? 0 : nn;
    double bx = 0.0, by = 0.0, bz = 0.0;
    while (true) {
        int k = ptr;
        for (int o = 16; o > 0; o >>= 1) k = min(k, __shfl_xor_sync(0xffffffffu, k, o));
        if (k >= nn) break;
        if (ptr != k) continue;
        const double rx = x0 - cen[3 * k], ry = x1 - cen[3 * k + 1], rz = x2 - cen[3 * k + 2];
        const double r2 = rx * rx + ry * ry + rz * rz;
        if (rad[k] * rad[k] < th2 * r2) {
            const double* Jk = J + 12 * k;
            const double ir3 = 1.0 / (r2 * sqrt(r2)), ir5 = ir3 / r2;
            bx += (Jk[1] * rz - Jk[2] * ry) * ir3;
            by += (Jk[2] * rx - Jk[0] * rz) * ir3;
            bz += (Jk[0] * ry - Jk[1] * rx) * ir3;
            const double rr[3] = {rx, ry, rz};
            double bb[3] = {0.0, 0.0, 0.0};
            for (int b = 0; b < 3; ++b)
                for (int d = 0; d < 3; ++d) {
                    const double jbd = Jk[3 + 3 * b + d];
                    if (jbd == 0.0) continue;
                    for (int c = 0; c < 3; ++c) {
                        if (b == c) continue;
                        const double dK = (c == d ? ir3 : 0.0) - 3.0 * rr[c] * rr[d] * ir5;
                        const double sgn = ((c - b + 3) % 3 == 1) ? 1.0 : -1.0;
                        bb[3 - b - c] -= sgn * jbd * dK;
                    }
                }
            bx += bb[0];
            by += bb[1];
            bz += bb[2];
            ptr = skip[k];
        } else if (leaf[k]) {
            for (int j = st[k]; j < en[k]; ++j) {
                if (pself[j] == i) continue;
                const double qx = x0 - Y[3 * j], qy = x1 - Y[3 * j + 1], qz = x2 - Y[3 * j + 2];
                const double q2 = qx * qx + qy * qy + qz * qz;
                if (q2 < 1e-300) continue;
                const double iq3 = 1.0 / (q2 * sqrt(q2));
                bx += (C[3 * j + 1] * qz - C[3 * j + 2] * qy) * iq3;
                by += (C[3 * j + 2] * qx - C[3 * j] * qz) * iq3;
                bz += (C[3 * j] * qy - C[3 * j + 1] * qx) * iq3;
            }
            ptr = skip[k];
        } else {
            ptr = k + 1;
        }
    }
    if (live) {
        B[3 * i] = bx;
        B[3 * i + 1] = by;
        B[3 * i + 2] = bz;
    }
}

extern "C" __global__ void near(const int ne, const long long* __restrict__ ptr, const int* __restrict__ col,
        const int* __restrict__ img, const float* __restrict__ gq, const double* __restrict__ T, const double* __restrict__ K,
        const double f, double* __restrict__ B)
{
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= ne) return;
    double bx = 0.0, by = 0.0, bz = 0.0;
    for (long long q = ptr[w] + lane; q < ptr[w + 1]; q += 32) {
        const int j = col[q];
        const double* R = T + 9 * img[q];
        const double k0 = K[3 * j], k1 = K[3 * j + 1], k2 = K[3 * j + 2];
        const double kx = R[0] * k0 + R[1] * k1 + R[2] * k2;
        const double ky = R[3] * k0 + R[4] * k1 + R[5] * k2;
        const double kz = R[6] * k0 + R[7] * k1 + R[8] * k2;
        const double g0 = (double)gq[3 * q], g1 = (double)gq[3 * q + 1], g2 = (double)gq[3 * q + 2];
        bx += ky * g2 - kz * g1;
        by += kz * g0 - kx * g2;
        bz += kx * g1 - ky * g0;
    }
    for (int o = 16; o > 0; o >>= 1) {
        bx += __shfl_down_sync(0xffffffffu, bx, o);
        by += __shfl_down_sync(0xffffffffu, by, o);
        bz += __shfl_down_sync(0xffffffffu, bz, o);
    }
    if (lane == 0) {
        B[3 * w] = f * (B[3 * w] - bx);
        B[3 * w + 1] = f * (B[3 * w + 1] - by);
        B[3 * w + 2] = f * (B[3 * w + 2] - bz);
    }
}
"""


def preorder(kids):
    """The tree in the order the CPU walk visits it (``field._tree_eval`` pops the second child first): order[p] is
    the node at position p, and skip[p] the position after its subtree."""
    nn = len(kids)
    order = np.empty(nn, np.int64)
    size = np.ones(nn, np.int64)
    for k in range(nn - 1, -1, -1):  # children have larger indices than their parent
        if kids[k, 0] >= 0:
            size[k] += size[kids[k, 0]] + size[kids[k, 1]]
    stack, p = [0], 0
    while stack:
        k = stack.pop()
        order[p] = k
        p += 1
        if kids[k, 0] >= 0:
            stack.append(kids[k, 0])
            stack.append(kids[k, 1])
    skip = np.arange(nn, dtype=np.int64) + size[order]
    return order, skip


@nb.njit(parallel=True, cache=True, fastmath=True)
def _walk_preorder(X, tsrc, Yp, Cp, pself, st, en, skip, leaf, cen, rad, J0, J1, theta):
    """``field._tree_eval`` over the pre-order with skip indices, without a stack: what the GPU's ``walk`` does per
    thread (the node arrays in pre-order)."""
    n, nn = X.shape[0], len(st)
    out = np.zeros((n, 3))
    th2 = theta * theta
    for i in nb.prange(n):
        bx = 0.0
        by = 0.0
        bz = 0.0
        k = 0
        while k < nn:
            rx = X[i, 0] - cen[k, 0]
            ry = X[i, 1] - cen[k, 1]
            rz = X[i, 2] - cen[k, 2]
            r2 = rx * rx + ry * ry + rz * rz
            if rad[k] * rad[k] < th2 * r2:
                ir3 = 1.0 / (r2 * np.sqrt(r2))
                ir5 = ir3 / r2
                bx += (J0[k, 1] * rz - J0[k, 2] * ry) * ir3
                by += (J0[k, 2] * rx - J0[k, 0] * rz) * ir3
                bz += (J0[k, 0] * ry - J0[k, 1] * rx) * ir3
                rr = (rx, ry, rz)
                for b in range(3):
                    for d in range(3):
                        jbd = J1[k, b, d]
                        if jbd == 0.0:
                            continue
                        for c in range(3):
                            if b == c:
                                continue
                            dK = (ir3 if c == d else 0.0) - 3.0 * rr[c] * rr[d] * ir5
                            a = 3 - b - c
                            sgn = 1.0 if (c - b) % 3 == 1 else -1.0
                            v = -sgn * jbd * dK
                            if a == 0:
                                bx += v
                            elif a == 1:
                                by += v
                            else:
                                bz += v
                k = skip[k]
            elif leaf[k]:
                for j in range(st[k], en[k]):
                    if pself[j] == tsrc[i]:
                        continue
                    qx = X[i, 0] - Yp[j, 0]
                    qy = X[i, 1] - Yp[j, 1]
                    qz = X[i, 2] - Yp[j, 2]
                    q2 = qx * qx + qy * qy + qz * qz
                    if q2 < 1e-300:
                        continue
                    iq3 = 1.0 / (q2 * np.sqrt(q2))
                    bx += (Cp[j, 1] * qz - Cp[j, 2] * qy) * iq3
                    by += (Cp[j, 2] * qx - Cp[j, 0] * qz) * iq3
                    bz += (Cp[j, 0] * qy - Cp[j, 1] * qx) * iq3
                k = skip[k]
            else:
                k += 1
        out[i, 0] = bx
        out[i, 1] = by
        out[i, 2] = bz
    return out


class CentroidField:
    """``SheetField.at_centroids`` of the field ``F`` (a built ``SheetField``) on a device: kind "gpu" (cupy) or
    "batched" (the pre-order walk on the host). Set up once; ``__call__(K)`` takes and returns host arrays."""

    def __init__(self, F, kind="gpu"):
        if kind not in ("gpu", "batched"):
            raise ValueError(f"kind is 'gpu' or 'batched', not {kind!r}")
        self.kind, self.F = kind, F
        mesh, img = F.mesh, F.img
        order, skip = preorder(F.kids)
        self.skip = skip
        self.st, self.en = F.st[order], F.en[order]
        self.leaf = F.kids[order, 0] < 0
        self.cen, self.rad = np.ascontiguousarray(F.cen[order]), np.ascontiguousarray(F.rad[order])
        # what every tree point is: the image m and the triangle of the sub-point it is, and its weight area * w
        nsub = len(F.sub_tri)
        m, sub = np.divmod(F.perm, nsub)
        self.ptri, self.pm = F.sub_tri[sub], m
        self.coef = mesh.area[self.ptri] * F.sub_w[sub]
        self.T = np.ascontiguousarray(img.T, float)
        self.factor = 4e-7 * np.pi / (4.0 * np.pi)  # MU0 / (4 pi) as field.py has it
        if kind == "batched":
            nn = len(self.st)
            self._J0, self._J1 = np.zeros((nn, 3)), np.zeros((nn, 3, 3))
            return
        import cupy as cp

        self.cp = cp
        mod = cp.RawModule(code=_SRC.replace("NTHREADS", str(THREADS)))
        self._k = {n: mod.get_function(n) for n in ("sources", "moments", "walk", "near")}
        i32 = lambda a: cp.asarray(np.ascontiguousarray(a, np.int32))
        f64 = lambda a: cp.asarray(np.ascontiguousarray(a, np.float64))
        self.npt, self.nn, self.Ne = len(F.Yp), len(self.st), mesh.Ne
        # targets in the tree's spatial order: the image idm's own points, first appearance of each triangle
        own = np.nonzero(self.pm == img.idm)[0]
        _, first = np.unique(self.ptri[own], return_index=True)
        tord = self.ptri[own][np.sort(first)]
        if len(tord) != mesh.Ne:  # (never: every triangle has a point in the identity image)
            tord = np.arange(mesh.Ne)
        self.d = dict(ptri=i32(self.ptri), pm=i32(self.pm), coef=f64(self.coef), T=f64(self.T), st=i32(self.st), en=i32(self.en),
                      skip=i32(skip), leaf=cp.asarray(self.leaf.astype(np.uint8)), cen=f64(self.cen), rad=f64(self.rad),
                      Y=f64(F.Yp), pself=i32(F.pself), X=f64(mesh.cent), tord=i32(tord),
                      ptr=cp.asarray(np.ascontiguousarray(F.ptr, np.int64)), col=i32(F.col), img=i32(F.pimg),
                      g=cp.asarray(np.ascontiguousarray(F.g, np.float32)))  # fmt: skip
        self.C = cp.empty((self.npt, 3))
        self.J = cp.empty((self.nn, 12))
        self.B = cp.empty((self.Ne, 3))
        self.nbytes = sum(int(a.nbytes) for a in self.d.values()) + self.C.nbytes + self.J.nbytes + self.B.nbytes

    def device_call(self, Kd):
        """B (Ne, 3) on the device for K (Ne, 3) float64 on the device."""
        d, k, n = self.d, self._k, THREADS
        Kd = self.cp.ascontiguousarray(Kd, dtype=self.cp.float64)
        k["sources"](((self.npt + n - 1) // n,), (n,), (np.int32(self.npt), d["ptri"], d["pm"], d["coef"], d["T"], Kd, self.C))
        k["moments"]((self.nn,), (n,), (d["st"], d["en"], d["cen"], d["Y"], self.C, self.J))
        k["walk"](((self.Ne + n - 1) // n,), (n,), (np.int32(self.Ne), np.int32(self.nn), d["tord"], d["X"], d["st"], d["en"], d["skip"], d["leaf"], d["cen"],
                                                   d["rad"], np.float64(self.F.theta**2), self.J, d["Y"], self.C, d["pself"], self.B))  # fmt: skip
        k["near"](((32 * self.Ne + n - 1) // n,), (n,), (np.int32(self.Ne), d["ptr"], d["col"], d["img"], d["g"], d["T"], Kd, np.float64(self.factor), self.B))
        return self.B

    def __call__(self, K):
        K = np.ascontiguousarray(K, float)
        if self.kind == "gpu":
            be = _backend()
            return be.host(self.device_call(be.to(K)))
        from .field import _moments, _near_apply

        F = self.F
        Cp = F._sources(K)
        _moments(F.Yp, Cp, self.st, self.en, self.cen, self._J0, self._J1)
        B = _walk_preorder(F.mesh.cent, np.arange(F.mesh.Ne), F.Yp, Cp, F.pself, self.st, self.en, self.skip, self.leaf, self.cen, self.rad,
                           self._J0, self._J1, F.theta)  # fmt: skip
        _near_apply(F.ptr, F.col, F.pimg, F.g, self.T, K, B)
        return self.factor * B


_BE = []


def _backend():
    if not _BE:
        from ..linalg.device import Backend

        _BE.append(Backend("gpu"))
    return _BE[0]
