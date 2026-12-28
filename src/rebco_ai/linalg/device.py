"""Vectors that stay on the device through a whole operator application (audit R5, 0.93.0).

With ``compress=dict(device="gpu")`` until 0.93.0 only the far-field H-matrix product ran on the GPU: every product
sent its vector there and the result back, and the near-field correction, the maps from the unknowns to the
current densities and the Krylov arithmetic stayed on the CPU. A ``Backend`` holds what an operator needs to run
end to end in one array library: cupy with cupyx's sparse matrices on a GPU, or numpy with scipy's (``"batched"``,
the same code on the CPU, which is how a machine without a GPU tests it).

What stays on the host: the preconditioner (sparse triangular solves port badly to a GPU), so a flexible GMRES on
the device sends one vector to the host and one back per iteration, and nothing else.

``transfers`` counts the bytes and calls each way, so that a run can say what crossed the bus.
"""

import numpy as np
import scipy.sparse as sp

# Below this many points (triangles of a sheet model, tetrahedra of a volume model) ``device="gpu"`` runs on the CPU.
# Measured on an lxplus GPU node against its 8 cores (job 20261130_111824_r5_prod_fused_69d6be, PERFORMANCE.md
# "Vectors resident on the GPU"): with the fused kernel a resident product is faster than the CPU's at every size
# measured, from 4000 points (0.9 against 1.4 ms) to 120 000 (16 against 55-98 ms). Below 4000 it was not measured,
# and a run there is short anyway.
GPU_MIN_POINTS = 4_000
#: Threads per block of the CUDA kernels (the operator's product in ``linalg.hmat_gpu``, the field in
#: ``em3d.field_gpu``): one number since 0.122.10.
CUDA_THREADS = 128

transfers = dict(to_device_calls=0, to_device_bytes=0, to_host_calls=0, to_host_bytes=0)


def reset_transfers():
    for k in transfers:
        transfers[k] = 0


class Backend:
    """kind: "gpu" (cupy; RuntimeError where there is none) or "batched" (numpy and scipy.sparse)."""

    def __init__(self, kind):
        if kind == "gpu":
            import cupy
            import cupyx.scipy.sparse as csp

            self.xp, self._sp, self.gpu = cupy, csp, True
        elif kind == "batched":
            self.xp, self._sp, self.gpu = np, sp, False
        else:
            raise ValueError(f"Backend is 'gpu' or 'batched', not {kind!r}")
        self.kind = kind

    def to(self, a):
        """A host array on the device (float64 or complex128 kept, contiguous)."""
        a = np.ascontiguousarray(a)
        if self.gpu:
            transfers["to_device_calls"] += 1
            transfers["to_device_bytes"] += a.nbytes
        return self.xp.asarray(a)

    def host(self, a):
        """A device array on the host (numpy)."""
        if self.gpu:
            transfers["to_host_calls"] += 1
            transfers["to_host_bytes"] += a.nbytes
            return self.xp.asnumpy(a)
        return np.asarray(a)

    def csr(self, A):
        """A scipy sparse matrix as a CSR matrix of the backend (float64, int32 indices on the GPU)."""
        A = sp.csr_matrix(A)
        if not self.gpu:
            return A
        if A.nnz >= 2**31 - 1:
            raise ValueError("a sparse matrix with 2^31 entries or more does not go to the GPU (cuSPARSE's int32 indices)")
        A = sp.csr_matrix((A.data.astype(np.float64), A.indices.astype(np.int32), A.indptr.astype(np.int32)), shape=A.shape)
        transfers["to_device_calls"] += 1
        transfers["to_device_bytes"] += A.data.nbytes + A.indices.nbytes + A.indptr.nbytes
        return self._sp.csr_matrix(A)

    def wrap_host(self, f):
        """f(numpy vector) -> numpy vector as a function of device vectors (the preconditioner's solve)."""
        if not self.gpu:
            return f
        return lambda v: self.to(f(self.host(v)))


def resident_far(H, backend):
    """The far-field operator's product on device arrays: ``PointHMatrix.apply_resident`` where it has one (an H-matrix
    moved to the same device), else through the host (Project-Rat's MLFMM, which keeps its own device)."""
    f = getattr(H, "apply_resident", None)
    if f is not None and getattr(H, "device", None) == backend.kind:
        return f
    return lambda Q: backend.to(H.apply(backend.host(Q)))


def choose_device(device, points, gpu_min=None):
    """The device a compressed operator of this many points runs on: "gpu" falls back to None (the CPU) below
    ``gpu_min`` (default ``GPU_MIN_POINTS``), so that small models do not pay launches and transfers for nothing.
    Returns (device, note), note saying why the device was not taken (or None)."""
    if device != "gpu":
        return device, None
    lim = GPU_MIN_POINTS if gpu_min is None else int(gpu_min)
    if points < lim:
        return None, f"device='gpu' asked for {points} points, below gpu_min = {lim}: the CPU"
    return device, None
