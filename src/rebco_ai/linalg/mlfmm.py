"""The far field of the point kernel by Project-Rat's MLFMM: a PROTOTYPE, an option only (docs/dev/MLFMM_FARFIELD.md).

    K_ij = sum_m  w_m / |x_i - (R_m x_j + t_m)|            (the identity image leaves out i = j)

the kernel of ``hmat_point.PointHMatrix``, which this stands in for where ``compress=dict(far="mlfmm")``: the
same ``apply(Q)``, so that the near correction C, made against exactly this kernel, still holds. It is not to
become a default before the owner has agreed the formulation (MLFMM_FARFIELD.md section 7).

How the contract of MLFMM_FARFIELD.md section 3 is met:
  F1  images: every image m is a copy of the sources at R_m x + t_m carrying w_m q; the targets stay. RAT is
      never asked to rotate a current: the columns of Q are three independent channels of a scalar kernel.
  F2  RAT drops pairs closer than 1 um. That removes the identity image's i = j and nothing else as long as no
      other pair is that close: the coordinates go to RAT multiplied by s, chosen so that the closest other pair
      is at least 1 mm apart after scaling, and the result is multiplied by s (the kernel is homogeneous of
      degree -1). A pair at zero distance other than i = j (a point on a mirror plane with an even weight) is
      refused, as ``hmat_point._k`` would give inf for it.
  F3  sub-points, sub = (ptr, Y, W) as for ``PointHMatrix``: element i stands for its sub-points Y[ptr[i]:ptr[i+1]]
      with the weights W, and K_ij = sum_m w_m sum_a sum_b W_a W_b / |y_a - g_m y_b|, the identity image's i = j
      left out whole. RAT is given the sub-points as targets and as sources carrying W_b q_j, and its potentials are
      gathered back with W_a. RAT drops only each sub-point's pair with itself (F2 now counts every other pair of
      sub-points, those of one element included), so the pairs between different sub-points of the same element
      under the identity image are in its sum and are subtracted afterwards: a diagonal D_i = sum_{a != b in i}
      W_a W_b / |y_a - y_b|, exact, computed once. RAT's own value of those pairs carries its rounding (fp32: 1e-7), and
      the subtraction leaves it, amplified by D_i over the element's whole potential. For needles and far points the
      sub-points of an element are as far apart as its neighbours and the ratio is of order one; sub-points far
      closer to each other than to anything else (0.3 um apart, elements cm apart) would lose digits: 3e-8 in
      float64 in the test that found it.
  F4  three channels per call; Q with k columns takes ceil(k / 3) products.

RAT runs in one of two ways, ``backend``:
  "ext"   in process, through the extension ``ext/rat`` (modules ``_rebco_rat_fp32`` / ``_rebco_rat_fp64``, built on
          lxplus against ``rat_build.sh``'s archive, docs/dev/RAT_BUILD.md; D34 point 4). The image copies are made
          and filled in C++ from the (sub-)points' q; per product, q (M x 3) goes in and M x 3 comes back, read and
          written in place. The two precisions link RAT libraries of the same soname, so one process holds one of them:
          after the first, the other falls back to the pipe.
  "pipe"  a separate process (``rat_bench`` in its serve mode), which keeps the tree between products; n_img x M x 3
          float64 cross a pipe per product. ``rat`` is the build's ``run_rat.sh``, or the environment variable
          REBCO_RAT. The process sees ``RAT_NUM_THREADS`` = ``threads``.
  "auto"  (default) the extension when it imports for ``prec``, else the pipe. REBCO_RAT_BACKEND overrides it.
"""

import importlib
import json
import os
import subprocess
import tempfile
import time
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

__all__ = ["MlfmmPointOperator", "extension"]

_EXT = {}  # prec -> the imported module, or None when it did not import


def extension(prec="fp32"):
    """The in-process binding for ``prec`` ("fp32" or "fp64"), or None: not built, not on the path, or the other
    precision already loaded in this process (both link a libratmlfmm.so.3.003, and the loader keeps the first)."""
    if prec not in ("fp32", "fp64"):
        raise ValueError(f"linalg.mlfmm: prec is 'fp32' or 'fp64', not {prec!r}")
    if prec in _EXT:
        return _EXT[prec]
    if any(m is not None for m in _EXT.values()):
        return None
    try:
        mod = importlib.import_module(f"_rebco_rat_{prec}")
    except ModuleNotFoundError:
        mod = None
    except ImportError as e:  # built, but its libraries do not load: say so, then use the pipe
        warnings.warn(f"linalg.mlfmm: the extension _rebco_rat_{prec} does not load ({e}); the pipe is used", stacklevel=2)
        mod = None
    _EXT[prec] = mod
    return mod


def _own_pairs(ptr, Y, W):
    """D_i = sum over the pairs a != b of element i's sub-points of W_a W_b / |y_a - y_b| (F3), by groups of equal count."""
    cnt = np.diff(ptr)
    D = np.zeros(len(cnt))
    for c in np.unique(cnt[cnt > 1]):
        el = np.nonzero(cnt == c)[0]
        ix = ptr[el][:, None] + np.arange(c)
        P, Wc = Y[ix], W[ix]
        d = np.linalg.norm(P[:, :, None, :] - P[:, None, :, :], axis=-1)
        if np.any(d[:, ~np.eye(c, dtype=bool)] <= 0.0):
            raise ValueError("linalg.mlfmm: two sub-points of one element coincide")
        d[:, np.arange(c), np.arange(c)] = np.inf
        D[el] = np.einsum("ea,eb,eab->e", Wc, Wc, 1.0 / d)
    return D


class MlfmmPointOperator:
    """X (N, 3): the points (sources and targets). images: [(R, t, w)] as for ``PointHMatrix``, or None (the
    identity alone). device: "gpu" or "cpu". num_exp: RAT's expansion order (MLFMM_FARFIELD.md section 4: 5 to 6
    for e_max about 1e-4 in fp32); large_ilist: RAT's large interaction list. prec: "fp32" or "fp64", the device
    build. backend: "auto", "ext" or "pipe" (module docstring). Further keywords of ``PointHMatrix`` (tol, leaf,
    eta) are accepted and ignored, so that the two are interchangeable in the callers."""

    def __init__(self, X, images=None, sub=None, rat=None, device="gpu", num_exp=6, large_ilist=0, prec="fp32", threads=None, backend="auto", **_ignored):
        t0 = time.perf_counter()
        X = np.ascontiguousarray(X, float)
        self.N = len(X)
        # F3: the points RAT sees (T, the targets) and how they gather to the elements (G, N x M, the weights)
        if sub is None:
            T, self.G, self.D = X, None, None
        else:
            ptr, T, W = np.asarray(sub[0], np.int64), np.ascontiguousarray(sub[1], float), np.asarray(sub[2], float)
            cnt = np.diff(ptr)
            if len(ptr) != self.N + 1 or ptr[0] != 0 or ptr[-1] != len(T) or len(W) != len(T) or np.any(cnt < 1):
                raise ValueError("linalg.mlfmm: sub = (ptr (N + 1,), Y (M, 3), W (M,)) with at least one sub-point per point")
            self.G = sp.csr_matrix((W, np.arange(len(T)), ptr), shape=(self.N, len(T)))
            self.D = _own_pairs(ptr, T, W)
        img = [(np.eye(3), np.zeros(3), 1.0)] if images is None else [(np.asarray(R, float), np.asarray(t, float), float(w)) for R, t, w in images]
        self.w = np.array([w for _, _, w in img])
        self.M = len(T)
        # F2: the closest pair other than a (sub-)point and itself under the identity image, one image at a time
        ident = [m for m, (R, t, _) in enumerate(img) if np.allclose(R, np.eye(3)) and np.allclose(t, 0.0)]
        if len(ident) != 1:
            raise ValueError("linalg.mlfmm: the images must contain the identity exactly once")
        tree = cKDTree(T)
        dmin = np.inf
        for m, (R, t, _) in enumerate(img):
            d, _ = tree.query(T @ R.T + t, k=2 if m == ident[0] else 1)
            dmin = min(dmin, float((d[:, 1] if m == ident[0] else d).min()))
        if dmin <= 0.0:
            raise ValueError("linalg.mlfmm: a point coincides with an image of a point other than itself (a point on a mirror plane?)")
        self.scale = max(1.0, 1e-3 / dmin)
        self.dmin = dmin
        self.device, self.num_exp, self.large_ilist, self.prec = device, int(num_exp), int(large_ilist), prec
        backend = os.environ.get("REBCO_RAT_BACKEND", backend) if backend == "auto" else backend
        if backend not in ("auto", "ext", "pipe"):
            raise ValueError(f"linalg.mlfmm: backend is 'auto', 'ext' or 'pipe', not {backend!r}")
        mod = extension(prec) if backend in ("auto", "ext") else None
        if backend == "ext" and mod is None:
            raise RuntimeError(f"linalg.mlfmm: backend='ext' but _rebco_rat_{prec} is not importable (built by ext/rat/build.sh on lxplus, "
                               "run through docs/dev/profile_3d/with_rat.py --ext; docs/dev/RAT_BUILD.md)")  # fmt: skip
        self._p = self._ext = None
        self.ns = len(img) * self.M
        if mod is not None:
            self.backend = "ext"
            if threads:  # RAT reads it when it makes its thread pool; process-wide
                os.environ["RAT_NUM_THREADS"] = str(int(threads))
            s = self.scale
            Rm = np.ascontiguousarray([R for R, _, _ in img], float).reshape(-1, 3, 3)
            tm = np.ascontiguousarray([t * s for _, t, _ in img], float).reshape(-1, 3)
            self._ext = mod.Far(np.ascontiguousarray(T * s), Rm, tm, np.ascontiguousarray(self.w), device == "gpu", self.num_exp,
                                64.0, self.large_ilist, s / 1e-7, int(threads or 0))  # fmt: skip
            self._buf = np.empty((self.M, 3))
        else:
            self.backend = "pipe"
            self._start_pipe(img, T, rat, threads, prec, device)
        self.n_products = 0
        self.t_products = 0.0
        self.t_setup = time.perf_counter() - t0

    def _start_pipe(self, img, T, rat, threads, prec, device):
        Y = np.vstack([T @ R.T + t for R, t, _ in img])
        rat = rat or os.environ.get("REBCO_RAT")
        if not rat:
            raise RuntimeError("linalg.mlfmm: no RAT build; pass rat=.../prefix/run_rat.sh or set REBCO_RAT, or build the extension (docs/dev/RAT_BUILD.md)")
        env = dict(os.environ)
        if threads:
            env["RAT_NUM_THREADS"] = str(int(threads))
        self._log = tempfile.NamedTemporaryFile(prefix="rat_serve_", suffix=".log", delete=False)  # noqa: SIM115  (the process writes to it)
        self._p = subprocess.Popen([rat, prec, "-", "-", f"serve-{device}", str(self.num_exp), "64", "0", str(self.large_ilist), "0", "A"],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, env=env)  # fmt: skip
        self._send(np.array([len(Y), self.M], np.int64), np.ascontiguousarray(Y * self.scale), np.ascontiguousarray(T * self.scale))
        if np.frombuffer(self._read(8), np.int64)[0] != 0:
            raise RuntimeError("linalg.mlfmm: RAT did not start: " + self.log())

    def _send(self, *arrays):
        for a in arrays:
            self._p.stdin.write(a.tobytes())
        self._p.stdin.flush()

    def _read(self, nbytes):
        buf = self._p.stdout.read(nbytes)
        if buf is None or len(buf) != nbytes:
            raise RuntimeError("linalg.mlfmm: RAT ended: " + self.log())
        return buf

    def log(self):
        if self._p is None:
            return ""
        try:
            with open(self._log.name) as f:
                return f.read()[-2000:]
        except OSError:
            return ""

    def apply(self, Q):
        """K Q for Q (N,) or (N, k)."""
        t0 = time.perf_counter()
        Q = np.asarray(Q, float)
        one = Q.ndim == 1
        Q2 = Q[:, None] if one else Q
        out = np.zeros((self.N, Q2.shape[1]))
        for c0 in range(0, Q2.shape[1], 3):
            k = min(3, Q2.shape[1] - c0)
            q = np.zeros((self.N, 3))
            q[:, :k] = Q2[:, c0 : c0 + 3]
            qs = q if self.G is None else self.G.T @ q
            if self._ext is not None:
                self._ext.apply(np.ascontiguousarray(qs), self._buf)  # the images' copies and weights in C++
                Yc = self._buf
            else:
                Qs = np.ascontiguousarray(np.vstack([w * qs for w in self.w]))
                self._send(np.array([1], np.int64), Qs)
                Yc = np.frombuffer(self._read(24 * self.M), np.float64).reshape(self.M, 3) * self.scale
            if self.G is not None:
                Yc = self.G @ Yc - self.D[:, None] * q
            out[:, c0 : c0 + 3] = Yc[:, :k]  # a copy: the extension's buffer is reused
            self.n_products += 1
        self.t_products += time.perf_counter() - t0
        return out[:, 0] if one else out

    def to_device(self, device):
        """For the callers' ``PointHMatrix(...).to_device(device)``: the device was chosen at construction."""
        return self

    def info(self):
        return dict(kind="mlfmm (Project-Rat, prototype)", backend=self.backend, device=self.device, num_exp=self.num_exp, large_ilist=self.large_ilist, prec=self.prec, sources=self.ns,
                    targets=self.M, scale=self.scale, setup_s=round(self.t_setup, 3), products=self.n_products,
                    product_s=round(self.t_products / max(self.n_products, 1), 5), megabytes=0.0, rat=self._rat_stats())  # fmt: skip

    def _rat_stats(self):
        if self._ext is not None:
            return dict(self._ext.stats())
        out = {}
        for ln in self.log().splitlines():
            if ln.startswith("{"):
                try:
                    out.update(json.loads(ln))
                except ValueError:
                    pass
        return out

    def close(self):
        self._ext = None  # frees RAT's tree (and the device's memory) once Python drops it
        p = getattr(self, "_p", None)
        if p is not None and p.poll() is None:
            try:
                p.stdin.write(np.array([0], np.int64).tobytes())
                p.stdin.close()
                p.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                p.kill()

    def __del__(self):
        self.close()
