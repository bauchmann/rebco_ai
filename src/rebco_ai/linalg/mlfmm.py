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
  F3  needle sub-points: not in the prototype (``sub`` refused).
  F4  three channels per call; Q with k columns takes ceil(k / 3) products.

RAT runs as a separate process (``rat_bench`` in its serve mode, built by ``docs/dev/profile_3d/rat_build.sh``),
which keeps the tree between products; the vectors cross a pipe in float64. ``rat`` is the build's
``run_rat.sh``, or the environment variable REBCO_RAT. The process sees ``RAT_NUM_THREADS`` = ``threads``.
"""

import json
import os
import subprocess
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["MlfmmPointOperator"]


class MlfmmPointOperator:
    """X (N, 3): the points (sources and targets). images: [(R, t, w)] as for ``PointHMatrix``, or None (the
    identity alone). device: "gpu" or "cpu". num_exp: RAT's expansion order (MLFMM_FARFIELD.md section 4: 5 to 6
    for e_max about 1e-4 in fp32); large_ilist: RAT's large interaction list. prec: "fp32" or "fp64", the device
    build. Further keywords of ``PointHMatrix`` (tol, leaf, eta) are accepted and ignored, so that the two are
    interchangeable in the callers."""

    def __init__(self, X, images=None, sub=None, rat=None, device="gpu", num_exp=6, large_ilist=0, prec="fp32", threads=None, **_ignored):
        if sub is not None:
            raise NotImplementedError("linalg.mlfmm: needle sub-points (needle_far) are not in the prototype (MLFMM_FARFIELD.md F3)")
        t0 = time.perf_counter()
        X = np.ascontiguousarray(X, float)
        self.N = len(X)
        img = [(np.eye(3), np.zeros(3), 1.0)] if images is None else [(np.asarray(R, float), np.asarray(t, float), float(w)) for R, t, w in images]
        self.w = np.array([w for _, _, w in img])
        Y = np.vstack([X @ R.T + t for R, t, _ in img])
        # F2: the closest pair other than a point and itself under the identity image
        tree = cKDTree(Y)
        d, j = tree.query(X, k=2)
        ident = [m for m, (R, t, _) in enumerate(img) if np.allclose(R, np.eye(3)) and np.allclose(t, 0.0)]
        if len(ident) != 1:
            raise ValueError("linalg.mlfmm: the images must contain the identity exactly once")
        own = ident[0] * self.N + np.arange(self.N)  # where the identity image's copy of each point sits in Y
        other = np.where(j[:, 0] == own, d[:, 1], d[:, 0])
        dmin = float(other.min())
        if dmin <= 0.0:
            raise ValueError("linalg.mlfmm: a point coincides with an image of a point other than itself (a point on a mirror plane?)")
        self.scale = max(1.0, 1e-3 / dmin)
        self.dmin = dmin
        self.device, self.num_exp, self.large_ilist, self.prec = device, int(num_exp), int(large_ilist), prec
        rat = rat or os.environ.get("REBCO_RAT")
        if not rat:
            raise RuntimeError("linalg.mlfmm: no RAT build; pass rat=.../prefix/run_rat.sh or set REBCO_RAT (docs/dev/RAT_BUILD.md)")
        env = dict(os.environ)
        if threads:
            env["RAT_NUM_THREADS"] = str(int(threads))
        self._log = tempfile.NamedTemporaryFile(prefix="rat_serve_", suffix=".log", delete=False)  # noqa: SIM115  (the process writes to it)
        self._p = subprocess.Popen([rat, prec, "-", "-", f"serve-{device}", str(self.num_exp), "64", "0", str(self.large_ilist), "0", "A"],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, env=env)  # fmt: skip
        self._send(np.array([len(Y), self.N], np.int64), np.ascontiguousarray(Y * self.scale), np.ascontiguousarray(X * self.scale))
        if np.frombuffer(self._read(8), np.int64)[0] != 0:
            raise RuntimeError("linalg.mlfmm: RAT did not start: " + self.log())
        self.ns = len(Y)
        self.n_products = 0
        self.t_products = 0.0
        self.t_setup = time.perf_counter() - t0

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
            q = np.zeros((self.N, 3))
            q[:, : min(3, Q2.shape[1] - c0)] = Q2[:, c0 : c0 + 3]
            Qs = np.ascontiguousarray(np.vstack([w * q for w in self.w]))
            self._send(np.array([1], np.int64), Qs)
            Yc = np.frombuffer(self._read(24 * self.N), np.float64).reshape(self.N, 3)
            out[:, c0 : c0 + 3] = Yc[:, : min(3, Q2.shape[1] - c0)] * self.scale
            self.n_products += 1
        self.t_products += time.perf_counter() - t0
        return out[:, 0] if one else out

    def to_device(self, device):
        """For the callers' ``PointHMatrix(...).to_device(device)``: the device was chosen at construction."""
        return self

    def info(self):
        return dict(kind="mlfmm (Project-Rat, prototype)", device=self.device, num_exp=self.num_exp, large_ilist=self.large_ilist, prec=self.prec, sources=self.ns,
                    targets=self.N, scale=self.scale, setup_s=round(self.t_setup, 3), products=self.n_products,
                    product_s=round(self.t_products / max(self.n_products, 1), 5), megabytes=0.0, rat=self._rat_stats())  # fmt: skip

    def _rat_stats(self):
        out = {}
        for ln in self.log().splitlines():
            if ln.startswith("{"):
                try:
                    out.update(json.loads(ln))
                except ValueError:
                    pass
        return out

    def close(self):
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
