"""The 2D model's operators as H-matrices (``linalg.hmat``), for meshes whose dense matrices do not fit:
``Model2D(..., compress=dict(...))``.

    M = mu0 Dx^T P Dx     P held as ONE H-matrix of all image terms; ``near`` is the sparse part of M
    Bxo, Byo              the self-field operators, likewise

Engine "compiled" (default, since 0.XX.0; ``em2d.hmat2d``): the entries are compiled functions of one pair, the ACA
a compiled loop over them in threads, and one H-matrix holds the sum over the images, a block being admissible only
if it is far from the image of the other cluster under EVERY map. Engine "python" (as before, and for a metric that
redefines its blocks): one ``KernelHMatrix`` per image term, each with its own tree of the mirrored sources, the
kernels being the dense path's numpy functions (``Model2D.metric``), block by block. Only its identity term is
symmetric in the stored sense and held halved; the folded matrix is symmetric whole (the image sets are closed under
inversion) and is held halved.

The folded matrix is the more accurate: a tolerance relative to the SUM of the images, where the terms of odd
images cancel, instead of relative to each term (on the block coil at 4560 unknowns the loss Q moved by 6e-5 from
the dense result with one matrix per term, by 3e-6 with one for all). It is also the more demanding of the
kernel: the closed form of the log kernel carries (d/L)^2 eps on distant pairs, a noise floor that the sum lifts to
the tolerance; the compiled entries integrate distant pairs by Gauss instead (``hmat2d.p_cart_pair``).

Why the near part of M matters. At small time steps M/dt dominates the Newton matrix, and a preconditioner
without it does not converge. ``CompressedM.near`` is what the compressed linear solve factorises.

The near part is a truncation of M, NOT Dx^T (P truncated) Dx. A stream-function unknown is a dipole (opposite
current densities on two neighbouring elements), and its interaction with a distant element is the small
difference of two entries of P. Where the cluster boundary runs between the two elements, one of the two
entries is stored and the other is not, and Dx^T P_near Dx then holds a monopole term in place of the
difference: eigenvalues 40 times larger than any the exact dipole block has, of both signs. The research code
factorised that matrix ("M_near is indefinite, and that is not the thing to fix"). Here an entry of M is kept
only if every pair of elements it is made of is stored (``_consistent``): on the block-coil benchmark at 4560
unknowns the number of eigenvalues of inv(M_near) M further than 0.5 from 1 falls from 159 to 89.

What is left after that is the long range of the SHEET CURRENTS: the net current of a sheet is a monopole, its
potential falls off logarithmically, and it drives the screening currents of every other sheet. ``sheet_far``
gives the part of that interaction the near field has lost, for the preconditioner to restore
(``Model2D._sheet_preconditioner``): 18 such eigenvalues are left instead of 89.

Ported from ``sc2d/model.py`` of the research code (``CompressedM``, ``CompressedOp``). Not ported: the
far-field row-sum lumping of the near part (``lump``), measured there as a loss of 2.5 times in iterations.
"""

import numba as nb
import numpy as np
import scipy.sparse as sp

from ..kernels import log2d, ring
from ..linalg.hmat import KernelHMatrix
from ..linalg.threads import resolve as resolve_threads
from . import hmat2d

MU0 = 4e-7 * np.pi
_HM_KEYS = ("leaf", "eta", "tol", "kmax", "dense_max", "threads", "far_dtype")
_PC_KEYS = ("pc", "pc_tol", "pc_leaf")  # the preconditioner's: read by the model, not by the H-matrices


def _centres(E):
    return np.column_stack([0.5 * (E[:, 0] + E[:, 2]), 0.5 * (E[:, 1] + E[:, 3])])


def _terms(model):
    """[(mirrored elements, sign, is the identity)] of the model's images."""
    E = model.E
    if model.metric.axisym:
        return [(ring._mirror_z(E, sz), sg, sz == 1.0) for sz, sg in ring.axi_terms(model.images)]
    return [(np.column_stack([x1, y1, x2, y2]), float(sg), mp[:4] == (1.0, 0.0, 0.0, 1.0))
            for (x1, y1, x2, y2, sg), mp in zip(model.images.images_of(E), model.images.maps, strict=True)]


class CompressedM:
    """M = scale Dx^T P Dx with P as H-matrices. Supports ``@`` on vectors and on (N, k) arrays, which is all the
    energy and loss books and ``inductance_uniform`` need. ``near``: the sparse part (CSC)."""

    def __init__(self, terms, Dx, DxT, scale):
        self.terms, self.Dx, self.DxT, self.scale = terms, Dx, DxT, scale
        self.shape = (Dx.shape[1], Dx.shape[1])
        near = sp.csr_matrix(self.shape)
        for sg, hm in terms:
            near = near + sg * _consistent(hm.near_csr(), Dx, DxT)
        self.near = (scale * near).tocsc()
        self._far = None
        self.storage = sum(h.storage + h.dense_entries for _, h in terms)  # entries of P held
        self.nbytes = sum(h.nbytes for _, h in terms)
        self.ranks = np.concatenate([h.ranks for _, h in terms]) if terms else np.zeros(0)
        self.n_matvec = 0

    def __matmul__(self, v):
        k = self.Dx @ np.asarray(v)
        acc = None
        for sg, hm in self.terms:
            y = hm.apply(k)
            acc = sg * y if acc is None else acc + sg * y
        self.n_matvec += 1
        return self.scale * (self.DxT @ acc)

    def sheet_far(self, Z, chunk=64):
        """(M - near) Z in single precision, for Z (N, ns) sparse: what the truncation has taken from the
        interaction of the columns of Z (uniform sheet currents) with everything. Computed once and kept:
        ns products with the H-matrices."""
        if self._far is None:
            ns = Z.shape[1]
            G = np.empty((self.shape[0], ns), np.float32)
            for c0 in range(0, ns, chunk):
                Zc = Z[:, c0 : c0 + chunk]
                G[:, c0 : c0 + chunk] = (self @ Zc.toarray()) - self.near @ Zc
            self._far = G
        return self._far

    def info(self):
        n = self.shape[0]
        return dict(image_terms=len(self.terms), images=sum(getattr(h, "n_images", 1) for _, h in self.terms), P_MB=round(self.nbytes / 1e6, 1), M_near_MB=round(self.near.nnz * 12 / 1e6, 1),
                    dense_M_MB=round(n * n * 8 / 1e6, 1), mean_rank=float(self.ranks.mean()) if len(self.ranks) else 0.0,
                    max_rank=int(self.ranks.max()) if len(self.ranks) else 0, blocks_at_kmax=int(sum(h.n_unconverged for _, h in self.terms)),
                    setup_s=round(sum(h.t_setup for _, h in self.terms), 2))  # fmt: skip


class CompressedOp:
    """One component of the self-field operator as H-matrices, one per image term. ``@`` only: the model's
    Jacobian is applied matrix-free, so the matrix itself is never needed. Not symmetric: nothing is halved."""

    def __init__(self, terms, scale):
        self.terms, self.scale = terms, scale
        n = terms[0][1].N if terms else 0
        self.shape = (n, n)
        self.storage = sum(h.storage + h.dense_entries for _, h in terms)
        self.nbytes = sum(h.nbytes for _, h in terms)
        self.ranks = np.concatenate([h.ranks for _, h in terms]) if terms else np.zeros(0)

    def __matmul__(self, v):
        k = np.asarray(v)
        acc = None
        for sg, hm in self.terms:
            y = hm.apply(k)
            acc = sg * y if acc is None else acc + sg * y
        return self.scale * acc

    def info(self):
        n = self.shape[0]
        return dict(MB=round(self.nbytes / 1e6, 1), dense_MB=round(n * n * 8 / 1e6, 1), mean_rank=float(self.ranks.mean()) if len(self.ranks) else 0.0,
                    setup_s=round(sum(h.t_setup for _, h in self.terms), 2))  # fmt: skip


def _consistent(Pn, Dx, DxT):
    """Dx^T Pn Dx restricted to the entries (i, j) for which Pn holds EVERY pair (e, f) of an element e of
    unknown i and an element f of unknown j. Pn: the stored near part of one image term (sparse)."""
    Db = Dx.copy()
    Db.data = np.ones_like(Db.data)
    pat = Pn.copy()
    pat.data = np.ones_like(pat.data)
    cnt = (Db.T @ pat @ Db).tocoo()
    nsup = np.asarray(Db.sum(axis=0)).ravel()
    keep = cnt.data > nsup[cnt.row] * nsup[cnt.col] - 0.5
    mask = sp.csr_matrix((np.ones(int(keep.sum())), (cnt.row[keep], cnt.col[keep])), shape=cnt.shape)
    return (DxT @ Pn @ Dx).tocsr().multiply(mask).tocsr()


def _hm_options(opt):
    o = {k: opt[k] for k in _HM_KEYS if k in opt}
    o.setdefault("tol", 1e-7)
    unknown = set(opt) - set(_HM_KEYS) - {"sym", "engine"} - set(_PC_KEYS)
    if unknown:
        raise ValueError(f"unknown compress option(s) {sorted(unknown)}; known: {sorted((*_HM_KEYS, 'sym', 'engine', *_PC_KEYS))}")
    if opt.get("engine", "compiled") not in ("compiled", "python"):
        raise ValueError(f"compress['engine'] is 'compiled' or 'python', not {opt['engine']!r}")
    return o


def _compiled(model, opt):
    """(kind of P, kind of B, maps, quadrature) if the model's kernels have compiled entries (``em2d.hmat2d``): the
    package's own two metrics, not a subclass that redefines a block. None otherwise, or with engine="python"."""
    from .model import Axisymmetric, Cartesian

    if opt.get("engine", "compiled") == "python":
        return None
    metric = model.metric
    if type(metric) is Cartesian:
        maps = [np.array([[a, b], [c, d]], float) for a, b, c, d, _ in model.images.maps]
        return hmat2d.P_CART, hmat2d.B_CART, maps, {}
    if type(metric) is Axisymmetric:
        maps = [np.diag([sz, 1.0]) for sz, _ in ring.axi_terms(model.images)]
        return hmat2d.P_AXI, hmat2d.B_AXI, maps, dict(order=metric.order, graded=metric.graded)
    return None


def build_M(model, opt, verbose=False):
    """M of the model as a ``CompressedM``. opt: tol (1e-7), leaf (64), eta (1.5), kmax (96), dense_max, sym
    (True), threads (``linalg.threads.default_threads()``; serial below ``hmat.PAR_MIN_ENTRIES``), far_dtype
    ("float64"; "float32" stores the low-rank factors in single precision, see ``KernelHMatrix``), engine
    ("compiled": one H-matrix of all image terms, compiled entries and ACA, ``em2d.hmat2d``; "python": one
    ``KernelHMatrix`` per image term on the numpy kernels, as before 0.XX.0, and always for a metric of one's own)."""
    o = _hm_options(opt)
    E, metric = model.E, model.metric
    Xc = _centres(E)
    cm = _compiled(model, opt)
    if cm is not None:
        kp, _, maps, quad = cm
        tm = _terms(model)
        sg = np.array([g for _, g, _ in tm])
        sym = opt.get("sym", True) and hmat2d.closed_under_inversion(maps, list(sg))
        hm = hmat2d.HMatrix2D(kp, Xc, E, np.stack([Em for Em, _, _ in tm]), sg, maps, sym=sym, verbose=verbose, **quad, **o)
        return CompressedM([(1.0, hm)], model.Dx, model.DxT, MU0)
    terms = []
    for Em, sg, ident in _terms(model):
        kern = lambda I, J, Em=Em: metric.P_block(E[I], Em[J])
        if ident:
            hm = KernelHMatrix(Xc, kern, sym=opt.get("sym", True), verbose=verbose, **o)
        else:
            hm = KernelHMatrix(Xc, kern, Y=_centres(Em), verbose=verbose, **o)
        terms.append((float(sg), hm))
    return CompressedM(terms, model.Dx, model.DxT, MU0)


def build_field(model, opt, verbose=False):
    """(Bxo, Byo) of the model as ``CompressedOp``s: one H-matrix of all image terms per component (engine
    "compiled"), or an H-matrix per image term and component (engine "python")."""
    o = _hm_options(opt)
    metric = model.metric
    px, py = model.xc, model.yc
    X = np.column_stack([px, py])
    cm = _compiled(model, opt)
    if cm is not None:
        _, kb, maps, quad = cm
        if "order" in quad:
            quad = dict(quad, order=min(quad["order"], 8))  # the field's order, as ``Axisymmetric.B_block``
        tm = _terms(model)
        sg = np.array([g for _, g, _ in tm])
        F = np.stack([Em for Em, _, _ in tm])
        R = np.column_stack([px, py, px, py])
        ops = [hmat2d.HMatrix2D(kb, X, R, F, sg, maps, comp=c, verbose=verbose, **quad, **o) for c in (0, 1)]
        return CompressedOp([(1.0, ops[0])], MU0), CompressedOp([(1.0, ops[1])], MU0)
    tx, ty = [], []
    for Em, sg, _ in _terms(model):
        Y = _centres(Em)
        for comp, acc in ((0, tx), (1, ty)):
            kern = lambda I, J, Em=Em, comp=comp: metric.B_block(px[I], py[I], Em[J])[comp]
            acc.append((float(sg), KernelHMatrix(X, kern, Y=Y, verbose=verbose, **o)))
    return CompressedOp(tx, MU0), CompressedOp(ty, MU0)


@nb.njit(nogil=True, cache=True)
def _hk_prep(data, rows, cols):
    return 0


@nb.njit(nogil=True, cache=True)
def _hk_row(data, ctx, rows, cols, i, out):
    """Row rows[i] of P between the elements, all image terms, on the columns ``cols`` (Cartesian metric)."""
    E, Em, sg = data
    e = E[rows[i]]
    for jj in range(len(cols)):
        s = 0.0
        for t in range(len(sg)):
            f = Em[t, cols[jj]]
            s += sg[t] * log2d.seg_seg_pair(e[0], e[1], e[2], e[3], f[0], f[1], f[2], f[3])
        out[jj] = s


@nb.njit(nogil=True, cache=True)
def _hk_col(data, ctx, rows, cols, j, out):
    E, Em, sg = data
    for ii in range(len(rows)):
        e = E[rows[ii]]
        s = 0.0
        for t in range(len(sg)):
            f = Em[t, cols[j]]
            s += sg[t] * log2d.seg_seg_pair(e[0], e[1], e[2], e[3], f[0], f[1], f[2], f[3])
        out[ii] = s


def build_hodlr(model, tol=1e-3, leaf=128, verbose=False, threads=None):
    """P of the model, all image terms summed, in the hierarchical off-diagonal low-rank format
    (``linalg.hodlr``), on the elements: what ``Model2D._hlu_preconditioner`` factorises. threads: for the compression (Cartesian;
    default ``linalg.threads.default_threads()``).

    On the elements and not on the unknowns, because there the Newton matrix is a kernel matrix plus a
    DIAGONAL: Dx is square and invertible (per sheet it is the difference of neighbouring stream-function
    values, the first of which is pinned), so that

        M / dt + Dx^T diag(hd) Dx = Dx^T (mu0 P / dt + diag(hd)) Dx

    and the stream-function system is solved through the current densities, with two sparse triangular solves
    around it. The entries are the dense path's own (``Model2D.metric``)."""
    from ..linalg.hodlr import Hodlr

    E, metric = model.E, model.metric
    terms = [(Em, sg) for Em, sg, _ in _terms(model)]

    def block(I, J):
        out = None
        for Em, sg in terms:
            b = sg * np.asarray(metric.P_block(E[I], Em[J]))
            out = b if out is None else out + b
        return out

    # Cartesian: the off-diagonal blocks through the compiled pair integral, in threads. (The axisymmetric kernel is
    # a graded quadrature in numpy; its blocks go through ``block``, one row at a time.)
    kernel = None
    if not metric.axisym and type(metric).P_block is _cartesian_P_block():
        kernel = (_hk_prep, _hk_row, _hk_col, (np.ascontiguousarray(E, float), np.ascontiguousarray([Em for Em, _ in terms], float), np.array([sg for _, sg in terms], float)))
    return Hodlr(_centres(E), block, leaf=leaf, tol=tol, verbose=verbose, kernel=kernel, threads=resolve_threads(threads))


def _cartesian_P_block():
    from .model import Cartesian

    return Cartesian.P_block
