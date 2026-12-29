"""The inductance operator of the 3D stream-function model without its dense matrix.

    M v = mu0 / (4 pi) sum_c Wc^T P^c (Wc v),      P^c q = A H_c (A q) + C_c q

    H_c   H-matrix of the image-summed point kernel on the centroids (``linalg.hmat_point``): the far field
    C_c   sparse: for the pairs closer than ``near_factor`` sizes, the exact Galerkin integral minus the point
          value that H_c holds for them, and the exact self terms

which is the dense operator of ``operators.laplace_dense`` to the ACA tolerance. Components of the current that
share their image weights share H and C.

For the preconditioner of the Newton systems, ``near_matrix`` gives a sparse matrix of the near field alone:
the pairs closer than ``pc_factor`` sizes. Cut off plainly it is not positive definite (the research code's
24-tape stacks stalled on it); with the kernel shifted, 1/r - 1/r_c on the kept pairs, it is, because
(1/r - 1/r_c)_+ has a non-negative Fourier transform and vanishes at the cut.

Ported from ``striation/surfT_fast.py`` (``FastM``) and ``striation/surfT_img.py`` (``ImgFastM``).
"""

import time

import numba as nb
import numpy as np
import scipy.sparse as sp

from ..linalg.hmat_point import PointHMatrix, _k
from ..linalg.threads import default_threads
from . import operators
from .operators import MU0


def far_operator(far, X, images, sub=None, tol=1e-7, leaf=64, eta=1.5, threads=None, device=None, far_options=None, far_dtype=None, gpu_kernel="fused"):
    """The far field of the point kernel on the points X with the images: ``PointHMatrix`` (far="hmat") or
    Project-Rat's MLFMM (far="mlfmm", ``linalg.mlfmm``, an option, never the default: DECISIONS D34,
    MLFMM_FARFIELD.md). The two have the same ``apply``, so the near correction made against the point kernel holds
    with either. far_options: for the MLFMM (rat, num_exp, large_ilist, prec, device); device defaults to "gpu".
    far_dtype: storage of the H-matrix's low-rank factors (``PointHMatrix``; None: float32 where tol allows it, D40).
    gpu_kernel: the H-matrix's product on a GPU, "fused" or "batched" (``PointHMatrix.to_device``)."""
    if far == "mlfmm":
        from ..linalg.mlfmm import MlfmmPointOperator

        return MlfmmPointOperator(X, images, sub=sub, threads=threads, **{"device": device or "gpu", **(far_options or {})})
    if far != "hmat":
        raise ValueError(f"far is 'hmat' or 'mlfmm', not {far!r}")
    return PointHMatrix(X, images, leaf=leaf, eta=eta, tol=tol, threads=threads, sub=sub, far_dtype=far_dtype).to_device(device, kernel=gpu_kernel)


@nb.njit(parallel=True, cache=True)
def _csr_matmat(indptr, indices, data, X):
    """C X for a CSR matrix and a dense (n, k) array, rows in parallel (scipy's product is serial, and with 200
    to 300 near pairs per triangle it was half of the operator's time)."""
    n, k = len(indptr) - 1, X.shape[1]
    Y = np.zeros((n, k))
    for i in nb.prange(n):
        for q in range(indptr[i], indptr[i + 1]):
            j = indices[q]
            a = data[q]
            for c in range(k):
                Y[i, c] += a * X[j, c]
    return Y


#: Above this many entries the near matrix times a dense array runs through ``_csr_matmat``; below it scipy's serial
#: product is as fast and starts no threads. One number since 0.122.10: it stood in four places (the sheets'
#: operator twice, the mixed and the volume operator).
CSR_PAR_MIN_NNZ = 200_000


def shifted_near(ex, d, mi, mj, di, dj, factor, shift=True, rule="pair", dmax=None):
    """THE near matrix of a 1/r operator for a preconditioner (ALGORITHMS dup. 21; one rule in one place since
    0.122.46, where the sheets, the mixed operator and the volume each wrote it out).

    Of the pairs (ex: their exact values, d: the distance of their centres, mi and mj: the two elements' measures,
    area or volume, di and dj: their sizes) those within ``factor`` sizes of the larger element are kept, and the
    kernel is SHIFTED: what a point kernel would give at the cut-off, mi mj / r_c, is taken off, so that the kept
    part goes to zero at the cut-off instead of breaking off. A 1/r matrix that is simply truncated is not
    positive definite (the parent repository's research code met it; a factorisation that assumes it then
    fails); 1/r - 1/r_c on r < r_c is the kernel of a positive operator.

    rule: where the cut-off r_c is.
      "pair"    factor x the larger of the two sizes: every pair's kernel vanishes at its own cut-off. The sheets
                and the mixed operator, whose meshes are graded by factors of ten and more.
      "global"  factor x ``dmax``, the largest size of the mesh, for every pair (and the pairs AT the reach are
                kept, d <= reach): the volume conductor, ported so from the research code. On a mesh of one size
                the two are the same rule.
    Returns (keep, values): the mask of the kept pairs and the values of all (use ``values[keep]``).
    The self terms are ``shifted_self``."""
    reach = factor * np.maximum(di, dj)
    if rule == "pair":
        keep, rc = d < reach, reach
    elif rule == "global":
        keep, rc = d <= reach, max(factor, 1e-30) * dmax * 1.0001
    else:
        raise ValueError(f"shifted_near: rule is 'pair' or 'global', not {rule!r}")
    return keep, ex - (mi * mj / rc if shift and factor > 0 else 0.0)


def shifted_self(selfv, m, diam, factor, shift=True):
    """The diagonal that goes with ``shifted_near`` (rule "pair"): the exact self terms less m^2 / (factor diam)."""
    return selfv - (m * m / (factor * diam) if shift else 0.0)


def near_times(C, X):
    """C X for the sparse near matrix C and a dense (n, k) array: rows in parallel above ``CSR_PAR_MIN_NNZ`` entries."""
    return _csr_matmat(C.indptr, C.indices, C.data, X) if C.nnz > CSR_PAR_MIN_NNZ else C @ X


@nb.njit(cache=True, nogil=True)
def _entries_part(out, c0, step, I, F, pos, uptr, utri, uw, tptr, tunk, tw, Xs, sp_, area, R, t, wk, idm, cc, Cptr, Cidx, Cdat, scale):
    """The triangles F[c0::step] of the columns' side, added to ``out``: see ``_entries``."""
    nk = wk.shape[0]
    pq = np.empty(nk)
    aw = np.empty((nk, 3))
    cp = np.empty(nk, np.int64)
    for a in range(len(I)):
        i = I[a]
        for pe in range(uptr[i], uptr[i + 1]):
            e = utri[pe]
            for q in range(nk):  # the row's side of the weights, once per triangle of the row: sum_c cc[q, c, d] w(e, i)_c
                for d in range(3):
                    aw[q, d] = scale * (cc[q, 0, d] * uw[pe, 0] + cc[q, 1, d] * uw[pe, 1] + cc[q, 2, d] * uw[pe, 2])
            for q in range(nk):
                cp[q] = Cptr[q, e]
            for fi in range(c0, len(F), step):
                f = F[fi]
                for q in range(nk):
                    v = area[e] * area[f] * _k(Xs, sp_, e, f, R, t, wk[q], idm)
                    lo, hi = cp[q], Cptr[q, e + 1]
                    while lo < hi and Cidx[lo] < f:  # the near correction, if this pair has one: F and the row are sorted
                        lo += 1
                    cp[q] = lo
                    if lo < hi and Cidx[lo] == f:
                        v += Cdat[lo]
                    pq[q] = v
                for pf in range(tptr[f], tptr[f + 1]):
                    b = pos[tunk[pf]]
                    if b < 0:
                        continue
                    s = 0.0
                    for q in range(nk):
                        s += pq[q] * (aw[q, 0] * tw[pf, 0] + aw[q, 1] * tw[pf, 1] + aw[q, 2] * tw[pf, 2])
                    out[a, b] += s


@nb.njit(cache=True, nogil=True)
def _columns(J, N, uptr, utri, ne):
    """Where each unknown of J sits in J (-1: not in it), and the triangles the unknowns of J have, sorted."""
    pos = np.full(N, -1, np.int64)
    seen = np.zeros(ne, np.bool_)
    for b in range(len(J)):
        pos[J[b]] = b
        for p in range(uptr[J[b]], uptr[J[b] + 1]):
            seen[utri[p]] = True
    return pos, np.nonzero(seen)[0]


@nb.njit(cache=True)
def _entries_serial(I, J, N, uptr, utri, uw, tptr, tunk, tw, Xs, sp_, area, R, t, wk, idm, cc, Cptr, Cidx, Cdat, scale):
    pos, F = _columns(J, N, uptr, utri, len(area))
    out = np.zeros((len(I), len(J)))
    _entries_part(out, 0, 1, I, F, pos, uptr, utri, uw, tptr, tunk, tw, Xs, sp_, area, R, t, wk, idm, cc, Cptr, Cidx, Cdat, scale)
    return out


@nb.njit(parallel=True, cache=True)
def _entries(I, J, N, uptr, utri, uw, tptr, tunk, tw, Xs, sp_, area, R, t, wk, idm, cc, Cptr, Cidx, Cdat, scale, nchunk):
    """M[I][:, J] for unknowns I, J: sum over the triangles e of i and f of j, and over the kernels q, of
    (w(e, i)^T cc_q w(f, j)) (A_e A_f k_q(e, f) + C_q[e, f]). Every pair of triangles is evaluated once and handed
    to the unknowns of f, so a ROW against many columns costs (triangles of the row's unknown) x (triangles of the
    columns), not that per entry. The columns' triangles in ``nchunk`` parallel parts, each with its own result."""
    pos, F = _columns(J, N, uptr, utri, len(area))
    parts = np.zeros((nchunk, len(I), len(J)))
    for c in nb.prange(nchunk):
        _entries_part(parts[c], c, nchunk, I, F, pos, uptr, utri, uw, tptr, tunk, tw, Xs, sp_, area, R, t, wk, idm, cc, Cptr, Cidx, Cdat, scale)
    out = np.zeros((len(I), len(J)))
    for c in range(nchunk):
        out += parts[c]
    return out


@nb.njit(nogil=True, cache=True)
def _hk_prep(data, rows, cols):
    """Per block, for the compiled cross approximation (``linalg.hodlr``): where the columns' unknowns sit and
    which triangles they have, and the same for the rows' (a column is evaluated as a row of the transpose)."""
    pos_c, F_c = _columns(cols, data[0], data[1], data[2], len(data[9]))
    pos_r, F_r = _columns(rows, data[0], data[1], data[2], len(data[9]))
    return pos_c, F_c, pos_r, F_r


@nb.njit(nogil=True, cache=True)
def _hk_row(data, ctx, rows, cols, i, out):
    _n, uptr, utri, uw, tptr, tunk, tw, Xs, sp_, area, R, t, wk, idm, cc, Cptr, Cidx, Cdat, scale = data
    out[:] = 0.0
    _entries_part(out.reshape(1, len(out)), 0, 1, rows[i : i + 1], ctx[1], ctx[0], uptr, utri, uw, tptr, tunk, tw, Xs, sp_, area, R, t, wk, idm, cc, Cptr, Cidx, Cdat, scale)


@nb.njit(nogil=True, cache=True)
def _hk_col(data, ctx, rows, cols, j, out):
    _n, uptr, utri, uw, tptr, tunk, tw, Xs, sp_, area, R, t, wk, idm, cc, Cptr, Cidx, Cdat, scale = data
    out[:] = 0.0
    _entries_part(out.reshape(1, len(out)), 0, 1, cols[j : j + 1], ctx[3], ctx[2], uptr, utri, uw, tptr, tunk, tw, Xs, sp_, area, R, t, wk, idm, cc, Cptr, Cidx, Cdat, scale)


def entry_blocks(cop, Dx, N):
    """(block, X, kernel): ``block(I, J)`` gives M[I][:, J] of the unknowns 0..N-1 as a dense array, with M the operator of
    ``cop`` (a ``CompressedInductance``) between the unknowns, M = mu0 / (4 pi) sum_c Dx_c^T P^c Dx_c, entry by
    entry: the point kernel the H-matrices hold plus the sparse near correction, so to the operator's own accuracy.
    X (N, 3): where each unknown sits (the mean centroid of its triangles; NaN for an unknown without current).
    kernel: the same entries as compiled row and column functions, ``Hodlr(kernel=)``.
    For ``linalg.hodlr``: the factorisation asks for single rows, single columns and small diagonal blocks."""
    mesh, img = cop.mesh, cop.images
    Ne = mesh.Ne
    D = [sp.csr_matrix(Dx[c])[:Ne][:, :N] for c in range(3)]
    pat = sum(abs(Dc) for Dc in D).tocsr()
    pat.sort_indices()
    patc = pat.tocsc()
    patc.sort_indices()

    def weights(P):  # the three components' weights on the pattern P (CSR or CSC, same shape as D)
        w = np.zeros((P.nnz, 3))
        Pc = P.tocoo()
        for c in range(3):
            w[:, c] = np.asarray(D[c][Pc.row, Pc.col]).ravel()
        return w

    tw, uw = weights(pat), weights(patc)
    kern = [*[(C, [(c, c, 1.0) for c in cs], np.array([wm for _, _, wm in img.weighted(cs[0])], float)) for C, _H, cs in cop.group.values()],
            *[(C, pairs, np.asarray(key, float)) for C, _H, pairs, key in cop.cross]]  # fmt: skip
    nk = len(kern)
    wk = np.ascontiguousarray([k_[2] for k_ in kern])
    cc = np.zeros((nk, 3, 3))
    for q, (_C, pairs, _w) in enumerate(kern):
        for c, d, sg in pairs:
            cc[q, c, d] += sg
    Cs = []
    for C, _p, _w in kern:
        C = C.tocsr()
        if not C.has_sorted_indices:
            C = C.sorted_indices()
        Cs.append(C)
    off = np.concatenate([[0], np.cumsum([C.nnz for C in Cs])])
    Cptr = np.ascontiguousarray([C.indptr.astype(np.int64) + off[q] for q, C in enumerate(Cs)])
    Cidx = np.concatenate([C.indices.astype(np.int64) for C in Cs])
    Cdat = np.concatenate([C.data for C in Cs])
    if cop.sub is None:
        sp_, Xs = np.arange(Ne + 1, dtype=np.int64), np.ascontiguousarray(np.column_stack([mesh.cent, np.ones(Ne)]))
    else:
        sp_, Xs = np.asarray(cop.sub[0], np.int64), np.ascontiguousarray(np.column_stack([cop.sub[1], cop.sub[2]]))
    args = (N, patc.indptr.astype(np.int64), patc.indices.astype(np.int64), uw, pat.indptr.astype(np.int64), pat.indices.astype(np.int64), tw, Xs, sp_,
            np.ascontiguousarray(mesh.area, float), np.ascontiguousarray(img.R, float), np.ascontiguousarray(img.t, float), wk, int(img.idm), cc, Cptr, Cidx, Cdat,
            MU0 / (4.0 * np.pi))  # fmt: skip

    nchunk = default_threads()

    def block(I, J):
        I, J = np.ascontiguousarray(I, np.int64), np.ascontiguousarray(J, np.int64)
        if len(I) > len(J):  # M is symmetric: the shorter side as the rows (see ``_entries``)
            return block(J, I).T
        if len(I) * len(J) < 20000:  # starting the threads costs more than this
            return _entries_serial(I, J, *args)
        return _entries(I, J, *args, nchunk)

    cnt = np.asarray(patc.sum(axis=0)).ravel()  # sum of |weights|: only its being zero matters
    nsup = np.diff(patc.indptr)
    with np.errstate(invalid="ignore", divide="ignore"):
        X = (sp.csc_matrix((np.ones(patc.nnz), patc.indices, patc.indptr), shape=patc.shape).T @ mesh.cent) / nsup[:, None]
    X[cnt == 0.0] = np.nan
    return block, X, (_hk_prep, _hk_row, _hk_col, args)


@nb.njit(parallel=True, cache=True)
def _symmetrise_csr(indptr, indices, data):
    """data <- (data + its transpose) / 2 for a CSR matrix with sorted column indices and a symmetric pattern, IN
    PLACE: every entry (i, j) with i < j finds (j, i) by bisection in row j, and both get their mean. Returns the
    number of entries without a partner (0: done; otherwise the pattern is not symmetric and the caller takes
    another way; the entries that had a partner are already averaged, which the other way does not undo: it is
    only called when this returns 0 on a dry run, see ``_symmetric_pattern``)."""
    n = len(indptr) - 1
    miss = 0
    for i in nb.prange(n):
        for q in range(indptr[i], indptr[i + 1]):
            j = indices[q]
            if j <= i:
                continue
            lo, hi = indptr[j], indptr[j + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                if indices[mid] < i:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < indptr[j + 1] and indices[lo] == i:
                m = 0.5 * (data[q] + data[lo])
                data[q] = m
                data[lo] = m
            else:
                miss += 1
    return miss


@nb.njit(parallel=True, cache=True)
def _symmetric_pattern(indptr, indices):
    """Whether every entry (i, j) of a CSR matrix with sorted column indices has its (j, i)."""
    n = len(indptr) - 1
    miss = 0
    for i in nb.prange(n):
        for q in range(indptr[i], indptr[i + 1]):
            j = indices[q]
            lo, hi = indptr[j], indptr[j + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                if indices[mid] < i:
                    lo = mid + 1
                else:
                    hi = mid
            if not (lo < indptr[j + 1] and indices[lo] == i):
                miss += 1
    return miss == 0


def _join(chunks, dtype=None):
    """The chunks of a list as one array, each chunk released as soon as it is copied: ``np.concatenate`` holds
    all of them and the result at once, which on the near part of a cable is the operator twice."""
    n = sum(len(c) for c in chunks)
    out = np.empty(n, dtype or (chunks[0].dtype if chunks else float))
    a = 0
    chunks.reverse()
    while chunks:
        c = chunks.pop()
        out[a : a + len(c)] = c
        a += len(c)
    return out


def peak_rss_mb():
    """The largest resident memory this process has had so far, in MB (the kernel's high-water mark: it never
    falls, so a stage's own need is the rise of this number across it)."""
    import resource
    import sys

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)


class CompressedInductance:
    """mesh, images (``operators.Images``), and the settings of ``operators.near_field``. tol: ACA tolerance;
    1e-5 since 0.69.0 (1e-7 before; DECISIONS D37): on SCSC, Pancake3D and a Kc(B) tape stack the results agree with 1e-7 to 2e-6
    and better, while 1e-4 moves the stack's loss by 1.6e-4 and 1e-3 by 1 % (docs/dev/PERFORMANCE.md, 2026-11-29).
    pc_store: pairs up to this many sizes are kept for ``near_matrix``. threads: for the H-matrices.
    chunk: the most triangles whose near pairs are found and integrated at a time (fewer where a triangle has
    many: about 300 000 pairs at a time). device: "gpu" for the H-matrix products on a GPU
    (``PointHMatrix.to_device``). far: "hmat" (default) or "mlfmm", Project-Rat's MLFMM for the far field
    (``linalg.mlfmm``, a PROTOTYPE, MLFMM_FARFIELD.md), with ``far_options`` for it (rat, num_exp, prec, ...)."""

    def __init__(self, mesh, images, near_factor=4.0, self_term="exact", sub_factor=0.5, tol=1e-5, pc_store=2.0, threads=None, leaf=64, eta=1.5,
                 verbose=False, chunk=4000, extruded=False, needle_far=0, device=None, far="hmat", far_options=None, far_points=1, far_dtype=None, gpu_kernel="fused"):  # fmt: skip
        t0 = time.time()
        self.device = device
        self.far = far
        self._res = None  # the parts on a device (``resident``)

        def far_field(imgs, sub):
            return far_operator(far, mesh.cent, imgs, sub=sub, tol=tol, leaf=leaf, eta=eta, threads=threads, device=device, far_options=far_options,
                                far_dtype=far_dtype, gpu_kernel=gpu_kernel)

        self.mesh, self.images = mesh, images
        Ne, diam = mesh.Ne, mesh.diam
        # The preconditioner's pattern: a pair is in it if the centroids are closer than pc_factor x the larger of the two
        # triangles' longest edges. (By the triangles' WIDTH instead, as the htsbem notes advise for needles, the
        # truncated matrix is indefinite on a stack and needs a diagonal shift that spoils it: 2110 GMRES against 532
        # on six needle tapes, 2026-11-28, PERFORMANCE.md. A smaller pc_factor gives the same lean pattern and 620.)
        pcl = diam
        sv = operators.self_terms(mesh, self_term)
        self.comps = operators.active_components(mesh)
        self.C, self.H, self.group = {}, {}, {}
        keys = {}
        for c in self.comps:
            keys.setdefault(tuple(np.round(images.W[c], 12)), []).append(c)
        # Rotated images (a sector) couple components: the pair (c, d) has the kernel with the weights T[m, c, d].
        # Kernels with opposite weights are one kernel with a sign (for a rotation about an axis, yx is -xy).
        xkeys = {}  # key -> [(c, d, sign)]
        for c, d in images.cross:
            if c in self.comps and d in self.comps:
                key = tuple(np.round(images.T[:, c, d], 12))
                neg = tuple(-v for v in key)
                if key in xkeys:
                    xkeys[key].append((c, d, 1.0))
                elif neg in xkeys:
                    xkeys[neg].append((c, d, -1.0))
                else:
                    xkeys[key] = [(c, d, 1.0)]
        weights = {key: np.array(key) for key in list(keys) + list(xkeys)}
        self.cross = []  # (C, H, [(c, d, sign)], weights per image)
        # The near part, a range of rows at a time, straight into compressed rows (12 bytes per pair and kernel).
        # All at once it took 250 bytes per pair: the whole of the memory of a wound stack.
        # the process's memory high-water mark after each stage of the build (MB): where a set-up's peak comes from
        self.rss = {"start": peak_rss_mb()}
        nfr = operators.NearField(mesh, images, near_factor, sub_factor, extruded=extruded, needle_far=needle_far, far_points=far_points)
        self.far_points = nfr.far_points
        self.needle_far = nfr.needle_far
        self.sub = nfr.sub  # the needles' sub-points (``entry_blocks`` evaluates the far kernel as the H-matrices do)
        parts = {key: ([], [], []) for key in weights}  # per kernel: row counts, column indices, values
        pc = [([], [], [], []) for _ in range(images.n)]  # what the preconditioner needs: the pairs within pc_store sizes
        self.pc_store = pc_store
        self.n_near = 0
        a, rows_now = 0, min(int(chunk), 256)
        while a < Ne:
            b = min(Ne, a + rows_now)
            nf = nfr.rows(a, b)
            got = int(sum(len(x[0]) for x in nf))
            self.n_near += got
            # the next range: about 300 000 pairs (60 MB while they are integrated), at most ``chunk`` triangles
            # (With the extruded rule the ranges are larger, 2 million pairs: translated pairs are computed once per
            # range, and on a stack of long tapes a range of 300 000 pairs holds few of a pair's translates.)
            rows_next = int(np.clip((2_000_000 if extruded else 300_000) * (b - a) / max(got, 1), 32, chunk))
            rows = np.concatenate([x[0] - a for x in nf] + [np.arange(b - a)])
            cols = np.concatenate([x[1] for x in nf] + [np.arange(a, b)])
            for key, wk in weights.items():
                vals = np.concatenate([wk[m] * (x[2] - x[3]) for m, x in enumerate(nf)] + [wk[images.idm] * sv[a:b]])
                Cc = sp.coo_matrix((vals, (rows, cols)), shape=(b - a, Ne)).tocsr()
                Cc.sort_indices()
                parts[key][0].append(np.diff(Cc.indptr))
                parts[key][1].append(Cc.indices.astype(np.int32))
                parts[key][2].append(Cc.data)
            for m, x in enumerate(nf):
                k = x[4] < pc_store * np.maximum(pcl[x[0]], pcl[x[1]])
                for lst, v in zip(pc[m], (x[0][k].astype(np.int32), x[1][k].astype(np.int32), x[2][k], x[4][k]), strict=True):
                    lst.append(v)
            if nfr.sub is not None:
                # near by width, the pairs within pc_store lengths are not all near: the preconditioner takes the
                # others with the far field's value (``NearField.beyond``)
                for m, (I, J, val, d) in enumerate(nfr.beyond(a, b, pc_store)):
                    for lst, v in zip(pc[m], (I.astype(np.int32), J.astype(np.int32), val, d), strict=True):
                        lst.append(v)
            del nf, rows, cols
            a, rows_now = b, rows_next
        self.rss["near pairs integrated"] = peak_rss_mb()
        for key, pairs in xkeys.items():
            counts, idx, dat = _join(parts[key][0]), _join(parts[key][1], np.int32), _join(parts[key][2], float)
            parts[key] = None
            indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64 if len(idx) > 2**31 - 2 else np.int32)
            C = sp.csr_matrix((dat, idx, indptr), shape=(Ne, Ne))
            if any(sg < 0 for _, _, sg in pairs):  # used for (d, c) too, as minus itself: make it exactly antisymmetric
                C = (0.5 * (C - C.T)).tocsr()
            C.sort_indices()
            H = far_field([(images.R[m], images.t[m], key[m]) for m in range(images.n)], nfr.sub)
            self.cross.append((C, H, pairs, np.array(key)))
        for key, cs in keys.items():
            counts, idx, dat = _join(parts[key][0]), _join(parts[key][1], np.int32), _join(parts[key][2], float)
            parts[key] = None
            indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64 if len(idx) > 2**31 - 2 else np.int32)
            C = sp.csr_matrix((dat, idx, indptr), shape=(Ne, Ne))
            # symmetric part: the pattern is symmetric (the pair rule is, and the images come with their inverses),
            # so every entry finds its transpose in place. (Until 0.79.0 through a permutation of all entries:
            # 20 bytes per pair beside the 12 that are kept, a third of the build's peak on a cable.)
            if _symmetric_pattern(C.indptr, C.indices):
                _symmetrise_csr(C.indptr, C.indices, C.data)
            else:
                C = (0.5 * (C + C.T)).tocsr()
            H = far_field(images.weighted(cs[0]), nfr.sub)
            self.group[key] = C, H, list(cs)
            for c in cs:
                self.C[c], self.H[c] = C, H
        self.rss["corrections and far field built"] = peak_rss_mb()
        self.n_extruded = nfr.n_extruded
        self.pairs = [tuple(_join(v, t_) for v, t_ in zip(pm, (np.int32, np.int32, float, float), strict=True)) for pm in pc]
        self.rss["preconditioner's pairs joined"] = peak_rss_mb()
        self.selfv = sv
        self.Wc = {c: mesh.Wc[c] for c in self.comps}
        self.WcT = {c: mesh.Wc[c].T.tocsr() for c in self.comps}
        self.n_matvec = 0
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  CompressedInductance: {Ne} triangles, {images.n} images, {self.n_near / Ne:.0f} near pairs per triangle, {len(self.group)} kernels, "
                  f"{self.megabytes():.0f} MB, set up in {self.t_setup:.1f} s", flush=True)  # fmt: skip

    def megabytes(self):
        return sum(h.info()["megabytes"] + (C.data.nbytes + C.indices.nbytes) / 1e6 for C, h, *_ in [*self.group.values(), *self.cross])

    def apply_currents(self, K):
        """P K per component for sheet current densities K (Ne, 3) per triangle: the integral over the triangle
        of 4 pi / mu0 times the vector potential, (Ne, 3). Components the mesh does not have stay zero."""
        A = self.mesh.area
        out = np.zeros((self.mesh.Ne, 3))
        for C, H, cs in self.group.values():
            Qd = np.ascontiguousarray(K[:, cs])
            out[:, cs] = A[:, None] * H.apply(A[:, None] * Qd) + near_times(C, Qd)
        for C, H, pairs, _w in self.cross:  # component c of the potential from component d of the current
            Qd = np.ascontiguousarray(K[:, [d for _, d, _ in pairs]])
            Y = A[:, None] * H.apply(A[:, None] * Qd) + near_times(C, Qd)
            for k, (c, _, sg) in enumerate(pairs):
                out[:, c] += sg * Y[:, k]
        self.n_matvec += 1
        return out

    def resident(self, backend):
        """The operator's parts on ``backend`` (``linalg.device.Backend``), made once: the near corrections as the
        backend's CSR matrices, the areas, the far fields' products on device arrays. Returns self."""
        if getattr(self, "_res", None) is not None and self._res["backend"] is backend:
            return self
        from ..linalg.device import resident_far

        self._res = dict(backend=backend, A=backend.to(self.mesh.area)[:, None],
                         group=[(backend.csr(C), resident_far(H, backend), cs) for C, H, cs in self.group.values()],
                         cross=[(backend.csr(C), resident_far(H, backend), [d for _, d, _ in pairs], pairs) for C, H, pairs, _w in self.cross])  # fmt: skip
        return self

    def apply_currents_resident(self, K):
        """``apply_currents`` for K (Ne, 3) on the backend of ``resident``; the result stays there."""
        r = self._res
        xp, A = r["backend"].xp, r["A"]
        out = xp.zeros((self.mesh.Ne, 3))
        for C, far, cs in r["group"]:
            Qd = xp.ascontiguousarray(K[:, cs])
            out[:, cs] = A * far(A * Qd) + C @ Qd
        for C, far, ds, pairs in r["cross"]:
            Qd = xp.ascontiguousarray(K[:, ds])
            Y = A * far(A * Qd) + C @ Qd
            for k, (c, _, sg) in enumerate(pairs):
                out[:, c] += sg * Y[:, k]
        self.n_matvec += 1
        return out

    def apply(self, v):
        """M v on the geometric nodes, v (N,) (H)."""
        K = np.zeros((self.mesh.Ne, 3))
        for c in self.comps:
            K[:, c] = self.Wc[c] @ v
        PK = self.apply_currents(K)
        return MU0 / (4.0 * np.pi) * sum(self.WcT[c] @ PK[:, c] for c in self.comps)

    def near_matrix(self, pc_factor=2.0, shift=True, S=None):
        """Sparse near-field part of M (H), for a preconditioner: on the geometric nodes, or with S = {c: sparse
        (Ne, n)}, the maps from n unknowns to the components of the sheet current, on those unknowns."""
        if pc_factor > self.pc_store + 1e-12:
            raise ValueError(f"near_matrix({pc_factor}): pairs were kept up to pc_store = {self.pc_store} only")
        mesh, img = self.mesh, self.images
        Ne, A, diam = mesh.Ne, mesh.area, mesh.diam
        Wc = self.Wc if S is None else S
        WcT = self.WcT if S is None else {c: S[c].T.tocsr() for c in self.comps}
        n = mesh.N if S is None else S[self.comps[0]].shape[1]
        out = sp.csr_matrix((n, n))

        def congruence(terms, weights, block=1_000_000):
            """sum over ``terms`` = [(left, right, sign)] of sign x left @ Pn @ right with Pn = sum over the images of weight x (exact - shift) on the kept pairs within
            pc_factor sizes, WITHOUT forming Pn: a block of pairs at a time goes through the two products and is
            added to the result. (Until 0.80.0 Pn was summed image by image, made symmetric and multiplied whole:
            180 bytes per entry of the result on a cable, 1.7 GB for 9.3 M entries.)"""
            acc, pending, held = sp.csr_matrix((n, n)), [], 0

            def merge():
                # the blocks' products are added to the result a few at a time: one sum per block reallocated the
                # whole result 250 times on a cable, and the process kept 3 GB of it
                nonlocal acc, held
                while len(pending) > 1:
                    pending[:] = [pending[q] + pending[q + 1] if q + 1 < len(pending) else pending[q] for q in range(0, len(pending), 2)]
                if pending:
                    acc = acc + pending.pop()
                held = 0

            for m, (I, J, ex, d) in enumerate(self.pairs):
                if weights[m] == 0.0:
                    continue
                for a0 in range(0, len(I), block):
                    Ib, Jb = I[a0 : a0 + block], J[a0 : a0 + block]
                    keep, vals = shifted_near(ex[a0 : a0 + block], d[a0 : a0 + block], A[Ib], A[Jb], diam[Ib], diam[Jb], pc_factor, shift)
                    k = np.nonzero(keep)[0]
                    if not len(k):
                        continue
                    Ik, Jk = Ib[k], Jb[k]
                    v = weights[m] * vals[k]
                    Pb = sp.coo_matrix((v, (Ik, Jk)), shape=(Ne, Ne)).tocsr()
                    for left, right, sg in terms:
                        Z = left @ (Pb @ right)
                        pending.append(Z if sg == 1.0 else sg * Z)
                        held += Z.nnz
                    if held > max(2 * acc.nnz, 4_000_000):
                        merge()
            merge()
            return acc

        for _C, _H, cs in self.group.values():
            c0 = cs[0]
            sv = sp.diags(img.W[c0, img.idm] * shifted_self(self.selfv, A, diam, pc_factor, shift))
            X = congruence([(WcT[c], Wc[c], 1.0) for c in cs], img.W[c0]).tocsr()
            # the symmetric part of Pn, taken after the products (W^T (Pn + Pn^T) W / 2 = (X + X^T) / 2), in place
            X.sort_indices()
            if _symmetric_pattern(X.indptr, X.indices):
                _symmetrise_csr(X.indptr, X.indices, X.data)
            else:
                X = (0.5 * (X + X.T)).tocsr()
            out = out + X
            del X
            for c in cs:
                out = out + WcT[c] @ sv @ Wc[c]
        for _C, _H, pairs, wk in self.cross:
            out = out + congruence([(WcT[c], Wc[d_], sg) for c, d_, sg in pairs], wk)
        if self.cross:
            out = 0.5 * (out + out.T)  # the pair rule is not symmetric to rounding, and the factorisation assumes it
        return (MU0 / (4.0 * np.pi) * out).tocsr()

    def info(self):
        return dict(triangles=self.mesh.Ne, images=self.images.n, near_pairs_per_triangle=round(self.n_near / self.mesh.Ne, 1), megabytes=round(self.megabytes(), 1),
                    kernels=[dict(components=cs, **h.info()) for _, h, cs in self.group.values()] + [dict(component_pairs=[list(q) for q in pairs], **h.info()) for _, h, pairs, _ in self.cross],
                    matvecs=self.n_matvec, setup_s=round(self.t_setup, 3), peak_rss_mb={k: round(v) for k, v in self.rss.items()},
                    preconditioner_pairs=int(sum(len(p[0]) for p in self.pairs)))  # fmt: skip
