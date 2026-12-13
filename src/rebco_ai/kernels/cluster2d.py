"""The field and potential of 2D sources at MANY points without the cost of points x sources: the field points
are clustered in a hierarchy of boxes, and what the sources far from a box do inside it is interpolated
(``docs/dev/CLUSTERED_POSTPROCESSING.md``, DECISIONS D56).

    a box of field points, side h            the field of every source further than ``sep`` h from the box is
                                             smooth in it: evaluated at p x p Chebyshev nodes, interpolated
    a source near the box                    goes down to the box's children, and so on
    a leaf (few points, or no source near)   its points take the sources still near by the exact pair kernels

So a source is evaluated at the nodes of a few boxes per level, whatever the number of points, and a point costs
one interpolation plus its near sources. The pair kernels are those of the direct sums (``pointsum2d``): the
same closed forms, Gauss rules and near-field splits, so that the near field is the direct sum's to rounding
and the far field differs from it by the interpolation error only, which the order p controls
(``order_for``: the field of a source at distance >= h of a box of side h is analytic in a Bernstein ellipse
of parameter 3 + sqrt(8) = 5.83 about each of its edges, so the error falls by that factor per order).

What this is NOT: a compression of the SOURCES. The cost is linear in their number, about 30 p^2 node
evaluations per source and level; it pays when the points outnumber that (some 1e4), and the direct sum is used
below (``worth``). Sources are not merged into equivalent ones, so a few points against very many sources gain
nothing here.

Four kinds of sources, as in ``pointsum2d``: Cartesian segments with a density (sheets), the Cartesian iron's
boundary edges (single and double layer), axisymmetric bands, and the axisymmetric iron's edges. Several states
at once (columns).
"""

import numba as nb
import numpy as np

from . import log2d, ring
from . import pointsum2d as ps

__all__ = ["Boxes", "axi_field", "cart_field", "iron_axi_field", "iron_cart_field", "order_for", "worth"]

RHO = 3.0 + np.sqrt(8.0)  # the Bernstein parameter of a singularity one side away from a box
MIN_POINTS = 20_000  # below this many points the direct sum is used (``worth``)


def order_for(tol):
    """The interpolation order p for a relative tolerance on the largest value: 4 x RHO^-p <= tol, at least 4.
    RHO is the bound for the worst placed source, one box side away in line with an edge; points on a line
    (the axis) meet it (1.1e-4 at p = 6, 6e-7 at 9, 2.6e-9 at 12). On a grid of points round a winding the error is smaller, about
    3 x 7.5^-p: 1.3e-7 at p = 8, 5e-9 at 10, 2e-11 at 13 (``tests/unit/test_cluster2d.py``)."""
    return int(max(4, np.ceil(np.log(4.0 / max(float(tol), 1e-14)) / np.log(RHO))))


def worth(n_points, n_sources):
    """Whether clustering is expected to beat the direct sum: at least MIN_POINTS points and 2e7 pairs (measured:
    2 to 5 times faster at 40 000 points on 2000 sources, 5 to 14 times at 250 000; a source costs some 1e4
    node evaluations here whatever the number of points)."""
    return n_points >= MIN_POINTS and n_points * n_sources >= 2e7


def _cheb(p):
    """Chebyshev nodes of the first kind on [-1, 1] and their barycentric weights."""
    j = np.arange(p)
    th = (2 * j + 1) * np.pi / (2 * p)
    return np.cos(th), (-1.0) ** j * np.sin(th)


def _interp_matrix(u, p):
    """W (len(u), p): the values at the points u in [-1, 1] of the polynomial through values at the p nodes."""
    if p == 1:
        return np.ones((len(u), 1))
    x, w = _cheb(p)
    d = np.asarray(u, float)[:, None] - x[None, :]
    hit = d == 0.0
    d[hit] = 1.0
    W = w[None, :] / d
    W /= W.sum(axis=1)[:, None]
    rows = hit.any(axis=1)
    W[rows] = hit[rows].astype(float)
    return W


class Boxes:
    """The hierarchy over the field points (px, py) for the sources ``seg`` (n, 4): straight elements
    (x1, y1, x2, y2), every image a source of its own. p: interpolation order; leaf: a box with at most that many
    points is not divided (default: as many as a box has nodes); sep: how far, in box sides, a source must be
    from a box to be interpolated in it (1.0; the order follows from it).

    The boxes are rectangles of the points' bounding box, halved in every direction that is not much shorter
    than the other (so that they tend to squares); a direction without extent (points on a line, the axis) has
    one node and is never halved.

    Attributes after construction: for every evaluation point (the nodes of the boxes that have far sources,
    then the field points) its coordinates ``ex, ey`` and its list of sources, ``elist`` into ``lptr, lidx``;
    ``pairs`` = (node pairs, near pairs), the kernel evaluations to come."""

    def __init__(self, px, py, seg, p, leaf=None, sep=1.0, max_depth=24):
        px, py = np.ascontiguousarray(px, float).ravel(), np.ascontiguousarray(py, float).ravel()
        seg = np.ascontiguousarray(seg, float).reshape(-1, 4)
        self.n, self.p = len(px), int(p)
        lo, hi = np.array([px.min(), py.min()]), np.array([px.max(), py.max()])
        ext = hi - lo
        flat = ext <= 1e-12 * max(ext.max(), 1e-300)
        self.np_ = np.where(flat, 1, self.p)  # nodes per direction
        pad = 1e-9 * max(ext.max(), 1e-300)
        lo, hi = np.where(flat, lo, lo - pad), np.where(flat, hi, hi + pad)
        leaf = int(leaf) if leaf else int(self.np_[0] * self.np_[1])
        xn = [_cheb(n)[0] if n > 1 else np.zeros(1) for n in self.np_]
        a, b = seg[:, :2], seg[:, 2:]
        ab = b - a
        L2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300)

        def dist(c, idx):
            s = np.clip(np.einsum("ij,ij->i", c[None, :] - a[idx], ab[idx]) / L2[idx], 0.0, 1.0)
            return np.linalg.norm(c[None, :] - (a[idx] + s[:, None] * ab[idx]), axis=1)

        # boxes in the order they are made (a parent before its children): lo, hi, parent, the half taken per direction
        blo, bhi, par, half = [lo], [hi], [-1], [(0, 0)]
        lists, ilist, nlist, tgt = [], [-1], [-1], [None]  # ilist: list of far sources (-1: none); nlist: near, for a leaf
        stack = [(0, np.arange(self.n), np.arange(len(seg)), 0)]
        while stack:
            k, t, cand, depth = stack.pop()
            l0, h0 = blo[k], bhi[k]
            side = h0 - l0
            if len(t) <= leaf or not len(cand) or depth >= max_depth:
                tgt[k] = t
                if len(cand):
                    nlist[k] = len(lists)
                    lists.append(cand)
                continue
            cut = [(not flat[d]) and side[d] >= 0.5 * side.max() for d in (0, 1)]
            mid = 0.5 * (l0 + h0)
            for sx in (-1, 1) if cut[0] else (0,):
                for sy in (-1, 1) if cut[1] else (0,):
                    cl, ch = l0.copy(), h0.copy()
                    sel = np.ones(len(t), bool)
                    for d, sd, v in ((0, sx, px), (1, sy, py)):
                        if sd < 0:
                            ch[d] = mid[d]
                            sel &= v[t] < mid[d]
                        elif sd > 0:
                            cl[d] = mid[d]
                            sel &= v[t] >= mid[d]
                    if not sel.any():
                        continue
                    cs = ch - cl
                    far = dist(0.5 * (cl + ch), cand) - 0.5 * np.hypot(cs[0], cs[1]) >= sep * cs.max()
                    kk = len(blo)
                    blo.append(cl), bhi.append(ch), par.append(k), half.append((sx, sy)), tgt.append(None), nlist.append(-1)
                    if far.any():
                        ilist.append(len(lists))
                        lists.append(cand[far])
                    else:
                        ilist.append(-1)
                    stack.append((kk, t[sel], cand[~far], depth + 1))
        self.blo, self.bhi, self.par, self.half = np.array(blo), np.array(bhi), np.array(par), np.array(half)
        self.ilist, self.nlist, self.tgt = np.array(ilist), np.array(nlist), tgt
        nbx = len(blo)
        self.lptr = np.concatenate([[0], np.cumsum([len(v) for v in lists])]).astype(np.int64)
        self.lidx = np.concatenate(lists).astype(np.int64) if lists else np.zeros(0, np.int64)
        # evaluation points: the nodes of every box with far sources, then the field points of the leaves with near ones
        nn = int(self.np_[0] * self.np_[1])
        self.nn = nn
        self.nbox = np.nonzero(self.ilist >= 0)[0]  # boxes with nodes to evaluate
        self.slot = -np.ones(nbx, np.int64)
        self.slot[self.nbox] = np.arange(len(self.nbox))
        c, hw = 0.5 * (self.blo + self.bhi)[self.nbox], 0.5 * (self.bhi - self.blo)[self.nbox]
        gx, gy = np.meshgrid(xn[0], xn[1], indexing="ij")  # node (i, j): x from i, y from j
        ex = [(c[:, 0, None] + hw[:, 0, None] * gx.ravel()[None, :]).ravel(), px]
        ey = [(c[:, 1, None] + hw[:, 1, None] * gy.ravel()[None, :]).ravel(), py]
        tl = -np.ones(self.n, np.int64)
        self.leaf_of = np.empty(self.n, np.int64)
        for k in range(nbx):
            if tgt[k] is not None:
                tl[tgt[k]] = self.nlist[k]
                self.leaf_of[tgt[k]] = k
        self.ex, self.ey = np.concatenate(ex), np.concatenate(ey)
        self.elist = np.concatenate([np.repeat(self.ilist[self.nbox], nn), tl])
        cnt = np.diff(self.lptr)
        self.pairs = (int(nn * cnt[self.ilist[self.nbox]].sum()), int(cnt[tl[tl >= 0]].sum()))
        # a random order of the evaluation points for the parallel loop: the nodes of the large boxes have long lists
        self.order = np.random.default_rng(0).permutation(len(self.ex))

    def combine(self, O):
        """O (evaluation points, components, columns), the sums over each point's own list, to the values at
        the field points (n, components, columns): every box's node values are its own far sources' plus its
        parent's interpolant at its nodes, and a point takes its near sources' sum plus its leaf's interpolant."""
        nn, ncomp, nf = self.nn, O.shape[1], O.shape[2]
        nx, ny = int(self.np_[0]), int(self.np_[1])
        nbx = len(self.par)
        V = [None] * nbx
        xs = [_cheb(n)[0] if n > 1 else np.zeros(1) for n in (nx, ny)]
        # a child's nodes in its parent's coordinates: -0.5 + x / 2, x, or 0.5 + x / 2
        T = [{s: _interp_matrix(0.5 * s + (0.5 if s else 1.0) * xs[d], (nx, ny)[d]) for s in (-1, 0, 1)} for d in (0, 1)]
        own = O[: len(self.nbox) * nn].reshape(len(self.nbox), nx, ny, ncomp, nf)
        for k in range(nbx):  # parents come first
            v = own[self.slot[k]] if self.slot[k] >= 0 else None
            pk = self.par[k]
            if pk >= 0 and V[pk] is not None:
                up = np.einsum("ai,bj,ijcf->abcf", T[0][int(self.half[k, 0])], T[1][int(self.half[k, 1])], V[pk])
                v = up if v is None else v + up
            V[k] = v
        out = O[len(self.nbox) * nn :].copy()
        c, hw = 0.5 * (self.blo + self.bhi), 0.5 * (self.bhi - self.blo)
        px, py = self.ex[len(self.nbox) * nn :], self.ey[len(self.nbox) * nn :]
        for k in range(nbx):
            t = self.tgt[k]
            if t is None or V[k] is None:
                continue
            u = [(pv[t] - c[k, d]) / hw[k, d] if (nx, ny)[d] > 1 else np.zeros(len(t)) for d, pv in ((0, px), (1, py))]
            out[t] += np.einsum("ni,nj,ijcf->ncf", _interp_matrix(u[0], nx), _interp_matrix(u[1], ny), V[k])
        return out


# ---------------------------------------------------------------------------------- sums over each point's list
@nb.njit(parallel=True, cache=True, error_model="numpy")
def _cart_list(ex, ey, elist, lptr, lidx, order_, S, sg, row, K, want_b, want_a, O):
    nf = K.shape[1]
    for ii in nb.prange(len(order_)):
        i = order_[ii]
        li = elist[i]
        if li < 0:
            continue
        acc = np.zeros((3, nf))
        for q in range(lptr[li], lptr[li + 1]):
            j = lidx[q]
            gx, gy, ga = ps._seg_bA(ex[i], ey[i], S[j, 0], S[j, 1], S[j, 2], S[j, 3], want_b, want_a)
            e = row[j]
            for k in range(nf):
                c = sg[j] * K[e, k]
                acc[0, k] += c * gx
                acc[1, k] += c * gy
                acc[2, k] += c * ga
        O[i] = acc


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _iron_cart_list(ex, ey, elist, lptr, lidx, order_, S, N, sg, row, Q, A1, A2, want_b, want_a, O):
    nf = Q.shape[1]
    for ii in nb.prange(len(order_)):
        i = order_[ii]
        li = elist[i]
        if li < 0:
            continue
        acc = np.zeros((3, nf))
        for p in range(lptr[li], lptr[li + 1]):
            j = lidx[p]
            sx, sy, sa = ps._seg_bA(ex[i], ey[i], S[j, 0], S[j, 1], S[j, 2], S[j, 3], want_b, want_a)
            D1, D2, D1x, D1y, D2x, D2y = ps._dl_scalar(ex[i], ey[i], S[j, 0], S[j, 1], S[j, 2], S[j, 3], N[j, 0], N[j, 1])
            e = row[j]
            for k in range(nf):
                q, a1, a2 = sg[j] * Q[e, k], sg[j] * A1[e, k], sg[j] * A2[e, k]
                acc[0, k] += q * sx - a1 * D1y - a2 * D2y
                acc[1, k] += q * sy + a1 * D1x + a2 * D2x
                acc[2, k] += q * sa - a1 * D1 - a2 * D2
        O[i] = acc


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _axi_list(ex, ey, elist, lptr, lidx, order_, S, sg, row, K, order, graded, near_fac, want_b, psi_order, GX, GW, CS, GS, OHI, ON, O):
    nf = K.shape[1]
    for ii in nb.prange(len(order_)):
        i = order_[ii]
        li = elist[i]
        if li < 0:
            continue
        acc = np.zeros((3, nf))
        for p in range(lptr[li], lptr[li + 1]):
            j = lidx[p]
            fz, fr, fp = ps._axi_pair(ex[i], ey[i], S[j, 0], S[j, 1], S[j, 2], S[j, 3], order, graded, near_fac, want_b, psi_order, GX, GW, CS, GS, OHI, ON)
            e = row[j]
            for k in range(nf):
                c = sg[j] * K[e, k]
                acc[0, k] += c * fz
                acc[1, k] += c * fr
                acc[2, k] += c * fp
        O[i] += acc


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _iron_axi_list(ex, ey, elist, lptr, lidx, order_, S, N, sg, row, A1, A2, near_fac, order, GX, GW, CS, GS, want_b, want_psi, O, nnear):
    """The double layer of the FAR pairs of each point's list (``pointsum2d._iron_axi_dl_pair``); nnear counts the
    pairs left to ``ring.dl_linear_axi``."""
    nf = A1.shape[1]
    for ii in nb.prange(len(order_)):
        i = order_[ii]
        li = elist[i]
        if li < 0:
            continue
        acc = np.zeros((3, nf))
        cnt = 0
        for p in range(lptr[li], lptr[li + 1]):
            j = lidx[p]
            if ps._iron_axi_is_near(ex[i], ey[i], S[j, 0], S[j, 1], S[j, 2], S[j, 3], near_fac):
                cnt += 1
                continue
            s1z, s1r, s2z, s2r, p1, p2 = ps._iron_axi_dl_pair(ex[i], ey[i], S[j, 0], S[j, 1], S[j, 2], S[j, 3], N[j, 0], N[j, 1], order, GX, GW, CS, GS, want_b, want_psi)
            e = row[j]
            for k in range(nf):
                a1, a2 = sg[j] * A1[e, k], sg[j] * A2[e, k]
                acc[0, k] -= a1 * s1z + a2 * s2z
                acc[1, k] -= a1 * s1r + a2 * s2r
                acc[2, k] -= a1 * p1 + a2 * p2
        O[i] += acc
        nnear[i] = cnt


@nb.njit(cache=True, error_model="numpy")
def _iron_axi_list_near(ex, ey, elist, lptr, lidx, S, near_fac, nnear):
    tot = 0
    for i in range(len(ex)):
        tot += nnear[i]
    I, J = np.empty(tot, np.int64), np.empty(tot, np.int64)
    q = 0
    for i in range(len(ex)):
        if nnear[i] == 0:
            continue
        li = elist[i]
        for p in range(lptr[li], lptr[li + 1]):
            j = lidx[p]
            if ps._iron_axi_is_near(ex[i], ey[i], S[j, 0], S[j, 1], S[j, 2], S[j, 3], near_fac):
                I[q], J[q] = i, j
                q += 1
    return I, J


# ------------------------------------------------------------------------------------------------ the four sums
def _flat(Sim, sgn):
    """Images as sources of their own: (images, n, c) -> (images * n, c), the sign and the data row of each."""
    nim, n = Sim.shape[0], Sim.shape[1]
    return np.ascontiguousarray(Sim.reshape(nim * n, -1)), np.repeat(np.asarray(sgn, float), n), np.tile(np.arange(n), nim)


def _info(bx, t0, tol):
    import time

    return dict(points=bx.n, boxes=len(bx.par), order=bx.p, tol=tol, node_pairs=bx.pairs[0], near_pairs=bx.pairs[1], seconds=round(time.time() - t0, 3))


def cart_field(px, py, F, K, images=None, field=True, potential=False, tol=1e-8, leaf=None, info=None):
    """``pointsum2d.cart_field`` by clustering the points: (Bx, By, A) per unit mu0. info: a dict that receives
    the counts (boxes, order, pairs evaluated)."""
    import time

    t0 = time.time()
    images = log2d.NO_IMAGES if images is None else images
    F = np.asarray(F, float).reshape(-1, 4)
    K, one = ps._columns(K, len(F))
    terms = list(images.images_of(F))
    S, sg, row = _flat(np.stack([np.column_stack(t[:4]) for t in terms]), [t[4] for t in terms])
    bx = Boxes(px, py, S, order_for(tol), leaf=leaf)
    O = np.zeros((len(bx.ex), 3, K.shape[1]))
    _cart_list(bx.ex, bx.ey, bx.elist, bx.lptr, bx.lidx, bx.order, S, sg, row, K, bool(field), bool(potential), O)
    out = bx.combine(O)
    if info is not None:
        info.update(_info(bx, t0, tol))
    return (out[:, 0, 0], out[:, 1, 0], out[:, 2, 0]) if one else (out[:, 0], out[:, 1], out[:, 2])


def iron_cart_field(fe, states, px, py, field=True, potential=False, tol=1e-8, leaf=None, info=None):
    """``pointsum2d.iron_cart_field`` by clustering the points: (Bx, By, A_z), each (n, len(states))."""
    import time

    t0 = time.time()
    m = fe.mesh
    e1, e2 = m.iface[:, 0], m.iface[:, 1]
    sgn = [s for _, s in fe._maps]
    S, sg, row = _flat(np.stack([np.column_stack([m.p[e1] @ Mi.T, m.p[e2] @ Mi.T]) for Mi, _ in fe._maps]), sgn)
    N = np.ascontiguousarray(np.stack([m.n @ Mi.T for Mi, _ in fe._maps]).reshape(-1, 2))
    Q = np.ascontiguousarray(np.column_stack([np.asarray(st["q"], float) for st in states]))
    Ag = [np.asarray(st["A"], float)[fe.gnodes] for st in states]
    A1 = np.ascontiguousarray(np.column_stack([a[fe.gidx[e1]] for a in Ag]))
    A2 = np.ascontiguousarray(np.column_stack([a[fe.gidx[e2]] for a in Ag]))
    bx = Boxes(px, py, S, order_for(tol) + 1, leaf=leaf)  # one order more than for sheets: the double layer is a dipole's field
    O = np.zeros((len(bx.ex), 3, len(states)))
    _iron_cart_list(bx.ex, bx.ey, bx.elist, bx.lptr, bx.lidx, bx.order, S, N, sg, row, Q, A1, A2, bool(field), bool(potential), O)
    out = bx.combine(O)
    if info is not None:
        info.update(_info(bx, t0, tol))
    return out[:, 0], out[:, 1], out[:, 2]


def axi_field(pz, pr, F, K, images=None, order=8, graded=True, near_fac=2.0, field=True, psi=False, psi_order=8, tol=1e-8, leaf=None, info=None):
    """``pointsum2d.axi_field`` by clustering the points: (Bz, Br, psi) per unit mu0."""
    import time

    t0 = time.time()
    F = np.asarray(F, float).reshape(-1, 4)
    K, one = ps._columns(K, len(F))
    terms = ring.axi_terms(images)
    S, sg, row = _flat(np.stack([ring._mirror_z(F, sz) for sz, _ in terms]), [g for _, g in terms])
    GX, GW = ps._gauss_tables(max(int(order), int(psi_order), int(ps._ORD_N.max())))
    bx = Boxes(pz, pr, S, order_for(tol), leaf=leaf)
    O = np.zeros((len(bx.ex), 3, K.shape[1]))
    _axi_list(bx.ex, bx.ey, bx.elist, bx.lptr, bx.lidx, bx.order, S, sg, row, K, int(order), bool(graded), float(near_fac), bool(field),
              int(psi_order) if psi else 0, GX, GW, ps._CS, ps._GS, ps._ORD_HI, ps._ORD_N, O)  # fmt: skip
    out = bx.combine(O)
    if info is not None:
        info.update(_info(bx, t0, tol))
    return (out[:, 0, 0], out[:, 1, 0], out[:, 2, 0]) if one else (out[:, 0], out[:, 1], out[:, 2])


def iron_axi_field(fe, states, pz, pr, field=True, psi=True, near_fac=2.5, order=8, tol=1e-8, leaf=None, info=None):
    """The axisymmetric iron's reaction (Bz, Br, psi), each (n, len(states)), by clustering the points:
    ``pointsum2d.iron_axi_field`` and ``iron_axi_psi`` in one pass (the single layer as bands, the double
    layer's far pairs compiled, its near pairs by ``ring.dl_linear_axi``)."""
    import time

    t0 = time.time()
    m = fe.mesh
    p, e1, e2 = m.p, m.iface[:, 0], m.iface[:, 1]
    S, sg, row = _flat(np.stack([np.hstack([p[e1] @ Mi.T, p[e2] @ Mi.T]) for Mi, _ in fe._maps]), [g for _, g in fe._maps])
    N = np.ascontiguousarray(np.stack([m.n @ Mi.T for Mi, _ in fe._maps]).reshape(-1, 2))
    Q = np.ascontiguousarray(np.column_stack([np.asarray(st["q"], float) for st in states]))
    Ag = [np.asarray(st["A"], float)[fe.gnodes] for st in states]
    A1 = np.ascontiguousarray(np.column_stack([a[fe.gidx[e1]] for a in Ag]))
    A2 = np.ascontiguousarray(np.column_stack([a[fe.gidx[e2]] for a in Ag]))
    bx = Boxes(pz, pr, S, order_for(tol) + 1, leaf=leaf)
    nf = len(states)
    O = np.zeros((len(bx.ex), 3, nf))
    GX, GW = ps._gauss_tables(max(int(order), 8, int(ps._ORD_N.max())))
    _axi_list(bx.ex, bx.ey, bx.elist, bx.lptr, bx.lidx, bx.order, S, sg, row, Q, 8, False, 2.0, bool(field), 8 if psi else 0, GX, GW, ps._CS, ps._GS,
              ps._ORD_HI, ps._ORD_N, O)  # fmt: skip
    nnear = np.zeros(len(bx.ex), np.int64)
    _iron_axi_list(bx.ex, bx.ey, bx.elist, bx.lptr, bx.lidx, bx.order, S, N, sg, row, A1, A2, float(near_fac), int(order), GX, GW, ps._CS, ps._GS,
                   bool(field), bool(psi), O, nnear)  # fmt: skip
    I, J = _iron_axi_list_near(bx.ex, bx.ey, bx.elist, bx.lptr, bx.lidx, S, float(near_fac), nnear)
    for c in range(0, len(I), ps._NEAR_CHUNK):
        i, j = I[c : c + ps._NEAR_CHUNK], J[c : c + ps._NEAR_CHUNK]
        (D1, D2), G = ring.dl_linear_axi(bx.ex[i], bx.ey[i], S[j], N[j, 0], N[j, 1], order=fe.metric.order, want_grad=bool(field))
        for k in range(nf):
            a1, a2 = sg[j] * A1[row[j], k], sg[j] * A2[row[j], k]
            if psi:
                O[:, 2, k] -= np.bincount(i, weights=a1 * D1 + a2 * D2, minlength=len(bx.ex))
            if field:
                (B1z, B1r), (B2z, B2r) = G
                O[:, 0, k] -= np.bincount(i, weights=a1 * B1z + a2 * B2z, minlength=len(bx.ex))
                O[:, 1, k] -= np.bincount(i, weights=a1 * B1r + a2 * B2r, minlength=len(bx.ex))
    out = bx.combine(O)
    if info is not None:
        d = _info(bx, t0, tol)
        d["double_layer_pairs_by_the_near_routine"] = len(I)
        info.update(d)
    return out[:, 0], out[:, 1], out[:, 2]
