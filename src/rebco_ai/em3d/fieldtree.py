"""A multipole tree for ``em3d.derivatives``: the local expansions at many points from many elements, with
the error of every derivative order controlled.

Sources -> multipoles. The elements (triangles, tetrahedra, segments with their densities) are sorted into a
binary tree. Every cell carries the multipole moments of its elements about its centre, to degree p,

    M_n^m = sum_elements density int_element Y_n^m(y - c) dy          (regular solid harmonics, ``kernels.solid``)

EXACTLY: the integrand is a polynomial of degree n, and the leaves integrate it with a rule of that degree; the
cells above get theirs by the exact shift Y_n^m(a + b) = sum Y_k^l(a) Y_(n-k)^(m-l)(b). So a cell stands for its
elements as they are, not for quadrature points, and the only error of using it is the truncation at p.

Multipoles -> the local expansion at a point (one target at a time: the points are few against the sources, a
tree of them would gain little). For a point at x0, outside the cell's sphere of radius a, at the distance d of
its centre,

    L_j^k += (-1)^j sum_(n <= p_j) sum_m conj(M_n^m) T_(n+j)^(m+k)(x0 - c)

and what is left out of degree j (the order-j derivatives of the potential) is at most

    (cell's |density|) j! / d^(j+1)  x  sum_(n > p_j) C(n + j, j) (a / d)^n:

each derivative order costs about one degree of the multipoles, the binomial. p_j is chosen per cell, per point
and per order from that bound.

The tolerance. In the direct sum every element is good to tol of its own contribution. Here the error allowed to
a cell in order j is tol times the larger of its own contribution and its share (by |density|) of the sum of all
contributions in absolute value, S_j = sum_elements |density| j! / d^(j+1), so that the total stays below
2 tol S_j: the same statement as for the direct sum, to a factor of 2. That share is what makes high orders cheap:
their S_j is made by the few nearest elements (it falls like d^-(j+1)), so a cell ten times further than those
owes order 8 nothing and is not evaluated for it. S_j comes from a first pass down the tree (a lower bound, so the
error bound holds).

A cell that is too near for any p_j <= p is opened; a leaf that is too near hands its elements to the exact
element expansions of the direct path (``kernels.local3d``), one by one. The distances for the refusal of points
(nearest element, in metres and in element sizes) are exact, by a search of their own.

The seam for another far field (Project-Rat's MLFMM on a GPU, docs/dev/MLFMM_FARFIELD.md) is not here but in
``em3d.derivatives``: ``far=`` takes anything that returns the local expansions of POINT sources at the targets,
and the elements near each point are then corrected by exact minus point rule. This tree is the toolkit's own
far field, with exact moments, which needs no such correction.
"""

from math import comb

import numba as nb
import numpy as np

from ..kernels.local3d import (
    ON_SOURCE,
    _add_abs,
    _element_segment,
    _element_tet,
    _element_triangle,
    _seg_dist2,
    _tet_dist2,
    _tri_dist2,
)
from ..kernels.solid import _irregular, _regular
from ..kernels.tet3d import tet_rule
from .field import _build_tree

__all__ = ["FieldTree"]


def triangle_rule(n):
    """A rule on the triangle exact to degree 2 n - 1: barycentric points (n^2, 3) and weights that sum to 1."""
    from scipy.special import roots_jacobi, roots_legendre

    x1, w1 = roots_jacobi(n, 1, 0)
    x2, w2 = roots_legendre(n)
    u, t = np.meshgrid((x1 + 1) / 2, (x2 + 1) / 2, indexing="ij")
    l1, l2 = u.ravel(), (t * (1 - u)).ravel()
    w = np.outer(w1, w2).ravel()
    return np.column_stack([1 - l1 - l2, l1, l2]), w / w.sum()


@nb.njit(cache=True)
def _cells(st, en, perm, lo, hi, size, charge, ccen, crad, chmax, cq):
    for k in range(len(st)):
        blo = np.full(3, 1e300)
        bhi = np.full(3, -1e300)
        hm = 0.0
        q = 0.0
        for jj in range(st[k], en[k]):
            j = perm[jj]
            for c in range(3):
                blo[c] = min(blo[c], lo[j, c])
                bhi[c] = max(bhi[c], hi[j, c])
            hm = max(hm, size[j])
            q += charge[j]
        for c in range(3):
            ccen[k, c] = 0.5 * (blo[c] + bhi[c])
        crad[k] = 0.5 * np.sqrt(np.sum((bhi - blo) ** 2))
        chmax[k] = hm
        cq[k] = q


@nb.njit(parallel=True, cache=True)
def _p2m(leaves, st, en, perm, kind, idx, ccen, p, tri_v, tri_w, TB, TW, tet_v, tet_w, QB, QW, seg_v, seg_i, gx, gw, M):
    """The moments of the leaves, exact to degree p."""
    nc = (p + 1) * (p + 2) // 2
    for q in nb.prange(len(leaves)):
        k = leaves[q]
        tmp = np.empty(nc, np.complex128)
        acc = np.zeros(nc, np.complex128)
        c = ccen[k]
        for jj in range(st[k], en[k]):
            e = perm[jj]
            i = idx[e]
            acc[:] = 0.0
            if kind[e] == 0:
                v = tri_v[i]
                ax, ay, az = v[1, 0] - v[0, 0], v[1, 1] - v[0, 1], v[1, 2] - v[0, 2]
                bx, by, bz = v[2, 0] - v[0, 0], v[2, 1] - v[0, 1], v[2, 2] - v[0, 2]
                area = 0.5 * np.sqrt((ay * bz - az * by) ** 2 + (az * bx - ax * bz) ** 2 + (ax * by - ay * bx) ** 2)
                for g in range(len(TW)):
                    _regular(TB[g, 0] * v[0, 0] + TB[g, 1] * v[1, 0] + TB[g, 2] * v[2, 0] - c[0],
                             TB[g, 0] * v[0, 1] + TB[g, 1] * v[1, 1] + TB[g, 2] * v[2, 1] - c[1],
                             TB[g, 0] * v[0, 2] + TB[g, 1] * v[1, 2] + TB[g, 2] * v[2, 2] - c[2], p, tmp)  # fmt: skip
                    for s in range(nc):
                        acc[s] += TW[g] * area * tmp[s]
                for ch in range(4):
                    if tri_w[i, ch] != 0.0:
                        for s in range(nc):
                            M[k, ch, s] += tri_w[i, ch] * acc[s]
            elif kind[e] == 1:
                v = tet_v[i]
                vol = abs(
                    (v[1, 0] - v[0, 0]) * ((v[2, 1] - v[0, 1]) * (v[3, 2] - v[0, 2]) - (v[2, 2] - v[0, 2]) * (v[3, 1] - v[0, 1]))
                    + (v[1, 1] - v[0, 1]) * ((v[2, 2] - v[0, 2]) * (v[3, 0] - v[0, 0]) - (v[2, 0] - v[0, 0]) * (v[3, 2] - v[0, 2]))
                    + (v[1, 2] - v[0, 2]) * ((v[2, 0] - v[0, 0]) * (v[3, 1] - v[0, 1]) - (v[2, 1] - v[0, 1]) * (v[3, 0] - v[0, 0]))
                ) / 6.0
                for g in range(len(QW)):
                    _regular(QB[g, 0] * v[0, 0] + QB[g, 1] * v[1, 0] + QB[g, 2] * v[2, 0] + QB[g, 3] * v[3, 0] - c[0],
                             QB[g, 0] * v[0, 1] + QB[g, 1] * v[1, 1] + QB[g, 2] * v[2, 1] + QB[g, 3] * v[3, 1] - c[1],
                             QB[g, 0] * v[0, 2] + QB[g, 1] * v[1, 2] + QB[g, 2] * v[2, 2] + QB[g, 3] * v[3, 2] - c[2], p, tmp)  # fmt: skip
                    for s in range(nc):
                        acc[s] += QW[g] * vol * tmp[s]
                for ch in range(3):
                    if tet_w[i, ch] != 0.0:
                        for s in range(nc):
                            M[k, ch, s] += tet_w[i, ch] * acc[s]
            else:
                a, b = seg_v[i, 0], seg_v[i, 1]
                ex, ey, ez = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                for g in range(len(gw)):
                    u = 0.5 * (gx[g] + 1.0)
                    _regular(a[0] + u * ex - c[0], a[1] + u * ey - c[1], a[2] + u * ez - c[2], p, tmp)
                    for s in range(nc):
                        acc[s] += 0.5 * gw[g] * tmp[s]  # times the length, which is in (ex, ey, ez) below
                for s in range(nc):
                    M[k, 0, s] += seg_i[i] * ex * acc[s]
                    M[k, 1, s] += seg_i[i] * ey * acc[s]
                    M[k, 2, s] += seg_i[i] * ez * acc[s]


@nb.njit(parallel=True, cache=True)
def _unit_moments(leaves, st, en, perm, kind, idx, ccen, p, tri_v, TB, TW, tet_v, QB, QW, seg_v, gx, gw, U):
    """U[e]: the moments about its leaf's centre of element e with the density 1 (a segment: per unit of
    current times length), exact to degree p. They are the geometry's alone: the leaves' moments for any
    densities are sums of them (``_leaf_moments``)."""
    nc = (p + 1) * (p + 2) // 2
    for q in nb.prange(len(leaves)):
        k = leaves[q]
        tmp = np.empty(nc, np.complex128)
        acc = np.zeros(nc, np.complex128)
        c = ccen[k]
        for jj in range(st[k], en[k]):
            e = perm[jj]
            i = idx[e]
            acc[:] = 0.0
            if kind[e] == 0:
                v = tri_v[i]
                ax, ay, az = v[1, 0] - v[0, 0], v[1, 1] - v[0, 1], v[1, 2] - v[0, 2]
                bx, by, bz = v[2, 0] - v[0, 0], v[2, 1] - v[0, 1], v[2, 2] - v[0, 2]
                area = 0.5 * np.sqrt((ay * bz - az * by) ** 2 + (az * bx - ax * bz) ** 2 + (ax * by - ay * bx) ** 2)
                for g in range(len(TW)):
                    _regular(TB[g, 0] * v[0, 0] + TB[g, 1] * v[1, 0] + TB[g, 2] * v[2, 0] - c[0],
                             TB[g, 0] * v[0, 1] + TB[g, 1] * v[1, 1] + TB[g, 2] * v[2, 1] - c[1],
                             TB[g, 0] * v[0, 2] + TB[g, 1] * v[1, 2] + TB[g, 2] * v[2, 2] - c[2], p, tmp)  # fmt: skip
                    for s in range(nc):
                        acc[s] += TW[g] * area * tmp[s]
            elif kind[e] == 1:
                v = tet_v[i]
                vol = abs(
                    (v[1, 0] - v[0, 0]) * ((v[2, 1] - v[0, 1]) * (v[3, 2] - v[0, 2]) - (v[2, 2] - v[0, 2]) * (v[3, 1] - v[0, 1]))
                    + (v[1, 1] - v[0, 1]) * ((v[2, 2] - v[0, 2]) * (v[3, 0] - v[0, 0]) - (v[2, 0] - v[0, 0]) * (v[3, 2] - v[0, 2]))
                    + (v[1, 2] - v[0, 2]) * ((v[2, 0] - v[0, 0]) * (v[3, 1] - v[0, 1]) - (v[2, 1] - v[0, 1]) * (v[3, 0] - v[0, 0]))
                ) / 6.0
                for g in range(len(QW)):
                    _regular(QB[g, 0] * v[0, 0] + QB[g, 1] * v[1, 0] + QB[g, 2] * v[2, 0] + QB[g, 3] * v[3, 0] - c[0],
                             QB[g, 0] * v[0, 1] + QB[g, 1] * v[1, 1] + QB[g, 2] * v[2, 1] + QB[g, 3] * v[3, 1] - c[1],
                             QB[g, 0] * v[0, 2] + QB[g, 1] * v[1, 2] + QB[g, 2] * v[2, 2] + QB[g, 3] * v[3, 2] - c[2], p, tmp)  # fmt: skip
                    for s in range(nc):
                        acc[s] += QW[g] * vol * tmp[s]
            else:
                a, b = seg_v[i, 0], seg_v[i, 1]
                ex, ey, ez = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                for g in range(len(gw)):
                    u = 0.5 * (gx[g] + 1.0)
                    _regular(a[0] + u * ex - c[0], a[1] + u * ey - c[1], a[2] + u * ez - c[2], p, tmp)
                    for s in range(nc):
                        acc[s] += 0.5 * gw[g] * tmp[s]  # times the length, which is in (ex, ey, ez) below
            for s in range(nc):
                U[e, s] = acc[s]


@nb.njit(parallel=True, cache=True)
def _leaf_moments(leaves, st, en, perm, kind, idx, tri_w, tet_w, seg_v, seg_i, U, M):
    """The moments of the leaves from the elements' unit moments and their densities."""
    nc = U.shape[1]
    for q in nb.prange(len(leaves)):
        k = leaves[q]
        for jj in range(st[k], en[k]):
            e = perm[jj]
            i = idx[e]
            if kind[e] == 0:
                for ch in range(4):
                    if tri_w[i, ch] != 0.0:
                        for s in range(nc):
                            M[k, ch, s] += tri_w[i, ch] * U[e, s]
            elif kind[e] == 1:
                for ch in range(3):
                    if tet_w[i, ch] != 0.0:
                        for s in range(nc):
                            M[k, ch, s] += tet_w[i, ch] * U[e, s]
            else:
                for ch in range(3):
                    w = seg_i[i] * (seg_v[i, 1, ch] - seg_v[i, 0, ch])
                    for s in range(nc):
                        M[k, ch, s] += w * U[e, s]


@nb.njit(cache=True, inline="always")
def _get(c, n, m):
    """Coefficient (n, m) for any m from the stored m >= 0: X_n^-m = (-1)^m conj(X_n^m)."""
    if m >= 0:
        return c[n * (n + 1) // 2 + m]
    v = np.conj(c[n * (n + 1) // 2 - m])
    return v if (-m) % 2 == 0 else -v


@nb.njit(parallel=True, cache=True)
def _m2m(parents, kids, ccen, p, chan, M):
    """The parents of one level from their two children: M'_n^m = sum_(k, l) Y_k^l(c_child - c_parent) M_(n-k)^(m-l)."""
    nc = (p + 1) * (p + 2) // 2
    for q in nb.prange(len(parents)):
        par = parents[q]
        Y = np.empty(nc, np.complex128)
        for side in range(2):
            k = kids[par, side]
            _regular(ccen[k, 0] - ccen[par, 0], ccen[k, 1] - ccen[par, 1], ccen[k, 2] - ccen[par, 2], p, Y)
            for ch in range(4):
                if not chan[ch]:
                    continue
                Mc = M[k, ch]
                for n in range(p + 1):
                    for m in range(n + 1):
                        s = 0.0j
                        for kk in range(n + 1):
                            nn = n - kk
                            for ll in range(max(-kk, m - nn), min(kk, m + nn) + 1):
                                s += _get(Y, kk, ll) * _get(Mc, nn, m - ll)
                        M[par, ch, n * (n + 1) // 2 + m] += s


@nb.njit(parallel=True, cache=True)
def _nearest(X, st, en, kids, perm, kind, idx, ccen, crad, chmax, size, gsize, tri_v, tet_v, seg_v, dmin, ratio):
    """The distance to the nearest element and the least distance in element sizes, exactly, by branch and bound."""
    for i in nb.prange(len(X)):
        x0 = X[i]
        stack = np.empty(256, np.int64)
        stack[0] = 0
        sp = 1
        dm = np.inf
        rt = np.inf
        while sp > 0:
            sp -= 1
            k = stack[sp]
            d = np.sqrt((x0[0] - ccen[k, 0]) ** 2 + (x0[1] - ccen[k, 1]) ** 2 + (x0[2] - ccen[k, 2]) ** 2)
            lb = max(d - crad[k], 0.0)
            if lb >= dm and lb >= rt * chmax[k]:
                continue
            if kids[k, 0] < 0:
                for jj in range(st[k], en[k]):
                    e = perm[jj]
                    j = idx[e]
                    if kind[e] == 0:
                        de = np.sqrt(_tri_dist2(x0[0], x0[1], x0[2], tri_v[j]))
                    elif kind[e] == 1:
                        de = np.sqrt(_tet_dist2(x0[0], x0[1], x0[2], tet_v[j]))
                    else:
                        a, b = seg_v[j, 0], seg_v[j, 1]
                        de = np.sqrt(_seg_dist2(x0[0], x0[1], x0[2], a[0], a[1], a[2], b[0], b[1], b[2]))
                    dm = min(dm, de)
                    if de <= ON_SOURCE * size[e]:
                        rt = 0.0
                    elif gsize[e] > 0.0:
                        rt = min(rt, de / gsize[e])
            else:
                a_, b_ = kids[k, 0], kids[k, 1]
                da = (x0[0] - ccen[a_, 0]) ** 2 + (x0[1] - ccen[a_, 1]) ** 2 + (x0[2] - ccen[a_, 2]) ** 2
                db = (x0[0] - ccen[b_, 0]) ** 2 + (x0[1] - ccen[b_, 1]) ** 2 + (x0[2] - ccen[b_, 2]) ** 2
                if da < db:  # the nearer child last on the stack: first to be searched
                    stack[sp], stack[sp + 1] = b_, a_
                else:
                    stack[sp], stack[sp + 1] = a_, b_
                sp += 2
        dmin[i] = dm
        ratio[i] = rt


@nb.njit(parallel=True, cache=True)
def _scale(X, P, st, en, kids, perm, ccen, crad, cq, ecen, size, charge, sig):
    """sig[i, j] = a lower bound of sum_elements |density| / d^(j+1), j = 0 ... P (cells from twice their radius
    as one charge at d + a; nearer leaves element by element at d + 3/4 size, beyond its farthest corner)."""
    for i in nb.prange(len(X)):
        x0 = X[i]
        stack = np.empty(256, np.int64)
        stack[0] = 0
        sp = 1
        acc = np.zeros(P + 1)
        while sp > 0:
            sp -= 1
            k = stack[sp]
            d = np.sqrt((x0[0] - ccen[k, 0]) ** 2 + (x0[1] - ccen[k, 1]) ** 2 + (x0[2] - ccen[k, 2]) ** 2)
            if d > 2.0 * crad[k]:
                r = 1.0 / (d + crad[k])
                t = cq[k] * r
                for j in range(P + 1):
                    acc[j] += t
                    t *= r
            elif kids[k, 0] < 0:
                for jj in range(st[k], en[k]):
                    e = perm[jj]
                    de = np.sqrt((x0[0] - ecen[e, 0]) ** 2 + (x0[1] - ecen[e, 1]) ** 2 + (x0[2] - ecen[e, 2]) ** 2)
                    r = 1.0 / (de + 0.75 * size[e])
                    t = charge[e] * r
                    for j in range(P + 1):
                        acc[j] += t
                        t *= r
            else:
                stack[sp], stack[sp + 1] = kids[k, 0], kids[k, 1]
                sp += 2
        sig[i] = acc


@nb.njit(parallel=True, cache=True)
def _evaluate(X, P, p, tolw, sig, qtot, binom, chan, st, en, kids, perm, kind, idx, ccen, crad, cq, M,
              tri_v, tri_cen, tri_h, tri_w, eta_tri, tet_v, tet_cen, tet_h, tet_w, eta64, eta27, B64, W64, B27, W27, seg_v, seg_i,
              gx3, gw3, go3, rho3, gx4, gw4, go4, rho4, gx1, gw1, go1, rho1, L, sabs, stats):  # fmt: skip
    """L[i, c, :] = the local expansion to degree P about X[i] of the four potentials. sabs[i, j]: the sum of the
    contributions to degree j in absolute value (a cell as its |density| at its centre, raised for its near side). stats[i] = (cells used,
    elements taken one by one, kernel evaluations of those, terms of the multipole sums)."""
    nc = (P + 1) * (P + 2) // 2
    for i in nb.prange(len(X)):
        x0 = X[i]
        acc = np.zeros((4, nc), np.complex128)
        tmp = np.empty(nc, np.complex128)
        U = np.empty(nc, np.complex128)
        wk = np.empty((22, nc), np.complex128)
        T = np.empty((p + P + 1) * (p + P + 2) // 2, np.complex128)
        pj = np.empty(P + 1, np.int64)
        relax = np.empty(P + 1)
        sa = np.zeros(P + 1)
        stack = np.empty(256, np.int64)
        stack[0] = 0
        sp = 1
        ncell = nel = nev = nterm = 0
        while sp > 0:
            sp -= 1
            k = stack[sp]
            a = crad[k]
            dx_, dy_, dz_ = x0[0] - ccen[k, 0], x0[1] - ccen[k, 1], x0[2] - ccen[k, 2]
            d = np.sqrt(dx_ * dx_ + dy_ * dy_ + dz_ * dz_)
            ok = d > 1.02 * a
            pmax = -1
            if ok:
                th = a / d
                # the error allowed in order j, relative to the cell's own contribution cq j! / d^(j+1):
                # tol max(1, (its share of S_j) / (its own)) = tol max(1, sig_j d^(j+1) / qtot)
                dj = d
                for j in range(P + 1):
                    relax[j] = tolw[i, j] * max(1.0, sig[i, j] * dj / qtot)
                    dj *= d
                for j in range(P + 1):
                    # the least pp with sum_(n > pp) C(n + j, j) th^n <= relax[j]; pp = -1: the cell owes order j nothing
                    found = False
                    thn = 1.0  # th^(pp + 1)
                    for pp in range(-1, p + 1):
                        r = th * (pp + 2 + j) / (pp + 2)
                        if r < 1.0 and binom[pp + 1 + j, j] * thn / (1.0 - r) <= relax[j]:
                            pj[j] = pp
                            found = True
                            break
                        thn *= th
                    if not found:
                        ok = False
                        break
                    if pj[j] >= 0:
                        pmax = max(pmax, pj[j] + j)
            if ok:
                ncell += 1
                _irregular(dx_, dy_, dz_, max(pmax, P), T)
                # the cell's part of the sum in absolute value: one charge at its centre, raised by
                # (1 - (a / d)^2)^(-(j + 1) / 2) for the elements on its near side (an estimate, from above for a ball)
                fac = 1.0 / np.sqrt(1.0 - th * th)
                t_ = cq[k] * fac
                for j in range(P + 1):
                    b = j * (j + 1) // 2
                    mx = 0.0
                    for m in range(j + 1):
                        mx = max(mx, abs(T[b + m].real) + abs(T[b + m].imag))
                    sa[j] += t_ * mx
                    t_ *= fac
                if pmax < 0:
                    continue
                for j in range(P + 1):
                    pp = pj[j]
                    if pp < 0:
                        continue
                    sgn = 1.0 if j % 2 == 0 else -1.0
                    b = j * (j + 1) // 2
                    for ch in range(4):
                        if not chan[ch]:
                            continue
                        Mc = M[k, ch]
                        for kk in range(j + 1):
                            s = 0.0j
                            for n in range(pp + 1):
                                mb = n * (n + 1) // 2
                                tb = (n + j) * (n + j + 1) // 2
                                s += Mc[mb].real * T[tb + kk]
                                for m in range(1, n + 1):
                                    # m > 0: conj(M_n^m) T_(n+j)^(m+kk);  -m: (-1)^m M_n^m T_(n+j)^(kk-m)
                                    s += np.conj(Mc[mb + m]) * T[tb + m + kk]
                                    if kk - m >= 0:
                                        tv = T[tb + kk - m]
                                    else:
                                        tv = np.conj(T[tb + m - kk])
                                        if (m - kk) % 2 == 1:
                                            tv = -tv
                                    if m % 2 == 1:
                                        tv = -tv
                                    s += Mc[mb + m] * tv
                            acc[ch, b + kk] += sgn * s
                    nterm += (j + 1) * (pp + 1) * (pp + 1)
            elif kids[k, 0] < 0:
                for jj in range(st[k], en[k]):
                    e = perm[jj]
                    j = idx[e]
                    nel += 1
                    if kind[e] == 0:
                        cnt = _element_triangle(x0, tri_v[j], tri_cen[j], tri_h[j], P, eta_tri, gx3, gw3, go3, rho3, U, wk, tmp)
                        if cnt < 0:
                            continue
                        wa = 0.0
                        for ch in range(4):
                            w = tri_w[j, ch]
                            wa += abs(w)
                            if w != 0.0:
                                for s_ in range(nc):
                                    acc[ch, s_] += w * U[s_]
                        _add_abs(U, P, wa, sa)
                    elif kind[e] == 1:
                        cnt = _element_tet(x0, tet_v[j], tet_cen[j], tet_h[j], P, eta64, eta27, B64, W64, B27, W27, gx4, gw4, go4, rho4, U, wk, tmp)
                        if cnt < 0:
                            continue
                        wa = 0.0
                        for ch in range(3):
                            w = tet_w[j, ch]
                            wa += abs(w)
                            if w != 0.0:
                                for s_ in range(nc):
                                    acc[ch, s_] += w * U[s_]
                        _add_abs(U, P, wa, sa)
                    else:
                        cnt = _element_segment(x0, seg_v[j, 0], seg_v[j, 1], P, gx1, gw1, go1, rho1, U, tmp)
                        if cnt < 0:
                            continue
                        ex, ey, ez = seg_v[j, 1, 0] - seg_v[j, 0, 0], seg_v[j, 1, 1] - seg_v[j, 0, 1], seg_v[j, 1, 2] - seg_v[j, 0, 2]
                        w = seg_i[j] / np.sqrt(ex * ex + ey * ey + ez * ez)
                        for s_ in range(nc):
                            acc[0, s_] += w * ex * U[s_]
                            acc[1, s_] += w * ey * U[s_]
                            acc[2, s_] += w * ez * U[s_]
                        _add_abs(U, P, abs(seg_i[j]), sa)
                    nev += cnt
            else:
                stack[sp], stack[sp + 1] = kids[k, 0], kids[k, 1]
                sp += 2
        L[i] = acc
        sabs[i] = sa
        stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3] = ncell, nel, nev, nterm


class FieldTree:
    """The tree and the multipole moments of a ``derivatives.Sources`` with real densities (``arrays``: what
    ``derivatives._arrays`` makes of it). p: the degree of the moments. leaf: elements per leaf. share=False:
    every cell good to tol of its OWN contribution in every order, without the share of the sum (the plain
    statement; for measuring what the share saves).
    unit=True keeps every element's moments for the density 1 ((p + 1)(p + 2) / 2 complex numbers an element,
    2.4 kB at p = 16): ``set_densities`` then gives the tree for other densities on the same elements without
    integrating again (the integration is 80 % of the setup, the rest the passing of the moments upwards)."""

    def __init__(self, arrays, p=16, leaf=16, share=True, unit=False):
        self.a, self.p, self.share = arrays, int(p), bool(share)
        a = arrays
        nt, ne, ns = len(a["tri_v"]), len(a["tet_v"]), len(a["seg_v"])
        self.kind = np.concatenate([np.zeros(nt, np.int64), np.ones(ne, np.int64), np.full(ns, 2, np.int64)])
        self.idx = np.concatenate([np.arange(nt), np.arange(ne), np.arange(ns)])
        seg_len = np.linalg.norm(a["seg_v"][:, 1] - a["seg_v"][:, 0], axis=1)
        self.ecen = np.ascontiguousarray(np.concatenate([a["tri_cen"], a["tet_cen"], a["seg_v"].mean(axis=1)]))
        self.size = np.concatenate([a["tri_h"], a["tet_h"], seg_len])
        self.gsize = np.concatenate([a["tri_h"] * a["tri_gd"], a["tet_h"] * a["tet_gd"], np.zeros(len(seg_len))])  # 0: not guarded (segments never)
        self._lo = np.concatenate([a["tri_v"].min(axis=1), a["tet_v"].min(axis=1), a["seg_v"].min(axis=1)])
        self._hi = np.concatenate([a["tri_v"].max(axis=1), a["tet_v"].max(axis=1), a["seg_v"].max(axis=1)])
        self._area = 0.5 * np.linalg.norm(np.cross(a["tri_v"][:, 1] - a["tri_v"][:, 0], a["tri_v"][:, 2] - a["tri_v"][:, 0]), axis=1)
        self._vol = np.abs(np.linalg.det(a["tet_v"][:, 1:] - a["tet_v"][:, :1])) / 6.0
        self._seg_len = seg_len
        perm, st, en, kids = _build_tree(self.ecen, leaf)
        self.perm, self.st, self.en, self.kids = perm.astype(np.int64), st.astype(np.int64), en.astype(np.int64), kids.astype(np.int64)
        n = len(st)
        self.ccen, self.crad, self.chmax, self.cq = np.zeros((n, 3)), np.zeros(n), np.zeros(n), np.zeros(n)
        _cells(self.st, self.en, self.perm, self._lo, self._hi, self.size, np.zeros(len(self.size)), self.ccen, self.crad, self.chmax, self.cq)  # the cells, which the unit moments need
        parent = np.full(n, -1, np.int64)
        has = self.kids[:, 0] >= 0
        parent[self.kids[has, 0]] = np.nonzero(has)[0]
        parent[self.kids[has, 1]] = np.nonzero(has)[0]
        depth = np.zeros(n, np.int64)
        for k in range(1, n):  # children have larger indices than their parents (``_build_tree``)
            depth[k] = depth[parent[k]] + 1
        self._has, self._depth = has, depth
        self.n_cells, self.n_leaves = n, int((~has).sum())
        self.U = None
        if unit:
            self.U = np.zeros((len(self.kind), (self.p + 1) * (self.p + 2) // 2), np.complex128)
            _unit_moments(np.nonzero(~has)[0], self.st, self.en, self.perm, self.kind, self.idx, self.ccen, self.p, a["tri_v"], *self._rules()[:2],
                          a["tet_v"], *self._rules()[2:4], a["seg_v"], *self._rules()[4:], self.U)  # fmt: skip
        self.set_densities(arrays)

    def _rules(self):
        ng = self.p // 2 + 1  # exact to degree 2 ng - 1 >= p
        TB, TW = triangle_rule(ng)
        QB, QW = tet_rule(ng)
        gx, gw = np.polynomial.legendre.leggauss(ng)
        return np.ascontiguousarray(TB), TW, np.ascontiguousarray(QB), QW, gx, gw

    def set_densities(self, arrays):
        """The moments for the densities of ``arrays``, which has the elements this tree was built on (the caller
        sees to that): from the kept unit moments (``unit=True``), else by integrating again."""
        a = self.a = arrays
        ne, ns = len(a["tet_v"]), len(a["seg_v"])
        has, n = self._has, len(self.st)
        self.charge = np.concatenate([self._area * np.abs(a["tri_w"]).sum(axis=1), self._vol * np.abs(a["tet_w"]).sum(axis=1), self._seg_len * np.abs(a["seg_i"])])
        self.qtot = float(self.charge.sum())
        self.chan = np.array([np.any(a["tri_w"][:, c] != 0.0) or (c < 3 and (np.any(a["tet_w"][:, c] != 0.0) if ne else False)) or (c < 3 and ns > 0) for c in range(4)])
        _cells(self.st, self.en, self.perm, self._lo, self._hi, self.size, self.charge, self.ccen, self.crad, self.chmax, self.cq)
        self.M = np.zeros((n, 4, (self.p + 1) * (self.p + 2) // 2), np.complex128)
        if self.U is not None:
            _leaf_moments(np.nonzero(~has)[0], self.st, self.en, self.perm, self.kind, self.idx, a["tri_w"], a["tet_w"], a["seg_v"], a["seg_i"], self.U, self.M)
        else:
            TB, TW, QB, QW, gx, gw = self._rules()
            _p2m(np.nonzero(~has)[0], self.st, self.en, self.perm, self.kind, self.idx, self.ccen, self.p, a["tri_v"], a["tri_w"], TB, TW,
                 a["tet_v"], a["tet_w"], QB, QW, a["seg_v"], a["seg_i"], gx, gw, self.M)  # fmt: skip
        for lev in range(int(self._depth.max()) - 1, -1, -1):  # the deepest parents first, a level at a time
            _m2m(np.nonzero(has & (self._depth == lev))[0], self.kids, self.ccen, self.p, self.chan, self.M)

    def megabytes(self):
        return (self.M.nbytes + self.ecen.nbytes * 4 + self.ccen.nbytes * 3 + (0 if self.U is None else self.U.nbytes)) / 1e6

    def nearest(self, X):
        a = self.a
        dmin, ratio = np.full(len(X), np.inf), np.full(len(X), np.inf)
        if len(self.kind):
            _nearest(X, self.st, self.en, self.kids, self.perm, self.kind, self.idx, self.ccen, self.crad, self.chmax, self.size, self.gsize, a["tri_v"], a["tet_v"], a["seg_v"], dmin, ratio)
        return dmin, ratio

    def expansions(self, X, P, tolw, eta, plans):
        """(n, 4, ncx(P)) local expansions at X, the sums of the contributions in absolute value (n, P + 1), and the
        statistics of the traversal. tolw (n, P + 1): the tolerance per point and degree (the cells'; ``eta`` and
        ``plans`` carry the elements')."""
        a = self.a
        n = len(X)
        L = np.zeros((n, 4, (P + 1) * (P + 2) // 2), np.complex128)
        stats = np.zeros((n, 4), np.int64)
        sabs = np.zeros((n, P + 1))
        if not len(self.kind) or self.qtot == 0.0:
            return L, sabs, dict(cells_per_point=0.0, elements_per_point=0.0, kernel_evaluations=0, multipole_terms=0)
        sig = np.zeros((n, P + 1))
        if self.share:
            _scale(X, P, self.st, self.en, self.kids, self.perm, self.ccen, self.crad, self.cq, self.ecen, self.size, self.charge, sig)
        binom = np.array([[float(comb(i, j)) if j <= i else 0.0 for j in range(P + 1)] for i in range(self.p + P + 3)])
        _evaluate(X, P, self.p, np.ascontiguousarray(tolw), sig, self.qtot, binom, self.chan, self.st, self.en, self.kids, self.perm, self.kind, self.idx, self.ccen, self.crad, self.cq, self.M,
                  a["tri_v"], a["tri_cen"], a["tri_h"], a["tri_w"], eta[0], a["tet_v"], a["tet_cen"], a["tet_h"], a["tet_w"], eta[1], eta[2],
                  a["B64"], a["W64"], a["B27"], a["W27"], a["seg_v"], a["seg_i"], *plans[0], *plans[1], *plans[2], L, sabs, stats)  # fmt: skip
        return L, sabs, dict(cells_per_point=float(stats[:, 0].mean()), elements_per_point=float(stats[:, 1].mean()), kernel_evaluations=int(stats[:, 2].sum()),
                       multipole_terms=int(stats[:, 3].sum()))  # fmt: skip
