"""Galerkin 1/R integrals over pairs of long, thin triangles ("needles"): exact along the tape, graded Gauss across.

    P = int_tau int_sigma dS dS' / |r - r'|      for two flat triangles that have a pair of parallel edges

On the straight part of a magnet the right elements are hundreds of times longer than wide. The general rules of
``kernels.tri3d`` (an outer 7-point rule, or the outer triangle cut 4 x 4, of the exact inner potential) lose their
accuracy there: against the reference values below, a common short edge is 2.7 % off at aspect 10 and 6 % at 100,
neighbours side by side 0.2 % at 1000 (``tests/unit/test_kernels_needles.py``).

**The method is not ours.** It is the extruded rule of the htsbem code, re-implemented from its description
("Needle elements: Galerkin 1/R integrals over long, thin triangles", written 2026-11-06 at htsbem commit 666d327,
which gives all formulas, the parameters, a reference implementation in plain Python and reference values). Its
authors state that it is checked numerically, not proven; so is this implementation, against the same values
(1e-10). If you use it in a paper, describe it so and credit htsbem.

The idea. Two triangles of one straight share a direction e (an edge along the tape). With x = r . e each triangle
is a stack of slices parallel to e, slice s in [0, 1] running from x_lo(s) to x_hi(s) at the transverse position
r(s). For two slices at the transverse distance rho the integral of 1 / R along e is elementary,

    int int dx dx' / sqrt((x - x')^2 + rho^2) = G(b - c) + G(a - d) - G(b - d) - G(a - c),   G(u) = u asinh(u / rho) - sqrt(u^2 + rho^2),

so only the two transverse parameters (s, s') are integrated numerically: Gauss-Legendre on panels graded
geometrically (ratio 0.15) towards the lines where the integrand is not smooth (the line of closest approach, and
the cusps where two slice ends align, which are 1 / aspect wide). Touching pairs: 14 points per panel. Separated
pairs: each panel takes its number of points (3 to 10) from the Bernstein ellipse through the nearest complex
singularity of the integrand, which is known exactly. The cost hardly depends on the aspect ratio.

    needle_pairs(P, T, I, J)     the pairs (I[k], J[k]) of a mesh; nan where the two triangles have no parallel edges
    needle_pair(t1, t2)          one pair
    aspect(P, T)                 l_max^2 / (2 A) per triangle: 1.15 for an equilateral one, L / w for a needle
"""

import math

import numba as nb
import numpy as np

__all__ = ["NEEDLE_ASPECT", "aspect", "needle_pair", "needle_pairs", "touching_pairs"]

NEEDLE_ASPECT = 10.0  # a triangle is a needle above this aspect ratio
TIE_REL = 1e-9  # the margin on every comparison and ceiling: on uniform meshes many pairs sit exactly on a threshold
RATIO, LEV_IN, LEV_OUT, EXTRA = 0.15, 14, 8, 2
EPS_ADAPT, N_MIN, N_MAX = 1e-12, 3, 10
CUSP_REACH = 1.0
N_TOUCH = 14

_GX = np.zeros((15, 14))
_GW = np.zeros((15, 14))
for _n in range(1, 15):
    _x, _w = np.polynomial.legendre.leggauss(_n)
    _GX[_n, :_n], _GW[_n, :_n] = 0.5 * (_x + 1.0), 0.5 * _w


@nb.njit(cache=True)
def _ceil_tie(v):
    return int(math.ceil(v - TIE_REL))  # noqa: RUF046  (compiled, math.ceil gives a float)


@nb.njit(cache=True)
def _level(width, depth):
    if width <= 0.0:
        return depth
    return max(0, min(depth, EXTRA + _ceil_tie(math.log(width) / math.log(RATIO))))


@nb.njit(cache=True)
def _G(u, rho):
    return u * math.asinh(u / rho) - math.sqrt(u * u + rho * rho)


@nb.njit(cache=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@nb.njit(cache=True)
def _norm3(x, y, z):
    return math.sqrt(x * x + y * y + z * z)


# ---------------------------------------------------------------------------------- the choice of the parallel edges
@nb.njit(cache=True)
def _lmax(t):
    m = 0.0
    for k in range(3):
        e = t[(k + 1) % 3] - t[k]
        m = max(m, _norm3(e[0], e[1], e[2]))
    return m


@nb.njit(cache=True)
def _apex_offset(t, k):
    p, q, o = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
    lam = _dot(o - p, q - p) / _dot(q - p, q - p)
    return min(abs(lam), abs(1.0 - lam))


@nb.njit(cache=True)
def _better(n0, n1, n2, n3, n4, o0, o1, o2, o3, o4):
    if n0 != o0:
        return n0 > o0
    if n1 + TIE_REL < o1:
        return True
    if n1 > o1 + TIE_REL:
        return False
    if n2 > o2 * (1 + TIE_REL):
        return True
    if n2 * (1 + TIE_REL) < o2:
        return False
    if n3 > o3 + TIE_REL:
        return True
    if n3 + TIE_REL < o3:
        return False
    return n4 > o4 + TIE_REL


@nb.njit(cache=True)
def _parallel_edges(t1, t2):
    """(k1, k2, both long): edge k joins the vertices k and k + 1. Keys in order, each with the margin TIE_REL: both
    edges long (at least half the longest edge of their triangle); the smaller largest apex offset (the edge along the
    tape before the quad's diagonal); the larger |e1| |e2|; the larger |e_x|, |e_y| of the first triangle's unit edge.
    (-1, -1, 0) if no pair of edges is parallel."""
    l1, l2 = _lmax(t1), _lmax(t2)
    b1, b2, found = -1, -1, False
    o0 = o1 = o2 = o3 = o4 = 0.0
    for k1 in range(3):
        a = t1[(k1 + 1) % 3] - t1[k1]
        la = _norm3(a[0], a[1], a[2])
        for k2 in range(3):
            b = t2[(k2 + 1) % 3] - t2[k2]
            lb = _norm3(b[0], b[1], b[2])
            cx, cy, cz = a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
            if _norm3(cx, cy, cz) > 1e-9 * la * lb:
                continue
            n0 = 1.0 if (la * (1 + TIE_REL) >= 0.5 * l1 and lb * (1 + TIE_REL) >= 0.5 * l2) else 0.0
            n1 = max(_apex_offset(t1, k1), _apex_offset(t2, k2))
            n2, n3, n4 = la * lb, abs(a[0]) / la, abs(a[1]) / la
            if not found or _better(n0, n1, n2, n3, n4, o0, o1, o2, o3, o4):
                b1, b2, found = k1, k2, True
                o0, o1, o2, o3, o4 = n0, n1, n2, n3, n4
    return b1, b2, o0


# ---------------------------------------------------------------------------------- the extruded parametrisation
@nb.njit(cache=True)
def _slices(t, k, e):
    """Triangle t with its edge k parallel to the unit vector e: slice s runs from xp + s slo to xq + s shi along e at
    the transverse position rp + s h. Returns xp, xq, slo, shi, rp, h, H, xmin, xmax."""
    p, q, o = k, (k + 1) % 3, (k + 2) % 3
    xp, xq, xo = _dot(t[p], e), _dot(t[q], e), _dot(t[o], e)
    if xq < xp:
        p, q, xp, xq = q, p, xq, xp
    rp = t[p] - xp * e
    h = (t[o] - xo * e) - rp
    return xp, xq, xo - xp, xo - xq, rp, h, _norm3(h[0], h[1], h[2]), min(xp, xo), max(xq, xo)


@nb.njit(cache=True)
def _F(s, sp, g, A, B, C):
    """The closed form along e of two slices. g: the scalars of the two triangles (see ``_setup``)."""
    dx, dy, dz = A[0] + s * B[0] - sp * C[0], A[1] + s * B[1] - sp * C[1], A[2] + s * B[2] - sp * C[2]
    rho = max(math.sqrt(dx * dx + dy * dy + dz * dz), g[13])
    xlo, xhi = g[0] + s * g[2], g[1] + s * g[3]
    ylo, yhi = g[5] + sp * g[7], g[6] + sp * g[8]
    return _G(xhi - ylo, rho) + _G(xlo - yhi, rho) - _G(xhi - yhi, rho) - _G(xlo - ylo, rho)


@nb.njit(cache=True)
def _setup(t1, t2, k1, k2):
    """g = [xp, xq, slo, shi, H (first); the same five (second); gap, -, -, floor], A, B, C with rho = |A + s B - s' C|."""
    e = t1[(k1 + 1) % 3] - t1[k1]
    e = e / _norm3(e[0], e[1], e[2])
    xp1, xq1, slo1, shi1, rp1, h1, H1, mn1, mx1 = _slices(t1, k1, e)
    xp2, xq2, slo2, shi2, rp2, h2, H2, mn2, mx2 = _slices(t2, k2, e)
    g = np.empty(14)
    g[0], g[1], g[2], g[3], g[4] = xp1, xq1, slo1, shi1, H1
    g[5], g[6], g[7], g[8], g[9] = xp2, xq2, slo2, shi2, H2
    g[10] = max(mn2 - mx1, mn1 - mx2, 0.0)  # the gap between the two x-extents
    g[11], g[12] = 0.0, 0.0
    g[13] = 1e-14 * max(H1, H2, xq1 - xp1, xq2 - xp2)  # the floor of rho
    return g, rp1 - rp2, h1, h2


@nb.njit(cache=True)
def _graded_panels(lo, hi, lev_lo, lev_hi, pa, pb):
    """Halve [lo, hi]; grade each half geometrically towards its end with that end's level. Fills pa, pb; returns the
    number of panels."""
    n, w = 0, 0.5 * (hi - lo)
    if hi - lo <= 1e-15:
        return 0
    for k in range(lev_lo + 1):
        if k == 0:
            fa, fb = 0.0, RATIO**lev_lo
        else:
            fa, fb = RATIO ** (lev_lo - k + 1), RATIO ** (lev_lo - k)
        pa[n], pb[n] = lo + fa * w, lo + fb * w
        n += 1
    for k in range(lev_hi + 1):
        if k == 0:
            fa, fb = 0.0, RATIO**lev_hi
        else:
            fa, fb = RATIO ** (lev_hi - k + 1), RATIO ** (lev_hi - k)
        pa[n], pb[n] = hi - fb * w, hi - fa * w
        n += 1
    return n


@nb.njit(cache=True)
def _inner_splits(s, g, A, B, C, pos, lev):
    """Split points of s' in [0, 1] (the closest approach and the cusps) with their levels, sorted; returns their number."""
    D0, D1, D2 = A[0] + s * B[0], A[1] + s * B[1], A[2] + s * B[2]
    CC = _dot(C, C)
    gap, floor, H2 = g[10], g[13], g[9]
    ss = min(1.0, max(0.0, (D0 * C[0] + D1 * C[1] + D2 * C[2]) / CC))
    rmin = max(_norm3(D0 - ss * C[0], D1 - ss * C[1], D2 - ss * C[2]), gap)
    wd = np.empty(5)
    n = 0
    pos[0] = ss
    lev[0] = LEV_IN if rmin <= floor else _level(rmin / H2, LEV_IN)
    wd[0] = 0.0 if rmin <= floor else rmin / H2
    n = 1
    xlo, xhi = g[0] + s * g[2], g[1] + s * g[3]
    for xi in (xlo, xhi):
        for jj in range(2):
            x0, sl = g[5 + jj], g[7 + jj]
            if abs(sl) <= 1e-300:
                continue
            sk = (xi - x0) / sl
            skc = min(1.0, max(0.0, sk))
            wk = max(_norm3(D0 - skc * C[0], D1 - skc * C[1], D2 - skc * C[2]), gap) / abs(sl)
            if not (-1e-12 < sk < 1.0 + 1e-12):  # a cusp outside [0, 1] grades the nearer end if it is close enough
                wk = math.hypot(sk - skc, wk)
                if wk * (1 + TIE_REL) >= CUSP_REACH:
                    continue
            pos[n] = skc
            lev[n] = LEV_IN if wk <= 1e-14 else _level(wk, LEV_IN)
            wd[n] = 0.0 if wk <= 1e-14 else wk
            n += 1
    for i in range(1, n):  # insertion sort by position (stable)
        p_, l_, w_ = pos[i], lev[i], wd[i]
        j = i - 1
        while j >= 0 and pos[j] > p_:
            pos[j + 1], lev[j + 1], wd[j + 1] = pos[j], lev[j], wd[j]
            j -= 1
        pos[j + 1], lev[j + 1], wd[j + 1] = p_, l_, w_
    # a split point takes the deepest level of every feature whose width it lies in
    out = np.empty(5, np.int64)
    for i in range(n):
        m = 0
        for q in range(n):
            if abs(pos[q] - pos[i]) <= max(wd[q] * (1 + TIE_REL), 1e-15) and lev[q] > m:
                m = lev[q]
        out[i] = m
    for i in range(n):
        lev[i] = out[i]
    return n


@nb.njit(cache=True)
def _croot(w0, w1, w2, w3, b0, b1, b2, b3):
    """Roots t = p +- i q of |w - t b|^2 = 0 for real 4-vectors w, b."""
    bb = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3
    p = (w0 * b0 + w1 * b1 + w2 * b2 + w3 * b3) / bb
    r0, r1, r2, r3 = w0 - p * b0, w1 - p * b1, w2 - p * b2, w3 - p * b3
    return p, math.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) / math.sqrt(bb)


@nb.njit(cache=True)
def _panel_order(sp, sq, ns, a, b):
    """Gauss points for the panel [a, b] from the Bernstein ellipse through the nearest singularity p + i q."""
    h = 0.5 * (b - a)
    rb = 1e300
    for k in range(ns):
        zr, zi = (sp[k] - 0.5 * (a + b)) / h, sq[k] / h
        sg = math.hypot(zr - 1, zi) + math.hypot(zr + 1, zi)
        rb = min(rb, 0.5 * (sg + math.sqrt(max(sg * sg - 4.0, 0.0))))
    if rb <= 1 + 1e-12:
        return N_MAX
    return max(N_MIN, min(N_MAX, _ceil_tie(0.5 * math.log(1 / EPS_ADAPT) / math.log(rb))))


@nb.njit(cache=True)
def _inner_sings(s, g, A, B, C, sp, sq):
    """Singularities in s' of F(s, .): the roots of u_ij^2 + rho^2 for the four terms and, when the x-extents overlap,
    of rho^2. Returns their number."""
    D0, D1, D2 = A[0] + s * B[0], A[1] + s * B[1], A[2] + s * B[2]
    n = 0
    for xi in (g[0] + s * g[2], g[1] + s * g[3]):
        for jj in range(2):
            sp[n], sq[n] = _croot(xi - g[5 + jj], D0, D1, D2, g[7 + jj], C[0], C[1], C[2])
            n += 1
    if g[10] <= 0.0:
        sp[n], sq[n] = _croot(0.0, D0, D1, D2, 0.0, C[0], C[1], C[2])
        n += 1
    return n


@nb.njit(cache=True)
def _inner(s, g, A, B, C, n_fixed):
    """int_0^1 F(s, s') ds'. n_fixed > 0: that many Gauss points on every panel; 0: per panel from the singularities."""
    pos, lev = np.empty(6), np.empty(6, np.int64)
    n = _inner_splits(s, g, A, B, C, pos, lev)
    pos[n], lev[n] = 1.0, 0
    pa, pb = np.empty(2 * (LEV_IN + 1)), np.empty(2 * (LEV_IN + 1))
    sp, sq = np.empty(5), np.empty(5)
    ns = _inner_sings(s, g, A, B, C, sp, sq) if n_fixed == 0 else 0
    acc, lo, lev_lo = 0.0, 0.0, 0
    for i in range(n + 1):
        hi, lev_hi = pos[i], lev[i]
        m = _graded_panels(lo, hi, lev_lo, lev_hi, pa, pb)
        for k in range(m):
            a, b = pa[k], pb[k]
            if b <= a:  # graded down to nothing (two split points that differ by rounding only): no contribution
                continue
            ng = n_fixed if n_fixed > 0 else _panel_order(sp, sq, ns, a, b)
            for q in range(ng):
                acc += _GW[ng, q] * (b - a) * _F(s, a + (b - a) * _GX[ng, q], g, A, B, C)
        lo, lev_lo = hi, lev_hi
    return acc


@nb.njit(cache=True)
def _outer_splits(g, A, B, C, pos, wid):
    """Interior split points of s in (0, 1): where the closest-approach line reaches s' = 0, 1 and where a cusp line meets
    an end of the partner; wid: the feature width the separated rule uses. Returns their number."""
    CC, AC, BC = _dot(C, C), _dot(A, C), _dot(B, C)
    gap, H1 = g[10], g[4]
    n = 0
    if abs(BC) > 1e-300:
        for tgt in (0.0, 1.0):
            sv = (tgt * CC - AC) / BC
            if 1e-12 < sv < 1 - 1e-12:
                pos[n] = sv
                wid[n] = max(_norm3(A[0] + sv * B[0] - tgt * C[0], A[1] + sv * B[1] - tgt * C[1], A[2] + sv * B[2] - tgt * C[2]), gap) / H1
                n += 1
    for ii in range(2):
        x0, sl = g[ii], g[2 + ii]
        if abs(sl) <= 1e-300:
            continue
        for kk in range(3):
            if kk == 0:
                xt, spr = g[5], 0.0
            elif kk == 1:
                xt, spr = g[6], 0.0
            else:
                xt, spr = g[5] + g[7], 1.0
            sv = (xt - x0) / sl
            if 1e-12 < sv < 1 - 1e-12:
                pos[n] = sv
                wid[n] = max(_norm3(A[0] + sv * B[0] - spr * C[0], A[1] + sv * B[1] - spr * C[1], A[2] + sv * B[2] - spr * C[2]), gap) / max(abs(sl), H1)
                n += 1
    return n


@nb.njit(cache=True)
def _end_level(se, g, A, B, C):
    D0, D1, D2 = A[0] + se * B[0], A[1] + se * B[1], A[2] + se * B[2]
    ss = min(1.0, max(0.0, (D0 * C[0] + D1 * C[1] + D2 * C[2]) / _dot(C, C)))
    rmin = max(_norm3(D0 - ss * C[0], D1 - ss * C[1], D2 - ss * C[2]), g[10])
    if rmin <= g[13]:
        return LEV_OUT
    return max(0, min(LEV_OUT, _ceil_tie(math.log(rmin / max(g[4], g[9])) / math.log(RATIO)) + EXTRA))


@nb.njit(cache=True)
def _sort2(pos, aux, n):
    for i in range(1, n):
        p_, a_ = pos[i], aux[i]
        j = i - 1
        while j >= 0 and pos[j] > p_:
            pos[j + 1], aux[j + 1] = pos[j], aux[j]
            j -= 1
        pos[j + 1], aux[j + 1] = p_, a_


@nb.njit(cache=True)
def _pair_touching(t1, t2, k1, k2):
    """Touching needle pairs: 14 Gauss points on every panel, in both directions."""
    g, A, B, C = _setup(t1, t2, k1, k2)
    pos, wid = np.empty(10), np.empty(10)
    n = _outer_splits(g, A, B, C, pos, wid)
    _sort2(pos, wid, n)
    bo = np.empty(n + 2)
    bo[0] = 0.0
    for i in range(n):
        bo[i + 1] = pos[i]
    bo[n + 1] = 1.0
    pa, pb = np.empty(2 * (LEV_OUT + 1)), np.empty(2 * (LEV_OUT + 1))
    acc = 0.0
    for io in range(n + 1):
        sa, sb = bo[io], bo[io + 1]
        la = LEV_OUT if io > 0 else _end_level(sa, g, A, B, C)
        lb = LEV_OUT if io < n else _end_level(sb, g, A, B, C)
        m = _graded_panels(sa, sb, la, lb, pa, pb)
        for k in range(m):
            a, b = pa[k], pb[k]
            for q in range(N_TOUCH):
                acc += _GW[N_TOUCH, q] * (b - a) * _inner(a + (b - a) * _GX[N_TOUCH, q], g, A, B, C, N_TOUCH)
    return acc * g[4] * g[9]


@nb.njit(cache=True)
def _outer_sings(g, A, B, C, sp, sq):
    """Singularities in s of the inner integral: where those of F reach s' = 0, 1 and where the two roots in s' pinch the
    path. Returns their number (at most 15)."""
    n = 0
    H1 = g[4]
    for ii in range(2):
        x0, sl = g[ii], g[2 + ii]
        for jj in range(2):
            y0, sm = g[5 + jj], g[7 + jj]
            for e in (0.0, 1.0):
                sp[n], sq[n] = _croot(x0 - y0 - e * sm, A[0] - e * C[0], A[1] - e * C[1], A[2] - e * C[2], -sl, -B[0], -B[1], -B[2])
                n += 1
            bb = sm * sm + _dot(C, C)
            v0, v1, v2, v3 = x0 - y0, A[0], A[1], A[2]
            u0, u1, u2, u3 = sl, B[0], B[1], B[2]
            fv = (v0 * sm + v1 * C[0] + v2 * C[1] + v3 * C[2]) / bb
            fu = (u0 * sm + u1 * C[0] + u2 * C[1] + u3 * C[2]) / bb
            v0, v1, v2, v3 = v0 - fv * sm, v1 - fv * C[0], v2 - fv * C[1], v3 - fv * C[2]
            u0, u1, u2, u3 = u0 - fu * sm, u1 - fu * C[0], u2 - fu * C[1], u3 - fu * C[2]
            if u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 > 1e-24 * (sl * sl + H1 * H1):
                sp[n], sq[n] = _croot(v0, v1, v2, v3, -u0, -u1, -u2, -u3)
                n += 1
    if g[10] <= 0.0:
        for e in (0.0, 1.0):
            sp[n], sq[n] = _croot(0.0, A[0] - e * C[0], A[1] - e * C[1], A[2] - e * C[2], 0.0, -B[0], -B[1], -B[2])
            n += 1
        CC = _dot(C, C)
        fa, fb = _dot(A, C) / CC, _dot(B, C) / CC
        v1, v2, v3 = A[0] - fa * C[0], A[1] - fa * C[1], A[2] - fa * C[2]
        u1, u2, u3 = B[0] - fb * C[0], B[1] - fb * C[1], B[2] - fb * C[2]
        if u1 * u1 + u2 * u2 + u3 * u3 > 1e-24 * H1 * H1:
            sp[n], sq[n] = _croot(0.0, v1, v2, v3, 0.0, -u1, -u2, -u3)
            n += 1
    return n


@nb.njit(cache=True)
def _pair_separated(t1, t2, k1, k2):
    """Separated needle pairs: the Gauss order of each panel from the complex singularities of the integrand."""
    g, A, B, C = _setup(t1, t2, k1, k2)
    pos, wid = np.empty(10), np.empty(10)
    n0 = _outer_splits(g, A, B, C, pos, wid)
    bp, bl = np.empty(n0 + 2), np.empty(n0 + 2)
    bp[0], bl[0], bp[1], bl[1] = 0.0, -1.0, 1.0, -1.0
    n = 2
    for i in range(n0):
        if wid[i] * (1 + TIE_REL) < 1.0:
            bp[n] = pos[i]
            bl[n] = LEV_OUT if wid[i] <= g[13] / g[4] else _level(wid[i], LEV_OUT)
            n += 1
    _sort2(bp, bl, n)
    osp, osq = np.empty(16), np.empty(16)
    nos = _outer_sings(g, A, B, C, osp, osq)
    pa, pb = np.empty(2 * (LEV_OUT + 1)), np.empty(2 * (LEV_OUT + 1))
    acc = 0.0
    for io in range(n - 1):
        sa, sb = bp[io], bp[io + 1]
        if sb - sa < 1e-15:
            continue
        if io > 0:
            la = 0
            for q in range(n):
                if bl[q] >= 0 and abs(bp[q] - sa) < 1e-15 and bl[q] > la:
                    la = int(bl[q])
        else:
            la = _end_level(sa, g, A, B, C)
        if io < n - 2:
            lb = 0
            for q in range(n):
                if bl[q] >= 0 and abs(bp[q] - sb) < 1e-15 and bl[q] > lb:
                    lb = int(bl[q])
        else:
            lb = _end_level(sb, g, A, B, C)
        m = _graded_panels(sa, sb, la, lb, pa, pb)
        for k in range(m):
            a, b = pa[k], pb[k]
            if b <= a:
                continue
            ng = _panel_order(osp, osq, nos, a, b)
            for q in range(ng):
                acc += _GW[ng, q] * (b - a) * _inner(a + (b - a) * _GX[ng, q], g, A, B, C, 0)
    return acc * g[4] * g[9]


@nb.njit(cache=True)
def _touching(t1, t2):
    """Do the two triangles share a vertex (a conforming mesh: then also where they share an edge)?"""
    sc = 0.0
    for t in (t1, t2):
        sc = max(sc, _lmax(t))
    for i in range(3):
        for j in range(3):
            d = t1[i] - t2[j]
            if _norm3(d[0], d[1], d[2]) <= 1e-12 * sc:
                return True
    return False


@nb.njit(cache=True)
def _needle_pair(t1, t2):
    k1, k2, _ = _parallel_edges(t1, t2)
    if k1 < 0:
        return np.nan
    if _touching(t1, t2):
        return _pair_touching(t1, t2, k1, k2)
    return _pair_separated(t1, t2, k1, k2)


@nb.njit(parallel=True, cache=True)
def _needle_pairs_coords(V1, V2):
    # nan first: an entry the loop does not reach (numba ends a thread's share of a parallel loop silently when one
    # iteration raises, as a division by zero did on stacked needles until 0.50.1) keeps the general rule's value
    # instead of whatever the memory held.
    out = np.full(len(V1), np.nan)
    for k in nb.prange(len(V1)):
        out[k] = _needle_pair(V1[k], V2[k])
    return out


@nb.njit(parallel=True, cache=True)
def _touching_pairs(P, T, I, J):
    out = np.zeros(len(I), np.bool_)
    for k in nb.prange(len(I)):
        t1 = np.empty((3, 3))
        t2 = np.empty((3, 3))
        for a in range(3):
            for c in range(3):
                t1[a, c] = P[T[I[k], a], c]
                t2[a, c] = P[T[J[k], a], c]
        out[k] = _touching(t1, t2)
    return out


def touching_pairs(P, T, I, J):
    """Whether the triangles I[k] and J[k] of the mesh share a vertex (in space: a node and its periodic image do)."""
    return _touching_pairs(np.ascontiguousarray(P, float), np.ascontiguousarray(T, np.int64), np.ascontiguousarray(I, np.int64), np.ascontiguousarray(J, np.int64))


def needle_pair(t1, t2):
    """int int dS dS' / |r - r'| over the triangles t1, t2 ((3, 3) corner coordinates) by the extruded rule: the
    touching rule if they share a vertex, the separated one otherwise. nan if they have no pair of parallel edges
    (curved tapes, coil ends: use the general rules of ``tri3d``). Not for a triangle with itself
    (``tri3d.self_integral_exact``)."""
    return float(_needle_pair(np.ascontiguousarray(t1, float), np.ascontiguousarray(t2, float)))


_HASH = np.random.default_rng(20261128).integers(1, 2**62, size=15, dtype=np.uint64) * np.uint64(2) + np.uint64(1)  # odd multipliers


def needle_pairs(P, T, I, J, dedup=True):
    """The same for the pairs (I[k], J[k]) of the mesh P (N, 3), T (M, 3), in parallel.
    dedup: pairs that are translates of each other are computed once. On a structured straight every row of
    elements is a translate of the next, so the entries repeat thousands of times: the pairs are grouped by their
    15 relative vertex coordinates (rounded to 2^-30 of the median shortest edge), one of each group is computed,
    and its value is copied only to members whose coordinates agree to max(1e-12 x that edge, 16 eps |x|); the
    others are computed themselves. (As the description of the method says: never copy on the key alone.)"""
    P, T = np.ascontiguousarray(P, float), np.ascontiguousarray(T, np.int64)
    I, J = np.ascontiguousarray(I, np.int64), np.ascontiguousarray(J, np.int64)
    n = len(I)
    coords = lambda k: (np.ascontiguousarray(P[T[I[k]]]), np.ascontiguousarray(P[T[J[k]]]))
    if not dedup or n < 64:
        return _needle_pairs_coords(*coords(slice(None)))
    v = P[T]
    e = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]], axis=1)
    width = float(np.median(np.sqrt(np.min(np.sum(e * e, axis=2), axis=1))[I]))  # the median shortest edge of the pairs' first triangles
    del v, e
    # One number per pair from its 15 rounded relative coordinates (a multiplicative hash, wrapping), and the
    # distinct numbers: sorting the 15-column rows themselves took 27 s of a 42 s set-up on 15 million pairs. Two
    # different pairs with the same number are told apart below, where every copy is compared with what it copies.
    # Both in compiled loops over the pairs, straight from the mesh: as array expressions on the pairs' vertex
    # coordinates they held a kilobyte per pair (the coordinates, their rounded copy, the products, the
    # tolerances), 4 GB on the two million pairs of a range of rows, and were the memory peak of a model whose
    # operator is 0.2 GB.
    h = _pair_keys(P, T, I, J, 1.0 / (2.0**-30 * width), _HASH)
    _, first, inv = np.unique(h, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    del h
    if len(first) > 0.8 * n:  # nothing repeats (a curved mesh): no point in the detour
        return _needle_pairs_coords(*coords(slice(None)))
    out = _needle_pairs_coords(*coords(first))[inv]
    bad = np.nonzero(_not_translates(P, T, I, J, first[inv], width))[0]
    if len(bad):
        out[bad] = _needle_pairs_coords(*coords(bad))
    return out


@nb.njit(parallel=True, cache=True)
def _pair_keys(P, T, I, J, scale, mult):
    """Per pair (I[k], J[k]) the wrapped sum of its 15 relative vertex coordinates (the first triangle's two edges
    from its first vertex, the second triangle's vertices from that vertex), rounded to 1 / scale, times mult."""
    n = len(I)
    h = np.empty(n, np.uint64)
    for k in nb.prange(n):
        t1, t2 = T[I[k]], T[J[k]]
        o = P[t1[0]]
        s = np.uint64(0)
        c = 0
        for a in range(1, 3):
            for d in range(3):
                s += np.uint64(np.int64(np.round((P[t1[a], d] - o[d]) * scale))) * mult[c]
                c += 1
        for a in range(3):
            for d in range(3):
                s += np.uint64(np.int64(np.round((P[t2[a], d] - o[d]) * scale))) * mult[c]
                c += 1
        h[k] = s
    return h


@nb.njit(parallel=True, cache=True)
def _not_translates(P, T, I, J, rep, width):
    """Which pairs are NOT translates of their representative, the pair rep[k]: a relative coordinate differs by
    more than max(1e-12 width, 16 eps |x|)."""
    n = len(I)
    bad = np.zeros(n, np.bool_)
    eps16 = 16.0 * 2.220446049250313e-16
    floor = 1e-12 * width
    for k in nb.prange(n):
        r = rep[k]
        if r == k:
            continue
        t1, t2, u1, u2 = T[I[k]], T[J[k]], T[I[r]], T[J[r]]
        o, q = P[t1[0]], P[u1[0]]
        differs = False
        for a in range(1, 3):
            for d in range(3):
                x = P[t1[a], d] - o[d]
                if abs(x - (P[u1[a], d] - q[d])) > max(floor, eps16 * abs(x)):
                    differs = True
        for a in range(3):
            for d in range(3):
                x = P[t2[a], d] - o[d]
                if abs(x - (P[u2[a], d] - q[d])) > max(floor, eps16 * abs(x)):
                    differs = True
        bad[k] = differs
    return bad


def aspect(P, T):
    """l_max^2 / (2 A) per triangle."""
    v = np.asarray(P, float)[np.asarray(T)]
    e = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]], axis=1)
    return np.max(np.sum(e * e, axis=2), axis=1) / np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)


# ------------------------------------------------------------------------- a far field that knows the needle
def sub_points(P, T, q=10, aspect_min=NEEDLE_ASPECT):
    """Points that stand for the triangles in a far field (``docs/dev/NEEDLE_FAR_FIELD.md``): one, the centroid,
    for an ordinary triangle; for a needle (aspect above aspect_min) q points on its median, from the midpoint of
    its shortest edge to the opposite corner, at the nodes of the Gauss-Jacobi rule with the weight (1 - s): a
    needle carries its area linearly along its length. Returns ptr (M + 1,), Y (n, 3), W (n,) with the weights of
    every triangle summing to 1, and the axis of every triangle (A0, A1 (M, 3): the two ends of the median; the
    centroid twice for an ordinary triangle)."""
    from scipy.special import roots_jacobi

    P, T = np.asarray(P, float), np.asarray(T, np.int64)
    V = P[T]
    e = np.stack([V[:, 1] - V[:, 0], V[:, 2] - V[:, 1], V[:, 0] - V[:, 2]], axis=1)
    l2 = np.sum(e * e, axis=2)
    needle = aspect(P, T) > aspect_min
    k = np.argmin(l2, axis=1)  # the shortest edge runs from vertex k to k + 1; the apex is vertex k + 2
    rows = np.arange(len(T))
    mid = 0.5 * (V[rows, k] + V[rows, (k + 1) % 3])
    apex = V[rows, (k + 2) % 3]
    cen = V.mean(axis=1)
    x, w = roots_jacobi(int(q), 1.0, 0.0)
    s_, w = 0.5 * (x + 1.0), w / w.sum()
    cnt = np.where(needle, int(q), 1)
    ptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    Y, W = np.empty((ptr[-1], 3)), np.empty(ptr[-1])
    plain = np.nonzero(~needle)[0]
    Y[ptr[plain]], W[ptr[plain]] = cen[plain], 1.0
    nd = np.nonzero(needle)[0]
    if len(nd):
        idx = ptr[nd][:, None] + np.arange(int(q))[None, :]
        Y[idx] = mid[nd][:, None, :] + s_[None, :, None] * (apex[nd] - mid[nd])[:, None, :]
        W[idx] = w[None, :]
    A0, A1 = np.where(needle[:, None], mid, cen), np.where(needle[:, None], apex, cen)
    return ptr, Y, W, np.ascontiguousarray(A0), np.ascontiguousarray(A1)


@nb.njit(parallel=True, cache=True)
def _sub_kernel(ptr, Y, W, I, J, Yj):
    out = np.full(len(I), np.nan)
    for k in nb.prange(len(I)):
        i, j = I[k], J[k]
        s = 0.0
        for a in range(ptr[i], ptr[i + 1]):
            for b in range(ptr[j], ptr[j + 1]):
                dx, dy, dz = Y[a, 0] - Yj[b, 0], Y[a, 1] - Yj[b, 1], Y[a, 2] - Yj[b, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 > 0.0:
                    s += W[a] * W[b] / math.sqrt(r2)
                else:
                    s = np.inf
        out[k] = s
    return out


def sub_kernel(ptr, Y, W, I, J, Yj=None):
    """sum_a sum_b W_a W_b / |Y_a - Yj_b| for the pairs (I[k], J[k]): what the far field holds for a pair. Yj: the
    sub-points of the second triangle if it is an image (default: Y)."""
    return _sub_kernel(ptr, np.ascontiguousarray(Y), np.ascontiguousarray(W), np.asarray(I, np.int64), np.asarray(J, np.int64), np.ascontiguousarray(Y if Yj is None else Yj))


@nb.njit(parallel=True, cache=True)
def _segment_distance(P0, P1, Q0, Q1, I, J):
    """Distance between the segments P0[i]-P1[i] and Q0[j]-Q1[j] for the pairs (i, j) = (I[k], J[k]) (either may be a point)."""
    out = np.full(len(I), np.nan)
    for k in nb.prange(len(I)):
        i, j = I[k], J[k]
        ux, uy, uz = P1[i, 0] - P0[i, 0], P1[i, 1] - P0[i, 1], P1[i, 2] - P0[i, 2]
        vx, vy, vz = Q1[j, 0] - Q0[j, 0], Q1[j, 1] - Q0[j, 1], Q1[j, 2] - Q0[j, 2]
        wx, wy, wz = P0[i, 0] - Q0[j, 0], P0[i, 1] - Q0[j, 1], P0[i, 2] - Q0[j, 2]
        a, b, c = ux * ux + uy * uy + uz * uz, ux * vx + uy * vy + uz * vz, vx * vx + vy * vy + vz * vz
        d, e = ux * wx + uy * wy + uz * wz, vx * wx + vy * wy + vz * wz
        den = a * c - b * b
        s = 0.0
        if den > 1e-300 * (a * c + 1e-300):
            s = min(1.0, max(0.0, (b * e - c * d) / den))
        t = 0.0 if c <= 0.0 else min(1.0, max(0.0, (b * s + e) / c))
        s = 0.0 if a <= 0.0 else min(1.0, max(0.0, (b * t - d) / a))
        rx, ry, rz = wx + s * ux - t * vx, wy + s * uy - t * vy, wz + s * uz - t * vz
        out[k] = math.sqrt(rx * rx + ry * ry + rz * rz)
    return out


def segment_distance(P0, P1, Q0, Q1, I=None, J=None):
    """Distance between segments (either may be a point): P0[k]-P1[k] and Q0[k]-Q1[k] pair by pair, or, with index
    arrays I and J, P0[I[k]]-P1[I[k]] and Q0[J[k]]-Q1[J[k]] (no copies of the coordinates: on the millions of
    candidate pairs of a near-field search they were its memory)."""
    P0, P1, Q0, Q1 = (np.ascontiguousarray(a, float) for a in (P0, P1, Q0, Q1))
    if I is None:
        I = J = np.arange(len(P0), dtype=np.int64)
    return _segment_distance(P0, P1, Q0, Q1, np.ascontiguousarray(I, np.int64), np.ascontiguousarray(J, np.int64))
