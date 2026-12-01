"""Integrals of the 2D Laplace Green function G(x, y) = -ln|x - y| / (2 pi) over straight segments.

Conventions (per unit mu0; multiply by mu0 for physical units):
  A(p)  = sum_f K_f int_f G(p, y) ds_y          vector potential (z component) of sheet current densities K_f (A/m)
  B     = (dA/dy, -dA/dx)                       so that a line current +I along +z gives B = mu0 I / (2 pi r) e_phi
  P_ef  = int_e int_f G(x, y) ds_y ds_x         Galerkin (element-averaged x length) potential matrix

Segments are given by their end points (x1, y1, x2, y2); all functions broadcast over arrays. The integrals are
closed form (point-segment, parallel and non-parallel segment pairs).

Ported from ``sc2d/kernels.py`` of the research code; reproduces it to round-off and is checked independently
against numerical quadrature (``tests/unit/test_kernels_log2d.py``).
"""
import numba as nb
import numpy as np

TWO_PI = 2.0 * np.pi


def _F(w, v):
    """int ln(w^2 + v^2) dw  (constant-free)"""
    r2 = w * w + v * v
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(r2 > 0, np.log(np.where(r2 > 0, r2, 1.0)), 0.0)
        at = np.where(v != 0, np.arctan(w / np.where(v != 0, v, 1.0)), 0.0)
    return w * lg - 2.0 * w + 2.0 * v * at


def _F2(u, d):
    """second antiderivative of ln(u^2 + d^2) in u (constant-free)"""
    r2 = u * u + d * d
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(r2 > 0, np.log(np.where(r2 > 0, r2, 1.0)), 0.0)
        at = np.where(d != 0, np.arctan(u / np.where(d != 0, d, 1.0)), 0.0)
    return 0.5 * (u * u - d * d) * lg - 1.5 * u * u + 2.0 * d * u * at


def _frame(x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    tx, ty = dx / L, dy / L
    return L, tx, ty, -ty, tx                       # length, tangent, normal = tangent rotated by +90 deg


def seg_potential(px, py, x1, y1, x2, y2):
    """int_seg G(p, y) ds_y (per unit length density), broadcast"""
    L, tx, ty, nx, ny = _frame(x1, y1, x2, y2)
    u = (px - x1) * tx + (py - y1) * ty
    v = (px - x1) * nx + (py - y1) * ny
    return -(_F(u, v) - _F(u - L, v)) / (4.0 * np.pi)


def dl_linear(px, py, x1, y1, x2, y2, nx, ny):
    """int_f dG/dn_y N_k ds_y for the two linear shape functions of edge f (normal n given), at points p.
    Returns (D1, D2) and their gradients w.r.t. p: ((D1x, D1y), (D2x, D2y))."""
    L = np.hypot(x2 - x1, y2 - y1)
    tx, ty = (x2 - x1) / L, (y2 - y1) / L
    u = (px - x1) * tx + (py - y1) * ty
    v = (px - x1) * nx + (py - y1) * ny
    v = np.where(np.abs(v) <= 1e-12 * L, 0.0, v)          # collocation on the edge itself (round-off): PV
    r1 = u * u + v * v
    r2 = (L - u) ** 2 + v * v
    with np.errstate(divide="ignore", invalid="ignore"):
        vv = np.where(v != 0, v, 1.0)
        th = np.where(v != 0, np.arctan((L - u) / vv) + np.arctan(u / vv), 0.0)
        lam = 0.5 * np.log(np.where(r2 > 0, r2, 1.0) / np.where(r1 > 0, r1, 1.0))
        r1s = np.where(r1 > 0, r1, np.inf)
        r2s = np.where(r2 > 0, r2, np.inf)
    c = 1.0 / (2.0 * np.pi)
    I0 = c * th
    I1 = c * (u * th + v * lam) / L
    # derivatives w.r.t. (u, v)
    th_u = -v / r2s + v / r1s
    th_v = -(L - u) / r2s - u / r1s
    lam_u = -(L - u) / r2s - u / r1s
    lam_v = v / r2s - v / r1s
    I0u, I0v = c * th_u, c * th_v
    I1u = c * (th + u * th_u + v * lam_u) / L
    I1v = c * (u * th_v + lam + v * lam_v) / L
    D1 = I0 - I1
    D2 = I1
    D1u, D1v = I0u - I1u, I0v - I1v
    gx = lambda fu, fv: fu * tx + fv * nx
    gy = lambda fu, fv: fu * ty + fv * ny
    return (D1, D2), ((gx(D1u, D1v), gy(D1u, D1v)), (gx(I1u, I1v), gy(I1u, I1v)))


def sl_linear(px, py, x1, y1, x2, y2):
    """int_f G N_k ds_y for the two P1 shape functions of edge f, at points p, plus gradients w.r.t. p.

    The single-layer twin of dl_linear, and written to the same shape: returns (Q1, Q2) and
    ((Q1x, Q1y), (Q2x, Q2y)). Q1 + Q2 is seg_potential by construction, since N_1 + N_2 = 1.

    With u, v the field point in the edge frame and s the arc length from the first node,
        J_0 = int_0^L ln d^2 ds,   J_s = int_0^L s ln d^2 ds,   d^2 = (s - u)^2 + v^2
        Q_1 = -(J_0 - J_s/L)/4pi,   Q_2 = -(J_s/L)/4pi
    and the derivatives reduce to the same two quantities the double layer uses,
        th = arctan((L-u)/v) + arctan(u/v),   lam = ln(r2/r1)/2:
        dJ_0 = (-2 lam, 2 th),   dJ_s = (-2(L - v th) - 2 u lam,  2 v lam + 2 u th).
    Only needed inside the axisymmetric double layer, whose log term carries a P1 density.
    """
    L, tx, ty, nx, ny = _frame(x1, y1, x2, y2)
    u = (px - x1) * tx + (py - y1) * ty
    v = (px - x1) * nx + (py - y1) * ny
    v = np.where(np.abs(v) <= 1e-12 * L, 0.0, v)          # on the edge itself (round-off): principal value
    r1 = u * u + v * v
    r2 = (L - u) ** 2 + v * v
    with np.errstate(divide="ignore", invalid="ignore"):
        vv = np.where(v != 0, v, 1.0)
        th = np.where(v != 0, np.arctan((L - u) / vv) + np.arctan(u / vv), 0.0)
        lg1 = np.where(r1 > 0, np.log(np.where(r1 > 0, r1, 1.0)), 0.0)
        lg2 = np.where(r2 > 0, np.log(np.where(r2 > 0, r2, 1.0)), 0.0)
        lam = 0.5 * (lg2 - lg1)
    J0 = _F(L - u, v) - _F(-u, v)
    Jw = 0.5 * (np.where(r2 > 0, r2 * (lg2 - 1.0), 0.0) - np.where(r1 > 0, r1 * (lg1 - 1.0), 0.0))
    Js = Jw + u * J0
    J0u = -2.0 * lam
    J0v = 2.0 * th
    Jsu = -2.0 * (L - v * th) - 2.0 * u * lam
    Jsv = 2.0 * v * lam + 2.0 * u * th
    c = -1.0 / (4.0 * np.pi)
    Q1 = c * (J0 - Js / L)
    Q2 = c * Js / L
    Q1u = c * (J0u - Jsu / L)
    Q1v = c * (J0v - Jsv / L)
    Q2u = c * Jsu / L
    Q2v = c * Jsv / L
    gx = lambda fu, fv: fu * tx + fv * nx
    gy = lambda fu, fv: fu * ty + fv * ny
    return (Q1, Q2), ((gx(Q1u, Q1v), gy(Q1u, Q1v)), (gx(Q2u, Q2v), gy(Q2u, Q2v)))


def seg_field(px, py, x1, y1, x2, y2):
    """(Bx, By) per unit sheet current density and mu0 = 1 of a segment, at p. On the segment's own line the
    tangential component is the average of both sides (the jump +-1/2 is left out)."""
    L, tx, ty, nx, ny = _frame(x1, y1, x2, y2)
    u = (px - x1) * tx + (py - y1) * ty
    v = (px - x1) * nx + (py - y1) * ny
    v = np.where(np.abs(v) <= 1e-12 * L, 0.0, v)          # on the segment's line (round-off): side average
    r1 = u * u + v * v
    r2 = (u - L) ** 2 + v * v
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where((r1 > 0) & (r2 > 0), np.log(np.where(r1 > 0, r1, 1.0) / np.where(r2 > 0, r2, 1.0)), 0.0)
        vv = np.where(v != 0, v, 1.0)
        th = np.where(v != 0, np.arctan(u / vv) - np.arctan((u - L) / vv), 0.0)
    dPu = -lg / (4.0 * np.pi)                       # dPhi/du
    dPv = -th / TWO_PI                              # dPhi/dv
    gx = dPu * tx + dPv * nx
    gy = dPu * ty + dPv * ny
    return gy, -gx


def seg_seg_parallel(a1, a2, b1, b2, d):
    """int_{a1}^{a2} int_{b1}^{b2} G dx' dx for two parallel segments at normal distance d (coordinates along the
    common direction, b1 < b2 not required)"""
    lo = np.minimum(b1, b2)
    hi = np.maximum(b1, b2)
    I = _F2(a2 - lo, d) + _F2(a1 - hi, d) - _F2(a2 - hi, d) - _F2(a1 - lo, d)
    return -I / (4.0 * np.pi)




def seg_seg(ex1, ey1, ex2, ey2, fx1, fy1, fx2, fy2, par_tol=1e-10):
    """Galerkin P = int_e int_f G for arbitrary segment pairs (broadcast to a common shape)"""
    ex1, ey1, ex2, ey2, fx1, fy1, fx2, fy2 = np.broadcast_arrays(ex1, ey1, ex2, ey2, fx1, fy1, fx2, fy2)
    Le, tx, ty, nx, ny = _frame(ex1, ey1, ex2, ey2)
    _, sx, sy, _, _ = _frame(fx1, fy1, fx2, fy2)
    cross = tx * sy - ty * sx
    par = np.abs(cross) < par_tol
    out = np.empty(ex1.shape)
    if np.any(par):
        # coordinates of f along e's tangent, relative to e's start
        b1 = (fx1 - ex1) * tx + (fy1 - ey1) * ty
        b2 = (fx2 - ex1) * tx + (fy2 - ey1) * ty
        d = (fx1 - ex1) * nx + (fy1 - ey1) * ny
        out[par] = seg_seg_parallel(0.0, Le[par], b1[par], b2[par], d[par])
    npar = ~par
    if np.any(npar):
        out[npar] = _seg_seg_skew(ex1[npar], ey1[npar], ex2[npar], ey2[npar], fx1[npar], fy1[npar], fx2[npar], fy2[npar])
    return out


def _seg_seg_skew(X1, Y1, X2, Y2, F1, G1, F2, G2):
    """closed form of int_e int_f G for non-parallel segments.
    Inner integral (over f): Phi_f(p) = -(F(w1, v) - F(w2, v)) / 4 pi with w_k, v the coordinates of p - f_k in the
    frame of f. Along e, p(s) = e1 + s t_e: w_k = a_k + c s, v = v0 + sig s (sig != 0), and w_k^2 + v^2 =
    (s - s_k)^2 + h_k^2. The arctan term is integrated by parts with V = sig (s - s_c)^2 / 2 (V = 0 where v = 0, so
    the branch jump of arctan(w/v) does not contribute) and d/ds arctan(w_k/v) = kap_k / r_k^2, kap_k = c v0 - sig a_k."""
    Le, tex, tey, nex, ney = _frame(X1, Y1, X2, Y2)
    Lf, tfx, tfy, nfx, nfy = _frame(F1, G1, F2, G2)
    c = tex * tfx + tey * tfy
    sig = tex * nfx + tey * nfy
    u0 = (X1 - F1) * tfx + (Y1 - G1) * tfy
    v0 = (X1 - F1) * nfx + (Y1 - G1) * nfy
    s_c = -v0 / sig
    tot = np.zeros_like(Le)
    for k, (Fx, Fy, Lk) in enumerate(((F1, G1, 0.0), (F2, G2, Lf))):
        a = u0 - Lk
        dx, dy = X1 - Fx, Y1 - Fy
        sk = -(dx * tex + dy * tey)
        hk = np.abs(dx * nex + dy * ney)
        hk = np.maximum(hk, 1e-14 * Le)
        kap = c * v0 - sig * a
        A0 = a + c * sk
        delta = sk - s_c
        def prim(tau, A0=A0, hk=hk, kap=kap, delta=delta):
            r2 = tau * tau + hk * hk
            lg = np.log(r2)
            termA = A0 * (tau * lg - 2 * tau + 2 * hk * np.arctan(tau / hk)) + c * 0.5 * (r2 * lg - r2)
            C2 = 0.5 * sig * (kap * tau + kap * delta * lg + (delta * delta - hk * hk) * (kap / hk) * np.arctan(tau / hk))
            return termA, C2
        tA1, C21 = prim(Le - sk)
        tA0, C20 = prim(-sk)
        termA = tA1 - tA0
        termB = -2.0 * (a * Le + 0.5 * c * Le * Le)
        def Vphi(s, a=a):
            v = v0 + sig * s
            w = a + c * s
            V = 0.5 * sig * (s - s_c) ** 2
            with np.errstate(divide="ignore", invalid="ignore"):
                ph = np.where(v != 0, np.arctan(w / np.where(v != 0, v, 1.0)), 0.0)
            return V * ph
        termC = 2.0 * ((Vphi(Le) - Vphi(0.0)) - (C21 - C20))
        tot += (1.0 if k == 0 else -1.0) * (termA + termB + termC)
    return -tot / (4.0 * np.pi)


class Images:
    """The images that complete a symmetric cross-section: a list of terms (sx, sy, sign) or (sx, sy, sign, angle).
    The source at (x, y) has an image at Rot(angle) (sx x, sy y) carrying sign x its current. Default: none.

    Mirrors (angle 0): ``quarter_odd``, ``half_odd_x``, ``half_even_x``. Rotations: ``sector(n)``, one sector of
    2 pi / n of a cross-section that repeats under the rotation, with the same current (periodic) or the opposite
    one (antiperiodic) from sector to sector: a quadrupole is ``sector(4)``, a sextupole ``sector(6)``, and a
    mirror plane inside the sector halves it again.
    ``maps``: (a, b, c, d, sign) per term, the image of (x, y) being (a x + b y, c x + d y). ``terms`` holds the
    (sx, sy, sign) of the mirror terms; code that reasons about mirror planes iterates over the object and is
    refused (NotImplementedError) when there is a rotation among the terms."""

    def __init__(self, terms=((1, 1, 1.0),)):
        self.terms, self.maps = [], []
        for t in terms:
            sx, sy, sg = float(t[0]), float(t[1]), float(t[2])
            ang = float(t[3]) if len(t) > 3 else 0.0
            ca, sa = (1.0, 0.0) if ang == 0.0 else (float(np.cos(ang)), float(np.sin(ang)))
            self.maps.append((ca * sx, -sa * sy, sa * sx, ca * sy, sg))
            self.terms.append((sx, sy, sg) if ang == 0.0 else None)
        self.mirrors_only = all(t is not None for t in self.terms)

    @classmethod
    def quarter_odd(cls):
        """A odd in x and in y (current reverses under both mirrors): a common coil, the HTS14 quarter"""
        return cls(((1, 1, 1.0), (-1, 1, -1.0), (1, -1, -1.0), (-1, -1, 1.0)))

    @classmethod
    def half_odd_x(cls):
        """A odd in x: a single-aperture dipole (current reverses under x -> -x)"""
        return cls(((1, 1, 1.0), (-1, 1, -1.0)))

    @classmethod
    def half_even_x(cls):
        """A even in x: the current keeps its sign under x -> -x, so dA/dx = 0 on the plane and the plane is
        NOT a Dirichlet boundary. This is the symmetry of a solenoid about its midplane -- in the axisymmetric
        metric, where x is read as the machine axis z, it is the only mirror that exists (see kernels_axi)."""
        return cls(((1, 1, 1.0), (-1, 1, 1.0)))

    @classmethod
    def sector(cls, n, antiperiodic=True, mirror=None):
        """One sector of 2 pi / n about the origin: the conductors of the model and their n - 1 copies turned by
        2 pi k / n, carrying (-1)^k times the current (antiperiodic: n even; a 2m-pole magnet has n = 2m: a
        quadrupole 4, a sextupole 6) or the same current (antiperiodic=False).
        mirror: None, or the sign of the current under y -> -y (+1 or -1) if the sector is itself symmetric about
        the x axis: the model is then HALF a sector, the part with y > 0, and there are 2 n images.
        Only the field harmonics of order n / 2, 3 n / 2, 5 n / 2, ... survive an antiperiodic sector (n, 2 n, ...
        a periodic one), whatever the conductor does."""
        n = int(n)
        if n < 2 or (antiperiodic and n % 2):
            raise ValueError("sector(n): n >= 2, and even for an antiperiodic sector")
        terms = []
        for k in range(n):
            sg = (-1.0) ** k if antiperiodic else 1.0
            ang = 2.0 * np.pi * k / n
            terms.append((1.0, 1.0, sg, ang))
            if mirror is not None:
                terms.append((1.0, -1.0, sg * float(mirror), ang))
        return cls(terms)

    def images_of(self, F):
        """Per term the end points (x1, y1, x2, y2) of the images of the segments F (N, 4), and the sign."""
        for a, b, c, d, sg in self.maps:
            yield a * F[:, 0] + b * F[:, 1], c * F[:, 0] + d * F[:, 1], a * F[:, 2] + b * F[:, 3], c * F[:, 2] + d * F[:, 3], sg

    def __len__(self):
        return len(self.maps)

    def __iter__(self):
        if not self.mirrors_only:
            raise NotImplementedError("this part of the code knows mirror images only; the model has a sector symmetry (rotated images)")
        return iter(self.terms)


NO_IMAGES = Images()


def potential_matrix(E, F=None, images=None, chunk=2000000):
    """P[e, f] = sum_images sign int_e int_{img f} G ; E, F: (N, 4) arrays of segment end points"""
    F = E if F is None else F
    images = NO_IMAGES if images is None else images
    P = np.zeros((len(E), len(F)))
    rows = max(1, chunk // max(1, len(F)))
    for f1x, f1y, f2x, f2y, sg in images.images_of(F):
        for i0 in range(0, len(E), rows):
            e = E[i0:i0 + rows]
            P[i0:i0 + rows] += sg * seg_seg(e[:, 0, None], e[:, 1, None], e[:, 2, None], e[:, 3, None],
                                            f1x[None], f1y[None], f2x[None], f2y[None])
    return P


def field_matrix(px, py, F, images=None, chunk=2000000):
    """Bx, By [i, f] at points p_i per unit current density in segment f (mu0 = 1), with images"""
    images = NO_IMAGES if images is None else images
    px = np.asarray(px, float)
    py = np.asarray(py, float)
    Bx = np.zeros((len(px), len(F)))
    By = np.zeros((len(px), len(F)))
    rows = max(1, chunk // max(1, len(F)))
    for f1x, f1y, f2x, f2y, sg in images.images_of(F):
        for i0 in range(0, len(px), rows):
            bx, by = seg_field(px[i0:i0 + rows, None], py[i0:i0 + rows, None], f1x[None], f1y[None], f2x[None], f2y[None])
            Bx[i0:i0 + rows] += sg * bx
            By[i0:i0 + rows] += sg * by
    return Bx, By


def potential_points(px, py, F, images=None, chunk=2000000):
    """A [i, f] at points per unit current density in segment f (mu0 = 1), with images"""
    images = NO_IMAGES if images is None else images
    px = np.asarray(px, float)
    py = np.asarray(py, float)
    A = np.zeros((len(px), len(F)))
    rows = max(1, chunk // max(1, len(F)))
    for f1x, f1y, f2x, f2y, sg in images.images_of(F):
        for i0 in range(0, len(px), rows):
            A[i0:i0 + rows] += sg * seg_potential(px[i0:i0 + rows, None], py[i0:i0 + rows, None],
                                                  f1x[None], f1y[None], f2x[None], f2y[None])
    return A


# ------------------------------------------------------------------------------------------------ compiled, one pair
@nb.njit(cache=True, nogil=True)
def _f2_scalar(u, d):
    r2 = u * u + d * d
    lg = np.log(r2) if r2 > 0.0 else 0.0
    at = np.arctan(u / d) if d != 0.0 else 0.0
    return 0.5 * (u * u - d * d) * lg - 1.5 * u * u + 2.0 * d * u * at


@nb.njit(cache=True, nogil=True)
def seg_seg_pair(ex1, ey1, ex2, ey2, fx1, fy1, fx2, fy2, par_tol=1e-10):
    """``seg_seg`` for ONE pair of segments, compiled: the same closed forms, term by term (equal to rounding,
    ``tests/unit/test_kernels_log2d.py``). For code that asks for entries one row at a time inside a compiled loop
    (``linalg.hodlr``), where the array version's set-up per call is most of its cost."""
    dx, dy = ex2 - ex1, ey2 - ey1
    Le = np.hypot(dx, dy)
    tex, tey = dx / Le, dy / Le
    nex, ney = -tey, tex
    dx, dy = fx2 - fx1, fy2 - fy1
    Lf = np.hypot(dx, dy)
    tfx, tfy = dx / Lf, dy / Lf
    nfx, nfy = -tfy, tfx
    if abs(tex * tfy - tey * tfx) < par_tol:
        b1 = (fx1 - ex1) * tex + (fy1 - ey1) * tey
        b2 = (fx2 - ex1) * tex + (fy2 - ey1) * tey
        d = (fx1 - ex1) * nex + (fy1 - ey1) * ney
        lo, hi = min(b1, b2), max(b1, b2)
        return -(_f2_scalar(Le - lo, d) + _f2_scalar(-hi, d) - _f2_scalar(Le - hi, d) - _f2_scalar(-lo, d)) / (4.0 * np.pi)
    c = tex * tfx + tey * tfy
    sig = tex * nfx + tey * nfy
    u0 = (ex1 - fx1) * tfx + (ey1 - fy1) * tfy
    v0 = (ex1 - fx1) * nfx + (ey1 - fy1) * nfy
    s_c = -v0 / sig
    tot = 0.0
    for k in range(2):
        Fx, Fy, Lk = (fx1, fy1, 0.0) if k == 0 else (fx2, fy2, Lf)
        a = u0 - Lk
        dx, dy = ex1 - Fx, ey1 - Fy
        sk = -(dx * tex + dy * tey)
        hk = max(abs(dx * nex + dy * ney), 1e-14 * Le)
        kap = c * v0 - sig * a
        A0 = a + c * sk
        delta = sk - s_c
        tA = 0.0
        C2 = 0.0
        for end in range(2):
            tau = (Le - sk) if end == 0 else -sk
            sgn = 1.0 if end == 0 else -1.0
            r2 = tau * tau + hk * hk
            lg = np.log(r2)
            at = np.arctan(tau / hk)
            tA += sgn * (A0 * (tau * lg - 2.0 * tau + 2.0 * hk * at) + c * 0.5 * (r2 * lg - r2))
            C2 += sgn * 0.5 * sig * (kap * tau + kap * delta * lg + (delta * delta - hk * hk) * (kap / hk) * at)
        termB = -2.0 * (a * Le + 0.5 * c * Le * Le)
        vphi = 0.0
        for end in range(2):
            s_ = Le if end == 0 else 0.0
            v = v0 + sig * s_
            w = a + c * s_
            ph = np.arctan(w / v) if v != 0.0 else 0.0
            vphi += (1.0 if end == 0 else -1.0) * 0.5 * sig * (s_ - s_c) ** 2 * ph
        tot += (1.0 if k == 0 else -1.0) * (tA + termB + 2.0 * (vphi - C2))
    return -tot / (4.0 * np.pi)
