"""The field of a ``Model2D`` and all its spatial derivatives at points, exact.

Cartesian metric (this module's own evaluation). In the air B_y + i B_x is an analytic function F of
z = x + i y, and that of a straight segment a -> b with a constant density is a closed form,

    F(z) = (c / (2 pi tau)) ln((z - a) / (z - b)),        tau = (b - a) / |b - a|,
    F^(n)(z) = (c / (2 pi tau)) (-1)^(n-1) (n - 1)! [ (z - a)^-n - (z - b)^-n ],

c = mu0 K for a sheet element. Nothing is integrated numerically and there is no tolerance: every derivative is
good to round-off at any distance off the segment. Because F is analytic, d/dx = d/dz and d/dy = i d/dz: the
Taylor coefficients c_n = F^(n) / n! about a point are ALL the derivatives of the field there, two real numbers
per order, and they are its multipoles about that point (B_n + i A_n = c_(n-1) R^(n-1) in the convention of
``Model2D.harmonics``).

The iron's reaction has the same form. Its potential is A_r = sum_f [q_f S_f - sum_k A_k D_fk] with the single
layer S and the double layer D of the edge's two linear shape functions; with W_f = -(1 / 2 pi) int_f ln(z - zeta) ds
(Re W_f = S_f), an edge whose normal is n = sigma i tau gives, for a density phi linear along it,

    field of the single layer:   (1 / (2 pi tau)) ln((z - a) / (z - b))
    field of the double layer:   (i sigma / 2 pi) [ phi_b / (z - b) - phi_a / (z - a) - (phi' / tau) ln((z - a) / (z - b)) ]

so in A_r = q S - A D an edge is a segment with the complex density q + i sigma A' and two point terms at its
ends, -i sigma A_b / (z - b) and +i sigma A_a / (z - a) (over 2 pi), which cancel
between neighbours where A is continuous (they are kept, edge by edge: nothing is assumed about the curve).

Images are the model's (``kernels.log2d.Images``: mirrors and the rotations of a sector), as copies of the
segments with the sign of the current.

Points on or too near a source: as in 3D (``em3d.derivatives``). The density is constant per element, so it
jumps at every node, and the n-th derivative near a node is that of a line current, (jump) (n - 1)! / d^n: an
order k is given from ``guard[k]`` element lengths away from every element (default k), NaN closer, with a mask
and the distances. Round-off is the only error of what is given, and it grows with the cancellation
(``cancellation()``, ``error_bound``).

Axisymmetric metric: the sheets are conical bands about the axis, which are sources of the 3D evaluation
(``em3d.derivatives.Sources.add_bands``); ``field_derivatives`` hands them over and returns the 3D result at
the points (r, 0, z), where d/dx is d/dr and the components (0, 2) are (B_r, B_z).
"""

import warnings

import numba as nb
import numpy as np

MU0 = 4e-7 * np.pi
ON_SOURCE = 1e-9
__all__ = ["FieldDerivatives2D", "cartesian_sources", "field_derivatives", "segments_field"]


@nb.njit(parallel=True, cache=True)
def _segments(Z, A, B, C, G, ZN, CN, order, coef, sabs, dmin, ratio):
    """coef[i, n] = the Taylor coefficient F^(n) / n! about Z[i] of
    F = sum_e C_e ln((z - A_e) / (z - B_e)) + sum_k CN_k / (z - ZN_k)   (C already holds 1 / (2 pi tau)).
    sabs[i, n]: the same sum with every term in absolute value. dmin, ratio: distance to the nearest segment and
    the least distance in segment lengths over the segments with G[e] > 0 (0: on a segment)."""
    for i in nb.prange(len(Z)):
        z = Z[i]
        acc = np.zeros(order + 1, np.complex128)
        sa = np.zeros(order + 1)
        dm = np.inf
        rt = np.inf
        for e in range(len(A)):
            a, b = A[e], B[e]
            L = abs(b - a)
            # distance of z from the segment
            t = ((z - a) * np.conj(b - a)).real / (L * L)
            t = min(1.0, max(0.0, t))
            d = abs(z - a - t * (b - a))
            dm = min(dm, d)
            if d <= ON_SOURCE * L:
                rt = 0.0
                continue
            if G[e] > 0.0:
                rt = min(rt, d / L)
            c = C[e]
            if c == 0.0:
                continue
            wa, wb = 1.0 / (z - a), 1.0 / (z - b)
            u = (b - a) * wb  # (z - a) / (z - b) = 1 + u
            if abs(u) < 1e-3:  # far away: the logarithm of a number next to 1, by its series
                lg = u * (1.0 - u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * (0.2 - u / 6.0)))))
            else:
                lg = np.log(1.0 + u)
            acc[0] += c * lg
            ca = abs(c)
            sa[0] += ca * abs(lg)
            pa, pb = wa, wb
            sg = 1.0
            for n in range(1, order + 1):
                acc[n] += c * (sg / n) * (pa - pb)
                sa[n] += ca * (abs(pa) + abs(pb)) / n
                pa *= wa
                pb *= wb
                sg = -sg
        for k in range(len(ZN)):
            c = CN[k]
            if c == 0.0:
                continue
            w = 1.0 / (z - ZN[k])
            p = w
            sg = 1.0
            ca = abs(c)
            for n in range(order + 1):
                acc[n] += c * sg * p
                sa[n] += ca * abs(p)
                p *= w
                sg = -sg
        coef[i] = acc
        sabs[i] = sa
        dmin[i] = dm
        ratio[i] = rt


def segments_field(Z, A, B, C, order, ZN=None, CN=None, guard=True):
    """The Taylor coefficients (n, order + 1) about the points Z (complex) of
    F(z) = sum_e (C_e / (2 pi tau_e)) ln((z - A_e) / (z - B_e)) + sum_k CN_k / (2 pi (z - ZN_k)),
    with the sums in absolute value, the distance to the nearest segment and that distance in segment lengths
    (over the segments with ``guard``: one flag, or one per segment; False for a segment that is a whole conductor)."""
    Z = np.ascontiguousarray(np.asarray(Z, complex).ravel())
    A, B = np.ascontiguousarray(A, complex), np.ascontiguousarray(B, complex)
    tau = (B - A) / np.abs(B - A)
    Ce = np.ascontiguousarray(np.asarray(C, complex) / (2.0 * np.pi * tau))
    ZN = np.zeros(0, complex) if ZN is None else np.ascontiguousarray(ZN, complex)
    CNk = np.zeros(0, complex) if CN is None else np.ascontiguousarray(np.asarray(CN, complex) / (2.0 * np.pi))
    n = len(Z)
    coef, sabs = np.zeros((n, order + 1), complex), np.zeros((n, order + 1))
    dmin, ratio = np.full(n, np.inf), np.full(n, np.inf)
    G = np.ascontiguousarray(np.broadcast_to(np.asarray(guard, bool), (len(A),)).astype(float))
    _segments(Z, A, B, Ce, G, ZN, CNk, order, coef, sabs, dmin, ratio)
    return coef, sabs, dmin, ratio


def cartesian_sources(model, x, iron_state=None):
    """(A, B, C, ZN, CN, G) for ``segments_field``: the sheet elements of a Cartesian ``Model2D`` in the state x with
    the model's images, and the iron's boundary edges for ``iron_state`` with the iron's images. G: the guard flag
    per segment, False for a sheet of one element (a whole conductor with a uniform current: its ends are its
    edges, not a mesh's nodes; DECISIONS D41)."""
    K = model.Dx @ x
    alone = np.bincount(model.esheet, minlength=int(model.esheet.max()) + 1)[model.esheet] == 1
    A, B, C, ZN, CN, G = [], [], [], [], [], []
    for x1, y1, x2, y2, sg in model.images.images_of(model.E):
        A.append(x1 + 1j * y1)
        B.append(x2 + 1j * y2)
        C.append(MU0 * sg * K)
        G.append(~alone)
    if iron_state is not None:
        fe = model.iron
        m = fe.mesh
        e1, e2 = m.iface[:, 0], m.iface[:, 1]
        Ag = np.asarray(iron_state["A"])[fe.gnodes]
        a1, a2, q = Ag[fe.gidx[e1]], Ag[fe.gidx[e2]], np.asarray(iron_state["q"])
        for Mi, sg in fe._maps:
            f1, f2, nn = m.p[e1] @ Mi.T, m.p[e2] @ Mi.T, m.n @ Mi.T
            za, zb = f1[:, 0] + 1j * f1[:, 1], f2[:, 0] + 1j * f2[:, 1]
            L = np.abs(zb - za)
            tau = (zb - za) / L
            sigma = np.sign(((nn[:, 0] + 1j * nn[:, 1]) / (1j * tau)).real)  # n = sigma i tau
            # A_r = q S - A D:  density q + i sigma A' on the edge, and -i sigma (A_b / (z - b) - A_a / (z - a))
            A.append(za)
            B.append(zb)
            C.append(sg * (q + 1j * sigma * (a2 - a1) / L))
            G.append(np.ones(len(za), bool))
            ZN += [zb, za]
            CN += [-1j * sg * sigma * a2, 1j * sg * sigma * a1]
    cat = lambda v: np.concatenate(v) if v else np.zeros(0, complex)
    return cat(A), cat(B), cat(C), cat(ZN), cat(CN), (np.concatenate(G) if G else np.zeros(0, bool))


class FieldDerivatives2D:
    """B and its derivatives at points of a Cartesian cross-section.

    z (n,) complex       the points, x + i y
    coef (n, order + 1)  the Taylor coefficients of B_y + i B_x about each point:
                         (B_y + i B_x)(z + dz) = sum_k coef[:, k] dz^k
    valid (n, order + 1) False where an order is refused (NaN): too near an element, or on one
    dmin, near (n,)      distance to the nearest element, in metres and in units of its length
    sum_abs (n, order + 1)   the sum of the elements' contributions in absolute value
    error_bound (n, order + 1)   round-off, relative to the coefficient: 4e-16 times the cancellation
    info                 what was computed, with the numbers of refused points per order
    """

    def __init__(self, z, order, coef, valid, dmin, near, sum_abs, info):
        self.z, self.order, self.coef, self.valid, self.dmin, self.near, self.sum_abs, self.info = z, order, coef, valid, dmin, near, sum_abs, info

    @property
    def B(self):
        """(Bx, By), (n, 2) in tesla."""
        return np.column_stack([self.coef[:, 0].imag, self.coef[:, 0].real])

    def derivative(self, i, j=0):
        """d^(i+j) (Bx, By) / dx^i dy^j, (n, 2): d/dx = d/dz and d/dy = i d/dz of the analytic B_y + i B_x."""
        k = i + j
        if k > self.order:
            raise ValueError(f"order {k} was not computed (order = {self.order})")
        f = float(np.prod(np.arange(1, k + 1))) * (1j) ** j * self.coef[:, k]
        return np.column_stack([f.imag, f.real])

    def gradient(self):
        """dB_a / dx_j, (n, 2, 2), a and j over (x, y)."""
        return np.stack([self.derivative(1, 0), self.derivative(0, 1)], axis=2)

    def multipoles(self, R_ref):
        """B_n + i A_n (T) at the reference radius about each point, n = 1 ... order + 1, (n, order + 1):
        B_y + i B_x = sum_n (B_n + i A_n) (dz / R_ref)^(n-1), the convention of ``Model2D.harmonics``."""
        return self.coef * float(R_ref) ** np.arange(self.order + 1)[None, :]

    def taylor(self, dz):
        """(Bx, By) at z + dz from the expansion (dz complex, one per point or one for all)."""
        dz = np.broadcast_to(np.asarray(dz, complex), self.z.shape)
        f = sum(self.coef[:, k] * dz**k for k in range(self.order + 1))
        return np.column_stack([f.imag, f.real])

    def cancellation(self):
        """(n, order + 1): the sum of the contributions in absolute value over the coefficient."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.sum_abs / np.abs(self.coef)

    @property
    def error_bound(self):
        return 4e-16 * self.cancellation()

    def refusal_text(self):
        r = self.info["refused"]
        if not any(r):
            return "no point was refused"
        parts = ", ".join(f"order {k}: {c}" for k, c in enumerate(r) if c)
        return (f"field derivatives: of {len(self.z)} points, refused (NaN) because too near a source element for the order ({parts}); "
                f"{self.info['on_a_source']} on an element. Nearest element of any kind: {np.min(self.dmin):.3g} m. Least distance in its own lengths "
                f"among the GUARDED elements, which set the refusal and need not be the nearest: {np.min(self.near):.3g} lengths; "
                f"an order k needs {self.info['guard'][1] if self.order else 0:g} k lengths by default (guard=).")  # fmt: skip

    def report(self, rep, title="Field and its derivatives at points"):
        rep.add_solver_settings({title: dict(self.info, least_distance_m=float(np.min(self.dmin)), least_distance_in_element_lengths=float(np.min(self.near)))})
        if self.info["refused"][-1]:
            rep.note("WARNING. " + self.refusal_text())


def field_derivatives(model, x, px, py, order=8, t=None, iron_state=None, guard=None, **kw):
    """B and all its derivatives to ``order`` at the points (px, py) of a ``Model2D`` in the state x.

    Cartesian: a ``FieldDerivatives2D``, exact (module text). Axisymmetric: the points are (z, r); the result is
    the 3D ``em3d.derivatives.FieldDerivatives`` at (r, 0, z), by the 3D evaluation of the bands (``kw``: tol,
    relative_to, method of ``em3d.derivatives.field_derivatives``).
    t: the time, for the uniform applied field ``Bext`` (order 0 only); an applied potential ``aext`` has no
    derivatives here and is an error. iron_state: the iron's state for x (``model.iron_state(x, t)``); computed
    if the model has iron and none is given. guard: the least distance in element lengths per order (default k),
    one number g for g k, or 0 for none."""
    px, py = np.broadcast_arrays(np.atleast_1d(np.asarray(px, float)), np.atleast_1d(np.asarray(py, float)))
    if model.aext is not None and t is not None:
        raise NotImplementedError("an applied potential (aext) has no derivatives here: evaluate its field separately")
    if model.iron is not None and iron_state is None:
        iron_state = model._iron_for_post(x, t, None)
    if model.metric.axisym:
        from ..em3d.derivatives import axisymmetric_sources
        from ..em3d.derivatives import field_derivatives as fd3

        src = axisymmetric_sources(model, x, iron_state)
        if t is not None and model.Bext is not None:
            src.add_uniform([0.0, 0.0, model.Bext(t)[0]])
        return fd3(src, np.column_stack([py.ravel(), np.zeros(py.size), px.ravel()]), order=order, guard=guard, **kw)
    if kw:
        raise TypeError(f"unknown arguments for the Cartesian metric: {sorted(kw)}")
    from ..em3d.derivatives import default_guard

    g = default_guard(order) if guard is None else (float(guard) * np.arange(order + 1) if np.ndim(guard) == 0 else np.asarray(guard, float))
    if len(g) != order + 1:
        raise ValueError(f"guard needs {order + 1} values, one per order")
    g = np.maximum.accumulate(g)
    z = px.ravel() + 1j * py.ravel()
    A, B, C, ZN, CN, G = cartesian_sources(model, x, iron_state)
    coef, sabs, dmin, ratio = segments_field(z, A, B, C, order, ZN, CN, guard=G)
    if t is not None and model.Bext is not None:
        bx, by = model.Bext(t)
        coef[:, 0] += by + 1j * bx
    valid = (ratio[:, None] >= g[None, :]) & (ratio[:, None] > 0.0)
    coef[~valid] = np.nan
    info = dict(metric="cart", order=order, points=len(z), elements=int(model.Ne), images=len(model.images), iron_edges=int(model.iron.Nb) if model.iron is not None else 0,
                guard=g.tolist(), refused=[int((~valid[:, k]).sum()) for k in range(order + 1)], on_a_source=int((ratio <= 0.0).sum()))  # fmt: skip
    res = FieldDerivatives2D(z, order, coef, valid, dmin, ratio, sabs, info)
    if info["refused"][-1]:
        warnings.warn(res.refusal_text(), stacklevel=2)
    return res


def field_derivatives_3d(model, x, X, order=8, t=None, iron_state=None, origin=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), **kw):
    """B and all its derivatives to ``order`` of an AXISYMMETRIC ``Model2D`` at points X (n, 3) anywhere in space,
    components and derivative axes in the frame X is given in: the model's axis is ``axis`` through ``origin`` in
    that frame (default: z through the origin), its first coordinate runs along the axis. A 3D
    ``em3d.derivatives.FieldDerivatives`` (for another frame: its ``rotated``). The sheets and the iron's
    reaction are bands about the axis (``em3d.derivatives.axisymmetric_sources``), evaluated at the points
    themselves, so nothing is turned afterwards and a point on the axis is an ordinary point. t, iron_state,
    guard and ``kw`` as in ``field_derivatives``; the uniform ``Bext`` (along the axis) enters order 0 when t is
    given."""
    if not model.metric.axisym:
        raise ValueError("field_derivatives_3d is for the axisymmetric metric: a Cartesian cross-section has no third direction")
    if model.aext is not None and t is not None:
        raise NotImplementedError("an applied potential (aext) has no derivatives here: evaluate its field separately")
    if model.iron is not None and iron_state is None:
        iron_state = model._iron_for_post(x, t, None)
    from ..em3d.derivatives import axisymmetric_sources
    from ..em3d.derivatives import field_derivatives as fd3
    from ..kernels import local3d

    src = axisymmetric_sources(model, x, iron_state, origin=origin, axis=axis)
    if t is not None and model.Bext is not None:
        src.add_uniform(model.Bext(t)[0] * local3d.axis_frame(axis)[2])
    return fd3(src, np.asarray(X, float).reshape(-1, 3), order=order, **kw)
