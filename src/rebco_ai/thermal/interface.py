"""Thermal interfaces between non-matching meshes across a thin layer: insulation between turns, a contact, a
spacer. In a 2D model the two sides are EDGES facing each other (two tapes seen edge-on, the faces of two
cable blocks), and that is what is here.

``edge_edge`` finds the pairs and integrates, exactly, the overlap mass matrices of the P1 functions of both
sides,

    M_aa[i, j] = int phi_i^a phi_j^a,   M_ab[i, j] = int phi_i^a phi_j^b,   M_bb[i, j] = int phi_i^b phi_j^b

(edge b projected onto the line of edge a, the overlap interval, Simpson: the products are quadratic). The rows
of [[M_aa, -M_ab], [-M_ba, M_bb]] sum to zero exactly, since the basis functions of each side sum to one on the
overlap: an interface transmits nothing between equal temperatures and conserves energy on ANY pair of meshes.

``Interface`` turns the pairs into a conductance per unit area h(T) (W/m^2 K), given directly or as a layer
(thickness, law): h = k(T) / t, optionally in series with an extra resistance, with the layer's own heat capacity
lumped half to each side, or with the layer resolved through its thickness (``n_layer``).

The integrals are per unit length of edge; the footprint ``width`` makes them areas: the depth of a Cartesian
model (1 for results per metre), ``axi_width(pairs, p)`` in an axisymmetric one.

Ported from ``striation/heat_iface.py`` of the research code: the interface object and the edge-to-edge pairs.
Its face-to-face and edge-to-face pairs are 3D and come with the 3D solvers.
"""

import numpy as np
from numba import njit
from scipy.spatial import cKDTree


def _pad3(p):
    p = np.asarray(p, float)
    return np.ascontiguousarray(p if p.shape[1] == 3 else np.column_stack([p, np.zeros(len(p))]))


def axi_width(pairs, p, side="mid"):
    """Per-pair footprint 2 pi r of an axisymmetric model with coordinates (z, r): column 1 is the radius.

    r is the radius of the centroid of each overlap, which is exact, not estimated: the row sums of Maa are
    int phi_i over the overlap, and r is linear, so sum_i r_i int phi_i = int r. ``side``: "mid" takes the mean
    of the two sides' centroids, the mid-surface of the layer; "a" side A's alone, as the research code did.
    For a layer between two coaxial cylinders (edges along z) the exact conductance is 2 pi H k / ln(r_b / r_a):
    the mid-surface gives it to (t / r)^2 / 12, side A's radius to t / (2 r), which is 0.25 % for 150 um at
    30 mm. For edges along r (a layer between two pancakes) the two are the same.

    Along the edge the interface is a midpoint rule in the circumference: int phi_i phi_j 2 pi r becomes
    2 pi rbar int phi_i phi_j, first order in (overlap length / r) entry by entry. What matters most survives
    exactly: the row sums are zero for any per-pair weight, so the interface still conserves energy exactly."""
    p = np.asarray(p, float)
    ra = (pairs["Maa"].sum(axis=2) * p[np.asarray(pairs["na"], np.int64), 1]).sum(axis=1) / pairs["length"]
    if side == "a":
        return 2.0 * np.pi * ra
    if side != "mid":
        raise ValueError("side must be 'mid' or 'a'")
    rb = (pairs["Mbb"].sum(axis=2) * p[np.asarray(pairs["nb"], np.int64), 1]).sum(axis=1) / pairs["length"]
    return np.pi * (ra + rb)


@njit(cache=True)
def _ee_kernel(PA, EA, PB, EB, I, J, gap, cosmin):
    npair = len(I)
    Maa = np.zeros((npair, 2, 2))
    Mab = np.zeros((npair, 2, 2))
    Mbb = np.zeros((npair, 2, 2))
    length = np.zeros(npair)
    for p in range(npair):
        a0 = PA[EA[I[p], 0]]
        a1 = PA[EA[I[p], 1]]
        b0 = PB[EB[J[p], 0]]
        b1 = PB[EB[J[p], 1]]
        ta = a1 - a0
        La = np.sqrt(ta @ ta)
        ta = ta / La
        tb = b1 - b0
        Lb = np.sqrt(tb @ tb)
        if abs(ta @ tb) / Lb < cosmin:
            continue
        bm = 0.5 * (b0 + b1) - a0
        dperp = bm - (bm @ ta) * ta
        if np.sqrt(dperp @ dperp) > gap:
            continue
        u0 = ((b0 - a0) @ ta) / La
        u1 = ((b1 - a0) @ ta) / La
        lo = max(0.0, min(u0, u1))
        hi = min(1.0, max(u0, u1))
        if hi - lo < 1e-12:
            continue
        length[p] = La * (hi - lo)
        for q in range(3):
            s = lo + 0.5 * q * (hi - lo)
            w = La * (hi - lo) * (1.0 / 6.0 if q != 1 else 4.0 / 6.0)
            v = (s - u0) / (u1 - u0)
            la = (1.0 - s, s)
            lb = (1.0 - v, v)
            for i in range(2):
                for j in range(2):
                    Maa[p, i, j] += w * la[i] * la[j]
                    Mab[p, i, j] += w * la[i] * lb[j]
                    Mbb[p, i, j] += w * lb[i] * lb[j]
    return Maa, Mab, Mbb, length


def _candidates(ca, ra, cb, rb, gap):
    tree = cKDTree(cb)
    lists = tree.query_ball_point(ca, ra + rb.max() + gap + 1e-12)
    I = np.repeat(np.arange(len(ca)), [len(L) for L in lists]).astype(np.int64)
    J = np.concatenate([np.asarray(L, np.int64) for L in lists]) if len(I) else np.zeros(0, np.int64)
    keep = np.linalg.norm(ca[I] - cb[J], axis=1) <= ra[I] + rb[J] + gap + 1e-12
    return I[keep], J[keep]


def _radius(p, el):
    c = p[el].mean(axis=1)
    return c, np.max(np.linalg.norm(p[el] - c[:, None, :], axis=2), axis=1)


def edge_edge(p, eA, eB, gap, cosmin=0.9):
    """Pairs of edges eA (n, 2) and eB (m, 2) (node indices into p) that face each other: parallel within
    ``cosmin``, the centre of b no further than ``gap`` from the line of a, and overlapping along it.
    Choose ``gap`` between the layer thickness and the distance to the next-nearest edge (in a stack of tapes:
    below the pitch, or a tape pairs with its second neighbour as well).
    Returns the pairs: na, nb (np, 2), Maa, Mab, Mbb (np, 2, 2), length (np,), measure (total overlap length)."""
    p = _pad3(p)
    eA = np.ascontiguousarray(eA, np.int64)
    eB = np.ascontiguousarray(eB, np.int64)
    ca, ra = _radius(p, eA)
    cb, rb = _radius(p, eB)
    I, J = _candidates(ca, ra, cb, rb, gap)
    Maa, Mab, Mbb, ln = _ee_kernel(p, eA, p, eB, I, J, gap, cosmin)
    k = ln > 0
    return dict(na=eA[I[k]], nb=eB[J[k]], Maa=Maa[k], Mab=Mab[k], Mbb=Mbb[k], length=ln[k], measure=ln[k].sum())


class Interface:
    """pairs: from ``edge_edge``. width: footprint of the edge pairs (m), a number or one value per pair
    (``axi_width`` in an axisymmetric model).
    h: W/(m^2 K), a number or a callable of T; or layer=(t, law): h = law.k(T) / t, plus R_extra(T) (m^2 K/W) in
    series. The layer's heat capacity (t x law) is lumped to the nodes unless cap=False.

    n_layer: elements through the layer's thickness (layer= only). 1 is the interface law: one conductance, the
    capacity half to each side. n > 1 adds n - 1 internal temperatures per node of side A, stacked through the
    thickness (a 1D column per node; no conduction along the layer):

        A node --g_1-- I_1 --g-- I_2 ... I_{n-1} ==mortar g_n== B nodes

    with g = k(T_j) / (t/n) per unit area at each sub-layer's own mean temperature, R_extra split half into the
    first and half into the last sub-layer, the first n - 1 sub-layers lumped on A's nodal overlap areas, the
    last one the exact mortar of the n = 1 law with A's nodes replaced by I_{n-1}. Capacity: t/n per internal
    node, t/(2n) at A and at B. In steady state with constant k every n gives the same flux.

    When to resolve: when the layer's own diffusion time t^2 cv / k is not short against the time scale. The
    interface law moves heat across as if the layer had no thermal inertia inside and puts half its capacity on
    the hot side at once: on 150 um of Kapton between copper sheets pulsed for 2 ms at 4 K it left the heated
    side 1.7 K (11 % of its rise) low. The error falls at second order in n; n = 4 was within 0.25 K, n = 8
    within 0.07 K.

    The internal nodes are allocated by ``HeatModel`` and numbered after the model's own (``HeatModel.N_given``).
    """

    def __init__(self, pairs, h=None, layer=None, R_extra=None, width=1.0, cap=True, name="interface", n_layer=1):
        self.name = name
        na, nb = pairs["na"], pairs["nb"]
        if len(na) == 0:
            raise ValueError(f"{name}: no pairs. The edges must face each other within the gap given to edge_edge (at least the layer thickness).")
        self.na, self.nb = np.asarray(na, np.int64), np.asarray(nb, np.int64)
        ka, kb = na.shape[1], nb.shape[1]
        self.ka = ka
        self.np = len(na)
        M = np.zeros((self.np, ka + kb, ka + kb))
        M[:, :ka, :ka] = pairs["Maa"]
        M[:, :ka, ka:] = -pairs["Mab"]
        M[:, ka:, :ka] = -np.transpose(pairs["Mab"], (0, 2, 1))
        M[:, ka:, ka:] = pairs["Mbb"]
        w = np.broadcast_to(np.asarray(width, float), (self.np,))
        self.width = w
        self.M = M * w[:, None, None]
        self.area = pairs["length"] * w  # per pair
        if (h is None) == (layer is None):
            raise ValueError(f"{name}: give either h= or layer=(thickness, law)")
        self.h_, self.layer, self.R_extra = h, layer, R_extra
        self.n_layer = int(n_layer)
        if self.n_layer < 1:
            raise ValueError("n_layer >= 1")
        if self.n_layer > 1 and layer is None:
            raise ValueError(f"{name}: a resolved layer (n_layer > 1) needs layer=(t, law)")
        # nodal overlap areas (lumped): row sums of M_aa and M_bb
        self.a_area = pairs["Maa"].sum(axis=2) * w[:, None]
        self.b_area = pairs["Mbb"].sum(axis=2) * w[:, None]
        self.cap = bool(cap and layer is not None)
        self.n_internal = 0
        self.internal = np.zeros(0, np.int64)
        self._build(None)

    # ------------------------------------------------------------------ topology
    def bind(self, N0, p):
        """Allocate the internal nodes from global index N0; returns their coordinates (n_internal, 3). They
        carry no geometry (the layer is 1D through its thickness); each gets its A node's position."""
        n = self.n_layer
        if n == 1:
            return np.zeros((0, 3))
        uA, inv = np.unique(self.na.ravel(), return_inverse=True)
        aA = np.bincount(inv, weights=self.a_area.ravel(), minlength=len(uA))
        self.uA, self.aA = uA, aA
        I = N0 + np.arange((n - 1) * len(uA), dtype=np.int64).reshape(n - 1, len(uA))
        self.internal_cols = I
        self.internal = I.ravel()
        self.n_internal = self.internal.size
        self._build((inv.reshape(self.na.shape), I))
        return np.tile(p[uA], (n - 1, 1))

    def _build(self, internal):
        """Element groups: (nodes (ng, m), M (ng, m, m), share of t/k, share of R_extra); capacity weights."""
        n = self.n_layer
        t = self.layer[0] if self.layer is not None else 0.0
        if internal is None:
            if n > 1:  # not bound yet: no groups until HeatModel allocates the internal nodes
                self.groups = []
                self.cap_nodes = np.zeros(0, np.int64)
                self.cap_w = np.zeros(0)
                return
            self.groups = [(np.hstack([self.na, self.nb]), self.M, 1.0, 1.0)]
            nodes = np.concatenate([self.na.ravel(), self.nb.ravel()])
            w = np.concatenate([self.a_area.ravel(), self.b_area.ravel()]) * 0.5 * t
        else:
            loc, I = internal
            uA, aA = self.uA, self.aA
            col = np.array([[1.0, -1.0], [-1.0, 1.0]])
            chain = [uA] + [I[j] for j in range(n - 1)]
            self.groups = []
            for j in range(n - 1):
                self.groups.append((np.column_stack([chain[j], chain[j + 1]]), aA[:, None, None] * col, 1.0 / n, 0.5 if j == 0 else 0.0))
            last = I[n - 2][loc]  # A's nodes of each pair, replaced by I_{n-1}
            self.groups.append((np.hstack([last, self.nb]), self.M, 1.0 / n, 0.5))
            nodes = np.concatenate([uA, self.internal, self.nb.ravel()])
            w = np.concatenate([aA * 0.5 * t / n, np.tile(aA, n - 1) * t / n, self.b_area.ravel() * 0.5 * t / n])
        self.cap_nodes, inv = np.unique(nodes, return_inverse=True)
        self.cap_w = np.bincount(inv, weights=w, minlength=len(self.cap_nodes))

    # ------------------------------------------------------------------ conductance
    def _h(self, Tm, tf, rf):
        if self.layer is not None:
            t, law = self.layer
            R = tf * t / np.maximum(law.k(Tm), 1e-30)
            if self.R_extra is not None and rf:
                R = R + rf * self.R_extra(Tm)
            return 1.0 / R
        return self.h_(Tm) if callable(self.h_) else np.full_like(Tm, float(self.h_))

    def h(self, Tm):
        """Conductance per unit area of the whole layer at a uniform temperature Tm."""
        return self._h(np.asarray(Tm, float), 1.0, 1.0)

    def kvals(self, T):
        if not self.groups:
            return np.zeros(0)
        return np.concatenate([(self._h(T[nd].mean(axis=1), tf, rf)[:, None, None] * M).ravel() for nd, M, tf, rf in self.groups])

    def pattern(self):
        """(rows, cols) of kvals."""
        r = [np.repeat(nd, nd.shape[1], axis=1).ravel() for nd, *_ in self.groups]
        c = [np.tile(nd, (1, nd.shape[1])).ravel() for nd, *_ in self.groups]
        return (np.concatenate(r), np.concatenate(c)) if r else (np.zeros(0, np.int64), np.zeros(0, np.int64))

    def dK_terms(self, T):
        """[(nodes, g)] as ``fem.Block.dK_terms``, one per group."""
        out = []
        for nd, M, tf, rf in self.groups:
            Tm = T[nd].mean(axis=1)
            d = 1e-3 * np.maximum(Tm, 1.0)
            dh = (self._h(Tm + d, tf, rf) - self._h(Tm - d, tf, rf)) / (2 * d)
            out.append((nd, dh[:, None] * np.einsum("eab,eb->ea", M, T[nd]) / nd.shape[1]))
        return out

    def heat_flow(self, T):
        """W from side A to side B at the temperatures T (the sum over A's rows of the interface operator)."""
        q = 0.0
        ka = self.ka
        for nd, M, tf, rf in self.groups[-1:]:  # the group that holds side B
            hv = self._h(T[nd].mean(axis=1), tf, rf)
            flux = hv[:, None] * np.einsum("eab,eb->ea", M, T[nd])
            q += float(flux[:, :ka].sum())
        return q

    # ------------------------------------------------------------------ capacity
    def H(self, T):
        return self.cap_w * self.layer[1].h(T[self.cap_nodes])

    def C(self, T):
        return self.cap_w * self.layer[1].cv(T[self.cap_nodes])
