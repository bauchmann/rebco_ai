"""Heat in a network of nodes: each node a temperature and a heat capacity, each link a conductance.

For conductors that are well described by one temperature each (a cable, a strand, a heater strip) with thin layers
between them. A layer is not lumped into its neighbours: ``Builder.layer`` puts nodes through its thickness, so that the
time a heat pulse needs to cross it, and the heat the layer itself takes up, are in the model.

    d H_i / dt = sum_j G_ij(T) (T_j - T_i) + P_i,        H_i(T) = integral of C_i dT,

per metre along the conductors: C in J/(K m), G in W/(K m), P in W/m. The step is implicit in the ENTHALPY (backward
Euler or the variable-step BDF2 of ``circuits.bdf``), with the enthalpy rise of a node integrated through its
temperature rise, never C(T) dT with a lagged C: the heat capacities of metals rise as T^3 at low temperature, and a
lagged value does not conserve energy (the trap in the parent repository's CLAUDE.md).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..circuits import bdf

__all__ = ["Builder", "ThermalNetwork", "current_sharing"]

_GX, _GW = np.polynomial.legendre.leggauss(6)


class Builder:
    """Collects nodes, links and layers, then ``build()``.

    A node's heat capacity is a sum over materials of (volumetric heat capacity) x (cross-section, m^2); a material is a
    callable cv(T, nodes) -> J/(m^3 K) for the temperatures T of the nodes with the indices ``nodes`` (the indices let a
    law look up what else it depends on, a field or a state, per node). A link's conductance is k(T_mean) x g with a
    conductivity law k(T) -> W/(m K) and the geometry g = width / thickness (per metre along the conductor)."""

    def __init__(self):
        self.n, self._cap, self._links, self._bath = 0, [], [], []

    def nodes(self, count, parts):
        """``count`` nodes of the same make-up; parts: [(cv, area)] with area one value or (count,). Returns their indices."""
        ix = np.arange(self.n, self.n + count)
        self.n += count
        for cv, area in parts:
            self._cap.append((cv, ix, np.broadcast_to(np.asarray(area, float), (count,)).copy()))
        return ix

    def link(self, i, j, k, g):
        """Links between the nodes i and j (arrays): conductivity law k, geometry g = width / thickness each."""
        i, j = np.atleast_1d(i), np.atleast_1d(j)
        self._links.append((i, j, k, np.broadcast_to(np.asarray(g, float), i.shape).copy()))

    def layer(self, i, j, k, cv, thickness, width, n=3):
        """A layer of the given thickness and width (m) between the nodes i and j (arrays), resolved by n nodes through
        its thickness, each with the heat capacity of its slab. n = 0: one link and no heat capacity (what ROXIE and
        LEDET do, with the layer's capacity added to its neighbours by hand if wanted). Returns the layer's nodes,
        (len(i), n)."""
        i, j = np.atleast_1d(i), np.atleast_1d(j)
        w, d = np.broadcast_to(np.asarray(width, float), i.shape), np.broadcast_to(np.asarray(thickness, float), i.shape)
        if n == 0:
            self.link(i, j, k, w / d)
            return np.zeros((len(i), 0), int)
        inner = np.column_stack([self.nodes(len(i), [(cv, w * d / n)]) for _ in range(n)])
        self.link(i, inner[:, 0], k, w / (0.5 * d / n))
        for m in range(n - 1):
            self.link(inner[:, m], inner[:, m + 1], k, w / (d / n))
        self.link(inner[:, -1], j, k, w / (0.5 * d / n))
        return inner

    def bath(self, i, h, T_bath):
        """Nodes i lose h x (T - T_bath) to a bath: h in W/(K m), one value or per node."""
        i = np.atleast_1d(i)
        self._bath.append((i, np.broadcast_to(np.asarray(h, float), i.shape).copy(), float(T_bath)))

    def build(self, rtol=1e-8):
        return ThermalNetwork(self.n, self._cap, self._links, self._bath, rtol)


class ThermalNetwork:
    def __init__(self, n, cap, links, bath, rtol=1e-8):
        self.n, self._cap, self._links, self._bath, self.rtol = n, cap, links, bath, rtol
        self.stats = dict(steps=0, newton=0)

    def capacity(self, T):
        """C (n,), J/(K m)."""
        C = np.zeros(self.n)
        for cv, ix, area in self._cap:
            C[ix] += area * cv(T[ix], ix)
        return C

    def enthalpy_rise(self, T0, T1):
        """integral of C dT from T0 to T1 per node (J/m), by a 6-point Gauss rule on each node's interval."""
        mid, half = 0.5 * (T0 + T1), 0.5 * (T1 - T0)
        return half * sum(w * self.capacity(mid + half * x) for x, w in zip(_GX, _GW, strict=True))

    def conduction(self, T):
        """(Q (n,), W/m into each node from its neighbours and the bath; the matrix L with Q = -L T + const at these
        conductances)."""
        ii, jj, gg = [], [], []
        for i, j, k, g in self._links:
            ii.append(i)
            jj.append(j)
            gg.append(g * k(0.5 * (T[i] + T[j])))
        diag, Q = np.zeros(self.n), np.zeros(self.n)
        if ii:
            i, j, G = np.concatenate(ii), np.concatenate(jj), np.concatenate(gg)
            q = G * (T[j] - T[i])
            np.add.at(Q, i, q)
            np.add.at(Q, j, -q)
            Lm = sp.coo_matrix((np.r_[G, G, -G, -G], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(self.n, self.n)).tocsr()
        else:
            Lm = sp.csr_matrix((self.n, self.n))
        for i, h, Tb in self._bath:
            np.add.at(Q, i, -h * (T[i] - Tb))
            np.add.at(diag, i, h)
        return Q, Lm + sp.diags(diag)

    def start(self, T0, t=0.0):
        """The state at the temperatures T0 (one value or (n,)); the enthalpy is counted from there."""
        return dict(t=float(t), T=np.broadcast_to(np.asarray(T0, float), (self.n,)).copy(), H=np.zeros(self.n), prev=None)

    def step(self, st, t1, P=None, order=2, max_newton=40):
        """The state at t1. P: the heating, W/m per node: an array, or callable(T) -> (P, dP/dT) for a source that
        depends on the temperature (Joule heat). order 2: BDF2 where the state has one behind it."""
        dt = float(t1) - st["t"]
        two = order == 2 and st["prev"] is not None
        a0, a1, a2 = bdf(dt, st["prev"][1] if two else None, 2 if two else 1)
        hist = a1 * st["H"] + (a2 * st["prev"][0] if two else 0.0)
        T = st["T"].copy()
        for it in range(max_newton + 1):
            Pn, dP = P(T) if callable(P) else ((np.zeros(self.n) if P is None else np.asarray(P, float)), 0.0)
            H = st["H"] + self.enthalpy_rise(st["T"], T)
            Q, Lm = self.conduction(T)
            r = a0 * H + hist - Q - Pn
            C = self.capacity(T)
            d = spla.spsolve((sp.diags(a0 * C - dP) + Lm).tocsc(), -r)
            d = np.maximum(d, -0.5 * T)  # a temperature does not fall below half its value in one iteration
            T = T + d
            self.stats["newton"] += 1
            if np.abs(d).max() <= self.rtol * np.abs(T).max():
                break
            if it == max_newton:
                raise RuntimeError(f"the temperatures did not converge in {max_newton} iterations at t = {t1:g} s")
        self.stats["steps"] += 1
        return dict(t=float(t1), T=T, H=st["H"] + self.enthalpy_rise(st["T"], T), prev=(st["H"], dt))


def current_sharing(I, Ic, rho, A_cu, n=None, Ec=1e-5):
    """(E, dE/dI): the electric field along a conductor (V/m) that carries the current I (A) with the critical current
    Ic (A) in its superconductor and the matrix of resistivity rho (ohm m) and cross-section A_cu (m^2) beside it.

    n None: the superconductor carries up to Ic without a field and the matrix the rest, E = rho (|I| - Ic)+ / A_cu
    (ROXIE's and LEDET's current sharing). n: the power law E = Ec (I_sc / Ic)^n in parallel with the matrix, solved
    for E; smooth in I, and the same as the first for large n. The heat per metre is E |I|. Arrays broadcast."""
    I, Ic, rho, A_cu = np.broadcast_arrays(np.abs(np.asarray(I, float)), np.maximum(np.asarray(Ic, float), 0.0), np.asarray(rho, float), np.asarray(A_cu, float))
    r = rho / A_cu  # ohm per metre of the matrix alone
    if n is None:
        return r * np.maximum(I - Ic, 0.0), np.where(I > Ic, r, 0.0)
    lo, hi = np.zeros(I.shape), r * I  # E between none and all the current in the matrix
    live = Ic > 0
    for _ in range(60):  # bisection on I_sc(E) + E / r = I, monotone in E
        E = 0.5 * (lo + hi)
        isc = np.where(live, Ic * (E / Ec) ** (1.0 / n), 0.0)
        over = isc + E / r > I
        hi, lo = np.where(over, E, hi), np.where(over, lo, E)
    E = 0.5 * (lo + hi)
    disc = np.where(live & (E > 0), Ic * (E / Ec) ** (1.0 / n) / (n * np.maximum(E, 1e-300)), 0.0)  # d I_sc / d E
    return E, 1.0 / (disc + 1.0 / r)
