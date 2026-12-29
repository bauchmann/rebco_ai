# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 CERN
"""The filaments of one cross-section of a striated tape, solved together (docs/dev/ANISOTROPIC_SHEET.md,
"Transport current at low field", 2026-12-14).

EXPERIMENTAL. ``striated.FilamentCell`` holds one filament and takes its neighbours to be in its own state; with
transport current at low field they are not (an edge filament is saturated over most of its width, its neighbour
carries half of that with two small peaks), and the loss of the edge filaments is 19 % high. Here the nf
filaments of a tape carry their actual profiles and see each other through the exact kernel of straight parallel
strips, -(mu0 / 2 pi) ln|u|: no images, no mixing. Joined to the sheet as ``StriatedSheet(rows=...)`` (0.117.0,
DECISIONS D57), a choice per run; the single cell stays the default.

    TapeCell     nf filaments of width wf with grooves g: geometry and the kernel between all their elements
    RowStates    the profiles of ns such rows (the stations along a tape) and one implicit step of all of them
    SheetRows    the rows of a macro mesh: which triangles are which filament of which station, and the 2D field
                 and potential of a station's own cross-section, which the macro model then leaves out

Per filament f the stream function theta_f(y) has K = d theta / dy, with theta_f = -+ a Km_f / 2 at its edges
(the filament carries the current of its period, a Km_f; the grooves carry none), and

    E(y) + dA/dt - (y - y_f) dBn_f/dt = E0_f        (uniform over filament f)

with A the potential of ALL filaments' currents and Bn_f a normal field given per filament (what is not the
row's own). The potential of a row with a net current has a constant that depends on the unit of length; it
drops out of the profiles and stays in E0, where the model that uses this has to take out its own share of it.
"""

import numba as nb
import numpy as np

from .striated import MU0, _log_pairs, _row_one

__all__ = ["RowStates", "SheetRows", "TapeCell"]


class TapeCell:
    """wf, g: filament and groove width (m). nf: filaments. n: elements across a filament, graded to its edges.

    y (n + 1,), h, ym (n,): nodes, sizes and midpoints of one filament about its centre; centre (nf,): the
    filaments' centres across the tape, about the tape's; G (nf n, nf n): the mean vector potential on element
    e of filament f (row f n + e) per unit current density on element e' of filament f'."""

    def __init__(self, wf, g, nf, n=16):
        self.wf, self.g, self.a, self.nf, self.n = float(wf), float(g), float(wf + g), int(nf), int(n)
        self.y = 0.5 * self.wf * np.sin(0.5 * np.pi * np.linspace(-1.0, 1.0, self.n + 1))
        self.h, self.ym = np.diff(self.y), 0.5 * (self.y[1:] + self.y[:-1])
        self.centre = (np.arange(self.nf) - 0.5 * (self.nf - 1)) * self.a
        y0 = (self.centre[:, None] + self.y[None, :-1]).ravel()
        y1 = (self.centre[:, None] + self.y[None, 1:]).ravel()
        self.G = np.ascontiguousarray(-(MU0 / (2.0 * np.pi)) * _log_pairs(y0, y1) / (y1 - y0)[:, None])
        # B (nf n, nf n): the row's own normal flux density, mean over an element, per unit current density on
        # every element (Bn = -dA/dy, from A at the element's two nodes): what Kc(B) takes beside the macro field
        Gf = lambda u: np.where(u == 0.0, 0.0, u * np.log(np.abs(np.where(u == 0.0, 1.0, u))) - u)
        An = lambda yi: -(MU0 / (2.0 * np.pi)) * (Gf(yi[:, None] - y0[None, :]) - Gf(yi[:, None] - y1[None, :]))
        self.B = np.ascontiguousarray(-(An(y1) - An(y0)) / (y1 - y0)[:, None])


@nb.njit(parallel=True, cache=True)
def _rows(y, h, ym, G, cvec, a, th, Km, Ky, dBn, dt, Kc, Ec, nexp, A_old, out, sens):
    for s in nb.prange(th.shape[0]):
        _row_one(y, h, ym, G, cvec, a, th[s], Km[s], Ky[s], dBn[s], dt, Kc[s], Ec, nexp, A_old[s], out[s], sens[s])


class RowStates:
    """The rows of ns stations of a tape: profiles theta (ns, nf, n + 1) and potentials A (ns, nf, n)."""

    def __init__(self, cell, ns):
        self.cell, self.ns = cell, int(ns)
        self.theta, self.A = np.zeros((ns, cell.nf, cell.n + 1)), np.zeros((ns, cell.nf, cell.n))

    def step(self, Km, Ky, dBn, dt, Kc, Ec, nexp, commit=False):
        """One implicit step of every row from the stored state. Km, Ky, dBn: (ns, nf) or what broadcasts to it;
        Kc: a number, (ns, nf) or (ns, nf, n). Returns out (ns, nf, 5): E0, the moment per period, the dissipation
        per area, the resistance to a crossing current, iterations (negative: the row's Newton did not
        converge); and sens (ns, 3, 3, nf, nf): the derivative of output o of filament f (E0, moment, resistance)
        with respect to input i of filament g (Km, the normal field, Ky), as sens[s, o, i, f, g].
        commit=True stores the new state."""
        c = self.cell
        f = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), (self.ns, c.nf)))
        Kc = np.asarray(Kc, float)
        Kc3 = np.ascontiguousarray(np.broadcast_to(Kc if Kc.ndim == 3 else Kc.reshape(Kc.shape + (1,) * (3 - Kc.ndim)) if Kc.ndim else Kc, (self.ns, c.nf, c.n)))
        th, A = self.theta.copy(), self.A.copy()
        out, sens = np.zeros((self.ns, c.nf, 5)), np.zeros((self.ns, 3, 3, c.nf, c.nf))
        _rows(c.y, c.h, c.ym, c.G, np.zeros(c.nf * c.n), c.a, th, f(Km), f(Ky), f(dBn), float(dt), Kc3, float(Ec), float(nexp), A, out, sens)
        if commit:
            self.theta, self.A = th, A
        return out, sens

    def profile(self, s=0):
        """The current density along the filaments of station s, (nf, n), at the element midpoints."""
        return np.diff(self.theta[s], axis=1) / self.cell.h[None, :]


class RowTangent:
    """The rows' answers at one state, between the triangles of the macro mesh: per group (station, filament)
    the nine blocks B[o][i] (ng, ng), block diagonal by station, with the scalings between a triangle's sheet
    current density and the row's current per period already in."""

    def __init__(self, sens, rows):
        import scipy.sparse as sp

        ns, nf = rows.ns, rows.cell.nf
        f, g = np.meshgrid(np.arange(nf), np.arange(nf), indexing="ij")
        R = (np.arange(ns)[:, None, None] * nf + f[None]).ravel()
        C = (np.arange(ns)[:, None, None] * nf + g[None]).ravel()
        # the moment per area of the strip (not per period); the strip's current density to the current per period
        c = rows.c.reshape(ns, nf)
        sc = np.ones((ns, 3, 3, nf, nf))
        sc[:, 1] /= c[:, None, :, None]
        sc[:, :, 0] *= c[:, None, None, :]
        s = sens * sc
        self.rows = rows
        self.B = [[sp.csr_matrix((s[:, o, i].ravel(), (R, C)), shape=(rows.ng, rows.ng)) for i in range(3)] for o in range(3)]

    def apply(self, gy, db, ky):
        """The change of E0, of the moment density and of the resistance to a crossing current per triangle, for
        changes gy of the triangles' current along the filaments, db of the normal field and ky of the crossing
        current."""
        r = self.rows
        v = (r.Sm @ gy, r.Sm @ db, r.Sm @ ky)
        return tuple((self.B[o][0] @ v[0] + self.B[o][1] @ v[1] + self.B[o][2] @ v[2])[r.group] for o in range(3))

    def matrix(self, o, i):
        """Output o with respect to input i between the triangles, sparse (Ne, Ne)."""
        r = self.rows
        return (r.S.T @ self.B[o][i] @ r.Sm).tocsr()


class SheetRows:
    """The rows of a macro mesh for ``StriatedSheet(rows=...)``: which triangles are which filament of which
    station, the rows' states, and what the macro model has to give up because the rows hold it exactly.

    cell: a ``TapeCell``. mesh: the macro mesh. y (Ne, 3): the direction across the filaments per triangle (the
    cell's y). across, width (Ne,): the middle and the width of the triangle's column across its tape, from
    -W / 2 to W / 2 with W = nf a - g (``helical_tapes``'s ``info["across"]``, ``info["across_width"]``).
    station (Ne,): a number per place along a tape, different from tape to tape (``info["station"]``).

    Every column has to lie inside one filament's period (one column per filament, or several), and every
    station has to hold the whole width of its tape.

    Per station the macro model's sheet current is, for the rows, uniform strips: the mesh's columns there. Uop
    (Ne, Ne): the mean 2D vector potential of those strips over each of them per unit of the triangles' current
    density along the filaments; Dop (Ne, Ne): their 2D normal field at the triangles' centroids. The rows have
    the station's own cross-section exactly, so the macro model leaves both out."""

    def __init__(self, cell, mesh, y, across, width, station):
        import scipy.sparse as sp

        nf, a, g = cell.nf, cell.a, cell.g
        W = nf * a - g
        across, station = np.asarray(across, float), np.asarray(station)
        width = np.broadcast_to(np.asarray(width, float), across.shape)
        if across.shape != (mesh.Ne,) or station.shape != (mesh.Ne,):
            raise ValueError("rows: across, width and station have one number per triangle")
        fil = np.clip(np.floor((across + 0.5 * W + 0.5 * g) / a).astype(np.int64), 0, nf - 1)
        plo = np.maximum(-0.5 * W, -0.5 * W - 0.5 * g + np.arange(nf) * a)
        phi = np.minimum(0.5 * W, -0.5 * W - 0.5 * g + (np.arange(nf) + 1) * a)
        # a column's line anywhere in a groove counts as between the two filaments (equal columns of W / nf are so)
        lo, hi, tol = across - 0.5 * width, across + 0.5 * width, 0.5 * g + 1e-6 * a
        if np.any(lo < plo[fil] - tol) or np.any(hi > phi[fil] + tol):
            raise NotImplementedError("rows: every column of the macro mesh has to lie inside one filament's period (one column per filament, or columns that divide it, their lines between filaments inside the grooves); "
                                      f"{int(np.sum((lo < plo[fil] - tol) | (hi > phi[fil] + tol)))} of {mesh.Ne} triangles are in columns that cross a groove's middle")  # fmt: skip
        _, st = np.unique(station, return_inverse=True)
        ns = int(st.max()) + 1
        # the sense of ``across`` against the cell's y, per station
        cen = np.zeros((ns, 3))
        np.add.at(cen, st, mesh.cent * mesh.area[:, None])
        ym = np.zeros((ns, 3))
        np.add.at(ym, st, y * mesh.area[:, None])
        ast = np.bincount(st, mesh.area, ns)
        cen, ym = cen / ast[:, None], ym / np.linalg.norm(ym, axis=1)[:, None]
        corr = np.bincount(st, mesh.area * across * np.einsum("ec,ec->e", mesh.cent - cen[st], ym[st]), ns)
        if np.any(corr == 0.0):
            raise ValueError("rows: a station whose triangles do not tell which way across the tape the filaments are numbered")
        sg = np.sign(corr)[st]
        self.cell, self.ns, self.ng = cell, ns, ns * nf
        self.group = st * nf + np.where(sg > 0, fil, nf - 1 - fil)
        ag = np.bincount(self.group, mesh.area, self.ng)
        glo, ghi = np.full(self.ng, np.inf), np.full(self.ng, -np.inf)
        np.minimum.at(glo, self.group, lo)
        np.maximum.at(ghi, self.group, hi)
        gf = np.arange(self.ng) % nf
        gs = np.sign(corr)[np.arange(self.ng) // nf]
        want = np.where(gs > 0, gf, nf - 1 - gf)
        if np.any(ag == 0.0) or np.any(np.abs(glo - plo[want]) > tol) or np.any(np.abs(ghi - phi[want]) > tol):
            raise NotImplementedError("rows: every station has to hold the whole width of its tape, every filament's period covered by its columns")
        self.S = sp.csr_matrix((np.ones(mesh.Ne), (self.group, np.arange(mesh.Ne))), shape=(self.ng, mesh.Ne))
        self.Sm = (sp.diags(1.0 / ag) @ self.S @ sp.diags(mesh.area)).tocsr()
        # c: a group's width over the period, between its current density and the row's current per period
        self.c = (ghi - glo) / a
        # The strips the macro model's sheet current is made of, for the rows: the macro mesh's own COLUMNS at a
        # station, each with the mean current density of its triangles there. (Not the groups: with several
        # columns in a filament the nodal moments put the magnetisation currents into the columns beside a
        # groove, and a strip per group would smear them over the filament: the 3D field of the station's own
        # cross-section was then not taken out whole, 5 to 9 % in the loss with three columns per filament.)
        key = np.round(across / (1e-6 * a)).astype(np.int64)
        _, col = np.unique(np.stack([st, key], axis=1), axis=0, return_inverse=True)
        col = np.asarray(col).ravel()
        nc = int(col.max()) + 1
        Sc = sp.csr_matrix((np.ones(mesh.Ne), (col, np.arange(mesh.Ne))), shape=(nc, mesh.Ne))
        Scm = (sp.diags(1.0 / (Sc @ mesh.area)) @ Sc @ sp.diags(mesh.area)).tocsr()
        first = np.zeros(nc, np.int64)
        first[col] = np.arange(mesh.Ne)  # a triangle of every column
        cst = st[first]
        clo, chi = np.where(sg > 0, lo, -hi)[first], np.where(sg > 0, hi, -lo)[first]  # in the row's frame
        # the centroids across the tape in the row's frame: the column's middle, moved a sixth of the column
        # towards the line that has two of the triangle's nodes
        pr = np.einsum("ekc,ec->ek", mesh.p[mesh.t] - mesh.cent[:, None, :], y)
        yc = sg * across - 0.25 * pr[np.arange(mesh.Ne), np.argmax(np.abs(pr), axis=1)]
        F = lambda u: np.where(u == 0.0, 0.0, 0.5 * u * u * np.log(np.abs(np.where(u == 0.0, 1.0, u))) - 0.75 * u * u)
        order_c, order_e = np.argsort(cst, kind="stable"), np.argsort(st, kind="stable")
        bc, be = np.searchsorted(cst[order_c], np.arange(ns + 1)), np.searchsorted(st[order_e], np.arange(ns + 1))
        ur, uc, uv, dr, dc, dv = [], [], [], [], [], []
        for k in range(ns):
            ic, ie = order_c[bc[k] : bc[k + 1]], order_e[be[k] : be[k + 1]]
            a1_, a2_, b1_, b2_ = clo[ic][:, None], chi[ic][:, None], clo[ic][None, :], chi[ic][None, :]
            # the mean potential over column i per unit current density in column j
            Um = (MU0 / (2.0 * np.pi)) * (F(a2_ - b2_) - F(a2_ - b1_) - F(a1_ - b2_) + F(a1_ - b1_)) / (a2_ - a1_)
            ur.append(np.repeat(ic, len(ic)))
            uc.append(np.tile(ic, len(ic)))
            uv.append(Um.ravel())
            with np.errstate(divide="ignore"):  # the normal field at the centroids
                D = (MU0 / (2.0 * np.pi)) * np.log(np.abs((yc[ie][:, None] - b1_) / (yc[ie][:, None] - b2_)))
            dr.append(np.repeat(ie, len(ic)))
            dc.append(np.tile(ic, len(ie)))
            dv.append(D.ravel())
        ur, uc, uv, dr, dc, dv = (np.concatenate(v) for v in (ur, uc, uv, dr, dc, dv))
        if not np.all(np.isfinite(dv)):
            raise ValueError("rows: a triangle's centroid on a line between two columns")
        self.Uop = (Sc.T @ sp.csr_matrix((uv, (ur, uc)), shape=(nc, nc)) @ Scm).tocsr()
        self.Dop = (sp.csr_matrix((dv, (dr, dc)), shape=(mesh.Ne, nc)) @ Scm).tocsr()
        self.states = RowStates(cell, ns)
        self.c0 = cell

    # what ``StriatedSheet`` asks of its cells
    @property
    def theta(self):
        return self.states.theta

    @theta.setter
    def theta(self, v):
        self.states.theta = v

    @property
    def A(self):
        return self.states.A

    @A.setter
    def A(self, v):
        self.states.A = v

    def own_field(self):
        """The rows' own normal flux density at the elements of the triangle's filament (Ne, n), from the stored
        profiles: the exact 2D field of the station's cross-section, which Kc(B) takes beside the macro field
        without the station's strips."""
        cl = self.cell
        k = (np.diff(self.states.theta, axis=2) / cl.h[None, None, :]).reshape(self.ns, cl.nf * cl.n)
        return (k @ cl.B.T).reshape(self.ng, cl.n)[self.group]

    def step(self, Km, Ky, dBn, dt, Kc, Ec, nexp, commit=False):
        """As ``CellStates.step``, per triangle in and out: Km (the triangles' current density along the
        filaments), Ky, dBn and Kc (Ne,) are taken as their group's mean. Returns out (Ne, 5) and the rows'
        tangent (``RowTangent``)."""
        nf, c = self.cell.nf, self.c
        r = lambda v: (self.Sm @ np.broadcast_to(np.asarray(v, float), (self.S.shape[1],))).reshape(self.ns, nf)
        Kc = np.asarray(Kc, float)
        kc = (self.Sm @ Kc).reshape(self.ns, nf, -1) if Kc.ndim == 2 else r(Kc)  # (Ne, n): a profile per filament
        o, sens = self.states.step(r(Km) * c.reshape(self.ns, nf), r(Ky), r(dBn), dt, kc, Ec, nexp, commit=commit)
        o = o.reshape(self.ng, 5)
        out = np.stack([o[:, 0], o[:, 1] / c, o[:, 2] / c, o[:, 3], o[:, 4]], axis=1)[self.group]
        return out, RowTangent(sens, self)
