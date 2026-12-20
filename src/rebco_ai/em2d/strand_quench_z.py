"""A quench that travels along the magnet: the cross-section's quench model (``strand_quench.StrandQuench``) with a
temperature that varies along z. Every node of the cross-section's heat model is a line along the magnet with an
h-p mesh of its own (``thermal.lines``); the fields stay those of the cross-section. ``docs/dev/QUENCH_PROPAGATION.md``.

What varies along z: the temperatures, the Joule heat and with it each winding's resistance. What does not: the
field, the coupling currents and the magnetisation (those see each cable's mean temperature), the heaters (their
strips are uniform along z), the coupling losses (the same at every z).

The winding is one conductor: at the ends each half-turn continues into the next one of the electrical order.
Each half-turn's line has the length ``turn_length``, the straight part and its share of the coil heads, which
are treated as straight cable in the cross-section's field with the cross-section's neighbours.
"""

from __future__ import annotations

import numpy as np

from ..thermal.lines import Lines, from_heat_model
from .strand_quench import StrandQuench, current_sharing

__all__ = ["QuenchAlong"]


class QuenchAlong(StrandQuench):
    """sd and the keywords of ``StrandQuench``, and:

    turn_length  m of cable per half-turn (default: the strand model's length). The windings' resistance and heat are
                 integrated over it; the inductive voltage is the cross-section's over the strand model's length.
    order        the half-turns in the order the current passes them and the sign of the current in each
                 (default: the coil's ``electrical_order``); None or absent: the half-turns are not joined at the ends
    joint        m: consecutive half-turns are joined at their ends through this length of their own copper
    atol, rtol   K and a fraction of the rise above the start: the tolerance of the heat's time step
                 (``thermal.lines.Lines``; the space tolerance is its ``space`` times that)
    p_max, h_min the highest degree along z and the shortest element (m)
    block_solver True: the lines' linear systems by GMRES with one block per cable (``Lines(blocks=)``); False: the
                 whole matrix factorised
    lines        further keywords for ``Lines``

    repeat       the modelled stretch of ``turn_length`` is one of this many equal stretches of every half-turn (a
                 number, not necessarily whole): the quench resistance, the Joule heat and the energies count that
                 many times. For what repeats along the magnet: one period of a heater strip's pattern, with
                 ``order=None`` and the ends as symmetry planes, in place of the 29 periods of an LHC dipole. A
                 quench that starts at one place is then not in the model

    ``extra_loss`` (attribute; None or W/m per cable of the heat model, uniform along z) is a heat input beside the
    field model's coupling losses: for a source the field model does not have, and to set the heat input of a
    calibration run.

    A heater may have ``pattern=(heated, period, start)`` (m): its strip heats only where (z - start) mod period is
    below ``heated`` (steel that is copper-plated in between, as the LHC dipoles' strips: 0.12 m of 0.52 m), with
    P0 the power density of the heated sections. The sections' ends are breakpoints of the strip's lines from the
    start, so that the jumps of the power are integrated exactly; the cables between two sections quench by
    propagation from them."""

    def __init__(self, sd, turn_length=None, order="coil", joint=1e-3, atol=0.05, rtol=0.02, p_max=4, h_min=1e-3, lines=None, block_solver=True, repeat=1.0, **kw):
        # The heat model holds EVERY half-turn; the strand model may hold the symmetric part only (with its yoke).
        # Each cable of the heat model then has a twin among the modelled turns, whose field, current and coupling
        # loss it takes; the twin's magnetisation sees the mean temperature of its copies.
        n0, maps = len(sd.turns), sd.ops.images.maps
        self._n0, self._copies = n0, len(maps)
        if len(maps) == 1:
            self._full, self._twin, self._of_coil = list(sd.turns), np.arange(n0), np.arange(n0)
        else:
            from scipy.spatial import cKDTree

            ct = sd.coil.turns
            cen = np.array([t.corners().mean(axis=0) for t in sd.turns])
            d, j = cKDTree(np.concatenate([cen @ np.array([[a, b], [c, e]]).T for a, b, c, e, _ in maps])).query(np.array([t.corners().mean(axis=0) for t in ct]))
            if len(ct) != n0 * len(maps) or d.max() > 1e-4 or len(set(j.tolist())) != len(ct):
                raise ValueError("the coil's turns are not the modelled turns and their images, one each")
            first = np.full(n0, -1)
            first[j[j < n0]] = np.flatnonzero(j < n0)
            rest = np.flatnonzero(j >= n0)
            self._full = list(sd.turns) + [ct[k] for k in rest]
            self._twin = np.r_[np.arange(n0), j[rest] % n0]
            self._of_coil = np.empty(len(ct), int)
            self._of_coil[first], self._of_coil[rest] = np.arange(n0), n0 + np.arange(len(rest))
            kw = dict(kw, heaters=[dict(h, turns=self._of_coil[np.asarray(h["turns"], int)]) for h in kw.get("heaters", ())])
        super().__init__(sd, **kw)
        self.turn_length = float(turn_length if turn_length is not None else sd.length)
        self.repeat = float(repeat)
        nc = self.nc
        parts = self._section()
        N = self._nl = int(parts["N"])
        self._robin, self._set_B = parts["robin"], parts["set_B"]
        self._cable_lines = np.asarray(parts["cable_lines"], int)  # (cables, lines of each)
        self._line_cable = np.full(N, -1)
        self._line_cable[self._cable_lines] = np.arange(nc)[:, None]
        self._cable_line = self._line_cable >= 0
        self._share_line = np.zeros(N)
        self._share_line[self._cable_lines] = parts["share"]
        self._heater_share, self._heater_lines, self._heater_cut = parts["heater_share"], parts["heater_lines"], parts["heater_cut"]
        self._pattern = [k.get("pattern") for k in kw.get("heaters", ())]
        # the points of each cable, as a table (cables with fewer points are padded with weight zero)
        npc = np.bincount(self.cable, minlength=n0)
        self._pts = np.zeros((n0, npc.max()), int)
        self._pts_on = np.zeros((n0, npc.max()), bool)
        for c in range(n0):
            ix = np.flatnonzero(self.cable == c)
            self._pts[c, : len(ix)], self._pts_on[c, : len(ix)] = ix, True
        self._law_of = np.full(sd.N, -1)
        for k, (_, m) in enumerate(self._jc):
            self._law_of[m] = k
        self._wc = self.winding[self._pts[self._twin, 0]]  # the winding of every cable
        links = []
        if isinstance(order, str) and order == "coil":
            order = sd.coil.electrical_order() if hasattr(sd.coil, "electrical_order") and len(sd.coil.turns) == nc else None
        if order is not None:
            seq, sign = self._of_coil[np.asarray(order[0], int)], np.asarray(order[1], float)
            wc = self._wc
            ok = wc[seq[:-1]] == wc[seq[1:]]
            a, b, sa, sb = seq[:-1][ok], seq[1:][ok], sign[:-1][ok], sign[1:][ok]
            k = self._cable_lines.shape[1]  # the current leaves a at its far end and enters b at its near end, corner to corner
            la, lb = self._cable_lines[a].ravel(), self._cable_lines[b].ravel()
            links.append((la, np.repeat(np.where(sa > 0, 1, 0), k), lb, np.repeat(np.where(sb > 0, 0, 1), k), lambda Ta, Tb, la=la: parts["conduct"](0.5 * (Ta + Tb), la) / joint))
        self._ctx, self._adapt_z = None, True
        blocks = nc + np.arange(N)  # the lines of a cable are one block of the solver; every other line its own
        blocks[self._cable_line] = self._line_cable[self._cable_line]
        blocks = np.unique(blocks, return_inverse=True)[1]
        self.lines = Lines(N, 0.0, self.turn_length, parts["enthalpy"], parts["conduct"], parts["couplings"], source=self._source, links=links,
                           T_ref=self.T0, atol=atol, rtol=rtol, p_max=p_max, h_min=h_min, T_floor=0.5 * self.T0, **{**dict(z_uniform=True, leap=2, eager=0.4, redo=3.0, blocks=blocks if block_solver else None, moving=True, T_heat=self.T0 + 20.0), **(lines or {})})  # fmt: skip

    # -- the cross-section as lines
    def _section(self):
        """The cross-section's heat model as what ``Lines`` takes: dict(N, enthalpy, conduct, couplings, robin) as
        ``thermal.lines.from_heat_model`` gives them, and cable_lines (cables, k): the lines of each cable; share
        (cables, k): their shares of the cable; heater_share: per heater, m of its strip per line; heater_lines: per
        heater its strip's lines; heater_cut: per heater the lines that are cut at the ends of a pattern's heated
        sections (strip and sheet); set_B(B per cable): the field for the copper's conductivity. Here: every node
        of the heat model is a line, four per cable."""
        heat, nc = self.heat, self.nc
        parts = from_heat_model(heat, along=range(self.n_cable_blocks))
        faces = [f for f in self.interfaces if f.name == "heater to coil"]

        def set_B(Bc):
            for b in heat.blocks[: self.n_cable_blocks]:
                b.B = Bc[b.el[:, 0] // 4]

        return dict(parts, N=heat.N, cable_lines=np.arange(4 * nc).reshape(nc, 4), share=self.node_share, set_B=set_B,
                    heater_share=[np.pad(h["share"], (0, heat.N - len(h["share"]))) for h in self.heaters],
                    heater_lines=[h["nodes"].ravel() for h in self.heaters],
                    heater_cut=[np.r_[h["nodes"].ravel(), f.internal] for h, f in zip(self.heaters, faces, strict=True)])  # fmt: skip

    # -- the Joule heat of a cable at any temperature
    def _normal(self, c, z, t):
        """None, or per (cable, z) the pair (w, keep): the share in [0, 1] that is normal whatever its temperature (a
        tracked front's hot side, ``QuenchFronts``) and a factor on the current-sharing heat of the rest; t None: at
        the end of the step in hand."""
        return

    def _joule_at(self, I, T, c, Bm, normal=None):
        """W/m of the cables c (any shape, with T) at the windings' currents I and the points' field moduli Bm.
        normal: None, or (w, keep): the share w of each entry that carries no supercurrent, and the factor keep on
        the current-sharing heat of the rest."""
        T, c = np.asarray(T, float), np.asarray(c, int)
        tw = self._twin[c]
        pts, on = self._pts[tw], self._pts_on[tw]  # (..., points per cable): those of the cable's twin
        Tp = np.broadcast_to(T[..., None], pts.shape)
        Ip = np.where(on, I[self.winding[pts]] * self.share[pts], 0.0)
        Ic = np.zeros(pts.shape)
        law = np.where(on, self._law_of[pts], -1)
        for k, (jc, _) in enumerate(self._jc):
            m = law == k
            if np.any(m):
                Ic[m] = np.maximum(jc(np.maximum(Bm[pts[m]], 1e-3), Tp[m]), 0.0) * self._Asc_p[pts[m]]
        rho, A = self.rho(Tp, self.rrr_c[c][..., None], Bm[pts]), np.maximum(self.A_cu[c][..., None] * self.share[pts], 1e-30)
        E, _ = current_sharing(Ip, Ic, rho, A, self.n_value)
        P = np.where(on, E * np.abs(Ip), 0.0).sum(axis=-1)
        if normal is None:
            return P
        w, keep = normal
        return keep * (1.0 - w) * P + w * np.where(on, rho / A * Ip * Ip, 0.0).sum(axis=-1)

    def _source(self, t, z, T, ln):
        x = self._ctx
        f = min(max((t - x["t0"]) / (x["t1"] - x["t0"]), 0.0), 1.0)
        I = x["I0"] + f * (x["I1"] - x["I0"])
        q, dq = np.zeros(T.shape), np.zeros(T.shape)
        m = self._cable_line[ln]
        if np.any(m):
            c, Tm = self._line_cable[ln[m]], T[m]
            w = self._normal(c, z[m], t)
            P = self._joule_at(I, Tm, c, x["Bm"], w)
            h = 1e-4 * np.maximum(Tm, 1.0)
            dP = (self._joule_at(I, Tm + h, c, x["Bm"], w) - P) / h
            q[m], dq[m] = (P + x["loss"][c]) * self._share_line[ln[m]], dP * self._share_line[ln[m]]
        for sh, pw, pat in zip(self._heater_share, self.heater_power(t), self._pattern, strict=True):
            q += pw * sh[ln] * (1.0 if pat is None else np.mod(z - pat[2], pat[1]) < pat[0])
        Q, dQ = self._robin(T, ln)
        return q - Q, dq - dQ

    # -- what the fields need of the lines, and the records
    def _quad(self, ls):
        """The cables' quadrature points of a line state: (cable, weight x node share, T, z)."""
        ln, z, T, w = self.lines.points(ls, self._cable_line)
        return self._line_cable[ln], w * self._share_line[ln], np.maximum(T, self.lines.T_floor), z

    def _R(self, I, quad, Bm):
        """ohm per winding: the integral of the cables' heat over z, over the current squared."""
        c, w, T, z = quad
        I = np.asarray(I, float)
        P = self.repeat * np.bincount(c, weights=w * self._joule_at(I, T, c, Bm, self._normal(c, z, None)), minlength=self.nc)
        return np.bincount(self._wc, weights=P, minlength=len(I)) / np.maximum(I * I, 1e-30)

    def _pack_z(self, em, ls, Bm, extra):
        c, w, T, z = quad = self._quad(ls)
        Iw = np.asarray(em["Iw"], float)
        nw = self._normal(c, z, None)
        Pq = self._joule_at(Iw, T, c, Bm, nw)
        share = (Pq > 0) if nw is None else np.maximum(nw[0], nw[1] * (self._joule_at(Iw, T, c, Bm) > 0))  # of each point that is normal
        P = self.repeat * np.bincount(c, weights=w * Pq, minlength=self.nc)
        Tmean = np.bincount(c, weights=w * T, minlength=self.nc) / self.turn_length
        Tmax = np.full(self.nc, self.lines.T_floor)
        np.maximum.at(Tmax, c, T)
        wc, tw, n0 = self._wc, self._twin, self._n0
        mesh = ls["mesh"]
        Tm0 = np.full(n0, self.lines.T_floor)  # per modelled turn: the hottest of its copies, and means over them
        np.maximum.at(Tm0, tw, Tmax)
        return dict(em, lines=ls, T=Tm0, T_mean=np.bincount(tw, weights=Tmean, minlength=n0) / self._copies, T_all=Tmax, T_mean_all=Tmean, T_max=float(Tmax.max()),
                    P_joule=np.bincount(tw, weights=P, minlength=n0) / self._copies / self.sd.length,
                    R_quench=np.bincount(wc, weights=P, minlength=len(Iw)) / np.maximum(Iw * Iw, 1e-30),
                    normal_length=self.repeat * float(np.bincount(c, weights=w * share, minlength=self.nc).sum()),
                    H=self.repeat * (self.lines.heat(ls) - self._H0), unknowns=mesh.ndof, quad=quad,
                    T_heaters=np.array([mesh.eval(ls["coef"], h, np.full(h.size, 0.5 * self.turn_length)).mean() for h in self._heater_lines]), **extra)  # fmt: skip

    def _mesh0(self):
        """One element per line. Under a patterned heater the strip's lines and those through its insulation are cut
        at the ends of the heated sections and may jump there: they conduct nothing along z, so their temperature
        follows the strip's power from one side of an end to the other at once. The cables' copper smooths it."""
        from ..thermal.lines import LineMesh

        N, L = self._nl, self.turn_length
        cuts = {}
        for pat, cut in zip(self._pattern, self._heater_cut, strict=True):
            if pat is not None:
                k = np.arange(np.floor(-pat[2] / pat[1]) - 1, np.ceil((L - pat[2]) / pat[1]) + 1)
                z = np.unique(np.r_[0.0, L, pat[2] + k * pat[1], pat[2] + k * pat[1] + pat[0]])
                z = z[(z >= 0.0) & (z <= L)]
                z = z[np.r_[True, np.diff(z) > 1e-9 * L]]
                for ln in cut:
                    cuts[int(ln)] = z
        if not cuts:
            return None
        line, a, b, brk = [], [], [], []
        for ln in range(N):
            z = cuts.get(ln, np.array([0.0, L]))
            line.append(np.full(len(z) - 1, ln))
            a.append(z[:-1])
            b.append(z[1:])
            brk.append(np.r_[False, np.ones(len(z) - 2, bool)])
        line, a, b = np.concatenate(line), np.concatenate(a), np.concatenate(b)
        return LineMesh(line, a, b, np.ones(len(a), int), np.zeros(len(a), int), np.zeros(len(a), np.int64), N, 0.0, L, brk=np.concatenate(brk))

    # -- stepping
    def start(self, t=0.0, hot=None):
        """The state at rest. hot: dict(turn, T, length, z) (or a list of them; turn: an index into the coil's turns, which
        are the modelled turns where the strand model has no images): a piece of a cable that starts at the
        temperature T over ``length`` (m) about ``z`` (default: the middle), with a smooth edge of a tenth of the length;
        or, with ``sigma`` (m), a Gaussian of that standard deviation that is above T over ``length``."""
        self.sd.winding_R = None
        em = self.sd.start(t)
        ls = self.lines.start(self.T0, t, mesh=self._mesh0())
        spots = [] if hot is None else ([hot] if isinstance(hot, dict) else list(hot))
        if spots:

            def T_of(z, ln):
                T = np.full(np.shape(z), self.T0)
                for s in spots:
                    z0, half, edge = s.get("z", 0.5 * self.turn_length), 0.5 * s["length"], 0.1 * s["length"]
                    if "sigma" in s:  # a Gaussian that is at T at the ends of the length
                        bump = np.exp((half**2 - (z - z0) ** 2) / (2.0 * s["sigma"] ** 2))
                    else:
                        bump = 0.5 * (np.tanh((z - z0 + half) / edge) - np.tanh((z - z0 - half) / edge))
                    T = T + (s["T"] - self.T0) * bump * (self._line_cable[np.asarray(ln)] == self._of_coil[s["turn"]])
                return T

            ls = self.lines.fit(dict(ls, coef=T_of(ls["mesh"].zv, ls["mesh"].lv)), T_of)
        self._H0 = self.lines.heat(self.lines.start(self.T0, t, mesh=self._mesh0()))
        Bm = np.hypot(em["B"][:, 0], em["B"][:, 1])
        return self._pack_z(em, ls, Bm, dict(E_heaters=0.0, E_bath=0.0))

    def step(self, st, t1, order=2):
        """The state at t1: the field step and the lines' steps over the same interval, iterated until the cables'
        mean and highest temperatures agree to ``tol``. The lines take as many steps of their own as their error
        control asks for, with the windings' currents interpolated between the two field states."""
        sd, nc, t0 = self.sd, self.nc, st["t"]
        dt = float(t1) - t0
        quad, Tmean, Tmax = st["quad"], st["T_mean_all"].copy(), st["T_all"].copy()
        tw, n0 = self._twin, self._n0
        Bm = np.hypot(st["B"][:, 0], st["B"][:, 1])
        drop = ("lines", "T", "T_mean", "T_max", "P_joule", "R_quench", "H", "E_heaters", "E_bath", "T_heaters", "normal_length", "unknowns", "quad", "dt_heat", "T_all", "T_mean_all")
        em0 = {k: v for k, v in st.items() if k not in drop}
        I0 = np.asarray(st["Iw"], float)
        ls, ran, traj = None, None, None
        for _ in range(self.max_iter):
            sd.winding_R = lambda t, I, quad=quad, Bm=Bm: self._R(I, quad, Bm)
            Tm0 = np.bincount(tw, weights=Tmean, minlength=n0) / self._copies  # a modelled turn sees the mean of its copies
            sd.T_points = Tm0[self.cable]
            if sd.pc is not None:
                sd.pc.T = Tm0[self.cable]
            em = sd.step(em0, t1, order)
            Bm = np.hypot(em["B"][:, 0], em["B"][:, 1])
            loss = np.bincount(self.cable, weights=em["P_if"], minlength=n0)
            for c, (ix, _) in enumerate(sd.cables):
                loss[self.cable[ix[0]]] += em["P_is"][c]
            loss = loss[tw] if self.extra_loss is None else loss[tw] + self.extra_loss
            Bc = (np.bincount(self.cable, weights=Bm * self.share, minlength=n0) / np.bincount(self.cable, weights=self.share, minlength=n0))[tw]
            self._set_B(Bc)
            self._ctx = dict(t0=t0, t1=float(t1), I0=I0, I1=np.asarray(em["Iw"], float), Bm=Bm, loss=loss)
            if ran is not None:  # the fields with the new temperatures are those the lines were stepped with: done
                dI = np.abs(self._ctx["I1"] - ran["I1"]).max() / max(np.abs(ran["I1"]).max(), 1e-30)
                dP = np.abs(loss - ran["loss"]).max() / max(np.abs(loss).max(), self._joule_scale(ran["I1"]), 1e-30)
                if max(dI, dP, np.abs(Bm - ran["Bm"]).max() / max(Bm.max(), 1e-30)) <= self.tol:
                    break
            ran = self._ctx
            bath = [(t0, self._bath(st["lines"]))]
            ls = None
            if traj:  # the lines again with the new fields: the first run's steps and spaces (``Lines.replay``)
                again = []
                try:
                    ls = self.lines.replay(st["lines"], traj, order=2, record=lambda s, bath=bath, again=again: (again.append(s), bath.append((s["t"], self._bath(s)))))
                    if any(np.isfinite(s["lte"]) and s["lte"] > 1.5 for s in again):
                        ls = None  # the fields have changed too much for the first run's steps
                except RuntimeError:
                    ls = None
                if ls is None:
                    del bath[1:]
                else:
                    traj = again
                    self.stats["replays"] = self.stats.get("replays", 0) + 1
            if ls is None:
                traj = []
                ls = self.lines.run(st["lines"], float(t1), min(st.get("dt_heat", 0.25 * dt), dt), order=2, adapt=self._adapt_z, record=lambda s, bath=bath, traj=traj: (traj.append(s), bath.append((s["t"], self._bath(s)))))
            new_quad = self._quad(ls)
            c, w, T, _ = new_quad
            Tm = np.bincount(c, weights=w * T, minlength=nc) / self.turn_length
            Tx = np.full(nc, self.lines.T_floor)
            np.maximum.at(Tx, c, T)
            self.stats["iterations"] += 1
            done = max(np.abs(Tm - Tmean).max(), np.abs(Tx - Tmax).max()) <= self.tol * Tx.max()
            quad, Tmean, Tmax = new_quad, Tm, Tx
            if done:
                break
        else:
            raise RuntimeError(f"heat and fields did not agree in {self.max_iter} iterations at t = {t1:g} s")
        self.stats["steps"] += 1
        tb, pb = np.array(bath).T
        Lh = self.turn_length
        cover = [1.0 if pat is None else float(np.mean(np.mod(np.linspace(0.0, Lh, 20001) - pat[2], pat[1]) < pat[0])) for pat in self._pattern]  # heated share of the length
        eh = st["E_heaters"] + self.repeat * 0.5 * dt * Lh / sd.length * float(sum(c * h["width"] * (a + b) for c, h, a, b in zip(cover, self.heaters, self.heater_power(t0), self.heater_power(t1), strict=True)))
        hist = ls["hist"]
        return self._pack_z(em, ls, Bm, dict(E_heaters=eh, E_bath=st["E_bath"] + self.repeat * float(np.trapezoid(pb, tb)), dt_heat=ls["t"] - hist[0][0] if hist else dt))

    def _heat_turns(self, sd):
        return self._full

    def turn_voltages(self, st0, st1):
        """As ``StrandQuench.turn_voltages``, per modelled turn (its copies' mean where the strand model has images)."""
        nc, self.nc, self.nim = self.nc, self._n0, self._copies
        try:
            return super().turn_voltages(st0, st1)
        finally:
            self.nc = nc

    def _joule_scale(self, I):
        """W/m: the heat of the largest winding current in a cable's copper at 10 K, to measure a loss against."""
        return float(np.abs(I).max() ** 2 * self.rho(10.0, self.rrr, 0.0) / self.A_cu.max())

    def _bath(self, ls):
        """W leaving through the Robin boundaries."""
        return float(self.lines.integrate(ls, lambda z, T, ln: self._robin(np.maximum(T, self.lines.T_floor), ln)[0]).sum())
