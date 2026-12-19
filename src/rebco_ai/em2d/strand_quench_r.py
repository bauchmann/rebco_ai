"""The reduced quench model along the magnet (docs/dev/QUENCH_REDUCED_MODEL.md): ``QuenchAlong`` on a fixed coarse
mesh along z, with the quench fronts tracked instead of resolved.

A front along a cable is a few millimetres wide, and resolving it is what the full model spends its unknowns and
its time steps on. Here every line has the same few linear elements (segments of centimetres to decimetres), and
each cable carries a list of normal stretches [a, b] whose ends move with a front speed that is given: the
adiabatic formula times a factor, which is what small runs of the full model calibrate. Inside a stretch the
conductor's heat is that of the normal state whatever the coarse temperature says; outside it is the
current-sharing heat at the coarse temperature, so a segment that is warmed to current sharing through the
insulation, under a heater or by the coupling losses turns normal by itself and then starts fronts of its own.
Fields, circuit, heaters, heat balance, solver and time-step control are ``QuenchAlong``'s, unchanged: this class
adds no stepper and no solver, only the stretches and their speeds.
"""

from __future__ import annotations

import numpy as np

from .strand_quench_z import QuenchAlong

__all__ = ["QuenchFronts"]


class QuenchFronts(QuenchAlong):
    """sd and the keywords of ``QuenchAlong`` (its ``p_max`` and ``h_min`` have no effect), and:

    segments      elements along a half-turn (all lines; linear, fixed)
    speed_factor  the front speed over the adiabatic formula's: a number, or callable(dict(cable, I, B, T_ahead,
                  T_cs, T_c, loss)) -> array, the arrays per front (cable: of the heat model; I: A in the cable; B: T,
                  the cable's mean; T_ahead: K three segments ahead of the front, beyond its own heat; loss: W/m of heat input from the field
                  model and ``extra_loss``). Calibrate it with small runs of ``QuenchAlong`` on the same conductor
                  (0.55 to 0.76 on the invented coil of the tests; QUENCH_REDUCED_MODEL.md 3b).
    smear         m over which a front's step in the heat is spread so that the coarse quadrature sees it (default:
                  a segment); the normal length is kept exactly

    The formula: v = J / C * sqrt(rho k / (T_s - T_ahead)) with J the current over the bare cable's area, C its
    heat capacity at the mean of T_s and T_ahead, rho k of its copper at T_s, and T_s the mean of current-sharing
    and critical temperature.

    ``start(hot=dict(turn, length, z))`` starts with a normal stretch (no heat is put in: the stretch heats
    itself). The states carry ``fronts`` (per cable its stretches: a, b and the two speeds, m and m/s) and ``T_hot``
    (K per cable: the adiabatic temperature of the place that turned normal first, from the cable's own heat since
    then; NaN before). The coarse temperature of a segment is its mean and is below the hot spot."""

    def __init__(self, sd, segments=8, speed_factor=1.0, smear=None, **kw):
        lines = dict(kw.pop("lines", None) or {}, moving=False)
        super().__init__(sd, **dict(kw, lines=lines))
        self.segments, self.speed_factor = int(segments), speed_factor
        self._adapt_z = False
        self._seg = self.turn_length / self.segments
        self.smear = float(smear if smear is not None else self._seg)
        self._guard = 0.5 * self.smear + 1.5 * self._seg  # ahead of a front: the smear and the elements that hold it
        self._law_c = [None] * self.nc
        for b in self.heat.blocks[: self.n_cable_blocks]:
            for k in np.unique(b.el[:, 0] // 4):
                self._law_c[k] = b.law
        tri = lambda a, b, c: 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        self._area = np.array([tri(*t.corners()[[0, 1, 2]]) + tri(*t.corners()[[0, 2, 3]]) for t in self._full])
        self._joined = {}  # (cable, end) -> (cable, end) through the joints
        for la, ea, lb, eb, _ in self.lines.links:
            for a, x, b, y in zip(la[::4] // 4, ea[::4], lb[::4] // 4, eb[::4], strict=True):
                self._joined[(int(a), int(x))], self._joined[(int(b), int(y))] = (int(b), int(y)), (int(a), int(x))
        self._fr = None

    def _mesh0(self):
        from ..thermal.lines import LineMesh

        return LineMesh.uniform(self.heat.N, 0.0, self.turn_length, n=self.segments, p=1)

    # -- the normal stretches
    def _pack_fronts(self, t, per):
        K = max(1, max(len(p) for p in per))
        tab = np.tile(np.array([np.inf, -np.inf, 0.0, 0.0]), (self.nc, K, 1))
        for c, p in enumerate(per):
            for k, row in enumerate(p):
                tab[c, k] = row
        return dict(t=float(t), per=[[tuple(r) for r in p] for p in per], tab=tab)

    def _normal(self, c, z, t):
        fr = self._fr
        if fr is None:
            return None
        if t is None:
            t = self._ctx["t1"] if self._ctx is not None else fr["t"]
        return self._shares(fr["tab"], max(float(t) - fr["t"], 0.0), c, z)

    def _shares(self, tab, dt, c, z):
        """(w, keep) at the points (c, z) for the stretches ``tab`` moved by dt. w: a stretch's step spread over the
        smear, its length kept. keep: 0 within the guard ahead of a moving end, 1 elsewhere. The coarse temperature
        just ahead of a front is an interpolation between a hot and a cold node, not a temperature the conductor
        has: taken at its word it is above current sharing, heats itself and carries the quench along the cable at
        a segment per step (measured: 200 m/s where the fronts run at 25). There the front alone decides."""
        L, s, g = self.turn_length, self.smear, self._guard
        tab = tab[np.asarray(c, int)]
        a0, b0 = tab[..., 0] - tab[..., 2] * dt, tab[..., 1] + tab[..., 3] * dt
        a, b = np.where(a0 <= 0.0, -s, a0), np.where(b0 >= L, L + s, b0)  # a stretch that reaches an end covers it
        zz = np.asarray(z, float)[..., None]
        w = np.clip((zz - a) / s + 0.5, 0.0, 1.0) - np.clip((zz - b) / s + 0.5, 0.0, 1.0)
        near = (b0 > a0) & (((zz < a0) & (zz > a0 - g) & (a0 > 0.0)) | ((zz > b0) & (zz < b0 + g) & (b0 < L)))
        return np.clip(np.where(b0 > a0, w, 0.0).sum(axis=-1), 0.0, 1.0), 1.0 - near.any(axis=-1)

    def _cable_T(self, ls, c, z):
        c, z = np.broadcast_arrays(np.asarray(c, int), np.asarray(z, float))
        ln = 4 * c[..., None] + np.arange(4)
        T = ls["mesh"].eval(ls["coef"], ln, np.broadcast_to(z[..., None], ln.shape))
        return np.maximum((T * self.node_share[c]).sum(axis=-1), self.lines.T_floor)

    def _thresholds(self, I, c, Bm):
        """Current-sharing and critical temperature of the cables c: where the heat sets in, and where it is all of
        the normal state's (to 1 %)."""
        c = np.asarray(c, int)
        one = (np.ones(c.shape), 1.0)

        def cross(frac):
            lo, hi = np.full(c.shape, self.T0), np.full(c.shape, 30.0)
            for _ in range(30):
                m = 0.5 * (lo + hi)
                on = self._joule_at(I, m, c, Bm) > frac * self._joule_at(I, m, c, Bm, one)
                lo, hi = np.where(on, lo, m), np.where(on, m, hi)
            return hi

        return cross(0.0), cross(0.99)

    def _speed(self, I, c, Bm, Bc, Ta, loss):
        """m/s of fronts on the cables c that run into the temperature Ta."""
        c = np.asarray(c, int)
        Tcs, Tc = self._thresholds(I, c, Bm)
        Ts = 0.5 * (Tcs + Tc)
        Ic = np.abs(I[self._wc[c]])
        v = np.zeros(len(c))
        for k in range(len(c)):
            law = self._law_c[c[k]]
            C = float(law.cv(np.array([0.5 * (Ts[k] + Ta[k])]))[0])
            rho = float(self.rho(Ts[k], self.rrr_c[c[k]], Bc[c[k]]))
            kcu = float(law.k(np.array([Ts[k]]), np.array([Bc[c[k]]]))[0]) / law.f_cu
            v[k] = Ic[k] / self._area[c[k]] / C * np.sqrt(rho * kcu / max(Ts[k] - Ta[k], 0.1 * max(Ts[k] - self.T0, 1e-3)))
        f = self.speed_factor
        if callable(f):
            f = np.asarray(f(dict(cable=c, I=Ic, B=Bc[c], T_ahead=Ta, T_cs=Tcs, T_c=Tc, loss=loss[c])), float)
        return f * v

    def _update_fronts(self, fr, ls, I, Bm, Bc, loss, t1):
        """The stretches at t1: moved with their speeds, passed through the joints, merged, joined by the segments
        that have reached current sharing by their temperature; and the speeds for the next step."""
        L, seg, nc = self.turn_length, self._seg, self.nc
        dt = t1 - fr["t"]
        per = [[[a - va * dt, b + vb * dt] for a, b, va, vb in p] for p in fr["per"]]
        zm = (np.arange(self.segments) + 0.5) * seg  # segments warmed to current sharing
        cc = np.repeat(np.arange(nc), self.segments)
        moved = self._pack_fronts(t1, [[[a, b, 0.0, 0.0] for a, b in p] for p in per])["tab"]
        zt = np.tile(zm, nc)
        inside = ((zt[:, None] >= moved[cc][:, :, 0]) & (zt[:, None] <= moved[cc][:, :, 1])).any(axis=1)  # a front is passing it
        on = ((self._joule_at(I, self._cable_T(ls, cc, zt), cc, Bm) > 0) & (self._shares(moved, 0.0, cc, zt)[1] > 0) & ~inside).reshape(nc, -1)
        for c, k in zip(*np.nonzero(on), strict=True):
            per[c].append([zm[k] - 0.5 * seg, zm[k] + 0.5 * seg])
        for c in range(nc):  # through the joints: a stretch that has reached an end starts one in the next half-turn
            for a, b in list(per[c]):
                for end, there in ((0, a <= 0.0), (1, b >= L)):
                    o = self._joined.get((c, end))
                    if there and o is not None:
                        per[o[0]].append([0.0, 1e-3] if o[1] == 0 else [L - 1e-3, L])
        # the temperature a front runs into is read a segment beyond its guard
        out, ends, ahead = [], [], self._guard + seg
        for c in range(nc):
            rows = []
            for a, b in sorted([max(a, 0.0), min(b, L)] for a, b in per[c]):
                if rows and a <= rows[-1][1]:
                    rows[-1][1] = max(rows[-1][1], b)
                else:
                    rows.append([a, b])
            out.append(rows)
            for k, (a, b) in enumerate(rows):
                if a > 0.0:
                    ends.append((c, k, 0, max(a - ahead, 0.0)))
                if b < L:
                    ends.append((c, k, 1, min(b + ahead, L)))
        per = [[[a, b, 0.0, 0.0] for a, b in rows] for rows in out]
        if ends:
            ce = np.array([e[0] for e in ends])
            v = self._speed(I, ce, Bm, Bc, self._cable_T(ls, ce, np.array([e[3] for e in ends])), loss)
            for (c, k, side, _), vk in zip(ends, v, strict=True):
                per[c][k][2 + side] = float(vk)
        return self._pack_fronts(t1, per)

    def _hot(self, T_hot, fr, ls, I, Bm, dt):
        """The hot spots a step on: per cable with a stretch, dT/dt = its normal heat over its own capacity."""
        T = T_hot.copy()
        new = np.flatnonzero(np.isnan(T) & np.array([len(p) > 0 for p in fr["per"]]))
        if len(new):
            mid = np.array([0.5 * (fr["per"][c][0][0] + fr["per"][c][0][1]) for c in new])
            T[new] = self._cable_T(ls, new, mid)
        c = np.flatnonzero(~np.isnan(T))
        if len(c) and dt > 0:
            n = 8
            for _ in range(n):  # midpoint rule in sub-steps: the copper's heat and the capacity are smooth in T
                rate = lambda Tk: self._joule_at(I, Tk, c, Bm, (np.ones(len(c)), 1.0)) / (self._area[c] * np.array([self._law_c[k].cv(np.array([x]))[0] for k, x in zip(c, Tk, strict=True)]))
                T[c] += dt / n * rate(T[c] + 0.5 * dt / n * rate(T[c]))
        return T

    # -- stepping
    def start(self, t=0.0, hot=None):
        spots = [] if hot is None else ([hot] if isinstance(hot, dict) else list(hot))
        per = [[] for _ in range(self.nc)]
        for s in spots:
            z0 = s.get("z", 0.5 * self.turn_length)
            per[int(self._of_coil[s["turn"]])].append([z0 - 0.5 * s["length"], z0 + 0.5 * s["length"], 0.0, 0.0])
        self._fr, self._ctx = self._pack_fronts(t, per), None
        st = super().start(t)
        I, Bm = np.asarray(st["Iw"], float), np.hypot(st["B"][:, 0], st["B"][:, 1])
        Bc, loss = self._cable_B(Bm), np.zeros(self.nc) if self.extra_loss is None else np.asarray(self.extra_loss, float)
        self._fr = self._update_fronts(self._fr, st["lines"], I, Bm, Bc, loss, t)
        return dict(st, fronts=self._fr, T_hot=self._hot(np.full(self.nc, np.nan), self._fr, st["lines"], I, Bm, 0.0))

    def _cable_B(self, Bm):
        n0 = self._n0
        return (np.bincount(self.cable, weights=Bm * self.share, minlength=n0) / np.bincount(self.cable, weights=self.share, minlength=n0))[self._twin]

    def step(self, st, t1, order=2):
        self._fr = st["fronts"]
        new = super().step(st, t1, order)
        I, Bm = np.asarray(new["Iw"], float), np.hypot(new["B"][:, 0], new["B"][:, 1])
        fr = self._update_fronts(self._fr, new["lines"], I, Bm, self._cable_B(Bm), self._ctx["loss"], float(t1))
        T_hot = self._hot(st["T_hot"], fr, new["lines"], 0.5 * (np.asarray(st["Iw"], float) + I), Bm, float(t1) - st["t"])
        self._fr = fr
        return dict(new, fronts=fr, T_hot=T_hot, T_max=float(np.nanmax(np.r_[new["T_max"], T_hot])))
