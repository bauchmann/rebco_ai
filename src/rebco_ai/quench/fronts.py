"""The reduced quench model along the magnet (docs/dev/QUENCH_REDUCED_MODEL.md): ``QuenchAlong`` on a fixed coarse
mesh along z, with the quench fronts tracked instead of resolved.

A front along a cable is a few millimetres wide, and resolving it is what the full model spends its unknowns and
its time steps on. Here every line has the same few linear elements (segments of centimetres to decimetres),
integrated at their ends so that no temperature undershoots, and each cable carries a list of normal stretches [a, b] whose ends move with a front speed that is given: the
adiabatic formula times a factor, which is what small runs of the full model calibrate. Inside a stretch the
conductor's heat is that of the normal state whatever the coarse temperature says; outside it is the
current-sharing heat at the coarse temperature, so a segment that is warmed to current sharing through the
insulation, under a heater or by the coupling losses turns normal by itself and then starts fronts of its own.
Fields, circuit, heaters, heat balance, solver and time-step control are ``QuenchAlong``'s, unchanged: this class
adds no stepper and no solver, only the stretches and their speeds.
"""

from __future__ import annotations

import itertools

import numpy as np

from .along import QuenchAlong

__all__ = ["QuenchFronts"]


class QuenchFronts(QuenchAlong):
    """sd and the keywords of ``QuenchAlong`` (its ``p_max`` and ``h_min`` have no effect), and:

    segments      elements along a half-turn (all lines; linear, fixed). Under heaters with a ``pattern`` the ends
                  of the heated sections are nodes as well, on every line, and what lies between them is cut into
                  elements no longer than a half-turn over ``segments``. None (the default): elements no longer than
                  an eighth of the half-turn and a quarter of the shortest heated section. The integrals are taken at
                  the nodes (``Lines(nodal=True)``), so the node at a section's end also has to warm half of the cold
                  element beside it: with that element as long as the section a dipole's cables turned normal 3 to 4 ms
                  late, with a quarter of it at the full model's time (QUENCH_REDUCED_MODEL.md 6e)
    speed_factor  the front speed over the adiabatic formula's: a number, or callable(dict(cable, I, B, T_ahead,
                  T_cs, T_c, loss)) -> array, the arrays per front (cable: of the heat model; I: A in the cable; B: T,
                  the cable's mean; T_ahead: K three segments ahead of the front, beyond its own heat; loss: W/m of heat input from the field
                  model and ``extra_loss``). Calibrate it with small runs of ``QuenchAlong`` on the same conductor
                  (0.55 to 0.76 on the invented coil of the tests, QUENCH_REDUCED_MODEL.md 3b; 0.42 to 0.77 on a
                  dipole at 1.9 K, rising with the current and with T_ahead: 6e has a form that fits it to 4 %)
    smear         m over which a front's step in the heat is spread so that the coarse quadrature sees it (default:
                  a segment); the normal length is kept exactly
    lumps         None: the cross-section of ``QuenchAlong`` (four lines per cable, ``n_layer`` elements through the
                  insulation per node of a face). A number m: the reduced cross-section, one line per cable, one per
                  piece of heater strip, and m lumps through the insulation of each pair of cables that face each
                  other and of each cable under a strip (a lump holds its slice's heat capacity at the slice's
                  middle; m = 0: one conductance, half the capacity to each side). Not ``n_layer``'s discretisation:
                  on the invented coil 3 lumps give the delay through the insulation to 1 % turn to turn and 7 %
                  under a heater, where 3 elements are 8 and 18 % early (QUENCH_REDUCED_MODEL.md 3c)
    conductance_factor  with ``lumps``: on the conductances through the insulation. A number, or {interface name:
                  number or callable} with the names "turn to turn", "block to block", "heater to coil" (absent: 1).
                  A callable gets dict(a, b, I, B, loss, power, P0), arrays per pair of facing lines: the two
                  cables (-1: a strip), A, T and W/m as means over the pair's cables at the start of the step, and
                  the strip's power density now and at its start (W/m^2; 0 between cables), and returns the
                  factors. Calibrate it with small runs of ``StrandQuench`` with the insulation resolved: with one
                  lump 0.65 to 1.0 turn to turn and 0.36 to 0.78 under a heater on the invented coil

    The formula: v = J / C * sqrt(rho k / (T_s - T_ahead)) with J the current over the bare cable's area, C its
    heat capacity at the mean of T_s and T_ahead, rho k of its copper at T_s, and T_s the mean of current-sharing
    and critical temperature.

    ``start(hot=dict(turn, length, z))`` starts with a normal stretch (no heat is put in: the stretch heats
    itself). The states carry ``fronts`` (per cable its stretches: a, b and the two speeds, m and m/s) and ``T_hot``
    (K per cable: the adiabatic temperature of the place that turned normal first, from the cable's own heat since
    then; NaN before). The coarse temperature of a segment is its mean and is below the hot spot."""

    def __init__(self, sd, segments=None, speed_factor=1.0, smear=None, lumps=None, conductance_factor=1.0, **kw):
        lines = {"nodal": True, **(kw.pop("lines", None) or {}), "moving": False}
        self.lumps, self.conductance_factor = None if lumps is None else int(lumps), conductance_factor
        super().__init__(sd, **dict(kw, lines=lines))
        if segments is None:
            segments = max(8, *(int(np.ceil(4.0 * self.turn_length / pat[0] - 1e-9)) for pat in self._pattern if pat is not None), 0)
        self.segments, self.speed_factor = int(segments), speed_factor
        self._adapt_z = False
        L, z = self.turn_length, [np.array([0.0, self.turn_length])]
        for pat in self._pattern:
            if pat is not None:
                k = np.arange(np.floor(-pat[2] / pat[1]) - 1, np.ceil((L - pat[2]) / pat[1]) + 1)
                z.append(np.r_[pat[2] + k * pat[1], pat[2] + k * pat[1] + pat[0]])
        z = np.unique(np.concatenate(z))
        z = z[(z >= 0.0) & (z <= L)]
        z = z[np.r_[True, np.diff(z) > 1e-9 * L]]
        self._edges = z  # the ends of the heated sections (and of the half-turn)
        self._zn = np.concatenate([np.linspace(a, b, int(np.ceil((b - a) / (L / self.segments) - 1e-9)) + 1)[:-1] for a, b in itertools.pairwise(z)] + [[L]])
        self._zm, self._hw = 0.5 * (self._zn[1:] + self._zn[:-1]), 0.5 * np.diff(self._zn)
        self._seg = float(2.0 * self._hw.max())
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
            k = self._cable_lines.shape[1]
            for a, x, b, y in zip(self._line_cable[la[::k]], ea[::k], self._line_cable[lb[::k]], eb[::k], strict=True):
                self._joined[(int(a), int(x))], self._joined[(int(b), int(y))] = (int(b), int(y)), (int(a), int(x))
        self._fr = None

    def _mesh0(self):
        from ..thermal.lines import LineMesh

        z, N = self._zn, self._nl
        n = len(z) - 1
        brk = np.zeros((N, n), bool)  # a strip's lines jump at the ends of its heated sections, as in ``QuenchAlong``
        for pat, cut in zip(self._pattern, self._heater_cut, strict=True):
            if pat is not None and len(cut):
                x = np.mod(z[:-1] - pat[2], pat[1])
                at = (np.minimum(x, pat[1] - x) < 1e-9 * self.turn_length) | (np.abs(x - pat[0]) < 1e-9 * self.turn_length)
                at[0] = False
                brk[np.asarray(cut, int)] |= at
        return LineMesh(np.repeat(np.arange(N), n), np.tile(z[:-1], N), np.tile(z[1:], N), np.ones(n * N, int), np.zeros(n * N, int), np.zeros(n * N, np.int64), N, 0.0, self.turn_length,
                        brk=brk.ravel() if brk.any() else None)  # fmt: skip

    # -- the reduced cross-section
    def _section(self):
        if self.lumps is None:
            return super()._section()
        from ..thermal.lines import robin_lines

        heat, nc, m, ncb = self.heat, self.nc, self.lumps, self.n_cable_blocks
        tri = lambda a, b, c: 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        area = np.array([tri(*t.corners()[[0, 1, 2]]) + tri(*t.corners()[[0, 2, 3]]) for t in self._full])
        line = np.full(heat.N, -1)  # of each node of the heat model that has one: its cable or its piece of strip
        line[: 4 * nc] = np.arange(4 * nc) // 4
        n, cap, along, strips = nc, [], [], []
        for b in heat.blocks[:ncb]:
            ks = np.unique(b.el[:, 0] // 4)
            cap.append((ks, area[ks], b.law))
            along.append((ks, area[ks], b.law))
        for h, b in zip(self.heaters, heat.blocks[ncb:], strict=True):
            length = h["share"][h["nodes"]].sum(axis=1)  # m of strip on each covered cable
            ln = n + np.arange(len(length))
            n += len(length)
            line[h["nodes"]] = ln[:, None]
            cap.append((ln, b.weight * length, b.law))
            strips.append((ln, length))
        cut, edges, pairs, hk = [list(ln) for ln, _ in strips], [], [], 0
        for f in self.interfaces:
            t, law = f.layer
            key, inv = np.unique(np.column_stack([line[f.na[:, 0]], line[f.nb[:, 0]]]), axis=0, return_inverse=True)
            heater = hk if f.name == "heater to coil" else -1
            hk += heater >= 0
            for (i, j), w in zip(key, np.bincount(inv.ravel(), weights=f.area, minlength=len(key)), strict=True):
                p = len(pairs)
                pairs.append((f.name, int(i), int(j), heater))
                if m == 0:
                    cap.append(([i, j], [0.5 * w * t] * 2, law))
                    edges.append((i, j, w / t, p, law))
                    continue
                d, prev = t / m, i
                for k in range(m):
                    cap.append(([n], [w * d], law))
                    edges.append((prev, n, w / (0.5 * d if k == 0 else d), p, law))
                    if heater >= 0:
                        cut[heater].append(n)
                    prev, n = n, n + 1
                edges.append((prev, j, w / (0.5 * d), p, law))
        N = n

        def weights(rows):
            out = {}
            for ln, w, law in rows:
                np.add.at(out.setdefault(id(law), (np.zeros(N), law))[0], np.asarray(ln, int), w)
            return list(out.values())

        cap, along = weights(cap), weights(along)
        Bl = np.zeros(N)  # the cables' field, for the copper's conductivity
        self._pairs = pairs
        self._gf = np.ones(len(pairs))
        self._factors(None)

        def enthalpy(T, ln):
            H, c = np.zeros(np.shape(T)), np.zeros(np.shape(T))
            for w, law in cap:
                ww = w[ln]
                on = ww > 0
                if np.any(on):
                    H[on] += ww[on] * law.h(T[on])
                    c[on] += ww[on] * law.cv(T[on])
            return H, c

        def conduct(T, ln):
            kap = np.zeros(np.shape(T))
            for w, law in along:
                ww = w[ln]
                on = ww > 0
                if np.any(on):
                    kap[on] += ww[on] * law.k(T[on], Bl[ln[on]])
            return kap

        one = np.array([[1.0, -1.0], [-1.0, 1.0]])
        couplings = []
        for law in {id(e[4]): e[4] for e in edges}.values():
            es = [e for e in edges if e[4] is law]
            c, p = np.array([e[2] for e in es]), np.array([e[3] for e in es])
            couplings.append((np.array([[e[0], e[1]] for e in es]), lambda Tn, j, c=c, p=p, law=law: (self._gf[p[j]] * c[j] * law.k(Tn.mean(axis=1)))[:, None, None] * one, "mean"))
        rob = []
        for r in heat.robin:
            a = np.zeros(N)
            np.add.at(a, line[r.nodes], np.broadcast_to(r.area, r.nodes.shape))
            rob.append((a, r.h, r.T_ext))
        share = []
        for ln, length in strips:
            w = np.zeros(N)
            w[ln] = length
            share.append(w)
        return dict(N=N, enthalpy=enthalpy, conduct=conduct, couplings=couplings, robin=robin_lines(rob), cable_lines=np.arange(nc)[:, None], share=np.ones((nc, 1)),
                    set_B=lambda Bc: Bl.__setitem__(slice(0, nc), Bc), heater_share=share, heater_lines=[ln for ln, _ in strips], heater_cut=[np.array(c, int) for c in cut])  # fmt: skip

    def _factors(self, x):
        """The conductance factors of the pairs; x None: before the first step (a callable's are one until then),
        else dict(I, B, loss per cable, t)."""
        spec = self.conductance_factor
        names = sorted({p[0] for p in self._pairs})
        for nm in names:
            f = spec.get(nm, 1.0) if isinstance(spec, dict) else spec
            ix = np.array([k for k, p in enumerate(self._pairs) if p[0] == nm])
            if not callable(f):
                self._gf[ix] = float(f)
            elif x is not None:
                a, b = (np.array([self._pairs[k][s] for k in ix]) for s in (1, 2))
                a, b = np.where(a < self.nc, a, -1), np.where(b < self.nc, b, -1)
                hk = np.array([self._pairs[k][3] for k in ix])
                mean = lambda v, a=a, b=b: np.where(a < 0, v[b], np.where(b < 0, v[a], 0.5 * (v[a] + v[b])))
                pw, P0 = np.r_[self.heater_power(x["t"]), 0.0], np.r_[[h["P0"] for h in self.heaters], 0.0]
                self._gf[ix] = np.asarray(f(dict(a=a, b=b, I=mean(x["I"]), B=mean(x["B"]), loss=mean(x["loss"]), power=pw[hk], P0=P0[hk])), float)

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
        ln = self._cable_lines[c]
        T = ls["mesh"].eval(ls["coef"], ln, np.broadcast_to(z[..., None], ln.shape))
        return np.maximum((T * self._share_line[ln]).sum(axis=-1), self.lines.T_floor)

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
            kcu = float(law.k_metal(np.array([Ts[k]]), np.array([Bc[c[k]]]))[0])
            v[k] = Ic[k] / self._area[c[k]] / C * np.sqrt(rho * kcu / max(Ts[k] - Ta[k], 0.1 * max(Ts[k] - self.T0, 1e-3)))
        f = self.speed_factor
        if callable(f):
            f = np.asarray(f(dict(cable=c, I=Ic, B=Bc[c], T_ahead=Ta, T_cs=Tcs, T_c=Tc, loss=loss[c])), float)
        return f * v

    def _update_fronts(self, fr, ls, I, Bm, Bc, loss, t1):
        """The stretches at t1: moved with their speeds, passed through the joints, merged, joined by the segments
        that have reached current sharing by their temperature; and the speeds for the next step."""
        L, seg, nc = self.turn_length, self._seg, self.nc
        ns = len(self._zm)
        dt = t1 - fr["t"]
        per = [[[a - va * dt, b + vb * dt] for a, b, va, vb in p] for p in fr["per"]]
        zm, hw = self._zm, self._hw  # segments warmed to current sharing
        cc = np.repeat(np.arange(nc), ns)
        moved = self._pack_fronts(t1, [[[a, b, 0.0, 0.0] for a, b in p] for p in per])["tab"]
        zt = np.tile(zm, nc)
        inside = ((zt[:, None] >= moved[cc][:, :, 0]) & (zt[:, None] <= moved[cc][:, :, 1])).any(axis=1)  # a front is passing it
        on = ((self._joule_at(I, self._cable_T(ls, cc, zt), cc, Bm) > 0) & (self._shares(moved, 0.0, cc, zt)[1] > 0) & ~inside).reshape(nc, -1)
        for c, k in zip(*np.nonzero(on), strict=True):
            per[c].append([zm[k] - hw[k], zm[k] + hw[k]])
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
            # The midpoint rule in sub-steps on the ENTHALPY (0.122.24, ALGORITHMS dup. 36): h' = p(T(h)), the heat per
            # volume, with T(h) the law's exact inverse, as ``quench.sheets2d.Adiabatic`` does. Until 0.122.23 the
            # rule ran on T, T' = p / cv(T), and the capacity, which rises a thousandfold between 4 and 100 K, was
            # what it integrated badly: on a cable of the invented coil at 9 kA, 4.2 K to 174 K in 0.2 s, with these
            # 8 sub-steps the error was -0.04, -0.66, -12.9 K at steps of 0.5, 2, 10 ms, against -8e-5, -1.2e-3,
            # -0.03 K on the enthalpy; one sub-step on the enthalpy (-0.07 K at 2 ms) is better than eight on T.
            n = 8
            laws = [self._law_c[k] for k in c]
            T_of = lambda h: np.array([float(lw.T_of_h(np.array([x]))[0]) for lw, x in zip(laws, h, strict=True)])
            p = lambda Tk: self._joule_at(I, Tk, c, Bm, (np.ones(len(c)), 1.0)) / self._area[c]
            h = np.array([float(lw.h(np.array([x]))[0]) for lw, x in zip(laws, T[c], strict=True)])
            for _ in range(n):
                h = h + dt / n * p(T_of(h + 0.5 * dt / n * p(T_of(h))))
            T[c] = T_of(h)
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
        if self.lumps is not None:
            I0, B0 = np.asarray(st["Iw"], float), self._cable_B(np.hypot(st["B"][:, 0], st["B"][:, 1]))
            loss = self._ctx["loss"] if self._ctx is not None else (np.zeros(self.nc) if self.extra_loss is None else np.asarray(self.extra_loss, float))
            self._factors(dict(I=np.abs(I0[self._wc]), B=B0, loss=loss, t=float(t1)))
        new = super().step(st, t1, order)
        I, Bm = np.asarray(new["Iw"], float), np.hypot(new["B"][:, 0], new["B"][:, 1])
        fr = self._update_fronts(self._fr, new["lines"], I, Bm, self._cable_B(Bm), self._ctx["loss"], float(t1))
        T_hot = self._hot(st["T_hot"], fr, new["lines"], 0.5 * (np.asarray(st["Iw"], float) + I), Bm, float(t1) - st["t"])
        self._fr = fr
        return dict(new, fronts=fr, T_hot=T_hot, T_max=float(np.nanmax(np.r_[new["T_max"], T_hot])))
