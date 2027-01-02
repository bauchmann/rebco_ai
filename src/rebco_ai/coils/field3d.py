"""The field ON the conductor of windings in three dimensions, its peak, and the margins on the load line and in
temperature: what ``CrossSection.margins`` is for a cross-section, for conductors wound along the paths of
``coils.paths`` (a coil end, a canted layer, a uni-layer, a cloverleaf, any ``Joined`` path).

    WindingField(parts)       the conductors as bundles of line currents along their paths
      .field(X)               B (T) at any points
      .on_conductor()         B at the middle of every piece of every line, in the conductor's own frame
      .margins()              the same with the fraction of the load line in use, the margin and the temperature margin
      .surface(), .figure()   any of these over the whole winding as a coloured surface, to look at

The model is ROXIE's, in three dimensions: the current is uniform over the conductor and cut into lines (a tape's
sheet into lines across its width, a cable into lines across its width and thickness), each line a polygon along
the path with the path's frame, r + x b + y (t x b). The field of all lines is the closed form of straight
pieces (``kernels.segments``); at a point on a line its own piece is left out, which has no field on its axis.
The screening currents of a tape are not in it: this is the design field. A solved ``Model3D`` gives the field
with them (``field()``).

The margins take the field as proportional to the current of ALL parts together (the load line of the magnet), a
background field (``extra_field``) included, which saturating iron is not.

The self field (DECISIONS D26). A critical-current fit is either raw (Ic against the applied field) or corrected
for the conductor's own field, and what is counted here has to match:

    "none"   for raw fits. A strand: the field of all other lines at its centre. A tape: the field without the
             tape's OWN straight-strip field (the field its lines would make at one another if the tape were
             straight and alone, which is what a short-sample measurement contains); the rest of its winding
             and all other tapes count.
    "own"    for corrected fits. A tape: all lines, the tape's own included (the principal value on the sheet).
             A strand: + mu0 I / (2 pi a) at the strand's radius a, I one strand's current.
    a number a strand: the same at that radius (m); a tape: as "own".

A mismatch with what the fit says of itself warns (``materials.SelfFieldMismatchWarning``)."""

import numpy as np

from ..kernels.segments import segment_B
from .paths import _across, _unit

__all__ = ["WindingField"]


def _layout(c, lines, what):
    """How a conductor's current is cut into lines across its section: dict of ``kind`` ("tape" or "strand"),
    ``x`` and ``y`` (m: along the width b and along t x b, per line), ``edges`` (the width's cell edges, m),
    ``layers`` (lines are numbered layer * cells + cell), ``y_edge`` (per layer, y at the edges) and what the
    margins need of the conductor."""
    stack = getattr(c, "kind", None) == "stack" and getattr(c, "N", None) is not None
    if stack and getattr(c, "mesh", None) is not None:
        raise ValueError(f"{what}: a Stack with a period (L=) is a straight cable with its own mesh; give Stack(tape, N, d)")
    tape = c.conductors["tape"] if stack else c
    if stack or (hasattr(tape, "law") and hasattr(tape, "critical")):
        w = getattr(tape, "width", None)
        if w is None:
            raise ValueError(f"{what}: the tape has no width (Tape(law, width=))")
        N, d = (c.N, c.d) if stack else (1, 0.0)
        nw = 8 if lines is None else int(np.atleast_1d(lines)[0])
        if nw < 1:
            raise ValueError(f"{what}: lines >= 1")
        edges = np.linspace(-0.5 * w, 0.5 * w, nw + 1)
        yl = (np.arange(N) - 0.5 * (N - 1)) * d
        return dict(kind="tape", x=np.tile(0.5 * (edges[:-1] + edges[1:]), N), y=np.repeat(yl, nw), edges=edges, layers=N, y_edge=np.repeat(yl[:, None], nw + 1, axis=1), tape=tape, width=float(w))
    if hasattr(c, "cable") and hasattr(c, "strand_diameter"):  # a row of ROXIE's conductor table
        env, lts = c.cable, dict(jc=c.jc, area_sc=c.area_sc, strands=c.strands, diameter=c.strand_diameter, T=c.T)
    elif hasattr(c, "strand") and hasattr(c, "strands"):
        env, lts = c.envelope, dict(jc=c.strand.jc, area_sc=c.area_sc, strands=c.strands, diameter=c.strand.diameter, T=c.strand.T)
    elif hasattr(c, "jc") and hasattr(c, "diameter"):  # one strand: one line
        return dict(kind="strand", x=np.zeros(1), y=np.zeros(1), edges=np.array([-0.5, 0.5]) * c.diameter, layers=1, y_edge=np.zeros((1, 2)), jc=c.jc, area_sc=c.area_sc, strands=1, diameter=c.diameter, T=c.T)
    else:
        raise NotImplementedError(f"{what}: a {type(c).__name__} is not a conductor this takes (Tape, Stack(tape, N, d), a ROXIE Conductor, StrandCable or Rutherford with an envelope, Strand)")
    if env is None:
        raise ValueError(f"{what}: the cable has no envelope (its width and thickness), so its lines have no place")
    n1, n2 = ((lts["strands"] + 1) // 2, 2 if lts["strands"] > 1 else 1) if lines is None else (int(v) for v in np.broadcast_to(np.atleast_1d(lines), (2,)))
    if n1 < 1 or n2 < 1:
        raise ValueError(f"{what}: lines >= 1")
    ue = np.linspace(0.0, env.width, n1 + 1)
    um = 0.5 * (ue[:-1] + ue[1:])
    lay = (2.0 * np.arange(n2) + 1.0) / n2 - 1.0  # the layers' places in the thickness, -1 .. 1 of half of it
    return dict(kind="strand", x=np.tile(um - 0.5 * env.width, n2), y=(lay[:, None] * env.half(um)[None, :]).ravel(), edges=ue - 0.5 * env.width, layers=n2, y_edge=lay[:, None] * env.half(ue)[None, :], **lts)


def _bisect_log(g, shape, iterations=80):
    """The scale in 1e-6 .. 1e6 at which g, which rises with it, passes zero."""
    a, b = np.full(shape, np.log(1e-6)), np.full(shape, np.log(1e6))
    for _ in range(iterations):
        m = 0.5 * (a + b)
        over = g(np.exp(m)) > 0.0
        a, b = np.where(over, a, m), np.where(over, m, b)
    return np.exp(0.5 * (a + b))


class WindingField:
    """parts: the conductors, each ``dict(path=, conductor=, current=)`` or the three in a tuple.

        path       a path of ``coils`` that gives its line and frame (``Straight``, ``Spline``, ``Route``,
                   ``Joined``, ``CylinderCurve``, ``CCT``, ``CantedCosTheta``, ``CosThetaTurn``, ``BezierStrip``, ...)
        conductor  a ``Tape`` with its width, ``Stack(tape, N, d)`` (the current shared equally between the
                   tapes), a ROXIE ``Conductor``, a ``StrandCable`` or ``Rutherford`` with its envelope, a ``Strand``
        current    A, positive along the path's direction
        T          K, the operating temperature (default: the strand's own; a tape's law is asked with it)
        lines      how many lines: a tape's across its width (default 8); a cable's (across the width, through
                   the thickness), default (half the strands, 2), which makes a line a strand
        name       for the record

    A tape's width, and a cable's, is along the path's b, the stacking and the thickness along t x b; a keystoned
    cable has its thin edge at -b. n_along: pieces along a path (per turn where it has turns).
    extra_field: a function of points (k, 3) -> B (k, 3) in T at these currents, added everywhere (a background
    field, an iron's reaction)."""

    def __init__(self, parts, n_along=200, extra_field=None):
        self.parts, self.extra_field, self.n_along = [], extra_field, int(n_along)
        S0, S1, cur, start = [], [], [], 0
        for k, p in enumerate(parts):
            p = dict(p) if isinstance(p, dict) else dict(zip(("path", "conductor", "current"), p, strict=True))
            what = f"WindingField, part {k}"
            if not hasattr(p["path"], "_line"):
                raise NotImplementedError(f"{what}: a {type(p['path']).__name__} does not give its line and frame (the paths of coils.paths, coils.mandrel, coils.cct and coils.joined do)")
            lay = _layout(p["conductor"], p.get("lines"), what)
            q, r, t, b = p["path"]._line(self.n_along)[:4]
            nrm = np.cross(t, b)
            P = r[:, None, :] + lay["x"][None, :, None] * b[:, None, :] + lay["y"][None, :, None] * nrm[:, None, :]
            tm = _unit(r[1:] - r[:-1])
            bm = _across(tm, 0.5 * (b[:-1] + b[1:]), what)
            ds = np.linalg.norm(r[1:] - r[:-1], axis=1)
            na, ns = len(lay["x"]), len(r) - 1
            geo = dict(q=q, r=r, t=t, b=b, n=nrm, tm=tm, bm=bm, nm=np.cross(tm, bm), s=np.cumsum(ds) - 0.5 * ds, length=float(ds.sum()), shape=(ns, na), slice=slice(start, start + ns * na))
            self.parts.append(dict(p, name=p.get("name", f"part {k}"), layout=lay, current=float(p["current"]), T=p.get("T"), **geo))
            S0.append(P[:-1].reshape(-1, 3))
            S1.append(P[1:].reshape(-1, 3))
            cur.append(np.full(ns * na, float(p["current"]) / na))
            start += ns * na
        if not self.parts:
            raise ValueError("WindingField: no parts")
        self.S0, self.S1, self.I = (np.ascontiguousarray(np.concatenate(v)) for v in (S0, S1, cur))

    @classmethod
    def of(cls, winding, current, T=None, lines=None, **kw):
        """The field of a ``coils.Winding`` at ``current`` (A; one number, or one per path): its paths with what
        is wound on each. Paths that do not give their line (``Pancake``, ``Racetrack``, ``FlaredRacetrack``) and
        cables laid with their own mesh (``Roebel``, ``T2``, ``Helical``) are refused."""
        cur = np.broadcast_to(np.asarray(current, float), (len(winding.paths),))
        return cls([dict(path=p, conductor=c, current=float(i), T=T, lines=lines, name=f"path {k}") for k, (p, c, i) in enumerate(zip(winding.paths, winding.wound, cur, strict=True))], **kw)

    def field(self, X):
        """B (T), (k, 3), at the points X (k, 3) off the conductor's lines."""
        X = np.ascontiguousarray(np.asarray(X, float).reshape(-1, 3))
        B = segment_B(self.S0, self.S1, self.I, X, np.full(len(X), -1, np.int64))
        return B if self.extra_field is None else B + np.asarray(self.extra_field(X), float)

    def _chosen(self, parts):
        ks = list(range(len(self.parts))) if parts is None else [int(k) for k in np.atleast_1d(parts)]
        if any(not 0 <= k < len(self.parts) for k in ks):
            raise ValueError(f"WindingField: parts are numbered 0 .. {len(self.parts) - 1}")
        return ks

    def on_conductor(self, self_field="none", parts=None):
        """The field at the middle of every piece of every line of ``parts`` (None: all; the lines of all parts
        are its sources either way), a dict of arrays, one entry per point, part after part, piece after piece
        along the path, line after line:

        r (k, 3) m; B (k, 3) T; Babs (its size, with a strand's self field where the rule adds one); Bw, Bn, Ba
        (the components along the width b, along t x b, which is the tape's normal, and along the line); part,
        piece, line, layer (the tape of a stack, the layer of a cable); s (m along the path's line).
        ``slices`` and ``shape`` give each part's entries and their (pieces, lines); ``peak`` is dict(B, r, part, s)
        of the largest Babs. self_field: the module's text."""
        own = self_field if isinstance(self_field, str) else "radius"
        if own not in ("none", "own", "radius") or (own == "radius" and not float(self_field) > 0.0):
            raise ValueError('self_field is "none", "own" or a radius in m')
        ks = self._chosen(parts)
        X = np.ascontiguousarray(np.concatenate([0.5 * (self.S0[self.parts[k]["slice"]] + self.S1[self.parts[k]["slice"]]) for k in ks]))
        skip = np.concatenate([np.arange(self.parts[k]["slice"].start, self.parts[k]["slice"].stop) for k in ks]).astype(np.int64)
        B = segment_B(self.S0, self.S1, self.I, X, skip)
        if self.extra_field is not None:
            B = B + np.asarray(self.extra_field(X), float)
        out = {key: [] for key in ("Babs", "Bw", "Bn", "Ba", "part", "piece", "line", "layer", "s")}
        slices, shape, at = {}, {}, 0
        for k in ks:
            p = self.parts[k]
            lay, (ns, na) = p["layout"], p["shape"]
            sl = slice(at, at + ns * na)
            nw = na // lay["layers"]
            Bk = B[sl].reshape(ns, na, 3)
            if lay["kind"] == "tape" and own == "none":  # without the tape's own straight-strip field, which is along its normal
                x = lay["x"][:nw]
                dx = x[:, None] - x[None, :]
                strip = 2e-7 * p["current"] / na * np.where(dx != 0.0, 1.0 / np.where(dx != 0.0, dx, 1.0), 0.0).sum(axis=1)
                Bk = Bk - np.tile(strip, lay["layers"])[None, :, None] * p["nm"][:, None, :]
                B[sl] = Bk.reshape(-1, 3)
            Babs = np.linalg.norm(Bk, axis=2)
            if lay["kind"] == "strand" and own != "none":
                Babs = Babs + 2e-7 * abs(p["current"]) / lay["strands"] / (0.5 * lay["diameter"] if own == "own" else float(self_field))
            for key, v in (("Babs", Babs), ("Bw", np.sum(Bk * p["bm"][:, None, :], axis=2)), ("Bn", np.sum(Bk * p["nm"][:, None, :], axis=2)), ("Ba", np.sum(Bk * p["tm"][:, None, :], axis=2))):
                out[key].append(v.ravel())
            out["part"].append(np.full(ns * na, k))
            out["piece"].append(np.repeat(np.arange(ns), na))
            out["line"].append(np.tile(np.arange(na), ns))
            out["layer"].append(np.tile(np.arange(na) // nw, ns))
            out["s"].append(np.repeat(p["s"], na))
            slices[k], shape[k] = sl, (ns, na)
            at += ns * na
        out = {key: np.concatenate(v) for key, v in out.items()}
        i = int(np.argmax(out["Babs"]))
        return dict(out, r=X, B=B, slices=slices, shape=shape, self_field=self_field, peak=dict(B=float(out["Babs"][i]), r=X[i].copy(), part=int(out["part"][i]), s=float(out["s"][i])))

    def margins(self, self_field="none", parts=None, T_max=95.0):
        """``on_conductor`` and, per point: ``load_line`` (the fraction of the load line in use: the factor by
        which all currents, and the field with them, are to be divided to arrive at the critical surface),
        ``margin`` (1 minus that), ``dT`` (K, the temperature margin at this current and field) and ``fraction``
        (I / Ic at this field and temperature).

        A strand or cable: as ``CrossSection.margins``, per line with the strand's current density and the law
        of ``materials.lts``. A tape: per point with the sheet current density K = I / width against
        Kc(B in the tape's plane, B along its normal, T); and, because a tape shares its current over its width,
        per piece of each tape with its whole current against the integral of Kc over the width:
        ``load_line_tape`` and ``Ic_tape`` (A), repeated for the tape's lines. The tape's is the one a coil's
        critical current is read from; the point values say where on the width the tape is weakest.
        dT of a tape needs its temperature (the part's ``T``) and a law that depends on it, and is searched up to
        ``T_max`` (K): nan without, and nan where the point is over the surface already.
        ``peak`` gains load_line, dT and where each is (``r_load_line``, ``r_dT``)."""
        f = self.on_conductor(self_field, parts)
        k_all = len(f["Babs"])
        res = {key: np.full(k_all, np.nan) for key in ("load_line", "dT", "fraction", "load_line_tape", "Ic_tape")}
        rule = self_field if isinstance(self_field, str) else "radius"
        for k, sl in f["slices"].items():
            p = self.parts[k]
            lay, (ns, na) = p["layout"], p["shape"]
            if lay["kind"] == "strand":
                jc = lay["jc"]
                if jc is None:
                    continue
                from ..materials.lts import check_self_field

                check_self_field(jc, None if rule == "none" else ("strand" if rule == "own" else str(self_field)))
                T = lay["T"] if p["T"] is None else float(p["T"])
                B, J = f["Babs"][sl], np.full(ns * na, abs(p["current"]) / lay["area_sc"])
                res["load_line"][sl] = B / jc.quench_field(B, J, T)
                res["dT"][sl] = jc.tcs(B, J) - T
                res["fraction"][sl] = J / np.maximum(jc(np.maximum(B, 1e-3), np.full(B.shape, T)), 1e-300)
                continue
            from ..conductors.sheet import warn_self_field

            tape, T = lay["tape"], p["T"]
            warn_self_field(tape.law, rule != "none")
            nw = na // lay["layers"]
            K = abs(p["current"]) / lay["layers"] / lay["width"]
            Bn = f["Bn"][sl]
            Bt = np.hypot(f["Bw"][sl], f["Ba"][sl])
            Tarr = None if T is None else np.full(Bn.shape, float(T))
            kc = lambda scale, temp=Tarr, Bt=Bt, Bn=Bn, tape=tape: np.asarray(tape.critical(Bt / scale, Bn / scale, temp), float) * np.ones(Bn.shape)
            kc1 = kc(1.0)
            res["fraction"][sl] = K / np.where(kc1 > 0.0, kc1, np.nan)
            lam = _bisect_log(lambda s, kc=kc, K=K: s * kc(s) - K, Bn.shape)
            res["load_line"][sl] = np.where(K == 0.0, 0.0, np.where(kc1 > 0.0, lam, np.inf))
            dw = lay["width"] / nw
            whole = lambda s, kc=kc, shape=(ns, lay["layers"], nw), dw=dw: (kc(np.repeat(s, shape[2], axis=1).ravel()).reshape(shape) * dw).sum(axis=2)
            I_tape = K * lay["width"]
            lam_t = _bisect_log(lambda s, whole=whole, I_tape=I_tape: s * whole(s) - I_tape, (ns, lay["layers"]))
            res["load_line_tape"][sl] = np.repeat(lam_t, nw, axis=1).ravel() if I_tape > 0.0 else 0.0
            res["Ic_tape"][sl] = np.repeat(whole(np.ones((ns, lay["layers"]))), nw, axis=1).ravel()
            if T is not None and float(T_max) > float(T):
                kT = lambda temp, Bt=Bt, Bn=Bn, tape=tape: np.asarray(tape.critical(Bt, Bn, temp), float) * np.ones(Bn.shape)
                lo, hi = np.full(Bn.shape, float(T)), np.full(Bn.shape, float(T_max))
                depends = np.any(kT(lo + 1e-3 * (hi - lo)) != kc1)
                ok = (kc1 > K) & (kT(hi) < K) & depends
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    above = kT(mid) > K
                    lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
                res["dT"][sl] = np.where(ok, 0.5 * (lo + hi) - float(T), np.nan)
        res["margin"] = 1.0 - res["load_line"]
        peak = dict(f["peak"])
        if np.any(np.isfinite(res["load_line"])):
            i = int(np.nanargmax(res["load_line"]))
            peak.update(load_line=float(res["load_line"][i]), r_load_line=f["r"][i].copy(), part_load_line=int(f["part"][i]))
        if np.any(np.isfinite(res["dT"])):
            i = int(np.nanargmin(res["dT"]))
            peak.update(dT=float(res["dT"][i]), r_dT=f["r"][i].copy(), part_dT=int(f["part"][i]))
        return dict(f, **res, peak=peak)

    def tape_margins(self, criterion="self-consistent", share="tape", self_field="none", T_max=95.0, reach=None, dense=3000):
        """The critical current and the margins of the tapes where the current is free to move
        (``coils.shared``, DECISIONS D90): ``on_conductor`` of all parts and, per point, the entries of
        ``coils.shared.KEYS`` (fraction, Ic, dI, load_line, margin, dT, T_cs, B_factor, dB, dh; K, Kc, use),
        nan on the parts that are not tapes (``margins`` has those), and ``units``. B and its components are the
        field the numbers were taken in: for "self-consistent" that of the shared state.

        criterion: "self-consistent" (the shared state in its own field), "shared" (the shared state in the design
            field), "uniform" (a uniform current, the worst point decides, as for LTS), "perpendicular" (the
            same with the field along the tape's normal alone).
        share: what shares its current at every place along the path: "tape" (each tape its own; the tapes of a
            stack carry equal currents) or "cable" (the tapes of a stack share the cable's). Along the path
            every place stands for itself: the tapes are taken to exchange current wherever they need to, so a
            unit is one tape, or one cable, in one piece of the path.
        reach (m; default one tape width) and dense: ``coils.shared.near_operator``.
        ``peak`` gains the winding's limits: the largest fraction and load_line, the least dT, dI, dB, dh."""
        from . import shared

        if share not in ("tape", "cable"):
            raise ValueError('share is "tape" or "cable"')
        f = self.on_conductor(self_field)
        tapes = [k for k, p in enumerate(self.parts) if p["layout"]["kind"] == "tape"]
        if not tapes:
            raise ValueError("WindingField.tape_margins: no part is a tape or a stack of tapes (margins() has the strands)")
        none = isinstance(self_field, str) and self_field == "none"
        gidx, fidx, normal, dw, unit, I_u, sg_u, T_u, spans, cor, at, nu = [], [], [], [], [], [], [], [], [], [], 0, 0
        across, along = [], []
        for k in tapes:
            p = self.parts[k]
            lay, (ns, na) = p["layout"], p["shape"]
            from ..conductors.sheet import warn_self_field

            warn_self_field(lay["tape"].law, not none)
            L = lay["layers"]
            nw = na // L
            gidx.append(np.arange(p["slice"].start, p["slice"].stop))
            fidx.append(np.arange(f["slices"][k].start, f["slices"][k].stop))
            normal.append(np.repeat(p["nm"], na, axis=0))
            across.append(np.repeat(p["bm"], na, axis=0))
            along.append(np.repeat(p["tm"], na, axis=0))
            dw.append(np.full(ns * na, lay["width"] / nw))
            piece, layer = np.repeat(np.arange(ns), na), np.tile(np.arange(na) // nw, ns)
            per = L if share == "tape" else 1
            unit.append(nu + piece * per + (layer if share == "tape" else 0))
            I_u.append(np.full(ns * per, abs(p["current"]) / per))
            sg_u.append(np.full(ns * per, np.sign(p["current"])))
            T_u.append(np.full(ns * per, np.nan if p["T"] is None else float(p["T"])))
            spans.append((k, slice(at, at + ns * na), slice(nu, nu + ns * per)))
            if none:  # without the tape's own straight-strip field, as ``on_conductor`` takes it out
                i, j = (v.ravel() for v in np.nonzero(~np.eye(nw, dtype=bool)))
                base = at + (np.arange(ns)[:, None] * na + np.arange(L)[None, :] * nw).ravel()
                ii, jj = (base[:, None] + i[None, :]).ravel(), (base[:, None] + j[None, :]).ravel()
                x = lay["x"][:nw]
                cor.append((ii, jj, (-2e-7 / (x[i] - x[j]))[None, :, None].repeat(ns * L, axis=0).reshape(-1, 1) * np.repeat(np.repeat(p["nm"], L, axis=0), len(i), axis=0)))
            at, nu = at + ns * na, nu + ns * per
        gidx, fidx = np.concatenate(gidx), np.concatenate(fidx)
        S0, S1 = np.ascontiguousarray(self.S0[gidx]), np.ascontiguousarray(self.S1[gidx])
        X = np.ascontiguousarray(0.5 * (S0 + S1))
        if reach is None:
            reach = max(self.parts[k]["layout"]["width"] for k in tapes)
        G = shared.near_operator(X, [(X, lambda ii, jj: shared.segment_pairs(S0, S1, X, ii, jj), True)], reach, dense, tuple(np.concatenate(v) for v in zip(*cor, strict=True)) if cor else None)

        def kc(Bt, Bn, T):
            out = np.empty(len(Bt))
            for k, sl, _ in spans:
                out[sl] = np.asarray(self.parts[k]["layout"]["tape"].critical(Bt[sl], Bn[sl], None if self.parts[k]["T"] is None else T[sl]), float)
            return out

        def enthalpy(T):
            out = np.full(len(T), np.nan)
            for k, _, ul in spans:
                layup = getattr(self.parts[k]["layout"]["tape"], "layup", None)
                if layup is not None:
                    out[ul] = np.asarray(layup.h(T[ul]), float)
            return out

        model = shared.SharedCurrent(G, f["B"][fidx], np.concatenate(normal), np.concatenate(dw), np.concatenate(unit), np.concatenate(I_u), np.concatenate(sg_u), kc, np.concatenate(T_u), enthalpy)
        m = model.margins(criterion, T_max)
        res = dict(f, B=f["B"].copy(), **{key: f[key].copy() for key in ("Babs", "Bw", "Bn", "Ba")})
        res["B"][fidx] = m["B"]  # the field the numbers were taken in: the shared state's for "self-consistent"
        for key, e in (("Bw", np.concatenate(across)), ("Bn", model.normal), ("Ba", np.concatenate(along))):
            res[key][fidx] = np.sum(m["B"] * e, axis=1)
        res["Babs"][fidx] = np.linalg.norm(m["B"], axis=1)
        for key in shared.KEYS:
            res[key] = np.full(len(f["Babs"]), np.nan)
            res[key][fidx] = m[key]
        u = m["units"]
        lim = lambda v, worst: float(worst(v[np.isfinite(v)])) if np.any(np.isfinite(v)) else float("nan")
        res["peak"] = dict(f["peak"], fraction=lim(u["fraction"], np.max), load_line=lim(u["load_line"], np.max), dT=lim(u["dT"], np.min), dI=lim(u["dI"], np.min), dB=lim(u["dB"], np.min), dh=lim(u["dh"], np.min))
        return dict(res, units=u, criterion=criterion, share=share, lines=len(X), operator=dict(dense=G.dense, pairs=G.pairs, megabytes=G.megabytes(), reach=float(reach)), iterations=m["iterations"])

    def surface(self, result, what="Babs"):
        """The winding as a surface with one value per triangle, for any viewer: (nodes (n, 3), triangles (m, 3),
        values (m,)). result: what ``on_conductor`` or ``margins`` returned (of all parts or of some); what: one
        of its per-point entries ("Babs", "Bn", "load_line", "margin", "dT", "load_line_tape", ...). Every tape of
        a stack and every layer of a cable is a ribbon along the path, its cells the lines' pieces."""
        if what not in result or np.ndim(result[what]) != 1 or len(result[what]) != len(result["Babs"]):
            raise ValueError(f"surface: '{what}' is not one of the result's per-point entries")
        nodes, tris, vals, at = [], [], [], 0
        for k, sl in result["slices"].items():
            p = self.parts[k]
            lay, (ns, na) = p["layout"], p["shape"]
            nw = na // lay["layers"]
            v = result[what][sl].reshape(ns, lay["layers"], nw)
            i, c = np.meshgrid(np.arange(ns), np.arange(nw), indexing="ij")
            for j in range(lay["layers"]):
                P = p["r"][:, None, :] + lay["edges"][None, :, None] * p["b"][:, None, :] + lay["y_edge"][j][None, :, None] * p["n"][:, None, :]
                a = at + i * (nw + 1) + c  # the node of piece i, edge c
                quad = np.stack([a, a + 1, a + nw + 2, a + nw + 1], axis=-1).reshape(-1, 4)
                nodes.append(P.reshape(-1, 3))
                tris.append(np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]))
                vals.append(np.tile(v[:, j, :].ravel(), 2))
                at += (ns + 1) * (nw + 1)
        return np.concatenate(nodes), np.concatenate(tris), np.concatenate(vals)

    def figure(self, result, what="Babs", title=None, colorscale="Turbo"):
        """``surface`` as a plotly figure (``post.report.Report.add_figure`` takes it; ``.write_html(path)`` writes
        a page to turn and zoom)."""
        import plotly.graph_objects as go

        X, tri, v = self.surface(result, what)
        unit = dict(Babs="T", Bw="T", Bn="T", Ba="T", dT="K", T_cs="K", Ic_tape="A", Ic="A", dI="A", dB="T", dh="J/m^3", K="A/m", Kc="A/m").get(what, "")
        fig = go.Figure(go.Mesh3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], intensity=v, intensitymode="cell", colorscale=colorscale, colorbar=dict(title=f"{what} ({unit})" if unit else what), flatshading=True))
        fig.update_layout(title=title or f"{what} on the conductor", scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z (m)"), margin=dict(l=0, r=0, t=40, b=0))
        return fig

    def info(self):
        return dict(type="WindingField", n_along=self.n_along, segments=len(self.S0), parts=[dict(name=p["name"], path=p["path"].info(), conductor=type(p["conductor"]).__name__, current_A=p["current"], T_K=p["T"],
                                                                                                 lines=int(p["shape"][1]), pieces=int(p["shape"][0]), length_m=p["length"]) for p in self.parts])  # fmt: skip
