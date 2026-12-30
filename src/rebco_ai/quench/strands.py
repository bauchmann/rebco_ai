"""Quench of a coil of Rutherford cables in the cross-section: the strand model's fields and a network's currents
(``em2d.strands``, ``circuits``) with the heat-conduction model (``thermal.fem``, ``thermal.interface``).

One slice of the magnet, per metre, of the length the circuit is given: every cable is quenched along all of it (the
first of the three steps in ``docs/dev/LTS_QUENCH.md``; propagation along the magnet is the second).

Heat: the toolkit's heat model, as for REBCO. Every cable is a block of two triangles on its bare trapezoid, with the
cable's copper and superconductor as one medium (``CableLaw``; the copper conducts inside the cable). Between two
cables that face each other lies a ``thermal.interface.Interface`` over the facing edges (``edge_edge``, which
integrates their overlap exactly): the insulation of both cables and whatever is between, resolved through its
thickness (``n_layer``) with its own heat capacity. Turn to turn the layer is twice the insulation of the broad face;
between blocks it is the distance found. A symmetry line needs nothing: no heat crosses it.

Electricity: a point of the strand model carries its share of its winding's current. Where that exceeds what its
superconductor carries at the point's field and the cable's temperature, the rest is in the copper, with a field E along
the conductor (``current_sharing``). The cable's heat is the sum of E I over its points, and a winding's resistance is
that heat over its current squared, times the length and the number of symmetric copies.

Coupling: the two sides share the time step and are iterated until the cables' temperatures stop changing (the scheme of
``quench.sheets2d``): the field step sees the windings' resistances at the present temperatures, and their dependence on
the current exactly; the heat step sees the Joule heat as a function of its own temperatures and the coupling losses of
the field step. The temperatures also enter the persistent currents (the filaments' critical current: the
magnetisation dies as a cable warms) and the interfilament time constant where it was given through the copper's
resistivity (``Coil.dynamics(filament_twist=...)``); both are updated between the iterations of a step.
Both steps are second order where asked (variable-step BDF2), the first of a run implicit Euler.
Not in this version: helium in the cable, a bath on the coil itself, and the heat capacity of insulation that faces
neither another cable nor a heater.
"""

import numpy as np

from ..conductors.parallel import parallel_law
from ..conductors.strand import Strand
from ..linalg.fixedpoint import alternate
from ..materials import cryo
from ..materials.provenance import Source
from ..materials.thermal import SS316, Law, Mixture
from ..thermal.fem import Block, HeatModel, Robin
from ..thermal.interface import Interface, edge_edge

__all__ = ["CableLaw", "StrandQuench", "current_sharing", "miits"]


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
    # the one parallel law of the package (``conductors.parallel``; 60 bisections of its own until 0.122.12)
    E, dE, _ = parallel_law(I, Ic, 1.0 / r, n, Ec)
    return np.where(Ic > 0, E, r * I), np.where(Ic > 0, dE, r)  # r I as it was written, to the last bit, with no superconductor


def miits(A_cu, A_sc, B, T, rrr=100.0, superconductor="nbti", sources=None):
    """The integral of I^2 dt (A^2 s) that takes an adiabatic cable from T[0] to each of the temperatures T (K, rising)
    at the field B (T): A_cu times the integral of C(T) / rho(T, B) dT, with C the heat capacity per metre of its copper
    (A_cu, m^2) and superconductor (A_sc, normal state) and rho the copper's resistivity. The classical hot-spot
    curve: read the temperature at the MIITs of a discharge. Fits: ``materials.cryo`` (sources as ``StrandQuench``)."""
    src = sources or {}
    law = lambda m, p: cryo.fit(m, p, src.get((m, p)))
    T = np.asarray(T, float)
    Tq = np.geomspace(T[0], T[-1], 4001)
    f = (A_cu * law("copper", "cv")(Tq) + A_sc * law(superconductor, "cv")(Tq, 0.0, superconducting=False)) * A_cu / law("copper", "rho")(Tq, rrr, B)
    return np.interp(T, Tq, np.r_[0.0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(Tq))])


def named_sources(conductors):
    """The material fits that the conductors of a coil name (``Conductor.sources``), as one dict: the union, so that
    a coil of an Nb3Sn and an Nb-Ti conductor on the same copper has both superconductors' fits; a conductor that
    names none (a winding added by hand) follows the others. Raises where two conductors name different sources
    for the same material and property: the model has one resistivity for all its copper."""
    out = {}
    for c in conductors:
        for key, source in (getattr(c, "sources", None) or {}).items():
            if out.setdefault(key, source) != source:
                raise ValueError(f"the coil's conductors name two fits for {key}: {out[key]!r} and {source!r} (Conductor.sources); give sources= for the model")
    return out


class CableLaw(Mixture):
    """A Rutherford cable as one medium over its bare cross-section: parts = [(volumetric heat capacity cv(T), share
    of the cross-section)] and the copper's share and conductivity k(T, RRR, B) for conduction inside the cable.
    The shares need not sum to one: the rest is void (or its filling, as one more part). ``materials.thermal.Mixture``
    with the shares of a cross-section and the copper alone conducting."""

    def __init__(self, parts, f_cu, k_cu, rrr, name="cable"):
        self.parts, self.f_cu, self.k_cu, self.rrr = list(parts), float(f_cu), k_cu, float(rrr)
        super().__init__([(f, cv) for cv, f in self.parts], [(self.f_cu, self.k_metal)], total=1.0, name=name,
                         source=Source("mixture of the fits of materials.cryo by cross-section", "that of the fits"))  # fmt: skip

    def k_metal(self, T, B=0.0):
        """The conductivity of the copper itself (W/m/K), which a propagation speed is written with; ``k`` is the
        medium's, the copper's times its share."""
        return np.asarray(self.k_cu(np.asarray(T, float), self.rrr, B), float)


class _Fit(Law):
    """A fit pair of ``materials.cryo`` as a law of the heat model."""

    def __init__(self, cv, k, name):
        self._c, self._k, self.name = cv, k, name
        self.source = Source(f"materials.cryo: {getattr(cv, '__name__', 'cv')}, {getattr(k, '__name__', 'k')}", "that of the fits")
        self._setup()

    def _cv(self, T):
        return np.asarray(self._c(T), float)

    def k(self, T, B=0.0):
        return np.asarray(self._k(np.asarray(T, float)), float)


class StrandQuench:
    """sd: a ``StrandDynamics`` built by ``Coil.dynamics`` with a ``circuits.Network``.

    T0            K, the coil's temperature at the start (default: the input's)
    rrr           of the copper (default: the input's design variable RRR, else 100)
    n_layer       elements through the insulation between two cables (1: one conductance, the capacity half to each side).
                  The default 6 is within 2 to 3 % of 12 in the delay through the layer; 3 ignites 8 to 18 % early
    n_value       None: the copper carries what exceeds the critical current; a number: the power law beside it
    superconductor "nbti" or "nb3sn", for the heat capacity (its normal state: the difference below Tc is a few per
                  cent of the cable's enthalpy to 20 K and nothing above)
    sources       {(material, property): source} to choose among the fits of ``materials.cryo``. Default: what the
                  coil's conductors name (``Conductor.sources``: ROXIE's fits for a coil read from a ROXIE file, which
                  must then be the same for all its conductors), else the package's defaults
    between       m, the largest distance between the bare faces of cables of different blocks that still exchange heat
                  (default: both insulations + 0.6 mm; ROXIE's limit is 0.5 mm)
    tol           relative change of the cables' temperatures at which the iteration between heat and fields stops
    heaters       quench heaters, a list of dicts: a steel strip on one face of some cables, behind an insulation sheet.
                  turns: the cables it covers (indices into the modelled turns); face: "outer" or "inner" (the narrow
                  faces), "next" or "previous" (the broad ones); thickness: of the steel (m, default 25e-6);
                  insulation: between steel and bare cable (m), resolved through its thickness as the insulation between
                  cables is; P0 (W/m^2 of strip), tau (s; 0: constant) and t_fire (s): the power density
                  P0 exp(-(t - t_fire) / tau) from t_fire on (ROXIE's HEATPOW; put t_fire among the times stepped to: the step
                  that ends there is not heated, the next one is);
                  bath_insulation (m) and T_bath (K), optional: the sheet on the strip's other side and what is behind
                  it. Every covered cable has its own piece of strip: no heat runs along the strip from cable to cable."""

    def __init__(self, sd, T0=None, rrr=None, n_layer=6, n_value=None, superconductor="nbti", sources=None, between=None, tol=1e-5, max_iter=25,
                 heaters=()):  # fmt: skip
        if sd.net is None:
            raise ValueError("the strand model must be driven by a circuits.Network")
        self.sd, self.n_value, self.tol, self.max_iter = sd, n_value, tol, max_iter
        coil, turns = sd.coil, self._heat_turns(sd)  # the cables of the heat model: the modelled turns first
        cond = [coil.conductor[t.group] for t in turns]
        if sources is None:  # what the conductors name: one resistivity and one insulation serve the whole model
            sources = named_sources(cond)
        src = self.sources = dict(sources)
        law = lambda m, p: cryo.fit(m, p, src.get((m, p)))
        self.rho, self.rrr = law("copper", "rho"), float(rrr if rrr is not None else (coil.default_rrr() or 100.0))
        nc = self.nc = len(turns)
        self.T0 = float(T0 if T0 is not None else cond[0].T)
        self.A_cu = np.array([c.area_cu for c in cond])
        self.A_sc = np.array([c.area_sc for c in cond])
        self.rrr_c = np.array([c.rrr or self.rrr for c in cond])  # per cable: a normal-conducting winding has its own copper
        # per point of the strand model: its cable, its share of the cable, its winding
        self.cable = np.asarray(sd.turn, int)
        self.share = np.asarray(sd.per_point, float) / np.array([cond[k].strands for k in self.cable])
        self.winding = np.abs(sd.weights).argmax(axis=0)
        # One ``conductors.strand.Strand`` per conductor of the input (0.122.17; D70): it answers for the critical
        # current, the field along it and its materials, where this model put them together from the fits until then.
        # A point of the strand model stands for ``per_point`` strands in parallel.
        distinct = {}
        for k, c in enumerate(cond):
            if not c.normal and c.jc is None:
                raise ValueError(f"conductor {c.name!r} has superconductor and no critical-current fit: the quench model cannot share its current")
            distinct.setdefault(id(c), (c, []))[1].append(k)
        self.strands = [Strand.of(c, rrr=self.rrr, n=n_value, superconductor=superconductor, sources=src) for c, _ in distinct.values()]
        strand_of_cable = np.zeros(nc, int)
        for j, (_, ks) in enumerate(distinct.values()):
            strand_of_cable[ks] = j
        self._strand_of, self._mult = strand_of_cable[self.cable], np.asarray(sd.per_point, float)
        self.nim = len(sd.ops.images)

        # heat: four nodes and two triangles per cable; one law per conductor of the input
        p = np.vstack([t.corners() for t in turns])
        quad = 4 * np.arange(nc)[:, None]
        tri = lambda a, b, c: 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        a1 = np.array([tri(*t.corners()[[0, 1, 2]]) for t in turns])  # the bare trapezoid as two triangles
        a2 = np.array([tri(*t.corners()[[0, 2, 3]]) for t in turns])
        area = a1 + a2
        # a cable's four nodes share its volume as the heat model lumps it: a third of each triangle they are corners of.
        # Heat goes to them in these shares, and the cable's temperature is their mean with these weights.
        self.node_share = np.column_stack([a1 + a2, a1, a1 + a2, a2]) / (3.0 * area[:, None])
        k_cu = law("copper", "k")
        blocks, names = [], sorted({c.name for c in cond})
        for nm in names:
            ks = np.array([k for k in range(nc) if cond[k].name == nm])
            f_cu, f_sc = float((self.A_cu[ks] / area[ks]).mean()), float((self.A_sc[ks] / area[ks]).mean())
            # the conductor says which superconductor's heat capacity it is (a string of this model until 0.122.16)
            cable_law = CableLaw(self.strands[strand_of_cable[ks[0]]].heat_parts(f_cu, f_sc), f_cu, k_cu, float(self.rrr_c[ks[0]]), name=f"cable {nm}")
            blocks.append(Block(np.vstack([quad[ks] + [0, 1, 2], quad[ks] + [0, 2, 3]]), cable_law, name=f"cable {nm}"))
        # the edges: (0, 1) the broad face towards the previous turn, (2, 3) towards the next; (1, 2) the outer narrow
        # face, (3, 0) the inner one. A turn's "next" and "outer" faces look for the "previous" and "inner" of others.
        kapton = _Fit(law("kapton", "cv"), law("kapton", "k"), "polyimide")
        faces = []
        for nm in names:  # turn to turn: twice the broad face's insulation
            ks = np.array([k for k in range(nc) if cond[k].name == nm])
            t_ins = 2.0 * coil.conductor[turns[ks[0]].group].cable.ins_thick
            if t_ins > 0 and len(ks) > 1:
                pairs = edge_edge(p, quad[ks] + [2, 3], quad[ks] + [0, 1], 1.5 * t_ins + 1e-5)
                if len(pairs["na"]):
                    faces.append(Interface(pairs, layer=(t_ins, kapton), n_layer=n_layer, name=f"turn to turn, {nm}"))
        ins = max(c.cable.ins_width for c in cond)
        reach = between if between is not None else 2.0 * ins + 0.6e-3
        if reach > 0:  # between blocks: the outer narrow face of one on the inner narrow face of another
            pairs = edge_edge(p, quad + [1, 2], quad + [3, 0], reach)
            if len(pairs["na"]):
                d = np.linalg.norm(p[pairs["na"]].mean(axis=1) - p[pairs["nb"]].mean(axis=1), axis=1)
                faces.append(Interface(pairs, layer=(float(np.average(d, weights=pairs["length"])), kapton), n_layer=n_layer, name="block to block"))
        self.n_cable_blocks = len(blocks)
        # heaters: per covered cable a line element of steel parallel to the face, the insulation sheet between
        edge = dict(previous=(0, 1), outer=(1, 2), next=(2, 3), inner=(3, 0))
        steel, robin, self.heaters, n0 = SS316(), [], [], len(p)
        k_ins = law("kapton", "k")
        for h in heaters:
            ks, (a, b) = np.asarray(h["turns"], int), edge[h["face"]]
            d = float(h["insulation"])
            pa, pb = p[4 * ks + a], p[4 * ks + b]
            tang = (pb - pa) / np.linalg.norm(pb - pa, axis=1)[:, None]
            out = np.column_stack([tang[:, 1], -tang[:, 0]])  # the corners run counter-clockwise: outward is to the right
            nodes = n0 + np.arange(2 * len(ks)).reshape(-1, 2)
            p = np.vstack([p, np.stack([pa + d * out, pb + d * out], axis=1).reshape(-1, 2)])
            n0 = len(p)
            blocks.append(Block(nodes, steel, weight=float(h.get("thickness", 25e-6)), name="heater strip"))
            pairs = edge_edge(p, np.column_stack([4 * ks + a, 4 * ks + b]), nodes, 1.5 * d + 1e-5)
            if len(pairs["na"]) < len(ks):
                raise ValueError("a heater does not face every cable it is said to cover")
            faces.append(Interface(pairs, layer=(d, kapton), n_layer=n_layer, name="heater to coil"))
            length = np.linalg.norm(pb - pa, axis=1)
            share = np.zeros(n0)
            np.add.at(share, nodes.ravel(), np.repeat(0.5 * length, 2))  # m of strip per node
            if h.get("bath_insulation"):
                robin.append(Robin(nodes.ravel(), share[nodes.ravel()], lambda T, d2=float(h["bath_insulation"]): k_ins(T) / d2, float(h.get("T_bath", self.T0))))
            self.heaters.append(dict(nodes=nodes, share=share, P0=float(h["P0"]), tau=float(h.get("tau", 0.0)), t_fire=float(h.get("t_fire", 0.0)), width=float(length.sum())))
        self.interfaces = faces
        self.heat = HeatModel(p, blocks, interfaces=faces, robin=robin)
        self.stats = dict(steps=0, iterations=0)
        # A heat input beside the field model's losses: None or W/m per cable of the heat model. For calibration runs
        # (docs/dev/QUENCH_REDUCED_MODEL.md): it stands for coupling losses or conduction from outside, set directly.
        self.extra_loss = None

    # -- the quenched conductor
    def _heat_turns(self, sd):
        return sd.turns

    def _fields(self, I, T, B):
        """Per point: E (V/m) and its own current's modulus, for the windings' currents I, the cables' temperatures T
        and the points' field moduli B."""
        Ip = I[self.winding] * self.share
        return self._point_fields(Ip, T[self.cable], B, np.arange(len(Ip)))[0], np.abs(Ip)

    def _point_fields(self, Ip, Tp, B, pts, matrix=False):
        """For the points ``pts`` of the strand model with the currents Ip, temperatures Tp and field moduli B (arrays
        of one shape): E (V/m, >= 0) from each point's conductor (``Strand.electric_field``, the current of ONE of
        the strands the point stands for), and with ``matrix`` the resistance per metre of the point's copper alone
        (ohm/m), else None."""
        E, r = np.zeros(np.shape(Ip)), (np.zeros(np.shape(Ip)) if matrix else None)
        k_of, mult = self._strand_of[pts], self._mult[pts]
        for k, s in enumerate(self.strands):
            m = k_of == k
            if np.any(m):
                E[m] = np.abs(s.electric_field(Ip[m] / mult[m], B[m], Tp[m])[0])
                if matrix:
                    r[m] = 1.0 / (s.matrix_conductance(B[m], Tp[m]) * mult[m])
        return E, r

    def joule(self, I, T, B):
        """W/m per cable."""
        E, Ip = self._fields(I, T, B)
        return np.bincount(self.cable, weights=E * Ip, minlength=self.nc)

    def resistance(self, I, T, B):
        """ohm per winding: its heat over its current squared, times length and symmetric copies."""
        E, Ip = self._fields(I, T, B)
        P = np.bincount(self.winding, weights=E * Ip, minlength=len(I))
        return self.sd.length * self.nim * P / np.maximum(I * I, 1e-30)

    def turn_voltages(self, st0, st1):
        """V per modelled cable at the state ``st1`` that followed ``st0``: the drop of the potential along the
        winding's current over the magnet's length, resistive (its Joule heat over the current) plus inductive (its
        share of the winding's flux linkage, d/dt). The inductive shares come from the difference of the two states'
        vector potentials and are scaled so that each winding's sum is the solver's own inductive voltage ``U`` (the
        difference is first order in time, the solver's rate second). One copy of each cable: its images have the same."""
        sd, dt = self.sd, st1["t"] - st0["t"]
        W = np.atleast_2d(sd.weights)
        Iw, U = np.asarray(st1["Iw"], float), np.atleast_1d(np.asarray(st1["U"], float))
        wc = self.winding[np.unique(self.cable, return_index=True)[1]]
        ind = np.bincount(self.cable, weights=(W * (st1["A"] - st0["A"])).sum(axis=0) / dt, minlength=self.nc) * sd.length / self.nim
        tot = np.bincount(wc, weights=ind, minlength=len(Iw)) * self.nim
        ind *= np.where(np.abs(tot) > 1e-12 * max(np.abs(U).max(), 1e-30), U / np.where(tot == 0, 1.0, tot), 0.0)[wc]
        Ic = Iw[wc]
        res = sd.length * st1["P_joule"] * Ic / np.maximum(Ic * Ic, 1e-30)
        return res + ind

    def heater_power(self, t, after=False):
        """W/m^2 of each heater's strip at time t. AT its firing time a heater is still off (after=False: what a
        step that ENDS at t takes, the convention of ``circuits.Switch``), or on (after=True: the START of a step
        from t, for a trapezoid book).

        Until 0.122.50 a heater was at full power at its firing time, and the heat step takes its source at the
        step's end: the step that ended at the firing time (where the documentation says to put a time) was
        heated at full power for its whole length, before the heater had fired. With a step of 20 ms before it
        the coil had 38 % more heater energy than the pulse holds, with 5 ms 13 %, with 0.5 ms 2.6 %."""
        out = []
        for h in self.heaters:
            dt = t - h["t_fire"]
            off = dt < 0 or not np.isfinite(dt) or (dt == 0 and not after)
            out.append(0.0 if off else h["P0"] * (np.exp(-dt / h["tau"]) if h["tau"] > 0 else 1.0))
        return np.array(out)

    def cable_T(self, Tn):
        """The cables' temperatures: the mean of their four nodes, each with its share of the cable's volume."""
        return (Tn[: 4 * self.nc].reshape(self.nc, 4) * self.node_share).sum(axis=1)

    # -- stepping
    def start(self, t=0.0, hot=None):
        """The state at rest. hot: {turn index: temperature} of cables that start warm (a quench is a cable above its
        critical temperature: there is no other trigger in a model that is uniform along the magnet)."""
        self.sd.winding_R = None
        em = self.sd.start(t)
        Tn = np.full(self.heat.N, self.T0)
        for k, v in (hot or {}).items():
            Tn[4 * k : 4 * k + 4] = v
        self._H0 = float(self.heat.H(Tn).sum())
        return self._pack(em, Tn)

    def _pack(self, em, Tn):
        Bm = np.hypot(em["B"][:, 0], em["B"][:, 1])
        T, Iw = self.cable_T(Tn), np.asarray(em["Iw"], float)
        return dict(em, Tn=Tn, T=T, T_max=float(T.max()), P_joule=self.joule(Iw, T, Bm), R_quench=self.resistance(Iw, T, Bm),
                    H=self.sd.length * self.nim * (float(self.heat.H(Tn).sum()) - self._H0),
                    T_heaters=np.array([Tn[h["nodes"]].mean() for h in self.heaters]))  # fmt: skip

    def step(self, st, t1, order=2):
        """The state at t1: field step and heat step iterated until the cables' temperatures agree to ``tol``."""
        sd, nc, dt = self.sd, self.nc, float(t1) - st["t"]
        field = [np.hypot(st["B"][:, 0], st["B"][:, 1])]
        em0 = {k: v for k, v in st.items() if k not in ("Tn", "T", "T_max", "P_joule", "R_quench", "H", "heat_prev", "E_heaters", "T_heaters")}

        def one_pass(T):
            Bm = field[0]
            sd.winding_R = lambda t, I, T=T, Bm=Bm: self.resistance(np.asarray(I, float), T, Bm)
            # the points' temperatures as an argument: for the interfilament time constant's copper, where it was
            # given as tau(|B|, T), and for the filaments' critical current (attributes overwritten here until 0.122.18)
            em = sd.step(em0, t1, order, T=T[self.cable])
            Bm = field[0] = np.hypot(em["B"][:, 0], em["B"][:, 1])  # the next pass's resistance sees this pass's field
            Iw = np.asarray(em["Iw"], float)
            loss = np.bincount(self.cable, weights=em["P_if"], minlength=nc)  # the coupling currents' heat: per point,
            for c, (ix, _) in enumerate(sd.cables):  # and the interstrand currents' per cable
                loss[self.cable[ix[0]]] += em["P_is"][c]
            if self.extra_loss is not None:
                loss = loss + self.extra_loss
            for b in self.heat.blocks[: self.n_cable_blocks]:  # the copper's conductivity sees the field
                b.B = (np.bincount(self.cable, weights=Bm * self.share, minlength=nc) / np.bincount(self.cable, weights=self.share, minlength=nc))[b.el[:, 0] // 4]

            def source(Tn, Iw=Iw, Bm=Bm, loss=loss):
                # A cable's heat goes to its four nodes by their shares of its volume. Each node takes the Joule heat the
                # cable would have at THAT node's temperature: the nodes of a cable are within millikelvins of each other
                # (its copper), and the source is then a function of each node's own temperature, with an exact
                # diagonal slope. With the heat of the cable's mean temperature the slope has terms between the nodes,
                # which the heat model's Newton does not get, and at the onset of a quench it then does not converge.
                Tq = Tn[: 4 * nc].reshape(nc, 4)
                h = 1e-4 * np.maximum(Tq, 1.0)
                q, dq = np.zeros(self.heat.N), np.zeros(self.heat.N)
                P = np.column_stack([self.joule(Iw, Tq[:, k], Bm) for k in range(4)])
                dP = (np.column_stack([self.joule(Iw, Tq[:, k] + h[:, k], Bm) for k in range(4)]) - P) / h
                q[: 4 * nc], dq[: 4 * nc] = ((P + loss[:, None]) * self.node_share).ravel(), (dP * self.node_share).ravel()
                return q, dq

            F = np.zeros(self.heat.N)
            for h, pw in zip(self.heaters, self.heater_power(t1), strict=True):
                F[: len(h["share"])] += pw * h["share"]
            Tn = self._heat(st["Tn"], dt, F, source, st.get("heat_prev") if order == 2 else None, t1)
            return (em, Tn), self.cable_T(Tn)

        (em, Tn), _, passes, state = alternate(st["T"].copy(), one_pass, lambda Tc, T: np.abs(Tc - T).max() <= self.tol * Tc.max(), self.max_iter)
        self.stats["iterations"] += passes
        if state != "agreed":  # an error here, where the sheet models accept: a wrong temperature at the onset is a wrong quench
            raise RuntimeError(f"heat and fields did not agree in {self.max_iter} iterations at t = {t1:g} s")
        self.stats["steps"] += 1
        new = dict(self._pack(em, Tn), heat_prev=(st["Tn"], dt))
        # the heaters' energy per metre of magnet, all copies (trapezoid)
        new["E_heaters"] = st.get("E_heaters", 0.0) + 0.5 * dt * self.nim * float(sum(h["width"] * (a + b) for h, a, b in zip(self.heaters, self.heater_power(st["t"], after=True), self.heater_power(t1), strict=True)))
        return new

    def _heat(self, Tn, dt, F, source, prev, t1):
        """The heat step over dt. Implicit in everything where that converges (second order with ``prev``). Where it
        does not, it is the onset of a quench: the Joule heat of a cable rises from nothing to all within a kelvin
        or two, the implicit balance over the step then has a fold (the heat grows faster with temperature than the
        heat capacity over the step takes up) and Newton has nothing to converge to near the old state. The step
        is then made in sub-steps with the Joule heat of each sub-step's START (conduction and heat capacities stay
        implicit), short enough that no node moves by more than 0.5 K + 5 % in one: a growing heat source is not
        a stability problem for an explicit source, only an accuracy one, which the limit on the rise controls.
        Only the heat is sub-stepped; currents and fields are the field step's. ``stats["heat_substeps"]`` counts."""
        T1, info = self.heat.step(Tn, dt, F=F, qfun=source, commit=False, prev=prev, maxit=15)
        if info["ok"]:
            return T1
        T, t, h = Tn, 0.0, 0.25 * dt
        while t < dt * (1.0 - 1e-12):
            h = min(h, dt - t)
            q0 = source(T)[0]
            Ta, info = self.heat.step(T, h, F=F + q0, commit=False, maxit=30)
            move, lim = np.abs(Ta - T), 0.5 + 0.05 * T
            if (not info["ok"] or np.any(move > lim)) and h > 1e-7 * dt:
                h *= 0.5
                continue
            if not info["ok"]:
                raise RuntimeError(f"the heat step did not converge at t = {t1:g} s, down to {h:.3g} s")
            T, t = Ta, t + h
            self.stats["heat_substeps"] = self.stats.get("heat_substeps", 0) + 1
            if np.all(move < 0.3 * lim):
                h *= 2.0
        return T

    def run(self, times, state=None, order=2, hot=None):
        """The states at ``times`` (the first is the start unless ``state`` is given)."""
        st = self.start(times[0], hot) if state is None else state
        out = [st]
        for t in times[1:]:
            while True:  # a step ends at every event on the way (a switch, a heater firing, the validation of a detection)
                eps = 1e-12 * max(1.0, abs(t))
                te = min((e for e in self._events() if st["t"] + eps < e < t - eps), default=None)
                st = self.advance(st, float(t if te is None else te), order)
                self._detect(st)
                if te is None:
                    break
                st = {**st, "prev": None, "heat_prev": None}  # the rates jump at an event: the history is forgotten
            out.append(st)
        return out

    # -- detection and what it triggers
    def protect(self, threshold, validation=0.0, switches=None, heaters=None, windings=None):
        """Quench detection and the actions it starts. The signal is the resistive voltage of the windings (all, or
        those named), |sum R_quench I|; it is detected when it first exceeds ``threshold`` (V) and validated when it
        has stayed above for ``validation`` (s). From the validation on:
        switches   {switch name: ("open" or "close", delay in s)}: the network's switches change at validation + delay
        heaters    {heater index: delay}: those heaters fire at validation + delay (they do not fire before)
        ``detection`` holds the times found (``t_detect``, ``t_valid``; None until then)."""
        names = [w.name for w in self.sd.net.windings]
        self.detection = dict(threshold=float(threshold), validation=float(validation), switches=dict(switches or {}), heaters=dict(heaters or {}),
                              windings=[names.index(n) for n in (windings or names)], t_detect=None, t_valid=None, last=None)  # fmt: skip
        for k in self.detection["heaters"]:
            self.heaters[k]["t_fire"] = np.inf
        return self

    def _events(self):
        ev = [h["t_fire"] for h in self.heaters if np.isfinite(h["t_fire"])]
        ev += [x for e in self.sd.net.elements for x in (getattr(e, "t_close", None), getattr(e, "t_open", None)) if x is not None]
        d = getattr(self, "detection", None)
        if d is not None and d["t_detect"] is not None and d["t_valid"] is None:
            ev.append(d["t_detect"] + d["validation"])
        return ev

    def _detect(self, st):
        d = getattr(self, "detection", None)
        if d is None or d["t_valid"] is not None:
            return
        U = abs(float((st["R_quench"] * st["Iw"])[d["windings"]].sum()))
        if U <= d["threshold"]:
            d["t_detect"], d["last"] = None, (st["t"], U)
            return
        if d["t_detect"] is None:  # the crossing, between the last state below the threshold and this one
            t0, U0 = d["last"] if d["last"] is not None else (st["t"], U)
            d["t_detect"] = st["t"] if U == U0 else t0 + (st["t"] - t0) * (d["threshold"] - U0) / (U - U0)
        if st["t"] >= d["t_detect"] + d["validation"] - 1e-12:
            tv = d["t_valid"] = d["t_detect"] + d["validation"]
            now = st["t"]  # nothing can be made to happen before the present state
            by = {e.name: e for e in self.sd.net.elements}
            for name, (what, delay) in d["switches"].items():
                setattr(by[name], "t_open" if what == "open" else "t_close", max(tv + delay, now))
            for k, delay in d["heaters"].items():
                self.heaters[k]["t_fire"] = max(tv + delay, now)

    def advance(self, st, t1, order=2, dt_min=1e-9, depth=0):
        """The state at t1, in as many steps as it takes: where a step does not converge it is halved. That happens
        at the onset of a quench: the Joule heat rises from nothing to all within a kelvin or two, and over a long
        step the implicit balance then has no solution near the old state (the heat grows faster with temperature
        than the heat capacity over the step can take up). ``stats["halved"]`` counts."""
        try:
            return self.step(st, t1, order)
        except RuntimeError as e:
            if t1 - st["t"] <= dt_min or depth >= 14:  # a failure that halving does not cure is not the onset of a quench
                raise RuntimeError(f"no step from t = {st['t']:g} s converges, down to {t1 - st['t']:.3g} s: {e}") from e
            self.stats["halved"] = self.stats.get("halved", 0) + 1
            self.stats["why"] = str(e)[:120]
            mid = self.advance(st, 0.5 * (st["t"] + t1), order, dt_min, depth + 1)
            return self.advance(mid, t1, order, dt_min, depth)
