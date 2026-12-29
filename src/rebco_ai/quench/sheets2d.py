"""Quench in 2D: the temperature of the conductor coupled to the screening-current model, in two variants.

    Adiabatic     no heat leaves a cell (an element, a sheet, a turn): the fast variant, and the conservative one
                  for the hot-spot temperature. Enthalpy per cell, so the energy is exact whatever cv does.
    Conduction    the heat-conduction model (``rebco_ai.thermal``) on its own mesh, with the conductor's lines of
                  elements shared between the two models: heat spreads along the tape, through the insulation
                  to the neighbours, and into whatever cools it.

Give either to ``Model2D.run`` or ``run_circuit`` as ``thermal=``. What couples:

    heat -> EM    the element temperatures, into the sheet laws: Kc(B, T), the copper's rho(T, B)
                  (``conductors.sheet.Stabilised``, ``OhmicT``; ``critical_current.KcLinearT``, ``KcOfT``)
    EM -> heat    the dissipation of every sheet element over the step, dt x (power at the new state); in a
                  ``run_circuit``, also the Joule heat that the network deposits in the conductor (the
                  turn-to-turn contacts of a ``circuit.TurnLadder``), spread uniformly over the surface of the
                  turns it belongs to

One step (the scheme of the research code's coupled 3D drivers): predict the temperatures by linear
extrapolation; then, at most ``couple_it`` times: electromagnetic step with the materials at the predicted
temperatures, heat step from the OLD temperatures with that step's dissipation, compare; stop when no element
temperature changed by more than ``couple_tol``. At convergence this is the implicit-Euler solution of the
coupled problem. The step is redone shorter if a temperature moved by more than 2 ``dT_max``.
Energy: the electromagnetic loss book (``Q``) of a step is exactly the heat source of the same step, so the
two books chain: supply = magnetic energy + loss, loss = stored heat + cooling. With a network that heats the
conductor, ``energy["network"]`` is its part of the source, in the same implicit-Euler book (dt x power at the
new state; the run's ``Enet`` is the trapezoid book of the same power, all copies), so that
source + unheated = sheet loss of the fundamental domain + network.
A contact resistance given as R(T) (``circuit.TurnLadder``) follows the temperature of the conductor that the
contact heats, inside the same fixed point as the conductor's own laws.

Units follow the model: per unit length in the Cartesian metric (W/m, J/m; cell volumes are cross-sections),
totals in the axisymmetric one.

The research code had the adiabatic variant only, in one magnet's driver, with the heat capacity lagged one
step (not energy-conserving, and unstable at low temperature where cv ~ T^3); neither variant existed as a
coupled 2D solver.
"""

import numpy as np

from ..conductors.tape import heat_of


class _Thermal:
    couple_it, couple_tol, dT_max = 4, 0.05, 2.0
    T_stop = None  # the run ends when an element reaches this temperature (K): beyond it the laws mean nothing

    def begin(self, model):
        """Called by the time loop before the first step."""
        self.model = model
        model.T = self.T_elem.copy()

    def predict(self, dt):
        """Element temperatures expected at the end of a step of length dt: linear extrapolation, floored."""
        if self._prev is None:
            return self.T_elem.copy()
        T_old, dt_old = self._prev
        return np.maximum(self.T_elem + (self.T_elem - T_old) * min(dt / dt_old, 2.0), 0.5 * self.T_elem)

    def info(self):
        return dict(variant=type(self).__name__, couple_it=self.couple_it, couple_tol_K=self.couple_tol, dT_max_K=self.dT_max, T_stop_K=self.T_stop)


class Adiabatic(_Thermal):
    """Adiabatic heating of the conductor.

    law: a thermal law (``materials.thermal``: its h(T) and T_of_h are used), one for all sheets or one per
    sheet; None for a sheet that stays at T0 (a sheet standing for something that is cooled well).
    law and thickness None (0.122.20): each sheet's own, where the sheets were given as ``conductors.tape.Tape`` with a
    layup (the layup and its total thickness); a thickness given beside that overrides the layup's.
    thickness: thermal thickness of each sheet (m), a number or one per sheet: the cross-section that heats is
    thickness x element length (times the circumference in axisymmetry). It need not be the copper's alone: it
    is everything that shares the heat within the time of interest (tape, solder, a cable's cladding).
    cells: what is isothermal. "element" (each element on its own: no conduction even along the tape),
    "sheet" (each sheet), "group" (each parallel group, i.e. each turn of a soldered stack), or an integer
    array with a cell number per element.
    T0: start temperature (K), a number or one per cell.
    dT_max: a step in which a cell would move by more than twice this is redone shorter.
    T_stop: the run ends when a cell reaches this temperature (the hot-spot limit one designs to; without it
    a runaway is followed to temperatures at which no material law means anything)."""

    def __init__(self, model, law=None, thickness=None, T0=4.2, cells="sheet", dT_max=2.0, couple_tol=0.05, couple_it=4, T_stop=None):
        m = model
        if law is None:  # every sheet's conductor answers for its heat (``conductors.tape.Tape`` with a layup; D70)
            own = [heat_of(sh.conductor, f"sheet {k}") for k, sh in enumerate(m.sheets)]
            law, thickness = [o[0] for o in own], ([o[1] for o in own] if thickness is None else thickness)
        elif thickness is None:
            raise ValueError("a thermal law was given without the thermal thickness of the sheets")
        laws = list(law) if isinstance(law, (list, tuple)) else [law] * m.ns
        th = np.broadcast_to(np.asarray(thickness, float), (m.ns,))
        if len(laws) != m.ns:
            raise ValueError("one thermal law per sheet, or one for all")
        if isinstance(cells, str):
            if cells not in ("element", "sheet", "group"):
                raise ValueError("cells must be 'element', 'sheet', 'group' or an array with a cell number per element")
            cell = dict(element=np.arange(m.Ne), sheet=m.esheet, group=m.sheet_group[m.esheet])[cells]
        else:
            cell = np.asarray(cells, int)
            if cell.shape != (m.Ne,):
                raise ValueError("a cell array needs one entry per element")
        _, self.cell = np.unique(cell, return_inverse=True)
        self.ncell = int(self.cell.max()) + 1
        vol_e = th[m.esheet] * m.hw  # cross-section per element (m^2), or volume (m^3) in axisymmetry
        self.vol = np.bincount(self.cell, weights=vol_e, minlength=self.ncell)
        law_e = np.array([id(laws[k]) if laws[k] is not None else 0 for k in m.esheet])
        self.cell_law = np.zeros(self.ncell, np.int64)
        for c in range(self.ncell):
            ids = np.unique(law_e[self.cell == c])
            if len(ids) != 1:
                raise ValueError("a cell spans sheets with different thermal laws")
            self.cell_law[c] = ids[0]
        self.laws = {id(lw): lw for lw in laws if lw is not None}
        self.T = np.broadcast_to(np.asarray(T0, float), (self.ncell,)).copy()
        self.T_start = self.T.copy()
        self.dT_max, self.couple_tol, self.couple_it, self.T_stop = float(dT_max), float(couple_tol), int(couple_it), T_stop
        self.energy = dict(stored=0.0, source=0.0, unheated=0.0, network=0.0)
        self._prev = self._pending = None

    @property
    def T_elem(self):
        return self.T[self.cell]

    def try_step(self, t, dt, p_elem, p_net=None):
        """Temperatures after a step with the element powers p_elem (W/m or W), not committed. p_net: the part
        of p_elem that a circuit network deposited (booked as ``network``). Returns the element temperatures
        and the largest change of any cell."""
        self._net = 0.0 if p_net is None else float(dt * p_net.sum())
        dH = np.bincount(self.cell, weights=dt * p_elem, minlength=self.ncell)
        Tn = self.T.copy()
        for key, law in self.laws.items():
            sel = self.cell_law == key
            Tn[sel] = law.T_of_h(law.h(self.T[sel]) + dH[sel] / self.vol[sel])
        heated = self.cell_law != 0
        self._pending = (Tn, dt, float(dH[heated].sum()), float(dH[~heated].sum()))
        return Tn[self.cell], float(np.max(np.abs(Tn - self.T), initial=0.0))

    def commit(self):
        Tn, dt, src, lost = self._pending
        self._prev = (self.T_elem.copy(), dt)
        self.T = Tn
        self.energy["source"] += src
        self.energy["unheated"] += lost  # dissipated in sheets that have no thermal law: it leaves the books here
        self.energy["network"] += self._net
        self.energy["stored"] = self.stored()

    def stored(self):
        """Enthalpy gained since the start (J/m, or J)."""
        s = 0.0
        for key, law in self.laws.items():
            sel = self.cell_law == key
            s += float(np.sum(self.vol[sel] * (law.h(self.T[sel]) - law.h(self.T_start[sel]))))
        return s

    def info(self):
        return dict(super().info(), cells=self.ncell, heated_cells=int(np.sum(self.cell_law != 0)), cross_section_or_volume=float(self.vol.sum()),
                    laws=[getattr(lw, "name", type(lw).__name__) for lw in self.laws.values()])  # fmt: skip


class Conduction(_Thermal):
    """The heat-conduction model coupled to the sheets.

    heat: a ``thermal.HeatModel``. blocks: {sheet index: its ``thermal.Block``}: the line of elements that IS
    the sheet in the heat model, element for element in the same order (``thermal.mesh.line`` with the sheet's
    end points, ``ne`` and ``grade`` gives it). Sheets without a block stay at T0 and their dissipation goes
    nowhere (booked as ``unheated``). Everything else in the heat model (insulation, interfaces, cooling) is
    the heat model's own business.
    T0: start temperature (K), a number or one per node of the heat model.
    fixed, T_fixed, qfun: passed to ``HeatModel.step`` (held nodes with their temperatures as a function of
    time, a temperature-dependent source). F_extra(t0, t1): a further nodal load (W), e.g. a heater.
    order: 1 implicit Euler, 2 the variable-step BDF2 of ``HeatModel.step`` for the heat (the first step is Euler)."""

    def __init__(self, model, heat, blocks, T0, dT_max=2.0, couple_tol=0.05, couple_it=4, fixed=None, T_fixed=None, qfun=None, F_extra=None,
                 T_stop=None, order=1):  # fmt: skip
        self.order, self._hist = int(order), None
        m = model
        if heat.axisym != m.metric.axisym:
            raise ValueError("the heat model and the electromagnetic model must both be axisymmetric, or both not")
        self.heat, self.blocks = heat, dict(blocks)
        self.elems = {}
        for k, b in self.blocks.items():
            el = np.nonzero(m.esheet == k)[0]
            if b.ne != len(el):
                raise ValueError(f"sheet {k} has {len(el)} elements, its heat block {b.ne}")
            c_em = np.column_stack([m.xc[el], m.yc[el]])
            c_th = heat.p[b.el][:, :, :2].mean(axis=1)
            if np.max(np.abs(c_em - c_th)) > 1e-6 * max(np.ptp(c_em, axis=0).max(), 1e-9) + 1e-12:
                raise ValueError(f"the heat block of sheet {k} does not lie on the sheet, element for element")
            self.elems[k] = el
        self.Tn = np.broadcast_to(np.asarray(T0, float), (heat.N,)).copy()
        self.T0_elem = np.full(m.Ne, float(np.mean(T0)))
        self.fixed, self.T_fixed, self.qfun, self.F_extra = fixed, T_fixed, qfun, F_extra
        self.dT_max, self.couple_tol, self.couple_it, self.T_stop = float(dT_max), float(couple_tol), int(couple_it), T_stop
        self.energy = dict(stored=0.0, source=0.0, unheated=0.0, robin=0.0, dirichlet=0.0, residual=0.0, network=0.0)
        self._prev = self._pending = None
        self._Ne = m.Ne
        self.snaps = []

    @classmethod
    def on_model(cls, model, shells=None, T0=4.2, pairs=(), interfaces=(), robin=(), links=(), extra_nodes=None, extra_blocks=(), **kw):
        """The heat model on the model's own lines of elements, and its coupling (0.122.44; until then a script
        wrote the lines, their blocks and the pairs out).

        shells: {sheet: (thermal law, thickness in m)}, or one (law, thickness) for every sheet; a sheet that is
        not named stays at T0 and its dissipation is booked as ``unheated``. None: every sheet's own, where the
        sheets were given as ``conductors.tape.Tape`` with a layup (D70).
        pairs: [(sheet a, sheet b, dict(h= or layer=(t, law), gap=, R_extra=, n_layer=, cap=, name=))]: the two
        sheets exchange heat where they face each other within ``gap`` (m; ``thermal.edge_edge``: between the
        layer's thickness and the distance to the next sheet behind).
        interfaces, robin, links: further ones on the heat model's nodes, or a function (p, blocks) -> list, the
        blocks being {sheet: its block}. extra_nodes (n, 2), extra_blocks: bodies that only conduct heat; their
        blocks number the extra nodes from ``first_node(model, len(model.sheets))`` on.
        Node numbers: sheet k's ne + 1 nodes follow those of sheet k - 1 (``first_node(model, k)``).
        Further arguments go to ``Conduction``."""
        from ..thermal import Block, HeatModel, Interface, axi_width, edge_edge

        m, axi = model, bool(model.metric.axisym)
        if shells is None:
            shells = {k: heat_of(sh.conductor, f"sheet {k}") for k, sh in enumerate(m.sheets)}
        elif not isinstance(shells, dict):
            shells = dict.fromkeys(range(m.ns), tuple(shells))
        pts, els = [], []
        for k, sh in enumerate(m.sheets):
            pts.append(sh.p1[None, :] + sh.s[:, None] * (sh.p2 - sh.p1)[None, :])
            els.append(cls.first_node(m, k) + np.column_stack([np.arange(sh.ne), np.arange(1, sh.ne + 1)]))
        if extra_nodes is not None:
            pts.append(np.asarray(extra_nodes, float).reshape(-1, 2))
        p = np.vstack(pts)
        blocks = {k: Block(els[k], law, weight=t, axisym=axi, name=m.sheets[k].tag or f"sheet {k}") for k, (law, t) in shells.items()}
        made = []
        for a, b, spec in pairs:
            d = dict(spec)
            if a not in blocks or b not in blocks:
                raise ValueError(f"sheets {a} and {b} exchange heat, and one of them has no shell")
            pr = edge_edge(p, els[a], els[b], gap=d.pop("gap"))
            if len(pr["na"]) == 0:
                raise ValueError(f"sheets {a} and {b} do not face each other within the gap given")
            made.append(Interface(pr, width=axi_width(pr, p) if axi else 1.0, **d))
        more = lambda v: list(v(p, blocks)) if callable(v) else list(v)
        heat = HeatModel(p, list(blocks.values()) + list(extra_blocks), links=more(links), robin=more(robin), interfaces=made + more(interfaces))
        return cls(model, heat, blocks, T0, **kw)

    @staticmethod
    def first_node(model, k):
        """The heat model's number of the first node of sheet k in a model made by ``on_model``."""
        return int(sum(sh.ne + 1 for sh in model.sheets[:k]))

    def _elem(self, Tn):
        T = self.T0_elem.copy()
        for k, b in self.blocks.items():
            T[self.elems[k]] = b.T_elem(Tn)
        return T

    @property
    def T_elem(self):
        return self._elem(self.Tn)

    def try_step(self, t, dt, p_elem, p_net=None):
        self._net = 0.0 if p_net is None else float(dt * p_net.sum())
        F = np.zeros(self.heat.N)
        heated = np.zeros(self._Ne, bool)
        for k, b in self.blocks.items():
            F += b.load(p_elem[self.elems[k]], self.heat.N)
            heated[self.elems[k]] = True
        if self.F_extra is not None:
            F = F + self.F_extra(t, t + dt)
        Tf = self.T_fixed(t + dt) if callable(self.T_fixed) else self.T_fixed
        Tn, info = self.heat.step(self.Tn, dt, F=F, qfun=self.qfun, fixed=self.fixed, T_fixed=Tf, commit=False, prev=self._hist if self.order == 2 else None)
        self._pending = (Tn, dt, info["book"], float(dt * p_elem[~heated].sum()), t + dt)
        move = float(np.max(np.abs(Tn - self.Tn))) if info["ok"] else np.inf
        return self._elem(Tn), move

    def commit(self):
        Tn, dt, book, lost, t1 = self._pending
        self._prev = (self.T_elem.copy(), dt)
        self._hist = (self.Tn, dt)
        self.Tn = Tn
        self.heat.commit(book)
        self.heat.stats["steps"] += 1
        for k in ("stored", "source", "robin", "dirichlet", "residual"):
            self.energy[k] += book[k]
        self.energy["unheated"] += lost
        self.energy["network"] += self._net
        self.snaps.append((t1, Tn.copy()))
        if len(self.snaps) > 400:
            self.snaps = self.snaps[::2]

    def info(self):
        return dict(super().info(), heat_nodes=self.heat.N, coupled_sheets=len(self.blocks), heat_blocks=[b.name for b in self.heat.blocks][:40],
                    interfaces=[f.name for f in self.heat.ifaces][:40])  # fmt: skip
