"""Electrical networks around a magnet: sources, resistors, inductors, capacitors, switches and diodes between nodes,
and the magnet's windings as elements whose voltage a field model supplies.

A network is a list of elements between named nodes, as in a SPICE netlist ("0" is ground). A ``Winding`` is a set
of turns in series: it carries the current I from its first node to its second and has the voltage

    V(n1) - V(n2) = u = R_quench I + length x d(flux linkage)/dt,

which only the field model knows. The windings' currents and the network's own unknowns x (the nodes' potentials,
the currents of inductors and sources) join the field equations with one row per winding and the nodal equations,

    u = S^T x,              A x = b + B I,

solved together (``Network.solve_with``): nothing of the circuit is lagged behind the field. x is NOT eliminated: at
a node between two windings that nothing else holds, only ``gmin`` does, the equivalent u = U0 - Z I has entries of
1/gmin = 1e12 ohm, and Z I is a volt of round-off at 8 kA. Capacitors and inductors are stepped with the same implicit rule as the field
(``bdf`` gives its coefficients: backward Euler or the variable-step BDF2). Switches change at given times, which
the caller must put among the times stepped to; diodes are ideal with a threshold and are found by repeating the step
until every diode's state agrees with its current or voltage.

What this is for: energy extraction (a switch opens onto a dump resistor), CLIQ (a charged capacitor across part of
the winding: two windings, two currents), ESC coils (windings of their own with capacitor and free-wheel diode), a
crowbar across the power converter. ``Network.netlist`` is what a page displays; ``Network.spice`` writes the same
circuit for a SPICE program, the windings as coupled inductors when their inductance matrix is given.

``LumpedWindings`` stands in for the field model where an inductance matrix is enough: tests, and estimates.

Rows for the sheet models
-------------------------
The sheet models (``Model2D.step_net``, ``Model2D.run_circuit``, and the 3D ones) take a network through rows: what
closes the terminals of the circuits of the field model when their currents are not prescribed.

The field model has ``nc`` circuits. Circuit c carries the current I_c and has the terminal voltage

    V_c = - sum_{g in c} ell_g w_g u_g  +  sum_c' Llump[c, c'] dI_c'/dt

(positive V_c I_c is power INTO the field model; u_g is the group's voltage multiplier, ell_g its lumped length,
1 in the axisymmetric metric). A network supplies, every Newton iteration, residual rows

    r(V, I, z) = 0        with their Jacobians dr/dV, dr/dI, dr/dz,

one row per free circuit and one per extra network unknown z (a terminal current, a node potential). The rows
join the field equations in one bordered Newton system, so that diodes and switches are solved WITH the field,
not lagged behind it.

Here:
  ``Diagonal``     independent rows alpha V_c + beta I_c + gamma = 0: a short (1, 0, 0), a resistor (1, R, 0),
                   a turn of a no-insulation winding fed by a known terminal current (1, R, -R I_T)
  ``TurnLadder``   a metal- or no-insulation winding in the turn-level ladder model, its terminal either driven
                   by a current source or closed through an energy-extraction resistor and a diode string
  ``DiodeString``  the forward characteristic used by the ladder

The ladder model, and the one thing that decides whether it applies. Every turn is a circuit of the field model,
shunted by its turn-to-turn contact: the part of the terminal current that does not follow the turn crosses to
the next turn, driven by the turn voltage, V_k = R_k (I_T - I_k). That needs a definite contact resistance per
turn, R_k = rho_ct / (w P_k) for a contact resistivity rho_ct (Ohm m^2), tape width w and turn perimeter P_k,
so it needs a definite turn LENGTH. The axisymmetric metric has one (P_k = 2 pi r_k); a Cartesian model has one
only if the turn length is lumped in the groups' ``ell``. A per-unit-length Cartesian model has no equation for
a finite contact resistance to enter: only "insulated" and "zero resistance" are reachable there.
With ONE contact per turn the model has one family of time constants. A measured no-insulation discharge with
two (a fast and a slow part) cannot be fitted by it: expect about 10 % on the early part only.

Joule heat. A network may have ``heat(t, I, z)``: the power (W, in ONE copy of the modelled circuits) that its
elements deposit in the conductor of each circuit. A run with a thermal model (``em2d.quench``) adds it to the
heat source of that circuit's sheets, uniformly over their surface. ``TurnLadder`` has it for its contacts
(each contact into the turn it shunts, unless told otherwise);
what a dump resistor, a diode string or a ``Diagonal`` row dissipates is outside the winding and heats nothing.

``Network.rows_for`` gives the same rows for a network of nodes and elements (capacitors, switches, diodes), so that one
network serves the sheet models and the strand model. ``Diagonal``, ``TurnLadder`` and ``DiodeString`` were ported from
``sc2d/circuit.py`` of the research code and lived in ``em2d.circuit`` (which still exports them) until 2026-12-19.
Not here yet: varistors, and the localisation of switching events inside a step.
"""

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

__all__ = ["C", "Diagonal", "Diode", "DiodeString", "L", "LumpedWindings", "Network", "NetworkRows", "R", "Switch", "TurnLadder", "V", "Winding", "bdf", "cliq", "energy_extraction", "esc",
           "turn_contact_resistance"]  # fmt: skip


def bdf(dt, dt_prev=None, order=1):
    """(a0, a1, a2): dx/dt at the new time = a0 x_new + a1 x_old + a2 x_older. Backward Euler, or the variable-step
    BDF2 where ``order`` is 2 and there is a step before this one."""
    if order == 1 or dt_prev is None:
        return 1.0 / dt, -1.0 / dt, 0.0
    w = dt / dt_prev
    return (1.0 + 2.0 * w) / ((1.0 + w) * dt), -(1.0 + w) / dt, w * w / ((1.0 + w) * dt)


@dataclass
class R:
    """A resistor (ohm): a number or callable(t)."""

    name: str
    n1: str
    n2: str
    value: object


@dataclass
class L:
    """An inductor (H) outside the field model, with its current at the start (A, from n1 to n2)."""

    name: str
    n1: str
    n2: str
    value: float
    i0: float = 0.0


@dataclass
class C:
    """A capacitor (F) with its voltage V(n1) - V(n2) at the start."""

    name: str
    n1: str
    n2: str
    value: float
    v0: float = 0.0


@dataclass
class V:
    """A voltage source, V(n1) - V(n2) = value: a number or callable(t)."""

    name: str
    n1: str
    n2: str
    value: object


@dataclass
class Switch:
    """Closed after ``t_close`` and open after ``t_open`` (None: never): r_on when closed, r_off when open. A step that
    ends at the switching time still has the old state; the next one has the new."""

    name: str
    n1: str
    n2: str
    t_close: object = None
    t_open: object = None
    closed: bool = False  # at the start
    r_on: float = 1e-6
    r_off: float = 1e9

    def is_closed(self, t):
        last = max((x, s) for x, s in ((-np.inf, self.closed), (self.t_close, True), (self.t_open, False)) if x is not None and x < t)
        return last[1]


@dataclass
class Diode:
    """Conducts from n1 to n2 above the threshold ``vf`` (V): then vf in series with r_on, else r_off."""

    name: str
    n1: str
    n2: str
    vf: float = 0.0
    r_on: float = 1e-6
    r_off: float = 1e9


@dataclass
class Winding:
    """Turns in series whose voltage the field model supplies; the current runs from n1 to n2. i0: A at the start."""

    name: str
    n1: str
    n2: str
    i0: float = 0.0


@dataclass
class Network:
    """elements: a list of R, L, C, V, Switch, Diode and Winding. gmin: a conductance from every node to ground (S), so
    that a node held only by windings and capacitors has an equation (SPICE's GMIN)."""

    elements: list
    gmin: float = 1e-12
    state: dict = field(default_factory=dict)

    def __post_init__(self):
        names = [e.name for e in self.elements]
        if len(set(names)) != len(names):
            raise ValueError("two elements of one name")
        self.nodes = sorted({n for e in self.elements for n in (e.n1, e.n2)} - {"0"})
        self.windings = [e for e in self.elements if isinstance(e, Winding)]
        self._branch = [e for e in self.elements if isinstance(e, (L, V))]  # elements with a current of their own
        self.start()

    # -- state
    def start(self):
        """The state at rest before the first step: capacitor voltages, inductor currents, and the diodes as the
        windings' starting currents leave them (conducting where a winding's current has no other way: a magnet at
        current on its crowbar diode). With the diodes all blocking, the first step of a field model had to push the
        magnet's current through a blocked diode before it could open it: 1e9 ohm, which a saturating yoke does not
        survive."""
        self.state = dict(t=None, vc={e.name: [e.v0, e.v0] for e in self.elements if isinstance(e, C)},
                          il={e.name: [e.i0, e.i0] for e in self.elements if isinstance(e, L)},
                          on={e.name: False for e in self.elements if isinstance(e, Diode)}, energy={})  # fmt: skip
        on, I0 = self.state["on"], np.array([float(getattr(w, "i0", 0.0) or 0.0) for w in self.windings])
        if on and np.any(I0 != 0.0):  # a DC estimate: capacitors hold no current, inductors no voltage
            for _ in range(2 * len(on) + 2):
                A, b, B, _S = self._system(0.0, (0.0, 0.0, 0.0), on)
                try:
                    new = self.diodes(np.linalg.solve(A, b + B @ I0), on)
                except np.linalg.LinAlgError:
                    break
                if new == on:
                    break
                on = new
            else:
                on = {k: False for k in on}  # no settled set: as before
            self.state["on"] = on
        return self.state

    def _index(self, n):
        return None if n == "0" else self.nodes.index(n)

    def _system(self, t, coef, on):
        """The nodal equations with the windings as current sources: A x = b + B I, x = (node potentials, branch
        currents of inductors and sources), and S with u = S^T x the windings' voltages."""
        a0, a1, a2 = coef
        nn, nb, nw = len(self.nodes), len(self._branch), len(self.windings)
        A, b, B, S = np.zeros((nn + nb, nn + nb)), np.zeros(nn + nb), np.zeros((nn + nb, nw)), np.zeros((nn + nb, nw))
        A[np.arange(nn), np.arange(nn)] = self.gmin

        def conductance(e, g, i_src=0.0):  # a current g (V1 - V2) + i_src from n1 to n2
            i, j = self._index(e.n1), self._index(e.n2)
            for p, q, sg in ((i, i, 1.0), (j, j, 1.0), (i, j, -1.0), (j, i, -1.0)):
                if p is not None and q is not None:
                    A[p, q] += sg * g
            if i is not None:
                b[i] -= i_src
            if j is not None:
                b[j] += i_src

        for e in self.elements:
            if isinstance(e, R):
                conductance(e, 1.0 / float(e.value(t) if callable(e.value) else e.value))
            elif isinstance(e, Switch):
                conductance(e, 1.0 / (e.r_on if e.is_closed(t) else e.r_off))
            elif isinstance(e, Diode):  # on: i = (v - vf) / r_on
                conductance(e, *((1.0 / e.r_on, -e.vf / e.r_on) if on[e.name] else (1.0 / e.r_off, 0.0)))
            elif isinstance(e, C):  # i = C dv/dt
                v1, v2 = self.state["vc"][e.name]
                conductance(e, e.value * a0, e.value * (a1 * v1 + a2 * v2))
        for k, e in enumerate(self._branch):
            r, i, j = nn + k, self._index(e.n1), self._index(e.n2)
            for p, sg in ((i, 1.0), (j, -1.0)):
                if p is not None:
                    A[p, r] += sg  # its current leaves n1
                    A[r, p] += sg
            if isinstance(e, V):
                b[r] = float(e.value(t) if callable(e.value) else e.value)
            else:  # v = L di/dt
                i1, i2 = self.state["il"][e.name]
                A[r, r] -= e.value * a0
                b[r] = e.value * (a1 * i1 + a2 * i2)
        for k, e in enumerate(self.windings):
            for p, sg in ((self._index(e.n1), 1.0), (self._index(e.n2), -1.0)):
                if p is not None:
                    B[p, k] -= sg  # the winding's current leaves n1
                    S[p, k] += sg
        return A, b, B, S

    @staticmethod
    def solve_with(system, J, r, I0=0.0):
        """(dI, x): the windings' rows J dI - S^T x = r together with the nodal equations A x = b + B (I0 + dI) of
        ``system`` = (A, b, B, S), in one solve. The currents' difference at a node with only windings on it is then a
        row of its own, not a difference of two large voltages."""
        A, b, B, S = system
        nw = B.shape[1]
        K = np.block([[np.asarray(J, float), -S.T], [-B, A]])
        rhs = np.concatenate([r, b + B @ np.broadcast_to(np.asarray(I0, float), nw)])
        big = np.abs(K).max(axis=1)  # the rows' units and conductances (1e-12 to 1e6 S) differ: equilibrated
        y = np.linalg.solve(K / big[:, None], rhs / big)
        return y[:nw], y[nw:]

    def thevenin(self, t, coef, on=None):
        """(U0, Z, solve): the windings' voltages are U0 - Z I at the time t for the step with the coefficients ``coef``
        (of ``bdf``); solve(I) gives the nodes' potentials and branch currents for the windings' currents I. For
        inspection: a time step uses ``solve_with``, since Z I loses its digits where Z is large (module docstring)."""
        A, b, B, S = self._system(t, coef, self.state["on"] if on is None else on)
        X = np.linalg.solve(A, np.column_stack([b, B]))
        return S.T @ X[:, 0], -S.T @ X[:, 1:], lambda I: X[:, 0] + X[:, 1:] @ np.asarray(I, float)

    def diodes(self, x, on):
        """The diodes' states that agree with the solution x: conducting while the current is forward, blocking while
        the voltage is below the threshold."""
        v = lambda n: 0.0 if n == "0" else x[self.nodes.index(n)]
        new = {}
        for e in self.elements:
            if isinstance(e, Diode):
                d = v(e.n1) - v(e.n2)
                new[e.name] = d > e.vf  # on: the current (d - vf) / r_on is forward exactly when d > vf
        return new

    def commit(self, t, x, on, dt=None):
        """Accept the step to t with the solution x: the capacitors' and inductors' histories, the diodes' states, the
        energy dissipated in every resistor, switch and diode over the step (J, rectangle rule on the new values)."""
        v = lambda n: 0.0 if n == "0" else x[self.nodes.index(n)]
        st = self.state
        out = dict(t=t, V={n: float(x[k]) for k, n in enumerate(self.nodes)}, I={}, on=dict(on))
        for e in self.elements:
            d = v(e.n1) - v(e.n2)
            if isinstance(e, C):
                if dt is not None:  # from n1 to n2, by the voltage's change over the step (first order: for the record only)
                    out["I"][e.name] = float(e.value * (d - st["vc"][e.name][0]) / dt)
                st["vc"][e.name] = [d, st["vc"][e.name][0]]
            elif isinstance(e, (R, Switch, Diode)):
                if isinstance(e, R):
                    i = d / float(e.value(t) if callable(e.value) else e.value)
                elif isinstance(e, Switch):
                    i = d / (e.r_on if e.is_closed(t) else e.r_off)
                else:
                    i = (d - e.vf) / e.r_on if on[e.name] else d / e.r_off
                out["I"][e.name] = float(i)
                if dt is not None:
                    st["energy"][e.name] = st["energy"].get(e.name, 0.0) + dt * d * i
        for k, e in enumerate(self._branch):
            out["I"][e.name] = float(x[len(self.nodes) + k])
            if isinstance(e, L):
                st["il"][e.name] = [float(x[len(self.nodes) + k]), st["il"][e.name][0]]
        st["on"], st["t"] = dict(on), t
        out["energy"] = dict(st["energy"])
        return out

    def rows_for(self, circuits, nc, mult=1):
        """This network as rows for a sheet model (``Model2D.step_net``, ``run_circuit``; the 3D models' the same):
        ``circuits`` = {winding name: the field model's circuit it is}, nc the model's number of circuits."""
        return NetworkRows(self, circuits, nc, mult)

    # -- for a page, and for another program
    def netlist(self):
        """The circuit as rows (kind, name, n1, n2, value as text), in the order given: what a page draws or lists."""
        rows = []
        for e in self.elements:
            if isinstance(e, (R, V)):
                val = "f(t)" if callable(e.value) else f"{float(e.value):g} {'ohm' if isinstance(e, R) else 'V'}"
            elif isinstance(e, L):
                val = f"{e.value:g} H, {e.i0:g} A"
            elif isinstance(e, C):
                val = f"{e.value:g} F, {e.v0:g} V"
            elif isinstance(e, Switch):
                val = ("closed" if e.closed else "open") + (f", closes at {e.t_close:g} s" if e.t_close is not None else "") + (f", opens at {e.t_open:g} s" if e.t_open is not None else "")
            elif isinstance(e, Diode):
                val = f"threshold {e.vf:g} V"
            else:
                val = f"{e.i0:g} A at the start"
            rows.append(dict(kind=type(e).__name__, name=e.name, n1=e.n1, n2=e.n2, value=val))
        return rows

    def spice(self, M=None, title="rebco_ai network"):
        """The circuit as a SPICE netlist (text). The windings are inductors with the couplings of the inductance matrix
        M (H, in the windings' order) when it is given, else comments; sources and resistors that depend on time are
        written with their value at t = 0 and a comment. Switch times become voltage-controlled switches on a pulse."""
        out = [f"* {title}"]
        val = lambda e: float(e.value(0.0) if callable(e.value) else e.value)
        for e in self.elements:
            n = f"{e.n1} {e.n2}"
            if isinstance(e, R):
                out.append(f"R{e.name} {n} {val(e):g}" + ("  ; depends on time" if callable(e.value) else ""))
            elif isinstance(e, L):
                out.append(f"L{e.name} {n} {e.value:g} IC={e.i0:g}")
            elif isinstance(e, C):
                out.append(f"C{e.name} {n} {e.value:g} IC={e.v0:g}")
            elif isinstance(e, V):
                out.append(f"V{e.name} {n} {val(e):g}" + ("  ; depends on time" if callable(e.value) else ""))
            elif isinstance(e, Diode):
                out.append(f"D{e.name} {n} dmod_{e.name}")
                out.append(f".model dmod_{e.name} D(Ron={e.r_on:g} Roff={e.r_off:g} Vfwd={e.vf:g})")
            elif isinstance(e, Switch):
                t0 = e.t_close if e.t_close is not None else e.t_open
                lvl = (0, 1) if (e.t_close is not None and not e.closed) else (1, 0)
                out.append(f"S{e.name} {n} ctl_{e.name} 0 smod_{e.name}")
                out.append(f"V_ctl_{e.name} ctl_{e.name} 0 " + (f"PWL(0 {lvl[0]} {t0:g} {lvl[0]} {t0 + 1e-9:g} {lvl[1]})" if t0 is not None else f"{1 if e.closed else 0}"))
                out.append(f".model smod_{e.name} SW(Ron={e.r_on:g} Roff={e.r_off:g} Vt=0.5)")
            elif M is None:
                out.append(f"* winding {e.name} {n}: its voltage comes from the field model, {e.i0:g} A at the start")
        if M is not None:
            M = np.atleast_2d(M)
            for k, e in enumerate(self.windings):
                out.append(f"L{e.name} {e.n1} {e.n2} {M[k, k]:g} IC={e.i0:g}")
            for k in range(len(self.windings)):
                for j in range(k + 1, len(self.windings)):
                    out.append(f"K{self.windings[k].name}{self.windings[j].name} L{self.windings[k].name} L{self.windings[j].name} {M[k, j] / np.sqrt(M[k, k] * M[j, j]):g}")
        return "\n".join([*out, ".end", ""])


class NetworkRows:
    """A ``Network`` in the form the sheet models ask for: ``free`` circuits, ``nz`` extra unknowns z and
    ``rows(t, dt, V, I, z, z_old)`` with their Jacobians. z are the nodes' potentials and the branch currents of the
    network's inductors and sources; the rows are, per winding, V_c = V(n1) - V(n2), and the nodal equations with the
    windings' currents as sources. Capacitors and inductors are stepped by backward Euler from z_old, whatever the
    field model's scheme; a z_old of all zeros is the start, where they have their initial values. A diode conducts
    where the present iterate puts its voltage above its threshold (the rows are piecewise linear in z)."""

    def __init__(self, net, circuits, nc, mult=1):
        self.net, self.nc, self.mult = net, int(nc), mult
        names = [w.name for w in net.windings]
        if set(circuits) != set(names):
            raise ValueError(f"one circuit for each of the network's windings {names}")
        self.free_of = [int(circuits[n]) for n in names]  # in the windings' order
        self.free = sorted(self.free_of)
        self.nz = len(net.nodes) + len(net._branch)

    def _history(self, z_old):
        net, x, start = self.net, np.asarray(z_old, float), not np.any(z_old)
        v = lambda n: 0.0 if n == "0" else x[net.nodes.index(n)]
        for e in net.elements:
            if isinstance(e, C):
                net.state["vc"][e.name] = [e.v0 if start else v(e.n1) - v(e.n2)] * 2
        for k, e in enumerate(net._branch):
            if isinstance(e, L):
                net.state["il"][e.name] = [e.i0 if start else float(x[len(net.nodes) + k])] * 2

    def rows(self, t, dt, V, I, z, z_old):
        net, nw = self.net, len(self.free_of)
        self._history(z_old)
        on = net.diodes(z, None)
        A, b, B, S = net._system(t, bdf(dt), on)
        Iw = np.asarray(I, float)[self.free_of]
        pos = {c: i for i, c in enumerate(self.free)}  # the model wants its rows in the order of ``free``
        r = np.zeros(nw + self.nz)
        jV, jI, jz = np.zeros((nw + self.nz, self.nc)), np.zeros((nw + self.nz, self.nc)), np.zeros((nw + self.nz, self.nz))
        for k, c in enumerate(self.free_of):
            r[pos[c]] = V[c] - S[:, k] @ z
            jV[pos[c], c] = 1.0
            jz[pos[c]] = -S[:, k]
            jI[nw:, c] = -B[:, k]
        r[nw:] = A @ z - b - B @ Iw
        jz[nw:] = A
        return r, jV, jI, jz

    def power(self, t, I, z):
        """W dissipated in the resistors, switches and diodes, by name (all copies)."""
        net, out = self.net, {}
        v = lambda n: 0.0 if n == "0" else z[net.nodes.index(n)]
        on = net.diodes(z, None)
        for e in net.elements:
            d = v(e.n1) - v(e.n2)
            if isinstance(e, R):
                out[e.name] = self.mult * d * d / float(e.value(t) if callable(e.value) else e.value)
            elif isinstance(e, Switch):
                out[e.name] = self.mult * d * d / (e.r_on if e.is_closed(t) else e.r_off)
            elif isinstance(e, Diode):
                out[e.name] = self.mult * d * ((d - e.vf) / e.r_on if on[e.name] else d / e.r_off)
        return out

    def describe(self):
        return dict(netlist=self.net.netlist()[:200], windings={w.name: c for w, c in zip(self.net.windings, self.free_of, strict=True)})


class LumpedWindings:
    """Windings as an inductance matrix M (H) and resistances Rw (ohm; numbers or callable(t, I)), in the network's
    order: u = Rw I + M dI/dt. For tests of a network and for estimates; a field model takes its place otherwise."""

    def __init__(self, M, Rw=0.0):
        self.M = np.atleast_2d(np.asarray(M, float))
        self.Rw = Rw

    def run(self, net, times, order=2):
        """Step the network and the windings through ``times`` (the first is the start). Returns one record per time:
        t, Iw (the windings' currents, an array), and what ``Network.commit`` gives (V per node, I per element). Switch times must be among ``times``; the
        history is restarted at each of them (a first-order step after a jump)."""
        net.start()
        nw = len(net.windings)
        I = [np.array([w.i0 for w in net.windings], float)] * 2
        jumps = {x for e in net.elements if isinstance(e, Switch) for x in (e.t_close, e.t_open) if x is not None}
        out, dt_prev = [dict(t=float(times[0]), Iw=I[0].copy())], None
        for t0, t1 in pairwise(times):
            dt = float(t1 - t0)
            coef = bdf(dt, dt_prev, order)
            on = dict(net.state["on"])
            for _ in range(20):  # until the diodes' states agree with the solution
                Rw = np.diag(np.broadcast_to(np.asarray(self.Rw(t1, I[0]) if callable(self.Rw) else self.Rw, float), (nw,)))
                In, x = net.solve_with(net._system(t1, coef, on), Rw + coef[0] * self.M, -self.M @ (coef[1] * I[0] + coef[2] * I[1]))
                new = net.diodes(x, on)
                if new == on:
                    break
                on = new
            else:
                raise RuntimeError(f"the diodes did not settle in the step to t = {t1:g} s")
            switched = on != net.state["on"]
            rec = net.commit(float(t1), x, on, dt)
            I = [In, I[0]]
            rec["I"].update({w.name: float(v) for w, v in zip(net.windings, In, strict=True)})
            out.append(dict(rec, Iw=In.copy()))
            dt_prev = None if switched or any(abs(t1 - j) < 1e-12 * max(1.0, abs(t1)) for j in jumps) else dt
        return out


def energy_extraction(R_dump, t_switch, I0, V_source=0.0, R_circuit=0.0, crowbar=True):
    """The magnet (winding "magnet") on its power converter, which is switched off at ``t_switch`` (s): the current then
    goes through the dump resistor ``R_dump`` (ohm). Before, the converter holds the voltage ``V_source`` (a number or
    callable(t)) across the magnet and the circuit's resistance ``R_circuit``. crowbar: a free-wheel diode across the
    converter, which carries the current once the converter is off."""
    el = [Winding("magnet", "a", "b", I0), R("circuit", "b", "c", max(float(R_circuit), 1e-9)), V("converter", "d", "0", V_source),
          Switch("converter_switch", "a", "d", t_open=t_switch, closed=True), Switch("dump_switch", "c", "0", t_open=t_switch, closed=True),
          R("dump", "c", "0", R_dump)]  # fmt: skip
    if crowbar:
        el.append(Diode("crowbar", "0", "a"))
    return Network(el)


def cliq(C_cliq, U0, t_cliq, I0, R_cliq=0.0, R_crowbar=1e-4):
    """A magnet in two parts (windings "A" from the terminal to the tap, "B" from the tap to ground), short-circuited
    through its crowbar (``R_crowbar``, ohm), and a CLIQ unit across part A: the capacitor ``C_cliq`` (F) charged to
    ``U0`` (V), closed at ``t_cliq`` (s) through ``R_cliq`` (ohm). The currents become I0 + I_C in one part and
    I0 - I_C in the other (E. Ravaioli, thesis, Twente 2015, chapter 3)."""
    return Network([Winding("A", "a", "tap", I0), Winding("B", "tap", "0", I0), R("crowbar", "0", "a", R_crowbar),
                    C("cliq", "a", "c1", C_cliq, U0), R("cliq_leads", "c1", "c2", max(float(R_cliq), 1e-9)), Switch("cliq_switch", "c2", "tap", t_close=t_cliq)])  # fmt: skip


def esc(C_esc, U0, t_fire, I0, n_coils=1, R_esc=1e-3, R_diode=0.5e-3, V_diode=0.7, R_crowbar=0.5e-3, V_crowbar=0.7):
    """An ESC discharge (energy shift with coupling): the magnet (winding "magnet") free-wheels through its crowbar (a
    diode with the threshold ``V_crowbar`` and ``R_crowbar``, ohm), and each of ``n_coils`` normal-conducting coils
    coupled to it (windings "esc1", "esc2", ...) is a circuit of its own: a capacitor ``C_esc`` (F) charged to ``U0``
    (V) is closed onto the coil at ``t_fire`` (s) through ``R_esc``; when the capacitor's voltage reverses, a free-wheel
    diode (``V_diode``, ``R_diode``) takes the coil's current over. The circuits touch only through the field model's
    mutual inductances: the rising current in the coils takes flux, and with it current, out of the magnet, and the
    coils' field change quenches the conductor. Numbers or one value per coil for C_esc, U0 and t_fire."""
    el = [Winding("magnet", "a", "0", I0), Diode("crowbar", "0", "x", V_crowbar), R("crowbar_r", "x", "a", R_crowbar)]
    per = lambda v: np.broadcast_to(np.asarray(v, float), (n_coils,))
    for k, (c, u, t) in enumerate(zip(per(C_esc), per(U0), per(t_fire), strict=True), start=1):
        e, m, s, d = f"e{k}", f"c{k}", f"s{k}", f"d{k}"
        el += [Winding(f"esc{k}", e, "0"), C(f"cap{k}", e, m, float(c), float(u)), R(f"leads{k}", m, s, R_esc), Switch(f"switch{k}", s, "0", t_close=float(t)),
               Diode(f"freewheel{k}", m, d, V_diode), R(f"freewheel_r{k}", d, e, R_diode)]  # fmt: skip
    return Network(el)


# ---------------------------------------------------------------- rows for the sheet models
def turn_contact_resistance(rho_ct, width, perimeter):
    """Resistance (Ohm) of the contact between a turn and the next: rho_ct (Ohm m^2) over the contact area
    width x perimeter. In the axisymmetric metric perimeter = 2 pi r of the turn.
    rho_ct may be a callable of the temperature (K): the result is then a callable R(T) of the contacts'
    temperatures, one per turn, which ``TurnLadder(R=..., T0=...)`` accepts. Example, a contact that is a
    layer of metal of thickness d: rho_ct = lambda T: rho_metal(T) * d."""
    area = float(width) * np.asarray(perimeter, float)
    if callable(rho_ct):
        return lambda T: np.asarray(rho_ct(np.asarray(T, float)), float) / area
    return float(rho_ct) / area


class Diagonal:
    """Independent rows alpha V_c + beta I_c + gamma = 0 for the circuits in ``free`` = {c: (alpha, beta, gamma)}.
    No extra unknowns. ``mult``: identical copies of the modelled circuits that the magnet consists of (the books
    of ``run_circuit`` are multiplied by it)."""

    nz = 0

    def __init__(self, free, nc, mult=1):
        self.rows_of = {int(c): tuple(float(v) for v in abg) for c, abg in free.items()}
        self.free = sorted(self.rows_of)
        self.nc, self.mult = int(nc), mult

    def rows(self, t, dt, V, I, z, z_old):
        n = len(self.free)
        r = np.zeros(n)
        jV = np.zeros((n, self.nc))
        jI = np.zeros((n, self.nc))
        for i, c in enumerate(self.free):
            a, b, g = self.rows_of[c]
            r[i] = a * V[c] + b * I[c] + g
            jV[i, c] = a
            jI[i, c] = b
        return r, jV, jI, np.zeros((n, 0))

    def describe(self):
        return dict(rows={str(c): list(self.rows_of[c]) for c in self.free[:200]}, rows_listed=min(len(self.free), 200))

    def power(self, t, I, z):
        """W dissipated in the resistors of the rows (beta / alpha, where alpha is not zero), all copies: the
        reading of a row as a resistor in SERIES with a voltage source, P = (beta / alpha) I^2. A row used as a
        contact in parallel with a current source (1, R, -R I_T) dissipates R (I_T - I)^2 instead, which this
        does not return: use ``TurnLadder`` for a winding with contacts."""
        p = 0.0
        for c in self.free:
            a, b, _ = self.rows_of[c]
            if a != 0.0:
                p += b / a * I[c] ** 2
        return dict(resistors=self.mult * p)


class DiodeString:
    """Forward characteristic of a string of diodes, V(I) = m ln(1 + I / I_s) for I >= 0, with
    m = (number in series) x (ideality factor) x kT/q; continued for I < 0 as a straight line with the slope at
    0 (blocking: a conductance I_s / m). ``V(I)`` returns the voltage and dV/dI."""

    def __init__(self, m=0.049, I_s=1.5e-9):
        self.m, self.I_s = float(m), float(I_s)

    def V(self, I):
        if I >= 0.0:
            return self.m * np.log1p(I / self.I_s), self.m / (self.I_s + I)
        return self.m * I / self.I_s, self.m / self.I_s


class TurnLadder:
    """Turn-level ladder of a metal- or no-insulation winding. Turn circuit k (one of ``turns``) carries I_k; its
    contact R_k (Ohm) carries the rest of the terminal current: V_k = R_k (I_T - I_k).
    ``R``: one resistance for all contacts, one per turn, or a callable R(T) of the contacts' temperatures
    (one per turn, K) returning one resistance per turn (``turn_contact_resistance`` with a callable rho_ct
    makes one). A callable needs ``T0``, the temperature (a number or one per turn) until a thermal model says
    otherwise. In a run with a thermal model the temperature of contact k is that of the conductor it heats
    (``contact_heat``; the turn it shunts if None), at the same time level as the conductor's own laws: the
    resistance is part of the fixed point between currents and temperatures, not lagged a step.
    ``loops``: circuits closed on themselves (V = 0), such as separate copper rings.
    ``mult``: identical copies in series that a turn circuit stands for (a model of one of two pancakes with the
    other as its mirror image: 2).
    ``contact_heat``: where the Joule heat R_k (I_T - I_k)^2 of contact k goes when the run has a thermal model.
      "turn"   all of it into turn k, the turn that the contact shunts. The default.
      "split"  half into turn k and half into the next turn of ``turns``, the last contact (no next turn) into
               its own turn; ``turns`` must then be in winding order. The contact as a layer between two
               turns. But the ladder has one contact per turn where a winding of N turns has N - 1 layers, so
               the turns at the two ends receive a half and one and a half contacts' heat: a difference
               between them that the model makes, not the winding.
      None     nowhere: the contacts stay cold (what this package did up to 0.14.0)
      array    (len(turns), nc): the share of contact k that goes into the conductor of circuit c. Rows may sum
               to less than 1: the rest heats something that is not modelled (a co-wound tape, a former).
    Where within one turn pitch the heat belongs is below what a ladder resolves; conduction between the turns
    (``quench.Conduction`` with their insulation) evens it out either way.

    Terminal, by mode:
      supply   I_T(t) prescribed (callable), no extra unknown
      extract  z[0] = I_T is an unknown; the terminal is closed through R_ee and an optional ``DiodeString``:
               mult * sum_k V_k + R_ee I_T + V_diode(I_T) = 0
    ``extract(R_ee, diode)`` switches the mode; the terminal current at the switch is the caller's to hand over
    (``Model2D.run_circuit`` does it through an event). ``terminal_voltage(V)`` is the coil-side voltage
    mult * sum_k V_k, ``power`` the dissipation per element."""

    def __init__(self, nc, turns, R, loops=(), mult=1, I_T=None, contact_heat="turn", T0=None):
        self.nc = int(nc)
        self.turns = [int(c) for c in turns]
        nt = len(self.turns)
        self.R_of_T = R if callable(R) else None
        if self.R_of_T is None:
            self.R = np.broadcast_to(np.asarray(R, float), (nt,)).copy()
        elif T0 is None:
            raise ValueError("a contact resistance that follows the temperature needs T0, the temperature (K) to start from")
        self.contact_heat = contact_heat if contact_heat is None or isinstance(contact_heat, str) else "array"
        if contact_heat is None:
            self.heat_to = None
        elif isinstance(contact_heat, str):
            if contact_heat not in ("split", "turn"):
                raise ValueError("contact_heat must be 'split', 'turn', None or an array (len(turns), nc)")
            self.heat_to = np.zeros((nt, self.nc))
            for k, c in enumerate(self.turns):
                nxt = self.turns[k + 1] if contact_heat == "split" and k + 1 < nt else c
                self.heat_to[k, c] += 0.5
                self.heat_to[k, nxt] += 0.5
        else:
            self.heat_to = np.array(contact_heat, float)
            if self.heat_to.shape != (nt, self.nc):
                raise ValueError(f"a contact_heat array must have the shape (len(turns), nc) = ({nt}, {self.nc})")
            if np.any(self.heat_to < 0.0) or np.any(self.heat_to.sum(axis=1) > 1.0 + 1e-12):
                raise ValueError("the rows of a contact_heat array are shares: not negative, and at most 1 in sum")
        # whose temperature a contact has: the conductor it heats, the turn it shunts if it heats nothing
        self.T_from = np.zeros((nt, self.nc))
        for k, c in enumerate(self.turns):
            if self.heat_to is not None and self.heat_to[k].sum() > 0.0:
                self.T_from[k] = self.heat_to[k] / self.heat_to[k].sum()
            else:
                self.T_from[k, c] = 1.0
        self.T_contact = None
        if self.R_of_T is not None:
            self._at(np.broadcast_to(np.asarray(T0, float), (nt,)))
        self.loops = [int(c) for c in loops]
        self.mult, self.I_T = mult, I_T
        self.R_ee, self.diode = None, None
        self.free = sorted(self.turns + self.loops)
        if len(set(self.free)) != len(self.free):
            raise ValueError("a circuit can be a turn or a loop of the ladder only once")
        self.pos = {c: i for i, c in enumerate(self.free)}
        self.mode = "supply"
        self.nz = 0

    def _at(self, T):
        R = np.asarray(self.R_of_T(T), float)
        if R.shape != (len(self.turns),) or not np.all(np.isfinite(R)) or np.any(R < 0.0):
            raise ValueError(f"R(T) must return one finite, non-negative resistance per turn ({len(self.turns)}), got the shape {R.shape}")
        self.T_contact, self.R = np.array(T, float), R

    def set_temperature(self, T_circuit):
        """Called by the time loop with the conductor temperature of every circuit (nc,; nan where a circuit
        has no sheets). Does nothing unless R follows the temperature."""
        if self.R_of_T is None:
            return
        w = np.where(self.T_from > 0.0, self.T_from, 0.0)
        Tc = np.where(np.isfinite(T_circuit), T_circuit, 0.0)
        if np.any((w > 0.0) & ~np.isfinite(T_circuit)[None, :]):
            raise ValueError("a contact takes its temperature from a circuit that has no sheets")
        self._at(w @ Tc)

    def extract(self, R_ee, diode=None):
        self.mode, self.R_ee, self.diode, self.nz = "extract", float(R_ee), diode, 1

    def supply(self, I_T):
        self.mode, self.I_T, self.nz = "supply", I_T, 0

    def terminal_current(self, t, z):
        if self.mode == "extract":
            return float(z[0])
        if self.I_T is None:
            raise ValueError("TurnLadder in supply mode needs I_T, a callable t -> terminal current (A)")
        return float(self.I_T(t))

    def rows(self, t, dt, V, I, z, z_old):
        nf = len(self.free)
        nr = nf + self.nz
        r = np.zeros(nr)
        jV = np.zeros((nr, self.nc))
        jI = np.zeros((nr, self.nc))
        jz = np.zeros((nr, self.nz))
        IT = self.terminal_current(t, z)
        for k, c in enumerate(self.turns):
            i = self.pos[c]
            r[i] = V[c] + self.R[k] * (I[c] - IT)
            jV[i, c] = 1.0
            jI[i, c] = self.R[k]
            if self.mode == "extract":
                jz[i, 0] = -self.R[k]
        for c in self.loops:
            i = self.pos[c]
            r[i] = V[c]
            jV[i, c] = 1.0
        if self.mode == "extract":
            vd, gd = self.diode.V(IT) if self.diode is not None else (0.0, 0.0)
            r[nf] = self.mult * sum(V[c] for c in self.turns) + self.R_ee * IT + vd
            for c in self.turns:
                jV[nf, c] = self.mult
            jz[nf, 0] = self.R_ee + gd
        return r, jV, jI, jz

    def terminal_voltage(self, V):
        return self.mult * float(sum(V[c] for c in self.turns))

    def describe(self):
        return dict(mode=self.mode, turns=len(self.turns), loops=len(self.loops), contact_resistance_min_ohm=float(self.R.min()),
                    contact_resistance_max_ohm=float(self.R.max()), R_ee_ohm=self.R_ee, contact_heat=self.contact_heat or "none",
                    contact_resistance_follows_temperature=self.R_of_T is not None,
                    diode=None if self.diode is None else dict(m=self.diode.m, I_s=self.diode.I_s))  # fmt: skip

    def heat(self, t, I, z):
        """W deposited in the conductor of each circuit (nc,) by the contacts of ONE copy; None if nowhere."""
        if self.heat_to is None:
            return None
        IT = self.terminal_current(t, z)
        return (self.R * (IT - np.array([I[c] for c in self.turns])) ** 2) @ self.heat_to

    def power(self, t, I, z):
        """W: contacts (all copies), extraction resistor, diodes."""
        IT = self.terminal_current(t, z)
        Ic = np.array([I[c] for c in self.turns])
        out = dict(contacts=self.mult * float(np.sum(self.R * (IT - Ic) ** 2)), ee=0.0, diode=0.0)
        if self.mode == "extract":
            out["ee"] = self.R_ee * IT**2
            if self.diode is not None:
                out["diode"] = self.diode.V(IT)[0] * IT
        return out
