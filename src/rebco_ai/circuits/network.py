"""Networks of nodes and elements, and their coupling to a field model. The text is in the package's ``__init__``."""

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from ..linalg.stepctl import bdf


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
    windings' currents as sources. Capacitors and inductors are stepped by backward Euler from z_old over dt. A model
    that takes a BDF2 step as an Euler step of length dt / a0 from a combination of its last two states
    (``linalg.stepctl.bdf2_as_euler``) hands over the same combination of the last two z, and the network's elements
    then take that BDF2 step too (0.122.25; until then the sheet models handed over the last z alone, and every
    rate in the network was 3/2 too large). A z_old of all zeros is the start, where they have their initial values:
    it is no history, and the models take the step after it as an Euler step. A diode conducts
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
