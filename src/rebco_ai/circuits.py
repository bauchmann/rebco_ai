"""Electrical networks around a magnet: sources, resistors, inductors, capacitors, switches and diodes between nodes,
and the magnet's windings as elements whose voltage a field model supplies.

A network is a list of elements between named nodes, as in a SPICE netlist ("0" is ground). A ``Winding`` is a set
of turns in series: it carries the current I from its first node to its second and has the voltage

    V(n1) - V(n2) = u = R_quench I + length x d(flux linkage)/dt,

which only the field model knows. For the field model the rest of the network is, at every time step, a linear
relation between the windings' voltages and currents (its Thevenin equivalent at the windings' terminals),

    u = U0 - Z I,           U0 (n_w,), Z (n_w, n_w),

so the windings' currents join the field equations as n_w unknowns with n_w rows, solved together: nothing of the
circuit is lagged behind the field. Capacitors and inductors are stepped with the same implicit rule as the field
(``bdf`` gives its coefficients: backward Euler or the variable-step BDF2). Switches change at given times, which
the caller must put among the times stepped to; diodes are ideal with a threshold and are found by repeating the step
until every diode's state agrees with its current or voltage.

What this is for: energy extraction (a switch opens onto a dump resistor), CLIQ (a charged capacitor across part of
the winding: two windings, two currents), ESC coils (windings of their own with capacitor and free-wheel diode), a
crowbar across the power converter. ``Network.netlist`` is what a page displays; ``Network.spice`` writes the same
circuit for a SPICE program, the windings as coupled inductors when their inductance matrix is given.

``LumpedWindings`` stands in for the field model where an inductance matrix is enough: tests, and estimates.
"""

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

__all__ = ["C", "Diode", "L", "LumpedWindings", "Network", "R", "Switch", "V", "Winding", "bdf", "cliq", "energy_extraction", "esc"]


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
        """The state at rest before the first step: capacitor voltages, inductor currents, diodes off."""
        self.state = dict(t=None, vc={e.name: [e.v0, e.v0] for e in self.elements if isinstance(e, C)},
                          il={e.name: [e.i0, e.i0] for e in self.elements if isinstance(e, L)},
                          on={e.name: False for e in self.elements if isinstance(e, Diode)}, energy={})  # fmt: skip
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

    def thevenin(self, t, coef, on=None):
        """(U0, Z, solve): the windings' voltages are U0 - Z I at the time t for the step with the coefficients ``coef``
        (of ``bdf``); solve(I) gives the nodes' potentials and branch currents for the windings' currents I."""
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
                U0, Z, solve = net.thevenin(t1, coef, on)
                Rw = np.diag(np.broadcast_to(np.asarray(self.Rw(t1, I[0]) if callable(self.Rw) else self.Rw, float), (nw,)))
                In = np.linalg.solve(Rw + coef[0] * self.M + Z, U0 - self.M @ (coef[1] * I[0] + coef[2] * I[1]))
                x = solve(In)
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
