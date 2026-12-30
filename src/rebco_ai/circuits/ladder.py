"""Rows for the sheet models: a diagonal network, a diode string, the ladder of turn-to-turn contacts. The text is in
the package's ``__init__``."""


import numpy as np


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
    ``series``: circuits in series with the terminal that have NO contact across them: an insulated coil (or block)
    beside the turns with contacts (0.122.47). Such a circuit carries the terminal current, I_c = I_T, which is its
    row (a contact resistance that goes to infinity leaves exactly that of a turn's row), and its voltage is part
    of the terminal's: in extraction the dump sees the insulated coil too. A ladder of ``series`` circuits alone
    (no turns) is an insulated coil on a terminal of its own.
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

    def __init__(self, nc, turns, R, loops=(), mult=1, I_T=None, contact_heat="turn", T0=None, series=()):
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
        self.series = [int(c) for c in series]
        self.free = sorted(self.turns + self.loops + self.series)
        if len(set(self.free)) != len(self.free):
            raise ValueError("a circuit can be a turn, a loop or a series circuit of the ladder only once")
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
        for c in self.series:  # no contact to pass it by: the terminal current (a row in amperes)
            i = self.pos[c]
            r[i] = I[c] - IT
            jI[i, c] = 1.0
            if self.mode == "extract":
                jz[i, 0] = -1.0
        if self.mode == "extract":
            vd, gd = self.diode.V(IT) if self.diode is not None else (0.0, 0.0)
            r[nf] = self.mult * sum(V[c] for c in self.turns + self.series) + self.R_ee * IT + vd
            for c in self.turns + self.series:
                jV[nf, c] = self.mult
            jz[nf, 0] = self.R_ee + gd
        return r, jV, jI, jz

    def terminal_voltage(self, V):
        return self.mult * float(sum(V[c] for c in self.turns + self.series))

    def describe(self):
        return dict(mode=self.mode, turns=len(self.turns), loops=len(self.loops), series=len(self.series), contact_resistance_min_ohm=float(self.R.min(initial=np.inf)),
                    contact_resistance_max_ohm=float(self.R.max(initial=0.0)), R_ee_ohm=self.R_ee, contact_heat=self.contact_heat or "none",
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


class Ladders:
    """Several ``TurnLadder``s on the circuits of one model, each on its own terminal: coils with turn-to-turn
    contacts on separate supplies (``coils.Magnet(circuit="separate")``). The coils are coupled through the field
    model's inductances and through nothing else; coils in series on one terminal are ONE ladder of all their turns.

    ladders: {name: TurnLadder}, of the same ``nc`` and ``mult``, no circuit in two of them. The network's unknowns
    z are the terminal currents of the ladders that are in extraction, in the ladders' order: ``z_of(name=I_T, ...)``
    builds them for an event that switches one (``net[name].extract(R_ee)``; ``return net.z_of(name=I_T(t))``).
    ``power`` and the books of a run carry every ladder's elements under "name: element"; a network of several
    terminals has no ``terminal_current``: ask ``net[name]``."""

    def __init__(self, ladders):
        self.ladders = dict(ladders)
        if not self.ladders:
            raise ValueError("no ladder")
        first = next(iter(self.ladders.values()))
        self.nc, self.mult = first.nc, first.mult
        free = [c for lad in self.ladders.values() for c in lad.free]
        if any(lad.nc != self.nc or lad.mult != self.mult for lad in self.ladders.values()):
            raise ValueError("the ladders are on one model: the same nc, and the same mult (the copies the model stands for)")
        if len(set(free)) != len(free):
            raise ValueError("a circuit can be in one ladder only")
        self.free = sorted(free)

    def __getitem__(self, name):
        return self.ladders[name]

    @property
    def nz(self):
        return sum(lad.nz for lad in self.ladders.values())

    def _split(self, z):
        z, out, a = np.asarray(z, float).reshape(-1), {}, 0
        for n, lad in self.ladders.items():
            out[n] = z[a : a + lad.nz]
            a += lad.nz
        return out

    def z_of(self, **currents):
        """The unknowns z from the terminal currents (A) of the ladders that are in extraction, by name."""
        need = [n for n, lad in self.ladders.items() if lad.nz]
        if set(currents) != set(need):
            raise ValueError(f"the ladders in extraction are {need}: give the terminal current of each, and of no other")
        return np.array([float(currents[n]) for n in need])

    def rows(self, t, dt, V, I, z, z_old):
        zs, zo = self._split(z), self._split(z_old if z_old is not None else z)
        r, jV, jI, jz, a = [], [], [], [], 0
        for n, lad in self.ladders.items():
            r_, jV_, jI_, jz_ = lad.rows(t, dt, V, I, zs[n], zo[n])
            full = np.zeros((len(r_), self.nz))
            full[:, a : a + lad.nz] = jz_
            a += lad.nz
            r, jV, jI, jz = [*r, r_], [*jV, jV_], [*jI, jI_], [*jz, full]
        return np.concatenate(r), np.vstack(jV), np.vstack(jI), np.vstack(jz)

    def set_temperature(self, T_circuit):
        for lad in self.ladders.values():
            lad.set_temperature(T_circuit)

    def heat(self, t, I, z):
        zs = self._split(z)
        parts = [lad.heat(t, I, zs[n]) for n, lad in self.ladders.items()]
        parts = [p for p in parts if p is not None]
        return sum(parts) if parts else None

    def power(self, t, I, z):
        zs = self._split(z)
        return {f"{n}: {k}": v for n, lad in self.ladders.items() for k, v in lad.power(t, I, zs[n]).items()}

    def describe(self):
        return {f"{n}: {k}": v for n, lad in self.ladders.items() for k, v in lad.describe().items()}


class LadderNetwork:
    """A ``circuits.Network`` whose windings are ladders (0.122.47): coils with turn-to-turn contacts on a circuit
    of resistors, sources, switches and diodes, where ``TurnLadder`` alone knows a prescribed terminal current or
    one dump resistor.

    net: the ``Network``. ladders: {winding name: ``TurnLadder``}, one per winding of the network, on one model
    (the same ``nc`` and ``mult``; no circuit in two of them). Their own terminal settings (``I_T``, ``extract``)
    are not used: every ladder's terminal current is an unknown here, and the network closes it.

    Nothing is formulated anew; the rows are the two networks' own, joined at the terminals:
    - every turn's row, V_k + R_k (I_k - I_T) = 0, and I = I_T for a circuit in ``series``, with I_T the unknown
      terminal current of that turn's ladder;
    - the network's rows (``NetworkRows``) with, as the voltage and current of a winding, the ladder's terminal
      voltage mult x (sum of its turns' and series circuits' voltages) and I_T.
    The unknowns z are the network's (node potentials, branch currents), then one terminal current per winding in
    the network's order: ``z_of(I_T={name: A})`` builds a z to start from or to hand over at an event.
    The books: ``power`` gives every ladder's contacts under "name: contacts" and the network's elements by their
    names; the network is ONE circuit (its elements are not multiplied by ``mult``, which counts the copies of
    the coils in series behind each terminal)."""

    def __init__(self, net, ladders):
        from .network import NetworkRows

        names = [w.name for w in net.windings]
        if set(ladders) != set(names):
            raise ValueError(f"one ladder for each of the network's windings {names}")
        self.net, self.ladders = net, {n: ladders[n] for n in names}
        lads = list(self.ladders.values())
        self.nc, self.mult = lads[0].nc, lads[0].mult
        if any(lad.nc != self.nc or lad.mult != self.mult for lad in lads):
            raise ValueError("the ladders are on one model: the same nc, and the same mult (the copies the model stands for)")
        free = [c for lad in lads for c in lad.free]
        if len(set(free)) != len(free):
            raise ValueError("a circuit can be in one ladder only")
        self.free = sorted(free)
        self._pos = {c: i for i, c in enumerate(self.free)}
        self.inner = NetworkRows(net, {n: k for k, n in enumerate(names)}, len(names), 1)  # the windings as circuits 0, 1, ... of their own
        self.nw = len(names)
        self.nz = self.inner.nz + self.nw

    def __getitem__(self, name):
        return self.ladders[name]

    def z_of(self, I_T=None, z=None):
        """The unknowns: the network's own ``z`` (default zero: at rest) and the terminal currents {name: A} (default zero)."""
        out = np.zeros(self.nz)
        if z is not None:
            out[: self.inner.nz] = np.asarray(z, float)
        for n, v in (I_T or {}).items():
            out[self.inner.nz + list(self.ladders).index(n)] = float(v)
        return out

    def at_start(self, z):
        """Whether z is the network's start: its own unknowns all zero, whatever the terminal currents are. Its
        capacitors and inductors then have their initial values, which z does not hold, and z is no history for the
        step after (``NetworkRows``). ``z_of(I_T=...)`` without ``z=`` is such a start: a magnet at current handed
        to a network at its initial state. (Until 0.122.53 the time loop asked whether ALL of z was zero, so a
        terminal current made a history of it, and the second step of a BDF2 run combined an inductor's current
        or a capacitor's voltage with zero instead of its initial value.)"""
        return not np.any(np.asarray(z, float)[: self.inner.nz])

    def terminal_currents(self, z):
        return dict(zip(self.ladders, np.asarray(z, float)[self.inner.nz :].tolist(), strict=True))

    def terminal_voltages(self, V):
        return {n: lad.terminal_voltage(V) for n, lad in self.ladders.items()}

    def rows(self, t, dt, V, I, z, z_old):
        nzi, nw, nf = self.inner.nz, self.nw, len(self.free)
        z = np.asarray(z, float)
        zo = z if z_old is None else np.asarray(z_old, float)
        IT = z[nzi:]
        r = np.zeros(nf + nzi + nw)
        jV, jI, jz = np.zeros((len(r), self.nc)), np.zeros((len(r), self.nc)), np.zeros((len(r), self.nz))
        for w, lad in enumerate(self.ladders.values()):
            for k, c in enumerate(lad.turns):
                i = self._pos[c]
                r[i] = V[c] + lad.R[k] * (I[c] - IT[w])
                jV[i, c], jI[i, c], jz[i, nzi + w] = 1.0, lad.R[k], -lad.R[k]
            for c in lad.loops:
                r[self._pos[c]], jV[self._pos[c], c] = V[c], 1.0
            for c in lad.series:
                i = self._pos[c]
                r[i] = I[c] - IT[w]
                jI[i, c], jz[i, nzi + w] = 1.0, -1.0
        Vw = np.array([lad.terminal_voltage(V) for lad in self.ladders.values()])
        ri, jVi, jIi, jzi = self.inner.rows(t, dt, Vw, IT, z[:nzi], zo[:nzi])
        r[nf:] = ri
        for w, lad in enumerate(self.ladders.values()):  # a winding's voltage is its ladder's terminal voltage, its current the terminal current
            for c in lad.turns + lad.series:
                jV[nf:, c] = lad.mult * jVi[:, w]
        jz[nf:, :nzi], jz[nf:, nzi:] = jzi, jIi
        return r, jV, jI, jz

    def set_temperature(self, T_circuit):
        for lad in self.ladders.values():
            lad.set_temperature(T_circuit)

    def _contact_currents(self, I, z):
        IT = np.asarray(z, float)[self.inner.nz :]
        return [(lad, IT[w] - np.array([I[c] for c in lad.turns])) for w, lad in enumerate(self.ladders.values())]

    def heat(self, t, I, z):
        """W deposited in the conductor of each circuit (nc,) by the contacts of ONE copy; None if nowhere."""
        parts = [(lad.R * d**2) @ lad.heat_to for lad, d in self._contact_currents(I, z) if lad.heat_to is not None]
        return sum(parts) if parts else None

    def power(self, t, I, z):
        out = {f"{n}: contacts": lad.mult * float(np.sum(lad.R * d**2)) for n, (lad, d) in zip(self.ladders, self._contact_currents(I, z), strict=True)}
        return {**out, **self.inner.power(t, np.asarray(z, float)[self.inner.nz :], np.asarray(z, float)[: self.inner.nz])}

    def describe(self):
        return dict(ladders={n: lad.describe() for n, lad in self.ladders.items()}, **self.inner.describe())
