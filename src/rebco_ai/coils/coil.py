"""A coil in the cross-section as an object (``CrossSection``; ``Coil`` with a ROXIE input's record): its turns, blocks, conductors and currents, and what is computed from
them: the strands' positions and currents, harmonics, margins on the load line, the electrical order of the turns,
the inputs of a quench model, a strand model of the dynamic effects, and the coil in its yoke (``Magnet``).

Filled by a reader (``io.roxie.read_coil`` for ROXIE's ``.data`` and ``.cadata`` files) or by hand from the generators
of ``coils.cross_section``. Until 0.121.0 these were ``roxie.RoxieCoil`` and ``roxie.RoxieMagnet``. The conventions
are ROXIE's, so that its numbers come out; the text of ``io.roxie`` lists them."""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import cKDTree

from ..em2d.iron import Iron
from ..em2d.model import Model2D
from ..kernels.log2d import Images
from ..materials.lts import check_self_field
from .cross_section import line_field, line_harmonics, sheets_of

__all__ = ["Coil", "CrossSection", "Magnet", "NotSupported"]


class NotSupported(NotImplementedError):
    """What was asked for is not built: an input that would change the coil and is not read, or a model outside
    what the strand model covers. The message says what."""


@dataclass
class CrossSection:
    """A coil in the plane, whatever it was read or built from (``docs/dev/COIL_INTERFACE.md``, DECISIONS D75).

    turns: every turn of the cross-section (``coils.Turn``), symmetric ones written out, with ``group`` the number of
    its block and ``sign`` the direction of its current; primary: how many of the turns are the coil's own, which
    come first (the others are their copies under the coil's symmetry); current: A per block; n: {block: (n1, n2)},
    the points across and along a cable; conductor: {block: its conductor}; symmetry: (about x = 0, about y = 0), the
    parity of the potential there, +1 even, -1 odd, 0 for no symmetry line: what a yoke may be reduced by.
    metric: "cartesian" (the plane of a long magnet; currents per metre of length) or "axi" (the r-z plane of a
    winding about the axis: a turn's x is z and its y is r).
    contact: the resistance times area between a turn and the next (ohm m^2; a number or a callable of the
    temperature; or {block: either} where the blocks differ), None for insulated turns in series. With a contact every turn is a circuit of its own and the
    turns form a ladder (``network``). In {block: ...} a block that is left out (or given None) is insulated: its
    turns are one circuit in series with the ladder's terminal (0.122.47; ``ladder_circuits``). A ladder needs the length of a turn: 2 pi r in "axi"; in "cartesian" it has to
    be given, ``turn_length`` (m: one number, one per turn of ``turns``, or a callable of the turn), since a
    cross-section does not know how its ends are wound. Per unit length a contact has no equation; with the
    turn's length lumped it has (``circuits.TurnLadder``).

    ``Coil`` is this with what a ROXIE input says beyond it. Built by hand it needs no file:
    ``CrossSection(turns, len(turns), {1: I}, {1: (2, 18)}, {1: conductor})`` with the turns of ``cos_theta_block``
    or ``arc_layer``."""

    turns: list
    primary: int
    current: dict
    n: dict
    conductor: dict
    symmetry: tuple = (0, 0)
    metric: str = "cartesian"
    contact: object = None
    turn_length: object = None

    @classmethod
    def symmetric(cls, turns, current, n, conductor, symmetry, **kw):
        """The cross-section from the turns of its symmetric part (x > 0 where x = 0 is a symmetry line, y > 0
        likewise): the copies are written out, each with the sign the parity gives its current. kw: ``metric``,
        ``contact``, ``turn_length`` (a list there is per turn of the part given; the copies take their turn's)."""
        px, py = symmetry
        maps = [(sx, 0.0, 0.0, sy, (px if sx < 0 else 1.0) * (py if sy < 0 else 1.0)) for sx in ((1.0, -1.0) if px else (1.0,)) for sy in ((1.0, -1.0) if py else (1.0,))]
        turns = list(turns)
        if np.ndim(kw.get("turn_length")) == 1:
            kw["turn_length"] = list(kw["turn_length"]) * len(maps)
        return cls(turns + [t.mapped(m) for m in maps[1:] for t in turns], len(turns), dict(current), dict(n), dict(conductor), symmetry=(px, py), **kw)

    def model(self, **kw):
        """The coil as unknown currents in its conductors. Every conductor says what it is in a cross-section
        (``in_cross_section``, DECISIONS D75), and the model is the one of that answer:

          tapes and stacks of tapes   ``em2d.model.Model2D``: every tape a line of sheet across its turn, the turns of
              the symmetric part as unknowns and the others as images. One circuit, whose current (A) is that of the
              block with the largest ``current``; the other blocks carry it in the ratio of their ``current``.
              With a ``contact`` every turn of the symmetric part is a circuit of its own, in the order of
              ``turns``, with its length lumped (``ell``) in the Cartesian plane; ``network(model)`` is the ladder
              that closes them, for ``Model2D.run_circuit``.
              lines: lines per turn (or {block: lines}) where fewer than the tapes are to be modelled; each then
              stands for several tapes and needs their law, ``law=`` (or {block: law}). ne, grade: elements along a
              line and their grading towards the edges; iron: an ``em2d.iron.Iron``; further keywords go to ``Model2D``.
          cables of round strands     ``em2d.strands.StrandDynamics``: ``model(current=...)`` is ``dynamics(current)``.

        A coil whose blocks give different answers is refused: the two models are not coupled."""
        kind, parts = _parts(self)
        return kind.model(self, parts, **kw)

    def turn_lengths(self):
        """The length of every turn of ``turns`` (m): 2 pi r of its middle in "axi", ``turn_length`` in the plane."""
        if self.metric == "axi":
            return np.array([2.0 * np.pi * t.to_global(0.5 * t.cable.width, 0.0)[1] for t in self.turns])
        L = self.turn_length
        if L is None:
            raise ValueError("a cross-section in the plane does not know the length of its turns: give turn_length (m)")
        if callable(L):
            return np.array([float(L(t)) for t in self.turns])
        return np.broadcast_to(np.asarray(L, float), (len(self.turns),)).copy()

    def network(self, model, I_T=None, mult=1, **kw):
        """The ladder of the turn-to-turn contacts, ``circuits.TurnLadder``, for ``model.run_circuit``: turn k of
        the model's turns has the contact resistance ``contact`` over its width times its length. I_T: the terminal
        current, callable(t). mult: the identical copies in series that the modelled turns stand for (a model of one
        of two pancakes with the other as its mirror image: 2; the return leg of a turn in the plane is NOT a
        copy, its length is in ``turn_length``). kw: ``loops``, ``contact_heat``, ``T0`` of ``TurnLadder``."""
        from ..circuits import TurnLadder

        if self.contact is None:
            raise ValueError("insulated turns in series have no network: the model's one circuit carries the coil's current")
        circ, with_contact, series = self.ladder_circuits()
        return TurnLadder(model.nc, circ[with_contact], self._contact_resistance(with_contact), mult=mult, I_T=I_T, series=series, **kw)

    def ladder_circuits(self):
        """(the model's circuit of every modelled turn, the modelled turns that have a contact, the circuits of the
        insulated blocks) of a cross-section with ``contact``. A turn with a contact is a circuit of its own; the
        turns of a block without one are ONE circuit, in series with the terminal. The circuits are numbered as the
        turns come, so with a contact on every block turn k is circuit k."""
        idx, _ = _symmetric_indices(self)
        has = lambda g: not isinstance(self.contact, dict) or self.contact.get(g) is not None
        circ, of_block, n = [], {}, 0
        for i in idx:
            g = self.turns[i].group
            if has(g):
                circ.append(n)
                n += 1
            else:
                if g not in of_block:
                    of_block[g] = n
                    n += 1
                circ.append(of_block[g])
        circ = np.array(circ, int)
        return circ, np.array([k for k, i in enumerate(idx) if has(self.turns[i].group)], int), sorted(of_block.values())

    def _contact_resistance(self, which):
        """The contact resistances (ohm) of the modelled turns ``which`` (their numbers among the modelled ones): one
        per turn, or a callable of their temperatures where a contact follows the temperature."""
        idx, _ = _symmetric_indices(self)
        idx = idx[np.asarray(list(which), int)]
        area = np.array([self.turns[i].cable.width for i in idx]) * self.turn_lengths()[idx]
        rho = self.contact
        if not isinstance(rho, dict):
            return (lambda T: np.asarray(rho(np.asarray(T, float)), float) / area) if callable(rho) else float(rho) / area
        per = [rho[self.turns[i].group] for i in idx]
        if not any(callable(c) for c in per):
            return np.array([float(c) for c in per]) / area
        return lambda T: np.array([float(c(Tk)) if callable(c) else float(c) for c, Tk in zip(per, np.broadcast_to(np.asarray(T, float), (len(per),)), strict=True)]) / area

    def heat(self, model, T0, between=None, inside=None, shells=None, edges=None, **kw):
        """The heat model of the coil and its coupling to ``model`` (this cross-section's ``model()`` of tapes),
        ``quench.sheets2d.Conduction`` for ``model.run(..., thermal=)`` and ``run_circuit``: every line of sheet a
        line of the heat model with its conductor's layup, the lines of a turn and the turns exchanging heat.

        T0: the start temperature (K).
        between: what lies between two turns that face each other across their broad faces. A thermal law: a layer
            of it as thick as the two turns' insulation (``CableEnvelope.ins_thick``); (thickness in m, law); or a
            dict for ``thermal.Interface`` (h=, layer=, R_extra=, n_layer=, cap=). None: the turns exchange no heat.
            Which turns face each other is found from the geometry (``facing_turns``).
        inside: the same between neighbouring lines of one turn, with no default thickness. None: none.
        edges: what lies between two turns that meet at their narrow edges (a turn and the one beside it in the
            next layer). A thermal law: a layer of it as thick as the two turns' edge insulation
            (``CableEnvelope.ins_width``); (thickness in m, law); or dict(h=, gap=) with h in W/(m^2 K), a number or
            a callable of T, and gap the largest distance between the edges that counts. None: none.
            Each line of sheet ends in one node at the edge, so this is lumped: from the end of a line to the
            ends of the lines it meets, over the part of their bare thickness that overlaps (times 2 pi r in r-z).
            A layer (a law, or (thickness, law)) is one element of it through its thickness, a block named
            "edges": the conductance k(T) / thickness, and the layer's heat capacity, half at each of the two
            ends, so that the heat book counts what the layer stores (0.122.47; before, a conductance alone).
            dict(h=, gap=) is a conductance and nothing else, ``thermal.Links`` named "edges": it names no
            material whose capacity could be taken. Which turns meet is found from the geometry (``edge_turns``).
        shells: {block: (thermal law, thickness in m of ONE tape)} where the conductors do not bring their layup
            (``Tape(law, layup)`` does, D70). A line that stands for several tapes has their thickness.
        Further keywords go to ``Conduction.on_model``: cooling and other bodies (``robin``, ``links``,
        ``interfaces``, ``extra_nodes``, ``extra_blocks``), ``fixed``, ``dT_max``, ``T_stop``, ``order``.

        Not in it: the turns that are images, which by the symmetry have the temperatures of their originals (so no
        heat crosses a symmetry line)."""
        from ..conductors.tape import heat_of
        from ..quench.sheets2d import Conduction

        sec = getattr(model, "section", None)
        if sec is None or len(sec["turn"]) != len(model.sheets):
            raise ValueError("heat() takes the model that this cross-section's model() made of its tapes")
        _, parts = _parts(self)
        own = {g: (tuple(shells[g]) if shells and g in shells else heat_of(parts[g].conductor, f"block {g}")) for g in parts}
        sheet_shells = {k: (own[g][0], own[g][1] * n) for k, (g, n) in enumerate(zip(sec["block"].tolist(), sec["tapes"].tolist(), strict=True))}
        first = {int(k): i for i, (k, j) in enumerate(zip(sec["turn"], sec["line"], strict=True)) if j == 0}
        pairs = list(kw.pop("pairs", ()))
        if inside is not None:
            idx, _ = _symmetric_indices(self)
            for k, i in first.items():
                nl, c = int(sec["lines"][i]), self.turns[idx[k]].cable
                step = 0.5 * (c.t_inner + c.t_outer) / nl
                pairs += [(i + j, i + j + 1, _layer(inside, 0.0, f"turn {k + 1} lines {j + 1}-{j + 2}", 1.5 * step)) for j in range(nl - 1)]
        if between is not None:
            for k, q, a, b, d0 in self.facing_turns(model):
                idx, _ = _symmetric_indices(self)
                ins = self.turns[idx[k]].cable.ins_thick + self.turns[idx[q]].cable.ins_thick
                pairs.append((a, b, _layer(between, ins, f"turns {k + 1}-{q + 1}", 1.5 * d0)))
        if edges is not None:
            given = kw.pop("links", ())
            link, layer = self._edge_links(model, edges)
            kw["links"] = (lambda p, blocks: [*(given(p, blocks) if callable(given) else given), link]) if link is not None else given
            if layer is not None:
                kw["extra_blocks"] = [*kw.get("extra_blocks", ()), layer]
        return Conduction.on_model(model, sheet_shells, T0=T0, pairs=pairs, **kw)

    def edge_turns(self, model, gap, reach=1.5):
        """[(turn k, its end, turn q, its end, offset, sense)]: the pairs of modelled turns that meet at their narrow
        edges. An end is 0 (the inner edge, where a line of sheet starts) or 1 (the outer one). Two turns meet if
        they are parallel (within 25 degrees), the edge of q lies beyond the edge of k along k's width by no more
        than ``reach`` x gap, and their thicknesses overlap there. offset: the position of q's mid-plane in k's
        thickness coordinate (m); sense: +1 if q's thickness coordinate runs as k's, -1 if against it."""
        sec = model.section
        idx, _ = _symmetric_indices(self)
        ks = sorted({int(k) for k in sec["turn"]})
        frame = {}
        for k in ks:
            t = self.turns[idx[k]]
            e = np.array([np.cos(t.angle), np.sin(t.angle)])
            frame[k] = (t, e, np.array([-e[1], e[0]]), [t.to_global(0.0, 0.0), t.to_global(t.cable.width, 0.0)], [t.cable.half(0.0), t.cable.half(t.cable.width)])
        out = []
        for k in ks:
            _, ek, nk, ends_k, half_k = frame[k]
            for q in ks:
                if q <= k:
                    continue
                _, eq, nq, ends_q, half_q = frame[q]
                if abs(ek @ eq) < 0.9:
                    continue
                for a in (0, 1):
                    for b in (0, 1):
                        d = ends_q[b] - ends_k[a]
                        along, across = float(d @ ek) * (1.0 if a else -1.0), float(d @ nk)
                        beyond = float((ends_q[1 - b] - ends_q[b]) @ ek) * (1.0 if a else -1.0)  # q extends away from k
                        if 0.0 < along <= reach * gap and beyond > 0.0 and abs(across) < half_k[a] + half_q[b]:
                            out.append((k, a, q, b, across, 1.0 if nk @ nq > 0.0 else -1.0))
        return out

    def _edge_links(self, model, edges):
        """What crosses the narrow edges, (links, block): of a conductance per area the ``thermal.Links``; of a
        layer a ``thermal.Block`` of one line element per pair of ends, as long as the layer is thick and as wide
        as the two lines overlap, which conducts as the link would and holds the layer's heat capacity. (None,
        None) where no turns meet."""
        from ..quench.sheets2d import Conduction
        from ..thermal import Block, Links

        sec = model.section
        idx, _ = _symmetric_indices(self)
        first = {int(k): i for i, (k, j) in enumerate(zip(sec["turn"], sec["line"], strict=True)) if j == 0}
        nl = {k: int(sec["lines"][i]) for k, i in first.items()}
        cab = {k: self.turns[idx[k]].cable for k in first}
        if isinstance(edges, dict):
            if "h" not in edges or "gap" not in edges:
                raise ValueError("edges as a dict is dict(h=, gap=): the conductance per area in W/(m^2 K) and the largest distance between two edges that meet")
            law, h, gap_of = None, edges["h"], lambda k, q: float(edges["gap"])
            per_area = (lambda T, t: np.asarray(h(T), float)) if callable(h) else (lambda T, t: np.full(np.shape(T), float(h)))
            thick = lambda k, q: 1.0
        else:
            given, law = (float(edges[0]), edges[1]) if isinstance(edges, (tuple, list)) else (None, edges)
            thick = lambda k, q: given if given is not None else cab[k].ins_width + cab[q].ins_width
            gap_of = thick
            per_area = lambda T, t: law.k(T) / t
        if any(not thick(k, q) > 0.0 for k in first for q in first if q > k):
            raise ValueError("edges: the turns' envelopes have no edge insulation to take the layer's thickness from: give (thickness in m, thermal law)")
        ni, nj, area, tk, ov_, rad = [], [], [], [], [], []
        node = lambda k, j, end: Conduction.first_node(model, first[k] + j) + (model.sheets[first[k] + j].ne if end else 0)
        for k, a, q, b, off, sense in self.edge_turns(model, max(gap_of(k, q) for k in first for q in first if q > k)):
            hk, hq = cab[k].half(cab[k].width if a else 0.0), cab[q].half(cab[q].width if b else 0.0)
            radius = float(self.turns[idx[k]].to_global(cab[k].width if a else 0.0, 0.0)[1]) if self.metric == "axi" else 0.0
            depth = 2.0 * np.pi * radius if self.metric == "axi" else 1.0
            for i in range(nl[k]):  # line i of k spans [-hk + 2 hk i / n, -hk + 2 hk (i + 1) / n] of k's thickness
                lo, hi = -hk + 2.0 * hk * i / nl[k], -hk + 2.0 * hk * (i + 1) / nl[k]
                for j in range(nl[q]):
                    c = np.sort(off + sense * np.array([-hq + 2.0 * hq * j / nl[q], -hq + 2.0 * hq * (j + 1) / nl[q]]))
                    ov = min(hi, c[1]) - max(lo, c[0])
                    if ov > 1e-12 * (hk + hq):
                        ni.append(node(k, i, a))
                        nj.append(node(q, j, b))
                        area.append(ov * depth)
                        tk.append(thick(k, q))
                        ov_.append(ov)
                        rad.append(radius)
        if not ni:
            return None, None
        area, tk = np.array(area), np.array(tk)
        if law is None:
            return Links(ni, nj, lambda T: per_area(T, tk) * area, name="edges"), None
        # the layer as elements of their own geometry: the two ends are where the lines end, the element is as
        # long as the layer is thick (in r-z at the edge's radius), whatever the distance of the two nodes
        coords = np.zeros((len(ni), 2, 2))
        coords[:, 1, 0] = tk
        coords[:, :, 1] = np.array(rad)[:, None]
        return None, Block(np.column_stack([ni, nj]), law, weight=np.array(ov_), name="edges", axisym=self.metric == "axi", coords=coords)

    def facing_turns(self, model, reach=1.5):
        """[(turn k, turn q, sheet a, sheet b, d0)]: the pairs of modelled turns that face each other across their
        broad faces, with the outer lines of sheet through which they do and the distance d0 (m) those lines have
        when the two insulated turns touch. Two turns face each other if their nearest outer lines are parallel
        (within 25 degrees), overlap along their width and are no further apart than ``reach`` x d0: a turn's
        second neighbour is at least 2 d0 away."""
        sec = model.section
        idx, _ = _symmetric_indices(self)
        first = {int(k): i for i, (k, j) in enumerate(zip(sec["turn"], sec["line"], strict=True)) if j == 0}
        nl = {k: int(sec["lines"][i]) for k, i in first.items()}
        cab = {k: self.turns[idx[k]].cable for k in first}
        thick = {k: 0.5 * (c.t_inner + c.t_outer) for k, c in cab.items()}
        mid = np.array([self.turns[idx[k]].to_global(0.5 * cab[k].width, 0.0) for k in sorted(first)])
        far = max(thick[k] / nl[k] + 2.0 * cab[k].ins_thick for k in first)
        out = []
        for k, q in sorted(cKDTree(mid).query_pairs(float(np.hypot(reach * far, max(c.width for c in cab.values()))))):
            d0 = 0.5 * (thick[k] / nl[k] + thick[q] / nl[q]) + cab[k].ins_thick + cab[q].ins_thick
            best = None
            for a in {first[k], first[k] + nl[k] - 1}:
                for b in {first[q], first[q] + nl[q] - 1}:
                    sa, sb = model.sheets[a], model.sheets[b]
                    ta, tb = sa.p2 - sa.p1, sb.p2 - sb.p1
                    La, Lb = np.linalg.norm(ta), np.linalg.norm(tb)
                    if abs(ta @ tb) < 0.9 * La * Lb:
                        continue
                    u = np.sort([(sb.p1 - sa.p1) @ ta, (sb.p2 - sa.p1) @ ta]) / La**2
                    if min(u[1], 1.0) - max(u[0], 0.0) <= 1e-6:
                        continue
                    r = 0.5 * (sb.p1 + sb.p2) - sa.p1
                    d = abs(ta[0] * r[1] - ta[1] * r[0]) / La
                    if d <= reach * d0 and (best is None or d < best[0]):
                        best = (d, a, b)
            if best is not None:
                out.append((k, q, best[1], best[2], d0))
        return out

    def default_rrr(self):
        """The RRR of the copper where neither the call nor the conductor names one: None here (the models' own
        default); the input's for a coil read from a file."""
        return

    def _file_self_field(self):
        return "none"

    def _without_symmetry(self, c):
        """The coil without its symmetry line x = 0 (c = 0) or y = 0 (c = 1)."""
        return replace(self, symmetry=tuple(0 if k == c else v for k, v in enumerate(self.symmetry)))

    def strands(self, primary=False):
        """Positions (k, 2) in m, currents (A) and block numbers of the line currents, turn by turn; primary: of the
        input's turns only."""
        pts, cur, blk = [], [], []
        for t in self.turns[: self.primary] if primary else self.turns:
            p = t.points(*self.n[t.group]).reshape(-1, 2)
            pts.append(p)
            cur.append(np.full(len(p), t.sign * self.current[t.group] / len(p)))
            blk.append(np.full(len(p), t.group))
        return np.concatenate(pts), np.concatenate(cur), np.concatenate(blk)

    def dynamics(self, current, **kw):
        """The coil's strands as coupled magnetic objects, ``em2d.strands.StrandDynamics``: interfilament, interstrand
        and persistent currents, every strand seeing all others.
        current: callable(t) -> the factor on the input's currents, or an ``em2d.strands.Circuit``: the magnet in
        series with a source, a resistor and an inductance, its current (``I_unit`` = the input's largest block
        current times the factor) an unknown; or a ``circuits.Network``, whose windings' currents (A) are then unknowns
        of every step, with ``sections`` = {winding name: the turns in it, as indices into the modelled turns} (not
        needed for a single winding), ``length`` (m) of the magnet and ``winding_R`` (ohm per winding, or
        callable(t, I)): energy extraction, CLIQ, ESC.
        tau: interfilament time constant of a free strand (s), one value, {block: value} or callable(|B|) or
        callable(|B|, T); or, in its place, filament_twist: the filaments' twist pitch (m, one value or {block: value}),
        from which tau = fill mu0 (l / 2 pi)^2 / (2 rho_Cu(T, RRR, B)) with the copper fit of ``materials.cryo`` (ROXIE's
        formula with the matrix's resistivity following field AND temperature; fill default 0.5, rrr default the
        input's);
        twist_pitch, Rc, Ra: the cables' transposition pitch (m) and contact resistances (ohm), each one value or
        {block: value}; without Rc no interstrand currents. Default: the cable's own (``with_cable``, D70); given
        here they override it for this call. reduced: True for two current patterns per cable
        (``reduced_conductance``) in place of the full network. pc: True for the persistent currents of the filaments
        (``materials.persistent.FilamentMagnetisation`` with each block's critical surface, temperature, filament diameter
        and copper ratio), or a magnetisation law of one's own. compress: as
        ``StrandOperators``. strands: (n1, n2) or {block: (n1, n2)} for fewer points per cable than the input's strands:
        each point then stands for several strands, with their total magnetisation, the cable's network projected onto
        the points (``project_conductance``) and the cell's own inductance, so that far fields and losses stay right.
        The points are then uniformly magnetised cells of the cable to each other (``StrandOperators(cells=...)``;
        cells=False for point dipoles, which blow up in fast transients).
        Further keywords go to ``StrandDynamics``. The model carries ``currents0`` (the points' transport currents at
        factor 1), ``I0`` (the largest block current of the input: ``linkage`` is per ampere of that times the factor),
        ``block``, ``turn`` and ``per_point`` (strands per point)."""
        return _dynamics(self, self.turns, None, current, **kw)

    def with_winding(self, turns, conductor, points=(1, 1)):
        """(coil, indices): the coil with one more block of ``turns`` (``coils.cross_section.Turn``, e.g. of
        ``arc_layer``; their ``group`` is replaced by the new block's number and their ``sign`` kept) of ``conductor``,
        and the new turns' indices among the coil's turns, for the ``sections`` of ``dynamics``. The block carries no
        current in the input (the static field, harmonics and margins are unchanged); as a section of a network's
        winding every turn carries the winding's current times its sign. For windings that are not in the ROXIE
        input: the normal-conducting coils of an ESC discharge."""
        g = max(self.n) + 1
        new = [replace(t, group=g) for t in turns]
        coil = replace(self, turns=list(self.turns) + new, current={**self.current, g: 0.0}, n={**self.n, g: tuple(points)}, conductor={**self.conductor, g: conductor})
        return coil, list(range(len(self.turns), len(self.turns) + len(new)))

    def with_cable(self, blocks=None, **properties):
        """The coil with its cables' own network set: twist_pitch (m), Rc, Ra (ohm), for every block or for the
        ``blocks`` given. They are stored with the conductor (DECISIONS D70) and ``dynamics`` reads them there; an
        argument of ``dynamics`` overrides them for that call, for a study that varies one."""
        unknown = set(properties) - {"twist_pitch", "Rc", "Ra"}
        if unknown:
            raise ValueError(f"with_cable sets twist_pitch, Rc and Ra, not {sorted(unknown)}")
        sel = set(self.conductor) if blocks is None else set(blocks)
        return replace(self, conductor={g: replace(c, **properties) if g in sel else c for g, c in self.conductor.items()})

    def harmonics(self, R_ref, x0=0.0, y0=0.0, nmax=20):
        """B_n + i A_n (T) about (x0, y0) of the coil alone."""
        p, cur, _ = self.strands()
        return line_harmonics(p - np.array([x0, y0]), cur, R_ref, nmax=nmax)

    def with_iron(self, mesh, laws, unfold="", **kw):
        """The coil in its yoke, ``Magnet``. mesh: an ``em2d.iron.IronMesh``, reduced by the coil's ``symmetry``;
        laws: {region: law}; kw: for ``em2d.iron.Iron``.
        unfold: "x", "y" or "xy": the symmetry lines (x = 0, y = 0) to give up. The yoke is mirrored across them and
        joined, and the turns on both sides are the model's own: for what the symmetry forbids, as the two poles of a
        dipole carrying different currents (a CLIQ unit from pole to pole), where ``dynamics`` needs both as
        ``sections``. The static field is the folded model's; the cost is that of twice the turns and iron per line."""
        coil = self
        for c in unfold:
            if c not in "xy" or not coil.symmetry["xy".index(c)]:
                raise ValueError(f"unfold={unfold!r}: {c} = 0 is not a symmetry line of the input (unfold takes 'x', 'y' or 'xy')")
            mesh = _unfold(mesh, "xy".index(c), coil.symmetry["yx".index(c)])
            coil = coil._without_symmetry("xy".index(c))
        return Magnet(coil, mesh, laws, **kw)

    def cells(self, every=True):
        """(k, 4, 2): the corners of every strand's cell, the cable cut into n1 x n2 cells, in the order of ``strands``."""
        out = []
        for t in self.turns if every else self.turns[: self.primary]:
            n1, n2 = self.n[t.group]
            f, s = np.meshgrid(2.0 * np.arange(n1) / n1 - 1.0, np.arange(n2) / n2, indexing="ij")
            w = t.cable.width
            corner = [(f, s), (f, s + 1.0 / n2), (f + 2.0 / n1, s + 1.0 / n2), (f + 2.0 / n1, s)]
            out.append(np.stack([t.to_global(w * sk, fk * t.cable.half(w * sk)) for fk, sk in corner], axis=2).reshape(-1, 4, 2))
        return np.concatenate(out)

    def _cell_sides(self, every=False):
        """(k, 4, 2): the middles of the four sides of every strand's cell, the cable cut into n1 x n2 cells."""
        out = []
        for t in self.turns if every else self.turns[: self.primary]:
            n1, n2 = self.n[t.group]
            f, s = np.meshgrid((2.0 * np.arange(n1) + 1.0) / n1 - 1.0, (np.arange(n2) + 0.5) / n2, indexing="ij")
            side = [(f - 1.0 / n1, s), (f + 1.0 / n1, s), (f, s - 0.5 / n2), (f, s + 0.5 / n2)]
            w = t.cable.width
            out.append(np.stack([t.to_global(w * sk, fk * t.cable.half(w * sk)) for fk, sk in side], axis=2).reshape(-1, 4, 2))
        return np.concatenate(out)

    def margins(self, self_field="file", extra_field=None, every=False):
        """Per strand of the input's turns (``every``: of all turns, the symmetric ones too), a dict of arrays: x, y, block, Bx, By, B (T), J (A/m^2 of superconductor), load_line
        (the fraction of the load line in use), margin (1 minus that), dT (K, the temperature margin).

        self_field: what a strand's own current adds to the field its Jc is taken at. It must be what was taken out of the
        critical-current DATA (``materials.lts``; a mismatch warns):
          "none"    nothing: the field of all other strands at the strand's centre. For raw data. ROXIE with LSELF=F
          "cell"    ROXIE with LSELF=T: the largest |B| at the middles of the four sides of the strand's cell (the cable
                    cut into n1 x n2), all currents as lines, its own included. Near the field at the strand's radius,
                    which ROXIE's help names, if n1 x n2 is the number of strands, and not otherwise
          "strand"  |B| of the others at the centre + mu0 I / (2 pi a) at the strand's radius a
          a number  the same at that radius (m), for instance that of the filament zone
          "file"    "cell" or "none" as the input's LSELF says; "none" for a coil that was not read from a file
        I in the last three is the current of one of the n1 x n2 lines for "cell", of a real strand otherwise.
        extra_field: a function of the points (k, 2) -> (Bx, By), for instance an iron's reaction. It is then part
        of a field taken as proportional to the current on the load line, which saturating iron is not."""
        rule = self._file_self_field() if self_field == "file" else self_field
        if not (rule in ("none", "cell", "strand") or (not isinstance(rule, str) and rule > 0.0)):
            raise ValueError("self_field is 'file', 'none', 'cell', 'strand' or a radius in m")
        at, _, blk = self.strands(primary=not every)
        p, cur, _ = self.strands()
        if rule == "cell":
            side = self._cell_sides(every)
            bx, by = (v.reshape(-1, 4) for v in line_field(side.reshape(-1, 2), p, cur))
            k = np.arange(len(at)), np.argmax(bx**2 + by**2, axis=1)
            Bx, By = bx[k], by[k]
        else:
            Bx, By = line_field(at, p, cur)
        if extra_field is not None:
            ex, ey = extra_field(at)
            Bx, By = Bx + ex, By + ey
        B = np.hypot(Bx, By)
        J, Bq, dT = np.zeros(len(B)), np.full(len(B), np.nan), np.full(len(B), np.nan)
        for b in np.unique(blk):
            s, c = blk == b, self.conductor[b]
            if rule not in ("none", "cell"):
                B[s] += 2e-7 * abs(self.current[b]) / c.strands / (0.5 * c.strand_diameter if rule == "strand" else rule)
            J[s] = abs(self.current[b]) / c.area_sc
            if c.jc is not None:
                Bq[s] = c.jc.quench_field(B[s], J[s], c.T)
                dT[s] = c.jc.tcs(B[s], J[s]) - c.T
        for law in {id(c.jc): c.jc for c in self.conductor.values() if c.jc is not None}.values():
            check_self_field(law, None if rule == "none" else str(rule))
        return dict(x=at[:, 0], y=at[:, 1], block=blk, Bx=Bx, By=By, B=B, J=J, load_line=B / Bq, margin=1.0 - B / Bq, dT=dT, self_field=rule)

    def tape_margins(self, criterion="self-consistent", share=None, self_field="none", T=None, lines=8, extra_field=None, T_max=95.0, reach=None, dense=3000):
        """The critical current and the margins of the blocks of tapes, where the current is free to move
        (``coils.shared``, DECISIONS D90). A dict of arrays, one entry per line of every tape (``lines`` across
        each tape's width) of the turns of the symmetric part: x, y, turn (its number in ``turns``), tape (in the turn), block, Bx, By, B (T, the field
        the numbers were taken in) and the entries of ``coils.shared.KEYS``: fraction, Ic, dI, load_line, margin,
        dT, T_cs, B_factor, dB, dh, and the line's own K, Kc and use. ``units`` has them per sharing unit,
        ``limits`` the cross-section's: the largest fraction and load_line, the least of the others.

        criterion: "self-consistent" (the shared state in its own field; the default), "shared" (in the design
            field), "uniform" (a uniform current, the worst point decides, as for LTS), "perpendicular" (the same
            with the field along the tape's normal alone).
        share: "turn" (the tapes of a turn share its current, what a cable of joined tapes does), "tape" (each
            tape carries its equal share and the current moves across its width only); default what the
            conductor says of itself (``SheetLines.joined``).
        self_field: "none" for a raw critical-current fit (a tape's own strip field is left out of the field its
            Kc is taken at), "own" for a corrected one (DECISIONS D26; a mismatch warns).
        T: K, a number or {block: K}; without it the temperature margins are nan and the law is asked without one.
        extra_field: a function of points (k, 2) -> (Bx, By) at these currents (an iron's reaction), taken as
            proportional to the current. Blocks of strands in the same cross-section count with their currents
            as they are. reach (m; default the widest tape's width) and dense: ``coils.shared.near_operator``.
        The plane of a long magnet only (metric "cartesian")."""
        from ..conductors.section import SheetLines
        from ..conductors.sheet import warn_self_field
        from . import shared

        if self.metric != "cartesian":
            raise NotSupported("tape_margins: the plane of a long magnet only (metric 'cartesian'); a winding about an axis is not built")
        if self_field not in ("none", "own"):
            raise ValueError('self_field is "none" or "own"')
        if share not in (None, "turn", "tape"):
            raise ValueError('share is "turn", "tape" or None (what the conductor says)')
        parts = {g: a for g, a in _answers(self).items() if isinstance(a, SheetLines)}
        if not parts:
            raise ValueError("tape_margins: no block is of tapes (margins() has the strands)")
        nl = int(lines)
        X, normal, dw, unit, I_u, sg_u, T_u, rec, cor, at, nu = [], [], [], [], [], [], [], [], [], 0, 0
        law_of_unit, inner = [], [v.ravel() for v in np.nonzero(~np.eye(nl, dtype=bool))]
        f = (np.arange(nl) + 0.5) / nl
        idx, images = _symmetric_indices(self)
        for k in idx:
            t = self.turns[k]
            if t.group not in parts:
                continue
            a = parts[t.group]
            L = t.layers(a.count)
            joined = a.joined if share is None else share == "turn"
            cur = t.sign * self.current[t.group]
            Tk = np.nan if T is None else float(T[t.group] if isinstance(T, dict) else T)
            for j in range(a.count):
                d = L[j, 1] - L[j, 0]
                w = float(np.hypot(*d))
                X.append(L[j, 0][None, :] + f[:, None] * d[None, :])
                normal.append(np.tile(np.array([-d[1], d[0], 0.0]) / w, (nl, 1)))
                dw.append(np.full(nl, w / nl))
                unit.append(np.full(nl, nu if joined else nu + j))
                rec.append(np.column_stack([np.full(nl, k), np.full(nl, j), np.full(nl, t.group)]))
                cor.append((at + inner[0], at + inner[1]))
                at += nl
            per = 1 if joined else a.count
            I_u.append(np.full(per, abs(cur) / per))
            sg_u.append(np.full(per, np.sign(cur)))
            T_u.append(np.full(per, Tk))
            law_of_unit += [t.group] * per
            nu += per
        X = np.concatenate(X)
        X3 = np.column_stack([X, np.zeros(len(X))])
        unit, dw, I_u, sg_u = np.concatenate(unit), np.concatenate(dw), np.concatenate(I_u), np.concatenate(sg_u)
        c_uniform = (sg_u * I_u / np.bincount(unit, dw, nu))[unit] * dw
        B = np.zeros((len(X), 3))
        B[:, 0], B[:, 1] = line_field(X, X, c_uniform, images)
        other = [g for g in self.conductor if g not in parts]
        if other:
            sp, sc, sb = self.strands()
            keep = np.isin(sb, other)
            bx, by = line_field(X, sp[keep], sc[keep])
            B[:, 0], B[:, 1] = B[:, 0] + bx, B[:, 1] + by
        if extra_field is not None:
            ex, ey = extra_field(X)
            B[:, 0], B[:, 1] = B[:, 0] + ex, B[:, 1] + ey
        terms = []
        for a_, b_, c_, d_, sg in images.maps:
            Pm = np.column_stack([a_ * X[:, 0] + b_ * X[:, 1], c_ * X[:, 0] + d_ * X[:, 1], np.zeros(len(X))])
            terms.append((Pm, lambda ii, jj, Pm=Pm, sg=sg: sg * shared.line_pairs(Pm, X3, ii, jj), bool(np.array_equal(Pm, X3))))
        kernel = lambda ii, jj: shared.line_pairs(X3, X3, ii, jj)
        corrections = None
        if self_field == "none":  # a tape's own strip field is in the raw fit: out of the field and out of what moves with the current
            ci, cj = (np.concatenate(v) for v in zip(*cor, strict=True))
            own = kernel(ci, cj)
            np.subtract.at(B, ci, own * c_uniform[cj][:, None])
            corrections = (ci, cj, -own)
        if reach is None:
            reach = float(np.max(dw)) * nl
        G = shared.near_operator(X3, terms, reach, dense, corrections)
        block = np.concatenate(rec)[:, 2]
        conductors = {g: a.conductor for g, a in parts.items()}
        for c in conductors.values():
            warn_self_field(getattr(c, "law", c), self_field != "none")
        unit_block = np.array(law_of_unit)

        def kc(Bt, Bn, Tp):
            out = np.empty(len(Bt))
            for g, c in conductors.items():
                sl = block == g
                temp = None if T is None else Tp[sl]
                out[sl] = np.asarray(c.critical(Bt[sl], Bn[sl], temp) if hasattr(c, "critical") else c.kc(Bt[sl], Bn[sl], temp), float)
            return out

        def enthalpy(Tu):
            out = np.full(len(Tu), np.nan)
            for g, c in conductors.items():
                layup = getattr(c, "layup", None)
                if layup is not None:
                    out[unit_block == g] = np.asarray(layup.h(Tu[unit_block == g]), float)
            return out

        model = shared.SharedCurrent(G, B, np.concatenate(normal), dw, unit, I_u, sg_u, kc, np.concatenate(T_u), enthalpy)
        m = model.margins(criterion, T_max)
        rec = np.concatenate(rec)
        u = m["units"]
        lim = lambda v, worst: float(worst(v[np.isfinite(v)])) if np.any(np.isfinite(v)) else float("nan")
        limits = dict(fraction=lim(u["fraction"], np.max), load_line=lim(u["load_line"], np.max), **{key: lim(u[key], np.min) for key in ("dT", "dI", "dB", "dh")})
        out = dict(x=X[:, 0], y=X[:, 1], turn=rec[:, 0], tape=rec[:, 1], block=rec[:, 2], Bx=m["B"][:, 0], By=m["B"][:, 1], B=np.hypot(m["B"][:, 0], m["B"][:, 1]), unit=unit, **{key: m[key] for key in shared.KEYS})
        return dict(out, units=u, limits=limits, criterion=criterion, self_field=self_field, lines=len(X), operator=dict(dense=G.dense, pairs=G.pairs, megabytes=G.megabytes(), reach=float(reach)), iterations=m["iterations"])


@dataclass
class Coil(CrossSection):
    """A cross-section as a ROXIE input describes it: ``CrossSection`` and what the file says beyond it. ``group`` of a
    turn is the block's number as ROXIE counts the input (from 1); ``primary`` counts the turns of the input. The
    symmetry is that of ``iron_options`` (the input's IRONYOKEOPTIONS)."""

    not_read: list = field(default_factory=list)
    lself: bool = False  # the input's LSELF: the strands' self field
    iron_options: dict = field(default_factory=dict)  # scale (m per unit of the .iron file), mirror_x, mirror_y, design
    title: str = ""
    quench: dict = field(default_factory=dict)  # the input's quench tables, as ``quench_inputs`` reads them; empty without any
    winding: dict = field(default_factory=dict)  # layers: the blocks of every block group, in the LAYER table's order; reversed: the blocks with a negative number of conductors; copies: {block: copies the symmetry made}; rrr

    def __post_init__(self):
        if "mirror_x" in self.iron_options:  # one statement of the symmetry: the file's
            self.symmetry = (self.iron_options["mirror_x"], self.iron_options["mirror_y"])

    def default_rrr(self):
        return self.winding.get("rrr")

    def _file_self_field(self):
        return "cell" if self.lself else "none"

    def _without_symmetry(self, c):
        return replace(self, iron_options=dict(self.iron_options, **{f"mirror_{'xy'[c]}": 0}))

    def quench_inputs(self):
        """What the input's quench tables say, in the arguments of ``quench.strands.StrandQuench``:

          heaters        for ``StrandQuench(heaters=...)``: covered turns, face, steel thickness, insulation to the coil
                         and to the bath, P0 and tau (HEATDEF, HEATPOW, HEATINS); heaters with a power of 1 W/m^2 or
                         less are ROXIE's way of switching one off and are left out
          heater_delays  {index in ``heaters``: delay after the validation (s)}, for ``protect(heaters=...)``
          detection      dict(threshold, validation) (DETECT)
          dump           (resistance in ohm, delay after the validation in s), or None (DUMPR)
          series_inductance  H in series with the magnet (RLSERIE), or 0
          length         the magnetic length (MAGMLE; MAGLEN where that is missing), or None
          start          the turn where the quench starts (QUENCH), or None
          tuning         ROXIE's factors on the heat transfer (HETR...), as given: they are fits of ROXIE's lumped model
                         to measurements, reported here and applied nowhere
        Conductor numbers are ROXIE's, which are the indices of ``turns`` plus one. The covered face is a code 1 to 4 in
        ROXIE, the edge from corner k to corner k + 1 of its conductor; taken here as 1 inner, 2 next, 3 outer,
        4 previous, of which only 3 is confirmed (the LHC dipole's heaters, which lie on the outer radius)."""
        q = self.quench
        if not q:
            return {}
        face = {1: "inner", 2: "next", 3: "outer", 4: "previous"}
        row = lambda table, kind: [r for r in q.get(table, []) if r["type"] == kind]
        first = lambda table, kind: (row(table, kind) or [None])[0]
        defs = {int(r["c1"]): r for r in row("QUENCHP", "HEATDEF")}
        power = {int(h): r for r in row("QUENCHP", "HEATPOW") for h in np.atleast_1d(r["c7"])}
        sheet = {int(h): r for r in row("QUENCHP", "HEATINS") for h in np.atleast_1d(r["c7"])}
        heaters, delays = [], {}
        for no, r in sorted(defs.items()):
            pw, ins = power.get(no), sheet.get(no)
            if pw is None or ins is None or float(pw["c1"]) <= 1.0:
                continue
            delays[len(heaters)] = float(pw["c3"])
            heaters.append(dict(turns=[int(k) - 1 for k in np.atleast_1d(r["c7"])], face=face[int(r["c5"])], thickness=float(r["c3"]),
                                insulation=float(ins["c1"]), bath_insulation=float(ins["c3"]) or None, P0=float(pw["c1"]), tau=float(pw["c2"]), number=no))  # fmt: skip
        det, dump, ser, st = first("QUENCHP", "DETECT"), first("QUENCHEN", "DUMPR"), first("QUENCHEN", "RLSERIE"), first("QUENCHG", "QUENCH")
        length = first("QUENCHG", "MAGMLE") or first("QUENCHG", "MAGLEN")
        return dict(heaters=heaters, heater_delays=delays, detection=None if det is None else dict(threshold=float(det["c1"]), validation=float(det["c2"])),
                    dump=None if dump is None else (float(dump["c1"]), float(dump["c2"])), series_inductance=0.0 if ser is None else float(ser["c1"]),
                    length=None if length is None else float(length["c1"]), start=None if st is None or int(st["c2"]) < 1 else int(st["c2"]) - 1,
                    tuning=[dict(type=r["type"], value=float(r["c3"]), heaters=[int(h) for h in np.atleast_1d(r["c2"])]) for r in q.get("QUENCHTM", [])])  # fmt: skip

    def electrical_order(self):
        """(order, direction): the turns of the cross-section in the order the current passes them, as indices into
        ``turns``, and the sign of the current in each. ROXIE's rule (its TOPO_UPDATE, what LTOPO switches on):

          * the block groups follow each other in the order of the LAYER table's rows;
          * inside a group the blocks follow their numbers, and inside a block the conductors their order from the
            positioning angle on; a negative number of conductors in ANY block of the group turns both orders round
            for the whole group (the coil is then wound from the other end);
          * every conductor of the input (the go half of a turn) is followed by its copies under the group's symmetry
            (for a dipole coil typed "one coil": the return half on the other side of the pole).

        ROXIE defines this only for groups typed "none" or "one coil" and stops on "all"; for those the same rule is
        applied here, the copies in the symmetry's order, which is one of several possible connections. Blocks in
        no group come last, in the order of their numbers."""
        w = self.winding
        lay, rev, ncopy = w.get("layers", []), set(w.get("reversed", ())), w.get("copies", {})
        blocks = sorted(self.current)
        first, start = {}, 0
        for b in blocks:  # the input's turns come block by block, then the copies block by block, copy by copy
            n = sum(1 for t in self.turns[: self.primary] if t.group == b)
            first[b] = (start, n)
            start += n
        copy0, start = {}, self.primary
        for b in blocks:
            copy0[b] = start
            start += ncopy.get(b, 0) * first[b][1]
        groups = [list(g) for g in lay] + [[b] for b in blocks if not any(b in g for g in lay)]
        order, sign = [], []
        for g in groups:
            back = any(b in rev for b in g)
            for b in sorted(g, reverse=back):
                k0, n = first[b]
                s0 = 1.0 if self.current[b] >= 0 else -1.0
                for j in range(n - 1, -1, -1) if back else range(n):
                    order.append(k0 + j)
                    sign.append(s0)
                    for c in range(ncopy.get(b, 0)):
                        k = copy0[b] + c * n + j
                        order.append(k)
                        sign.append(s0 * self.turns[k].sign)
        return np.array(order, int), np.array(sign)

    def with_iron(self, iron, curves, h=None, per_element=2, half_circles="roxie", unfold="", **kw):
        """The coil in its yoke, ``Magnet``. iron: the path of the .iron file, or an ``IronGeometry``, or an
        ``IronMesh`` of one's own with the region numbers of ``curves``; curves: the path of the .bhdata file, {material name:
        law}, or for an ``IronMesh`` {region: law}. The unit of length, the symmetry lines and the design variables are those of
        the .data file. h, per_element: how fine, as ``IronGeometry.mesh``; half_circles: as ``read_iron``; kw: for ``em2d.iron.Iron``.
        unfold: as ``CrossSection.with_iron``."""
        from ..io.roxie_iron import IronGeometry, read_bhdata, read_iron

        o = self.iron_options
        if not isinstance(iron, IronGeometry) and not hasattr(iron, "tri"):
            iron = read_iron(iron, design=o["design"], scale=o["scale"], half_circles=half_circles)
        if isinstance(iron, IronGeometry):
            if not isinstance(curves, dict):
                curves = read_bhdata(curves, iron.materials)
            iron, curves = iron.mesh(h, per_element, o["mirror_x"], o["mirror_y"]), iron.laws(curves)
        return CrossSection.with_iron(self, iron, curves, unfold=unfold, **kw)


class Magnet:
    """Coils in what they sit in: their yoke, their symmetry and their circuit (``docs/dev/COIL_INTERFACE.md``,
    DECISIONS D75 and D76). Until 0.122.42 this was one coil of round strands in its yoke; that is still
    ``Magnet(coil, mesh, laws)``, and what ``CrossSection.with_iron`` returns.

    coils: one ``CrossSection`` (a ``Coil`` is one), a list of them, or {name: coil}; a list is named "coil1",
        "coil2", ... Their blocks are renumbered in the order given (``blocks_of``), their turns kept
        (``turns_of``: indices into ``coil.turns`` of the magnet's one cross-section, ``coil``).
    iron: an ``em2d.iron.IronMesh`` of the part of the plane the symmetry leaves, with laws = {region: law};
        None for no yoke. kw: for ``em2d.iron.Iron``.
    symmetry: (about x = 0, about y = 0), as ``CrossSection.symmetry``; default the coils' own, which then have to
        agree. Given, it is checked against the turns as they are written out.
    circuit: how the coils are supplied.
        None         all coils in series on one supply (named "magnet"): every block carries the supply's current
                     in the ratio of its ``current`` to the largest. What a single coil is.
        "separate"   a supply per coil, of the coil's name.
        a ``circuits.Network``   its windings are the supplies. A winding is the coil of its name, or the coils
                     that ``sections`` = {winding: a coil's name or a list of names} puts in series in it; a
                     network of one winding holds all coils where nothing else is said.
        ``supplies`` is {supply: its coils} in the order of the models' circuits, ``I0`` the supplies' currents
        of the input (A): the largest block current of each.

    The magnet at the input's currents is solved when it is built (``state`` of the source model ``static``, which
    until 0.122.42 was the attribute ``model``; ``scale_current`` for other currents): the
    iron's reaction from ``em2d.iron`` to the cables' layers as sheets, the coils' own field from their strands
    as line currents, as ROXIE's. The models of the transient are ``model()`` and ``dynamics()``.

    A magnet of several coils keeps no ROXIE record (``Coil.quench_inputs``, the file's self-field rule): those
    are read from each coil.

    3D windings (``coils.Winding``) instead of cross-sections: ``Magnet(windings, iron=Iron3D, images=, circuit=, joints=)``
    is a ``coils.magnet3d.Magnet3D``, with ``model()`` the ``Model3D`` of all of them.

    Coils with turn-to-turn contacts (``CrossSection(contact=)``): every turn of every coil is a circuit of the
    model, and ``network(model, I_T=)`` is their ladder. In series (``circuit=None``) it is one ``TurnLadder`` of all
    turns on one terminal; on separate supplies a ``circuits.Ladders`` of one ladder per coil, each with its
    terminal current. The coils may differ in their contact, and a coil may have none (0.122.47): an insulated coil
    beside coils with contacts is one circuit that carries its terminal's current, in series with the ladder
    (``TurnLadder(series=)``) or as a ladder without turns on its own terminal. In the plane it then needs its
    ``turn_length`` like the others. With ``circuit=`` a ``circuits.Network`` the ladders are the network's windings
    (``circuits.LadderNetwork``, 0.122.47): each winding the one ladder of the coils it feeds, its terminal current
    an unknown that the network closes."""

    def __new__(cls, coils=None, iron=None, laws=None, symmetry=None, circuit=None, sections=None, **kw):
        if cls is Magnet and coils is not None and _all_windings(coils):  # 3D windings: the magnet of ``coils.magnet3d``
            from .magnet3d import Magnet3D

            if laws is not None or symmetry is not None or sections is not None or set(kw) - {"images", "joints"}:
                raise ValueError("a magnet of 3D windings takes iron= (an em3d.iron.Iron3D, which has its law), images=, joints= and circuit=; no laws, symmetry or sections")
            return Magnet3D(coils, iron=iron, circuit=circuit, **kw)
        return super().__new__(cls)

    def __init__(self, coils, iron=None, laws=None, symmetry=None, circuit=None, sections=None, **kw):
        from ..circuits import Network

        self.coils = _named(coils)
        self.coil, self.turns_of, self.blocks_of = _merged(self.coils, symmetry)
        coil, self.circuit, self.factor = self.coil, circuit, 1.0
        px, py = coil.symmetry
        p, cur, _ = coil.strands()
        for parity, m in ((px, (-1.0, 1.0)), (py, (1.0, -1.0))):
            if parity:
                d, j = cKDTree(p).query(p * m)
                if d.max() > 1e-3 * np.ptp(p) or np.abs(cur[j] - parity * cur).max() > 1e-6 * np.abs(cur).max():
                    raise ValueError(f"the input says that the field is {'even' if parity > 0 else 'odd'} about {'x' if m[0] < 0 else 'y'} = 0, and the coil is not: the iron cannot be reduced to one side")
        # ---- the supplies: which coils each feeds
        names = list(self.coils)
        if circuit is None:
            self.supplies = {"magnet": names}
        elif isinstance(circuit, str):
            if circuit != "separate":
                raise ValueError(f"circuit is None (in series), 'separate' or a circuits.Network, not {circuit!r}")
            self.supplies = {n: [n] for n in names}
        elif isinstance(circuit, Network):
            w = [e.name for e in circuit.windings]
            sec = {k: ([v] if isinstance(v, str) else list(v)) for k, v in (sections or {}).items()}
            if not sec:
                sec = {w[0]: names} if len(w) == 1 else {n: [n] for n in w}
            fed = [n for v in sec.values() for n in v]
            if set(sec) != set(w) or sorted(fed) != sorted(names):
                raise ValueError(f"the network's windings {w} and the coils {names} do not match: name a winding as its coil, or give sections = {{winding: its coils}} with every coil in one winding")
            self.supplies = {n: sec[n] for n in w}
        else:
            raise TypeError(f"circuit is None, 'separate' or a circuits.Network, not {type(circuit).__name__}")
        self._supply = {}  # {block: (circuit, the supply's current of the input)}
        self.I0 = np.zeros(len(self.supplies))
        for k, members in enumerate(self.supplies.values()):
            blocks = [g for n in members for g in self.blocks_of[n]]
            self.I0[k] = max(abs(coil.current[g]) for g in blocks)
            self._supply.update({g: (k, self.I0[k]) for g in blocks})
        # ---- the magnet at the input's currents
        turns, self.images = _symmetric_part(coil)
        self.turns = turns
        sheets, groups = [], []
        for n1 in sorted({n for n, _ in coil.n.values()}):  # blocks may be divided differently
            s, g = sheets_of([t for t in turns if coil.n[t.group][0] == n1], n1, ne=12)
            for q in s:
                q.group += len(groups)
            sheets, groups = sheets + s, groups + g
        self._iron = None if iron is None else (iron, laws, kw)
        if iron is None and (laws is not None or kw):
            raise ValueError("laws and the keywords of Iron belong to a yoke: give its mesh (iron=)")
        self.iron = None if iron is None else Iron(iron, laws, **kw)
        self.static = Model2D(sheets, groups, images=self.images, iron=self.iron, source_only=True, **({"metric": "axi"} if coil.metric == "axi" else {}))
        self.scale_current(1.0)

    def scale_current(self, factor):
        """Solve for the input's currents times ``factor``: one number, or {supply: factor} (the supplies not
        named stay at 1). Returns the magnet."""
        f = np.ones(len(self.supplies))
        if isinstance(factor, dict):
            unknown = set(factor) - set(self.supplies)
            if unknown:
                raise ValueError(f"no supply {sorted(unknown)}: the supplies are {list(self.supplies)}")
            for k, n in enumerate(self.supplies):
                f[k] = float(factor.get(n, 1.0))
            self.factor = dict(zip(self.supplies, f.tolist(), strict=True))
        else:
            f[:] = float(factor)
            self.factor = float(factor)
        self._factor = {g: f[k] for g, (k, _) in self._supply.items()}
        self._I = np.zeros(max(self.coil.current) + 1)  # at the factor 1: what ``dynamics`` scales
        now = np.zeros(len(self._I))
        for b, v in self.coil.current.items():
            self._I[b], now[b] = v, self._factor[b] * v
        if self.iron is None:
            self.state = None
            return self
        self.state = self.static.iron_state(self.static.uniform_state(now))
        if not self.state["converged"]:
            raise RuntimeError("the iron did not converge")
        return self

    def _scaled(self):
        return replace(self.coil, current={b: self._factor[b] * v for b, v in self.coil.current.items()})

    def currents(self, factor=1.0, of=None):
        """t -> the supplies' currents (A), what ``model().run`` takes: the input's (``I0``) times ``factor``, a
        number, one number per supply, or a callable of t that gives either. of: the supplies meant, in their
        order (default all): ``model.tape_supplies`` in a magnet of tapes and round strands."""
        names = list(self.supplies)
        I0 = self.I0 if of is None else np.array([self.I0[names.index(n)] for n in of])
        if callable(factor):
            return lambda t: I0 * np.asarray(factor(t), float)
        fixed = I0 * np.asarray(factor, float) * np.ones(len(I0))
        return lambda t: fixed.copy()

    def model(self, **kw):
        """The coils as unknown currents in their conductors, with the yoke and the symmetry: as
        ``CrossSection.model``, with a circuit per supply in the order of ``supplies``.

          tapes and stacks of tapes   ``Model2D``. Its circuits' currents are prescribed by ``run(currents, ...)``,
              ``currents(factor)`` giving them in the supplies' order (``currents(factor, of=model.tape_supplies)``
              where strands are in the magnet too), and the model is per metre; or they are
              unknowns of the network, ``run_circuit(network(model), ...)``, and the model is the whole magnet:
              ``length=`` (m) is then needed in the plane, and every circuit's voltage, energy and loss are those of
              that length of all its turns, the images' included (the groups' ``ell``; in r-z the turns have their
              length). Keywords as ``CrossSection.model``; the yoke is a new
              ``em2d.iron.Iron`` of the magnet's mesh and laws, since an ``Iron`` serves one model.
          cables of round strands     ``dynamics(current)``, ``current=`` default the magnet's network.
          tapes and round strands     ``Model2D`` of the tape coils, with the coils of round strands as their applied
              field (``coils.coil.LineSources``: every strand a line current, in the equations, in the yoke and in
              Kc(B)). The model's circuits are the supplies of tape coils (``model.tape_supplies``), per metre.
              sources: {supply of strands: t -> its current in A}; default the input's at the magnet's factor.
              The coupling is one way: the strands' current is prescribed and their conductor does not answer
              the tapes (no magnetisation, no interstrand currents); every supply holds one kind."""
        from ..conductors.section import StrandPoints

        if self._mixed():
            return self._tapes_in_the_strands_field(**kw)
        kind, parts = _parts(self.coil)
        if kind is StrandPoints:
            return self.dynamics(kw.pop("current", None), **kw)
        if "iron" in kw:
            raise ValueError("the yoke is the magnet's: Magnet(coils, iron=mesh, laws=...)")
        from ..circuits import Network

        length = kw.pop("length", None)
        if self.coil.contact is not None:
            if length is not None:
                raise ValueError("a coil with turn-to-turn contacts has its turns' lengths (turn_length), not the magnet's")
            more = {}
        elif isinstance(self.circuit, Network):
            if self.coil.metric == "cartesian" and length is None:
                raise ValueError("a network sees the magnet's voltage, which needs its length: model(length=...) in m")
            if self.coil.metric != "cartesian" and length is not None:
                raise ValueError("in r-z the turns have their length: no length=")
            more = dict(supply=self._supply, ell=len(self.images) * (1.0 if length is None else float(length)))
        elif length is not None:
            raise ValueError("length belongs to a magnet with a network; with prescribed currents the model is per metre")
        else:
            more = dict(supply=self._supply)
        iron = None if self._iron is None else Iron(self._iron[0], self._iron[1], **self._iron[2])
        return kind.model(self.coil, parts, iron=iron, **more, **kw)

    def _mixed(self):
        """True where the magnet holds tapes and round strands."""
        return len({type(p) for p in _answers(self.coil).values()}) > 1

    def _tape_part(self):
        """(the cross-section of the tape coils alone, their supplies as {block: (circuit, current)}, the names of the
        supplies of tapes, the names of the supplies of strands) of a magnet of tapes and round strands."""
        from ..conductors.section import SheetLines

        coil, parts = self.coil, _answers(self.coil)
        tape = {g for g, p in parts.items() if isinstance(p, SheetLines)}
        of = {n: {g in tape for m in members for g in self.blocks_of[m]} for n, members in self.supplies.items()}
        if any(len(v) > 1 for v in of.values()):
            raise NotSupported("tapes and round strands in series on one supply: the strands are the tapes' applied field, whose current is "
                               "given when the model is built; put them on supplies of their own (circuit='separate')")  # fmt: skip
        tapes, strands = [n for n, v in of.items() if v == {True}], [n for n, v in of.items() if v == {False}]
        keep = lambda ts: [t for t in ts if t.group in tape]
        sub = CrossSection(keep(coil.turns[: coil.primary]) + keep(coil.turns[coil.primary :]), len(keep(coil.turns[: coil.primary])), {g: coil.current[g] for g in tape},
                           {g: coil.n[g] for g in tape}, {g: coil.conductor[g] for g in tape}, symmetry=coil.symmetry, metric=coil.metric)  # fmt: skip
        number = {n: k for k, n in enumerate(tapes)}
        names = list(self.supplies)
        supply = {g: (number[names[k]], i0) for g, (k, i0) in self._supply.items() if g in tape}
        return sub, supply, tapes, strands

    def _tapes_in_the_strands_field(self, sources=None, **kw):
        from ..circuits import Network
        from ..conductors.section import SheetLines

        if self.coil.metric != "cartesian":
            raise NotSupported("tapes and round strands in one magnet in r-z: the strand model is of the plane")
        if isinstance(self.circuit, Network) or self.coil.contact is not None:
            raise NotSupported("tapes and round strands in one magnet with a network or with turn-to-turn contacts")
        if "iron" in kw or "aext" in kw or "length" in kw:
            raise ValueError("the yoke is the magnet's, the applied field is the strands', and the model is per metre: no iron=, aext=, length=")
        sub, supply, tapes, strands = self._tape_part()
        names = list(self.supplies)
        given = dict(sources or {})
        if set(given) - set(strands):
            raise ValueError(f"sources: {sorted(set(given) - set(strands))} are no supplies of strands; those are {strands}")
        fixed = {n: float(self.I0[names.index(n)] * (self.factor[n] if isinstance(self.factor, dict) else self.factor)) for n in strands}
        of_t = [given.get(n, lambda t, v=fixed[n]: v) for n in strands]
        p, cur, blk = self.coil.strands()
        own = {g: (strands.index(names[k]), i0) for g, (k, i0) in self._supply.items() if names[k] in strands}
        mine = np.array([g in own for g in blk])
        field = LineSources(p[mine], cur[mine] / np.array([own[g][1] for g in blk[mine]]), [own[g][0] for g in blk[mine]], lambda t: np.array([float(f(t)) for f in of_t]))
        iron = None if self._iron is None else Iron(self._iron[0], self._iron[1], **self._iron[2])
        model = SheetLines.model(sub, {g: q for g, q in _answers(sub).items()}, iron=iron, supply=supply, aext=field, **kw)
        model.applied, model.tape_supplies = field, tapes
        return model

    def network(self, model, mult=1, **kw):
        """The magnet's circuit for ``model.run_circuit`` of a sheet model: the network's windings on the model's
        circuits (``circuits.Network.rows_for``). mult: the identical copies in series that the model stands for.
        For coils with turn-to-turn contacts it is their ladder, with the keywords of ``CrossSection.network``: one
        ``TurnLadder`` of all turns where the coils are in series (``I_T``: the terminal current, callable), a
        ``circuits.Ladders`` of one per coil on separate supplies (``I_T``: {coil: callable}); with a
        ``circuits.Network`` a ``circuits.LadderNetwork``, a ladder per winding and no ``I_T``. ``contact_heat="split"``
        shares a contact's heat with the next turn of the SAME coil."""
        from ..circuits import Network

        if self.coil.contact is not None:
            return self._ladders(model, mult, **kw)
        if not isinstance(self.circuit, Network):
            raise NotSupported("the magnet has no network: its supplies' currents are prescribed, model.run(magnet.currents(factor), ...)")
        return self.circuit.rows_for({n: k for k, n in enumerate(self.supplies)}, model.nc, mult)

    def turn_circuits(self):
        """{coil: the model's circuits of its turns, in the coil's order} for a magnet with turn-to-turn contacts.
        A coil with contacts: one circuit per turn. An insulated coil beside them: the circuits of its blocks, each
        once (``_ladder_parts`` tells the two apart)."""
        return {n: list(dict.fromkeys(c for c, _ in part)) for n, part in self._ladder_parts().items()}

    def _ladder_parts(self):
        """{coil: [(circuit, the modelled turn's number, or None for a turn of an insulated block)]}."""
        idx, _ = _symmetric_indices(self.coil)
        circ, with_contact, _ = self.coil.ladder_circuits()
        has = set(with_contact.tolist())
        where = {int(i): k for k, i in enumerate(idx)}
        return {n: [(int(circ[where[i]]), where[i] if where[i] in has else None) for i in self.turns_of[n] if i in where] for n in self.coils}

    def _ladders(self, model, mult, I_T=None, contact_heat="turn", **kw):
        from ..circuits import LadderNetwork, Ladders, Network, TurnLadder

        parts = self._ladder_parts()
        # per coil: the circuits of its turns with a contact and those turns' numbers, and the circuits of its insulated blocks
        of = {n: [c for c, k in part if k is not None] for n, part in parts.items()}
        number = {c: k for part in parts.values() for c, k in part if k is not None}
        series = {n: list(dict.fromkeys(c for c, k in part if k is None)) for n, part in parts.items()}
        if contact_heat == "split" and len(of) > 1:  # with the next turn of the same coil, not with the next coil's first
            share = np.zeros((model.nc, model.nc))
            for turns in of.values():
                for k, c in enumerate(turns):
                    share[c, c] += 0.5
                    share[c, turns[k + 1] if k + 1 < len(turns) else c] += 0.5
            contact_heat = share
        heat = lambda turns: contact_heat[np.asarray(turns, int)] if isinstance(contact_heat, np.ndarray) else contact_heat
        ladder = lambda turns, ser, current: TurnLadder(model.nc, turns, self.coil._contact_resistance([number[c] for c in turns]), mult=mult, I_T=current, contact_heat=heat(turns),
                                                        series=ser, **kw)  # fmt: skip
        if isinstance(self.circuit, Network):  # a ladder per winding of the network, of the coils that winding feeds
            if I_T is not None:
                raise ValueError("with a network the terminal currents are the network's to find: no I_T")
            return LadderNetwork(self.circuit, {w: ladder(sorted(c for n in members for c in of[n]), sorted(c for n in members for c in series[n]), None) for w, members in self.supplies.items()})
        if len(self.supplies) == 1:
            return ladder(sorted(c for turns in of.values() for c in turns), sorted(c for ser in series.values() for c in ser), I_T)
        I_T = dict(I_T or {})
        if set(I_T) - set(of):
            raise ValueError(f"I_T: no coil {sorted(set(I_T) - set(of))}; the coils are {list(of)}")
        return Ladders({n: ladder(of[n], series[n], I_T.get(n)) for n in of})

    def heat(self, model, T0, **kw):
        """The heat model of the magnet's coils and its coupling to ``model`` (the magnet's ``model()`` of tapes):
        ``CrossSection.heat`` of all coils as one cross-section, so that turns of different coils that face each
        other exchange heat as the turns of one coil do."""
        return (self._tape_part()[0] if self._mixed() else self.coil).heat(model, T0, **kw)

    def sections(self):
        """{supply: the turns it feeds, as indices into the modelled turns ``turns``}: the ``sections`` of
        ``dynamics`` with the magnet's network."""
        idx, _ = _symmetric_indices(self.coil)
        where = {int(i): k for k, i in enumerate(idx)}
        return {s: [where[i] for n in members for i in self.turns_of[n] if i in where] for s, members in self.supplies.items()}

    def reaction(self, at):
        """(Bx, By) of the iron alone at points (k, 2) in the air."""
        at = np.asarray(at, float).reshape(-1, 2)
        if self.iron is None:
            return np.zeros(len(at)), np.zeros(len(at))
        return self.iron.B_points(self.state, at[:, 0].copy(), at[:, 1].copy())

    def dynamics(self, current=None, **kw):
        """As ``CrossSection.dynamics``, with the yoke in the loop: it answers the transport current, the strands'
        magnetisation and the interstrand currents (``em2d.strands.IronCoupling``). Only the turns of the symmetric part
        are unknowns, the others their images.
        current: default the magnet's network. With a network whose windings are the magnet's supplies, ``sections``
        is filled in (``sections()``), and an ampere in a winding is an ampere in the blocks that carry their supply's
        largest current of the input. Supplies with prescribed currents that differ in time are a network with a
        source in each loop: one factor on all currents is ``current=callable(t)``."""
        from ..circuits import Network
        from ..em2d.strands import IronCoupling

        if self._mixed():
            raise NotSupported("the strand model of a magnet with tapes: the tapes' field on the strands is not built (DECISIONS D77: a hybrid magnet is one Newton system of both)")
        if current is None:
            if not isinstance(self.circuit, Network):
                raise ValueError("the strand model needs its drive: dynamics(current), or a magnet with a network (circuit=)")
            current = self.circuit
        if isinstance(current, Network):
            if "sections" not in kw and {w.name for w in current.windings} == set(self.supplies):
                kw["sections"] = self.sections()
            if len(self.supplies) > 1:
                kw.setdefault("supply_current", {g: i0 for g, (_, i0) in self._supply.items()})
        elif len(self.supplies) > 1:
            raise NotSupported("one factor drives all supplies alike; supplies that differ are a circuits.Network with a source in each loop")
        if self.iron is not None:
            K0 = self.static.Dx @ self.static.uniform_state(self._I)
            kw["iron"] = lambda ops: IronCoupling(self.iron, ops, K0)
        return _dynamics(self.coil, self.turns, self.images, current, **kw)

    def harmonics(self, R_ref, x0=0.0, y0=0.0, nmax=20, npts=256):
        """B_n + i A_n (T) about (x0, y0): the strands' by the closed form, the iron's from its field on the circle."""
        th = 2.0 * np.pi * np.arange(npts) / npts
        bx, by = self.reaction(np.column_stack([x0 + R_ref * np.cos(th), y0 + R_ref * np.sin(th)]))
        return self._scaled().harmonics(R_ref, x0, y0, nmax) + (np.fft.fft(by + 1j * bx) / npts)[:nmax]

    def margins(self, self_field="file", every=False):
        """As ``Coil.margins``, the iron's field included. The load line is the straight one through this working point:
        with saturating iron the real one bends, so near the limit solve at the current in question (``scale_current``)."""
        return self._scaled().margins(self_field, extra_field=self.reaction, every=every)

    def tape_margins(self, criterion="self-consistent", **kw):
        """As ``CrossSection.tape_margins``, the iron's field included, as proportional to the current: with
        saturating iron the load line is the straight one through this working point."""
        return self._scaled().tape_margins(criterion, extra_field=self.reaction, **kw)


def _layer(spec, thickness, name, gap):
    """What lies between two lines of sheet, as the keywords of ``thermal.Interface`` plus the reach of the pairing."""
    if isinstance(spec, dict):
        d = dict(spec)
    elif isinstance(spec, (tuple, list)):
        d = dict(layer=tuple(spec))
    elif thickness > 0.0:
        d = dict(layer=(thickness, spec))
    else:
        raise ValueError(f"{name}: no insulation thickness to take for the layer (the turns' envelopes have none): give (thickness in m, thermal law)")
    d.setdefault("name", name)
    d.setdefault("gap", gap)
    return d


def _named(coils):
    """{name: cross-section} of what ``Magnet`` was given."""
    return _named_any(coils, CrossSection, "a coils.CrossSection, a list of them or {name: cross-section}")


def _named_any(coils, kind, what):
    if isinstance(coils, kind):
        return {"coil": coils}
    if isinstance(coils, dict):
        named = dict(coils)
    else:
        named = {f"coil{k}": c for k, c in enumerate(coils, start=1)}
    if not named or not all(isinstance(c, kind) for c in named.values()):
        raise TypeError(f"coils: {what}")
    return named


def _all_windings(coils):
    """True if what ``Magnet`` was given are 3D windings."""
    from .winding import Winding

    each = [coils] if isinstance(coils, Winding) else list(coils.values()) if isinstance(coils, dict) else list(coils) if isinstance(coils, (list, tuple)) else []
    return bool(each) and all(isinstance(c, Winding) for c in each)


def _merged(named, symmetry=None):
    """(the one cross-section of the coils, {name: its turns in it}, {name: its blocks in it}). The blocks are
    renumbered coil by coil; the coils' own turns come first, then their copies, as in any cross-section."""
    coils = list(named.values())
    sym = {tuple(c.symmetry) for c in coils}
    if symmetry is None:
        if len(sym) != 1:
            raise ValueError(f"the coils' symmetries differ ({sorted(sym)}): give the magnet's, symmetry=(about x = 0, about y = 0)")
        symmetry = sym.pop()
    symmetry = tuple(symmetry)
    if len(coils) == 1:
        c = coils[0] if tuple(coils[0].symmetry) == symmetry else replace(coils[0], symmetry=symmetry)
        return c, {next(iter(named)): list(range(len(c.turns)))}, {next(iter(named)): sorted(c.current)}
    if len({c.metric for c in coils}) != 1:
        raise ValueError("coils in the plane and coils in r-z in one magnet")
    ladders = any(c.contact is not None for c in coils)
    current, n, conductor, blocks_of, own, copies = {}, {}, {}, {}, [], []
    contact, len_own, len_copies = {}, [], []
    for name, c in named.items():
        new = {g: len(current) + k for k, g in enumerate(sorted(c.current), start=1)}
        blocks_of[name] = list(new.values())
        for g, k in new.items():
            current[k], n[k], conductor[k] = c.current[g], c.n[g], c.conductor[g]
            if c.contact is not None:
                contact[k] = c.contact.get(g) if isinstance(c.contact, dict) else c.contact
            elif ladders:
                contact[k] = None  # an insulated coil beside coils with contacts: its blocks in series with the ladder
        if ladders and c.metric == "cartesian":  # the turns' lengths, each coil's own (an insulated coil's too: its voltage is lumped with them)
            L = c.turn_lengths()
            len_own, len_copies = [*len_own, *L[: c.primary]], [*len_copies, *L[c.primary :]]
        own += [(name, replace(t, group=new[t.group])) for t in c.turns[: c.primary]]
        copies += [(name, replace(t, group=new[t.group])) for t in c.turns[c.primary :]]
    turns_of = {name: [i for i, (m, _) in enumerate(own + copies) if m == name] for name in named}
    more = dict(contact=contact, turn_length=(len_own + len_copies) or None) if contact else {}
    return CrossSection([t for _, t in own + copies], len(own), current, n, conductor, symmetry=symmetry, metric=coils[0].metric, **more), turns_of, blocks_of


def _parts(section):
    """(the kind of answer, {block: answer}) of the conductors of a cross-section to "what are you in a
    cross-section" (``conductors.section``). A bare sheet law is the smallest conductor: one line of it."""
    parts = _answers(section)
    kinds = {type(p) for p in parts.values()}
    if len(kinds) != 1:
        raise NotSupported(f"the blocks are {sorted(k.__name__ for k in kinds)} in the cross-section: one model holds one kind")
    return kinds.pop(), parts


def _answers(section):
    """{block: its conductor's answer to "what are you in a cross-section"}, of whatever kinds."""
    from ..conductors.section import SheetLines

    parts = {}
    for g, c in section.conductor.items():
        if hasattr(c, "in_cross_section"):
            parts[g] = c.in_cross_section()
        elif hasattr(c, "E") and hasattr(c, "kc"):
            parts[g] = SheetLines(c, 1, True)
        else:
            raise TypeError(f"block {g}: {type(c).__name__} is not a conductor (conductors.Tape, Stack, StrandCable, ... or a sheet law)")
    return parts


class LineSources:
    """Line currents in the plane as an applied field of ``Model2D`` (its ``aext``): the potential A_z for the
    equations and the yoke, the flux density for Kc(B).

    points (k, 2) in m and currents (A) of the lines at the factor 1; supply (k,): which entry of ``factor(t)``
    scales each line. Every line is written out, the copies under a symmetry included: no images are added."""

    def __init__(self, points, currents, supply, factor):
        self.points, self.currents = np.asarray(points, float).reshape(-1, 2), np.asarray(currents, float)
        self.supply, self.factor = np.asarray(supply, int), factor

    def at(self, t):
        """The lines' currents (A) at the time t."""
        return self.currents * np.asarray(self.factor(t), float)[self.supply]

    def __call__(self, t, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        r2 = (x[:, None] - self.points[None, :, 0]) ** 2 + (y[:, None] - self.points[None, :, 1]) ** 2
        return -1e-7 * np.log(r2) @ self.at(t)  # -mu0 I / (2 pi) ln r

    def B(self, t, x, y):
        return line_field(np.column_stack([x, y]), self.points, self.at(t))


def _unfold(mesh, c, parity_other):
    """The iron mesh and its mirror image across the line (x = 0 for c = 0, y = 0 for c = 1), joined along it. Nodes stay
    held only on the other line, if the potential is odd there (``parity_other`` < 0)."""
    from ..em2d.iron import IronMesh

    tol = 1e-9 * float(np.ptp(mesh.p, axis=0).max())
    held = mesh.dir_nodes[np.abs(mesh.p[mesh.dir_nodes, 1 - c]) <= tol] if parity_other < 0 else []
    s = np.where(np.arange(2) == c, -1.0, 1.0)
    return IronMesh.merge([IronMesh(mesh.p, mesh.tri, mesh.iface, held, region=mesh.region), IronMesh(mesh.p * s, mesh.tri[:, ::-1], mesh.iface, held, region=mesh.region)], weld=True)


def _symmetric_part(coil):
    """The turns in the part of the plane the input's symmetry lines leave (x > 0, y > 0 where there is one), and the
    images that make up the rest."""
    idx, images = _symmetric_indices(coil)
    return [coil.turns[i] for i in idx], images


def _symmetric_indices(coil):
    """As ``_symmetric_part``, the turns as indices into ``coil.turns``."""
    px, py = coil.symmetry
    mid = np.array([t.to_global(0.5 * t.cable.width, 0.0) for t in coil.turns])
    keep = (mid[:, 0] > 0 if px else True) & (mid[:, 1] > 0 if py else True) & np.ones(len(mid), bool)
    terms = [(sx, sy, (px if sx < 0 else 1.0) * (py if sy < 0 else 1.0)) for sx in ((1, -1) if px else (1,)) for sy in ((1, -1) if py else (1,))]
    return np.nonzero(keep)[0], Images(terms)


def _sheet_model(section, parts, lines=None, law=None, ne=40, grade=0.0, iron=None, supply=None, ell=None, **kw):
    """``Model2D`` of a cross-section whose conductors are lines of sheet (``conductors.section.SheetLines``).
    supply: {block: (circuit, its current in A)} where the blocks are on several supplies (``Magnet``); default one
    circuit, whose current is that of the block with the largest. ell: the length that every group's voltage and
    books are lumped with (m), where a network closes the circuits; default per metre of the modelled part."""
    from ..em2d.model import Sheet

    per = lambda v, g: v[g] if isinstance(v, dict) else v
    if section.metric not in ("cartesian", "axi"):
        raise ValueError(f"metric is 'cartesian' or 'axi', not {section.metric!r}")
    idx, images = _symmetric_indices(section)
    turns = [section.turns[i] for i in idx]
    ladder = section.contact is not None
    if ladder:  # every turn a circuit of its own (an insulated block's turns one), with its length where the plane does not give it
        length = section.turn_lengths()[idx] if section.metric == "cartesian" else None
        circuit_of = section.ladder_circuits()[0]
    elif supply is None:
        I0 = max(abs(v) for v in section.current.values())
        if not I0 > 0.0:
            raise ValueError("no block carries a current: the circuit's current is that of the block with the largest")
        supply = {g: (0, I0) for g in section.current}
    if section.metric == "axi":
        kw.setdefault("metric", "axi")
    sheets, groups, record = [], [], []
    for k, t in enumerate(turns):
        p = parts[t.group]
        nl = p.count if lines is None else int(per(lines, t.group))
        if nl < 1 or p.count % nl:
            raise ValueError(f"block {t.group}: {nl} lines do not divide its {p.count} tapes")
        if nl != p.count and law is None:
            raise ValueError(f"block {t.group}: a line that stands for {p.count // nl} tapes needs their law (law=)")
        what = p.conductor if law is None else per(law, t.group)
        if ladder:
            g = dict(circuit=int(circuit_of[k]), weight=t.sign)
            if length is not None:
                g["ell"] = float(length[k])
        else:
            g = dict(circuit=supply[t.group][0], weight=t.sign * section.current[t.group] / supply[t.group][1])
            if ell is not None:
                g["ell"] = float(ell)
        if p.joined:
            groups.append(g)
        for j, (a, b) in enumerate(t.layers(nl)):
            if not p.joined:
                groups.append(dict(g, weight=g["weight"] / nl))
            sheets.append(Sheet(a, b, what, len(groups) - 1, ne=ne, grade=grade, tag=f"turn {k + 1} line {j + 1}"))
            record.append((k, j, t.group, p.count // nl, nl))
    model = Model2D(sheets, groups, images=images, iron=iron, **kw)
    # per sheet: its turn (of the modelled ones), its line in the turn, its block, the tapes it stands for, the turn's lines
    model.section = dict(zip(("turn", "line", "block", "tapes", "lines"), np.array(record).T, strict=True))
    return model


def _dynamics(coil, turns, images, current, tau=None, twist_pitch=None, Rc=None, Ra=None, reduced=False, pc=None, compress=None, iron=None, strands=None, sections=None, filament_twist=None, fill=0.5, rrr=None, cells=True, supply_current=None, **kw):
    from ..circuits import Network
    from ..conductors.strand_cables import Rutherford
    from ..em2d.strands import (
        StrandDynamics,
        StrandOperators,
        cable_projection,
        project_conductance,
        reduced_conductance,
    )

    per = lambda v, b: v[b] if isinstance(v, dict) else v
    # the cable's twist pitch and contact resistances: the argument where one is given, the cable's own otherwise
    twist_of = lambda g: per(twist_pitch, g) if twist_pitch is not None else coil.conductor[g].twist_pitch
    rc_of = lambda g: per(Rc, g) if Rc is not None else coil.conductor[g].Rc
    ra_of = lambda g: per(Ra, g) if Ra is not None else coil.conductor[g].Ra
    pts, cur, rad, blk, trn, cables, taus, area, cell, gmd, scale, poly, amp = [], [], [], [], [], [], [], [], [], [], [], [], []
    k0 = 0
    for j, t in enumerate(turns):
        n1r, n2r = coil.n[t.group]
        n1, n2 = (n1r, n2r) if strands is None or coil.conductor[t.group].normal else per(strands, t.group)
        whole = (n1, n2) == (n1r, n2r)
        p = t.points(n1, n2).reshape(-1, 2)
        n, cd = len(p), coil.conductor[t.group]
        k = n1r * n2r / n  # strands per point
        pts.append(p)
        cur.append(np.full(n, t.sign * coil.current[t.group] / n))
        amp.append(np.full(n, t.sign / n))  # per ampere in the turn
        rad.append(np.full(n, 0.5 * cd.strand_diameter))
        area.append(np.full(n, k * 0.25 * np.pi * cd.strand_diameter**2))
        scale.append(np.full(n, k))
        blk.append(np.full(n, t.group))
        trn.append(np.full(n, j))
        w, h = t.cable.width, 0.5 * (t.cable.t_inner + t.cable.t_outer)
        if not whole and w / n2 > 3.0 * h and not (cells and not rc_of(t.group)):
            # Found on the LHC dipole with 2 x 2 points: the cells are then 7.5 mm wide and stacked 2 mm apart, their
            # moments are no longer point moments to each other, and the system turns singular at small time steps.
            raise NotSupported(f"strands = ({n1}, {n2}) leaves cells {1e3 * w / n2:.1f} mm wide in a cable {1e3 * h:.1f} mm thick: take at least {int(np.ceil(w / (3 * h)))} points across the width")
        cell.append(np.full(n, w * h / n))
        # a solid wire is its own rectangle: side by side, wires are closer than a round wire of their area is wide
        poly.append(np.full((n, 4, 2), np.nan) if whole and not cd.normal else t.cells(n1, n2).reshape(-1, 4, 2))
        gmd.append(np.full(n, 0.5 * cd.strand_diameter * np.exp(-0.25) if whole else 0.2235 * (w / n2 + h / n1)))
        if tau is not None and not callable(tau):
            taus.append(np.full(n, per(tau, t.group)))
        if rc_of(t.group):
            if n1r != 2:
                raise NotSupported(f"interstrand currents need the cable's strands in two layers; block {t.group} has {n1r}")
            pr = t.points(2, n2r).reshape(-1, 2)
            rnd = np.r_[np.arange(n2r), np.arange(2 * n2r - 1, n2r - 1, -1)]  # round the cable: along one layer, back along the other
            T = Rutherford.of(cd, twist_pitch=twist_of(t.group), Rc=rc_of(t.group), Ra=ra_of(t.group)).network(2 * n2r)  # the cable answers (D70)
            if reduced:
                u = (pr[:n2r] - pr[:n2r].mean(axis=0)) @ (pr[n2r - 1] - pr[0]) / np.linalg.norm(pr[n2r - 1] - pr[0])
                T = reduced_conductance(T, np.column_stack([np.r_[u, u[::-1]], np.r_[np.ones(n2r), -np.ones(n2r)]]))
            if whole:
                cables.append((k0 + rnd, T))
            else:
                cables.append((k0 + np.arange(n), project_conductance(T, cable_projection(pr[rnd], p))))
        k0 += n
    xy, cur0, b = np.concatenate(pts), np.concatenate(cur), np.concatenate(blk)
    scale = np.concatenate(scale)
    # each block's strand as one object (``conductors.strand.Strand``, DECISIONS D70): what follows asks it, where
    # until 0.122.16 it read the conductor table's row and decided itself what a row without a fit means
    from ..conductors.strand import FilamentMagnetisation, Strand

    r0 = float(rrr if rrr is not None else (coil.default_rrr() or 100.0))
    st = {g: Strand.of(coil.conductor[g], rrr=r0, fill=fill, filament_twist=None if filament_twist is None or coil.conductor[g].normal else per(filament_twist, g)) for g in set(b)}
    if pc is True:
        sc = {g for g in st if np.isfinite(st[g].cu_sc)}
        if any(st[g].jc is None for g in sc):
            raise NotSupported("persistent currents need a critical-current fit for every block")
        if len({st[g].T for g in sc}) > 1:
            raise NotSupported("persistent currents with blocks at different temperatures")

        def jc(B, T):
            out = np.zeros(len(B))  # nothing in a normal-conducting block
            for g in sc:
                out[b == g] = st[g].jc(B[b == g], T if np.ndim(T) == 0 else np.asarray(T)[b == g])
            return out

        rf = np.array([0.5 * st[g].filament_diameter for g in b])
        pc = FilamentMagnetisation(jc, st[min(sc)].T, np.maximum(rf, 1e-9), scale * np.array([st[g].area_sc for g in b]))
    poly = np.concatenate(poly)
    ops = StrandOperators(xy, np.concatenate(rad), images=images, compress=compress, gmd=np.concatenate(gmd), cells=poly if cells and np.isfinite(poly).any() else None)
    B0, A0 = ops.B_of_i(cur0), ops.A_of_i(cur0)
    I0 = max(abs(v) for v in coil.current.values())
    unit, weights = (B0, A0), len(ops.images) * cur0 / I0
    tau_all = np.concatenate(taus) if taus else tau
    if filament_twist is not None:  # the time constant from the matrix: tau = fill mu0 (l / 2 pi)^2 / (2 rho_Cu(T, RRR, B))

        if tau is not None:
            raise ValueError("give the interfilament time constant (tau) or the filaments' twist pitch, not both")
        cs = coil.conductor
        # per point, from its block's strand: the twist pitch (none for a strand without superconductor) and the RRR
        lp = np.array([st[g].filament_twist or 0.0 for g in b], float)
        r3 = np.array([st[g].rrr for g in b])
        # the copper's resistivity is the strand's (its conductor's sources: ROXIE's for a coil from a ROXIE file)
        fits = {}
        for j, g in enumerate(b):
            fits.setdefault(st[g]._fit("copper", "rho"), []).append(j)
        if len(fits) == 1:
            rho_cu = next(iter(fits))
        else:

            def rho_cu(T, rrr, B):
                T, B = np.broadcast_to(T, r3.shape), np.broadcast_to(B, r3.shape)
                out = np.empty(r3.shape)
                for f, j in fits.items():
                    out[j] = f(T[j], rrr[j], B[j])
                return out

        # A solid copper wire w x t: its eddy currents in a transverse field have tau = mu0 t^2 / (24 rho) for the field
        # along w and mu0 w^2 / (24 rho) along t; one value here, their mean.
        a2 = np.array([(cs[g].cable.width ** 2 + cs[g].cable.t_inner ** 2) / 48.0 if cs[g].normal else 0.0 for g in b])
        tau_all = lambda B, T: (4e-7 * np.pi) * (fill * (lp / (2 * np.pi)) ** 2 / 2.0 + a2) / rho_cu(T, r3, B)
    if isinstance(current, Network):  # per winding: the field of one ampere in its turns, and their shares of its flux
        names = [w.name for w in current.windings]
        if sections is None and len(names) == 1:
            sections = {names[0]: range(len(turns))}
        if sections is None or set(sections) != set(names):
            raise ValueError(f"sections: the turns (indices into the modelled turns) of each of the network's windings {names}")
        which = np.concatenate(trn)
        # a block without current in the input carries its winding's; the others the winding's in the ratio of the
        # input's currents, to the largest of the coil or, in a magnet of several supplies, of the block's own supply
        unit_I = I0 if supply_current is None else np.array([supply_current[g] for g in b])
        per_amp = np.where(np.array([coil.current[g] for g in b]) == 0.0, np.concatenate(amp), cur0 / unit_I)
        share = [np.where(np.isin(which, list(sections[n])), per_amp, 0.0) for n in names]
        unit, weights = [(ops.B_of_i(c), ops.A_of_i(c)) for c in share], len(ops.images) * np.array(share)
    sd = StrandDynamics(ops, unit=unit, drive=current, I_unit=I0, area=np.concatenate(area), tau=tau_all, cables=cables,
                        pc=pc, iron=None if iron is None else iron(ops), cell_area=np.concatenate(cell), weights=weights, **kw)  # fmt: skip
    sd.currents0, sd.block, sd.turn, sd.I0, sd.per_point = cur0, b, np.concatenate(trn), I0, scale
    sd.coil, sd.turns, sd.current = coil, list(turns), current
    sd.strands = st  # {block: conductors.strand.Strand}
    sd.T_points = np.array([coil.conductor[g].T for g in b], float)  # until a thermal model says otherwise
    sd.points = {g: ((coil.n[g]) if strands is None or coil.conductor[g].normal else per(strands, g)) for g in set(b)}
    return sd
