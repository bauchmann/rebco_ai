"""The 2D coil of a ROXIE ``.data`` file with its cable data (``.cadata``), as turns, strands and critical surfaces.

What is read: cos-theta blocks (with imaging and turning), block groups with multipole symmetry ("all" or "none"), the
cable, strand, filament and insulation tables, Nb-Ti fits (type 1), the contraction DCONT and the shift SHIFT2. What would
change the coil and is not read raises ``RoxieNotSupported``; what is in the file but outside the coil (iron, persistent
currents, plots, optimisation) is named in ``RoxieCoil.not_read``.

Conventions of ROXIE that are kept, so that its numbers come out: line currents at the strand positions n1 x n2; the
superconductor's current density from the strands' cross-section without the cabling angle; Jc lowered by the cable's
degradation in per cent; margins per strand at the strand's field, on a load line that is straight through the origin; the
strand's self field as ``RoxieCoil.margins`` describes. Two things ROXIE does on cool-down (DCONT) are kept although a
uniform contraction would not do them: the insulation keeps its warm thickness (the bare cable takes up the difference), and
the line a block starts on goes through the WARM radius at phi, which moves a block with alpha - phi = 5 degrees by 8 um.
"""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import cKDTree

from ..coils import CableEnvelope, cos_theta_block, line_field, line_harmonics, sheets_of
from ..em2d.iron import Iron
from ..em2d.model import Model2D
from ..kernels.log2d import Images
from ..materials.lts import NbTi, check_self_field
from ..materials.provenance import Source
from .errors import RoxieNotSupported

__all__ = ["Conductor", "RoxieCoil", "RoxieMagnet", "copper_wire", "read_cadata", "read_coil"]


@dataclass(frozen=True)
class Conductor:
    """One row of the CONDUCTOR table with the rows it refers to. Lengths in m."""

    name: str
    cable: CableEnvelope
    strands: int
    strand_diameter: float
    cu_sc: float
    filament_diameter: float
    T: float
    jc: object  # a law of ``materials.lts``, the cable's degradation included; None without a fit
    degradation: float  # fraction
    rrr: float | None = None  # of this conductor's copper, where it is not the coil's

    @property
    def normal(self):
        """No superconductor in it: a copper wire (cu_sc infinite)."""
        return not np.isfinite(self.cu_sc)

    @property
    def area_sc(self):
        """Superconductor in the cable (m^2)."""
        return 0.0 if self.normal else self.strands * 0.25 * np.pi * self.strand_diameter**2 / (1.0 + self.cu_sc)

    @property
    def area_cu(self):
        """Copper in the cable (m^2)."""
        return self.strands * 0.25 * np.pi * self.strand_diameter**2 - self.area_sc


def copper_wire(name, width, thickness, insulation=0.0, T=1.9, rrr=100.0):
    """A solid rectangular copper wire as a ``Conductor``, for normal-conducting windings beside a coil (the coils of an
    ESC discharge): ``width`` x ``thickness`` bare (m), ``insulation`` on every face. One point of a strand model, a
    round wire of the same area to the field model; no superconductor, so it is resistive at any current."""
    d = float(np.sqrt(4.0 * width * thickness / np.pi))
    return Conductor(name, CableEnvelope(float(width), float(thickness), float(thickness), float(insulation), float(insulation)), 1, d, np.inf, 0.0, float(T), None, 0.0, float(rrr))


def _table(path, keyword):
    """The rows of a .cadata table as lists, by position: ROXIE renamed columns between versions, not their order."""
    try:
        from roxieapi.input.parser import read_bottom_header_table
    except ImportError as e:
        raise ImportError("reading ROXIE files needs CERN's roxie-api: pip install rebco_ai[roxie]") from e
    t = read_bottom_header_table(str(path), keyword=keyword)
    return {str(r[1]): list(r) for r in t.itertuples(index=False, name=None)}


def _law(row, degradation, path):
    name, kind, c = row[1], int(row[2]), [float(v) for v in row[3:-1]]
    if kind != 1:
        raise RoxieNotSupported(f"critical-current fit '{name}' is of type {kind}: only type 1 (Bottura's Nb-Ti) is read so far")
    src = Source(f"ROXIE cable database {path}, fit '{name}' (type 1, L. Bottura 2000)", "as stated there",
                 notes=f"Jc_ref includes the cable's degradation of {100 * degradation:g} %")  # fmt: skip
    return NbTi(c[0] * (1.0 - degradation), C0=c[5], alpha=c[2], beta=c[3], gamma=c[4], Bc20=c[6], Tc0=c[1], source=src)


def read_cadata(path, names=None, jc_data="not stated", correction=None):
    """The conductors of a .cadata file, {name: Conductor}; names: only these (a fit that cannot be read raises).
    jc_data: "raw" or "self_field_corrected", how the data behind the fits were treated (the file does not say), and
    correction the rule, in the names of ``RoxieCoil.margins``."""
    t = {k: _table(path, k) for k in ("CONDUCTOR", "CABLE", "STRAND", "FILAMENT", "INSUL", "REMFIT")}
    out = {}
    for name in t["CONDUCTOR"] if names is None else names:
        if name not in t["CONDUCTOR"]:
            raise KeyError(f"conductor '{name}' is not in {path}")
        row = t["CONDUCTOR"][name]
        if int(row[2]) != 1:
            raise RoxieNotSupported(f"conductor '{name}' is of type {row[2]}: only type 1 (Rutherford cable) is read")
        cab, strand, fil, ins = t["CABLE"][row[3]], t["STRAND"][row[4]], t["FILAMENT"][row[5]], t["INSUL"][row[6]]
        deg = 0.01 * float(cab[7])
        fit = str(fil[4])
        out[name] = Conductor(
            name, CableEnvelope(1e-3 * cab[2], 1e-3 * cab[3], 1e-3 * cab[4], ins_width=1e-3 * ins[2], ins_thick=1e-3 * ins[3]),
            int(cab[5]), 1e-3 * strand[2], float(strand[3]), 1e-6 * fil[2], T=float(row[-2]),
            jc=_law(t["REMFIT"][fit], deg, path).treated(jc_data, correction) if fit in t["REMFIT"] else None, degradation=deg)  # fmt: skip
    return out


@dataclass
class RoxieCoil:
    """turns: every turn of the cross-section, symmetric ones written out, with ``group`` the block's number as ROXIE
    counts the input (from 1) and ``sign`` the symmetry's; current: A per block; n: {block: (n1, n2)}; primary: how many of
    the turns are those of the input, which come first."""

    turns: list
    primary: int
    current: dict
    n: dict
    conductor: dict
    not_read: list = field(default_factory=list)
    lself: bool = False  # the input's LSELF: the strands' self field
    iron_options: dict = field(default_factory=dict)  # scale (m per unit of the .iron file), mirror_x, mirror_y, design
    title: str = ""
    quench: dict = field(default_factory=dict)  # the input's quench tables, as ``quench_inputs`` reads them; empty without any
    winding: dict = field(default_factory=dict)  # layers: the blocks of every block group, in the LAYER table's order; reversed: the blocks with a negative number of conductors; copies: {block: copies the symmetry made}; rrr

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
        {block: value}; without Rc no interstrand currents. reduced: True for two current patterns per cable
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

    def quench_inputs(self):
        """What the input's quench tables say, in the arguments of ``em2d.strand_quench.StrandQuench``:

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

    def harmonics(self, R_ref, x0=0.0, y0=0.0, nmax=20):
        """B_n + i A_n (T) about (x0, y0) of the coil alone."""
        p, cur, _ = self.strands()
        return line_harmonics(p - np.array([x0, y0]), cur, R_ref, nmax=nmax)

    def with_iron(self, iron, curves, h=None, per_element=2, half_circles="roxie", unfold="", **kw):
        """The coil in its yoke, ``RoxieMagnet``. iron: the path of the .iron file, or an ``IronGeometry``, or an
        ``IronMesh`` of one's own with the region numbers of ``curves``; curves: the path of the .bhdata file, {material name:
        law}, or for an ``IronMesh`` {region: law}. The unit of length, the symmetry lines and the design variables are those of
        the .data file. h, per_element: how fine, as ``IronGeometry.mesh``; half_circles: as ``read_iron``; kw: for ``em2d.iron.Iron``.
        unfold: "x", "y" or "xy": the symmetry lines (x = 0, y = 0) to give up. The yoke of the input is mirrored across
        them and joined, and the turns on both sides are the model's own: for what the symmetry forbids, as the two poles
        of a dipole carrying different currents (a CLIQ unit from pole to pole), where ``dynamics`` needs both as
        ``sections``. The static field is the folded model's; the cost is that of twice the turns and iron per line."""
        from .iron import IronGeometry, read_bhdata, read_iron

        o = self.iron_options
        if not isinstance(iron, IronGeometry) and not hasattr(iron, "tri"):
            iron = read_iron(iron, design=o["design"], scale=o["scale"], half_circles=half_circles)
        if isinstance(iron, IronGeometry):
            if not isinstance(curves, dict):
                curves = read_bhdata(curves, iron.materials)
            iron, curves = iron.mesh(h, per_element, o["mirror_x"], o["mirror_y"]), iron.laws(curves)
        coil = self
        for c in unfold:
            if c not in "xy" or not coil.iron_options[f"mirror_{c}"]:
                raise ValueError(f"unfold={unfold!r}: {c} = 0 is not a symmetry line of the input (unfold takes 'x', 'y' or 'xy')")
            iron = _unfold(iron, "xy".index(c), coil.iron_options["mirror_y" if c == "x" else "mirror_x"])
            coil = replace(coil, iron_options=dict(coil.iron_options, **{f"mirror_{c}": 0}))
        return RoxieMagnet(coil, iron, curves, **kw)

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
          "file"    "cell" or "none" as the input's LSELF says
        I in the last three is the current of one of the n1 x n2 lines for "cell", of a real strand otherwise.
        extra_field: a function of the points (k, 2) -> (Bx, By), for instance an iron's reaction. It is then part
        of a field taken as proportional to the current on the load line, which saturating iron is not."""
        rule = ("cell" if self.lself else "none") if self_field == "file" else self_field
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


class RoxieMagnet:
    """A coil in nonlinear iron at the input's currents: the iron's reaction from ``em2d.iron`` to the cables' layers as
    sheets, the coil's own field from its strands as line currents, as ROXIE's. ``scale_current`` computes another current."""

    def __init__(self, coil, mesh, laws, **kw):
        o = coil.iron_options
        self.coil, self.factor = coil, 1.0
        px, py = o["mirror_x"], o["mirror_y"]
        p, cur, _ = coil.strands()
        for parity, m in ((px, (-1.0, 1.0)), (py, (1.0, -1.0))):
            if parity:
                d, j = cKDTree(p).query(p * m)
                if d.max() > 1e-3 * np.ptp(p) or np.abs(cur[j] - parity * cur).max() > 1e-6 * np.abs(cur).max():
                    raise ValueError(f"the input says that the field is {'even' if parity > 0 else 'odd'} about {'x' if m[0] < 0 else 'y'} = 0, and the coil is not: the iron cannot be reduced to one side")
        turns, self.images = _symmetric_part(coil)
        self.turns = turns
        sheets, groups = [], []
        for n1 in sorted({n for n, _ in coil.n.values()}):  # blocks may be divided differently
            s, g = sheets_of([t for t in turns if coil.n[t.group][0] == n1], n1, ne=12)
            for q in s:
                q.group += len(groups)
            sheets, groups = sheets + s, groups + g
        self.iron = Iron(mesh, laws, **kw)
        self.model = Model2D(sheets, groups, images=self.images, iron=self.iron, source_only=True)
        self._I = np.zeros(max(coil.current) + 1)
        for b, v in coil.current.items():
            self._I[b] = v
        self.scale_current(1.0)

    def scale_current(self, factor):
        """Solve for the input's currents times ``factor``. Returns the magnet."""
        self.factor = float(factor)
        self.state = self.model.iron_state(self.model.uniform_state(self.factor * self._I))
        if not self.state["converged"]:
            raise RuntimeError("the iron did not converge")
        return self

    def _scaled(self):
        return replace(self.coil, current={b: self.factor * v for b, v in self.coil.current.items()})

    def reaction(self, at):
        """(Bx, By) of the iron alone at points (k, 2) in the air."""
        at = np.asarray(at, float).reshape(-1, 2)
        return self.iron.B_points(self.state, at[:, 0].copy(), at[:, 1].copy())

    def dynamics(self, current, **kw):
        """As ``RoxieCoil.dynamics``, with the yoke in the loop: it answers the transport current, the strands'
        magnetisation and the interstrand currents (``em2d.strands.IronCoupling``). Only the turns of the symmetric part
        are unknowns, the others their images."""
        from ..em2d.strands import IronCoupling

        K0 = self.model.Dx @ self.model.uniform_state(self._I)
        return _dynamics(self.coil, self.turns, self.images, current, iron=lambda ops: IronCoupling(self.iron, ops, K0), **kw)

    def harmonics(self, R_ref, x0=0.0, y0=0.0, nmax=20, npts=256):
        """B_n + i A_n (T) about (x0, y0): the strands' by the closed form, the iron's from its field on the circle."""
        th = 2.0 * np.pi * np.arange(npts) / npts
        bx, by = self.reaction(np.column_stack([x0 + R_ref * np.cos(th), y0 + R_ref * np.sin(th)]))
        return self._scaled().harmonics(R_ref, x0, y0, nmax) + (np.fft.fft(by + 1j * bx) / npts)[:nmax]

    def margins(self, self_field="file", every=False):
        """As ``RoxieCoil.margins``, the iron's field included. The load line is the straight one through this working point:
        with saturating iron the real one bends, so near the limit solve at the current in question (``scale_current``)."""
        return self._scaled().margins(self_field, extra_field=self.reaction, every=every)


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
    o = coil.iron_options
    px, py = o["mirror_x"], o["mirror_y"]
    mid = np.array([t.to_global(0.5 * t.cable.width, 0.0) for t in coil.turns])
    keep = (mid[:, 0] > 0 if px else True) & (mid[:, 1] > 0 if py else True) & np.ones(len(mid), bool)
    terms = [(sx, sy, (px if sx < 0 else 1.0) * (py if sy < 0 else 1.0)) for sx in ((1, -1) if px else (1,)) for sy in ((1, -1) if py else (1,))]
    return [t for t, k in zip(coil.turns, keep, strict=True) if k], Images(terms)


def _dynamics(coil, turns, images, current, tau=None, twist_pitch=None, Rc=None, Ra=None, reduced=False, pc=None, compress=None, iron=None, strands=None, sections=None, filament_twist=None, fill=0.5, rrr=None, cells=True, **kw):
    from ..circuits import Network
    from ..em2d.strands import (
        StrandDynamics,
        StrandOperators,
        band_conductance,
        cable_projection,
        project_conductance,
        reduced_conductance,
    )

    per = lambda v, b: v[b] if isinstance(v, dict) else v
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
        if not whole and w / n2 > 3.0 * h and not (cells and not (Rc is not None and per(Rc, t.group))):
            # Found on the LHC dipole with 2 x 2 points: the cells are then 7.5 mm wide and stacked 2 mm apart, their
            # moments are no longer point moments to each other, and the system turns singular at small time steps.
            raise RoxieNotSupported(f"strands = ({n1}, {n2}) leaves cells {1e3 * w / n2:.1f} mm wide in a cable {1e3 * h:.1f} mm thick: take at least {int(np.ceil(w / (3 * h)))} points across the width")
        cell.append(np.full(n, w * h / n))
        # a solid wire is its own rectangle: side by side, wires are closer than a round wire of their area is wide
        poly.append(np.full((n, 4, 2), np.nan) if whole and not cd.normal else t.cells(n1, n2).reshape(-1, 4, 2))
        gmd.append(np.full(n, 0.5 * cd.strand_diameter * np.exp(-0.25) if whole else 0.2235 * (w / n2 + h / n1)))
        if tau is not None and not callable(tau):
            taus.append(np.full(n, per(tau, t.group)))
        if Rc is not None and per(Rc, t.group):
            if n1r != 2:
                raise RoxieNotSupported(f"interstrand currents need the cable's strands in two layers; block {t.group} has {n1r}")
            pr = t.points(2, n2r).reshape(-1, 2)
            rnd = np.r_[np.arange(n2r), np.arange(2 * n2r - 1, n2r - 1, -1)]  # round the cable: along one layer, back along the other
            T = band_conductance(2 * n2r, per(twist_pitch, t.group), per(Rc, t.group), per(Ra, t.group))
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
    if pc is True:
        from ..materials.persistent import FilamentMagnetisation

        cs = coil.conductor
        sc = {g for g in set(b) if not cs[g].normal}
        if any(cs[g].jc is None for g in sc):
            raise RoxieNotSupported("persistent currents need a critical-current fit for every block")
        if len({cs[g].T for g in sc}) > 1:
            raise RoxieNotSupported("persistent currents with blocks at different temperatures")

        def jc(B, T):
            out = np.zeros(len(B))  # nothing in a normal-conducting block
            for g in sc:
                out[b == g] = cs[g].jc(B[b == g], T if np.ndim(T) == 0 else np.asarray(T)[b == g])
            return out

        rf = np.array([0.5 * cs[g].filament_diameter for g in b])
        pc = FilamentMagnetisation(jc, cs[min(sc)].T, np.maximum(rf, 1e-9), scale * np.array([cs[g].area_sc / cs[g].strands for g in b]))
    poly = np.concatenate(poly)
    ops = StrandOperators(xy, np.concatenate(rad), images=images, compress=compress, gmd=np.concatenate(gmd), cells=poly if cells and np.isfinite(poly).any() else None)
    B0, A0 = ops.B_of_i(cur0), ops.A_of_i(cur0)
    I0 = max(abs(v) for v in coil.current.values())
    unit, weights = (B0, A0), len(ops.images) * cur0 / I0
    tau_all = np.concatenate(taus) if taus else tau
    if filament_twist is not None:  # the time constant from the matrix: tau = fill mu0 (l / 2 pi)^2 / (2 rho_Cu(T, RRR, B))
        from ..materials import cryo

        if tau is not None:
            raise ValueError("give the interfilament time constant (tau) or the filaments' twist pitch, not both")
        cs = coil.conductor
        rho_cu, lp = cryo.fit("copper", "rho"), np.array([0.0 if cs[g].normal else per(filament_twist, g) for g in b], float)
        r0 = float(rrr if rrr is not None else (coil.winding.get("rrr") or 100.0))
        r3 = np.array([cs[g].rrr or r0 for g in b])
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
        per_amp = np.where(np.array([coil.current[g] for g in b]) == 0.0, np.concatenate(amp), cur0 / I0)  # a block without current in the input carries its winding's
        share = [np.where(np.isin(which, list(sections[n])), per_amp, 0.0) for n in names]
        unit, weights = [(ops.B_of_i(c), ops.A_of_i(c)) for c in share], len(ops.images) * np.array(share)
    sd = StrandDynamics(ops, unit=unit, drive=current, I_unit=I0, area=np.concatenate(area), tau=tau_all, cables=cables,
                        pc=pc, iron=None if iron is None else iron(ops), cell_area=np.concatenate(cell), weights=weights, **kw)  # fmt: skip
    sd.currents0, sd.block, sd.turn, sd.I0, sd.per_point = cur0, b, np.concatenate(trn), I0, scale
    sd.coil, sd.turns, sd.current = coil, list(turns), current
    sd.T_points = np.array([coil.conductor[g].T for g in b], float)  # until a thermal model says otherwise
    sd.points = {g: ((coil.n[g]) if strands is None or coil.conductor[g].normal else per(strands, g)) for g in set(b)}
    return sd


_OUTSIDE = dict(LBEMFEM="iron (BEM-FEM)", LIRON="iron yoke", LMIRIRON="mirror iron", LPERS="persistent currents", LEDDY="magnetisation and coupling currents",
                LIFF="interfilament currents", LICCA="interstrand currents", LICC="interstrand currents (network)", LQUENCH="quench",
                LALGO="optimisation")  # fmt: skip
_CHANGES = dict(LSOLE="solenoid", LEND="coil ends (3D)", LMORPH="mesh morphing of the coil")


def _cold_start(r, cold, phi, alpha):
    """The polar angle at which the line through (r, phi) at the angle alpha meets the circle of radius cold x r."""
    p, d = r * np.array([np.cos(phi), np.sin(phi)]), np.array([np.cos(alpha), np.sin(alpha)])
    q = p + (-(p @ d) + np.sqrt((p @ d) ** 2 - r * r * (1.0 - cold**2))) * d
    return float(np.arctan2(q[1], q[0]))


def read_coil(data, cadata, jc_data="not stated", correction=None):
    """The coil of a ROXIE .data file. cadata: the cable database (the path written in the file is another machine's and is
    not followed). jc_data, correction: as ``read_cadata``; say it if you know it."""
    try:
        from roxieapi.input.parser import RoxieInputParser
    except ImportError as e:
        raise ImportError("reading ROXIE files needs CERN's roxie-api: pip install rebco_ai[roxie]") from e
    f = RoxieInputParser.from_datafile(str(data))
    rows = lambda k: f.get_block(k).to_dict("records")
    for k, what in _CHANGES.items():
        if f.options.get(k):
            raise RoxieNotSupported(f"{what} ({k}=T)")
    not_read = sorted({what for k, what in _OUTSIDE.items() if f.options.get(k)})
    cold = 1.0  # what is left of every length of the coil after cool-down
    for o in rows("BLOCKOPTION"):
        if o["string"] == "CONTR" and not np.any(np.atleast_1d(o["block"])):  # the contraction of every block, as the design variable DCONT
            cold = 1.0 - float(o["value"])
        else:
            raise RoxieNotSupported(f"block option {o['string']} of block {o['block']} (only CONTR of all blocks)")
    rrr = None
    for d in rows("DESIGN"):
        if d["string"] == "DCONT":
            cold = 1.0 - float(d["xs"])
        elif d["string"] == "RRR":  # of the copper, for quench and for the magnetoresistance in the transient effects
            rrr = float(d["xs"])
        elif d["string"] == "DCCONT":
            not_read.append("contraction of the iron (DCCONT)")
        else:
            raise RoxieNotSupported(f"design variable {d['string']}")
    shift = {}
    for e in rows("EULER") if f.options.get("LEULER") else []:
        if e["string"] != "SHIFT2" or int(e["act"]) != 1:
            raise RoxieNotSupported(f"transformation {e['string']} acting on type {e['act']} (only SHIFT2 of block groups)")
        for g in e["bcs"]:
            if g in shift:
                raise RoxieNotSupported("two shifts of one block group")
            shift[g] = (1e-3 * e["x"], 1e-3 * e["y"])

    blocks = {int(b["no"]): b for b in rows("BLOCK")}
    cond = read_cadata(cadata, sorted({b["condname"] for b in blocks.values()}), jc_data, correction)
    group = {}
    for lay in rows("LAYER") if f.options.get("LAYER") else []:
        for b in lay["blocks"]:
            group[b] = lay
    first, copies, ncopy = [], [], {}
    for no, b in blocks.items():
        if int(b.get("type", 1)) != 1:
            raise RoxieNotSupported(f"block {no} is of type {b['type']}: only cos-theta blocks (1) are read")
        c = cond[b["condname"]].cable
        r, phi, alpha = 1e-3 * b["radius"], np.radians(b["phi"]), np.radians(b["alpha"])
        if cold != 1.0:
            lost = 2.0 * (1.0 - cold)  # of the insulation on both sides, taken from the bare cable
            c = CableEnvelope(cold * c.width - lost * c.ins_width, cold * c.t_inner - lost * c.ins_thick, cold * c.t_outer - lost * c.ins_thick, c.ins_width, c.ins_thick)
            phi = _cold_start(r, cold, phi, alpha)
        turns = cos_theta_block(c, abs(int(b["nco"])), cold * r, phi, alpha, group=no)  # a negative number only turns the winding's order round
        if int(b["imag"]) == 1:
            turns = [t.mapped((1.0, 0.0, 0.0, -1.0, 1.0)) for t in turns]
        lay = group.get(no, dict(no=None, symm=0, typexy=0))
        symm, kind = int(lay["symm"]), int(lay["typexy"])
        if symm == 0 or kind == 0:
            maps = Images().maps
        elif kind == 1 and symm in (2, 4, 6, 8, 10, 12):
            maps = Images.sector(symm, mirror=1).maps
        elif kind == 2 and symm == 2:  # one coil of a dipole: the return on the other side of the pole, the current reversed
            maps = [Images().maps[0], (-1.0, 0.0, 0.0, 1.0, -1.0)]
        else:
            raise RoxieNotSupported(f"block group {lay['no']} with symmetry {symm}, type {kind} (only multipoles 2 to 12 typed 'all' or 'none', and 'one coil' of a dipole)")
        a = np.radians(b["turn"])  # a block is turned after the symmetry has copied it
        rot = (np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1.0)
        for k, m in enumerate(maps):
            moved = [t.mapped(m).mapped(rot).shifted(*shift.get(lay["no"], (0.0, 0.0))) for t in turns]
            (first if k == 0 else copies).extend(moved)
        ncopy[no] = len(maps) - 1
    iron = dict(scale=1.0, mirror_x=0, mirror_y=0, design={})
    for io in rows("IRONYOKEOPTIONS"):
        if int(io["symtype"]) not in (0, 1) and (f.options.get("LIRON") or f.options.get("LBEMFEM")):
            raise RoxieNotSupported(f"iron symmetry of type {io['symtype']} (only mirrors)")
        plane = {1: 0, 2: 1, 3: -1}  # none; tangential H = 0: the potential is even; normal B = 0: it is odd
        iron.update(scale=1e-3 if int(io["scale"]) == 1 else 1.0, mirror_x=plane[int(io["yzplane"])], mirror_y=plane[int(io["zxplane"])])
    return RoxieCoil(first + copies, len(first), {no: float(b["current"]) for no, b in blocks.items()}, {no: (int(b["n1"]), int(b["n2"])) for no, b in blocks.items()},
                     {no: cond[b["condname"]] for no, b in blocks.items()}, sorted(set(not_read)), bool(f.options.get("LSELF")), iron, (f.comment or "").strip(),
                     {k: rows(k) for k in ("QUENCHG", "QUENCHEN", "QUENCHTM", "QUENCHP", "QUENCHS") if rows(k)},
                     dict(layers=[list(lay["blocks"]) for lay in rows("LAYER")] if f.options.get("LAYER") else [], reversed=[no for no, b in blocks.items() if int(b["nco"]) < 0], copies=ncopy, rrr=rrr))  # fmt: skip
