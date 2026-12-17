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

from dataclasses import dataclass, field

import numpy as np

from ..coils import CableEnvelope, cos_theta_block, line_field, line_harmonics
from ..kernels.log2d import Images
from ..materials.lts import NbTi, check_self_field
from ..materials.provenance import Source

__all__ = ["Conductor", "RoxieCoil", "RoxieNotSupported", "read_cadata", "read_coil"]


class RoxieNotSupported(NotImplementedError):
    """The input asks for something that changes the coil and that this reader does not know."""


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

    @property
    def area_sc(self):
        """Superconductor in the cable (m^2)."""
        return self.strands * 0.25 * np.pi * self.strand_diameter**2 / (1.0 + self.cu_sc)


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
    title: str = ""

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

    def harmonics(self, R_ref, x0=0.0, y0=0.0, nmax=20):
        """B_n + i A_n (T) about (x0, y0) of the coil alone."""
        p, cur, _ = self.strands()
        return line_harmonics(p - np.array([x0, y0]), cur, R_ref, nmax=nmax)

    def _cell_sides(self):
        """(k, 4, 2): the middles of the four sides of every strand's cell, the cable cut into n1 x n2 cells."""
        out = []
        for t in self.turns[: self.primary]:
            n1, n2 = self.n[t.group]
            f, s = np.meshgrid((2.0 * np.arange(n1) + 1.0) / n1 - 1.0, (np.arange(n2) + 0.5) / n2, indexing="ij")
            side = [(f - 1.0 / n1, s), (f + 1.0 / n1, s), (f, s - 0.5 / n2), (f, s + 0.5 / n2)]
            w = t.cable.width
            out.append(np.stack([t.to_global(w * sk, fk * t.cable.half(w * sk)) for fk, sk in side], axis=2).reshape(-1, 4, 2))
        return np.concatenate(out)

    def margins(self, self_field="file", extra_field=None):
        """Per strand of the input's turns, a dict of arrays: x, y, block, Bx, By, B (T), J (A/m^2 of superconductor), load_line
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
        at, _, blk = self.strands(primary=True)
        p, cur, _ = self.strands()
        if rule == "cell":
            side = self._cell_sides()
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
    if rows("BLOCKOPTION"):
        raise RoxieNotSupported("block options (BLOCKOPTION)")

    cold = 1.0  # what is left of every length of the coil after cool-down
    for d in rows("DESIGN"):
        if d["string"] == "DCONT":
            cold = 1.0 - float(d["xs"])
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
    first, copies = [], []
    for no, b in blocks.items():
        if int(b.get("type", 1)) != 1:
            raise RoxieNotSupported(f"block {no} is of type {b['type']}: only cos-theta blocks (1) are read")
        c = cond[b["condname"]].cable
        r, phi, alpha = 1e-3 * b["radius"], np.radians(b["phi"]), np.radians(b["alpha"])
        if cold != 1.0:
            lost = 2.0 * (1.0 - cold)  # of the insulation on both sides, taken from the bare cable
            c = CableEnvelope(cold * c.width - lost * c.ins_width, cold * c.t_inner - lost * c.ins_thick, cold * c.t_outer - lost * c.ins_thick, c.ins_width, c.ins_thick)
            phi = _cold_start(r, cold, phi, alpha)
        turns = cos_theta_block(c, int(b["nco"]), cold * r, phi, alpha, group=no)
        if int(b["imag"]) == 1:
            turns = [t.mapped((1.0, 0.0, 0.0, -1.0, 1.0)) for t in turns]
        lay = group.get(no, dict(no=None, symm=0, typexy=0))
        symm, kind = int(lay["symm"]), int(lay["typexy"])
        if symm == 0 or kind == 0:
            maps = Images().maps
        elif kind == 1 and symm in (2, 4, 6, 8, 10, 12):
            maps = Images.sector(symm, mirror=1).maps
        else:
            raise RoxieNotSupported(f"block group {lay['no']} with symmetry {symm}, type {kind} (only multipoles 2 to 12, 'all' or 'none')")
        a = np.radians(b["turn"])  # a block is turned after the symmetry has copied it
        rot = (np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1.0)
        for k, m in enumerate(maps):
            moved = [t.mapped(m).mapped(rot).shifted(*shift.get(lay["no"], (0.0, 0.0))) for t in turns]
            (first if k == 0 else copies).extend(moved)
    return RoxieCoil(first + copies, len(first), {no: float(b["current"]) for no, b in blocks.items()}, {no: (int(b["n1"]), int(b["n2"])) for no, b in blocks.items()},
                     {no: cond[b["condname"]] for no, b in blocks.items()}, sorted(set(not_read)), bool(f.options.get("LSELF")), (f.comment or "").strip())  # fmt: skip
