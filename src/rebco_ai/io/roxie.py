"""The 2D coil of a ROXIE ``.data`` file with its cable data (``.cadata``), as turns, strands and critical surfaces.

What is read: cos-theta blocks (with imaging and turning), block groups with multipole symmetry ("all" or "none"), the
cable, strand, filament and insulation tables, Nb-Ti fits (type 1), the contraction DCONT and the shift SHIFT2. What would
change the coil and is not read raises ``RoxieNotSupported``; what is in the file but outside the coil (iron, persistent
currents, plots, optimisation) is named in ``Coil.not_read``.

Conventions of ROXIE that are kept, so that its numbers come out: line currents at the strand positions n1 x n2; the
superconductor's current density from the strands' cross-section without the cabling angle; Jc lowered by the cable's
degradation in per cent; margins per strand at the strand's field, on a load line that is straight through the origin; the
strand's self field as ``coils.Coil.margins`` describes. Two things ROXIE does on cool-down (DCONT) are kept although a
uniform contraction would not do them: the insulation keeps its warm thickness (the bare cable takes up the difference), and
the line a block starts on goes through the WARM radius at phi, which moves a block with alpha - phi = 5 degrees by 8 um.
"""

import numpy as np

from ..coils import cos_theta_block
from ..coils.coil import Coil, NotSupported
from ..coils.cross_section import CableEnvelope
from ..conductors.rutherford import Conductor
from ..kernels.log2d import Images
from ..materials.lts import NbTi
from ..materials.provenance import Source
from .roxie_iron import IronGeometry, read_bhdata, read_iron

__all__ = ["IronGeometry", "RoxieNotSupported", "read_bhdata", "read_cadata", "read_coil", "read_iron"]

RoxieNotSupported = NotSupported  # the name of 0.120.0, for what a ROXIE file asks and is not read

_OUTSIDE = dict(LBEMFEM="iron (BEM-FEM)", LIRON="iron yoke", LMIRIRON="mirror iron", LPERS="persistent currents", LEDDY="magnetisation and coupling currents",
                LIFF="interfilament currents", LICCA="interstrand currents", LICC="interstrand currents (network)", LQUENCH="quench",
                LALGO="optimisation")  # fmt: skip
_CHANGES = dict(LSOLE="solenoid", LEND="coil ends (3D)", LMORPH="mesh morphing of the coil")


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


def _quench_sources(path):
    """{conductor name: {(material, property): source}} from the QUENCH table of a .cadata file: the fits of copper
    (CuHeatCapa, CuThermCond, CuElecRes) and of the superconductor's heat capacity (SCHeatCapa) that the conductor's
    quench material set selects (``cryo.ROXIE_OPTIONS``). A conductor that names no set, or a file without the
    table, gets ROXIE's NIST copper (``cryo.COPPER_ROXIE``): a ROXIE input is computed with ROXIE's fits, which are
    not the package's defaults since 0.122.31. The insulation and filling options are not read: they choose the
    material, which the quench model takes from its own arguments."""
    from roxieapi.input.parser import read_bottom_header_table

    from ..materials import cryo

    cond = read_bottom_header_table(str(path), keyword="CONDUCTOR")
    col = [c for c in cond.columns if str(c).lower().startswith("quench")]
    try:
        sets = {str(r["Name"]): r for r in read_bottom_header_table(str(path), keyword="QUENCH").to_dict("records")}
    except (IndexError, KeyError, ValueError):
        sets = {}
    out = {}
    for r in cond.to_dict("records"):
        src, q = dict(cryo.COPPER_ROXIE), sets.get(str(r[col[0]])) if col else None
        if q is not None:
            for column in ("CuHeatCapa", "CuThermCond", "CuElecRes", "SCHeatCapa"):
                material, prop, source = cryo.ROXIE_OPTIONS[column][int(q[column])]
                src[material, prop] = source
        out[str(r["Name"])] = src
    return out


def read_cadata(path, names=None, jc_data="not stated", correction=None):
    """The conductors of a .cadata file, {name: Conductor}; names: only these (a fit that cannot be read raises).
    jc_data: "raw" or "self_field_corrected", how the data behind the fits were treated (the file does not say), and
    correction the rule, in the names of ``coils.Coil.margins``. Each conductor carries the material fits its quench
    material set selects (``Conductor.sources``; ROXIE's NIST copper where it names none)."""
    t = {k: _table(path, k) for k in ("CONDUCTOR", "CABLE", "STRAND", "FILAMENT", "INSUL", "REMFIT")}
    sources = _quench_sources(path)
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
            jc=_law(t["REMFIT"][fit], deg, path).treated(jc_data, correction) if fit in t["REMFIT"] else None, degradation=deg,
            sources=sources[name])  # fmt: skip
    return out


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
    return Coil(first + copies, len(first), {no: float(b["current"]) for no, b in blocks.items()}, {no: (int(b["n1"]), int(b["n2"])) for no, b in blocks.items()},
                     {no: cond[b["condname"]] for no, b in blocks.items()}, not_read=sorted(set(not_read)), lself=bool(f.options.get("LSELF")), iron_options=iron, title=(f.comment or "").strip(),
                     quench={k: rows(k) for k in ("QUENCHG", "QUENCHEN", "QUENCHTM", "QUENCHP", "QUENCHS") if rows(k)},
                     winding=dict(layers=[list(lay["blocks"]) for lay in rows("LAYER")] if f.options.get("LAYER") else [], reversed=[no for no, b in blocks.items() if int(b["nco"]) < 0], copies=ncopy, rrr=rrr))  # fmt: skip
