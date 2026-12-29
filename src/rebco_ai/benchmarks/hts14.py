"""The 14 T HTS block-coil benchmark (HTS14): the cross-section of a two-aperture block-coil dipole wound from
soldered stacks of 15 REBCO tapes, in a nonlinear iron yoke, at 20 K. Benchmark definition by B. Auchmann
(2026), from a ROXIE design; published here with the author's agreement (DECISIONS D13). Reference values and
what they are worth: tests/reference/test_hts14.py.

Quarter model x >= 0, y >= 0. The apertures sit at y = +-185 mm and carry opposite fields, so the potential is
odd under both mirrors (``Images.quarter_odd()``). 76 turns in the quarter (four blocks of 8, 8, 11 and 11 turns
on each side of the aperture's mid-plane). Bare cable 1.35 x 12 mm: 15 tapes at a pitch of 90 um, the 12 mm tape
width along y; 1.15 mm between bare cable and cell boundary on every side (copper cladding and insulation, not
modelled). Harmonics at 17 mm about the aperture centre (0, 185 mm).

What the definition leaves open, and the choices made for the reference results:
  critical current   the Fleiter-Ballarino law with the benchmark's parameters, a fit at 20 K to RRI dataset
                     23536374 (``materials.critical_current.KcFleiter.hts14``), with an effective REBCO thickness
                     of 1.9 um, |B|_eff = sqrt(B^2 + 0.6^2) T and Jc <= Jc,ab at low field
  E-J law            power law, n = 30, Ec = 1e-4 V/m; isothermal
  cable circuit      "parallel": the tapes of a turn joined at their ends without resistance (a soldered stack),
                     turns in series. "ins": every tape carries 1/15 of the turn current
  not modelled       copper, solder, substrate (no eddy or coupling currents, no current sharing)
  nominal current    27485 A; ramp rate 20.6 A/s

``n_lines`` < 15 homogenises: each line stands for 15 / n_lines tapes (Kc times that), at the centres of
n_lines equal slabs of the bare cable.

Yoke: iron between the cut-out around the coils and the outer circle of radius 350 mm; the potential is zero on
both symmetry axes; boundary elements on the cut-out contour and the outer arc. B-H curve and two meshes are
shipped (``data/hts14``); ``yoke_mesh_gmsh`` regenerates a mesh if gmsh is installed.
"""

from importlib import resources

import numpy as np

from ..coils import CableEnvelope, CrossSection, Turn
from ..conductors.sheet import PowerLaw
from ..conductors.tape import Tape
from ..conductors.tape_cables import Stack
from ..em2d.iron import Iron, IronMesh
from ..materials.bh import BHCurve
from ..materials.critical_current import KcFleiter

mm = 1e-3
CABLE = dict(bare_w=1.35 * mm, bare_h=12.0 * mm, ins=1.15 * mm, n_tapes=15)
# (turns, x of the insulated block's left edge, y of its top edge above the aperture's mid-plane)
BLOCKS = [(8, 31.6 * mm, 14.6 * mm), (8, 31.6 * mm, 29.2 * mm), (11, 20.65 * mm, 44.1 * mm), (11, 20.65 * mm, 58.7 * mm)]
Y_AP = 185 * mm
I_NOM = 27485.0
RAMP_RATE = 20.6  # A/s
R_REF = 17 * mm
# the benchmark cycle, (t in s, I in A): ramp, 2 h flat top, down to 0.1 I_nom, 2 h, and once more
CYCLE = np.array([[0, 0], [1334, 27485], [8534, 27485], [9735, 2748.5], [16935, 2748.5], [18136, 27485], [25336, 27485],
                  [26537, 2748.5], [33737, 2748.5]], float)  # fmt: skip
# yoke key points (m), ROXIE's HTS14.iron: 2-3 the outer arc about 1; 5-6 and 7-8 rounded corners of radius 10 mm
YOKE = dict(R=0.35, cut_x=78.8 * mm, cut_top=263.8 * mm, cut_bottom=96.67 * mm, rounding=10 * mm)
_DATA = resources.files("rebco_ai.benchmarks") / "data" / "hts14"


def turns():
    """Centres of the 76 bare cables of the quarter model: dicts with block (1-8), xc, yc (m)."""
    out = []
    step = CABLE["bare_w"] + 2 * CABLE["ins"]
    for side in (+1, -1):
        for b, (nco, xl, yt) in enumerate(BLOCKS):
            for i in range(nco):
                xc = xl + i * step + CABLE["ins"] + CABLE["bare_w"] / 2
                yc = yt - CABLE["ins"] - CABLE["bare_h"] / 2
                out.append(dict(block=b + 1 + (0 if side > 0 else 4), xc=xc, yc=Y_AP + side * yc))
    return out


def bh_curve():
    """The benchmark's yoke: ROXIE's BHiron2 with the filling factor 0.985 already applied."""
    with resources.as_file(_DATA / "bh.txt") as f:
        return BHCurve.from_file(f, source="HTS14 benchmark definition: ROXIE table BHiron2 times the filling factor 0.985", name="HTS14 yoke")


def yoke_mesh(name="h4_16mm"):
    """A shipped quarter-yoke mesh: "h4_16mm" (4 mm at the cut-out, 16 mm outside: 1200 nodes) or "h2_8mm"
    (4424 nodes)."""
    with resources.as_file(_DATA / f"yoke_{name}.npz") as f:
        return IronMesh.load(f)


def yoke_mesh_gmsh(h_hole=4e-3, h_outer=16e-3):
    """Generate the quarter-yoke mesh with gmsh (the ``mesh`` extra)."""
    import gmsh

    R, cx, top, bot, rnd = YOKE["R"], YOKE["cut_x"], YOKE["cut_top"], YOKE["cut_bottom"], YOKE["rounding"]
    kp = {1: (0, 0), 2: (R, 0), 3: (0, R), 4: (0, top), 5: (cx - rnd, top), 6: (cx, top - rnd), 7: (cx, bot + rnd), 8: (cx - rnd, bot), 9: (0, bot)}
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("yoke")
        g = gmsh.model.geo
        q = {i: g.addPoint(kp[i][0], kp[i][1], 0, h_outer if i <= 3 else h_hole) for i in kp}
        c56 = g.addPoint(kp[5][0], kp[6][1], 0, h_hole)
        c78 = g.addPoint(kp[8][0], kp[7][1], 0, h_hole)
        l12, a23, l34 = g.addLine(q[1], q[2]), g.addCircleArc(q[2], q[1], q[3]), g.addLine(q[3], q[4])
        l45, a56, l67 = g.addLine(q[4], q[5]), g.addCircleArc(q[5], c56, q[6]), g.addLine(q[6], q[7])
        a78, l89, l91 = g.addCircleArc(q[7], c78, q[8]), g.addLine(q[8], q[9]), g.addLine(q[9], q[1])
        s = g.addPlaneSurface([g.addCurveLoop([l12, a23, l34, l45, a56, l67, a78, l89, l91])])
        g.synchronize()
        gmsh.model.addPhysicalGroup(2, [s], 1)
        gmsh.model.addPhysicalGroup(1, [a23, l45, a56, l67, a78, l89], 2)  # iron to air
        gmsh.model.addPhysicalGroup(1, [l12, l34, l91], 3)  # symmetry axes: A = 0
        gmsh.model.mesh.generate(2)
        return IronMesh.from_gmsh(1, [2], [3])
    finally:
        gmsh.finalize()


def build(n_lines=15, ne=40, grade=0.78, circuit="parallel", n=30.0, T=20.0, delta=1.9e-6, Beps=0.6, iron=True, yoke="h4_16mm",
          law=None, npts=128, field_ops=True, compress=None, verbose=False):  # fmt: skip
    """The model. n_lines: lines per cable (15 = every tape); ne, grade: elements across the 12 mm and their
    grading towards the edges; circuit: "parallel" or "ins"; yoke: a shipped mesh name or an ``IronMesh``;
    iron=False: no yoke; field_ops=False: no self-field operators (enough for the uniform-current field);
    compress: H-matrix options for ``Model2D`` (needed beyond roughly 10000 unknowns, e.g. dict(tol=1e-7))."""
    if CABLE["n_tapes"] % n_lines:
        raise ValueError("n_lines must divide 15")
    if circuit not in ("parallel", "ins"):
        raise ValueError("circuit must be 'parallel' or 'ins'")
    mult = CABLE["n_tapes"] // n_lines
    law = law if law is not None else PowerLaw(KcFleiter.hts14(T=T, delta=delta, Beps=Beps, layers=mult), n=n)
    fe = None
    if iron:
        fe = Iron(yoke_mesh(yoke) if isinstance(yoke, str) else yoke, bh_curve(), verbose=verbose)
    return cross_section(circuit).model(lines=n_lines, law=law, ne=ne, grade=grade, iron=fe, aperture=dict(x0=0.0, y0=Y_AP, R_ref=R_REF, npts=npts),
                                        verbose=verbose, field_ops=field_ops, compress=compress)  # fmt: skip


def cross_section(circuit="parallel", tape=None):
    """The coil as an object, ``coils.CrossSection`` (0.122.37): the 76 turns of the quarter, each a stack of 15
    tapes with their 12 mm upright, odd under both mirrors. circuit: "parallel" (the tapes of a turn joined at
    their ends) or "ins" (each tape its share). tape: the conductor of one tape; default the benchmark's law at
    20 K. Until 0.122.42 ``build`` placed every sheet itself; the lines of a turn are now counted from its other
    side, which changes results at round-off."""
    env = CableEnvelope(CABLE["bare_h"], CABLE["bare_w"], CABLE["bare_w"], CABLE["ins"], CABLE["ins"])
    placed = [Turn(env, t["xc"], t["yc"] - CABLE["bare_h"] / 2, np.pi / 2, 1, 1.0) for t in turns()]
    tape = tape if tape is not None else Tape(PowerLaw(KcFleiter.hts14(T=20.0), n=30.0), width=CABLE["bare_h"])
    stack = Stack(tape, CABLE["n_tapes"], CABLE["bare_w"] / CABLE["n_tapes"], parallel="all" if circuit == "parallel" else None)
    return CrossSection.symmetric(placed, {1: I_NOM}, {1: (CABLE["n_tapes"], 8)}, {1: stack}, (-1, -1))


def uniform_state(model, current):
    """x for a uniform current density in every bare cable: every sheet carries its share, uniform along it."""
    Ig = model.group_currents(np.array([current]))
    return model.Uinc @ (Ig[model.sheet_group] / model.group_size[model.sheet_group])


def multipoles(C):
    """(B1 in T, b_n and a_n in units of 1e-4 of B1, n = 1...) from ``Model2D.harmonics``. Signs follow the
    model's orientation: B1 comes out negative."""
    return C[0].real, 1e4 * C.real / C[0].real, 1e4 * C.imag / C[0].real


def geometric(model, current):
    """The field of uniform turn currents with the nonlinear yoke (no screening currents): what a
    magnetostatic design code computes. Returns x, the iron's state, B1, bn, an and the stored energy (J/m)."""
    x = uniform_state(model, current)
    st = model.iron_state(x) if model.iron is not None else None
    B1, bn, an = multipoles(model.harmonics(x, iron_state=st))
    return dict(x=x, iron=st, B1=B1, bn=bn, an=an, W=model.energy_total(x, st))


def first_ramp(n_lines=3, ne=20, t_plateau=600.0, dt_max=10.0, report=None, verbose=False, scheme="euler", dt_plateau=None, dt_corner=None,
               **over):  # fmt: skip
    """The first ramp to 27485 A at 20.6 A/s and ``t_plateau`` seconds of flat top, in steps of ``dt_max``:
    the development case of the benchmark (3 lines x 20 elements, 4560 unknowns: about 2.5 minutes).
    scheme: the time integration of ``Model2D.run`` ("euler", the scheme of the reference values, or "bdf2").
    dt_plateau: (first step of the run, growth); default steps of ``dt_max`` throughout. dt_corner: the first step
    of the flat top (it then grows by dt_plateau[1]); default: the flat top continues with the ramp's step.
    Returns the model, the two records, and for each B1, bn, an."""
    m = build(n_lines=n_lines, ne=ne, **over)
    t_ramp = float(round(I_NOM / RAMP_RATE))
    tr = np.array([[0.0, 0.0], [t_ramp, I_NOM], [t_ramp + t_plateau, I_NOM]])
    cur = lambda t: np.array([np.interp(t, tr[:, 0], tr[:, 1])])
    out = m.run(cur, tr[-1, 0], breakpoints=list(tr[:, 0]), record=list(tr[1:, 0]), dt_max=dt_max, dt_plateau=dt_plateau or (dt_max, 1.0),
                kappa_iters=3, verbose=verbose, report=report, scheme=scheme, dt_corner=dt_corner)  # fmt: skip
    return dict(model=m, records=out, multipoles=[multipoles(r["C"]) for r in out])
