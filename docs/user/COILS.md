# Coils: where the turns put the conductor, and how the turns are joined

One object per coil (`rebco_ai.coils`, since 0.122.36), as there is one per conductor (`CONDUCTORS.md`). A coil
holds its turns, a conductor and the contact from turn to turn, and builds the model; a study no longer places
sheets, writes groups or picks the triangles of a terminal by hand. Every example on this page runs as written
(`tests/unit/test_docs_examples.py`). The index of the pages is `USAGE.md`.

| Coil | Class | Its model |
|---|---|---|
| in the plane of a long magnet, or in r-z | `coils.CrossSection` | `Model2D` for tapes; the strand model for round strands |
| the same, read from a ROXIE input | `coils.Coil` (a `CrossSection` with the input's record) | as above; `SOURCES_AND_IRON.md` |
| in 3D, on a path | `coils.Winding` with `coils.Pancake`, `coils.Racetrack`, and `Straight`, `Spline`, `Route`, `BezierStrip`, `Joined`, `cloverleaf`, `CCT`, `CylinderCurve`, `uni_layer`, `FlaredRacetrack`, `CantedCosTheta` | `Model3D` |
| several coils in the plane, their yoke and their circuit | `coils.Magnet` | the same models, a circuit per supply |

What a coil is asked:

| Asked | Method | Answer |
|---|---|---|
| the model with unknown currents | `model(**kw)` | the conductor decides what that is; keywords go to the model |
| how the turns are joined | `network(...)` | the ladder of turn-to-turn contacts (2D); contacts and electrodes (3D) |
| the coil in another dimension | `Winding.cross_section()` | the `CrossSection` its paths define |
| its heat model | `heat(model, T0, between=)` | `quench.sheets2d.Conduction` (2D), `quench.sheets3d.Conduction` (3D), coupled to the field model |
| what it is | `info()` (3D), the dataclass's fields (2D) | for the run report |

## A coil of tapes in the plane

Turns (`coils.Turn`: an outline placed with an angle), a conductor per block, and the symmetry. `CrossSection.symmetric`
takes the turns of the part with x > 0 and y > 0 and writes out their copies.

```python
import numpy as np
from rebco_ai.coils import CableEnvelope, CrossSection, Turn
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.materials.critical_current import KcConst

tape = Tape(PowerLaw(KcConst(3.0e4), n=30.0), width=4e-3)
stack = Stack(tape, 5, 76e-6)                          # five tapes 76 um apart, each with its share of the current
outline = CableEnvelope(4e-3, 5 * 76e-6, 5 * 76e-6)    # 4 mm along the tapes, 0.38 mm across the stack
turns = [Turn(outline, 10e-3 + k * 1e-3, 1e-3, np.pi / 2) for k in range(3)]   # upright, side by side
dipole = CrossSection.symmetric(turns, {0: 200.0}, {0: (5, 1)}, {0: stack}, symmetry=(-1, 1))
model = dipole.model(ne=10)                            # 15 lines of sheet; the other three quarters are images
ramp = model.run(lambda t: np.array([2.0 * t]), 50.0, dt_max=10.0, record=[50.0])
```

- **The current** of `run` is the coil's, in amperes: one circuit. A block whose `current` is half the largest
  carries half.
- **The tapes of a turn** each carry their share, or share the turn's current as the field decides with
  `Stack(..., parallel="all")`. A contact resistance between the tapes of one turn is refused: per unit length it
  has no equation, and only these two limits exist.
- **Symmetry** is the parity of the potential about x = 0 and y = 0: -1 odd (the current reverses), +1 even, 0 no
  symmetry line. A yoke is `model(iron=Iron(mesh, laws))`, reduced by the same symmetry.
- Fewer lines than tapes: `model(lines=1, law=...)` with the law of the lumped line (a Kc fit has `layers=`).

## A no-insulation coil in r-z

With `contact=` (ohm m^2 from one turn to the next) every turn is a circuit of its own, and `network()` is the
ladder that closes them. In `metric="axi"` a turn's x is z and its y is r, and its length is 2 pi r.

```python
radii = 20e-3 + 0.15e-3 * np.arange(6)
flat = CableEnvelope(4e-3, 0.1e-3, 0.1e-3)
pancake = CrossSection.symmetric([Turn(flat, 0.2e-3, r, 0.0) for r in radii], {0: 1.0}, {0: (1, 1)}, {0: tape},
                                 symmetry=(1, 0), metric="axi", contact=1e-8)   # the second pancake: the mirror image in z
ni = pancake.model(ne=12)
ladder = pancake.network(ni, I_T=lambda t: 50.0 * min(t, 1.0), mult=2)   # two pancakes in series
charge = ni.run_circuit(ladder, 2.0, dt0=0.1, record=[2.0], scheme="euler")
```

- `charge[-1]["I"]` is the current of every turn: they lag the terminal current and are not alike.
- **`mult`** is the number of identical copies in series that the modelled turns stand for. It is given, not
  derived: the mirror image of a pancake is a copy, the return leg of a turn in the plane is not.
- **In the plane the turn's length has to be given**, `turn_length=` (a number, one per turn, or a callable of
  the turn): a cross-section does not know how its ends are wound.
- A contact that follows the temperature: `contact=lambda T: rho_metal(T) * d`, with `network(..., T0=)`.

## The heat model of a coil in 2D

`heat()` gives the conductor's temperature coupled to the coil's own model (`QUENCH.md`): every line of sheet a line
of the heat model, the turns exchanging heat through what lies between them.

```python
from rebco_ai.materials import thermal

layup = thermal.Layup([(20e-6, thermal.Copper(50.0)), (50e-6, thermal.Hastelloy())])
wrapped = CableEnvelope(4e-3, 0.1e-3, 0.1e-3, 0.0, 25e-6)       # 25 um of insulation on each broad face
warm = CrossSection.symmetric([Turn(wrapped, 0.2e-3, r, 0.0) for r in radii], {0: 1.0}, {0: (1, 1)},
                              {0: Tape(tape.law, layup, width=4e-3)}, symmetry=(1, 0), metric="axi", contact=1e-8)
hot = warm.model(ne=12)
quench = warm.heat(hot, 20.0, between=thermal.Kapton())        # 50 um of Kapton from turn to turn
supply = warm.network(hot, I_T=lambda t: 50.0 * min(t, 1.0), mult=2)
heated = hot.run_circuit(supply, 2.0, dt0=0.1, record=[2.0], scheme="euler", thermal=quench)
```

- **The conductor brings its heat**: `Tape(law, layup)`. Without a layup give `shells={block: (thermal law,
  thickness of one tape)}`. A line that stands for several tapes has their thickness.
- **`between`** is what lies between two turns across their broad faces: a thermal law (the layer is then as thick
  as the two turns' insulation, `CableEnvelope(..., ins_thick)`), `(thickness, law)`, or a dict for
  `thermal.Interface` (`h=`, `n_layer=`). Without it the turns exchange no heat.
- **`inside`** is the same between the lines of one turn, a stack of tapes; it has no default thickness.
- **`edges`** is what lies between two turns that meet at their narrow edges, a turn and the one beside it in the
  next layer: a thermal law (as thick as the two turns' edge insulation, `CableEnvelope(..., ins_width)`),
  `(thickness, law)`, or `dict(h=, gap=)`. A line of sheet ends in one node at the edge, so this is lumped:
  between the ends of the lines that meet, over the bare thickness they share. A law is one element of the layer
  through its thickness: its conductance, and its heat capacity, half at each end (since 0.122.47; in 0.122.46 the
  conductance alone). `dict(h=, gap=)` is a conductance and no capacity.
- **Which turns are neighbours** is found from the geometry: `facing_turns(model)` lists those across broad faces,
  `edge_turns(model, gap)` those edge to edge.
- `heated[-1]["T"]` is the temperature per element; the heat of the turn-to-turn contacts is part of the source.
- Cooling and other bodies: `robin=`, `links=`, `interfaces=`, `extra_nodes=`, `extra_blocks=`, each a list on the
  heat model's nodes or a function `(p, blocks)` that returns one. A magnet of several coils: `Magnet.heat`.

## A winding in 3D

A path, the conductor wound along it, the contact from turn to turn and the terminals.

```python
from rebco_ai.coils import Pancake, Racetrack, Winding

halves = [Pancake(20e-3, 0.15e-3, 4), Pancake(20e-3, 0.15e-3, 4, z0=5e-3, ccw=False)]   # a double pancake
double = Winding(halves, tape, contact=1e-8, n_along=16, n_across=2,
                 terminals=[dict(name="in", end="outer", paths=[0], rho=1e-8), dict(name="mid", end="inner", rho=1e-8),
                            dict(name="out", end="outer", paths=[1], rho=1e-8, ground=True)])
model3d = double.model()                               # Model3D: the sheets, their contact with themselves, the electrodes
track = Winding(Racetrack(20e-3, 60e-3, 0.15e-3, 3), tape, n_along=(6, 4), n_across=2)   # insulated, no terminals
```

- The sheet's height is the tape's width (`Tape(law, width=)`), or `height=`.
- `double.s_tri` is the turn coordinate of every triangle (0 at the inner end), `double.path_of_tri` its path.
- A terminal is the innermost or outermost turn of the paths named, under one electrode with its contact layer.
- Large windings need `model(compress={})` (`LARGE_MODELS.md`).
- **A cable of several tapes**: `Winding(path, Stack(tape, N, d, contact=), contact=...)` with a
  `conductors.tape_cables.Stack` that has no period. Every tape is a sheet of its own, d apart and centred on the
  path's line, and all of them lie under the terminals. The stack's `contact` is between its tapes within a turn,
  the winding's between the outermost tape of a turn and the innermost of the next (pitch - (N - 1) d apart).
  `tape_of_tri` and `regions_of_path` say which sheet is which; `heat(..., inside=)` puts a layer between the
  tapes, `between=` between the turns. Cables whose tapes change places (Roebel, T2, helical) are laid along an
  open path only ("Further paths" below) and refused on a pancake or a racetrack.
- `coils.Winding` is not `circuits.Winding`, which is a branch of a circuit network.

For a quench, `heat()` is the heat model of the winding and its coupling to the field model: every path a shell of
its conductor's layup, and the layer between two wraps on the faces of the turn-to-turn contact.

```python
from rebco_ai.materials import thermal

layup = thermal.Layup([(10e-6, thermal.Copper(50.0)), (90e-6, thermal.Hastelloy())])
warm = Winding(Pancake(20e-3, 0.11e-3, 3), Tape(tape.law, layup=layup, width=4e-3), contact=1e-8, n_along=12, n_across=2,
               terminals=[dict(name="in", end="outer", rho=1e-8), dict(name="out", end="inner", rho=1e-8, ground=True)])
field = warm.model()
heat = warm.heat(field, T0=20.0, between=(10e-6, thermal.SS316()))   # 10 um of steel between the wraps
```

- `between=None`: the turns exchange no heat. A winding without `contact` has no faces to put the layer on (refused).
- Terminals and other bodies that only conduct heat go in as keywords of `quench.sheets3d.Conduction.on_model`
  (`benchmarks/pancake3d.py` adds its three copper tubes this way).

### A tape as a developable strip: Bezier base curves and the cloverleaf turn

A tape cannot be bent in its own plane. `coils.strip` lays it as the developable strip of a base curve (the
thin-strip or constant-perimeter model): the generators along the curve's Darboux vector, so the tape is bent the
easy way and twisted and nothing else. `coils.joined` puts pieces together. Both follow Project-Rat (MIT).

```python
from rebco_ai.coils import BezierStrip, Joined, Reversed, bezier_between, cloverleaf

ends = [dict(name="in", end="start", rho=1e-8), dict(name="out", end="end", rho=1e-8, ground=True)]

uv = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 1], [5, 2], [6, 4], [6, 10]]) * [12e-3, 5e-3]
points = bezier_between(((0.0, 0.0, 0.0), (0, 1, 0), (1, 0, 0)),            # leaves along y, its normal along x
                        ((-0.05, 0.0, 0.02), (-1, 0, 0), (0, 1, 0)), uv, uv)  # arrives along -x, 20 mm higher
ear = BezierStrip(points, across=(0, 0, 1), terminal=10e-3)                  # one Bezier curve of 16 control points
bent = ear.bending()                                                         # "hard" is zero to the differences' order
windable = ear.regression(12e-3).max() < 1.0                                 # do the generators cross inside a 12 mm tape?
on_ear = Winding(ear, tape, n_along=170, n_across=2, terminals=ends)

turn = cloverleaf(straight=0.164, bridge=0.06, height=0.02, pack=5e-3, terminal=20e-3)  # one closed turn, cut at its start
gap, kink = turn.closure                                                     # m and rad between its end and its start
clover = Winding(turn, tape, n_along=608, n_across=2, terminals=ends)
joined = Joined([("straight", 0.03), ear, ("easy", 0.02, 0.5), Reversed(ear)], start=(0, 0, 0), direction=(1, 0, 0), across=(0, 0, 1))
```

- **`strip_frame(V, A, J)`**: tangent, width direction, the generators' skew, curvature and torsion from the first
  three derivatives of any base curve. On a helix the generators are the cylinder's axis (to 2e-16).
- **`BezierStrip(points, across=, twist=)`**: the path. Its mesh lines across the tape are the generators, so the
  sheet is the developable surface: both edges of a 12 mm tape on the 0.17 m curve above are as long as the base
  line to 2.5e-7 m, and a 4 mm tape on it has the straight strip's resistance to -1.6e-4. `across` only chooses the
  sign of the width direction; the curve decides the rest. `twist=(angle, d angle)` turns the tape about the curve
  and costs curvature x sin(angle) of hard-way bending.
- **`bezier_between(start, end, uv_start, uv_end)`**: the control points between two given ends. Three points of an
  end on its line make the curvature vanish there, six in its plane the torsion and the skew, so the strip leaves a
  straight flat cable without a kink.
- **`regression(width)`** has to stay below 1: above it the generators cross inside the tape and it cannot be wound.
- **`Joined(pieces, start, direction, across)`** moves each piece rigidly onto the end of the one before;
  **`Reversed(path, mirror=)`** runs a path backwards, mirrored in a plane if asked.
- **`cloverleaf(straight, bridge, height, pack, strength)`**: one turn with its ends lifted over the aperture,
  Project-Rat's sequence of pieces and control points. With Rat's default dimensions it closes to 8e-19 m, has
  2e-4 1/m of hard-way curvature beside 41 1/m the easy way, and a tape on it has the flat strip's resistance to
  -2.2e-5.
- **Not built:** Rat's bent long sides, angled bridge and planar-winding option; a coil of several turns in series
  (the turn is one closed loop, cut where it starts; a `Stack` puts tapes side by side on it, which the thin-strip
  model says costs hard-way bending in all but the middle one); the Bezier end of a cos-theta coil; the strip's
  strain and bending energy as numbers.

### Canted windings in general, and coils drawn on a cylinder

```python
from rebco_ai.coils import CCT, CylinderCurve, elliptic_transfer, perpendicular_radius, u_turn, uni_layer, uni_layer_angles

layer_ends = [dict(name="in", end="inner", rho=1e-8), dict(name="out", end="outer", rho=1e-8, ground=True)]
dipole = CCT(27e-3, 11e-3, 20, tilt=np.radians(20.0), relief=True)              # a cable, turned off the radius at the apex
combined = CCT(30e-3, lambda phi: 6e-3 * (1 + 0.02 * phi), 10, tilt=np.radians(30.0), order=2,
               normal={3: 0.2e-3}, skew={1: lambda phi: 1e-5 * phi})             # a quadrupole with a sextupole and a growing skew dipole
oval = CCT((25e-3, 10e-3), 2e-3, 100, tilt=np.radians(30.0), order=3)           # an elliptic bore with a CIRCULAR sextupole in it
b3_per_amp = elliptic_transfer(3, (25e-3, 10e-3), 2e-3, np.radians(30.0))      # T/m^2 per A, far from the ends
cost = dipole.bending()                                                        # what the lay costs: "hard", "easy", "twist"
former = perpendicular_radius(order=2, radius=0.1, tilt=np.radians(70.0))       # the radius round the turn for a TAPE quadrupole
ribbon = CCT(former, 14e-3, 1.5, tilt=np.radians(70.0), order=2, lay="strip", terminal=0.125)
fits = ribbon.regression(2e-3).max() < 1.0                                     # can a 2 mm tape be wound on it?
tape_cct = Winding(ribbon, tape, height=2e-3, n_along=360, n_across=2, terminals=layer_ends)

bezier_end = CylinderCurve(25e-3, u_turn(25e-3 * np.radians(40.0), 30e-3))      # a Bezier coil end on a 25 mm mandrel
seven = np.radians([156.0, 30.0, -192.0, -360.0, -528.0, -750.0, -876.0])       # the lines in the order they are passed
single = uni_layer(25e-3, seven, 1.0, lambda width: 0.01 + 0.35 * width)        # one layer, one pass, no layer jump
pure, made = uni_layer_angles(order=1, spacings=17.5, null=14)                  # 35 lines for a dipole, harmonics 2 to 14 removed
mixed, ratio = uni_layer_angles(order=[1, 2], spacings=[17.5, 2.625], null=10)  # a dipole with 0.3 of a quadrupole at the lines' radius
units = np.abs(made["harmonics"]) * (2 / 3) ** (made["orders"] - 1) * 1e4       # at 2/3 of the lines' radius
dipole_layer = uni_layer(25e-3, pure, 1.0, lambda width: 0.01 + 0.35 * width, lay="edge")
serpentine = uni_layer(25e-3, seven, 1.0, lambda width: 0.5 * width, head="round", lay="edge")
```

- **`CCT(radius, pitch, turns, tilt=, order=, normal=, skew=, lay=, relief=, twist=)`**: one canted layer with the
  base line x + i y = rho exp(i theta), z = sum a_n sin(n theta) + sum c_n cos(n theta) + the integral of the pitch.
  `normal` and `skew` are amplitudes in metres per order; `tilt` and `order` are the shorthand for one normal
  multipole. Radius, pitch, tilt and amplitudes are numbers or functions of the winding angle, so the geometry can
  change along the magnet (end corrections, a taper) or round the turn.
- **Multipoles in tesla: `cct_amplitudes(radius, pitch, reference_radius, normal=, skew=, current= or tilt=)`**
  gives those amplitudes from the fields {order: tesla} at a reference radius, B_y + i B_x =
  sum (B_n + i A_n) ((x + i y) / reference radius)^(n - 1). With the current, the amplitudes that make them; with
  a tilt, the strongest multipole at the line's radius gets radius / (n tan(tilt)), the others theirs in
  proportion, and the current needed comes back. `CCT(radius, pitch, turns, normal=d["normal"], skew=d["skew"])`
  is then the layer. A positive current makes a negative normal field (ccw, theta0 = 0). Checked against the
  field of the wound line: 2 T, -0.5 T, 0.02 T normal and 0.1 T, 0.3 T skew at 20 mm from 320 turns to 2.3e-3 T
  (the dipoles; the ends, cut along the cant, fall with the square of the length) and 1.1e-4 T (the others).
- **An elliptic bore** (Brouwer, PRAB 27, 022402): `radius=(A, B)`, the half axes. A cos(n theta) winding on an
  ellipse makes an elliptic harmonic, not the circular one a beam asks for; from order 3 on the circular harmonic
  needs the order n - 2 with it. `tilt` and `order` (1 to 4) give that modulation (`elliptic_amplitudes`), and
  `elliptic_transfer` the harmonic per ampere, -2^(n-1) mu0 B / (pitch tan(tilt) (A + B)^n). The field of a
  25 x 10 mm layer of 300 turns is that harmonic to 2e-3 (dipole) and 9e-3 (octupole) in the middle. Orders above
  4 and mixtures need the paper's matrices and are not built; add the dicts of `elliptic_amplitudes` by hand.
- **How the conductor lies.** `lay="edge"`: the width along the radius, a cable in a groove; it is bent in its
  plane by the cylinder's curvature along the turn, most at the apex. `"flat"`: a tape on the former. `"strip"`:
  the developable strip of the base line, no bending in the plane at all. `relief=True` turns the radial width
  towards the strip's by sin^2(order theta) of the angle between them: nothing left at the apex, the radial cable
  on the midplane. On a dipole layer at 20 degrees: 37 1/m radial, 14.7 with relief (root mean square 16.2 to 6.6).
  The relief's shape is this package's choice, any function of the winding angle can be given instead.
- **`perpendicular_radius(order, radius, tilt)`** for tapes with order >= 2: on a round former the strip lies
  nearly flat where the turns cross the midplanes (88.8 degrees from the radius), which wastes the pitch. On the
  cone fitted between two crossings it stands up (0.25 degrees). **Check `regression(width)`**: there the
  generators come close, and a 2 mm tape cannot be wound on a 20 mm quadrupole at 60 degrees (1.5), while on
  100 mm at 70 degrees it can (0.57) and a 4 mm tape cannot (1.15).
- **`CylinderCurve(radius, points, lay=)`**: a Bezier spline drawn in the developed cylinder (u along the
  circumference, z along the axis) and wrapped onto it. It lies on the mandrel exactly and is as long as drawn;
  as a strip it stands along the radius where it is drawn straight along z. **`u_turn(width, height, head=)`**
  gives the control points of a coil end between two axial lines: the Bezier alternative to ROXIE's cos-theta end,
  without ROXIE's twist law.
- **Off the cylinder:** control points (u, z, lift) put the line `lift` metres off the mandrel at the same azimuth.
  The lift has to begin four control points later than the bend (`bezier_elevate(points, times)` gives the same
  curve with more points), or the conductor does not leave the straight part along the radius. What it buys is
  measured, not assumed: on the example end and for the developable strip, 0.48 mm of lift lowers the largest
  twist from 25.8 to 14.3 rad/m, but it is INWARDS, the bending does not change and the regression gets worse.
- **`optimise_end(curve, hard=1.0, twist=0.0, easy=0.0, max_lift=0.25e-3, shape=True, lean=None)`**: the end of least
  strain for a conductor. It makes hard x (hard-way curvature squared) + twist x (twist squared) + easy x
  (easy-way curvature squared), integrated along the line, as small as the lift (0 to `max_lift`, outwards) and
  the head's control points (inside the room of the end as given) allow. **The weights stand for the cable's
  rigidities and are yours to set**: one Rutherford cable does not take twist, another no hard-way bend, a third
  comes apart in a sharp easy-way bend; a winding test says which. The default (since 0.122.61) is no hard-way
  bend, twist and easy way free: what every tape and most Rutherford cables take. A tape is `lay="strip"`: no
  hard-way bending whatever the curve, so with the default weights it comes back as given; give `twist` or
  `easy` a weight for it. On the example end (40 degrees on a 25 mm mandrel), a cable on edge, default weights:
  the hard-way integral from 9.5 to 0.46 (95 %) with 0.06 mm of lift, 0.59 without; the easy-way integral,
  which has no weight, rises from 420 to 1500. With 0.7 on the hard way and 0.3 on the twist (the default of
  0.122.60): 72 % of the weighted strain removed, hard way 9.5 to 0.43, easy way to 1112 (3165 without the
  lift), and with `easy=0.005` on top the gain is 18 %. A tape with 0.7 and 0.3: its twist integral from 14.9
  to 9.1. It is a local search from the curve given (20 s for the default, 1.3 s with `elevate=2,
  n_along=200`); `strain_measure(curve)` gives the three integrals of any curve.
- **A cable that leans in the end**, as in ROXIE's: `CylinderCurve(..., lay="edge", lean=)` turns the conductor
  about its line by an angle, positive right-handed about the direction: a number, Bernstein coefficients over
  the length, or two lists, one for each semi-arc, meeting at the apex (`curve.apex`, where the drawn curve is
  highest in z). **`optimise_end(curve, lean=(start, apex, end))`** holds the three angles, with no twist at
  the three places, and frees the lean between them (`lean_free` coefficients a semi-arc). This is the
  cross-over between two blocks of different inclination: with the lean at the apex held, and
  `shape=False, max_lift=0`, the semi-arc from the source block and the one from the target block are
  independent, each with its own least strain. The lean without hard-way bend is atan(hard / easy) of
  `bending()` of the cable without lean: 8.6 degrees at the apex of the example end. Held there, 0 at the source
  and 4 degrees at the target block: hard-way integral 9.5 to 0.002 in 2.6 s, the shape untouched. **An apex
  lean far from that one leaves hard-way bend at the apex** (20 degrees: 14.9 before, 9.0 after), and with no
  weight on the twist the search then turns the cable as fast as its coefficients allow (twist integral 24 to
  72): give the twist a weight there, or let the shape go too (`shape=True`: with 30 degrees at the apex the
  hard-way integral goes to 0.006, the twist integral to 108).
- **`uni_layer(radius, angles, length, height, head=)`**: the axial lines in the order the conductor passes them,
  joined alternately at the two ends; the conductor goes once round the bore per turn (Rudeiros Fernandez and
  Ferracin). `clearance` is the smallest distance between two different pieces' lines; ends inside one another
  need heights that grow with their width. `head="round"` is the serpentine coil.
- **`uni_layer_angles(order, spacings, cut=, null=)`**: the azimuths for a pure multipole, without a search. The
  lines where a canted winding's turns cross one plane are a uni-layer's cross-section in the conductor's own order,
  each with the same current; frozen in that plane they are good to tens of units (66, 19, 65 units of b2, b3, b4
  for 35 lines, where the canted winding averages them out along z). `null=14` removes every harmonic up to that
  order by Newton steps that move no line by more than 6 degrees. A 1 m layer wound on them has a field 8 mm off
  the axis equal to the central one to 1.4e-5. `gap` in the result is the smallest distance between two lines:
  check that the conductor fits. A combined-function layer: `order` and `spacings` as lists, the canted line then
  the sum of the modulations. The harmonic m is to the main one, at the lines' radius, as m spacings_m is to
  order spacings (a dipole of 17.5 with a quadrupole of 2.625: 0.3; the plane's 37 crossings alone give 0.3009,
  the Newton steps the ratio itself and no other harmonic to the order asked). A negative spacing turns the sign.
  Normal harmonics only.
- **Not built:** skew parts in a combined-function layer,
  the paper's separate transition section, several layers in one
  call; the optimum relief of the MT-25 design; a curved axis, an elliptic bore as a named option (a radius that
  depends on the azimuth can be given as a function); the base line of a Bezier end in space with lift-off.

### The end of a cos-theta coil (ROXIE's)

`coils.cos_theta` is ROXIE's differential-geometry coil end, the routine `coil_` of ROXIE written again and held to
ROXIE's own output (corners within 1.8e-9 mm on four blocks). One block at a time:

```python
import numpy as np
from rebco_ai.coils import CableEnvelope, CosThetaTurn, Winding, cos_theta_block, cos_theta_block_end

cable = CableEnvelope(15.1e-3, 1.736e-3, 2.064e-3, ins_width=0.15e-3, ins_thick=0.12e-3)
block = cos_theta_block(cable, 6, 0.028, np.radians(23.0), np.radians(27.0))      # the 2D block, on a 28 mm mandrel
end = cos_theta_block_end(block, 0.028, beta=np.radians(80.0), b=0.06, order=2.0, n=16)
end.corners        # (cables, stations, 4, 3) m: the bare cable's corners; cable 0 is the block's LAST turn (at the pole)
end.alarm, end.cut # ROXIE's edge-of-regression alarm, and where it cuts the cable's width
end.torsion, end.normal, end.geodesic   # 1/m: twist, easy-way and hard-way bending of every cable at every station
points = end.roxie_points(straight=0.2)                 # what ROXIE hands on: z = 0, the start of the end, the end
turn = CosThetaTurn(end, cable=2, straight=0.2)         # one closed turn as a path of a Winding
```

- **The parameters are ROXIE's**: the mandrel radius, the block's 2D angles (taken from the block by
  `cos_theta_block_end`; `cos_theta_end` takes phi and alpha of the turn at the pole itself), the cable's inclination
  `beta` at the pole, the base line's reach `b` along z and its `order` (2: an ellipse), four twist `knots`, the end
  spacer `wedge`, and `poles` (2: a quadrupole's end, which closes at 45 degrees).
- **The straight part is the 2D cross-section**, corner for corner (tested). ROXIE's end construction alone is not,
  for a keystoned cable (10 um per turn), and ROXIE replaces the end's first section by the 2D corners; so does
  `cos_theta_block_end`. With `cos_theta_end` pass `section=` for the same, or accept the construction's own.
- `CosThetaTurn` is the cable's middle line through ROXIE's stations with the vector across the cable's width, one
  closed turn with two equal ends; a sheet of the cable's width on it is the cable's mid-plane. The turn is cut
  where it starts (the middle of the straight part) and nothing joins it to the next turn.
- Not built: the connection side, ROXIE's other end types, reading the parameters from a ROXIE input, the turn-to-turn
  joint, a run with current (KNOWN_ISSUES 0.122.56).

### Further paths: a straight cable, a spline, bends and twists, flared ends, a canted winding

Five more paths (`coils.paths`). `Route`'s bends and twist are the motions of ROXIE's block types of those names
with a circular bend. **The definitions of the other four are not taken from ROXIE**: where ROXIE has one of its own
(racetrack and flared ends, the cable's orientation along a path in space) the choices below are this package's
and wait for the owner's confirmation.

```python
from rebco_ai.coils import CantedCosTheta, FlaredRacetrack, Magnet, Route, Spline, Straight

ends = [dict(name="in", end="start", rho=1e-8), dict(name="out", end="end", rho=1e-8, ground=True)]
lead = Winding(Straight((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), across=(0.0, 0.0, 1.0), terminal=10e-3), tape,
               n_along=40, n_across=2, terminals=ends)                     # 10 mm under an electrode at each end
bend = Spline([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.1, 0.05, 0.0], [0.1, 0.1, 0.03]], across=(0.0, 0.0, 1.0))
hop = Winding(bend, tape, n_along=40, n_across=2, terminals=ends)          # one cubic Bezier curve
strain = bend.bending()                                                    # easy and hard-way curvature, twist
jump = Route((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0),             # from a point, along z, the width along x
             [("straight", 20e-3), ("hard", 50e-3, 0.2), ("hard", 50e-3, -0.2), ("straight", 20e-3)])  # a layer jump
link = Route(jump.end, jump.end_direction, jump.end_across,                 # goes on where the jump ends
             [("easy", 30e-3, np.pi / 2), ("twist", 40e-3, np.pi / 2), ("straight", 20e-3)], terminal=5e-3)
linked = Winding(link, tape, n_along=40, n_across=2, terminals=ends)
flared = Winding(FlaredRacetrack(20e-3, 60e-3, 0.15e-3, 3, flare=0.3, r_flare=0.5, ramp=5e-3), tape, contact=1e-8,
                 n_along=(6, 12), n_across=2)
layers = [Winding(CantedCosTheta(radius, 6e-3, 4, tilt, ccw=ccw, terminal=0.25), tape, n_along=24, n_across=2,
                  terminals=[dict(name="in", end="inner", rho=1e-8), dict(name="out", end="outer", rho=1e-8, ground=True)])
          for radius, tilt, ccw in ((30e-3, np.radians(30.0), True), (36e-3, -np.radians(30.0), False))]
canted = Magnet(dict(inner=layers[0], outer=layers[1]))                    # a pair of layers in series

one = Winding(Straight((0.0, 0.0, 0.0), (0.04, 0.0, 0.0), terminal=5e-3), tape, n_along=40, n_across=2, terminals=ends[:1])
other = Winding(Straight((0.02, 1e-4, 0.0), (0.06, 1e-4, 0.0), terminal=5e-3), tape, n_along=40, n_across=2, terminals=ends[1:])
spliced = Magnet(dict(one=one, other=other), joints=[dict(between=("one", "other"), rho=4e-10, gap=1e-4)])  # soldered where they overlap
lap_area = spliced.joints[0]["area"]                                       # m^2: 20 mm times the tape's width

from rebco_ai.conductors.tape_cables import Roebel

strands = Roebel(Tape(tape.law, width=2e-3), N=3, ns_per_move=8, nu=2)     # one transposition length, straight
transposed = Winding(Straight((0.0, 0.0, 0.0), (2 * strands.period, 0.0, 0.0), terminal=5e-3), strands, terminals=ends)
```

- **These paths are the middle of the tape**: the sheet is the path's line and half the width to each side along
  the path's `across` direction (a `Pancake`'s `z0` is the tape's lower edge).
- **`Straight(start, end, across=, terminal=)`**, **`Spline(points, across=, terminal=)`**: open paths, passed
  once. Their turn coordinate `s_tri` is the share of the length, "start" (or "inner") and "end" (or "outer") name
  the terminals, and `terminal` is the length under each (default a tenth of the path). A turn-to-turn `contact` is
  refused; a `Stack` of tapes is taken.
- **`Route(start, direction, across, sections, terminal=)`**: an open path of pieces, each starting where and as
  the one before ends. `("straight", length)`; `("hard", radius, angle)`, a circular bend in the plane of the wide
  face (the hard way: what a Rutherford cable's layer jump is made of), positive towards the width; `("easy",
  radius, angle)`, a circular bend about the width, positive towards the sheet's normal `across x direction`;
  `("twist", length, angle)`, straight on while the section turns about the line, positive right-handed about the
  direction. Metres and radians. `end`, `end_direction` and `end_across` say where and how it ends, so that the next
  path can go on from there. Each is the rigid motion of ROXIE's block of that name with a circular bend (tested
  against those closed forms to 3e-17 m); ROXIE's elliptic bend and its twist about a corner of the block are not
  built. A tape strip with a quarter bend or twist in it has the closed-form resistance of that piece to 4e-4 with
  1 mm elements (`test_coils_route.py`). `bending()` reports the three curvatures with these signs.
- **A cable whose tapes change places** (`Roebel`, `T2`, `Helical` of `conductors.tape_cables`, each with its mesh of
  one period) is laid along a `Straight`, a `Spline`, a `Route`, a `BezierStrip` or a `Joined` path as it is (`coils.cable_path`, tested in
  `test_coils_cable_path.py`): the cable's z along the path, its width direction along the path's `across`, its
  stacking direction along tangent x across, the middle of its cross-section on the path's line; the periods one
  after the other, the seam between them gone, the strands open at the path's two ends, where the terminals hold
  all of them. **The path has to be a whole number of the cable's periods long** (to 1e-6; refused otherwise with
  the lengths that fit): the cable is not stretched and not cut. The mesh, the regions, the conductors and the
  contacts are the cable's (`n_along`, `n_across` do nothing); `winding.direction` is the unit vector along every
  triangle's tape. On a straight path the triangles are the straight generator's to round-off. The cross-section
  is carried rigidly, so on a bend a strand's length changes with its place: over whole periods of a Roebel cable
  all strands stay equally long (3e-16 measured on an arc), which a stack does not. Not on a `Pancake`, a
  `Racetrack` or a canted path (refused): those give no frame at every length yet, and a turn-to-turn contact
  between the turns of such a cable is not defined.
- **A spline** is the control points of one Bezier curve, or a list of such segments that continue each other
  without a kink. The stations are at equal distances along it. **The tape's orientation**: `across` is where the
  width points at the start, and it is carried along without twist (parallel transport). On a plane curve with
  `across` out of the plane the tape bends the easy way only; on a curve in space it is also bent in its own
  plane, and `bending()` gives the easy and the hard-way curvature and the twist along the path so that this can
  be judged. Another rule: `across=` a function of the share of the length.
- **`FlaredRacetrack(r_in, straight, pitch, turns, flare, r_flare, ramp=)`**: the flat racetrack, each straight
  continued at both ends by a bend out of the winding plane (an arc of radius `r_flare` through the angle `flare`,
  then `ramp` straight on), the half circles in the tilted plane. The bend is in the tape's own plane, as the
  flared ends of block coils are for a cable on edge. It keeps the racetrack's contacts, terminals and
  cross-section; `n_along` is (per half circle, per straight with its bends).
- **`CantedCosTheta(radius, pitch, turns, tilt, order=1, ccw=, lay=)`**: one layer,
  z = radius / (order tan(tilt)) sin(order theta) + pitch theta / (2 pi). Far from its ends it makes the transverse
  field mu0 I / (2 pitch tan(tilt)) (order 1) and the solenoid field mu0 I / pitch; the second layer of a pair has
  the other sign of `tilt` and `ccw=False`, so that the first add and the second cancel. `lay="edge"` puts the
  tape's width along the radius (a groove), `"flat"` lays it on the cylinder. A turn-to-turn `contact` is refused
  (ribs lie between the turns). The path says where the tape is, not that a tape can be wound so: `bending()`.
- None of the four has a cross-section but the flared racetrack.

## Peak field and margins in 3D

`coils.WindingField(parts)` is for wound paths what `CrossSection.margins` is for a cross-section: the field ON
the conductor, its peak, and the margins on the load line and in temperature. A part is
`dict(path=, conductor=, current=)` (or the three in a tuple; `T=`, `lines=`, `name=` besides): any path that
gives its line and frame (`Straight`, `Spline`, `Route`, `Joined`, `CylinderCurve`, `CCT`, `CantedCosTheta`,
`CosThetaTurn`, a uni-layer, a cloverleaf turn) with a `Tape`, a `Stack(tape, N, d)`, a ROXIE `Conductor`, a
`Rutherford` or `StrandCable` with its envelope, or a `Strand`. `WindingField.of(winding, current)` takes a
`Winding`'s paths and conductors.

- **The model is ROXIE's, in 3D**: the current uniform over the conductor and cut into lines along the path (a
  tape into 8 across its width, a cable into a line per strand, `lines=` for another number), the field the
  closed form of their straight pieces. It is the design field: a tape's screening currents are not in it (a
  solved `Model3D` has them).
- **`field(X)`**: B at any points. **`on_conductor(self_field=)`**: B at the middle of every piece of every
  line, with its components along the width (`Bw`), along the tape's normal (`Bn`) and along the line (`Ba`),
  and `peak` (the largest, and where). **`margins(self_field=)`**: besides, per point, `load_line` (the fraction
  of the load line in use, all currents scaled together), `margin`, `dT` (K) and `fraction` (I / Ic at this
  field).
- **A tape has two margins.** Per point, K = I / width against Kc(B): where on the width it is weakest. Per
  tape, its whole current against Kc integrated over the width (`load_line_tape`, `Ic_tape`): the one a coil's
  critical current is read from, since a tape shares its current over its width. `dT` of a tape needs `T=` in
  the part and a law that depends on the temperature.
- **The self field is yours to choose, as in 2D (D26)**: `"none"` for raw fits, `"own"` for self-field
  corrected ones. For a strand `"own"` adds mu0 I / (2 pi a) at the strand's radius (a number: at that radius).
  For a tape `"none"` takes out the tape's own straight-strip field, which a short-sample measurement contains,
  and keeps the rest of its winding; `"own"` keeps all. A fit that says which it is warns on a mismatch.
- **To look at it**: `figure(result, what)` is the whole winding as a coloured surface (plotly; `write_html`
  makes a page to turn and zoom, `Report.add_figure` takes it), `what` any per-point entry: `"Babs"`, `"Bn"`,
  `"load_line"`, `"margin"`, `"dT"`, `"load_line_tape"`. `surface(result, what)` gives the nodes, triangles and
  a value per triangle for another viewer.
- **Checked** against the 2D lines on straight conductors 200 m long (1e-7), and the margins against the laws
  themselves. Example: one 36-strand NbTi cable alone through the 40 degree Bezier end on a 30 mm mandrel at
  11850 A: peak 0.62 T in the head, 22 % of the load line, 5.8 K. A canted dipole layer of 40 turns of a
  10-strand cable at 5 kA (30 mm, 6 mm pitch, 30 degrees): 1.90 T on the conductor with `"own"` for 0.93 T of
  dipole in the bore.
- **How many pieces**: about as long as the lines are apart. The peak on a curved conductor grows slowly with
  the number of pieces (1 % a doubling on the cable end, 0.5 % on the canted layer): a line's own curved
  neighbours, see KNOWN_ISSUES. Cost grows as the square of pieces times lines: 0.14 s for 7200 points, 4 s for
  57 600, 18 s for 115 200.

## The critical current and the margins of tapes: where the current moves

An LTS strand is judged at its worst point under a uniform current, and a transposed cable with it. A tape's
current moves across its width, and between the tapes of a cable that are joined, until the electric field is
the same everywhere in what shares. `tape_margins` gives the critical current and the margins under that
picture and under the LTS one, in the plane and in 3D (`coils.shared`, DECISIONS D90):

```python
import numpy as np
from rebco_ai.coils import CableEnvelope, CrossSection, Straight, Turn, WindingField
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.materials.critical_current import KcKim

shared_tape = Tape(PowerLaw(KcKim(2.5e10, 0.05, 1.0, 0.3, 1e-6, 0.0), n=30.0), width=4e-3)   # Kc about 25 kA/m at low field
margin_envelope = CableEnvelope(4e-3, 0.9e-3, 0.9e-3, 0.1e-3, 0.1e-3)
pair_of_turns = [Turn(margin_envelope, 0.004 + 0.002 * k, 0.003, np.pi / 2, 1, 1.0) for k in range(2)]
margin_section = CrossSection.symmetric(pair_of_turns, {1: 100.0}, {1: (3, 8)}, {1: Stack(shared_tape, 3, 0.3e-3, parallel="all")}, (-1, -1))
by_criterion = {c: margin_section.tape_margins(c, self_field="own") for c in ("self-consistent", "shared", "uniform", "perpendicular")}
limits = by_criterion["self-consistent"]["limits"]   # the largest fraction and load_line, the least dT, dI, dB, dh
load_line = by_criterion["uniform"]["load_line"]     # per line of every tape, to colour the cross-margin_section with

margin_lead = Straight((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), across=(1.0, 0.0, 0.0))
on_winding = WindingField([(margin_lead, shared_tape, 40.0)], n_along=20).tape_margins("self-consistent", self_field="own")
weakest = on_winding["peak"]["load_line"]
```

| `criterion` | the current | critical when |
|---|---|---|
| `"self-consistent"` (default) | K = P Kc(B, T) in every unit, B the field of those K | the unit's P = 1: all of it at Ec |
| `"shared"` | K = P Kc(B, T), B the design field (uniform currents) | the same; one integral per unit |
| `"uniform"` | uniform, as for LTS | the unit's worst point reaches Kc |
| `"perpendicular"` | uniform | the same with the field along the tape's normal alone |

A unit is what shares: the tapes of a turn that are joined (`share="turn"`, in 3D `"cable"`) or each tape
(`"tape"`); the default in 2D is what the conductor says (`Stack(..., parallel="all")`). Per unit and repeated
on its lines: `fraction` = I / Ic, `Ic`, `dI` = Ic - I (A); `load_line` and `margin` (all currents and the field
scaled together); `dT` and `T_cs` (K, this unit alone warmer, needs `T` and a law that depends on it); `B_factor`
and `dB` (the factor on the field at this current, and factor - 1 times the unit's largest field, T); `dh`
(J/m^3 of tape between T and T_cs, needs `Tape(law, layup)`). Per line: `K`, `Kc` (A/m) and `use` = K / Kc.

Only Kc(Bt, Bn, T) is asked of the conductor, so any fit serves; tell it what the fit is (`self_field="none"`
for a raw fit, `"own"` for a self-field corrected one, D26). What the numbers are not: below Ic a coil carries
its screening currents, not this state, and Ec is not a quench. `WindingField.figure(on_winding, "load_line")` shows
any of them on the winding.

## The same coil in 2D and in 3D

A winding gives the cross-section its paths define, so that both models come from one description.

```python
section = double.cross_section()                       # r-z, both pancakes written out, the winding's contact
model2d = section.model(ne=8)
```

- Pancakes give the r-z plane; a racetrack the plane through its straights, the return legs as images.
- The 3D model's current enters and leaves over a whole turn, so its terminal turns carry about half of it; in
  the 2D ladder every turn has its own contact. Expect the two to differ by that near the terminals.
- The reverse does not exist: a cross-section does not say how its ends are wound.

## A magnet: several coils, their yoke and their circuit

A coil carries one current. Coils on different supplies, or in a network, are a `coils.Magnet`: it merges them into
one cross-section and gives the models a circuit per supply. The yoke and the symmetry are the magnet's.

```python
from rebco_ai.circuits import Network, R, V, Winding
from rebco_ai.coils import Magnet

leg = lambda x0: [Turn(outline, x0 + k * 1e-3, 1e-3, np.pi / 2) for k in range(3)]
inner = CrossSection.symmetric(leg(10e-3), {0: 200.0}, {0: (5, 1)}, {0: stack}, symmetry=(-1, 1))
outer = CrossSection.symmetric(leg(20e-3), {0: 100.0}, {0: (5, 1)}, {0: stack}, symmetry=(-1, 1))

magnet = Magnet(dict(inner=inner, outer=outer), circuit="separate")
both = magnet.model(ne=10)                             # a circuit per coil, in the order of magnet.supplies
up = lambda t: np.array([min(t, 25.0) / 25.0, max(t - 25.0, 0.0) / 25.0])   # the inner coil first, then the outer
trim = both.run(magnet.currents(up), 50.0, dt_max=10.0, record=[25.0, 50.0])

net = Network([Winding("inner", "a", "0"), R("lead", "a", "s", 1e-4), V("source", "s", "0", 1e-3),
               Winding("outer", "b", "0"), R("short", "b", "0", 1e-5)])
wired = Magnet(dict(inner=inner, outer=outer), circuit=net)
whole = wired.model(ne=10, length=1.0)                 # one metre of all four quarters
induced = whole.run_circuit(wired.network(whole), 0.2, dt0=1e-3, record=[0.2])
```

- **`circuit`** says how the coils are supplied. None: all in series on one supply, each block in the ratio of
  its `current`. `"separate"`: a supply per coil, of the coil's name. A `circuits.Network`: its windings are the
  supplies, each the coil of its name; `sections={winding: [coils]}` puts several coils in one winding.
- **Prescribed currents**: `run(magnet.currents(factor), ...)`, the factor on the input's currents a number, one
  per supply, or a function of time. The supplies' input currents are `magnet.I0`. The model is per metre.
- **A network**: `run_circuit(magnet.network(model), ...)`. The model is then the whole magnet and needs its
  length, `model(length=...)`: voltage, energy and loss are those of that length of every turn, the images' too.
  Above, the shorted outer coil answers the rise of the inner one with a current of the other sign.
- **A yoke**: `Magnet(coils, mesh, laws)` with an `em2d.iron.IronMesh` of the part the symmetry leaves. The static
  field at the input's currents is solved at once (`harmonics`, `margins`, `reaction`; `scale_current(factor)` or
  `scale_current({supply: factor})` for others), and `model()` carries the yoke.
- **Round strands**: `magnet.dynamics()` is the strand model with the magnet's network (`SOURCES_AND_IRON.md`),
  with the turns each winding feeds filled in.
- **Tapes and round strands in one magnet** (an insert in an outsert): `magnet.model(sources={supply: t -> A})` is
  the model of the tape coils with the coils of round strands as their applied field, every strand a line current:
  in the equations, in the yoke and in Kc(B). Its circuits are the supplies of tape coils (`model.tape_supplies`;
  `magnet.currents(factor, of=model.tape_supplies)` for `run`). The coupling is one way: the strands' currents are
  prescribed (default: the input's) and the strands do not answer the tapes, so `magnet.dynamics()` is refused.
  Every supply holds one kind of conductor (`circuit="separate"`).
- **Coils with turn-to-turn contacts**: every turn of every coil is a circuit, and `magnet.network(model, I_T=, mult=)`
  is their ladder. In series (`circuit=None`) it is one `TurnLadder` of all turns with `I_T` the terminal current; with
  `circuit="separate"` a `circuits.Ladders` of one ladder per coil, `I_T={coil: function of time}`, and
  `net["outer"].extract(R_ee)` in an event of `run_circuit` opens one coil's terminal (`return net.z_of(outer=I)`
  hands over its current). The coils may differ in `contact`; `magnet.turn_circuits()` says which circuits are
  whose.
- **An insulated coil beside coils with contacts** (since 0.122.47): leave its `contact` at None. It is then one
  circuit that carries its terminal's current, whatever the turns with contacts do: in series part of the one
  ladder (`net.series`), and when the terminal is opened (`net.extract(R_ee)`) the dump sees its voltage too; with
  `circuit="separate"` a ladder without turns on its own terminal. In the plane it needs `turn_length` like the
  coils with contacts. One cross-section may mix as well: `contact={block: ...}` with a block left out.
- **A network on coils with contacts** (since 0.122.47): `Magnet(coils, circuit=Network([...]))`, with the windings
  named as for insulated coils. `magnet.network(model, mult=)` is then a `circuits.LadderNetwork`: every winding of
  the network is the ladder of the coils it feeds, and its terminal current is an unknown that the network closes
  (no `I_T`). A supply behind a switch with a dump resistor across the magnet is such a network.
  `net.terminal_currents(z)` reads the terminal currents from a record's `z`, and
  `net.z_of(I_T={winding: A}, z=...)` builds the `z` to continue from another run's state. Since 0.122.55 the
  network's own unknowns (node potentials, a choke's current, a capacitor's voltage) may be left out: the run then
  finds them in its first step and books that step from its end.

### Windings in 3D

`Magnet(windings, iron=, images=, circuit=, joints=)` with `coils.Winding`s is a `coils.Magnet3D`: one `Model3D` of all of them
(`magnet.model()`), each winding with its own conductor, contact and terminals, the terminals named "coil: terminal".

- **Prescribed currents**: `model.run(None, ..., electrode_currents=magnet.currents(I))`, `I` a function of time that
  gives one current for all or one per supply. A coil's first terminal that is not grounded takes its supply's
  current, a grounded one lets it out, and further terminals are taps at no current.
- **A network**: `Magnet(dict(primary=a, secondary=b), circuit=Network([...]))` with `circuits.Winding` branches named
  as the coils, and `model.run(None, ..., network=magnet.network(model))`.
- **A yoke** is an `em3d.iron.Iron3D`, with `images=` the model's and the yoke's symmetry. Windings with terminals or
  turn-to-turn contacts take it since 0.122.51. Since 0.122.54 the iron's part of their voltage is consistent with its
  flux through screening currents (KNOWN_ISSUES 0.122.54; from 0.122.51 to 0.122.53 it was 2 to 13 % off on coarse
  iron meshes).
- **A joint** between two windings, through which the current of one passes into the other (`joints=`, tested in
  `test_coils_joints.py`). The joined coils are supplied as one: the first terminal of theirs that is not grounded
  takes the current, one grounded terminal among them lets it out, so each coil has one terminal only. Two kinds:

  ```
  Magnet(dict(a=a, b=b), joints=[dict(between=("a", "b"), rho=4e-10, gap=1e-4)])                # a lap: where they face
  Magnet(dict(lower=lower, upper=upper), joints=[dict(name="mid", between=("lower", "upper"),   # a piece over two ends
                                                      ends=("inner", "inner"), rho=1e-8)])
  ```

  (`spliced` in the example of "Further paths" above is a lap of two straight tapes.)
  `gap=` is a lap joint: wherever a tape of one winding lies face to face with a tape of the other, between half
  and one and a half times `gap` apart, the current crosses a contact of `rho` (ohm m^2). You place the windings so
  that they face; nothing is added to connect them, and a joint without faces is refused. Check `joints[k]["area"]`
  against the area you mean: every pair of tapes of the two windings that face within that window is in the joint.
  `ends=` is a piece at one potential that touches an end of each winding through a layer of `rho`, over what a
  terminal covers there; the piece has no resistance of its own and no place in space. It is the model's electrode
  "joint: name" at no current, and its potential is in `electrode_potential`. It is for ends that cannot face, as
  the inner turns of a double pancake, which lie side by side. Under `circuit="separate"` or a network the joined
  coils are one supply named "a+b". Measured against the line model of resistive strips: a lap of two straight
  tapes to 3e-4 and 4e-4 with 1 mm elements (second order), a lap round one turn of two nested pancakes to 5e-4, a
  double pancake with a piece to 6e-4 and 8e-4 (48 elements per turn, whose chords are 7e-4 short).
- `magnet.heat(model, T0, between=)` as `Winding.heat` (a joint exchanges no heat);
  `magnet.regions_of`, `coil_of_tri`, `path_of_tri`, `s_tri` say what every triangle is.

## A coil of round strands

The same object with a strand cable as conductor: `model(current=...)` is the strand model,
`CrossSection.dynamics(current)`. The usual source is a ROXIE input (`SOURCES_AND_IRON.md`: A coil from a ROXIE
file), which gives a `coils.Coil`: a `CrossSection` with the input's record (quench tables, layers, LSELF).
Tapes and strands in one coil are refused: the two models are not coupled.

## What is not built

- Peak field and margins in 3D (`WindingField`) for a `Pancake`, a `Racetrack` or a `FlaredRacetrack` (they give
  a sheet, not a line with a frame; pancakes and racetracks have their cross-section), for a cable laid with its
  own mesh (Roebel, T2, helical), with ROXIE's "cell" rule for the self field, with symmetry (give every
  conductor), and with a finite-radius correction of a line's own curvature field.
- A true hybrid magnet of tapes and round strands as one coupled Newton system: the two are coupled one way, the
  tapes seeing the strands' field (DECISIONS D77). A joint that is a body of its own (a copper piece with its resistance and its place, a
  splice between two cables of several tapes with the current shared among them tape by tape as the joint is made),
  and a second joint between two coils that are joined already; a lap and a piece at one potential are built. (3D iron with a volume
  conductor is built, without images: `SOURCES_AND_IRON.md`. 3D iron round windings with terminals or turn-to-turn contacts is built since 0.122.51; KNOWN_ISSUES
  says how accurate the iron's part of their voltage is.)
- A cable whose tapes change places (Roebel, T2, helical) wound as a pancake, a racetrack or a canted layer, with a
  contact from turn to turn; a path that is not a whole number of its periods long (a cable cut inside a period);
  the heat model of such a cable (`heat()` is not run on one). Along a `Straight` or a `Spline` it is built.
- Of a cos-theta coil's ends: the connection side, ROXIE's end types other than its differential-geometry end, the
  parameters read from a ROXIE input (BLOCK3D), the joint from turn to turn. The end itself is ROXIE's since
  0.122.56 (above). The straight cable, the spline, the flared racetrack and the canted layer that exist are this
  package's definitions, not ROXIE's. On a spline, the tape's width along the curve's binormal (no hard-way bending)
  is not built as a rule of its own; a canted winding has no turn-to-turn contact and no ends that leave the
  cylinder; an open path has no cross-section.
