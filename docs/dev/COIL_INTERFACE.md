# The coil interface

**Status: agreed by the owner on 2026-12-29, "yes to all" on the seven questions of section 4 (DECISIONS D75); the recommendations there are what is built. Built so far: steps 1 to 3 of section 3 the contact of step 4, the winding's cross-section of step 5, the winding's heat model, step 6, `Magnet` for several coils in 2D (D76) and `heat()` of a cross-section (0.122.36 to 0.122.44). Open: 3D iron round a winding with terminals or contacts (the iron's vector potential: a formulation step).** Further paths are built in `coils.paths`: `Straight`, `Spline` (Bezier), `Route` (straight pieces, hard-way and easy-way bends, twists), `FlaredRacetrack`, `CantedCosTheta`; the ends of a cos-theta coil are not, see "Further paths" at the end of section 3.

Written as a proposal on 2026-12-28. The owner asked, after the conductor and the cable
(`CONDUCTOR_INTERFACE.md`, DECISIONS D70, D71): "the next instance is coil, 2D and 3D. is that something that you
did foresee in your data structures?" This note answers that and proposes the step. Section 4 has the questions;
each comes with a recommendation, so "agreed" or a number with a correction is enough of an answer.

The aim, as for the conductor: a model never asks what kind of coil it holds, and a new kind of coil is an
addition beside the others.

## 1. What the code has for a coil today (0.122.30)

**The short answer: half.** The conductor objects were built so that a coil can hold them without knowing their
kind, and the 2D geometry of a turn is independent of the conductor. But there is no coil object for 3D, no coil
object for a REBCO winding in 2D, and the one `Coil` that exists is shaped by the ROXIE input and by round strands.

| | 2D cross-section | Axisymmetric | 3D |
|---|---|---|---|
| Strands, Rutherford (LTS) | `coils.Coil`: turns, blocks, currents per block, a conductor per block; `strands()`, `harmonics`, `margins`, `dynamics` (`StrandDynamics`), `with_iron` -> `Magnet`. Read from a ROXIE file (`io.roxie.read_coil`) or built from `cos_theta_block`, `arc_layer` | not built | not built |
| Tapes and tape cables (REBCO) | no object. Each case builds `Sheet`s and `groups` by hand: `benchmarks/hts14.py` (turn positions, lines per cable, "parallel" or "ins"), `benchmarks/psi_stack.py` | by hand, `Model2D(metric="axi")`; turn-to-turn contacts through `circuits.TurnLadder` with the turn's perimeter lumped | no object. `coils.windings.spiral_winding`, `racetrack_winding` return a mesh and the turn coordinate; each case adds the law, the contacts of the sheet with itself, the terminals and the heat model by hand: `benchmarks/pancake3d.py`, `racetrack_quench.py` |

What is already independent of the kind of conductor, and so carries over as it is:

- `coils.CableEnvelope` and `coils.Turn`: an insulated trapezoid placed in the plane with a group and a sign. Nothing
  in them says strand or tape.
- `coils.sheets_of(turns, n_layers, law=...)`: the turns as `Sheet`s. It is how `Magnet` gives a strand coil to
  the iron, and it is what a tape coil needs with a tape's law.
- The conductor's five answers (`critical`, `electric_field`, `magnetisation`, `heat`, `network`): `Coil.dynamics`
  already asks `Rutherford.of(conductor).network(...)` and never looks inside.
- `conductors.tape_cables.TapeCable(mesh, info, tape, roles, touching, contact)`: a mesh, what each region is, and
  which regions touch through which resistance. **A pancake is this structure with one region touching itself one
  turn further on**; today `pancake3d.build` writes that out by hand.
- `circuits.Network`, `Winding`, `TurnLadder`: the connection of coils to a supply and of turns to each other.

What is specific and would be in the way:

- `Coil.n` is "strands across and along a block", `Coil.dynamics` builds a `StrandDynamics`, `Coil.margins` asks a
  strand's critical surface. A block of REBCO cable has none of these.
- `Coil` stores ROXIE's vocabulary (`lself`, `iron_options`, `quench`, `winding` with the LAYER table). That
  belongs to the reader's result, not to every coil.
- In 3D the description is a mesh generator's argument list. Nothing holds "this winding, of this conductor, with
  this contact between turns, between these terminals", so a quench study and a loss study of the same pancake
  each rebuild it.

## 2. Proposal

Three levels, each an object that the level above holds and does not look into:

```
conductor  (Tape, TapeCable, Strand, StrandCable)        what the current flows in      built (D70, D71)
coil       (CrossSection in 2D; Winding in 3D)           where the turns put it,        this note
                                                          and how the turns are joined
magnet     (coils + iron + symmetry + circuit)           what the coils sit in          Magnet exists for 2D strands
```

### A coil, whatever its dimension, answers five things

| Asked | Meaning | 2D today | 3D today |
|---|---|---|---|
| `turns()` | the placed conductors: where, which way the current goes, which circuit branch | `Coil.turns` | implicit in the turn coordinate `s` |
| `sources(current)` | the coil as a prescribed current, for a field or for another coil's applied field | `Coil.strands()`, `line_field` | `em3d.derivatives.coil_sources` |
| `model(**kw)` | the coil as unknown currents in its conductor: the conductor decides what that is (sheets for a tape, strand points for a strand) | `Coil.dynamics` (strands only) | `TapeCable.model()` for cables; by hand for windings |
| `network()` | how the turns are joined: in series; and through contacts between neighbours where the conductor is not insulated | `groups`, `TurnLadder` by hand | `contacts=[...]`, `electrodes=[...]` by hand |
| `heat()` | the conductor's heat laws on the coil's geometry, with the insulation between turns | `StrandQuench._heat_turns`; `quench.sheets2d` by hand | `quench.sheets3d` by hand |

The coil asks its conductor for what depends on the conductor (`conductor.envelope`, `conductor.heat()`, and a new
question, "what are you in a cross-section": lines of sheet for a tape or a tape cable, points for a strand cable).
The model asks the coil. No `isinstance` on either border, as in D70.

### 2D: `CrossSection`

Today's `Coil`, without what is ROXIE's or the strand's: `turns` (list of `Turn`), `conductor` (per block: any of
the four conductor objects), `current` (per block), `symmetry`, `metric` ("cartesian" or "axi"), `contact` (None:
insulated turns in series; a resistivity or a callable of temperature: the turns form a `TurnLadder`, with the turn
length that 2D has to be told). `io.roxie.read_coil` returns one plus a record of what the file said beyond it.
`cos_theta_block`, `arc_layer` stay its builders; a block of stacked tapes (HTS14) and a pancake in r-z become two
more.

`model()` gives `StrandDynamics` for a strand cable and `Model2D` for a tape or tape cable, with `groups` and
`images` filled in. `Coil.dynamics`, `margins`, `harmonics`, `with_iron` keep working: they are that object's
methods, and `Coil` stays importable as its name for as long as old paths do (D68).

### 3D: `Winding`

A path, a conductor and the joints: `Winding(path, conductor, contact=None, terminals=...)`, where a path is what
`spiral_winding` and `racetrack_winding` trace today (a centre line with the tape's normal, and the turn
coordinate along it). `Pancake` and `Racetrack` are the two paths that exist; a layer-wound solenoid, a coil end of
a cos-theta or block coil, and a canted winding are further paths, each added when a case asks (D7).

It is built on the base that tape cables already have: the mesh comes from the path and the conductor (a `Tape`
gives one sheet; a `TapeCable` gives its own cross-section carried along the path), `roles` and `touching` come
from the path (which turn lies against which), `contact` is the turn-to-turn resistance. `model()`, `network()`,
`images()`, `info()` are then `TapeCable`'s. Strand cables in 3D are sources only (bricks or lines) until a 3D
strand model exists.

`winding.cross_section(plane)` gives the `CrossSection` that the path defines in a plane (the straight part of a
racetrack; r-z of a pancake), so that a 2D and a 3D model of the same coil come from one description. The reverse
does not exist: a cross-section does not say how its ends are wound.

### Magnet

`Magnet(coils, iron=None, symmetry=None, circuit=None)`: today's 2D `Magnet` (a strand coil in nonlinear iron)
extended to several coils of any conductor and to `Iron3D`. Its circuit is a `circuits.Network` whose `Winding`
elements are the coils' terminals. It is where protection (`circuits.protection`) attaches.

## 3. Order of building, once agreed

Each step is a release with its test, and each leaves every existing result where it is (round-off, or a stated
and tested difference).

1. `CrossSection` as the base of `Coil`, with ROXIE's record moved to the reader's result. No behaviour changes:
   the test is that every `Coil` test passes untouched. **Done in 0.122.36:** `Coil(CrossSection)` holds the record
   and the methods that read it; the symmetry is the cross-section's own field, which `Magnet` asks.
2. The conductor's sixth answer, "what are you in a cross-section", on `Tape`, `TapeCable`, `Strand`,
   `StrandCable`; `CrossSection.model()` for tapes. Test: `benchmarks/hts14` and `psi_stack` built through it give
   the same matrices as built by hand. **Done in 0.122.37:** `conductors.section.SheetLines` and `StrandPoints` are
   the two answers, each with the model of a cross-section whose blocks gave it; `Stack(tape, N, d)` without a
   period is a cross-section only. The comparison is on the models' results (field of the uniform currents, a
   transient), since the lines of a turn are counted from its other side. One circuit: the blocks carry its current
   in the ratio of `current`. A contact between the tapes of a stack is refused in a cross-section (step 4 is the
   turn-to-turn contact, which has the turn's length).
3. `Winding`, `Pancake`, `Racetrack` on `TapeCable`'s base. Test: `benchmarks/pancake3d` and `racetrack_quench`
   built through them give the same model (mesh, contacts, terminals) as built by hand. **Done in 0.122.39:**
   `coils.winding`. A path is an object with `sheet()`, `pitch` and `turns`, and `Winding(path or paths, conductor,
   contact=, terminals=)` is a `TapeCable` whose sheets touch themselves one turn further on. Both benchmarks' models
   come out bit for bit (mesh, contact quadrature, electrode nodes, inductance). A cable of several tapes along a
   path: **a `Stack(tape, N, d, contact=)` is built** (0.122.46), every tape a sheet offset from
   the path's line with the path's own stations, the cable's contact between the tapes of a turn and the winding's
   from the outermost tape of a turn to the innermost of the next, told apart by the side of the sheet's normal.
   Cables whose tapes change places along their length were refused; **along an open path they are built**
   (branch `todo-coil6`, `coils.cable_path.cable_along`): the cable's own mesh of one period (`Roebel`, `T2`,
   `Helical`) is laid period after period along a path that gives `frame(lengths) -> (r, t, b)` (`Straight`,
   `Spline`), a point (x, y, z) of the cable at r(z) + (x - x0) b + (y - y0) t x b. One map for all three, because
   each generator already gives the straight cable in those coordinates; on a straight path the mesh is the
   generator's to round-off. Open, for the owner: a path that is not a whole number of periods (refused now; the
   alternatives are to stretch the period to fit, or to cut the cable at a station inside a period), and the same
   cable on a pancake or a racetrack, where the turns need a frame at every length and the turn-to-turn contact of
   strands that change places has to be defined. The name: `circuits.Winding` (a branch of a network) exists too; the two are
   told apart by their package.
4. `contact=` on `CrossSection` (the turn ladder with the lumped perimeter), and `heat()` on both. Test: the
   discharge of the no-insulation benchmark, and the two quench benchmarks. **The contact is done in 0.122.40:**
   `CrossSection(..., contact=, turn_length=, metric=)`; with a contact `model()` makes every turn a circuit (its
   length as `ell` in the plane) and `network(model, I_T=, mult=)` is the `TurnLadder`. The no-insulation pancake in
   r-z and the racetrack with lumped turn length of `tests/unit/test_em2d_circuit.py` come out bit for bit, run
   included. `mult` is given, not derived: the mirror image of a pancake is a copy, the return leg of a turn in
   the plane is not. **`heat()` of a winding is done in 0.122.42, of a cross-section in 0.122.44:**
   `CrossSection.heat(model, T0, between=, inside=, shells=)` gives `quench.sheets2d.Conduction` on the model's own
   lines (`Conduction.on_model`), with the turns that face each other across their broad faces found from the
   geometry (`facing_turns`). The two hand-built conduction cases of `tests/unit/test_em2d_quench.py` come out to
   round-off. Heat across the narrow edges (from a layer to the next): **`heat(edges=)`, 0.122.46**, lumped
   between the end nodes of the lines that meet, over the bare thickness they share: a layer is one line element
   through its thickness (`thermal.Block` "edges": conductance and, since 0.122.47, its heat capacity, half at each
   end), a conductance per area a `thermal.Links`.
5. `winding.cross_section(plane)`, and `Magnet` for several coils and for 3D iron. **The first is done in
   0.122.41**, without an argument: each path says which plane is its own (`path.section`: r-z for a pancake, the
   plane through the straights for a racetrack, with the return legs as images), and paths that do not share one
   are refused. **`Magnet` for several coils is done in 0.122.43 in 2D** (DECISIONS D76): `Magnet(coils, iron, laws,
   symmetry=, circuit=)`, with `circuit` None (all in series), "separate" (a supply per coil) or a `circuits.Network`
   whose windings are the supplies. The coils are merged into one cross-section, and `model()`, `network(model)`,
   `dynamics()` give the models with a circuit per supply. Not built: a magnet of 3D windings and `Iron3D`; tapes
   and round strands in one magnet (one as the other's applied field); two coils with turn-to-turn contacts.
   **A magnet of 3D windings is built, its yoke in part** (the same release): `Magnet(windings, iron=, images=,
   circuit=)` is `coils.magnet3d.Magnet3D`, one `Model3D` of the windings with their contacts and terminals, the
   supplies' currents through the terminals or a network on them. **Built in 0.122.51** (owner: "Build it"): `Model3D(iron=)`
   takes contacts and electrodes, their rows with the iron's vector potential (the magnetisation's; since 0.122.54 the boundary elements' own), so a yoke round a
   winding that carries a transport current exists in 3D (accuracy: KNOWN_ISSUES 0.122.51). A volume conductor with
   iron is still refused.
   **A joint between two windings is built** (branch `todo-coil6`): `Magnet(windings, joints=[dict(between=(a, b),
   rho=, gap=)])` is a lap joint, a `Model3D` contact between every pair of tapes of the two windings that face
   each other between 0.5 and 1.5 `gap` apart (the mortar form on the mid-surface, as a winding's turn-to-turn
   contact); `dict(between=(a, b), rho=, ends=(end, end))` is a piece at one potential over an end of each, an
   electrode on triangles at no current, as the "mid" terminal of a winding of two paths is (the two models are
   the same unknowns). Joined coils are one group with one inlet and one ground, and one supply ("a+b") under
   separate supplies or a network. No connecting geometry is made: a lap needs the windings placed face to face and
   is refused where they are not (over less than one triangle: two spirals' ends that pass each other overlap in a
   sliver). Open, for the owner: whether the piece should have a resistance and a body of its own (a volume
   conductor), and how a second joint between two coils already joined should share the supply's current.
   **Tapes and round strands in one magnet are built one way** (the same release): `Magnet.model(sources=)` is the
   tape coils' `Model2D` with the strand coils as its applied field (`coils.coil.LineSources`: the potential for the
   equations and the yoke, the flux density for Kc(B)). The reverse, the tapes' field in the strand model, needs an
   applied field in `StrandDynamics`, which it does not take; and the two models solved together are a formulation
   step that is not taken here.
   **A coil with contacts beside an insulated one is built** (0.122.47): the insulated coil is one circuit with the row I = I_T and its voltage in the terminal's (`TurnLadder(series=)`). **Two coils with turn-to-turn contacts are built** (0.122.46): the merged cross-section carries
   a contact per block and the turns' lengths of each coil; in series the ladder is one `TurnLadder` of all turns, on
   separate supplies `circuits.Ladders`, one ladder per coil on its own terminal, coupled through the field model
   only. **A `circuits.Network` on top of ladders is built** (0.122.47, `circuits.LadderNetwork`): the two networks' own
   rows joined at the terminals, a winding's voltage the ladder's terminal voltage and its current the terminal
   current, which becomes an unknown beside the network's. (A ladder coil beside an insulated one was refused in
   0.122.46 with the reason that "its terminal current would need a row of its own once the terminal is opened": it
   has that row now, I = I_T, which is a turn's row with a contact resistance gone to infinity.)
6. The benchmarks lose their hand-built coils; `docs/user/COILS.md`, one section per kind of coil with a tested
   example, as `CONDUCTORS.md`. **Done in 0.122.42.** The hand-built constructions are in the tests now, as the
   reference each object is compared with. `Winding.heat()` came with it (the 3D half of step 4's `heat()`).

**Further paths** (`coils.paths`, after step 6). A path answers `sheet()`, `pitch`, `turns`, `info()`, `section()`
and, new and optional, `wraps` (does a turn lie against the next; default True) and `terminal_turns` (the part of
the turn coordinate under a terminal at each end; default 1). `Winding` asks these two and nothing else about the
kind of path: a turn-to-turn contact on a path that does not wrap is refused, and a terminal of an open path covers
the length the path gives.

| Path | Definition | Whose |
|---|---|---|
| `Straight(start, end, across)` | a line; the width along the part of `across` perpendicular to it | no choice in it |
| `Spline(points, across)` | Bezier segments, stations at equal distances; the width carried from `across` without twist (parallel transport), or `across` a function | **not ROXIE's, to be confirmed** (the orientation rule) |
| `Route(start, direction, across, sections)` | pieces one after the other: straight, a circular bend in the plane of the wide face (hard), a circular bend about the width (easy), a twist about the line | the rigid motions of ROXIE's block types hardway bend, softway bend and twist with a circular bend (D82); **not built:** ROXIE's elliptic bend, its twist about a corner |
| `BezierStrip(points, across)`, `bezier_between` | a Bezier base curve, the tape its developable strip (width along the binormal, mesh lines along the Darboux vector) | Project-Rat's (D83); the straight stations and the sign rule are this package's |
| `Joined(pieces, ...)`, `Reversed(path, mirror)`, `cloverleaf(...)` | pieces moved rigidly end to end; a path backwards or mirrored; one cloverleaf turn | Project-Rat's path group and cloverleaf (D83); **not built:** bent sides, angled bridge, several turns in series |
| `CCT(radius, pitch, turns, tilt, order, normal, skew, lay, relief)`, `perpendicular_radius` | the canted line with any multipoles and varying geometry; lays edge, flat, strip, relief; the cone former for tapes | Koratzinos et al.; van Nugteren and Koratzinos; the relief's shape is this package's (D83) |
| `CylinderCurve(radius, points, lay)`, `u_turn`, `uni_layer` | a Bezier spline drawn in the developed cylinder; a coil end between two axial lines; axial lines joined alternately at the two ends | Rudeiros Fernandez and Ferracin for the uni-layer's order; the drawn end is this package's (D83) |
| `FlaredRacetrack(..., flare, r_flare, ramp)` | the flat racetrack bent about the axis across its straights, beyond their ends: arc, ramp, then the half circle in the tilted plane; a bend in the tape's own plane | **not ROXIE's, to be confirmed** |
| `CantedCosTheta(radius, pitch, turns, tilt, order)` | z = radius / (order tan(tilt)) sin(order theta) + pitch theta / (2 pi); the width along the radius (`lay="edge"`) or the tape on the cylinder (`"flat"`) | the path is the usual one; **the lay is not ROXIE's, to be confirmed** |
| the ends of a cos-theta coil | built, 0.122.56: ROXIE's differential-geometry end (`coils.cos_theta`), held to ROXIE's routine | the connection side, ROXIE's other end types, the turn-to-turn joint |

The owner asks that the 3D windings follow ROXIE's code. What this package can read of ROXIE says nothing about its
3D geometry: `io.roxie` records LEND as an option it does not read, the ROXIE inputs at hand (the two among the
test data, and the HTS14 input of the old block-coil benchmark) have `BLOCK3D 0` and `BLOCKOPTION3D 0`, and roxie-api
only passes those tables through. Needed to build
the ends as ROXIE does: the end types to support (constant perimeter, rectangular/racetrack, others); the columns of
BLOCK3D and BLOCKOPTION3D, and of whichever other tables define an end, with units; the formulas that
give a turn's centre line and the cable's orientation (inclination) round the end from them; how successive turns
of a block are placed (end spacers, the z position of each turn); and a ROXIE 3D output (the cables' corner points)
of one case to compare with.

Steps 1 to 3 are a few days each on the laptop. Steps 4 and 5 touch the quench models and want the cluster for
their reference runs.

## 4. Questions for the owner

1. **Two descriptions, `CrossSection` (2D) and `Winding` (3D), linked by `winding.cross_section(plane)`?**
   Recommended. The alternative, one coil object that is always a 3D path, would force every 2D study (a ROXIE
   cross-section, a cos-theta design) to invent ends it does not have.
2. **Does a coil carry its turn-to-turn contact, as a cable carries the contact between its tapes?** Recommended:
   yes, `contact=`, None for insulated. It is a property of how the coil was wound.
3. **Iron and symmetry belong to the magnet, not to the coil?** Recommended, as `Magnet` has it today: the same
   coil then goes into different yokes.
4. **The name `Coil` stays for the 2D object?** Recommended: `Coil` remains importable and means the
   cross-section; `Winding` is the 3D one. Renaming `Coil` would touch every study that reads a ROXIE file.
5. **Which coil first in 3D: the pancake and the racetrack that exist as benchmarks?** Recommended. Coil ends of
   cos-theta and block coils (ROXIE's 3D geometry) and canted windings are paths that nothing in the package
   traces yet; they wait for a case (D7). Say so if one of them is the next case.
6. **A strand cable in 3D stays a source (prescribed current) for now?** Recommended: a 3D strand model is a
   formulation step of its own.
7. **Is "what are you in a cross-section" acceptable as a sixth answer of every conductor?** It is the one change
   to D70's five. The alternative is that the coil asks the conductor's type, which D70 ruled out for the models.
