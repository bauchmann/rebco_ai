# One code base: the plan for the clean-up (D60 steps 2 to 5)

**Agreed by the owner on 2026-12-26 (D67), with D66 for the name ROXIE. No file has been moved yet.** Asked for by the owner on 2026-12-26, after
0.120.0 put the low-temperature modules on master: "make a proposal for the cleanup/streamlining of the code-base. if
possible, no algorithm duplicates, and LTS and HTS cable/conductor/material models living side by side, rather than
in separate sub-directories." It builds on `ALGORITHMS.md`, whose section 7 lists the 40 duplicates (called D1 to D40
THERE; the same letters as the decisions, so they are written "dup. 7" here).

## 1. Where the code stands

There is no folder named after low-temperature superconductors, but the split exists in three other forms:

1. **By file.** `materials/lts.py`, `materials/cryo.py` and `materials/persistent.py` hold the low-temperature laws
   beside `critical_current.py`, `copper.py` and `thermal.py`, which hold the same quantities for tapes. Copper's
   conductivity exists twice under one name, up to 2.7 % apart (dup. 38).
2. **By model.** A tape or a cable layer is a sheet in `Model2D`; a round strand is a dipole and a line current in
   `em2d.strands.StrandDynamics`. Each has its own Newton loop, its own coupling to iron, to heat and to a network,
   and its own stepper (dup. 26, 31, 32, 34, 35).
3. **In the ROXIE reader.** `roxie/read.py` reads files, and it also holds what is general: the description of a
   strand and a cable (`Conductor`, `copper_wire`), the coil object with its margins, harmonics, electrical order and
   yoke (`RoxieCoil`, `RoxieMagnet`), and the 120 lines that build a strand model from a coil (`_dynamics`). D61 asked
   for a reader with "no physics in it".

A conductor has no object of its own. A tape is a sheet law plus, elsewhere, a thermal `Layup`; a strand is a
`Conductor` in the reader; a Rutherford cable is that plus functions in `em2d/strands.py` and a `CableLaw` in
`em2d/strand_quench.py`; the 3D cables are mesh generators in `em3d/cables.py`.

## 2. Target layout

Folders by physics and by kind of object, never by superconductor. Sizes are today's lines.

| Folder | Holds | Comes from |
|---|---|---|
| `materials/` | properties of matter, ONE module per quantity, every material in it: critical surfaces (REBCO fits, Nb-Ti, Nb3Sn), resistivity, heat capacity and conduction (one registry, the source in the name), B-H curves | `critical_current.py` + `lts.py`; `copper.py` + `cryo.py` + `thermal.py`; `bh.py`. The fit modules by data set (`senatore`, `pracht`, `rri`, `fitting`, `bridge`) stay |
| `conductors/` (new) | conductor and cable TYPES side by side: `tape` (coated conductor: layers, Kc fit, n, stabiliser), `strand` (round composite: filaments, copper ratio, twist, magnetisation), `rutherford` (strands, keystone, Rc, Ra, insulation), `stack`, `roebel`, `helical`, `meander` (tapes on 3D paths). Each gives the models what they need: an E(J) law, a heat law, a geometry | `materials/sheet.py`, `materials/persistent.py`, `materials.thermal.Layup`; `roxie.read.Conductor`, `copper_wire`; `band_conductance`, `reduced_conductance`, `cable_projection` of `em2d/strands.py`; `CableLaw`, `current_sharing`, `miits` of `em2d/strand_quench.py`; `em3d/cables.py`, `coils.CableEnvelope` |
| `coils/` | windings: cross-sections, 3D windings, and the coil and magnet objects (turns, electrical order, margins, harmonics, yoke) | `coils/cross_section.py`, `em3d/windings.py`, `RoxieCoil` and `RoxieMagnet` without their file reading |
| `em2d/`, `em3d/` | field models and nothing else: sheets, strands, volumes, iron, their operators and post-processing | as now, less the quench and cable modules |
| `thermal/` | heat conduction: `fem`, `lines`, `interface`, `mesh` | as now |
| `circuits/` | `network` (elements, `Network`), `ladder` (`TurnLadder`, `Diagonal`), `protection` (energy extraction, CLIQ, ESC) | `circuits.py` (764 lines) split; the shim `em2d/circuit.py` goes |
| `quench/` (new) | field, heat and circuit coupled: adiabatic, conduction in 2D and 3D, uniform along the magnet, along the magnet, tracked fronts | `em2d/quench.py`, `em3d/quench.py`, `em2d/strand_quench.py`, `strand_quench_z.py`, `strand_quench_r.py` |
| `linalg/` | every algorithm that is not physics, once: stepping, Newton, linear solves, preconditioners, compression | as now, plus section 4 below |
| `kernels/` | closed-form and quadrature kernels | as now |
| `io/` (new) | `io/roxie.py`: reading ROXIE's file formats (`.data`, `.cadata`, `.iron`) into the objects above. A reader may carry the name (D66); it holds no class with a method that computes | `roxie/read.py` (the reading), `roxie/iron.py` |
| `post/` (new) | what is made from results: run reports and the ROXIE-like pages, which carry the name ROXIE (D66) | `report.py`, `roxie/view.py` |
| `benchmarks/`, `cluster/` | as now | |

`em2d/outline.py` (outlines to an iron mesh, nothing of ROXIE's in it) stays in `em2d/` beside `iron.py`.

**Not proposed:** joining `em2d` and `em3d` into one folder by physics. The kernels, meshes and unknowns differ, 36 of
the package's 92 modules would move for no shared line of code, and every user script imports from them.

## 3. Order of work

Each line is one or more releases; every release passes the unit and the reference tests, and its timing goes into
`PERFORMANCE.md`.

| Step | What | Moves a result? |
|---|---|---|
| A | **File moves only** (D60 step 2): `quench/`, `circuits/`, `conductors/` and `coils/` filled by moving functions and classes as they are. Old import paths keep working with a warning until the end of January 2027 (D68; "for two releases" before). One release | no |
| B | **The reader is emptied of physics and `roxie/` is dissolved** (D66): `RoxieCoil` and `RoxieMagnet` become `coils.Coil` and `coils.Magnet`, filled by `io.roxie.read_coil`; `_dynamics` becomes the constructor of the strand model from a coil; the pages go to `post/`. The old names warn until the end of January 2027 (D68) | no |
| C | **Linear algebra, once** (section 4, package 1) | at the level of solver tolerances |
| D | **Stepping, once** (package 2) | yes, three places, each stated before it is done |
| E | **Newton, once** (package 3) | yes, the cut rule |
| F | **Compression, once** (package 4) | at the level of the ACA tolerance |
| G | **The conductor interface** (D60 step 4, section 5): a formulation step, written down and agreed before code | — |
| H | **Couplings, once** (package 5), on top of G | yes |
| I | **Materials, once** (package 6), with the session that owns `materials/` | yes, where two fits of one quantity differ |
| J | Documentation (`docs/user/` by task, one page per conductor type). The project's name (D60 step 6) waits for the owner's consultation with CERN's stakeholders (D66); nothing in A to I depends on it, and nothing in them writes the package's name into a new place | no |

**State of steps A and B.** 0.121.0 moved whole modules: `quench/` (five modules), `circuits/` (one module split into
three), `conductors/tape_cables.py`, `coils/windings.py`. 0.122.0 dissolved `roxie/`: the reading is `io/roxie.py` and
`io/roxie_iron.py`, the coil and magnet objects are `coils/coil.py` (`Coil`, `Magnet`, with the construction of the
strand model, `_dynamics`), the cable description is `conductors/rutherford.py`, the pages are `post/roxie_view.py`;
and it moved `materials/sheet.py` to `conductors/sheet.py`, `materials/persistent.py` to `conductors/strand.py` (agreed
with the session that owns `materials/`) and `report.py` to `post/report.py`. Old paths and names warn through
`rebco_ai._moved` and are tested (`tests/unit/test_moved_modules.py`).

Departures from section 2, with the reason: the sheet laws are `conductors/sheet.py`, not `tape.py`, because a layer of
a Rutherford cable uses them too (D61); `em2d/fieldmap.py` stays in `em2d/`, because it evaluates the field model and
is no page or report; `Layup` stays in `materials/thermal.py` until it is joined with the cable average (dup. 37), so
that it moves once. Left for the conductor interface (step G): the cable network's functions in `em2d/strands.py`,
`CableLaw`, `current_sharing`, `miits`, `CableEnvelope`.

**State of steps C to J, and of the coil interface that follows them, at 0.122.62 (2026-12-31).** What each release did and measured is `ALGORITHMS.md`
section 10; this is the list of what is done and what is not, for the session that goes on.

| Step | Done | Not done, and why |
|---|---|---|
| C, linear solves | one GMRES (0.122.1); SuperLU in one place (0.122.2); one kept-preconditioner object with every model's rule as its options (0.122.3 to 0.122.7), three of the rules settled by measurement (baseline, continuation after a failure, the dense 3D solve replaced lazily); one frequency-domain solve, one equilibrated Schur block (0.122.8) | **ONE replacement rule**: the rules are options of one object, not one rule. Measured so far, they are not the same rule with different constants (dense 2D's budget against a ratio rule: 77 % more inverses). Measured at production size (`ALGORITHMS.md`, 0.122.47): lazy and no gate stay in `Model2D`; in `Model3D` the gate stays (a factorisation is worth 190 to 270 iterations at 25 000 unknowns, measured; without the gate a run spends four to five times what it saves), at once stays (lazily is 13 % fewer iterations on the pancake and 5 % more work on the racetrack), the heat model's judging stays (0.122.48). So the replacement rule is one object with each model's rule as its options, and the options that differ are measured to differ. Of the dense factorisations outside `linalg.factor` the volume's goes through `DenseFactor` (0.122.10, twice as fast by Cholesky); the dense 3D sheets' LU does not, by measurement (slower); the one-off solves stay. (0.122.46: the counted budget for the dense 3D solve measured and not taken, the same cost split differently, `Model3D._solve`; the volume conductor goes on from a failed solve like the others, and its step is NOT rejected, because a shorter step is a harder system there.) Last resort after a failed continuation: section "last resort" below |
| D, stepping | (0.122.12: the volume's step rule is an option of the sheet models' error-driven runs and gave a 10 to 60 times closer loss with transport current on small cases; a production case decides the default.) BDF coefficients once; `LTEController` with order 3 and the norms of the volume and of the strands; the volume's rule kept as an option by measurement; the striated sheet on unequal steps; every field run raises at the smallest step (0.122.9) | (0.122.45, the production case, `ALGORITHMS.md`: on the first ramp of the 14 T block coil the two rules lie on one curve of error against steps; the volume's follows the tolerance and rejects fewer steps, the sheets' is closer at the default tolerance; the default stays.) (0.122.46: **the run loop is one**, `linalg.runloop`: `Model2D.run`, `run_circuit`, `Model3D.run` and `HeatModel.run` hand it their proposal, their step and their books; all 635 runs of the unit suite take the same steps to the last bit.) (0.122.47: `VolumeModel.run` and `StrandDynamics.run_adaptive` are on it too, with the even landing rule, measured: the same steps without record times, up to 23 % fewer with them.) Not on it: `StriatedSheet.run` and `relax` and `StrandDynamics.run` (schedules of given steps: nothing is proposed or redone), `StrandQuench.advance` and `LumpedWindings.run` (given times, with events), `Lines.run` (meshes that change) |
| E, Newton | one line search; both cuts against Kc as a switch in both models, equal on every quench test (0.122.10); one stall rule that warns, and Kc(B) with its Jacobian term in 3D as an option (0.122.45) | (0.122.48: each model keeps its cut, measured: the share costs 25 % more Newton iterations on the 3D pancake; Kc(B)'s Jacobian term stays an option, 0.122.47.) (0.122.46: one Newton loop in `Model2D`, `_newton`, with the network's rows as its border, the same iterates bit for bit; a filament cell is a row of one filament, `striated._row_one`, results to 1e-12.) (0.122.47: one loop in `Model3D`, `_newton`, with the network as a border object, and one in the strand model with the drive, the series circuit and the network as its borders (dup. 26); the same iterates bit for bit.) What the borders do NOT share with the plain step is now visible as their flags and is each a measurement to come: in 3D the bordered step has no line search, no test for a residual at rounding, no Kc inside the iteration and no primal-dual path (ROADMAP N9), and its start-value search is an option (`net_start`, 12 to 19 % fewer Newton iterations on a strip; a pancake at production size is on the cluster); the strands' network takes no line search. Whether sheets and strands share a loop: no, the residuals and the unknowns differ (a strand is a dipole and a line current) |
| F, compression | the image-box helper once (0.122.10); one compiled ACA (`linalg.aca`) and one block partition (`linalg.hmat.partition`), bit for bit the old ones, with what they differed in as arguments (0.122.45); the cluster tree was one already (`linalg.hmat.cluster_tree`; the field's multipole tree is another object) | ONE guard against dead rows and ONE split order: each operator keeps its own until the production runs with the other (`REBCO_AI_ACA_GUARD`, `REBCO_AI_PARTITION_SPLIT`) are read. (0.122.46: one shifted near matrix, `em3d.compressed.shifted_near`; where the cut-off sits is an argument, decided by measurement: per pair for sheets, one for the mesh in the volume, whose near matrix is indefinite with the other rule.) |
| G, conductor interface | agreed by the owner (D70, 2026-12-28); step 1 of the note's section 3, the parallel law once (0.122.13); two type questions in one place (0.122.14); the `Tape` object, accepted by the sheet models (0.122.15); the `Strand` object (0.122.16), asked by the strand quench models and by `Coil.dynamics` (0.122.17); the cable's twist pitch, Rc, Ra stored with it (0.122.18); temperature as an argument of the strand model's step (0.122.19); the sheet quench models take the heat law from the tape (0.122.20); the tape cables as objects with their contact resistance, and the recipe for a further cable type (0.122.21); `Rutherford` and the base of strand cables (0.122.22); one test for a power law in both sheet models (0.122.23). **Step G is done** | — (one coupling of field and heat, one coupling of a network) |
| H, couplings | the hot spot from the enthalpy (0.122.24, dup. 36); a network's capacitors and inductors take the sheet models' BDF2 step, where they were 1.5 times their value (0.122.25, dup. 34); one loop for field and heat (0.122.26, dup. 32); the failed heat step measured and kept (0.122.28, dup. 33); iron inside a conductor's Newton measured, and the iron's Newton given the strands' kept factorisation (0.122.33, dup. 31) | none |
| I, materials | the sheets' copper in the registry under its own names, and a `source=` on `thermal.Copper`, `OhmicT.copper`, `Stabilised`; (0.122.30, D72); one default copper for tape and strand, k from the closed form and rho continued to zero field, and a warning from the rational k outside RRR 50 to 500 (0.122.31, D73); one mixture law, `thermal.Mixture`, with `Layup` and `CableLaw` as its constructors (0.122.32, dup. 37); one default heat capacity, NIST, for tape and strand (0.122.35, D74) | none |
| K, coil interface (`COIL_INTERFACE.md`, D75) | agreed by the owner (2026-12-29); step 1 of its section 3, `coils.CrossSection` as the base of `Coil` (0.122.36); step 2, the conductors' sixth answer `in_cross_section()` and `CrossSection.model()`, HTS14 and the tape stack through it equal to the hand-built benchmarks (0.122.37); step 3, `coils.Winding` on the paths `Pancake` and `Racetrack`, the two 3D benchmarks' models bit for bit (0.122.39); step 4 in part, `contact=`, `turn_length=` and `metric=` on `CrossSection` with `network()`, the two hand-built ladder cases bit for bit (0.122.40); of step 5, `Winding.cross_section()` (0.122.41); `Winding.heat()`, and step 6: the four benchmarks built through the objects, `docs/user/COILS.md` (0.122.42); of step 5, `Magnet` for several coils, a circuit per supply or a network of their windings, D76 (0.122.43); of step 4, `CrossSection.heat()` and `Magnet.heat()` (0.122.44); two coils with turn-to-turn contacts in one magnet (`circuits.Ladders`), tapes and round strands in one magnet one way (the strand coils as the tape model's applied field), a magnet of 3D windings (`coils.magnet3d.Magnet3D`), a `Stack` of tapes along a winding's path, heat across the narrow edges in 2D (`CrossSection.heat(edges=)`) (0.122.46); what 0.122.46 had built and not run verified in runs (a mirror image and the compressed operator in a magnet of 3D windings, the heat book of a stack and of such a magnet, a stack along a racetrack: nothing found wrong), the edge layer's heat capacity, a coil with contacts beside an insulated one (`TurnLadder(series=)`), a `circuits.Network` on top of ladders (`circuits.LadderNetwork`) (0.122.47) | **waiting for the owner:** 3D iron round a winding that carries a transport current (`Model3D(iron=)` refuses contacts and electrodes: their rows need the iron's vector potential, a formulation step); the strand model in the field of tapes (`StrandDynamics` takes no applied field: one way, or one coupled system). Built in 0.122.54 and 0.122.55: the paths `Straight`, `Spline`, `FlaredRacetrack`, `CantedCosTheta` (the last three with definitions that are not ROXIE's, to be confirmed; D80), joints between windings (a lap, a piece at one potential), Roebel, T2 and helical cables along a straight or spline path, 3D iron with a volume conductor; and everything that was built and not run is run. Not built: cos-theta coil ends (ROXIE's definition is needed, D80); two coils in one winding of a network in 3D; a joint that is a body of its own; a transposed cable wound as a pancake or racetrack; a hybrid magnet of tapes and strands as one Newton system (D77). |
| J, documentation | `docs/user/CONDUCTORS.md`, a section per conductor type with a tested example (0.122.27); `USAGE.md` (1250 lines by module) into seven pages by task, text and headings unchanged, with an index and a test of it (0.122.29) | the project's name waits for the owner (D66) |

**Last resort after a failed GMRES (dup. 9), as it stands and why it is left so.** Since 0.122.5 every model goes
on from the failed iterate once (`fgmres_continued`). What follows a second failure depends on what the model can
afford, and that is a property of the model, not an inconsistency: where the matrix is held dense or a whole
factorisation is cheap, an exact one is made and the system solved directly (dense `Model2D`, `Model3D` below the
compressed path, the lines, the heat model's retry with a new factorisation); where it is compressed, no exact
factorisation exists, so the inexact correction is returned, counted (`stats["gmres_failures"]`) and warned
about, and the Newton iteration and the step control answer it (`Model2D` and `Model3D` with `compress=`, the
striated sheet). The volume conductor went on with the inexact step until 0.122.46 (`on_fail="report"`); it now continues
once like the others, and its step control does NOT reject the step afterwards: measured, its solves get harder as the
step gets shorter (3 iterations at 0.1 s, 87 at 1e-7 s on a ball), so a step redone at half its length fails harder. One behaviour for all would either factorise a
compressed operator densely or throw away an exact solve that costs nothing.

A and B first, because they are safe and make the rest readable. C to F do not depend on the conductor interface and
can start at once after A. G is the one step that needs the owner before it is built.

## 4. Algorithms: one of each

Numbers are `ALGORITHMS.md` section 7. "Result" marks a change that can move a number beyond round-off.

**Package 1, linear solves** (dup. 10, 28, 12, 29, 7, 8, 9, 13, 30, 11, 39).
- One GMRES: `fgmres` takes complex vectors and a start value; the six calls of scipy's restarted GMRES go.
- One door to factorisations: `linalg.factor.factorize` takes an ordering, a permutation and a check of the solution;
  the some sixty direct calls of SuperLU and LAPACK outside `linalg/` go through it, the 2 x 2 and set-up solves excepted.
- One kept preconditioner with ONE replacement rule (count when new, drift 1.6, a rule on dt, the counted cost, one
  continuation after a failure) in place of the rules of `ALGORITHMS.md` section 4, with floors of 15, 40 and 60. Result: iteration counts.
- One block-diagonal preconditioner, one Schur-complement helper, one frequency-domain solve.
- To decide: what a model does after GMRES has failed twice (today: a direct solve, a dense Schur complement, or a
  warning and an inexact step, depending on the model).

**Package 2, stepping** (dup. 25, 2, 3, 35, 1).
- One function for the BDF coefficients (seven places today).
- One step controller: `LTEController` gains order 3, a norm relative to the run's largest state, a norm per block,
  the enthalpy, and a function that evaluates an old state on a new mesh. Then the inline controller of `VolumeModel`
  and the steppers of `Lines`, `StrandQuench.advance` and `LumpedWindings` go. Result: different constants.
- One run loop that the models hand a step function and their books, in place of five. Result, and to decide: at the
  smallest step `Model2D.run` and `HeatModel.run` accept a failed step today, `run_circuit` and `Model3D.run` raise.
  Proposed: raise everywhere, with the state saved.
- `StriatedSheet` gets variable-step BDF2. Result: it keeps second order through a change of step, which it loses now.

**Package 3, Newton** (dup. 19, 27, 5, 4, 20, 26, 6).
- One line search with the acceptance test as an argument (six today), one stall rule that warns.
- One cut of the update against Kc. Two rules exist for a law with a parallel conductance, the 2D one written in
  0.119.2 without looking at the 3D one. Both are measured on a 2D and a 3D quench case and one is kept. Result.
- One loop per model with the circuit border as an option; a cell is a row of one filament; the strands' two loops
  become one. Whether sheets and strands share the loop is decided with the conductor interface.
- Kc(B) inside Newton with its Jacobian term in 3D and in the striated sheet, or the reason why not, recorded. Result.

**Package 4, compression** (dup. 14, 15, 17, 18, 21, 24).
- One compiled ACA with the strongest of the three guards against dead rows; the kernels stay separate. Result at
  the level of the tolerance.
- One cluster tree and one block partition (four and three today); one shifted near matrix for preconditioners.

**Package 5, couplings** (dup. 32, 33, 36, 34, 31), after the conductor interface.
- One coupling of field and heat with the field model behind it, one treatment of a heat step that fails at the
  onset of a quench, the hot spot from the enthalpy. Result.
- One coupling of a network. Result: a sheet run with a network becomes second order in the network.
- One way to carry iron inside a conductor's Newton, chosen by a measurement on a sheet case.

**Package 6, materials** (dup. 37, 38): one registry of fits per quantity with the source in the name, no fit dropped
silently; one cable and layup average. `materials/` belongs to the fitting session: the plan is agreed with it, and
no Ic fit function is changed (D26).

**Kept on purpose** (dup. 16, 22, 23, 40 and parts of 4): a dense and a compressed version of every operator and a
host and a device version of every product, because the first of each pair is the reference the second is tested
against; the Python H-matrix for a metric of one's own; three field trees of different accuracy on one tree builder;
the residuals of 2D and 3D, of sheets and of strands, which are different discretisations; BDF3 for volumes only.

## 5. The conductor interface (to be agreed, not designed here)

**The written note is `CONDUCTOR_INTERFACE.md` (2026-12-28): the facts, a proposal and seven questions.**

What the models ask of a conductor today, read from the code:

| Asked by | Of a sheet (tape, cable layer) | Of a round strand |
|---|---|---|
| field model | Kc(Bt, Bn, T) and E(K, Kc) with its derivative | Jc(B, T), the filaments' magnetisation with its history, the interfilament time constant |
| cable | — (rows, striation: in the mesh) | the cable's network of crossing and adjacent resistances |
| heat model | a `Layup` average | a `CableLaw` average |
| quench | E K, current sharing in the stabiliser | E I, current sharing, MIITs |

The proposal for step G is one object per conductor type in `conductors/` that answers these four rows, so that a
model never asks which superconductor it holds. The open points belong to the owner and to a written note first:
whether a strand law and a sheet law share one signature, where the temperature enters, and how a cable that is
both (tapes in a Rutherford-like cable) is described.

## 6. What the owner was asked, and answered (D66, D67)

1. **The layout of section 2**, with `conductors/` and `quench/` as new folders and `em2d` / `em3d` kept: agreed.
2. **The reader:** no `roxie` folder of numerical code; the name on the reader of the file formats (`io/roxie.py`)
   and in post-processing (D66).
3. **Results may move** in packages 2, 3 and 5, each stated with its size in the release that makes it: agreed.
4. **One session at a time on `master`**, package by package, the using sessions on a tag: agreed.

## 7. No experience is lost for compactness (D67)

The owner, with the agreement: "over time you have gathered lots of experience with Newton and gmres
pre-conditioners. make sure that no experience is getting lost for the sake of compactness". Most of that experience
is not in the structure of the code but in its constants and exceptions: a floor of 60 iterations that became
max(60, 1.6 x when new) after 104 factorisations in 140 steps; a right-preconditioned GMRES because the left one
"reported six digits on updates that were wrong by their own size"; no restart, because a restart throws away the
directions that converge slowly; a preconditioner that is NOT refreshed with the resistive term; a line search that
stays out while the circuit's constraints are open; a share left in a matrix to keep it positive definite. A unified
routine that drops one of these is shorter and worse. So every change of packages 1 to 5 follows this procedure:

1. **Inventory before the change.** For the rules to be joined: every constant, every exception and every fallback,
   with the reason the code, the commit that introduced it, `KNOWN_ISSUES.md` and the parent repository's notes give,
   and the case it was found on. `ALGORITHMS.md` has the reasons the docstrings state; the commit messages and the
   release notes have the rest, and are read for it. "None stated" is looked up before it is accepted.
2. **Every case becomes a test of the one rule.** The case a rule was found on is run with the unified rule, and
   its cost (Newton iterations, GMRES iterations, factorisations, wall time) is compared with the old rule's and
   written into `PERFORMANCE.md`. Where the case was a run on private data or on the cluster, a small case with the
   same mechanism is built for the test, as for the 2 Kc cap of 0.119.2.
3. **A rule that still earns its place stays**, as an option of the one routine with its reason, not as a second
   routine. Where the unified rule does worse on a case than the rule it replaces, the old behaviour is that option
   and is the default there. A difference with no reason found and no case that shows it is removed, and the release
   note says so.
4. **The reasons move with the code.** The docstring of the unified routine carries, per constant and per exception,
   what it protects against and the measured numbers. `ALGORITHMS.md` is updated in the same commit, and keeps a
   section of rules that were tried and removed, with what replaced them.
5. **Negative results are kept too.** What was tried and did not help (lumping the far field into the diagonal, a
   coarse space on top of the near field, refreshing on the resistive term, a low-rank correction of the far field)
   goes into the same docstrings, so that it is not tried again.
6. **Two rules are not joined because they look alike.** Dup. 5 is the example: two cuts of the Newton update for
   one problem, written at different times; they are measured on the same cases before one is kept.
