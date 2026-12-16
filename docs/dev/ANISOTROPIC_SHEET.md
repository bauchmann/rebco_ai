# A striated tape as an anisotropic sheet with a filament cell: the formulation, for agreement

**Status: agreed by the owner on 2026-11-29 ("Yes, all six", DECISIONS D38), and a first build exists**
(`em3d.striated`, 0.70.0, experimental): cases A and B of section 7 are done and pass; section 10 says what was
built, what was found and what is still missing. Sections 1 to 9 are the proposal as it was agreed, with two
corrections marked where they apply.

**What it is validated for (2026-12-08, sections 22 to 24): the loss of a ramp; and, on one cable, the transverse
moment on the plateaus and its drift** (1 to 4 % and 1 % against the resolved model, within that reference's own
error). **Not (as written before 0.112.1; since found to be the plateau's step pattern, see the last section):
the loss on a plateau (+11 to 27 %), the first minute of a relaxation (9 % slow), the field
harmonics beyond the moment.** The coupling loss between filaments, 10 to 16 % low in section 23, is a matter of
the macro mesh at the tape's edges and of the reference's own mesh (section 25): use `striated.edge_columns`.

Background: section R2 of `homogenisation_corc_proposal_main.md` (shared notes of the coordinating session) and
`rebco_cable/docs/HOMOGENISATION.md`. Cable definitions and cable studies stay in `rebco_cable` (D24); what is
described here is a sheet law and a region type of `Model3D`, usable for any striated tape.

## 1. Why

A striated tape is filaments of width w_f separated by grooves of width g, period a = w_f + g (0.2 to 0.4 mm).
The resolved model meshes every filament and groove. On the cable project's design S (132 tapes, 5 filaments
each) that is 118 272 triangles, over a quarter of them groove needles 10 um wide, and it is the grooves and the
filament width that set the mesh, not the physics on the scale of the cable. The scale ratio is a over the
length on which the normal field changes along a tape (half a pitch, about 10 mm): 0.02 to 0.04.

## 2. The split

The resolved unknown is the stream function T on the tape, K = n x grad T. Local coordinates: s along the
filaments, y across. In the resolved solution T is nearly constant across a groove (no current flows along a
groove) and changes by the filament's net current I_f across a filament.

    T(s, y) = Tm(s, y) + Tc(s, y)

- **Tm, the macro part:** smooth; at the groove centres it equals T. Its currents are the smeared net current
  of the filaments, Km_s = -dTm/dy = I_f / a, and the current crossing from filament to filament,
  Km_y = dTm/ds. It carries the transport current, its distribution among the filaments, and the coupling
  currents.
- **Tc, the cell part:** zero at the groove centres. It is the redistribution of a filament's current inside its
  width: the filament's magnetisation at fixed net current.

The stream function is the normal magnetic moment per area. The cell mean Mc = <Tc> is therefore the moment
density of the filament magnetisation, and **the macro field sees Tm + Mc**: the field of a periodic row of
zero-net-current patterns decays over a distance a except for its mean moment.

## 3. The macro problem

Unknown: Tm at the nodes of a triangle mesh of the whole tape, with no groove meshed; the same weak form as now
(`Model3D`), with the tape's edges as boundaries as now.

    int (n x grad v) . E dS = - int v d/dt Bn[Tm + Mc] dS        for every test function v

Bn is the normal field of the applied field and of all sheets' Tm + Mc. The law is anisotropic:

    E_s = E0                       from the cell (section 4), a function of the HISTORY of (Km_s, Bm, Km_y)
    E_y = (R_g g / a) Km_y + E_y,fil      the groove in series with the filament

R_g is the groove's sheet resistance (as in the resolved model's Ohmic region). E_y,fil is the filament's own
resistance to a crossing current (section 5, point 3).

Mc enters the flux term only. It is known per element from the cell; it is projected to the nodes (a lumped
average), so that Tm + Mc is again a nodal stream function and the inductance operator, its compression and
the field evaluation for Kc(B) are used as they are. At an edge node of the tape the projected Mc is a line
current along the edge: the correct far field of the outermost filament's magnetisation.

## 4. The cell problem

One filament, -w_f/2 < y < w_f/2, in a periodic row of period a; the variation along s is neglected inside the
cell (that is the scale ratio of section 1). Unknowns: the current density along the filament K(y) at N_c points
(12 to 20) and the uniform E0.

    E(y) = E0 + y dBm_n/dt - d/dt a_c[K - Km_s](y),        E(y) = rho(|K|, B, T) K(y),      int K dy = a Km_s

(Corrected at the build: the note first had -y dBm_n/dt. With y = n x s and the macro field entering as
A_s = -Bm_n y, the sign is plus. The equations in the code's text are the ones that run.)

- Bm_n: the macro normal field at the cell (applied plus all sheets' Tm + Mc), taken uniform over the cell.
- a_c: the vector potential of the periodic row of the cell's fluctuation K - Km_s, kernel
  -(mu0 / 2 pi) ln |2 sin(pi (y - y') / a)|. Its normal field has zero mean over the cell, so nothing is counted
  twice: the mean is the macro's, the fluctuation the cell's.
- rho: the power law of the resolved model, with Kc(|B|, angle) at B = Bm + the cell's own normal field at y.

Returned to the macro model per element and step: E0; the moment density Mc = (1 / a) int y K dy; the
dissipation (1 / a) int E K dy (the cell average of the product, not the product of the averages); and the
derivatives of E0 and Mc with respect to Km_s and Bm_n for Newton.

The cell state K(y) is a history variable of the macro element. It is advanced with the macro step by the same
time integrator, inside the macro Newton iteration, and eliminated element by element (the cells do not couple
to each other except through the macro unknowns).

## 5. Choices I recommend, each of which could be made otherwise

1. **The macro field sees Tm + Mc** (section 2), not Tm alone. Without Mc the filament magnetisation would cost
   loss but screen nothing and give no moment: the field quality would miss it entirely.
2. **The cell is 1D and periodic for the inner filaments; the two edge filaments get a second kind of cell**, a
   row that ends on one side (the same equations with the kernel of a half-infinite row). With 5 filaments per
   tape, as in design S, two in five are edge filaments, so "periodic everywhere" would be wrong for 40 % of
   the conductor. *Alternative:* periodic everywhere and accept the error (R2 estimated 1/10 for 10 filaments).
3. **The crossing current enters the cell's law through |K|^2 = K(y)^2 + Km_y^2**, with Km_y uniform over the
   cell, and the filament adds E_y,fil = (1 / a) int rho dy Km_y. That is the resolved model's isotropic power
   law, kept. It makes a filament that carries a large crossing current lose critical current along itself, as
   it does in the resolved model near the ends of a tape. *Alternative:* neglect it (E_y purely ohmic), which is
   simpler and wrong only where Km_y approaches Kc.
4. **Kc in the cell takes the macro field vector plus the cell's own normal field.** At low field the
   filament's self field is not negligible beside the applied one, and the resolved model has it. D26 (raw or
   self-field-corrected fit) applies unchanged and is asked per run as now.
5. **Nested solution with exact elimination** (section 4): one small implicit solve per macro element per Newton
   iteration, compiled. *Alternative:* cell unknowns in the global vector, which changes nothing in the result
   and makes the preconditioner harder.
6. **Mc is lumped to the nodes.** *Alternative:* piecewise constant per element, whose field is a loop current
   around every element: singular, and it would need a new kernel.

## 6. What the model cannot do, by construction

- **Grooves that conduct well.** As R_g goes to zero the filaments act as one tape and the magnetisation is the
  full width's. The ansatz (Tc zero at every groove) does not contain that state. The model is for coupling time
  constants short against the cycle, or coupling currents small against Kc; the frequency response of section 7
  measures where it stops.
- **Superconducting bridges between filaments** (the SCSC samples with bridges): a bridge is a local
  superconducting path across a groove. Not in the first version.
- **Variation along the filament on the scale of a:** the ends of a tape, a notch, a defect. There the resolved
  model is the tool.
- **Fewer than about 5 filaments:** no separation between the cell and the tape.

## 7. Verification, in this order, against cases that exist

| # | Case | Reference | What it checks | Asked for |
|---|---|---|---|---|
| A | the cell alone: a periodic row of strips in a normal AC field, constant Kc | Mawatari's closed form for an array of strips (Phys. Rev. B 54 (1996) 13215: cited from memory, to be checked against the paper before it is used); for a/w_f large, Brandt's single strip | the cell's kernel and E-J solve | 1 % of the loss per cycle at 0.2 to 2 times the penetration field |
| B | one straight striated tape, 10 filaments, normal field AC and transport current | the resolved `Model3D` of the same tape (as ROADMAP B1, which the 2D solver confirms to 0.2 %) | the split, Mc in the field, edge cells | loss and moment over a cycle within 3 %; per-filament currents within 5 % of Ic |
| C | the SCSC benchmark, one layer of three tapes without bridges (`benchmarks/scsc`) | the resolved model: AC loss 1.3765e-3 J/m per cycle at 50 mT; coupling time constant and geometry factor from `em3d.ac` | the helical geometry and the coupling currents | hysteresis loss within 3 %; time constant within 10 % |
| D | design S, 3 layers, the first ramp of an HTS14 turn | the cable project's resolved run (13.408 J/m; `rebco_cable`, run there, D24) | a cable in a magnet's field, Kc(B, angle), transport current | loss within 5 % |

A and B are unit tests in this repository; C a reference test; D is the cable project's. If B fails its 3 % the
work stops there and the reason is reported before C is tried.

## 8. Cost, as an estimate only

One macro element per filament width across the tape is not needed: Tm is smooth, so 4 to 6 elements across a
tape of 5 to 10 filaments, and no needles. Design S would go from 118 272 triangles to roughly 15 000, each with a
cell of 16 unknowns solved locally. Not measured; the cell solves are the new cost and are local.

## 9. For the owner to agree

1. The split and that the macro field sees Tm + Mc (sections 2 and 3; choice 1).
2. Two kinds of cell, periodic and edge (choice 2), or periodic everywhere.
3. The crossing current inside the cell's law (choice 3), or a purely ohmic E_y.
4. The cell's own field in Kc (choice 4).
5. The limits of section 6 as the stated scope of a first version, bridges left out.
6. The verification cases and thresholds of section 7, and that B decides whether the work goes on.

## 10. The first build (0.70.0): what it is, what it found

`em3d.striated`: `FilamentCell` (geometry and kernels), `CellStates` (one compiled implicit step of every cell,
with the derivatives the macro Newton needs), `StriatedSheet` (the macro problem on a dense `Model3D`'s
operators). Implicit Euler; the macro unknowns and the cells' normal field are solved together by Newton with a
halving line search, the cells eliminated inside.

**Built as agreed:** the split and Tm + Mc in the field (1); two kinds of cell (2); the crossing current in the
cell's law and the filament's own resistance to it (3), without its cross terms in the Jacobian; nested solution
(5); Mc on the nodes (6).

**Corrections to the note, found while building:**
- **The edge cell is not "the kernel of a half-infinite row".** That kernel is not symmetric (the edge filament
  would see neighbours that are assumed to be in its own state, and they would not see it the same way), so the
  cell would have no energy. Built instead: the row's interaction energy counted on one side, which is half the
  periodic kernel plus half the isolated one (`FilamentCell(mix=0.5)`). It is what the measurements below prefer.
  Confirmed by the owner on 2026-11-30 (D38).
- **Mc on the nodes goes to zero at the rim** (the rim is not an unknown of the model), so the edge filaments'
  magnetisation is smeared over the edge element in the field. The moment must not be taken from that nodal form:
  it loses the edge filaments' share (17 % of the moment on six filaments). `StriatedSheet.moment` adds the
  cells' moments directly.

**Case A, the cell alone (unit test).** Loss of a filament in a normal AC field of amplitude mu0 Kc against the
2D solver: without neighbours 4e-5 apart; in an endless row 0.5 % from the 2D solver's rows of 11 and 21 strips
extrapolated in 1 / N (that reference is itself good to about 0.5 %). Mawatari's closed form was NOT used: I
could not check the formula against the paper, and the critical-state forms differ from a power law with n = 25
by the creep anyway (Brandt's strip: 6 % at this amplitude).

**Case B, a straight tape against the resolved model (unit tests).** Filaments of 0.3 mm, grooves of 20 um,
Kc = 2e4 A/m, n = 25, normal AC field, loss over 1.25 cycles; the macro mesh has one column per filament.

| Tape | macro / resolved triangles | Loss, macro / resolved | Other |
|---|---|---|---|
| endless, 6 filaments, amplitude mu0 Kc | 48 / 424 | 0.986 | groove values of T within 3 % |
| the same at 0.3 mu0 Kc; at 2.5 mu0 Kc (that one run with periodic edge cells) | | 1.004; 0.981 | |
| endless, 10 filaments; 3 filaments (that one run with periodic edge cells) | 80 / 712; 24 / 208 | 0.989; 0.997 | |
| endless, 6 filaments, edge cells periodic like the rest | | 0.988 (1.022 at 0.3 mu0 Kc) | |
| 6 mm long, 6 filaments, grooves 1e-6 ohm (coupled) | 288 / 2544 | 0.992 | moment 0.990 to 1.012 |
| the same, 1e-5 ohm | | 1.014 | moment 1.019 to 1.037 |
| the same, 1e-4 ohm (nearly decoupled) | | 1.021 | moment 1.036 |
| the same, 1e-2 ohm | | 1.023 | moment 1.036 to 1.038 |
| 1e-4 ohm, edge cells periodic like the rest | | 1.048 | |

Within the 3 % asked for in loss everywhere with the two kinds of cell. The moment is within 3 % where the
filaments are coupled and 3.6 to 3.8 % high where they are not.

**What is not right yet, plainly:**
- **The decoupled finite tape is not converged along its length:** 16 elements along give +4.0 % in loss and
  +5.8 % in moment, 24 give +2.1 % and +3.6 %; the time step and the resolved reference's own mesh change nothing.
  The suspect is the tape's ends, where a filament's magnetisation currents close and the cell knows no end. Not
  established. A tape of four filaments, 4 mm long, has its moment 7.7 % off.
- **Not built:** Kc(B, angle) (the critical current is a constant per triangle; choice 4, the cell's own field in
  Kc, is therefore not there either); compression (`compress=`), BDF2, step control, contacts, a run report;
  transport current has not been run; a macro mesh that does not follow the filaments (the tests have one column
  of triangles per filament, which is not the 4 to 6 elements across a tape that section 8 hopes for).
- **Not measured:** speed. On these meshes the dense macro solve and the cells take as long as the resolved
  model (3 s against 20 s on the finite tape, 5 s against 2 s on the endless one); the gain is in the unknowns,
  115 against 1196.

**Next, in the note's order:** Kc(B) with the cell's own field, then the macro model inside `Model3D` (compressed,
BDF2), then case C (the SCSC benchmark) as a reference test. Case C needs a helical mesh, where the macro mesh
cannot have one column per filament for free: the general element-to-cell assignment comes first.

## 11. Kc(B, angle) in the cell (0.74.0)

Choice 4 is built: `StriatedSheet(Kc=None)` takes the model's own law (one power law with a constant n) and
evaluates Kc at every element of every filament in the applied field, the field of all sheets (of Tm + Mc) and
the cell's own normal field (`CellStates.own_field`, from the cell's kernel; zero mean over a period). Kc is
held through a step and the step is solved again with Kc at the state it found, `kc_passes` times: the scheme
of passes `Model3D` had before Kc went inside its Newton iteration.

Against the resolved model with its self field, a Kim law (Kc0 = 2e4 A/m, alpha = 0.7, k = 0.3), six filaments,
loss over 1.25 cycles (at 0.25, 0.75 and 1.25 where three numbers are given):

| Tape, field scale B0 of the law, amplitude | Loss, macro / resolved | The same macro model with Kc held at Kc0 |
|---|---|---|
| endless, 20 mT, mu0 Kc0 | 0.987, 0.985, 0.984 | 1.075 |
| endless, 5 mT, mu0 Kc0 | 0.986, 0.983, 0.983 | 1.407 |
| endless, 5 mT, 0.3 mu0 Kc0 | 1.003 | 0.761 |
| endless, 5 mT, 2.5 mu0 Kc0 | 0.976, 0.981, 0.982 | 2.373 |
| 6 mm long, grooves 1e-4 ohm, 5 mT, mu0 Kc0 | 1.019, 1.022, 1.022; moment 1.034 | 1.515 |
| 6 mm long, 20 mT | 1.020; moment 1.034 | 1.171 |

Within 3 % in loss where a constant Kc is off by up to a factor of 2.4. One pass per step instead of two:
1.032, 0.998, 0.992 (the first quarter cycle is 3 % high); four passes: 0.988, 0.982, 0.981.

**Not in it:** Kc inside the Newton iteration (it is in passes); a law with a field-dependent n or a shunt; the
temperature; a critical-current fit of a real tape has not been run (the Kim law is a benchmark law).

**Next:** the macro model inside `Model3D` (compressed operators, BDF2), then the element-to-cell assignment on
a helical mesh and case C.

## 12. On a compressed model (0.75.0)

`StriatedSheet` on a `Model3D(compress=...)` holds no matrix: the inductance, the normal field at the centroids
(the model's field evaluation) and the cells' moments on the nodes (a sparse solve) are products. The Newton
system on the macro unknowns and the cells' field goes to flexible GMRES, its rows scaled by the residuals' own
scales, preconditioned by the model's near inductance with the law's tangent (a sparse LU, kept across steps)
and by the identity on the cells' field. One product costs one product with the inductance and one field
evaluation.

The finite tape of six filaments, 50 steps: the same loss, moment and state as the dense path to 3e-9, 3e-11
and 3e-11 (with a Kim law 7e-9, 1e-8, 1e-6); 6.4 GMRES iterations per Newton system (6.0 with the Kim law), one
factorisation, no failure.

**Still the first build's:** implicit Euler at a fixed step; the macro model is a class beside `Model3D`, not a
region type inside it (no contacts, no volume, no pd Newton, no run report). Not measured on a mesh large enough
for the compression to matter.

## 13. Second order in time (0.76.0)

`StriatedSheet(scheme="bdf2")`. A BDF2 step at a fixed step is an implicit Euler step of 2 dt / 3 from the state
(4 old - older) / 3 of everything that is differentiated: the flux of the macro part and the cells' moments, the
applied field, the cells' vector potential and their normal field. So the cell and the macro solve are the Euler
ones, called with other history. The first step is Euler. The loss is booked by the trapezoid rule (Euler's own
book, dt times the power at the end of the step, is first order whatever the scheme).

The finite tape of six filaments with grooves of 1e-5 ohm to t = 0.75, against BDF2 at 400 steps per cycle:

| Steps per cycle | Euler: loss, moment | BDF2: loss, moment |
|---|---|---|
| 50 | -8.5e-3, -6.1e-3 | +3.1e-3, -5.9e-2 |
| 100 | -4.9e-3, +2.3e-2 | +1.2e-5, -4.0e-4 |
| 200 | -2.5e-3, +1.1e-2 | -1.1e-4, -9.7e-5 |
| 400 | -1.2e-3, +5.7e-3 | reference |

BDF2 at 100 steps per cycle is closer than Euler at 400. At 50 it is not usable for the moment (6 % off: the
penetration front crosses more than an element of the cell per step).

**Not built:** a variable step (the history combination above is for equal steps; with another step the scheme
falls back to Euler for that step), step control by an error estimate, and so everything `Model3D.run` does
around its steps (breakpoints, records, a report).

## 14. A macro mesh that does not follow the filaments, and case C (0.77.0)

**The cells of a coarse mesh.** `striated.cells_across(across, width, tape_width, wf, g)`: a macro triangle's cell
stands for the filaments its column covers. Columns of inner filaments get the periodic kernel; a column that
reaches into the outermost period gets the blend 1 - share / 2 (an edge filament alone: 0.5).
`helical_tapes` now returns where each triangle sits across its tape (`info["across"]`, `info["across_width"]`).

Straight tape of ten filaments of 184 um with grooves of 17 um (the SCSC tape), loss macro / resolved:

| Macro columns across | endless | 6 mm long, 1e-4 ohm: loss, moment | 6 mm long, 1e-6 ohm: loss, moment |
|---|---|---|---|
| 10 (one per filament) | 0.985 | 1.024, 1.036 | 0.995, 1.012 |
| 8, graded | 0.982 | 1.022, 1.037 | 0.992, 1.015 |
| 6, graded | 0.982 | 1.025, 1.036 | 0.974, 1.004 |
| 5 | 0.994 | 1.022, 1.035 | 0.964, 0.949 |
| 5, graded | 0.989 | 1.025, 1.036 | 0.958, 0.997 |
| 4, graded | 0.980 | 1.025, 1.036 | 0.956, 0.981 |
| 3 | 0.988 | 1.017, 1.035 | **0.861, 0.841** |

Where the filaments are decoupled the macro mesh hardly matters: three columns for ten filaments are as good as
ten. Where the grooves conduct well the tape screens as a whole and the macro mesh must resolve that current
across the width, as the mesh of any tape must: five columns are 4 % low, three 14 %.

**Case C, the SCSC cable** (one layer of three tapes of ten filaments on a 3 mm core, pitch 9.48 mm, grooves
2.6e-3 ohm, 50 mT at 65.44 Hz, one period with three images each way): `docs/dev/profile_3d/striated_scsc.py`,
and `tests/reference/test_striated_scsc.py`. The resolved benchmark: 14 112 triangles, 1.3765e-3 J/m per cycle,
617 to 683 s on four cores of a batch node.

| Macro mesh | Triangles, unknowns | Loss J/m per cycle | against resolved | Run (M3 Max, dense) |
|---|---|---|---|---|
| 5 columns, 48 along, Euler at 160 steps | 1440, 576 | 1.3341e-3 | -3.1 % | 36 s |
| the same, BDF2 | | 1.3401e-3 | **-2.6 %** | 33 s |
| BDF2, 320 steps per cycle | | 1.3394e-3 | -2.7 % | |
| BDF2, 96 along | 2880, 1152 | 1.3415e-3 | -2.5 % | 192 s |
| BDF2, 8 columns | 2304, 1008 | 1.3556e-3 | -1.5 % | 123 s |
| BDF2, 10 columns | 2880, 1296 | 1.3596e-3 | -1.2 % | 227 s |

Within the 3 % asked for with BDF2 at every mesh; Euler's own book of the loss is 3.1 % low at 160 steps (the
resolved number is a trapezoid sum). The loss rises towards the resolved one with the columns across.
**The coupling time constant of case C** (asked to 10 %) was not done in 0.77.0: the macro model has no
small-signal frequency response (`em3d.ac`). Done in the time domain in 0.103.1: section 23 (-4 %, with 16 % too
little coupling loss).

The dense macro model at 1296 unknowns takes 227 s: its Newton matrix on (unknowns + triangles) is factorised
densely at every iteration. That, not the cells, is the cost; the compressed path of section 12 is the remedy
and has not been timed on this case.

**Case D is the cable project's** (three layers of its design S, the first ramp of an HTS14 turn, 13.408 J/m
resolved; within 5 %). What it needs and does not have yet: `helical_layers` reporting `across` as
`helical_tapes` does; Kc from a real tape's fit (the law must be one power law with a constant n); transport
current, which has never been run with a cell.

## 15. Towards case D: layers, transport current, and where transport is weak (0.79.0)

For the cable project's case D (three layers of its design S; it needs, by its own account, (a) the across
coordinate from `helical_layers` and (b) transport current, then (c) a field with a gradient).

- **(a) done:** `helical_layers` returns `across` and `across_width` per triangle.
- **(b) runs:** `StriatedSheet.run(B, t_end, dt, currents=...)` sets the model's terminals as `Model3D` does. Two
  things had to be changed for it: the Newton iteration's stopping test (on a current plateau with filaments near
  saturation the resistive term is the same in every cell and only its differences count, so the residual stops
  falling at about 4e-8 of its terms; such a step is now accepted and counted in `stats["stalled"]`), and the
  cells' own tolerance (1e-12 of their terms instead of 1e-10).
- **(b) is the model's weakest result so far.** Endless tape of six filaments whose grooves let the current share
  inductively, ramp to a fraction of Ic, against the resolved tape:

  | | filament currents, macro | resolved | loss at the end of the ramp, macro / resolved | after half a unit of plateau |
  |---|---|---|---|---|
  | 0.6 Ic | 4.81 / 3.31 / 2.68 A | 5.05 / 3.14 / 2.61 A | 1.21 | 1.10 |
  | 0.9 Ic | | | 1.08 | 1.25 |

  The currents are within 5 %; the loss is 8 to 25 % high. It is not the discretisation (cells of 16 and 32
  elements: the same to 3e-4; the resolved tape with 8, 16, 32 elements per filament: the same to 2e-3) and not
  the edge cell's kernel (blend 0 to 1: 1.17 to 1.24). **My first reading, not established, and one of two
  hypotheses now (section 16):** with transport current
  neighbouring filaments carry very different net currents (5.1, 3.1, 2.6 A) and their profiles are one-sided,
  while a cell assumes that its neighbours are in its own state. In a field the neighbours ARE alike, which is
  why the magnetisation cases are within 3 %. A power law with n = 25 turns 5 % in a current into tens of percent
  in a loss.
- **What this means for case D:** without transport current the model should do as on case C. With the transport
  share the 5 % asked for is not to be expected from this build if the filaments share current as unevenly as
  here; in a twisted cable with the tapes joined at the ends the sharing may be far more even, and the cable
  project's run will say. An improvement would have to give a cell its neighbours' net currents (the macro
  current's gradient across the tape) as a further input: a formulation step, to be proposed before it is built.
- **(c) not built:** `run` takes a uniform B(t).

## 16. Transport current: what is known, two hypotheses, and what I propose to try (for agreement)

**Status: a proposal. Nothing of it is built.** Section 15 has the measurement: on an endless tape of six
filaments that share current inductively, the filaments' net currents are within 5 % of the resolved tape's and
the loss is 8 to 25 % high.

**What is ruled out** (measured): the cell's resolution, the resolved reference's resolution, the edge cell's
kernel.

**A test that cannot be made, and why.** The obvious check, a cell alone carrying transport current against the
2D solver's rows of strips with equal currents, is not a test of the cell. A cell holds the fluctuation K - Km
only; the net current's own field is the macro model's. Run alone with a prescribed Km, the periodic cell loses
8.0e-9 J/m in a ramp to 0.6 Ic where the 2D solver's rows of 5, 11 and 21 strips lose 4.4e-7, 5.5e-7 and 6.2e-7
per strip, rising with the number of strips: a finite row is a wide tape whose own field crowds the current at
its ends, and that field grows with the row. An endless row with equal currents has no such field, and nothing
finite converges to it. So transport can only be tested with the macro model attached, as in section 15.

**Two hypotheses for the 8 to 25 %. I cannot tell them apart from what has been run.**
- **H1, the macro field is not uniform across a filament.** The cell takes the macro normal field as one number
  per triangle (A = -Bn y). With transport current the tape's own field is that of a strip carrying a net
  current: it changes sign across the tape and is steep at the edges, so across an edge filament it varies by
  much of its own size. In a magnetisation case the tape-level field is steep too, and those cases are within
  3 %, which speaks against H1 being the whole story; but there the loss is carried by the filaments'
  magnetisation, here by the fronts of the net current at the filaments' edges.
- **H2, the neighbours are not alike.** The cell's kernel is that of a row whose members are all in the cell's
  own state. With transport current neighbouring filaments carry 5.1, 3.1 and 2.6 A, and their profiles are
  one-sided in opposite senses on the two halves of the tape.

**What I propose, in this order, each as an experiment with a stated outcome:**
1. **E1 for H1: the macro field's slope across the cell as a second input** (A = -Bn y - Bn' y^2 / 2, with Bn'
   from the macro field of the neighbouring columns, not from within the cell, where the smeared currents' own
   steps would be counted twice). One more number per triangle, one more term in the cell. If the transport
   loss comes within 5 % and the magnetisation cases stay within 3 %, it is kept. Cost: small.
2. **E2 for H2, only if E1 does not do it: the neighbouring columns' net currents as inputs of the cell**, their
   excess over the cell's own treated as that much more of the neighbour's own profile. This couples cells
   across the tape through the macro unknowns only; the cells stay local. It needs a kernel between a cell and
   its two neighbours with unequal weights, which is new.
3. **Not proposed:** solving the filaments of a cross-section together at every station along the tape. It is
   the resolved model across the width, and gives up what the cell is for.

**The measure for both:** the endless tape of section 15 at 0.6 and 0.9 Ic (loss at the end of the ramp and
after the plateau, filament currents), with the six magnetisation cases of sections 10, 11 and 14 as the check
that nothing else moves; then the cable project's case D with and without the transport share, whose
difference (1.908 J/m resolved) is the number that isolates transport.

**For the owner to agree:** that E1 is tried first as described, and E2 only on a written result of E1.

## 17. Case D, run by the cable project on 0.80.0 (2026-11-30; its numbers)

Three layers of its design S (18 tapes of five filaments, joined at the ends), the first ramp of an HTS14 turn in
a uniform field to 13.44 T, 120 BDF2 steps, a Fleiter law at 20 K with the self field. Macro mesh: five columns
per tape, 5760 triangles, 2321 unknowns, compressed; the resolved model has 16 128 triangles.

| | resolved | sheet with cells | |
|---|---|---|---|
| **without transport current**, loss at the end of the ramp | 10.602 J/m | 10.619 J/m | **+0.16 %** (asked 5 %) |
| the same along the ramp, at 111 / 334 / 667 / 1000 s | 1.864 / 5.030 / 7.624 / 9.303 | 1.825 / 4.982 / 7.593 / 9.296 | -2.1 / -1.0 / -0.4 / -0.1 % |
| **with the transport share** (3955 A at the end) | 12.510 J/m | 30.652 J/m | **+145 %** |
| the transport part alone (with minus without) | 1.908 J/m | 20.03 J/m | 10.5 times |

The sheet's run without transport took 352 s on four threads with a peak of 0.67 GB.

- **Case D passes without transport current and fails with it, by a factor of ten in the transport part.** That is
  far beyond the 8 to 25 % of section 15. The excess starts near the middle of the ramp and grows as the current
  rises and Kc falls with the field; in the resolved run the transport adds almost nothing until late.
- **Not reproduced here and not understood.** With n = 30 a factor of ten is a 10 % error in a current against its
  critical current, so it may be the weakness of section 15 on a case that runs closer to Ic, or the sharing of
  the terminal current among the eighteen joined tapes being different in the sheet. Which, is not known; the
  cable project has been asked for the strand currents, the filament currents of one tape and the largest
  |K| / Kc of both runs.
- **Until this is understood the sheet is not to be used with transport current.** The experiments of section 16
  stand, but a reproduction on a small helical case comes first.
- The moment the cable project read as 40 % high was a comparison of two different quantities (the resolved
  model's record counts an endless filament's magnetisation at half); `StriatedSheet.moment(periodic_axis=)` is
  the one to compare with `moment_periodic` (0.81.0). Its x component, 2 to 4 times low, is not explained.

## 18. The failure of case D with transport current was a wrong filament direction on helical meshes (0.86.0)

**What I had wrong.** Sections 15 to 17 looked for the cause in the cell (unequal neighbours, a macro field that
is not uniform across a filament) and in the sharing between tapes. It was none of these. `StriatedSheet` took
the filaments' direction per triangle as it was handed in, and for a helical tape that was the helix's analytic
tangent at the triangle's centroid. A flat triangle carries a current that depends only on the coordinate across
the tape along its mesh line, which on a helix is another direction by 0.3 to 0.6 degrees (24 elements per
turn). So half a percent to one percent of every transport current counted as crossing the filaments and paid
the grooves' resistance. Without transport current the macro currents are small and the error is not seen
(cases C and D without transport: -2.6 % and +0.16 %); on straight tapes the two directions are the same, which
is why none of my tests had it.

**How it was found.** The cable project's diagnostics showed the filaments' currents inside a tape roughly right
and the maxima of |K| / Kc equal in both models, which excluded an overload. Three straight tapes joined at the
ends shared the current alike in both models (22.4 / 9.1 / 22.4 A), in the fast and in the slow regime. Two
helical layers then reproduced it in a minute: equal layer currents in both models, the sheet's loss 650 times
the resolved one with transport current alone and equal to 0.2 % without it.

**The fix.** `striated.filament_direction(mesh, direction)`: per triangle the unit vector of its edge nearest to
the given direction (within 0.3 rad), which is the direction the mesh can carry. `StriatedSheet` uses it by
default (`snap=True`). A fast unit test pins the defect on the geometry alone.

**Two helical layers of three tapes, five filaments each, joined at the ends; a transverse field to 5 mu0 Kc and
the transport current to 0.6 Ic together in 100 s** (J per period, at half the ramp and at its end):

| | half the ramp | end of the ramp |
|---|---|---|
| resolved, 8 elements per filament (12 672 triangles) | 1.4513e-5 | 3.7922e-5 |
| resolved, 2 elements per filament (4032 triangles) | 1.4061e-5 (-3 %) | 3.0964e-5 (**-18 %**) |
| sheet until 0.85.0 | 6.57e-5 | 4.43e-4 |
| sheet now (1440 triangles) | 1.4510e-5 (-0.02 %) | 3.8717e-5 (+2.1 %) |
| the same without transport current: resolved 8 / resolved 2 / sheet | 1.2863e-5 / 1.2710e-5 / 1.2888e-5 | 2.8201e-5 / 2.7962e-5 / 2.8239e-5 |
| transport current alone, no field: resolved 2 / sheet now | 5.8e-10 / 6.6e-8 | 6.27e-7 / 1.07e-6 |

- **With the field, the sheet is within 2.1 % of the resolved model that has eight elements per filament.**
- **A resolved model with two elements per filament loses 18 % of the loss when there is transport current**,
  and 1 % without. The cable project's references for case D have two. Its 12.510 J/m with transport is
  therefore itself in question, and the comparison must be redone against a finer reference before the sheet is
  judged on it.
- **Still weak: transport current with no field at all.** There the loss is tiny (1e-6 against 4e-5) and the
  sheet has 1.7 times the resolved model's at the end and far more at half the ramp; on the straight endless
  tape of section 15 it was 8 to 25 % high. The hypotheses and experiments of section 16 are about this
  remainder only, and it is a small part of any case with a field.
- Section 17's "not to be used with transport current" is withdrawn for helical tapes in a field, from 0.86.0.

## 19. Case D on 0.86.0: it passes, and the sheet follows the refined references (cable project, 2026-11-30)

The cable project's numbers, not re-run here. Three layers of its design S, the first ramp of an HTS14 turn in a
uniform field to 13.44 T; the sheet has 2321 unknowns, the resolved model 2, 4 or 8 elements per filament (8 only
to 500 s). Loss in J/m as with transport / without / the transport part; the layers' mean strand currents in A.

| Time | sheet, 0.86.0 | resolved, 8 per filament | resolved, 4 | resolved, 2 |
|---|---|---|---|---|
| 500 s | 6.504 / 6.465 / 0.040 (76 / 122 / 49) | 6.486 / 6.449 / 0.037 (74 / 122 / 51) | 6.541 / 6.479 / 0.062 (75 / 122 / 50) | 6.616 / 6.506 / 0.110 (75 / 120 / 52) |
| 1000.5 s | 9.682 / 9.296 / 0.386 (130 / 236 / 128) | not run | 9.568 / 9.283 / 0.285 (150 / 237 / 108) | 9.513 / 9.303 / 0.210 (178 / 243 / 73) |
| 1334 s | 12.782 / 10.620 / 2.162 (194 / 273 / 192) | not run | 12.607 / 10.588 / 2.019 (196 / 275 / 189) | 12.510 / 10.602 / 1.908 (244 / 275 / 140) |

- **Case D passes:** at the end of the ramp +1.4 % with transport current against the resolved model with four
  elements per filament (+2.2 % against two), +0.29 % without (asked 5 %).
- **The transport part alone** is +7 % against four elements per filament at the end and +6 % against eight at
  500 s. The resolved transport part is not converged in its own mesh (at 500 s it halves with each doubling of
  the elements; at 1000 s it rises by 36 % from two to four), so whether the 7 % is the sheet's or the
  reference's is open until eight elements per filament have been run over the whole ramp.
- **The split of the current between the layers** in the resolved model moves towards the sheet's as its mesh
  is refined: the outer layer at 1000 s carries 73 A at two elements per filament, 108 A at four, and 128 A in
  the sheet; at the end of the ramp the sheet and four elements agree to 1.5 %. The "screened outer layer" of the
  first reference was the coarse mesh.
- The sheet's runs: 863 s with transport current (1086 Newton iterations, 23 392 GMRES), 278 s without, on a
  laptop.
- The factor of ten of section 17 was the direction error of section 18 and is gone.

## 20. Case D against eight elements per filament over the whole ramp (cable project, 2026-11-30)

The run asked for in section 19, the cable project's numbers: the resolved model with 8 elements per filament
(50 688 triangles, 24 785 unknowns, about three hours a run), against the sheet of 0.86.0 (2321 unknowns).

| Time | | resolved, 2 | 4 | 8 | sheet |
|---|---|---|---|---|---|
| 1000.5 s | transport part, J/m | 0.210 | 0.285 | 0.377 | 0.386 (+2.4 % against 8) |
| 1000.5 s | layers, A | 178 / 243 / 73 | 150 / 237 / 108 | 137 / 236 / 121 | 130 / 236 / 128 |
| 1334 s | with transport, J/m | 12.510 | 12.607 | 12.658 | 12.782 (+1.0 %) |
| 1334 s | without, J/m | 10.602 | 10.588 | 10.561 | 10.620 (+0.55 %) |
| 1334 s | transport part, J/m | 1.908 | 2.019 | 2.097 | 2.162 (+3.1 %) |
| 1334 s | layers, A | 244 / 275 / 140 | 196 / 275 / 189 | 193 / 275 / 192 | 194 / 273 / 192 |

- **The 7 % of section 19 was mostly the reference's:** against eight elements per filament the sheet's transport
  part is +3.1 % at the end of the ramp and +2.4 % at 1000 s, and the split between the layers agrees to 0.7 %.
- The resolved transport part is still rising with its mesh (1.908, 2.019, 2.097: steps of 0.111 and 0.078); a
  geometric extrapolation gives about 2.28, so the sheet lies between eight elements and that limit.
- With transport current the sheet is +1.0 % in the total; without, +0.55 %. Case D asked 5 %.


## 21. The same case over the whole cycle: the sheet holds it to about 1 % (cable project, 2026-12-07)

Reported by the cable project (its commit 8564d6a, `docs/TOOLKIT_REQUESTS.md`); the runs are its own and were
not repeated here. The case of section 20 (three layers, transport current on, uniform field to 13.44 T), now
over the benchmark cycle of two ramps up and down. Resolved at 8 elements per filament: 24 785 unknowns, 571
steps, toolkit 0.95.0. Sheet: 5 columns, 2321 unknowns, toolkit 0.91.0.

| J/m | resolved, 2 per filament | 8 | sheet |
|---|---|---|---|
| ramp 1 up | 12.52 | 12.66 | 12.78 (+1.0 % against 8) |
| ramp 1 down | 7.94 | 8.69 | 8.74 (+0.6 %) |
| ramp 2 up | 7.82 | 8.49 | 8.52 (+0.4 %) |
| ramp 2 down | 7.94 | 8.69 | 8.74 (+0.6 %) |
| cycle 2 | 16.98 | 17.95 | 18.14 (+1.0 %) |

- **The sheet is within 1 % on every ramp and on the settled cycle.** An earlier comparison had it +9 to 10 % on
  the later ramps and +6.8 % on cycle 2: that was against two elements per filament, and the error was the
  reference's. Two per filament are 1 % low on the first ramp but 8.5 to 9.5 % low on every later one, where the
  transport current redistributes between the layers. The warning of section 20 (check the reference's
  resolution) is stronger over a cycle than on a first ramp.
- **Still open, and not small in what it means (section 22):** on the plateaus the sheet is +11 to 13 % (flat
  tops) and +27 % (injection) against 8 per filament. They are 0.6 % of the cycle's loss, which is a statement
  about the loss and about nothing else. Eight per filament are not converged in the transport part
  either (section 20). Five layers have no refined reference (+8.7 % in cycle 2 against two per filament, with
  the same pattern per phase as three layers had).


## 22. What the sheet is validated for, and what it is not (owner, 2026-12-08)

The owner on the plateau numbers of section 21: "if plateau losses are relatively high, that means field errors
and field drifts are also not accurately described, and those really matter on the plateau, so should we take
that plateau error more seriously?" Yes.

- **Validated: the loss of a ramp.** +0.4 to 1.0 % against eight elements per filament on the cable project's case
  (three layers, transport current, uniform field to 13.44 T), -2.6 % on the SCSC cable at 50 mT.
- **Not validated: the loss on a plateau** (+11 to 13 % on the flat tops, +27 % at injection), **the drift of the
  magnetisation and of the field on a plateau, and field quality.** The loss on a plateau is what the currents
  dissipate while they relax, so an error of 11 to 27 % in it is an error of that order in how fast or how far
  they relax, and the field of those currents is the field error. "0.6 % of the cycle" weighs the plateaus by
  their share of the LOSS. For field quality the plateaus are where the magnet is used, and they weigh
  everything.
- What a plateau tests and a ramp does not: the decay of the coupling currents between filaments through the
  grooves (the coupling time constant), and the creep of the filaments' own currents with the macro field at
  rest. The first is section 23 (the time constant is right to 4 %; the amount of coupling loss is 10 to 16 %
  low). The second is being compared by the cable project (magnetisation and its drift
  on the plateaus, sheet against eight per filament): section 24, received the same day. The moment and its drift
  agree to 1 to 4 %; the loss on the plateaus stays 11 to 27 % high.

## 23. Case C, the coupling time constant: right to 4 %, with 10 to 16 % too little coupling loss (0.103.1)

The item of section 14 that was left open. The sheet has no frequency-domain form, so it is run in the time
domain: the SCSC cable in Bx = 0.15 mT sin(2 pi f t) at seven frequencies from 1.4 to 91 kHz, BDF2 at 160 steps
per cycle, the loss of the second cycle after a quarter period, fitted to a Debye curve
(`docs/dev/profile_3d/striated_scsc_tau.py`; `tests/reference/test_striated_scsc.py`). The reference is the
resolved model's small-signal response (`em3d.ac`, superconductors as perfect conductors): 14.0 us and a
geometry factor 4 mu0 Q_peak / B^2 of 3.61e-5 m^2 (the measurement: 14 us, on which the grooves' resistance is
calibrated, and 3.4e-5 m^2).

| Macro columns across a tape of 10 filaments | tau | against resolved | geometry factor | against resolved |
|---|---|---|---|---|
| 5 (7 frequencies) | 13.44 us | -4.0 % | 3.03e-5 m^2 | -16 % |
| 8 (3 frequencies about the peak) | 13.64 us | -2.6 % | 3.20e-5 m^2 | -11 % |
| 10, one per filament (3 frequencies) | 13.65 us | -2.5 % | 3.26e-5 m^2 | -10 % |

- **The time constant is within the 10 % asked, at every mesh.** The seven points lie on one Debye curve to
  0.3 %: the sheet has one coupling mode with the right decay rate.
- **The amount of coupling loss is 10 to 16 % low**, and it comes up only slowly with the columns across (the
  increments are 0.17e-5 from 5 to 8 columns and 0.06e-5 from 8 to 10): one column per filament is still 10 %
  low, so this is not only the macro mesh. It is not the time step (320 steps per cycle: 13.43 us, 3.02e-5), not
  the amplitude (0.3 mT: 13.44 us, 3.02e-5, so the loss goes as B^2 and the filaments' own loss plays no part),
  not the mesh along the tape (96 in place of 48: 13.45 us, 3.03e-5), and the second cycle is settled (the third
  differs by less than 1e-4 at the peak; the first by 0.3 %).
- **Not explained here; explained in section 25** (equal columns are first order at the edges, and the
  reference was not converged). The candidates named at the time, none of them tested then: the cell of an edge filament (the blend of the periodic and the
  isolated kernel, section 14), which is where the coupling currents of a tape turn; the macro sheet's current
  across the filaments being constant per macro triangle; and the reference's own mesh (four elements per
  filament; its geometry factor is 6 % above the measured one, its time constant is calibrated).
- **What this says about the plateaus (section 22), and what it does not.** The linear decay of the coupling
  currents between filaments is right to 4 %, so the +11 to 27 % of plateau loss on the cable project's cycle is
  not a wrong coupling time constant. Too little coupling current by 10 to 16 % has the opposite sign of that
  plateau error and does not explain it either. The plateau error is then in the filaments' own relaxation with
  the macro field at rest (the cell), or in how the two couple at large amplitude: that is what the cable
  project's comparison of the magnetisation and its drift will show. Until then section 22 stands.
- Cost: 32 s per frequency (two and a quarter cycles, 360 steps) on the dense macro model of 576 unknowns.

## 24. The moment on the plateaus and its drift: the sheet follows the resolved cable (cable project, 2026-12-08)

Reported by the cable project (its commit 79836c0, `docs/TOOLKIT_REQUESTS.md`, "The field on the plateaus"); the
runs are its own and were not repeated here. The case of sections 20 and 21 (three layers, transport current),
against eight elements per filament. The quantity is the transverse moment per length, which sets the field in
the aperture: `Model3D.moment_periodic(axis=2)` against `StriatedSheet.moment(periodic_axis=2)`.

| m_y | sheet against 8 per filament |
|---|---|
| injection plateau, at its start | +1.8 % (-1.416 against -1.391 A m) |
| its drift over 7200 s | +1.2 % (+0.396 against +0.392 A m): 28.0 % of the start against 28.1 % |
| in the first minute | the sheet relaxes up to 9 % more slowly, and has caught up by 1000 s |
| flat tops, at their start | +3 to +4 % |
| their drift | within 1 % |

- **The plateau loss error does not carry over to the moment or to its drift.** +11 to 27 % in loss, 1 to 4 % in
  the moment and 1 % in how far it drifts. This answers the owner's question of section 22 for this case and
  this quantity.
- **The reference is the limit of the comparison:** its static moment with transport current is not converged
  (0.091 / 0.134 / 0.147 at 2 / 4 / 8 elements per filament, limit about 0.154), so the sheet's +3 to 4 % is
  within the reference's own error. The RELATIVE relaxation is converged (79 % against 78 % over 600 s at 2
  against 8).
- **What it does not show.** One cable, one cycle. The moment is the dipole part of the cable's field: the higher
  harmonics, which are field quality in the narrow sense, were not compared. The first minute of a plateau is
  9 % slow. And the plateau loss itself is still 11 to 27 % high and unexplained (section 23 rules out the
  coupling time constant).
- The cable project notes that the record "m" of a run and `moment()` without the axis still invite the
  half-count on a periodic model (43 to 46 % apparent error): a warning, or the periodic moment in the trace of a
  model with periodic images, is a request to the toolkit and is not built.

## 25. The low coupling loss explained: equal columns are first order at the tape's edges, and the reference was not converged (0.104.0)

Section 23 left the sheet's coupling loss 10 to 16 % low against the resolved model and unexplained. Two causes,
both measured; neither is the cell of the edge filament.

**The reference.** The resolved model's small-signal response was quoted with four elements per filament. It
falls as the filaments are refined (same three frequencies as the sheet, 24 elements along a tape per pitch):

| Elements per filament | triangles | tau | geometry factor |
|---|---|---|---|
| 4 | 7056 | 13.81 us | 3.548e-5 m^2 |
| 8 | 12 816 | 13.54 us | 3.514e-5 |
| 16 | 24 336 | 13.40 us | 3.493e-5 |

The steps shrink by about 0.6, so the limit is near 13.3 us and 3.46e-5 m^2. (With 48 along: 13.90 us and 3.575e-5
at 4, 13.64 us and 3.539e-5 at 8. The 14.0 us and 3.61e-5 of section 23 are the fit over 13 frequencies at 4 per
filament.) So the groove resistance of the benchmark, calibrated to give the measured 14 us on the mesh with
four per filament, gives 13.3 us on a converged one: the calibration is 5 % mesh-dependent. It is NOT changed
here; that would move every published number of the benchmark and is the owner's call. (He decided the same day:
recalibrated in 0.105.0 to 2.475e-3 ohm, DECISIONS D47. The time constants of this section and of sections 14
and 23 are with the old 2.585e-3 and are 4.4 % lower than they are now; the geometry factors and every ratio of
sheet to resolved model are unchanged. With the canonical 13 frequencies and 48 along, the extrapolation is
13.40 us and 3.51e-5 m^2.)

**The sheet.** Against the reference at 16 per filament (13.40 us, 3.493e-5):

| Macro columns across a tape of 10 filaments | unknowns | tau | geometry factor |
|---|---|---|---|
| 5 equal | 288 | 13.40 us (0.0 %) | 3.000e-5 (-14.1 %) |
| 10 equal | 648 | 13.61 us (+1.5 %) | 3.238e-5 (-7.3 %) |
| 20 equal | 1368 | 13.60 us (+1.5 %) | 3.357e-5 (-3.9 %) |
| 5 equal and one of a / 4 at each edge | 432 | 13.42 us | 3.301e-5 (-5.5 %) |
| 11 graded: a / 8, a / 4, a / 2, a at each edge, 3 between (`edge_columns(interior=3)`) | 720 | 13.56 us (+1.2 %) | 3.395e-5 (-2.8 %) |
| 13 graded (`interior=5`) | 864 | 13.54 us (+1.0 %) | 3.418e-5 (-2.1 %) |

- **The error of equal columns halves when the columns double: first order in the column width**, 14 % x 5 /
  columns, and the limit is the reference's own (-2 to -3 % against 16 per filament, -1 to -2 % against its
  extrapolation). The time constant is right to 1.5 % at every mesh.
- **Where the first order comes from.** Two things change over a filament or two at a tape's edge, and equal
  columns of two filaments' width cannot follow them. Without the feedback of the filaments' magnetisation on
  the macro field the sheet OVERSHOOTS and keeps rising with the mesh (3.55e-5, 3.79e-5, 3.91e-5 at 5, 10, 20
  columns: the current that crosses the grooves is steepest at the edges). The feedback takes about 12 % off:
  the filaments' screening currents are, for the macro field, a current along each edge of the tape, whose field
  falls like 1 / distance and shields the outer filaments, where the coupling EMF is largest (a hand estimate
  gives 10 to 14 %). With the nodal projection of section 3 that edge current is spread over the edge column and
  sits closer to the interior than it is. Both are edge layers; both converge with columns that are narrow
  there. One thin column per edge alone is not enough (-5.5 %, whatever its width from a / 8 to a / 2): the
  layer is a few filaments deep.
- **What is built:** `striated.edge_columns(tape_width, a, interior)` gives the graded boundaries, and
  `helical_tapes(columns=...)` (and `helical_layers`) make the macro mesh with them. 11 graded columns do better
  than 20 equal ones with half the unknowns. No formulation changed.
- *Considered and not built:* the edge filament's magnetisation as a true line current on the rim, which the
  note's section 3 describes and the build never had (the rim is not an unknown of `Model3D`; it needs the
  inductance and the field of a line current against the sheet's functions). With graded columns the smeared
  current is within a / 8 of the rim, and what is left is the reference's own uncertainty; it is not worth a new
  operator now.
- **Does this explain the plateau loss of section 21 (+11 to 27 %)? Not shown, and the sign does not say.** The
  cable project's sheet has five equal columns on five filaments: one column per filament, the coarsest case
  at the edges (two of five filaments are edge filaments). Its ramps are right to 1 %, so whatever is wrong is
  specific to relaxation at constant field, where the currents near the edges of the tapes decay first. Too
  strong a shielding of the edges and too little crossing current are both edge errors of this mesh, but which
  way they move a relaxation loss was not derived and not run here. The test is cheap for the cable project:
  the same cycle with `columns=edge_columns(W, a, 3)`. Until that is run this is a candidate, not a finding.

## 26. Columns narrower than a filament: one filament, one drive (0.106.0)

**The defect, found by the cable project on 0.104.0.** With the graded columns of section 25 and the cable at
its transport current, Newton degrades along a ramp and stops: edge columns of a / 8 at 241 s of its first ramp,
a / 4 at 686 s, a / 2 at 1275 s; without transport current, and with one equal column per filament, it
converges. Reproduced here on two helical tapes of five filaments (field to 5 mu0 Kc and transport to 0.8 Ic in
20 steps): the first step fails.

**The cause.** Every macro triangle has a filament cell, and the cell is driven by the macro current density
of its own triangle, Km = dTm / dy there. That is the filament's net current over the period only if the
triangle is as wide as a filament. A column of an eighth of a period at a tape's edge has, under transport
current, a slope of Tm several times the filament's average: its cell is asked to carry more than Kc wf and
sits deep in the power law, with a Jacobian that Newton cannot follow. In the small-signal runs that validated
the graded columns nothing saturates, so it did not show.

**Built** (written first, as DECISIONS D46 asks; decision D48). The triangles of one station along a tape
whose columns are narrower than three quarters of a period and have their middle in the same filament are a
GROUP (`striated.filament_groups`; `helical_tapes` reports the station). Their cells take the group's
area-weighted mean of the macro current along the filaments, of the crossing current and of the change of the
normal field, and the group's mean Kc profile; the macro problem keeps every triangle's own test function. The
mean is self-adjoint in the area weight, so the power is still the sum over triangles of area x E0 x Km and
the Jacobian is that of the residual (dense and matrix-free). Triangles of wider columns are groups of one: for
a mesh with one column per filament nothing changes, to the last digit.

**Measured.**

| Case | each triangle by itself | groups |
|---|---|---|
| two tapes, 0.8 Ic, 9 graded columns | fails at the first step | 1.7363e-5 J; equal columns 1.7797e-5 (-2.4 %) |
| two layers of three tapes, 0.6 Ic, against 8 elements per filament resolved (half / end of the ramp) | equal columns: -0.02 % / +2.10 % | 11 graded columns: -1.87 % / +1.82 % |
| the same, equal columns with the two triangles of a column driven together (`narrower_than=1.01`) | | -0.66 % / +1.72 % |
| SCSC cable, small signal, 11 graded columns: tau, geometry factor against 16 per filament | +1.2 %, -2.8 % | +1.2 %, -3.2 % |

- With groups the graded mesh converges in as many Newton iterations as equal columns.
- On the transport case with a resolved reference no variant is closer than another within that reference's
  own 2 % (section 20): the graded mesh buys nothing there, as expected (its gain is the coupling loss between
  filaments, section 25). So grouping is asked for only where a column is narrower than a filament, and the
  default for one column per filament stays as it was.
- *Not built:* a per-filament cell STATE (one cell computed per group instead of one per triangle with equal
  drives). It would save the cells' time on graded meshes (three or four identical cells per edge filament); the
  cells are not the cost.
- Open: the cable project's cycle with graded columns and groups, which is the test of whether the edge error of
  section 25 is behind the plateau loss.

## 27. The plateau loss is NOT the edge error (cable project, 2026-12-08; its runs)

The test left open in sections 25 and 26, run by the cable project on 0.106.0 (its commit a62336a; not repeated
here): its cable of three layers over the whole cycle with transport current, 9 and 11 graded columns with
filament groups, against eight elements per filament.

| | 5 equal columns (0.91.0) | graded with groups (0.106.0) |
|---|---|---|
| flat-top loss | +11 to 13 % | +13 / +10 % |
| injection plateau loss | +27 % | +34 % |
| later ramps | +0.4 to 0.6 % | +0.1 to 0.2 % |
| cycle 2 | +1.0 % | +0.7 to 0.8 % |

- The groups work on a real cable: the full cycle converges in as many Newton iterations as equal columns (4886
  and 4902 against 4702).
- **The candidate of section 25 is ruled out:** resolving the tape's edges improves the ramps a little and
  leaves the plateaus where they were (injection is worse). The plateau loss error is something else.
- The moment and its drift move by a few per cent between 5, 9 and 11 columns (drift at injection +1.2, +2.5,
  -0.7 %), which is the size of the agreement of section 24.
- What is known about the error now: it is in the relaxation after a ramp, with transport current; the sheet
  relaxes up to 9 % more slowly in the first minute, has caught up by 1000 s, and yet dissipates 10 to 35 % more
  over the plateau. The reference's own flat-top loss moves by -40 % from two to eight elements per filament,
  so the reference may be part of it: a relaxation loss is the integral of a small, decaying power, and it has
  not been shown converged at eight.
- Not looked at here yet. The next thing to try is not on the sheet's side: the reference at sixteen per
  filament on one plateau, to know what the sheet is being compared with.

## The plateau loss explained: steps that double every second step (0.112.1, 2026-12-10)

The cable project showed that its resolved reference is converged on the first flat-top (1.5009, 1.5108, 1.5116
J/m at 2, 4, 8 per filament) and that the sheet has the reference's stored energy, moment, drift and time course
with 13 % more loss, all of it in the cells' book. Reproduced here on the six-filament endless tape (n = 30,
field ramp, a plateau of 1022 s from steps of 1 s, bdf2), with m equal steps before each doubling, against m = 32:

| m | plateau loss | moment's drift | power at the last step's end |
|---|---|---|---|
| 2 (the cable project's pattern) | +12.9 % | -2.9 % | +12.6 % |
| 4 | +3.4 % | -0.7 % | +3.1 % |
| 8 | +0.8 % | -0.16 % | +0.65 % |
| 16 | +0.16 % | -0.02 % | +0.10 % |

The state lags a little when the step doubles so often, and E K ~ K^(n + 1) turns that into n times as much in
the power, of which the trapezoid book is made. The rectangle book at m = 2 is 16 % low. So sections 21 and 22
measured the stepping of the sheet's plateau against a reference stepped with a growth of 1.3, not the sheet.
`StriatedSheet.relax` steps a plateau with m = 8. Confirmed by the cable project on its own cycle the same day: the sheet at 2, 4, 8, 16 per doubling gives 1.7047,
1.6093, 1.5779, 1.5689 J/m (limit about 1.565), and the reference, whose growth of 1.3 was about 2 % low, converges
at about 1.54 with a growth of 1.05. The sheet is then about +1.5 % on that plateau. The injection plateaus
(+27 to +35 %) are expected to come down the same way and have not been rerun.


## The step with new terminal currents: a tangent start (0.113.0, 2026-12-10)

**What went wrong.** The cable project's full cable (132 tapes in 21 layers, one terminal) stopped on the first
ramp with "no convergence in 80 iterations", the iterations per step rising over tens of steps before it. A small
case shows the same: two helical layers of two tapes with five filaments, all joined, n = 30, field to
5 mu0 Kc and current to 1.2 Ic in 20 steps (dense, 131 unknowns): 16, 17, 21, 31, 55 Newton iterations in the
first five steps, none that converges in the sixth.

**What it was not.** The Jacobian: against central differences of the residual it is right to 1e-9 in both blocks
at the failing state. Nor the answers of the cells to the crossing current, which the Jacobian did not have:
with them in (nine sensitivities per cell where there were four) the iteration counts are the same to the digit.

**What it was.** `_solve` started from the old macro state with the new terminal currents. The terminal's basis
function then carries the whole increment by itself, and the cells along it are driven to 1.5 times
Kc wf / a. From there Newton on a power law takes the first residual down by (1 - 1/n)^n = 1/e per iteration (18
iterations from 1.5 to below 1 at n = 30, measured 0.36 per iteration), and while it does, the second residual
(the cells' normal field) goes up and down by factors of 2 to 5. The acceptance test adds the two, each divided
by its own scale; once the first is small in that measure, the second's excursions refuse the full step, the step
is halved down to 1/64, and nothing moves. With the first residual alone as the test the same Newton converges in
22 iterations. With more tapes on one terminal the overshoot of the start grows with the increment, which is why
the full cable failed where three layers ran.

**The start now.** With sens, rho_y, Ky of the old state (old currents, new field) and v the change of the
terminal currents, solve J d = -(r + J_v v) and start from x_old + v + d: the old state's tangent answer to the
new currents. `_lin` is the Jacobian's action on a state that includes the terminals; the Krylov path uses it
for its products too. One linear solve per step; where the predicted residual is not finite the old start is
taken. On the small case: 2 to 5 iterations a step through 1.2 Ic, no step halved, the loss of the first five
steps 4.2112e-6 J as before. A later Kc pass starts from the state of the pass before it.

**The linear solves.** Every Newton correction was solved to 1e-7 by GMRES, where Newton's own error after the
iteration is 1e-2 to 1e-3 of the residual before it. Now the tolerance of a solve is 0.3 tol / f0 (the residual
it starts from), between 1e-7 and 1e-2 (`krylov["forcing"]`, `eta_max`); the predictor's solve to 1e-3. Same
Newton iterations, 1.8 to 2.1 times fewer GMRES iterations, the loss to 5e-9.

**What is left.** The acceptance test itself is as it was; a start that is far over the critical current for
another reason would meet it again. The cost of one linear solve on many stacked layers is the next step:
the cells' normal field is preconditioned by the identity, and GMRES takes 18 iterations on 3 layers and 42 on 21.

## The cells' normal field as an operator (0.114.0, 2026-12-10)

**The step.** The residual's second block and every Krylov product need n . B at the centroids of the state
x + P mc. Until 0.113.0 this was the model's sheet field (`SheetField.at_centroids`, a tree walked per target,
all three components) with the normal taken afterwards. Written as an operator on the nodal stream function
T = Q x it is

    Bn = sum over the images m of H_m T + n . C K(x)

    H_m[e, j] = mu0 / (4 pi) sum over the point sources s of the triangles around node j of
                (T_m c_s) . (q x n_e) / |q|^3,    q = x_e - (R_m y_s + t_m),   c_s = w_s A_f K_f(T_j = 1)

with C the sheet field's exact-minus-point correction of the near pairs, unchanged. The point sources are the
sheet field's own (one, three or six per triangle; a needle's along its median), so that C still corrects what
H holds. Each H_m is a rectangular H-matrix (rows: centroids; columns: nodes at the image's positions) by cross
approximation (`linalg.hmat.KernelHMatrix`).

**Why one H-matrix per image.** With periodic images a block that is far by its own positions can have an
adjacent image; a single partition judged on the identity image would hand such a block to the cross
approximation as smooth. Per image the admissibility is right, and the far images cost next to nothing (nine
layers, 7 images, tol 1e-5: 3, 5, 40, 310, 42, 4, 3 MB).

**Why the columns are nodes.** A node's stream function is a current loop: its far field falls off one power
faster than a triangle's current and one scalar matrix serves, where triangle currents would need three and
twice the columns. The terminals' basis functions, which are not local, enter through Q.

**What it changes.** The operator is the direct sum to the cross approximation's tolerance; the tree at 0.1 was
1e-4 off it. The residual and the Jacobian's action now use the same operator, so the Newton corrections are
those of the equations solved (215 Newton iterations against 240 on the three-layer run). Numbers: KNOWN_ISSUES
0.114.0, PERFORMANCE.md.

**Not done** (the first two done in 0.114.1). A compiled kernel for the build; float32 for the stored near blocks; the same operator for all
three components (the Kc passes); a preconditioner for the cells' field block.

## A group of columns is one filament: its macro current is held uniform (0.114.2, 2026-12-11)

**What I had wrong.** `groups=` (0.106.0) drove the cells of a group by the group's mean current and field and
gave every column of the group the same E0. I took that to be all a group needs. It leaves the macro unknowns
inside the group free: the differences of the stream function between the columns of one filament see M d/dt
and no resistance, because a uniform E0 has no curl across the group. The macro model therefore carried, inside
every filament, the current distribution of a perfect conductor on top of the cell's own, and that screened the
filament: the deviation from the group's mean was 57 to 69 % of the largest macro current on two helical
tapes, and the loss 7 to 35 % low on a straight tape (KNOWN_ISSUES 0.114.2 has the table).

**The step.** The cell is the filament's current distribution; the macro current of a group is one number. So
the macro equation gets, with groups,

    E_along = E0(group) + rho_w D Km,      D = 1 - r (r^T A r)^-1 r^T A   per group,      rho_w = within mu0 a / dt

with Km the triangles' macro current along the filaments, A their areas, and r = Gy u the current of the
stream function u that is the nodes' coordinate across the tape (least squares: grad u = y on every triangle).
D is the area-orthogonal projector onto what is not the group's uniform current, so the term is symmetric
positive semi-definite, takes nothing from a uniform current, and enters the Jacobian, its action and the
preconditioner as Gy^T A rho_w D Gy. On flat tapes r = 1 and D = 1 - Avg. `within` = 1e3 is a constraint in
effect: the loss is the same to 1e-4 from 20 to 2e5, and the term's own dissipation (rho_w |D Km|^2, falling as
1 / within) is not booked.

**Why r and not 1.** On a helix the two triangles of a column are not coplanar and the same stream function
gives them currents that differ by the faceting. Holding them to one number resists the transport current
itself.

**A second cause in the same test.** On a helix of 8 elements per turn with columns of an eighth of a filament
the triangles are 50 times longer than wide, their diagonal is 1.1 degrees from their long edge, and the given
direction (the analytic tangent) is 3 degrees off the chord: `filament_direction` took the diagonal on 32 of 288
triangles. Unheld, the group's free currents hid it; held, the loss was 20 times too high. The function warns
now, and the test uses 16 per turn. It also explains the "6.6 times too high" of ungrouped narrow columns in
0.113.0, which is withdrawn.

**What this does not touch.** Transport current in a field that does not saturate the filaments (sections 15
and 16): equal columns +3 to +20 %, held groups -22 to +25 %, no groups +27 to +71 % on the straight tape with
no field. Section 16's experiments E1 and E2 stand and are the next formulation step; with groups the macro
field's profile across a filament is available from the group's own columns, which is E1's input.

## The hold is per line across the tape, not per group (0.116.1, 2026-12-14)

The hold of the section before projected a triangle's current along the filaments onto its GROUP's uniform
current. On a column of two triangles the stream function gives the first triangle the current of the line
across the tape at the column's start and the second that of the line at its end. A group (station x filament)
has both triangles of every column, so one number per group set the filament's current equal on the two lines,
and the chain of stations made it constant along the tape: d(filament current)/ds = 0, no current enters or
leaves a grouped filament through the grooves. On the SCSC cable in the linear regime the coupling loss factor
was 2.298e-5 m^2 against 3.493e-5 resolved and the time constant 16.55 us against 13.99.

Dev now projects onto the uniform current of each HALF of a group: the triangles whose edge across the tape
(the edge most nearly along y) lies before their centroid along the filament, and those whose edge lies after
it. That is the space of one column per filament exactly: the stream function linear across the group on every
line, free from line to line. Measured: 14.31 us and 3.299e-5 (one column per edge filament, no groups: 14.25 us
and 3.233e-5). The straight tapes of the section before are unchanged. Unit test:
`test_a_groups_current_may_change_along_the_tape` (on the operator: a current uniform across and changing along
is not seen, 6e-9; one number per group sees 12 % of it).

## Transport current at low field: E1 tried, and where the error is (2026-12-14)

Section 16 proposed two experiments. Both were run as hooks that are NOT in the package (they did not earn
their place), on the endless straight tape of five filaments of the 0.114.2 table, five equal columns, no
field, transport to 0.6 Ic, up / down / up, against the resolved tape (8 and 16 elements per filament agree to
0.4 %).

| | loss up / down / up against resolved |
|---|---|
| the sheet as it is | +19.8 / +3.2 / +10.1 % |
| E1: the macro field's slope across the filament (from the neighbouring columns), interior columns only | +19.8 / +3.4 / +11.7 % |
| E1 with one-sided slopes in the edge columns too | +14.1 / +8.2 / +14.2 % |
| edge cells with the periodic kernel instead of mix 0.5 | +28.5 / +59.3 / +104 % |
| the exact potential of all macro columns' uniform currents across each filament (less mean and centroid slope), periodic kernel | +13.1 / +75.5 / +106 % |
| the same with the edge cells at mix 0.5 | +8.2 / +27.0 / +33.8 % |

**E1 is negative: H1 (a field that is not uniform across the filament) is not what is wrong.** Giving the cell
the exact non-uniform field of the smeared columns does not cure it either, and makes the later legs worse.

**Where the error is** (first ramp, per filament, resolved with 16 elements):

| filament | 1 (edge) | 2 | 3 (centre) | 4 | 5 (edge) |
|---|---|---|---|---|---|
| loss resolved (J) | 1.557e-9 | 6.7e-13 | 2.7e-13 | 6.7e-13 | 1.557e-9 |
| loss sheet (J) | 1.858e-9 | 4.7e-12 | 3.4e-13 | 4.7e-12 | 1.858e-9 |
| net current resolved (A) | 6.26 | 3.77 | 3.34 | 3.77 | 6.26 |
| net current sheet (A) | 6.03 | 3.93 | 3.48 | 3.93 | 6.03 |

All of the loss is in the two edge filaments, and the sheet has it 19 % high there with 3.7 % LESS current in
them. The profiles at the end of the ramp say why. The centre filament, whose neighbours are alike and whose
macro field is zero by symmetry, is right to 0.02 Kc at every element. In the resolved tape every filament has
current peaks of the transport's own sign at BOTH its edges (0.73 to 0.75 Kc beside every groove). In the sheet
the edge filament ends with a current of the OPPOSITE sign at its inner edge (+0.39 Kc where the resolved tape
has -0.75) and its neighbour likewise (+0.18 against -0.73): the cell answers the macro field at its centroid as
a uniform applied field, with a screening current, where in the tape the field at that edge is made by the
neighbour's own edge peak across the groove. The cell's kernel puts there an image of the cell itself, and an
edge filament (saturated over its outer two thirds) is not like its neighbour (0.5 Kc with two small peaks).
**This is H2: the neighbours are not alike, and it is their profiles, not their net currents, that differ.**

**A prototype that proved nothing.** Every filament given the exact 2D potential of the other filaments' actual
profiles at its station, taken from the step before (isolated kernel, no images): +13.7 / +43.4 / +3.7 %, with
every step stalled. Lagging a mutual inductance between adjacent filaments is not a valid scheme (the coupling
is as strong as the self term and does not fall with the step), so this says nothing about the model.

**What follows.** What section 16 listed as "not proposed" is what the measurements point to: the filaments of
one station across the tape solved together with their exact mutual kernel, implicitly (a "tape cell": for a
tape of 10 filaments of 16 elements a dense system of 160 unknowns per station), the macro model keeping the
field of everything that is not that station's own cross-section. On a straight endless tape it is the resolved
cross-section, so the test of it is the split against the macro model (helices, coupling currents, columns
that do not follow the filaments), not this tape. It makes the cells of a station depend on each other: the
macro Jacobian gets a block per station instead of a number per triangle. Not built.

Also measured here: the two helical tapes of 0.114.2 with the hold of 0.116.1, 1.7760e-5 J at 16 elements per
turn (unchanged; 12 and 24 per turn 1.7746e-5 and 1.7790e-5). At 8 per turn graded columns with groups give
3.46e-4 J, twenty times too high, with the hold of 0.114.2 and of 0.116.1 alike: the filament direction snaps
to the diagonal there (`filament_direction` warns), as for ungrouped columns.

## The row kernel: a station's filaments solved together (2026-12-14; joined to the sheet in 0.117.0, next section)

`em3d/tapecell.py`: `TapeCell(wf, g, nf)` and `RowStates`. The nf filaments of one cross-section carry their
own profiles and see each other through -(mu0 / 2 pi) ln|u| between all their elements; per filament the inputs
are those of the single cell (macro current along, crossing current, change of a normal field) and so are the
outputs (E0, moment, dissipation, resistance to a crossing current). One Newton iteration on nf (n - 1)
unknowns, dense.

**Tested against the 2D solver** on what the single cell cannot hold, three filaments with unlike transport
currents (0.8, 0.5, 0.45 Ic, up and down to a tenth): the loss at the end of each ramp -0.11 % and +0.31 %
without a field, +0.12 % and +0.11 % in 0.3 mu0 Kc. One filament alone in an AC field: 4e-5.

**What joining it to the sheet takes** (the formulation as written before it was built; as built: next section):
1. *Triangles to filaments.* A filament's macro current is the stream function's difference across its period;
   on any macro mesh that is the overlap-weighted mean of the triangles of its station. E0 and the moment go
   back with the same weights. This replaces `groups=` (the hold `within` stays for columns narrower than a
   filament).
2. *What the macro model keeps.* The row has the exact 2D field of its own station. The macro field at a
   triangle and the macro potential's mean over it contain the same station once more, smeared. Both shares are
   linear in the effective state x + P Mc: D (the 2D field at a centroid of the station's columns as uniform
   strips) and Um (their mean potential over a column). The unknown normal field becomes the field that is NOT
   the station's own, Bn - D Km(x + P Mc), and the macro equation loses Um d Km(x + P Mc) / dt along the
   filaments. On a straight endless tape nothing of the macro model is then left but the current sharing; on a
   helix what is left is the curvature, the twist and the other tapes.
3. *The constant.* The row's 2D potential with a net current has a constant in the unit of length. The row's
   E0 and the macro model's Um share carry the same one (same kernel, same net current), so it cancels.
4. *Newton.* The cells of a station depend on each other: the sensitivities are nf x nf blocks per station
   (three inputs), not nine numbers per triangle.
5. *Cost.* 400 steps of three filaments of 16 elements take 0.1 s. A row of ten filaments is 150 unknowns per
   station, about a millisecond per Newton iteration: of the order of ten times the single cells. On the SCSC
   cable (144 stations) that would make the sheet slower than the resolved model; it pays where the 3D operator
   dominates. **It is meant as a choice per run, the single cell staying the default.**

## Rows joined to the sheet (0.117.0, DECISIONS D57)

`StriatedSheet(model, TapeCell(wf, g, nf), s_dir, Kc, rows=dict(across=, width=, station=))`. A choice per
run; without `rows=` nothing has changed.

**The split, as built.** At a filament element the vector potential is taken as

    A = A_3D[x_eff] - A_2D,strips[x_eff of the element's own station] + A_2D,row[the filaments' own profiles]

with x_eff = x + P Mc as before. The second term is the macro model's own picture of the station's
cross-section, endless and straight: uniform strips, one per macro COLUMN at that station, each with the mean
current density of its triangles. The row has the third term exactly, so the first two together are what is
not the station's own: curvature, twist, the ends, the change of the currents along the tape, other tapes. Of
that difference the row takes the slope across each filament (the unknown normal field, now
`Bn_a + Sn x_eff - D Gy x_eff`) and the macro equation keeps the mean (`(M - U) d x_eff / dt` with
`U = Gy^T area Uop Gy`). D is the strips' 2D normal field at the triangles' centroids and Uop their mean 2D
potential over each strip.

- *Triangles to filaments.* Group = (station, filament), every triangle in one. The row's current per period is
  the group's mean current density times the group's width (the macro mesh's outer columns end at the tape's
  edge and are g / 2 narrower than a period: the single cell ignores that, 1.25 % of the edge filaments'
  current on the test tape). E0 goes back to every triangle of the group, the moment and the dissipation per
  area of the group.
- *The constant* of the 2D logarithm is in the row's E0 and in U with the same net current, and cancels.
- *Newton.* Per station 3 x 3 blocks of nf x nf (E0, moment, resistance to a crossing current against the
  current along, the field, the crossing current), from one inverse of the row's own Jacobian; verified against
  central differences to 3e-7. Dense: the same Jacobian with those blocks. Compressed: the blocks as products
  in flexible GMRES, and the preconditioner has dE0/dK's block and loses U / dt.
- *On a straight endless tape* M - U and Sn - D Gy vanish on every state that is uniform along the tape (by
  the mesh's translation symmetry: tested through the lines along the tape, the triangles' potentials add up to
  the columns'). What is left is the current sharing between the filaments: the resolved cross-section.

**Strips per column, not per filament.** First built with one strip per group. With three columns per filament
the loss with transport current was then 5.5 to 8.6 % LOW: P puts the moments on the nodes, so the
magnetisation currents of x_eff sit in the columns beside the grooves, and a strip per filament smeared them
over the filament: the station's own 3D field was not taken out whole. With strips per column: -0.08 %.

**Measured** (dense, implicit Euler unless said; "single cells" is the default model):

| case | reference | single cells | rows |
|---|---|---|---|
| endless tape, five filaments, transport 0.6 Ic, no field: up / down / up | resolved 16 per filament | +19.6 / +3.4 / +9.7 % | -0.15 / -0.70 / -0.59 % |
| the same with three columns per filament | | (graded with groups: +24.6 / -16.8 / -22.0 %) | -0.08 / -0.59 / -0.48 % |
| the same in a normal field of 0.3 mu0 Kc ramped with the current | | -0.2 / +6.5 / +15.0 % | -0.34 / -0.58 / -0.59 % |
| the same tape, normal field to mu0 Kc, no current | | -0.25 / +1.7 / +3.0 % | -0.34 / -0.75 / -0.76 % |
| two helical layers of three tapes, 0.6 Ic with a transverse field to 5 mu0 Kc (the reference test's case), loss at half and full ramp | resolved 8 per filament, 1.4513e-5 and 3.7922e-5 J | -0.02 / +2.10 % | -0.33 / +1.67 % |
| SCSC cable, coupling currents, ten equal columns (BDF2): time constant, coupling loss | resolved, 13.99 us and 3.493e-5 m^2 | +1.5 %, -7.3 % | +0.9 %, -4.1 % |
| finite tape 3 mm long, 2 mm wide, eight stations, normal AC field of mu0 Kc to t = 0.5 | resolved 16, 2.747e-7 J | +11.4 % | +13.3 % |

The last line is the sheet model's ends, with and without rows: a tape one and a half widths long is nearly all
end. The rows do not help there and are 2 % further off; not looked into.

**Cost** (M5 Pro). The row is a dense system of nf (n - 1) unknowns per station, where the single cells are nf
systems of n - 1. Five filaments, 4 stations, 300 steps, one thread: cells 0.81 s single, 1.47 s rows (2.1 s
against 1.2 s for the run; the resolved tape 2.1 s). Two helical layers, 144 stations of five, 100 steps: 29.2 s
with rows against 34.3 s (145 Newton iterations against 200; the cells 4.9 s against 5.2 s). SCSC, 72 stations
of TEN filaments, 3 x 360 steps: 158 s against 120 s, the cells 13.6 s against 2.7 s per frequency: five times
the single cells at ten filaments, as the cube of the row's size says it must grow. The guess of "ten times"
made before it was built was for ten filaments and is a factor two too high there.

**Not built.** Columns that cross from one filament into the next (`edge_columns`' interior columns):
refused; it takes overlap weights between triangles and filaments.

**The model's Kc(B) law with rows (0.117.1).** `TapeCell.B` is the row's own normal flux density, mean over an
element, per unit current density on every element of the row (-dA/dy of the same logarithm). Kc at an element
takes the applied field, that field of the row's stored profiles, and the macro field at the centroid less
`Dop Gy x_eff` along the normal: the strips' share, which the row's own field replaces. Held through a step
and corrected in passes as for the single cells. Measurements, with a reference that is itself not converged
for transport current and a strong law: KNOWN_ISSUES 0.117.1.

On a helix there is no resolved reference with a law. The two helical layers of the reference test with a Kim
law (field scale 20 mT), rows against single cells, at half the ramp (2.5 mu0 Kc0 and 0.3 Ic0): 1.0929e-5 against
1.1033e-5 J per period, 1 % apart; 80 s against 71 s, 593 against 604 Newton iterations. (The second half of
that ramp is no test: at 5 mu0 Kc0 this law's critical current is below the transport current.)

**What the rows leave out: the profile of the foreign field across a filament (0.117.2).** dBn is one number per
filament, and the macro mesh gives a neighbouring layer's magnetisation as the currents of its columns. Between
straight layers with parallel filaments that is fatal below half a period (numbers in KNOWN_ISSUES 0.117.2), and more
columns do not change it, so it is the row's input and not the macro mesh. Between crossed layers the
neighbour's pattern has no mean along a filament; what it leaves is loops of half a period's length, which the sheet
does not have and which a resolved mesh has only with stations shorter than the period. Not built: a foreign field per
ELEMENT of a row (the neighbour rows' profiles through the 2D kernel for parallel layers); for crossed layers it would
need stations of a fraction of a period, and the sheet's economy is gone.

**The moments at the tape's rim (0.117.2).** P puts Mc on the nodes by least squares with the rim at zero. The station's own
strips are taken out again, so the rows do not see it, but every other tape does: with one column per filament the
outermost filament's moment falls linearly to zero across itself. One layer of six tapes, rows against resolved over a
down and an up ramp: -3.35, -2.27, -1.83, -1.43 % with 1, 2, 3, 5 equal columns per filament; -1.69, -1.32, -1.20 % with
one column per filament and a rim column of 0.25, 0.1, 0.05 of a filament. Straight tapes joined at their
ends do not show it: there the currents are in x and not in Mc. (A wrong turn on the way: the gap was first put down to
the steep field of the tape next door; two straight tapes 0.23 mm apart, each with its own current, are within 0.7 %.)
Open: two endless coplanar tapes JOINED in parallel, field and transport together: rows +2 to +4 %, single cells -1 %;
field alone and transport alone are within 1.5 %. A transposed cable has no such loop. Not understood.
Open: three layers, -5.5 %, where one and two are within 2 % (KNOWN_ISSUES 0.117.2). The two may be one: layers joined
at the cable's ends have loops between them, as the two joined tapes do.

