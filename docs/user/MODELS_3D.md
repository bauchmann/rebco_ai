# Models in 3D: thin sheets, cables, volume conductors

Finite tapes, cables and coil ends as triangulated sheets; reduced-order models; coupling time constants; eddy currents in bulk metal. The index of the pages is `USAGE.md`.

## 3D: thin sheets as triangulated surfaces (first stage)

```python
import numpy as np
from rebco_ai.em3d import Model3D, rect_mesh, annulus_mesh, SurfaceMesh
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.conductors.sheet import PowerLaw

mesh = rect_mesh(x_nodes, y_nodes, transform=bend)      # or annulus_mesh(r_in, r_out), or SurfaceMesh(nodes, triangles)
model = Model3D(mesh, PowerLaw(KcConst(2e4), n=25))     # the 2D sheet laws; {region: law} for several
out = model.run(lambda t: np.array([0, 0, 0.05 * t]), t_end, record=[...], dt_max=0.02, scheme="bdf2", report=rep)
out[-1]["T"], out[-1]["K"], out[-1]["m"], out[-1]["Qtr"]    # stream function at the nodes (A), |K| per triangle, moment (A m^2), loss (J)
model.hole_currents(out[-1]["x"])                            # net current around each hole (A)
```

- The unknown is a stream function T on the nodes; K = grad T x n. T is zero on the rim of every sheet and one
  unknown per hole (a ring carries a net current, driven by the flux through its hole).
- The applied field is uniform in space, any direction, any waveform. SI units throughout.
- `images=periodic_images(period, K, axis=1)` or `mirror_images("x", signs=[1.0])` (from
  `rebco_ai.linalg.hmat_point`); `rect_mesh(..., periodic=True)` is one period of an endless strip, whose
  second edge is a terminal: `model.run(None, t_end, currents=lambda t: np.array([I(t)]))`.
- A sector of a magnet: `images=sector_images(4)` (a quadrupole: four sectors, the current changing sign from one
  to the next; `sector_images(6)` a sextupole, `sector_images(2)` a dipole, `sector_images(3, antiperiodic=False)`
  three alike), about the z axis through the origin. The mesh is ONE sector; losses, energies and moments are
  that sector's. With a mirror plane inside the sector or a period along the axis:
  `combine_images(sector_images(4), mirror_images("z", signs=[-1.0]))`. Iron in the same sector:
  `Iron3D(..., images=)` with the same list (below). Drive it by `sources=` that have the
  symmetry as a whole (all the coils, with their signs): a uniform field has it only along the axis of a periodic
  sector or across the axis of a dipole, and `run` refuses any other.
- Meander-striated tapes (DTM): `conductors.tape_cables.meander_tape(width, length, centres, wf, amp, pitch, periodic=True)` and
  `meander_pair(..., gap=, parallel="all")` for two tapes face to face (`KNOWN_ISSUES.md`, 0.54.1).
- Cables as objects (0.122.21): `cable = Roebel(Tape(law, width=2e-3), N=5, contact=1e-10)`, likewise `Stack`, `T2`,
  `Helical`, `MeanderPair` (`conductors.tape_cables`); `m = cable.model(images=2)` is the `Model3D` with the cable's
  laws, its contacts between the tapes that touch (`contact=`: ohm m2, `None`: insulated) and its periodic images.
  With a contact the tapes are joined at the ends, so `currents=` has one entry. `cable.info()` goes into a report.
- Cables: `conductors.tape_cables.helical_tapes` (one layer) and `helical_layers(R, pitch, [3, 3, 4], nfil, wf, wg,
  dr=1e-4, parallel="all")` (several layers in one periodic cell, alternating helicity). Every tape is a strand
  with its own current: `currents=lambda t: np.array([...])`, one per strand. `parallel="all"` (or groups of
  tape numbers, or `mesh.joined(...)` on any endless mesh) joins strands at the cable's ends: one voltage per
  period, `currents=` then has one entry per group, and `model.strand_currents(x)` tells how they share it.
  Strands in contact (`contacts=`) must be joined. **A POSITIVE strand current runs towards +z, along
  `info["direction"]`**, in every cable of `conductors.tape_cables`, and towards +y on `rect_mesh(periodic=True)` or
  `(open_ends=True)` (since 0.119.0; up to 0.118.0 the other way: a run of before is the run of now with the
  current's sign turned, `KNOWN_ISSUES.md`, 0.119.0). Both hands alike since 0.118.0: before, joined layers of
  opposite hand carried NO net current.
- **Mesh across the width:** grade it towards the edges for a loss below full penetration,
  `xe = graded_nodes(w, w / 64, 1.4) - w / 2` (`rebco_ai.em3d.mesh`): 12 uniform cells across were 25 % low and 24
  cells 7 % low on a 4 mm tape at 21 mT, where 16 to 20 graded cells are within 1 to 3 %.
- **A flat sheet answers only to the normal component of a uniform field.** Steps are `dt_max` (no `dt_plateau`).
  On a plateau use `StriatedSheet.relax(B, t_end, dt0, per_doubling=8)`: steps that double more often than every
  8 steps book too much loss (+13 % at every 2; `KNOWN_ISSUES.md`, 0.112.1).
- With `groups=` the sheet holds each group's macro current uniform (`ss.within`, 0.114.2); results with
  `groups=` from 0.106.0 to 0.114.1 are 7 to 35 % low in loss. With transport current in a field that does not
  saturate the filaments the sheet's loss is not reliable in any variant (KNOWN_ISSUES 0.114.2), except with
  rows (next point).
- **Transport current at low field: rows** (0.117.0). `from rebco_ai.em3d.tapecell import TapeCell`, then
  `StriatedSheet(model, TapeCell(wf, wg, nfil), info["direction"], Kc, n=n, R_groove=...,
  rows=dict(across=info["across"], width=info["across_width"], station=info["station"]))` on a mesh with one
  column per filament (`helical_tapes(..., nfil=1, wf=W, wg=0.0, cf=nfil)`) or columns that divide every
  filament. The filaments of a station are solved together: within 1 % of the resolved tape where the single
  cells are 3 to 20 % off. Kc given, or the model's law with `Kc=None` (0.117.1); no `groups=`, no `index=`. The cells cost 2 to 5 times the single
  cells' (five to ten filaments); the default without `rows=` is unchanged (`KNOWN_ISSUES.md`, 0.117.0).
  On many layers install CHOLMOD (`rebco_ai[cholmod]`): the preconditioner needs it to stay positive definite on a
  plateau, and GMRES there still costs about twice what single cells cost (`KNOWN_ISSUES.md`, 0.119.1).
  Not for long STRAIGHT tapes stacked closer than about half a filament's period, with or without `rows=`: 2 to 60 %
  high, or no convergence. Two helical layers are within 2.5 %; three at a field near mu0 Kc are 5 % low, not explained. Tapes side by side: take the columns of `striated.rim_columns(wf, wg, nfil)` (as `columns=`),
  without them 3 % low (`KNOWN_ISSUES.md`, 0.117.2).
- On a compressed model the striated sheet takes the cells' normal field from an H-matrix operator
  (`em3d.normal_field.NormalField`, 0.114.0), built at the first step: `ss.normal_field = dict(tol=1e-5, leaf=32)`
  before the first step changes its options, `ss.normal_field = None` gives the field tree back. The build
  takes a minute on a 21-layer cable and is paid once (`ss.stats["normal_field_s"]`, `["normal_field_mb"]`).
  `ss.stats["seconds"]` gives a run's wall time by part (field, inductance, cells, kc, precond, factor; 0.114.1).
- **A striated sheet with transport current** (`StriatedSheet.step(..., I_new=)`, `run(currents=)`) starts each
  step from the old state's tangent answer to the new currents (0.113.0; before, steps failed with "no
  convergence" as the tapes filled). `ss.stats` counts Newton iterations, predictor solves and GMRES iterations;
  set `ss.trace = []` to record every Newton iteration (time, residual before and after, fraction of the
  correction taken) when a step is slow. Columns narrower than a filament need `groups=filament_groups(...)`:
  without them the sheet warns, and its loss is several times too high.
- **The far field of a triangle: six points, exact within two edges** (the default since 0.101.0, DECISIONS D42).
  Results of 3D sheet models computed up to 0.100.1 differ by up to about 1e-3 (a strip's loss in a field ramp:
  8.3e-4), because their operator was that far from the exact one. `Model3D(..., far_points=1)` is the old operator,
  for reproducing such a number; `near_factor=1.0` keeps a tenth of the old near pairs where memory is the limit.
- `Model3D(mesh, law, compress={})` for more than a few thousand triangles. The far field's tolerance is 1e-5
  since 0.69.0 (D37; `compress=dict(tol=1e-7)` for the operator of earlier versions: results differ by 2e-6 or less).
- **Long straight tapes: elements stretched along the tape.** The current changes along a straight tape only
  near its ends, so the mesh may have cells hundreds of times longer than wide in between:
  `ye = graded_nodes(length, width / 12, 1.6)` (cells of a twelfth of the width at the ends, growing by 1.6 per
  cell), `rect_mesh(xe, ye)` per tape, `join_meshes([...])` (`graded_nodes` and `join_meshes` are in
  `rebco_ai.em3d.mesh`), and
  `Model3D(mesh, law, pair_rule="extruded", compress=dict(needle_far=10))`. The extruded rule integrates pairs of
  such needles exactly along their length (the general rules are 6 % off at aspect 100); `needle_far` lets the far
  field take a needle as 10 points along its length, so that only needles that overlap are near. 24 tapes of 14 m
  with 12 elements across are 24 192 triangles: set-up 5 min, operator 0.8 GB, a field ramp in 10 steps 54 s
  (`KNOWN_ISSUES.md`, 0.55.1 and 0.55.2; the set-up's memory peaks at 6 GB there). A field-dependent Kc on needles: the field
  evaluation takes the same needle far field (0.57.0; `field=dict(needle_far=0)` for the old one), 46 s and 0.6 GB more on
  that mesh, the ramp with a Kim law 288 s.
- **Kc(B) on many close layers (a cable): `field=dict(far_points=6, near_factor=1.0)`** (0.66.0). The field
  evaluation stores every pair of triangles closer than `near_factor` longest edges, 4 by default, which on tapes
  50 um apart is thousands of pairs per triangle. With 6 far points per triangle the exact part can end at one
  edge: a tenth of the pairs and of the memory at the same accuracy, an evaluation twice as slow. Add
  `needle_far=10` where there are needle triangles (grooves). Measured errors and limits: KNOWN_ISSUES 0.66.0.
  The same for the inductance since 0.73.0: `compress=dict(far_points=6)` with `Model3D(near_factor=1.0)`
  (`near_factor=2.0` for an operator 400 times closer to the exact one than the default's; KNOWN_ISSUES 0.73.0).
- `model.newton = "pd"` before a run: the hybrid primal-dual Newton, for heavy steps (elements far above Kc)
  and transport current; the default "primal" is as fast or faster elsewhere (`KNOWN_ISSUES.md`, 0.24.0).
  Since 0.55.3 the primal iteration hands a step to it by itself where a bare power-law element starts the
  step above three times its Kc (a Kc lowered under the state: a defect switched on, a Kc set between steps;
  `model.stats["pd_starts"]` counts them, `model.pd_overshoot = None` switches it off). Its knobs, for a study
  of the iteration and not for a run: `pd_threshold` (1.1), `pd_overshoot` (3), `pd_cap` (2), `pd_full` (10),
  `pd_eta` (1e-4); `KNOWN_ISSUES.md`, 0.55.3.
- A law whose Kc depends on B sees the applied field plus the field of the sheet currents (`self_field`, on
  by default for such laws), at the new state of every step (`model.kc_in_newton`, `model.kc_newton_tol = 1e-4`;
  tighten the tolerance where an energy balance is the check; `model.stats["kc_fallbacks"]` counts the steps
  on which that iteration did not converge and Kc was held at the extrapolated state: shorten the steps if they
  are not few, or set `model.kc_jacobian = True`, which puts the field's hold on Kc into the Newton matrix at the
  price of a field evaluation per Krylov iteration; off by default, `KNOWN_ISSUES.md`, 0.122.45). For a fit with a tilted ab peak
  (`KcFromFit(fit, signed=True)`) give `Model3D(tape_direction=info["direction"])`. `model.field_at(x, X)` is the sheet currents' field at points off the sheets;
  records carry `Bself` at the triangles. Accuracy and cost: `KNOWN_ISSUES.md`, 0.26.0.
- A source field that is not uniform: `Model3D(mesh, law, sources=[circular_loop(0.1, center=(0, 0, 0.05))])`
  (from `rebco_ai.kernels.segments`; also `racetrack_rect`, or `Coil(S0, S1, I)` from your own segments) and
  `model.run(None, t_end, source_currents=lambda t: np.array([I(t)]))`. Sources are prescribed currents and
  are not mirrored by `images` (`KNOWN_ISSUES.md`, 0.28.0).
- Resistive contacts between sheets: give every sheet (or face) its own mesh region and pass
  `contacts=[(region_k, region_l, rho_c)]` with rho_c in ohm m^2; the meshes of the two need not match.
  Records then carry the electric potential and the current through each contact (`KNOWN_ISSUES.md`, 0.27.0).
- Contacts on curved faces: `contacts=[dict(regions=(k, l), rho=rho_c, gap=1.5 * layer)]`, with `gap` the
  largest distance along the normal that still counts as facing. A winding against its next wrap:
  `dict(regions=(k, k), rho=rho_c, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)`. A sheet on a curved
  face of the volume conductor: `regions=(k, "volume")` with `gap` (`KNOWN_ISSUES.md`, 0.36.0).
- A strip fed from end to end: `rect_mesh(xe, ye, open_ends=True)` and `model.run(None, t_end, currents=lambda t: np.array([I(t)]))`;
  `record["V"]` is the voltage between the ends. Cheaper than two electrodes (no psi, no V); electrodes are
  for joints, contacts and volumes.
- A terminal that touches a winding over a whole turn through a contact layer:
  `electrodes=[dict(name="in", sheet_triangles=mask_or_indices, rho=1.12e-9), ...]`.
- **A winding as an object, with its contact, terminals and heat model: `coils.Winding` (`COILS.md`, since 0.122.39).**
  The two generators below return the bare mesh and stay available.
- Spiral racetracks: `coils.windings.racetrack_winding(r_in, straight, pitch, turns, height, n_arc, n_straight, n_z)`,
  as the spiral pancake below with two straights per turn; `info` also has the length along the tape and the
  stretch of the turn per triangle. `benchmarks.racetrack_quench` is a case built on it (charge, heater, quench).
- Going on on another mesh (finer where the hot spots are): build the new model and its heat model, then
  `y = em3d.adapt.state_transfer(model, x, new_model, chart, new_chart)`,
  `em3d.adapt.heat_transfer(thermal, new_thermal, {region: (chart_heat, new_chart_heat)})` and
  `new_model.run(..., t_start=t, x0=y, thermal=new_thermal)`. The charts are (nodes, 2) coordinates in which
  both meshes are flat and lie on each other, the SAME function of position on both.
  `benchmarks.racetrack_quench.refine_at_hot_spots` is the worked case (`KNOWN_ISSUES.md`, 0.110.0).
- **A mesh that follows a front** (0.112.0): `em3d.adapt.run_following(build, t_end, run, k=4, refine=2.0,
  coarsen=1.0, margin=8e-3)`. `build(windows)` is yours: from a list of stretches `(u0, u1, k)` along the tape
  it returns the model, its heat model, their charts and the stations (rows of elements across the tape); `run`
  holds the arguments of `Model3D.run`. The run goes in segments: where the temperature BENDS by more than
  `refine` (in units of `scale`, default 1 K) over a cell of the base mesh, the cells are cut into k, `margin`
  ahead; where it has fallen below `coarsen` they are joined again; the state and the heat are carried at
  every switch. `benchmarks.travelling_front.stage_builder` is the worked case and the template for `build`.
  `Model3D.run(stop=, dt_start=)` are the two hooks underneath. `KNOWN_ISSUES.md`, 0.112.0.
- **Quadrilateral cells instead of triangles** (0.111.0): `em3d.rect_mesh(..., cells="quad")`, and the same
  argument in `spiral_winding`, `racetrack_winding` and `benchmarks.racetrack_quench.build`. The unknowns are
  those of the triangle mesh on the same nodes; everything else (contacts, heat, field, compressed operators,
  `em3d.adapt`) is used as before. Triangles are the default and the better choice wherever the saturated current
  turns across the cells; read `KNOWN_ISSUES.md`, 0.111.0, before choosing.
- Spiral pancakes: `mesh, info = coils.windings.spiral_winding(r_in, pitch, turns, height, n_az, n_z)`, the
  turn-to-turn contact `contacts=[dict(regions=(0, 0), rho=, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)]`.
  In a wound stack set `near_factor=2` (and `field=dict(near_factor=2)`), `compress=dict(pc_factor=0.5)` and
  `model.krylov_compressed["ordering"] = "symmetric"`: `benchmarks.pancake3d.build` is the worked case
  (`KNOWN_ISSUES.md`, 0.40.0).
- Circuits in 3D: `model.run(None, t_end, network=Diagonal({0: (1.0, R_ext, -V0)}, model.nc))` closes circuit 0
  with a voltage source V0 behind R_ext (`from rebco_ai.circuits import Diagonal`; a dump resistor is
  `(1.0, R, 0.0)`, a short `(1.0, 0.0, 0.0)`). The circuits are the terminals, then the electrodes that carry
  a current, then the source coils (`model.circuit_names`); a coil needs its own inductance,
  `Model3D(..., sources=[coil], lumped_inductance=inductance_matrix([coil], gmr))`. To switch during a run,
  run two parts: `network_state=dict(I=...)` and `x0=` continue from the first (`KNOWN_ISSUES.md`, 0.42.0).
  `model.net_start = True` starts every such step where the residual is smallest between the last state and
  the extrapolated one, as steps without a network do; it saved 12 to 19 % of the Newton iterations on a strip
  and is off by default until it has been run at production size (`KNOWN_ISSUES.md`, 0.122.47).
- Error-driven steps in 3D: `model.run(B, t_end, breakpoints=[...], lte=1e-3)` (or a dict with `rtol`, `atol`
  per block, `dt_restart`), as in 2D. Worth it where the time scales change during the run, not on a ramp at
  constant rate (`KNOWN_ISSUES.md`, 0.43.0).
- Heat and quench in 3D: `QUENCH.md`.
- Iron, laws with a signed field angle and circuits are there (`SOURCES_AND_IRON.md`, the sections below and `KNOWN_ISSUES.md`); what is
  missing is listed per version in `KNOWN_ISSUES.md`.
- **Stepping the model yourself.** `run` is the usual way, but a study may need its own loop (another order of
  the updates, a comparison with another code's scheme). These are part of the interface and are kept stable:
  `model.N` (unknowns), `model.nt` (terminals), `model.stats` (counters), `model.update_kc(B, T=None, x=None,
  source_currents=None)` (the critical current in a given field and state), `model.step(x_old, B_old, B_new, dt,
  I_new=None, ...)` (one implicit step: returns the new state and an info with `newton`, `ok`, `s`, `E`),
  `model.K(x)`, `model.energy(x)`, `model.strand_currents(x)`, `model.field_at(...)`,
  `model.self_field_at_centroids(x)`, `model.report_setup(report)`, and since 0.61.0 `model.g(x)`, `model.law(g)`,
  `model.Mv(x)`, `model.b_all`, `model.moment(x)`, `model.moment_periodic(x, axis)`, `model.kc_on(...)`,
  `model.law_on(...)` ("Reduced-order models" below). Names that begin with an underscore are not.
  **`step` does not repeat a step that failed: check `info["ok"]`.** `run` then halves the step (and, with Kc
  inside the Newton iteration, first redoes it with Kc held); a loop of your own has to do the like: a shorter
  step, or the same step again with `model.newton = "pd"`. **Neither is enough for the first step after a field
  reversal at high field** (KNOWN_ISSUES, "`Model3D.step` over a field reversal"): take that interval with
  `model.run(B, t1, t_start=t0, x0=x, scheme="euler", dt_max=t1 - t0, record=[t1])`. (A loop that sets `model.kc` itself between steps
  can leave elements far above their new Kc at the start of a step. No shorter step helps there; since 0.55.3
  `step` takes such a step with the primal-dual iteration by itself.) `update_kc(..., self_field=B)` (0.54.4) takes the
  sheet currents' field where you have it already.
  A change to any of the listed ones is announced in `KNOWN_ISSUES.md` under the version that makes it.

## Reduced-order models of a `Model3D` (0.61.0)

For a model written as x = W q, with the columns of W full states (snapshots' principal directions, a transport
pattern, a unit terminal current), `rebco_ai.em3d.reduced.Projection` makes the small matrices once, and the law
is evaluated on any subset of the triangles:

```python
from rebco_ai.em3d.reduced import Projection

P = Projection(model, W, periodic_axis=2)      # W: (model.N + model.nt, r), or (model.N, r)
P.L, P.b, P.m                                  # (r, r) inductance; (r, 3) flux of a uniform field; (r, 3) moment
el, w = sampled_elements, their_weights        # a hyper-reduction's choice; all triangles: None, None
Bs = P.field(q, el)                            # the reduced state's own field at those centroids
kc = model.kc_on(el, B_applied, self_field=Bs) # Kc there; the model is not changed
E, a, b, e = model.law_on(el, P.g(q, el), kc)  # the law there, with its tangent dE/dg = a I + b e e^T
F, J = P.forces(E, el, w, tangent=(a, b, e))   # W^T F and its Jacobian with respect to q
r = P.L @ (q - q_old) / dt + F + P.b @ (B_new - B_old) / dt     # the reduced equations of an implicit step
```

`P.state(q)` is the full state; the energy is `0.5 * q @ P.L @ q`, the moment `q @ P.m`. A compressed model
projects its inductance by r products and never forms it. These names and array layouts are part of the
interface. The states of a run for the snapshots are the records' `"x"` (unknowns, then terminal currents:
`model.N`, `model.nt`). Limits: KNOWN_ISSUES 0.61.0.

## Coupling time constants: the small-signal frequency response

```python
from rebco_ai.em3d.ac import frequency_response, debye_fit

out = frequency_response(model, np.logspace(2.5, 5.5, 13), B=[0.15e-3, 0.0, 0.0])   # model: a Model3D
Qp, tau = debye_fit([o["f"] for o in out], [o["Q"] for o in out])                    # loss per cycle at the peak, tau
```
Power-law regions are taken as (nearly) perfect conductors, ohmic regions, contacts and a volume as they are.
`benchmarks.scsc` and `docs/dev/profile_3d/scsc.py` use it for a striated cable.

## Eddy currents in a volume conductor

```python
from rebco_ai.em3d.volume import TetMesh, VolumeModel, box_tets
from rebco_ai.kernels.segments import circular_loop

p, t = box_tets(xe, ye, ze, keep=lambda c: ...)            # or nodes and tetrahedra from a mesher
mesh = TetMesh(p, t, rho, holes=[((x, y, z), (0, 0, 1))])  # one hole: a point on its axis and the axis
model = VolumeModel(mesh, sources=[circular_loop(0.1, center=(0, 0, 0.05))], compress=dict(tol=1e-6))
x = model.frequency(50.0, source_currents=[100.0], report=rep)   # complex amplitudes, e^{+i omega t}
P, B = model.power(x), model.field_at(x, points, source_currents=[100.0])
```
In time: `records = model.run(t_end, source_currents=lambda t: np.array([I(t)]), record=[...], rtol=1e-4)`
(variable-step BDF2; give the corners of I(t) as `breakpoints`).
A quantity is `X.real` when the source is at its maximum and `-X.imag` a quarter period later. `compress=None`
holds L as a dense matrix (a few thousand unknowns). What it cannot do yet: `KNOWN_ISSUES.md`, 0.31.0.
`docs/dev/profile_3d/team7.py` runs the TEAM 7 benchmark.

Sheets and a volume conductor together, coupled through the inductance (eddy currents in a copper part next
to a tape; no current passes between the two):

```python
model = Model3D(sheet_mesh, law, volume=TetMesh(p, t, rho), compress=dict(tol=1e-7))
records = model.run(B, t_end, record=[...])        # r["Qtr"] in the sheets, r["Qvtr"] in the volume, r["Jvol"]
```

A tape soldered on a copper block, current fed into the tape and taken out of the block:

```python
model = Model3D(tape_mesh, law, volume=TetMesh(p, t, rho),
                contacts=[(0, "volume", rho_c)],                       # tape region 0 on the block's nearest face
                electrodes=[dict(name="lead", sheet_nodes=lambda p: p[:, 1] < y0),
                            dict(name="ground", volume_nodes=lambda p: p[:, 1] > y1, ground=True)])
records = model.run(None, t_end, electrode_currents=lambda t: np.array([I(t)]), record=[...])
r = records[-1]      # r["electrode_potential"]["lead"], r["contact_net_current"], r["Jvol"], r["Q"], r["Qc"], r["Qv"]
```
Electrodes are ideal (one potential) and current-driven; what is not there yet: `KNOWN_ISSUES.md`, 0.34.0.
