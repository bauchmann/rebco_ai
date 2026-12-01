# Migration map: old code → new home

Draft of 2026-11-24, from an import-graph scan of `../sc2d`, `../striation`, `../drivers`, `../tools`
(584 Python files, of which ~110 are library modules imported by other code) and `../docs/INVENTORY.md`.
Line counts are of the old file. Status: **port** (move, clean up, test), **merge** (fold into another
module), **data** (keep the fitted numbers or tables, not the fitting script), **case** (a magnet or study
definition: becomes an example plus reference test, not library code), **no** (not ported, reason given),
**?** (needs a decision, see the end).

## Proposed package layout

| Subpackage | Content | Notes |
|---|---|---|
| `rebco_ai.kernels` | Green-function integrals: 2D log, axisymmetric ring, 3D triangle near field, Biot-Savart | First C++/CUDA candidates (D2) |
| `rebco_ai.linalg` | H-matrices (ACA), sparse preconditioners, Krylov wrappers with the GMRES rules, Newton variants, step control | Rat MLFMM may replace parts |
| `rebco_ai.materials` | Jc/Ic fits, n-value, Cu and REBCO thermal and electrical properties, B-H curves | Every law records its source and validity range for the run report |
| `rebco_ai.geometry` | Cable generators, coil filaments, Rat JSON import, meshing helpers | |
| `rebco_ai.em2d` | Thin-sheet T-V-ψ, Cartesian and axisymmetric, FEM-BEM iron, circuits | From `sc2d` |
| `rebco_ai.em3d` | Surface-T solver with images, contacts (mortar), strands, iron, permanent magnets, volume-T eddy currents | From `striation` |
| `rebco_ai.thermal` | Heat conduction (FEM, enthalpy form), interfaces between non-matching meshes | |
| `rebco_ai.report` | Provenance capture and the HTML run report | New (D3) |
| `rebco_ai.homog` | Homogenised cable models | New (Phase 4) |
| `examples/` + `tests/reference/` | Benchmark definitions with confirmed results (HTS14, PSI stack, FiQuS Pancake3D, TEAM 7) | Not library code. Magnet studies are applications (D7) and live elsewhere. |

## Kernels (`rebco_ai.kernels`)

| Old module | Lines | Purpose | Status | Reference test (old) | Traps to carry (parent CLAUDE.md) |
|---|---|---|---|---|---|
| `sc2d/kernels.py` | 274 | 2D log kernel: segment–segment Galerkin, potential and field at points, images | port | `tests/test_kernels.py` | |
| `sc2d/kernels_axi.py` | 526 | ring kernel analogue | **ported 0.9.0** (`kernels/ring.py`), except `dl_linear_axi` (the iron's double layer: with the iron, see below) | `tests/test_kernels_axi.py`, ported to `tests/unit/test_kernels_ring.py` | all three fixed in the old code already and carried as tests: double subtraction on the diagonal; singular split off in the far field; self-term cross-check |
| `striation/nearfield_nb.py` | 122 | exact near-field Galerkin integrals on triangles (numba) | **ported 0.20.0** (`kernels/tri3d.py`, numba; C++ later) | `tests/test_surfT_solver.py` | |
| `striation/bsfield.py` | 225 | Biot-Savart of surface currents on triangles, tree code | ported: `em3d/field.py` (0.26.0), tree and direct sum; `field_operator` (dense map to fixed points) not ported | `tests/unit/test_em3d_field.py` | centroid point sources wrong near thin triangles: the port always carries the exact near part |
| `striation/bsnear.py` | 98 | exact near field for `bsfield` | merged into `em3d/field.py`; the gradient of the triangle potential is `kernels.tri3d.potential_gradient` | `tests/unit/test_em3d_field.py` | |
| `striation/coil.py`, `striation/linefield.py`, `sc2d/racetrack3d.py` | 76 + 84 + 90 | field of straight current segments, multipoles along an axis | `coil.py` ported 0.28.0 (`kernels/segments.py`, used by `Model3D(sources=)`); `linefield` (Rat MLFMM for 1e5 to 1e6 segments, multipoles along an axis) and `racetrack3d` not yet | `tests/unit/test_em3d_sources.py` | |

## Linear algebra and solver control (`rebco_ai.linalg`)

| Old module | Lines | Purpose | Status | Reference test | Traps |
|---|---|---|---|---|---|
| `striation/hmat.py` | 515 | ACA H-matrix, two flavours, one cluster tree | `KernelHMatrix` ported 0.14.0 (`linalg/hmat.py`, numba); point-kernel `HMatrix` with the 3D solvers; C++ later | `tests/test_hmat.py`, `tests/test_compress.py` | numba thread count makes the matvec slower: serial by default now |
| `striation/hmat_img.py` | 246 | H-matrix over image sums | merge into `hmat` | | same |
| `striation/pcsolve.py` | 282 | sparse factorisation back-ends for the preconditioners | port | | |
| `striation/coarse.py` | 128 | two-level preconditioner for strand problems | port | | |
| `striation/pdnewton.py` | 86 | primal-dual Newton for the power law | port | `linalg/pdnewton.py` (0.24.0), used by `em3d.Model3D.newton = "pd"` | `tests/unit/test_em3d_newton.py` |
| `striation/stepctl.py` | 98 | error-driven step control | port | `tests/test_stepctl.py` | losses from the trapezoid book, not implicit Euler's |
| — | | GMRES wrapper (new) | new | | never discard `info`; nonzero `atol`; restart sized by memory; LU retirement at 1.6 × base iterations; staleness keyed on dt, not hd |

## Materials (`rebco_ai.materials`)

| Old module | Lines | Purpose | Status | Notes |
|---|---|---|---|---|
| `sc2d/materials.py` | 145 | power law, Kc models (const, Kim, Fleiter, table), Cu in parallel, ohmic | port | Fleiter low-field fix: B_eff = √(B² + 0.6²) T, Jc ≤ Jc,ab |
| `striation/jc_fit.py` + `fit_n.py` + `fit_pert.py` + `robinson.py` | 76 + 26 + 117 + 33 | smooth Jc(B,T,θ) and n of the Robinson dataset (SuperOx/FFJ) | port the evaluation; **data** for coefficients | Robinson raw data is private (`rebco_ai_private_data`) |
| `striation/fit_global*.py`, `fit_mem.py`, `fit_pert2.py` | | fitting scripts | data / no | keep the results, archive the scripts in the old repo |
| the Jc-table module of one magnet study | 57 | one conductor's Jc(B,θ) from Robinson tables | merge into the Robinson module | |
| `sc2d/sst.py`, `striation/sst_lift.py`, `striation/sst_angular.py` | 262 + 47 + 91 | Shanghai SC tape Ic(B,θ,T): Babouche et al.; Peixoto lift factors | **not ported** (D11: no coherent dataset) | |
| the variable-n module of `striation/` | 140 | Kc and n per sheet element from the Robinson fit | merge | |
| `striation/jc_superpower.py` | 57 | STEAM library's SuperPower fit, re-implemented | **ported 0.40.0 into `benchmarks/pancake3d.py` only** (decision D17; listed in `THIRD_PARTY.md`); equal to the research function on 2000 random points | `tests/unit/test_benchmark_pancake3d.py` |
| `striation/cu_props.py` | 31 | ρ_Cu(T, RRR, B), cv (NIST/CUDI) | port | |
| `striation/heatmat.py` | 220 | k(T,B), cv(T), enthalpy h(T) for the heat solver | port | |
| `striation/rebco_thermal.py` | 72 | heat capacity of one magnet's soldered stack, Jc(T) scaling | merge into the above | |
| `striation/thermal_transport.py` | 83 | k, diffusivity, NZPV | merge | **`k_cu` is Wiedemann-Franz, up to 1.8× too high at 30-80 K**: use the NIST fit only |
| Robinson Research Institute (RRI) HTS-database datasets | | figshare 13708690 (SuperOx YBCO, the general-purpose fit) and 23536374 (Faraday Factory Japan "best ever" tape, 0.5 mm bridge, 20–85 K, ≤ 8 T, n included; the HTS14 Fleiter fit was made to it at 20 K) | **data, in the repository** (D9) | both CC BY 4.0: the "All data" tables (~1 MB each) and our fitted coefficients go in with attribution; plots and IV-curve archives do not |
| `striation/fit_mem.py`, `fit_sst_mem.py`, `plot_mem_fit.py` | 62 + … | Senatore maximum-entropy decomposition: Ic(θ) = two Lorentzians (ab plane) + one Gaussian (c axis), fitted per (T, B); used on the RRI data and on the SST data from the Senatore presentation | port the fitter as a library function; fitted tables as **data** | the "Gaussian/Lorentzian fit" used across applications |
| B-H curves (in `sc2d/iron.py`, `iron3d.py`) | | ROXIE B-H table, packing factor | **`materials/bh.py` 0.12.0** (the curve class; no table shipped, D11) | B_eff = f·B(H) + (1−f)·μ0H, f = 0.985 |

**Status 2026-11-25: first stage ported**, each module reproducing the old code to 1e-10
(`tests/unit/test_materials_ic.py`, `test_materials_thermal.py`; reference values from old-code commit 291f50c).

| New module | From | Not carried over |
|---|---|---|
| `materials/critical_current.py` | `sc2d/materials.py` (KcConst, KcKim, KcFleiter, KcTable) | — |
| `materials/sheet.py` | `sc2d/materials.py` (PowerLaw, PowerLawCu, Ohmic), the variable-n module (its law is now `PowerLawFitN`) | that module's path hacks |
| `materials/senatore.py` | `jc_fit.py`, `fit_pert.py` (model only), `fit_n.py` (model only), the variable-n module's `calibrate_sT` | module globals `GR`, `C_KIND`; the silent hold of Ic above 85 K (replaced by D10: power law to zero at Tc) |
| `materials/copper.py` | `cu_props.py`, `heatmat.k_cu_nist` | `thermal_transport.k_cu` (Wiedemann-Franz, up to 1.8x high) |
| `materials/thermal.py` | `heatmat.py`, `rebco_thermal.cv_hast` | `rebco_thermal.cv_stack`, `JcTScale` (specific to one magnet: applications) |

**Second stage, 2026-11-25:** `materials/rri.py` (loader, identical to the old `robinson_all.npy`) and
`materials/fitting.py` (`fit_pert`, `fit_pert2`, `fit_n`; regenerates the shipped SuperOx fit to 7e-6 in Ic), and a
new fit to dataset 23536374 (`senatore.ffj`). The Senatore-anchor option of `fit_pert2` was not ported: it used
non-public data and the shipped fit never used it.

NOT ported: `sc2d/sst.py` (ported as 0.3.0, withdrawn in 0.3.2: no coherent SST dataset, DECISIONS D11). Still to port: the `JcModel` of the Jc-table module (tables straight
from the dataset); `thermal_transport` (NZPV, contact conductance). Blocked: `jc_superpower.py` was transcribed
from the STEAM material library, which has no licence (D6); `sst_lift.py` and `sst_angular.py` use data that is
not public.

## Geometry and cable generator (`rebco_ai.geometry`)

| Old module | Lines | Purpose | Status | Reference test |
|---|---|---|---|---|
| `striation/surfT.py` (mesh part) | 247 | `SurfaceMesh` and basis | port (split from the solver) | |
| `striation/cable_mesh.py` | 113 | helical CORC / SCSC / oblong (stadium) tapes, filaments | ported 0.29.0 (`em3d/cables.py`), same nodes and triangles | `tests/unit/test_em3d_cables.py` (research solver to 7e-10) |
| `striation/corcN.py` (mesh part), `cable_layers.py` | 398 + 68 | N-layer CORC/SCSC cells | **ported 0.45.0** (`em3d.cables.helical_layers`, `helical_tapes(helicity=)`: same nodes and triangles), without the cable's own dimensions (D7). NOT ported: `corcN.CorcShellN`, the shell-coupled approximation of the layers' interaction (the full coupling in one cell replaces it) | `tests/unit/test_em3d_strands.py` (research solver to 7e-10); G6, G7 open |
| `striation/roebel_mesh.py` | 247 | stack and Roebel cables, ribbon strands | **ported 0.47.0** (`em3d.cables`: `stack_cable`, `roebel_paths`, `roebel_cable`, `ribbon_strands` with the strands' own direction; same nodes and triangles) | `tests/unit/test_em3d_ribbons.py`; G2 open |
| `striation/t2_mesh.py` | 119 | T² transposed-tape cable | **ported 0.49.0** by the owner's decision D22 (`em3d.cables.t2_paths`, `t2_cable`, schemes "step" and "jump") | G5 is the cable project's (D24) |
| `striation/meander_mesh.py` | 70 | meander-striated (DTM) tapes | **ported 0.54.1** (`em3d.cables.meander_tape`, `meander_pair`: same nodes and triangles), without the three cases' dimensions (`dtm_pair`) | the DTM study is the cable project's (D24) |
| `striation/meander_mesh.py` | 70 | meander-striated tapes (DTM) | port | |
| `striation/notch_mesh.py` | 72 | one tape with one notch (T² toy) | case | |
| `striation/meshes.py` | 28 | small mesh builders for validation | merge into tests | |
| `striation/ratjson.py` | 970 | coil geometry from Rat JSON | port | |
| `striation/pancake3d_geom.py` | 110 | FiQuS Pancake3D spiral windings | **ported 0.40.0**: `em3d/windings.py` (`spiral_winding`, `cylinder`); the benchmark's geometry in `benchmarks/pancake3d.py`. `spiral_coarse` (a coarse space the research code no longer used) is not | `tests/unit/test_em3d_windings.py` |
| the geometry, mesh and winding-design files of individual magnets in `striation/` and `tools/` | | magnet-specific geometry and winding design | no: applications (D7) | |

## 2D electromagnetics (`rebco_ai.em2d`, Phase 2)

| Old module | Lines | Purpose | Status | Reference test |
|---|---|---|---|---|
| `sc2d/model.py` | 1262 | `Model2D`: sheets, groups, circuits, implicit Euler, Newton, harmonics, energy, axisymmetric branch | port, split into model / solver / post | `tests/test_sheets.py`, `test_sc2d_axi.py`, the test of one magnet's port to sc2d, E1–E3, D4–D7 |
| `sc2d/iron.py` | 652 | P1 FEM + collocation BEM iron, nonlinear | **ported 0.12.0** (`em2d/iron.py`, `materials/bh.py`; without the magnet-specific yoke meshes) | `tests/test_iron.py`, `test_iron_axi.py`, D1, D2, D7 |
| `sc2d/circuit.py` | 100 | circuit networks (`step_net`) | **ported 0.10.0** (`em2d/circuit.py`; `Model2D.step_net`, `step_circ`, and a new `run_circuit`) | the test of a no-insulation racetrack's discharge, the test of a magnet's energy-extraction model, the two decay tests of `test_sc2d_axi.py`: ported to `tests/unit/test_em2d_circuit.py` |
| the block drivers of a many-turn screening solenoid (three files) | 245 + 95 | screening currents in a solenoid of several thousand turns by overlapping blocks (core + halo), with the transport-current field imposed externally as a ring sum | no: application, goes to that study's session | the idea (split the long-range transport field from the short-range magnetisation coupling) may return as a generic feature if H-matrices/GPU are not enough |
| `striation/thinfilm.py`, `fastfilm.py`, `decay.py` | 356 + 495 | in-plane thin-film codes: current in the plane of ONE flat tape (stream function), striated or meandered, in a perpendicular field; `fastfilm` uses an FFT block-Toeplitz kernel along a long tape | no (decided 2026-11-24); `fastfilm`'s converged B1 result kept as reference data | B1 (`val_surfT`, `val_strip2d`) |
| `striation/norris_1d.py` | | Norris transport loss | merge into tests | analytic reference |
| two 2D drivers of one magnet in `striation/` | | superseded by sc2d (reproduced to all digits) | no | |

Traps to carry: per-unit-length 2D cannot represent a finite ρ_c (lumped turn length can); `Model2D.M` is per
unit length; `Images.quarter_odd()` forces terms to zero, differently on and off axis; `iron.solve()["A"]` is
the total potential; the applied field must reach the iron; B from P1 ψ near the axis is noise.

**Iron, 0.12.0 (2026-11-26).** `sc2d/iron.py` ported with its coupling into `Model2D` (residual, Jacobian,
Kc(B), harmonics, energy), now also into `step_net` / `run_circuit`. Reference: static solves and runs of the
old code in both metrics (a ring, a quarter yoke with held nodes driven to 1.9 T, a barrel, a ball in an applied
field, a pancake in a ring driven to 1.5 T): Cartesian operators to 1e-12, states and runs to solver tolerance;
axisymmetric to 1e-8 measured (1e-6 asked), except where the old kernel was wrong. Independent: both BEM
identities, a cylinder against images, harmonics against the image rule, the ball's closed form, mirror
symmetry, reciprocity, the energy identity. HTS14 (`docs/dev/profile_2d/time_hts14.py`): losses, B1 and b3 equal
to the old code's to 14 digits.
What was wrong before, in the old code:
- `dl_linear_axi`: the field next to the axis (see the 0.9.0 note below; fixed as planned there: the remainder
  differenced with frozen coefficients, the coefficients' derivative c / (2 r) applied analytically to
  (closed form - quadrature), the axis value from a tiny radius).
- `dl_linear_axi`, found during this port: the remainder was integrated by one plain Gauss rule at any
  distance. For a point closer to the edge than about 3/4 of its length it is smooth only on the scale of
  that distance: 7e-4 error at 0.06 edge lengths off the edge, and 1.3e-4 on the self term of an edge that
  ends on the axis (the radius varies from zero to twice its mean along it), which shifted the state of the
  validation ball by 1.5e-5. Now a rule graded geometrically towards the foot of the point for those pairs:
  1e-9 or better against brute-force quadrature everywhere tested, and the identity "double layer of a
  constant = 1/2" holds to rounding (2e-9 before).
- A sheet inside the iron was computed without complaint (the old ball tests carried their currentless
  solenoid inside the ball). Refused now.
- The iron's Newton was undamped and reported nothing when it ran out of iterations: a ring driven to 2.7 T on
  a B-H curve with hard kinks did not converge in 30 iterations, from a cold or a warm start (my first
  reference case was such a state, stored unconverged). Now a solve that plain Newton has not converged in 12
  iterations starts again with backtracking on the residual norm, the state carries `converged`, and the sheet
  solver rejects a step whose iron did not converge. (Backtracking from the first iteration was tried and
  dropped: it converged the hard case but took 18 iterations instead of 8 on the saturated ball, the unscaled
  residual norm being a poor merit function there.)
- The state's `b2` and `nu` were those of the previous Newton iterate (zero for linear iron from a cold start).
What was wrong in this port on the way: my first tuned reference case had the conductor's corner inside the
iron shell (the inductance came out grossly asymmetric: that is how it was noticed); my first tolerance text
for the axisymmetric comparison assumed 1e-4 differences that were in fact 1e-8.
Not ported: `hts14_yoke_mesh`, `rect_yoke_mesh`, a second magnet's yoke mesh (magnet-specific, need gmsh), the unused
free-constant branch of the solve. New: `disc_mesh` (structured, no gmsh), `Iron.B_iron`, `Model2D.iron_state`,
the iron in `bz_axis` / `field_at` / `psi_at`, the iron's share of `Dnum`, the run report's iron section.

**Quench, 0.13.0 (2026-11-26).** New as a solver: `em2d/quench.py` (`Adiabatic`, `Conduction`) hooked into
`Model2D.run` and `run_circuit`, with the fixed-point step of the research code's coupled 3D drivers
(`docs/THERMAL3D.md` 7.2). What the research code had in 2D was the adiabatic heating inside
a magnet's energy-extraction model in `sc2d/models/` (`T += dt q / (A cv(T))`, the lagged update that does not conserve energy) with its
magnet-specific laws; ported from it as generic laws: `sheet.Stabilised` (its `RebcoStack`) and `sheet.OhmicT`
(its `CuWire`). Not ported: `rebco_thermal.JcTScale` and `cv_stack` (one magnet's data); `KcOfT` takes any models.
**`cu_props.rho_cu` was wrong at low field** (see `KNOWN_ISSUES.md` 0.13.0) and `materials/copper.py`, a
faithful port since 0.1.0, with it; the old-code comparison of `rho_cu` now holds only where the Kohler fit is
inside its range, which the test states.

**HTS14 benchmark, 0.12.1 (2026-11-26, D13).** `sc2d/models/hts14.py` (build, turns, geometric field) and
`iron.hts14_yoke_mesh` ported as `benchmarks/hts14.py` with the B-H table and two yoke meshes as package data.
Not ported: its `split`, `per_turn` and metal-insulation helpers (studies, D7). The old slow tests
(`tests/test_iron.py`: geometric field and stored energy against GetDP) run in 2 s here and are in the unit
tier on the coarse yoke mesh; the reference tier has the fine mesh, all six currents and the first ramp.

**Circuits, 0.10.0 (2026-11-26).** `step_circ` and `step_net` were two copies of one Newton loop in the research
code; here `step_circ` calls `step_net` with a `Diagonal` network. New, because the research code had no time
loop for circuits (four drivers each wrote their own): `Model2D.run_circuit`, with breakpoints, events that
switch the network, geometric or error-driven steps, energy books and the run report. Differences from the
research code, all in `KNOWN_ISSUES.md` 0.10.0: the Newton systems are solved iteratively to 1e-10 (at the
1e-6 of the prescribed-current solver Newton stalls on micro-ohm contacts); the line search treats the linear
constraints as closed at the solver's accuracy, not at 1e-9 of the current scale; `TurnLadder(mult=1)` by
default. Not ported: the magnet models that used circuits (a no-insulation racetrack, the energy-extraction model, `hts14.py`
MI abort: applications, D7); the generic content of their tests is carried (lumped length with the return leg as
an image, ladder against rows, diode slope).

## 3D electromagnetics (`rebco_ai.em3d`, Phase 3)

| Old module | Lines | Purpose | Status | Reference test |
|---|---|---|---|---|
| `striation/surfT_img.py` | 608 | surface-T with images, transport current, waveforms, AC loss, moment | port (core) | `tests/test_surfT_solver.py` |
| `striation/surfT.py` (solver part), `surfT_fast.py` | 247 + 318 | dense and compressed operators, Schwarz preconditioner | merge into the above | |
| `striation/surfT_contact.py`, `mortar.py` | 280 + 250 | N sheets with resistive contacts, exact mortar (planar and chart) | ported (0.27.0): `em3d/mortar.py` and `Model3D(contacts=...)`; the chart mortar's seam handling and periodic shifts (`mortar_matrices_chart`) are not ported and not needed: curved contacts are taken pair by pair in space since 0.36.0 (`mortar.face_overlap_matrices`, from `heat_iface.face_face`); the lumped contact form is not ported | `tests/unit/test_em3d_mortar.py`, `test_em3d_contact.py` (research code to 6e-10) |
| `striation/surfT_pc.py` | 493 | periodic multi-strand cables | **ported 0.45.0** as a property of the mesh's unknown map (`SurfaceMesh(parallel=)`): 'open' and 'series' are prescribed strand currents (always there), 'parallel' makes the strand currents unknowns in a difference basis, as the research code did; contacts between joined strands through the model's own `contacts=`. `Model3D` is the solver: no second one | `tests/unit/test_em3d_strands.py`: research solver to 7e-10 (one and two layers), closed forms for the circulating current and for strands in contact. G1–G7 open (they need the stack / Roebel generators and the angle-dependent fit) |
| `striation/iron3d.py`, `surfT_iron.py` | 608 + 111 | 3D FEM-BEM iron (total scalar potential) and coupling | **ported 0.44.0** (`em3d/iron.py`, the coupling in `em3d/model.py`): compiled kernels, the boundary system by GMRES, the 2D solver's B-H curve; the coupling gained the flux through holes (missing in the research code: a ring round an iron sphere lost inductance) and a secant between passes; `IRON_OP_BYTES`' silent fallback is an error here | `tests/test_iron3d.py` (the sphere cases, as `tests/unit/test_em3d_iron.py`) |
| `striation/halbach.py` | 149 | permanent magnets as remanence | **ported 0.44.0**, the general parts: `em3d.volume.annulus_tets` (`ring_mesh`), `em3d.iron.halbach_remanence` (`remanence`), the closed forms as tests (with the exact 2D solution for a recoil permeability, which the research code only quoted as 2.4 %). Not ported: `thickness_for`, `tilt_y`, `place`, `merge` (one study's assembly of several cylinders: D7) | `tests/test_pm3d.py` |
| `striation/volT.py`, `volT_fast.py`, `volT_circuit.py` | 534 + 140 + 162 | volume eddy currents, T with Whitney edges, holes, coils in circuits; a clean-room reproduction of RAT-EC | **port** (D17, 2026-11-27). 0.31.0: `volT` and the operator of `volT_fast` as `em3d/volume.py`, `kernels/tet3d.py` (research code to 1e-14; TEAM 7 in `benchmarks/team7.py`). 0.32.0: time stepping (`VolumeModel.run`, the scheme of `volT_fast.LinearStepper` written on the linked flux, so that the excitation and not its rate is the input). Not yet: `volT_circuit` | `tests/unit/test_em3d_volume.py`, `test_benchmark_team7.py`; sphere by closed form; the ring check (`val_ring.py`) not ported |
| `striation/volT_circuit.py` (again), the circuit part of `ec3d_couple.py` | 162 | coils in circuits coupled to the eddy currents; `coil_inductance` | **ported 0.42.0** as `Model3D.run(network=)`, `step_net` (a bordered Newton step for terminals, electrodes and source coils, with the 2D network interface) and `kernels.segments.self_inductance`, `mutual_inductance`, `inductance_matrix`. Not ported: its Schur-complement preconditioner (the border is eliminated with the model's own solves) and its error-driven BDF2 loop for circuits | `tests/unit/test_em3d_circuit.py` |

**volT against RAT-EC** (`../docs/projects/ec3d-volume-T.md`, 2026-10-23). The two agree in accuracy on all the
published cases (TEAM 7 within 2.2 % RMS of RAT-EC at 50 Hz). volT is far slower in the time domain: about
20–30 min for a 42k-unknown discharge against RAT-EC's 30 s on an H200 GPU, roughly 50×. RAT-EC was then run
CPU-only on lxplus in its own container for a same-hardware comparison (`striation/ratec_job.py`, 2026-10-27):
ring 529 s, sphere 1263 s and TEAM 7 9571 s wall time, in `~/Documents/surfT/results/ratec/`. The matching volT
timings on the same node and a written comparison were not found. **To do before deciding:** run volT on the
same cases on a comparable node, then choose between porting volT and building on rat-dynamic.
| `striation/ec3d_op.py`, `ec3d_couple.py`, `ec3d_contact.py` | 315 + 270 + 421 | one operator for sheets + volumes + circuits; current transfer (NI/MI) | `ec3d_op` ported 0.33.0 (`em3d/mixed.py`, used by `Model3D(volume=)`; research operator to 3e-10). `ec3d_couple` (circuits, copper in parallel with the tape, adiabatic heating) and `ec3d_contact` (curved contacts, electrodes) not yet | `val_contact_flat.py`, `val_ec3d_*` |
| `striation/ac_tools.py` | 68 | linear frequency response, coupling time constants | ported 0.35.0 (`em3d/ac.py`; also with contacts and a volume in the model) | `tests/unit/test_em3d_ac.py` |
| two magnet-specific law files of `striation/` | | magnet-specific sheet laws | case | |
| `striation/surfT_contact_v1_lumped.py`, `cable_pc_dbg.py`, `cable_angle.py` | | marked obsolete | no | |

Traps to carry: `IRON_OP_BYTES` cliff; `ec3d_couple`/`ec3d_contact` still pass `atol=0`; M_near indefinite but
the best preconditioner; Toeplitz long straights only with a uniform shear; stream every record.

## Thermal (`rebco_ai.thermal`)

| Old module | Lines | Purpose | Status | Reference test |
|---|---|---|---|---|
| `striation/heatfem.py` | 443 | P1 FEM, enthalpy form, implicit Euler, Newton, anisotropic, axisymmetric | **ported 0.11.0** (`thermal/fem.py`; tests in `tests/unit/test_thermal.py`) | `tests/test_heatfem.py`, `test_heatfem_axi.py`, `val_heatfem.py` |
| `striation/heat_iface.py` | 442 | mortar interfaces between non-matching meshes: face-face, edge-face, edge-edge. **`Interface(n_layer=n)` resolves an insulation layer through its thickness with n − 1 internal temperatures** (since 2026-10-28, 60d34fc) | **ported 0.11.0 in part** (`thermal/interface.py`: `Interface`, `edge_edge`, `axi_width`); the face-face overlap 0.36.0 (`em3d/mortar.py`, for the electric contact; research code to 5e-16); `thermal.face_face` and `thermal.edge_face` 0.37.0 (`tests/unit/test_thermal_3d.py`): the module is ported in full | `tests/test_heatfem.py` (150 µm Kapton between copper shells: n_layer 1 is 1.7 K off, resolved layer converges at 2nd order), `val_heatfem.py` step 9 |
| `sc2d/thermal2d.py` | 134 | separate 2D finite-volume code for the MI abort, properties lagged one step | no: replaced by `thermal.fem` in 2D (retired 0.11.0) | its lagged-cv update is the non-conserving scheme the parent CLAUDE.md warns about |

**The multi-node contact in 2D.** `heatfem` is dimension-agnostic: a 2D cross-section is the same code with
z = 0 (tapes as line blocks), and axisymmetry is `Block(axisym=True)`. Facing tapes in 2D pair through
`edge_edge`, which feeds the same `Interface`, so `n_layer` should work in 2D already. It is only **tested** on
3D shells. The port adds 2D Cartesian and axisymmetric tests of the resolved layer against a 1D line-element
reference.

**Thermal, 0.11.0 (2026-11-26).** Reference: four runs of the old code with every ingredient at once (two blocks
on non-matching meshes across Kapton as a law and resolved, an anisotropic layup, a tape sharing nodes, a
T-dependent link, cooling with h(T), a held edge, a load), Cartesian and axisymmetric: temperatures agree to
1e-6 K over 12 steps, operators to 1e-12. Differences from the old code:
- **`axi_width` was wrong in the old code** (each pair's integral of r divided by the total overlap length,
  not the pair's: footprints too small by pair length / total length). Fixed, and moved to the layer's
  mid-surface (second order in t/r instead of first). The reference runs pass the old widths in as numbers.
  The old function had no caller and no test in the old repository.
- **GMRES's convergence flag is checked.** The old `step` did `dx, _ = gmres(...)` with `atol=0.0`: both of the
  parent CLAUDE.md's GMRES rules broken in one line. Now: an absolute floor tied to Newton's own residual
  tolerance; a stale factorisation is rebuilt once; if GMRES still fails the exact Jacobian (with the dk/dT
  term, assembled sparse) is factorised. Never triggered in the tests (`stats["exact_factorisations"]`).
- A step is rejected when Newton does not converge, not only when a node moves too far.
- The reference case uses stainless steel, not Hastelloy, in its layup: Hastelloy's k was replaced in 0.4.0.
- `Interface.area` is now the area per pair; `HeatModel` refuses blocks that disagree on `axisym`; `Interface`
  refuses an empty pair list; `mesh.edge_areas` gives the exact lumped boundary areas of revolved edges.
- CHOLMOD (through `pcsolve`) is not used; SuperLU only.
The old tests on 3D shells and tetrahedra (`val_heatfem.py`: sphere, cube, face-face, edge-face) came with the
3D solvers in 0.37.0 (`tests/unit/test_thermal_3d.py`). Their 2D counterparts are (eigenvalues, time order, enthalpy, Robin,
annulus with Kirchhoff transform, Wilson front, edge-edge overlap and equilibration, layer capacity, resolved
layer), plus all seven axisymmetric tests.

| `*_heat.py` (pancake3d and two magnets) | | magnet-specific heat models | `pancake3d_heat` and `pancake3d_run` **ported 0.40.0** as `benchmarks/pancake3d.py` (`build`, `heat`) with `docs/dev/profile_3d/pancake3d.py`; the research run on the same mesh reproduced (voltage to four digits, temperatures to 1 mK), 30 to 35 times faster on another machine. The terminals of `ec3d_contact` (an electrode over triangles through a layer) are `Model3D(electrodes=[dict(sheet_triangles=, rho=)])`. The two magnets' heat models: applications | FiQuS Pancake3D: `tests/unit/test_benchmark_pancake3d.py` (six turns); the whole case is a profile run |
| the coupling scheme of a magnet's heat driver and of `pancake3d_heat.py`; `val_nzpv_tape.py` | 153 | currents and heat stepped together in 3D (fixed point per step); a normal zone along a tape against 1D | **ported 0.37.0** as `em3d/quench.py` (`Conduction`), `Model3D.run(thermal=)`; the research case reproduced (front at 3 ms 17.84 against 17.83 mm) | `tests/unit/test_em3d_quench.py` |

Traps to carry: exact lumped-capacity shares in axisymmetry; integrate the enthalpy, never Σ cv ΔT.

## Run control and cluster

| Old module | Status | Notes |
|---|---|---|
| `striation/lxplus_bridge.py`, `job_ctl.py`, `job_watcher.py`, `cluster/*` | replace | new design: jobs dropped on EOS, picked up by a scheduled job on lxplus (`ROADMAP.md`, Phase 1). The old bridge keeps serving the old code until then. |
| `tools/runs_index.py` | no | superseded by the run report (every run documents itself) |

## Not ported (stay in the old repository)

- **Drivers** (`drivers/*`, `striation/*_run.py`, `cable_pc.py`, `sweep.py`, `mac_sweep.py`): each becomes an
  example or a reference test once its solver is ported, or nothing.
- **Plots, renders, movies** (`plot_*`, `render_*`, `movie_*`, ~60 files): replaced by the run report and the
  examples.
- **Validation scripts** (`striation/val_*`, `test_*` in `striation/`): turned into tests where they are listed
  above, otherwise left.
- **Project tools** (`tools/*`: magnet studies, iron3d_check and others): these are studies, not
  library. Their results live in `../docs/projects/`.
- `striation/design_data.py` (generated), `ncable_tier1/2.py` (a study).

## Answers (2026-11-24, B. Auchmann)

1. **Applications are out of scope** (D7). The
   magnet studies live in their own sessions, versioned elsewhere if needed, and use this package. Their
   geometry and design code (~4000 lines) is not ported here. Benchmarks
   with confirmed results (HTS14, PSI stack, FiQuS Pancake3D, TEAM 7) stay as reference tests.
2. **Thin-film codes:** not ported (findings below). Their B1 result stays as reference data.
3. **RRI data** is the Robinson Research Institute database (`../23536374`); the fits are the Senatore
   Lorentzian/Gaussian decomposition. Both rows are in the materials table.
4. **Multi-node thermal contact** exists (`heat_iface.Interface(n_layer=n)`); the first draft of this map
   missed it. It needs 2D tests, not a new implementation.
5. **Bulk eddy currents:** the T formulation of `volT` is enough for most applications.
6. **"5-turn coils"** was the PSI 5-tape benchmark, which is a straight stack. It stays a reference test (E1–E3).
7. **The block drivers of the screening solenoid** are application code (not a quench study): they go to
   that study's session.
8. **Cluster:** a new EOS-based job flow replaces the ssh bridge (Phase 1).

## Findings on the thin-film codes (decided: not ported)

There is no switch in the code that marks a module as retired. Two modules carry a `SUPERSEDED` docstring
(two 2D drivers of one magnet, both replaced by sc2d with tests that reproduce them). For the rest, usage has to be
read off the import graph and the job records:

- `thinfilm.py` and `fastfilm.py` have not changed since the 2026-10-08 baseline. Their only users are
  validation scripts and early drivers (`val_strip*`, `val_surfT`, `run_fast1`, `run_meander`, `sweep`,
  `decay`, plots). None of these appears in the 1,800 recorded lxplus/Mac jobs.
- They are **not** an older version of sc2d. sc2d solves a cross-section, with current along z.
  thinfilm/fastfilm solve the current flowing in the plane of one flat tape: striated or meandered
  filaments in a perpendicular field.
- That problem is now covered by the 3D surface-T solver (a flat tape is a special case). `fastfilm`'s
  result is the reference of check B1, where 3D and fastfilm agree within 1–3 %.
- **Recommendation:** do not port them as solvers. Keep `fastfilm`'s converged B1 result as reference data
  for the 3D tests. If striated-tape studies later need a much faster special-case solver, `fastfilm`'s FFT
  block-Toeplitz approach is the template.

## 2D core, status 2026-11-25 (0.7.0)

| New module | From | Agreement with the old code | Not carried over yet |
|---|---|---|---|
| `kernels/log2d.py` | `sc2d/kernels.py`, complete | 1e-10 (and independent quadrature tests) | — |
| `linalg/stepctl.py` | `striation/stepctl.py`, complete; since 0.43.0 with a second-order estimate for BDF2 that the research code did not have | used inside the model runs below, 2D and (0.43.0) 3D | — |
| `em2d/model.py` | `sc2d/model.py`: `Sheet`, `Model2D` dense core in both metrics (`step`, `run`, books, `harmonics`, `moment`, `shielded_state`, `inductance_uniform`; since 0.9.0 `Axisymmetric`, `field_at`, `bz_axis`, `psi_at`, `moment_z`) | bit for bit on seven small runs and on PSI E1-E3 (0.7.0); six axisymmetric runs to 1e-14 with the direct solve, 1e-13 with the default (0.9.0) | `CompressedM`/`CompressedOp` and the metric's `pair_kernel`s, iron hooks and `bem_pot`, `step_circ`, `step_net`; the `SC2D_NO_EQUIL` switch (dropped) |
| `kernels/ring.py` | `sc2d/kernels_axi.py`: filament kernel, Galerkin, field and flux function of a band, their matrices | 1e-10 where the old code was accurate; documented differences in the far field, below | `dl_linear_axi` (with the iron) |
| `benchmarks/psi_stack.py` | `sc2d/models/psi_stack.py` | bit for bit | — |

**0.8.0: the linear solve is no longer the research code's.** `Model2D._lin_solve` was a dense solve per
Newton iteration (stale-LU GMRES above 2000 unknowns); it is now flexible GMRES on the matrix-free Jacobian
with a kept single-precision inverse (`linalg/gmres.py`, `em2d/_assemble.py`; reasons and measurements in
`PROFILE_2D.md`). `linear = "direct"` keeps a dense solve for cross-checks; with it the old results are
reproduced to 1e-14 on the loss (the scaling differs from the old three-pass equilibration). `_kc_jacobian` returns the
two element vectors (cx, cy) instead of the dense matrix R.

Benchmark definitions live in `rebco_ai.benchmarks` (shipped, so that anyone can run them), not in `examples/`
as first planned.

**0.14.0: compression.** `linalg/hmat.py` (from `striation/hmat.py`: `KernelHMatrix`; the point-kernel
`HMatrix` of the 3D solvers comes with them), `em2d/compressed.py` and `Model2D._lin_solve_compressed` (from
`sc2d/model.py`: `CompressedM`, `CompressedOp`, the compressed branch of `_lin_solve`), with the old tests
ported (`test_hmat.py`, `test_em2d_compress.py`). The compressed OPERATORS are the research code's, to the ACA
tolerance. What is not:

- **The near part of M is a truncation of M, not Dx^T (P truncated) Dx.** A stream-function unknown is a
  dipole; where a cluster boundary separates its two elements, the research code's near part held one of two
  entries of P that should cancel. Entries of M_near wrong by 0.6 of the largest entry of M, eigenvalues of
  both signs larger than any M has (test `test_the_near_part_is_a_truncation_of_M_not_of_P`). The parent
  repo's notes record the symptom ("M_near is indefinite, and that is not the thing to fix") and three
  repairs that failed; this was the cause. Iterations per Newton system on HTS14 at 4560 unknowns: 135 -> 53.
- **The far field of the uniform sheet currents is in the preconditioner** (`_sheet_preconditioner`: change of
  basis, sparse LU of the internal unknowns, dense Schur complement). 53 -> 14 iterations. The research code's
  attempt at a per-sheet coarse space (additive, on the full Jacobian) made things worse; this one changes
  the matrix that is factorised instead.
- **Kc(B) stays in the Newton Jacobian** (matrix-free through the compressed field operators). The research
  code's compressed path could only lag it.
- **Flexible GMRES without restart** on the true residual (`linalg/gmres.py`), instead of restarted scipy GMRES;
  a preconditioner that never converged is not factorised again.
- **ACA:** a block that stops at the rank limit is stored exactly or refused (it kept its factors); a dead row
  starts a search on probe columns (after six dead rows the block was declared zero); a block on which the
  kernel vanishes is not stored.
- **The product is serial unless asked** (`threads`), and threaded only for large matrices.
- Not ported: far-field lumping (`lump`), the separate Gauss orders `order` / `near_order` (the ring kernel
  grades its own order by distance since 0.9.0).

**0.9.0: the axisymmetric metric.** `kernels/ring.py` and the `Axisymmetric` metric of `Model2D`, with the old
tests ported (`test_kernels_ring.py`, `test_em2d_axi.py`). Three things are not the research code's, all in the
far field:

- `m_ring` and `ring_b` sum power series for k^2 < 0.2 instead of using elliptic integrals at every modulus.
  The old forms are exact but cancel: m loses 16 eps / k^4 of relative accuracy (two terms of size 1/k cancel
  to k^3: 2e-12 for rings ten radii apart, everything at 1e4 radii), B_r 30 eps / k^4, B_z 4 eps / k^2. The
  absolute error was always small against the near terms, so no dense result of the old code is affected, but
  it is a relative noise floor under the distant entries of a long solenoid's matrices, the kind that defeats
  low-rank compression (the old notes record exactly that failure for the singular split). Checked against
  60-digit arithmetic: 1e-15 on the series, 9e-14 on the elliptic branch. Two entries of the reference set
  differ from the old code for this reason (1.1e-10 in m, 4.8e-9 in B_r), within the old code's own bound.
- `seg_field_axi` drops the line-current split away from the band (the old code gated only the second
  subtraction): far away the split adds and removes (d/a)^2 times the answer.
- `potential_matrix_axi` and `field_matrix_axi` grade the Gauss order by distance (3 to 8 points per segment
  for distant pairs; the full order with the singular split for near ones) instead of the full order
  everywhere: P 7x and the field operators 2.4x faster to assemble, entries equal to 5e-14 relative.
  `graded=False` is the old rule.

**Defect found in the old `dl_linear_axi`, not ported.** The field of the double layer (the gradient of the
boundary representation the iron coupling uses) is wrong next to the axis: for an edge 1.25 edge lengths from
the axis and a point as far from the edge, B_z is off by 44 % at r = 2.5e-4 edge lengths, by 1e-4 at 2.5e-3 and
right (3e-8) from 2.5e-2. The value D itself is right (1e-10 against brute-force quadrature). Cause: the
remainder is differentiated by central differences with coefficients that go like sqrt(r); their truncation
error, divided by r, swamps the answer. The on-axis branch (2 D / ha^2 at ha = 0.05 edge lengths) is off by
1e-3 for the same edge, not the 1e-6 its docstring states, because D is r^2 only well inside the edge's own
radius. Fix when porting the iron: difference the remainder with the coefficients frozen and add their
derivative analytically, acting on (closed form - Gauss) of the two subtracted pieces; then take the axis value
at a tiny radius. This matters for a field point within 1 % of an edge length of the axis and within two edge
lengths of iron, so the old ball benchmark and the screening-solenoid yoke were probably not affected; nobody
has checked.

Old tests not carried: the two that step a free decay through `step_circ` (the L/R ring and the four-pancake
spectrum). The same L-R network is tested through prescribed currents and the voltages they return
(`test_coupled_rings_return_the_voltages_of_their_L_R_network`); the decay tests come back with the circuits.

**0.15.0: Joule heat of turn-to-turn contacts.** Not a port of a module. The research code had it in one
magnet's driver (`drivers/hts14_mi_abort.py`: contact powers into `sc2d/thermal2d.py` through `face_source`,
half into each of the two turns a contact joins, untested). Here: `TurnLadder.heat` (shares per contact and
circuit; by default each contact into the turn it shunts, because half-and-half on a ladder with one contact
per turn heats the two end turns unequally, 0.5 and 1.5 contacts: an artefact), `Model2D.network_heat` (W per circuit to element powers, uniform
over the circuit's surface, lumped turn lengths respected) and a `network` book in both thermal variants.
A network of one's own takes part by having `heat(t, I, z)`.
Finding on the way: the heat source of the 0.13.0 coupling is implicit Euler's book, so a discharge deposits
less than the field releases, by `Dnum` (13 % with the default step growth on a no-insulation discharge).
The research driver had the same property and did not look at it. Recorded in `KNOWN_ISSUES.md`. Adding the
numerical dissipation to the heat, proposed first, was examined and rejected: exact on a free decay, wrong by
factors with a supply connected (`PROFILE_2D.md`, "Which loss book").

**0.17.0: second-order time integration (`scheme="bdf2"`).** Not a port: every solver of the research code is
implicit Euler. A BDF2 step is an implicit-Euler step of length dt / a0 from the combination
c1 y_n + c2 y_(n-1) of the last two states, for every quantity the equations differentiate (M x, the yoke's
reaction potential on the sheets, the applied potential, the circuit currents through `Llump`), so `step` and
`step_net` are unchanged but for one argument (`Aext_old`) and the time loops form the combinations. The
linear solvers see an ordinary step with a shorter dt. With it: the heat source of the thermal coupling
becomes the trapezoid of the element powers, and both loops keep a trapezoid book of the supply's work
(`Wsrctr`). The default stays implicit Euler: the reference tests compare with the research code to 1e-8.

**0.18.0: permanent magnets in the 2D iron solver.** Not a port. A magnet is H = nu (B - Br) in a region of the
iron mesh (`IronMesh(region=...)`, `Iron(mesh, {region: law})`, `materials.bh.PermanentMagnet`): one load
vector in the finite elements, int nu (Br_x dw/dy - Br_y dw/dx), the same expression in (z, r) for the
axisymmetric metric (no 1/r), nothing new in the boundary elements. The energy gains -1/2 int H . Br.
`Iron.bh` remains the law of a mesh without regions; `Iron.laws` holds them all.

**0.19.0: signed field angles in 2D.** The research code's 2D solver folded the field angle for every law;
its 3D cable solvers evaluated the measured fit at the signed angle (`jc_fit.sigma_c_signed`, "REBCO side =
mesh normal"). Here the 2D model multiplies the normal field component by the sheet's `face` where it calls
the laws (Kc update and the Kc(B) Jacobian), and `KcFromFit(signed=True)` evaluates
`SenatoreFit.sigma_c_surface` at atan2(Bn, Bt). The Fleiter law is symmetric in both codes.

**0.20.0: the first piece of the 3D port, the near-field integrals on triangles** (`kernels/tri3d.py` from
`striation/nearfield_nb.py`). Same arithmetic. Two findings in the old module:
- its 7-point quadrature constants had ten digits and its weights summed to 1 - 4e-10, so every outer
  integral was low by that fraction; the constants are now computed from their closed forms, and the
  comparison with the old values holds to 2e-9 (all of it this);
- the self term (the diagonal of the 3D inductance matrix) was integrated with the outer triangle cut 4 x 4,
  which is 3.8e-4 too high; the closed form (Eibert and Hansen 1995) is `self_integral_exact`. Which of the
  two the 3D solver uses is decided when it is ported: the reference tests against the old solver need the
  old value, the solver should have the exact one.

**0.21.0: the dense 3D stream-function model** (`em3d/mesh.py`, `operators.py`, `model.py` from
`striation/surfT.py`: `SurfaceMesh`, `laplace_P`, `build`, `resistive`, `ramp`, `rect_mesh`). In SI units; the
research code's dimensionless results are reproduced with Kc = 1 A/m, Ec = mu0 V/m, lengths in metres
(nodal T on a flat, a bent and a striated strip to 2.5e-10, with its 4 x 4 quadrature of the diagonal).
New against the old module: holes as unknowns, with the flux through the hole in their equation (the old
code held T = 0 on every boundary node); sheet laws from `materials.sheet` instead of a built-in power law;
any direction and waveform of the applied field; BDF2; loss and energy books; the exact diagonal; a report.
Independent check that the old code did not have: a flat ring against the axisymmetric 2D solver (current,
moment, loss, energy within 0.5 %).

**0.22.0: images, periodic strips, transport current; the point-kernel H-matrix.**
`em3d.operators` (`Images`, `near_field` with images, from `striation/surfT_img.py` `ImgFastM`),
`SurfaceMesh(merge=...)` with terminals, `Model3D(images=..., run(currents=...))`.
`linalg/hmat_point.py` replaces `striation/hmat.py` `HMatrix` and `hmat_img.py` `ImgHMatrix` together: the
same products to the ACA tolerance; set-up 3.7 to 5 times faster (blocks compressed in threads), half the
memory (symmetric image sets stored once), products 1.2 to 1.4 times faster.
A bug of mine on the way, caught by comparing a periodic cell with the same strip written out: the outer
triangle of an image pair was taken from the first image instead of from the mesh (loss off by 80 %).

**0.23.0: the compressed 3D model** (`em3d/compressed.py` from `striation/surfT_fast.py` `FastM` and
`surfT_img.py` `ImgFastM`; the Newton-Krylov loop of `run_waveform` in `Model3D._solve_compressed`).
Kept from the research code because it was measured there: Eisenstat-Walker forcing (its second choice,
gamma 0.9, safeguard), the shifted near kernel for the preconditioner, replacing a factorisation at 1.6 times
the iterations it needed when new. Different: flexible GMRES on the true residual without restart
(`linalg.gmres`) instead of scipy's restarted GMRES; the near-field product in parallel; one H-matrix class.
The hybrid primal-dual Newton (`pdnewton`) is an option since 0.24.0 (`newton = "pd"`); the default is the
primal Newton from a safeguarded starting point, which the research code does not have.
Not ported yet: the factorisation back-ends (`pcsolve`: PARDISO, CHOLMOD), error-driven steps in 3D, the
inductive predictor for a first step with transport current.
