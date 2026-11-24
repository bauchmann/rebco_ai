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
| `examples/` + `tests/reference/` | Magnet and benchmark definitions (HTS14, PSI stack, ROCCO, RS1, NARSIL, FiQuS Pancake3D…) | Not library code |

## Kernels (`rebco_ai.kernels`)

| Old module | Lines | Purpose | Status | Reference test (old) | Traps to carry (parent CLAUDE.md) |
|---|---|---|---|---|---|
| `sc2d/kernels.py` | 274 | 2D log kernel: segment–segment Galerkin, potential and field at points, images | port | `tests/test_kernels.py` | |
| `sc2d/kernels_axi.py` | 526 | ring kernel analogue | port | `tests/test_kernels_axi.py` | double subtraction on the diagonal; switch the singular split off in the far field; self-term cross-check |
| `striation/nearfield_nb.py` | 122 | exact near-field Galerkin integrals on triangles (numba) | port → C++ | `tests/test_surfT_solver.py` | |
| `striation/bsfield.py` | 225 | Biot-Savart of surface currents on triangles, tree code | port, or replace by Rat MLFMM | — | centroid point sources wrong near thin triangles: always with `bsnear` |
| `striation/bsnear.py` | 98 | exact near field for `bsfield` | merge into the above | `tests/test_bsnear.py` | |
| `striation/coil.py`, `striation/linefield.py`, `sc2d/racetrack3d.py` | 76 + 84 + 90 | field of straight current segments, multipoles along an axis | merge | — | |

## Linear algebra and solver control (`rebco_ai.linalg`)

| Old module | Lines | Purpose | Status | Reference test | Traps |
|---|---|---|---|---|---|
| `striation/hmat.py` | 515 | ACA H-matrix, two flavours, one cluster tree | port → C++ | `tests/test_hmat.py`, `tests/test_compress.py` | numba thread count makes the matvec slower |
| `striation/hmat_img.py` | 246 | H-matrix over image sums | merge into `hmat` | | same |
| `striation/pcsolve.py` | 282 | sparse factorisation back-ends for the preconditioners | port | | |
| `striation/coarse.py` | 128 | two-level preconditioner for strand problems | port | | |
| `striation/pdnewton.py` | 86 | primal-dual Newton for the power law | port | | |
| `striation/stepctl.py` | 98 | error-driven step control | port | `tests/test_stepctl.py` | losses from the trapezoid book, not implicit Euler's |
| — | | GMRES wrapper (new) | new | | never discard `info`; nonzero `atol`; restart sized by memory; LU retirement at 1.6 × base iterations; staleness keyed on dt, not hd |

## Materials (`rebco_ai.materials`)

| Old module | Lines | Purpose | Status | Notes |
|---|---|---|---|---|
| `sc2d/materials.py` | 145 | power law, Kc models (const, Kim, Fleiter, table), Cu in parallel, ohmic | port | Fleiter low-field fix: B_eff = √(B² + 0.6²) T, Jc ≤ Jc,ab |
| `striation/jc_fit.py` + `fit_n.py` + `fit_pert.py` + `robinson.py` | 76 + 26 + 117 + 33 | smooth Jc(B,T,θ) and n of the Robinson dataset (SuperOx/FFJ) | port the evaluation; **data** for coefficients | Robinson raw data is private (`rebco_ai_private_data`) |
| `striation/fit_global*.py`, `fit_mem.py`, `fit_pert2.py` | | fitting scripts | data / no | keep the results, archive the scripts in the old repo |
| `striation/rs1_jc.py` | 57 | RS1 conductor Jc(B,θ) from Robinson tables | merge into the Robinson module | |
| `sc2d/sst.py`, `striation/sst_lift.py`, `striation/sst_angular.py` | 262 + 47 + 91 | Shanghai SC tape Ic(B,θ,T): Babouche et al.; Peixoto lift factors | port | SST fit JSONs are private |
| `striation/mdi_jcn.py` | 140 | Kc and n per sheet element from the Robinson fit | merge | |
| `striation/jc_superpower.py` | 57 | STEAM library's SuperPower fit, re-implemented | port, cite the source fit | STEAM material library has no licence: keep it a reimplementation |
| `striation/cu_props.py` | 31 | ρ_Cu(T, RRR, B), cv (NIST/CUDI) | port | |
| `striation/heatmat.py` | 220 | k(T,B), cv(T), enthalpy h(T) for the heat solver | port | |
| `striation/rebco_thermal.py` | 72 | heat capacity of the RS1 soldered stack, Jc(T) scaling | merge into the above | |
| `striation/thermal_transport.py` | 83 | k, diffusivity, NZPV | merge | **`k_cu` is Wiedemann-Franz, up to 1.8× too high at 30-80 K**: use the NIST fit only |
| (RRI data, Senatore presentation data) | | | **?** | see open question 3 |
| B-H curves (in `sc2d/iron.py`, `iron3d.py`) | | ROXIE B-H table, packing factor | move here | B_eff = f·B(H) + (1−f)·μ0H, f = 0.985 |

## Geometry and cable generator (`rebco_ai.geometry`)

| Old module | Lines | Purpose | Status | Reference test |
|---|---|---|---|---|
| `striation/surfT.py` (mesh part) | 247 | `SurfaceMesh` and basis | port (split from the solver) | |
| `striation/cable_mesh.py` | 113 | helical CORC / SCSC / oblong (stadium) tapes, filaments | port | G3, G4 |
| `striation/corcN.py` (mesh part), `cable_layers.py` | 398 + 68 | N-layer CORC/SCSC cells | port | G6, G7, `tests/test_corcN_panel.py` |
| `striation/roebel_mesh.py` | 247 | stack and Roebel cables, ribbon strands | port | G2 |
| `striation/t2_mesh.py` | 119 | T² transposed-tape cable | port | G5 |
| `striation/meander_mesh.py` | 70 | meander-striated tapes (DTM) | port | |
| `striation/notch_mesh.py` | 72 | one tape with one notch (T² toy) | case | |
| `striation/meshes.py` | 28 | small mesh builders for validation | merge into tests | |
| `striation/ratjson.py` | 970 | coil geometry from Rat JSON | port | |
| `striation/rs1_geom.py`, `rs1_mesh3d.py`, `rocco_mesh3d.py`, `drt3d_geom.py`, `pancake3d_geom.py`, `esc3d_geom.py`, `rs2_*` geometry | | magnet-specific geometry | case | |

## 2D electromagnetics (`rebco_ai.em2d`, Phase 2)

| Old module | Lines | Purpose | Status | Reference test |
|---|---|---|---|---|
| `sc2d/model.py` | 1262 | `Model2D`: sheets, groups, circuits, implicit Euler, Newton, harmonics, energy, axisymmetric branch | port, split into model / solver / post | `tests/test_sheets.py`, `test_sc2d_axi.py`, `test_rs1_port.py`, E1–E3, D4–D7 |
| `sc2d/iron.py` | 652 | P1 FEM + collocation BEM iron, nonlinear | port | `tests/test_iron.py`, `test_iron_axi.py`, D1, D2, D7 |
| `sc2d/circuit.py` | 100 | circuit networks (`step_net`) | port | `tests/test_narsil.py`, `test_rs1_esc.py` |
| `striation/mdi_block.py`, `tile_correct.py` | 245 + 95 | overlapping-block decomposition with the long range made external | **?** | — |
| `striation/thinfilm.py`, `fastfilm.py`, `decay.py`, `norris_1d.py` | 356 + 495 | single-tape thin-film codes (stream function; FFT Toeplitz long tape) | **?** | `val_strip*` |
| `striation/rs1_2d.py`, `esc_2d.py` | | superseded by sc2d (reproduced to all digits) | no | |

Traps to carry: per-unit-length 2D cannot represent a finite ρ_c (lumped turn length can); `Model2D.M` is per
unit length; `Images.quarter_odd()` forces terms to zero, differently on and off axis; `iron.solve()["A"]` is
the total potential; the applied field must reach the iron; B from P1 ψ near the axis is noise.

## 3D electromagnetics (`rebco_ai.em3d`, Phase 3)

| Old module | Lines | Purpose | Status | Reference test |
|---|---|---|---|---|
| `striation/surfT_img.py` | 608 | surface-T with images, transport current, waveforms, AC loss, moment | port (core) | `tests/test_surfT_solver.py` |
| `striation/surfT.py` (solver part), `surfT_fast.py` | 247 + 318 | dense and compressed operators, Schwarz preconditioner | merge into the above | |
| `striation/surfT_contact.py`, `mortar.py` | 280 + 250 | N sheets with resistive contacts, exact mortar (planar and chart) | port | `tests/test_contact.py`, `val_mortar_*` |
| `striation/surfT_pc.py` | 493 | periodic multi-strand cables | port | G1–G7 |
| `striation/iron3d.py`, `surfT_iron.py` | 608 + 111 | 3D FEM-BEM iron (total scalar potential) and coupling | port | `tests/test_iron3d.py` |
| `striation/halbach.py` | 149 | permanent magnets as remanence | port | `tests/test_pm3d.py` |
| `striation/volT.py`, `volT_fast.py`, `volT_circuit.py` | 534 + 140 + 162 | volume eddy currents, T with Whitney edges, holes, coils in circuits | port | TEAM 7 (`team7.py`) |
| `striation/ec3d_op.py`, `ec3d_couple.py`, `ec3d_contact.py` | 315 + 270 + 421 | one operator for sheets + volumes + circuits; current transfer (NI/MI) | port | `val_contact_flat.py`, `val_ec3d_*` |
| `striation/ac_tools.py` | 68 | linear frequency response, coupling time constants | port | |
| `striation/drt3d_law.py`, `esc3d_law.py` | | magnet-specific sheet laws | case | |
| `striation/surfT_contact_v1_lumped.py`, `cable_pc_dbg.py`, `cable_angle.py` | | marked obsolete | no | |

Traps to carry: `IRON_OP_BYTES` cliff; `ec3d_couple`/`ec3d_contact` still pass `atol=0`; M_near indefinite but
the best preconditioner; Toeplitz long straights only with a uniform shear; stream every record.

## Thermal (`rebco_ai.thermal`)

| Old module | Lines | Purpose | Status | Reference test |
|---|---|---|---|---|
| `striation/heatfem.py` | 443 | P1 FEM, enthalpy form, implicit Euler, Newton, anisotropic, axisymmetric | port | `tests/test_heatfem.py`, `test_heatfem_axi.py`, `val_heatfem.py` |
| `striation/heat_iface.py` | 442 | mortar interfaces between non-matching meshes: face-face, edge-face, edge-edge | port | |
| `sc2d/thermal2d.py` | 134 | 2D heat conduction across a winding cross-section | merge into `heatfem` | |
| `*_heat.py` (pancake3d, drt3d, esc3d) | | magnet-specific heat models | case | FiQuS Pancake3D, `tests/test_pancake3d.py` |

Traps to carry: exact lumped-capacity shares in axisymmetry; integrate the enthalpy, never Σ cv ΔT.

## Run control and cluster

| Old module | Status | Notes |
|---|---|---|
| `striation/lxplus_bridge.py`, `job_ctl.py`, `job_watcher.py`, `cluster/*` | **?** | works today; port as `rebco_ai.cluster` or keep using it from the old repo |
| `tools/runs_index.py` | no | superseded by the run report (every run documents itself) |

## Not ported (stay in the old repository)

- **Drivers** (`drivers/*`, `striation/*_run.py`, `cable_pc.py`, `sweep.py`, `mac_sweep.py`): each becomes an
  example or a reference test once its solver is ported, or nothing.
- **Plots, renders, movies** (`plot_*`, `render_*`, `movie_*`, ~60 files): replaced by the run report and the
  examples.
- **Validation scripts** (`striation/val_*`, `test_*` in `striation/`): turned into tests where they are listed
  above, otherwise left.
- **Project tools** (`tools/*`: ROCCO, HTS14, FFQ, RACC, CCT, serpentine, iron3d_check): these are studies, not
  library. Their results live in `../docs/projects/`.
- `striation/design_data.py` (generated), `ncable_tier1/2.py` (a study).

## Open questions

1. **RS2 / CCT winding geometry** (`rs2_*`, `drivers/rs2_*`, `cct_*`, `tools/ffq_*`, ~4000 lines): tape-path and
   former design (geodesic cross-overs, spacers, Frenet strips). In scope for this package, or a separate
   design tool?
2. **Thin-film codes** (`thinfilm`, `fastfilm`): sc2d covers a single tape. Is the FFT long-tape solver still
   wanted (for striated tapes, or as a homogenisation reference)?
3. **RRI data and the Senatore presentation data**: where do they live? The old code has the Robinson
   (SuperOx/FFJ), SST and SuperPower fits, but I found no RRI module.
4. **Multi-node thermal contacts**: `heat_iface` models a layer as one conductance, with its capacity lumped
   half to each side. I found no element with several transverse nodes through the insulation. Is it elsewhere,
   or still to be built?
5. **T-ψ bulk eddy currents**: `volT` is a T formulation on Whitney edges, where ψ drops out because no current
   leaves the conductor. Is that what you meant, or something with current injection through ψ?
6. **"Small 5-turn coils"**: which case is this? The PSI 5-tape stack (E1–E3) is a straight stack, not a coil.
7. **`mdi_block`** (overlapping-block decomposition with external long range): a solver feature to keep, or
   specific to the MDI study?
8. **Cluster bridge**: port it, or keep using it from the old repository?
