# Algorithms of the low-temperature modules

2026-12-25, written on the branch `roxie-lts` as its part of the table of all algorithms (`ALGORITHMS.md`, step 1 of the
reorganisation into one code; rules: DECISIONS D59 and D60). It says what each module uses, what the toolkit already has, why not
that one, and what should happen. Nothing here has been changed for this list. Line numbers are those of this commit.

In the last column: **join** = a duplicate, to be removed; **extend** = the toolkit's own should learn this, then this one
goes; **keep** = a different task; **open** = needs a measurement or the owner first.

## 1. Which model for what

| Situation | Model | Time stepper | Nonlinear | Linear |
|---|---|---|---|---|
| Persistent and coupling currents of round strands on a ramp, no heat | `em2d.strands.StrandDynamics` | BDF2, `LTEController` (`run_adaptive`) or given times (`run`) | Newton on B and A at the strands | dense LU for few points without a yoke; `fgmres` otherwise |
| The same with a yoke | + `IronCoupling` | the same | the iron eliminated in every residual, by its own Newton | `fgmres` outside, scipy's GMRES inside with the iron's factorisation |
| A circuit with switches, diodes, capacitors | + `circuits.Network` | the same coefficients (`circuits.bdf`) | windings' currents and node potentials bordered to the strands' Newton; diodes by repeating the step | dense, one row per winding, node and branch |
| Quench, uniform along the magnet (energy extraction, CLIQ, ESC) | `em2d.strand_quench.StrandQuench` | given times, halved on failure | field step and heat step iterated until the temperatures agree | `HeatModel.step`'s |
| Quench that travels, or heaters that heat in sections; the reference | `em2d.strand_quench_z.QuenchAlong` | field at given times; heat with steps of its own inside each | the same iteration | `Lines`' |
| The same on a whole magnet | `em2d.strand_quench_r.QuenchFronts` | the same | the same, and fronts moved explicitly | the same |
| An estimate from an inductance matrix | `circuits.LumpedWindings` | Euler or BDF2 at given times | none (diodes by repetition) | dense |

## 2. `em2d/strands.py`

| Here | In the toolkit | Why not that one, and what should happen |
|---|---|---|
| `StrandDynamics` (unknowns: B and A at the strands) | `em2d.Model2D` (unknowns: sheet currents), `em3d` | Another discretisation: a strand is a dipole and a line current with its own law, not a sheet. **keep**, as the round-strand conductor type behind the common conductor interface (step 4 of the plan). |
| Newton loop, written twice: `_solve` (:741, one drive or a series circuit) and `_solve_net` (:810, a network) | `Model2D`'s Newton with bordered rows | The two here differ only in the border. **join** the two: a prescribed current and a series circuit are networks. With `Model2D`: the residuals differ, the loop (tolerances per block, stall rule, border) could be one. **open**. |
| Stall rule: accepted after 4 iterations within 10 times the tolerance if the residual no longer halves (`stats["stalled"]`) | `Model2D`: a line search, and the step redone shorter where Newton does not converge; `em3d/striated.py`:921 has a stall rule and count of its own | Three rules for one thing, and nothing here reports the count to the user. **join** in the common loop: one rule, with a warning. |
| `_solve_dense` (:652), dense LU of the 3N system, kept while the step length stays (linear problems) | `linalg.factor.DenseFactor` | Used scipy's `lu_factor` directly. No reason. **join**. |
| `_solve_gmres` (:674): `fgmres`, block preconditioner (one 2 x 2 per strand, one dense LU per cable with its network) | `linalg.gmres.fgmres`: used. Preconditioner: `Model2D`'s near field | The near field of point dipoles is not what is stiff; the cable's own network is. **keep** the blocks. They are the same idea as `Lines(blocks=)`: one block-diagonal preconditioner in `linalg` with the blocks' index sets given would serve both. **extend**. |
| `_Op`: dense, or `linalg.hmat.KernelHMatrix` | the same class | Used as it is. No GPU route (`PointHMatrix`, `linalg.device`) is connected. **open**. |
| `run_adaptive` (:957) with `linalg.stepctl.LTEController` | the same class | Used, but `ctl.atol` is rewritten before every estimate to get a tolerance relative to the largest value of a block. **extend** the controller by that norm. |
| BDF2 coefficients in `step` (:920) and, for the network, from `circuits.bdf` | the same formula in `em2d/model.py`:801, `em3d/volume.py`:794, `thermal/fem.py`:374, `thermal/lines.py`:1031, `linalg/stepctl.py`:87 | One formula in seven places (`em3d/model.py` calls `Model2D`'s). **join** into `linalg.stepctl`. |
| `IronCoupling._newton` (:390): Newton on the iron with an aged factorisation and **scipy's `gmres`** (:408), written as right-preconditioned by hand | `linalg.gmres.fgmres` | No reason: `fgmres` is right-preconditioned and stops on the true residual, which is what the hand-written form imitates. **join**. |
| `IronCoupling`: the iron solved in every residual, its answer to a change (`tangent`) one back-solve per product | `Model2D(iron=)`: the iron solved in every residual too (`Iron.solve`, damped, a factorisation per iteration), its answer as a low-rank matrix (`Iron.linearization`) | The same scheme with the same `Iron`; two ways to do its two parts. The strands' are cheaper where the yoke is large (one factorisation serves many steps). The sheets could take them. **join**, after a measurement on a sheet case. |

## 3. `em2d/strand_quench.py`, `strand_quench_z.py`, `strand_quench_r.py`

| Here | In the toolkit | Why not that one, and what should happen |
|---|---|---|
| `StrandQuench.step`: field and heat iterated to agreement | `em2d.quench.Conduction` with `Model2D`'s time loop (predict, `try_step`, `commit`) | The strand model has no such hook. Same scheme. **join**: one coupling loop with the two field models behind it, once the conductor interface exists. |
| `StrandQuench._heat`: `HeatModel.step`, and where that fails explicit-source sub-steps limited to 0.5 K + 5 % | `HeatModel.run` (halves the step) | At the onset of a quench the implicit balance has no solution near the old state, so halving alone wastes steps. `Lines` handles the same fold by its step control and needs no sub-steps. **join**: one of the two, measured on the same case. |
| `advance`: a failed step halved, recursively | `Model2D`'s and `HeatModel.run`'s own retry; `LTEController.retry_dt` | No error control on this level: the caller's times decide. **extend**: drive the coupled step by `LTEController`. |
| `protect`, `_events`, `_detect`: steps end on switch, heater and validation times; the detection time interpolated | `Model2D`'s breakpoints | Events that depend on the solution are new. **keep**, to be offered to the sheet models. |
| `current_sharing` (:41): 60 bisections for the power law, or the linear law | the sheet models' power law in the sheet's current | One cable, one current, closed form without an n-value. **keep** (conductor law). |
| `CableLaw`, `_Fit` | `materials.thermal.Layup`, `Law` | `Layup` takes any weights, areas as well as thicknesses: its averages are the same. Differences: `CableLaw` counts the copper's conduction only and may hold void. **join** into `Layup`; `_Fit` (a pair of functions as a law) into `materials.thermal`. |
| `miits` | none | **keep**. |
| `QuenchAlong` | `StrandQuench` | A subclass that replaces the heat step. **keep**. |
| `QuenchAlong.step`: the second field iteration repeats the first one's heat steps and meshes (`Lines.replay`) | none | Saves the adaptivity's work in the repeat. **keep** with `Lines`. |
| `QuenchFronts`: fronts tracked, moved explicitly with a calibrated speed | `QuenchAlong` (resolves them) | About 20 times faster on a whole dipole. Uses the same stepper, solver and coupling (rule D59 applied): it adds stretches, their speeds and the lumped cross-section only. **keep**. When to use: whole magnets, after calibration on short runs of `QuenchAlong` (`QUENCH_REDUCED_MODEL.md` 6e). |
| `QuenchFronts._hot`: hot spot by the midpoint rule, 8 sub-steps | `em2d.quench.Adiabatic` (exact enthalpy) | Two adiabatic updates in the toolkit. **join**: use the enthalpy. |
| `QuenchFronts._thresholds`: 30 bisections for the current-sharing and critical temperatures | `materials.lts` | **keep**; belongs to the conductor law. |

## 4. `thermal/lines.py`

`QUENCH_PROPAGATION.md` 6e has the first form of this table; it is brought up to date here.

| Here | In the toolkit | Why not that one, and what should happen |
|---|---|---|
| `Lines` (1D fields coupled at equal z, own h-p mesh each) | `thermal.fem.HeatModel` (P1 on one mesh, lumped capacity), `em3d.adapt` | The space changes in every step. **keep**. `Lines(nodal=True)` on a fixed mesh is a lumped P1 model, which `HeatModel` could be on an extruded mesh: **open**, not measured. |
| `_factor_solve` (:129): **SuperLU** with minimum degree on A + A^T, pivots kept on the diagonal, the solution checked, COLAMD if it fails | `linalg.factor.factorize` | The matrices are sparse and not symmetric, so its dense and CHOLMOD routes do not apply. `em3d.model` (:1474) and `em3d.volume` (:531) call SuperLU with the same ordering through `_ScaledLU`, a class that exists twice. **extend** `factorize` by an ordering and a check; all three then go. |
| `_block_solver` (:664): **SuperLU** of the matrix without the entries between cables | `HeatModel.step`: the symmetric part whole | For windings insulated between conductors. **extend**: see the blocks in section 2. Not for windings without insulation. |
| Newton with one factorisation kept as preconditioner of `fgmres` | `HeatModel.step`'s Newton-Krylov | Same kind of iteration, on a space that changes. **join** the loop, **keep** the assembly. |
| BDF2, error from the third divided difference, its own accept/retry rules in `run` (:1106) | `LTEController` | States live on different spaces, so the stored history cannot be subtracted. **extend** the controller by a function that evaluates an old state where the new one lives. Its rules also differ for no reason: rejection above 1.5 here, 1 there. |
| Tolerance on the enthalpy (`T_heat`) | none | The heat capacity rises by orders of magnitude from 1.9 K; a tolerance in kelvin asks for too much there. **extend** the controller; useful to every quench at low temperature. |
| h-p adaptivity from a reference solution (`_reference`, `_choose`) | `em3d.adapt` (windows from the bend of the temperature) | No property of the solution may enter (the owner). Which of the two a 3D sheet model should use: **open**. |
| Moving frame (`moving=True`) | none | Longer steps for a travelling front (`QUENCH_MOVING_FRAME.md`). Off by default in `Lines`. **open**: keep or drop. |
| `replay` | none | See section 3. **keep**. |

## 5. `circuits.py` and `em2d/circuit.py`

There are not two circuit codes: `em2d/circuit.py` only re-exports `rebco_ai.circuits` under the old names since 2026-12-19.

| Here | In the toolkit | Why not that one, and what should happen |
|---|---|---|
| `Network`: elements between named nodes | `TurnLadder`, `Diagonal`, `DiodeString` (written for the sheet models, now in the same file) | General against special. `Diagonal` is a network of resistors; `TurnLadder` one with a contact per turn and its heat. **open**: whether the ladder is written as a `Network`; its Jacobian is far larger. |
| Two couplings: `Network.solve_with` (strands: the diodes' states fixed in the step, the step repeated until they agree; BDF2) and `NetworkRows` (sheets: the diodes switch inside Newton; **backward Euler only**) | | Two answers to one question. **join**. A sheet run with BDF2 and a network with capacitors or inductors is first order in the network today. |
| `LumpedWindings.run`: a stepper of its own, given times, no error control | `LTEController` | A stand-in for a field model in tests. **extend**: the same driver as the strands. |
| `np.linalg.solve` in `start` (:209), `solve_with` (:280), `thevenin` (:288); in `strands.py` :828 | `linalg.factor` | Some ten unknowns, rows of very different units; `solve_with` equilibrates them, the others do not. **keep** dense; one helper that equilibrates. `thevenin` is for inspection only. |

## 6. `em2d/iron.py` (changed on this branch) and `roxie/iron.py`

| Here | In the toolkit | Why not that one, and what should happen |
|---|---|---|
| `_BorderedLU` (`em2d/iron.py`:80): **SuperLU** in a given order (band first, the dense boundary block last) | `linalg.factor.factorize`; `em3d.iron` (splits the boundary off, CHOLMOD) | SuperLU's own ordering took 1.2 s against 0.2 s. **extend** `factorize` by a given permutation, or eliminate the boundary block as `em3d.iron` does: not compared. |
| `Iron.factorise` | | Public entry for callers that iterate themselves (`IronCoupling`). **keep**. |
| `cut_face_tie`: `np.linalg.svd`, `np.linalg.solve` | | From `master`, not from this branch. Set-up only. **keep**. |
| `roxie/iron.py`, `roxie/read.py`, `roxie/view.py` | | Readers and pages: no solver. `np.linalg.solve` (:103, :193) of 2 x 2 systems for arcs and notches. **keep**. |
| `em2d/outline.py` (outlines to a mesh, gmsh) | `IronMesh.from_gmsh`, `sector_mesh`, `disc_mesh` | Free outlines. **keep**; nothing in it is ROXIE's. |

## 7. Every direct linear-solver call outside `linalg/` in these modules

| Where | Call | Size | Should be |
|---|---|---|---|
| `em2d/strands.py`:668, 671 | `lu_factor`, `lu_solve` | 3N, N to 300 (linear: any) | `linalg.factor` |
| `em2d/strands.py`:705, 717 | `lu_factor`, `lu_solve` per cable | 3 x strands per cable, some 100 | block preconditioner in `linalg` |
| `em2d/strands.py`:693 | `np.linalg.inv`, stacked | 2 x 2 | stays |
| `em2d/strands.py`:106 | `np.linalg.solve`, `pinv` (set-up) | strands per cable | stays |
| `em2d/strands.py`:408 | `spla.gmres` | the iron's unknowns | `fgmres` |
| `em2d/strands.py`:828 | `np.linalg.solve` | network | helper of `circuits` |
| `circuits.py`:209, 280, 288 | `np.linalg.solve` | network | the same helper |
| `thermal/lines.py`:134, 140 | `splu` | all lines | `linalg.factor` with an ordering |
| `thermal/lines.py`:677 | `splu` | all lines, no entries between blocks | block preconditioner in `linalg` |
| `thermal/fem.py`:442 | `splu` (from `master`: last resort of `HeatModel.step`) | the heat model | `linalg.factor` |
| `em2d/iron.py`:97 | `splu`, given order | the iron's unknowns | `linalg.factor` with a permutation |
| `em2d/iron.py`:357, 386 | `svd`, `solve` (from `master`, set-up) | a cut face's nodes | stays |
| `roxie/iron.py`:103, 193 | `np.linalg.solve` | 2 x 2 | stays |

## 8. Not solvers, but double as well

- **Copper and insulation fits.** `materials.cryo` (ROXIE's database, chosen by source) and `materials.copper` / `materials.thermal`
  (NIST) overlap, and two different fits are both called `k_cu_nist`: Monograph 177's closed form in `cryo`, NIST's rational fit in
  `copper`, up to 2.7 % apart. **join** under one registry with the source in the name; no fit is to be dropped silently.
- **Two pages.** `roxie/viewer.html` and `viewer3d.html` are separate programs with their own colour scale and controls. The writers
  (`roxie/view.py`) need nothing of ROXIE's but the look: with the subpackage dissolved they belong beside the toolkit's plots.
- **`E_heaters`** of `QuenchAlong` is per metre of magnet while `H` is in joules (`docs/user/KNOWN_ISSUES.md`).

## 9. In what order

Cheapest first, each with its test unchanged: scipy's GMRES in `IronCoupling`; the BDF2 coefficients; `factorize` with an ordering, a
permutation and a check (removes four SuperLU calls here and two in `em3d`); the block preconditioner (removes two). Then the
controller (an evaluated history, a norm per block, enthalpy), which lets `Lines.run` and `StrandQuench.advance` go. Last, with the
conductor interface: one Newton loop, one coupling of heat and field, one coupling of a network.
