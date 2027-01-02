# Algorithms: which one is used where, and why

Step 1 of the reorganisation into one code (DECISIONS D60, D59). One table of every time stepper, nonlinear
solver, linear solver, preconditioner and compression scheme of the package, and of the switches between them:
where it lives, in which situation it is used, why, and which of them do the same job twice.

**State.** Master at 0.120.0, with the low-temperature modules merged (D60 step 0). Line numbers of the modules
that 0.119.2 had are of commit 9d191d3, those of the low-temperature modules of the merged branch; they move with
every change, the function names do not. The low-temperature session's own table (`ALGORITHMS_LTS.md`, written on
its branch) is folded in here: its rows carry "(LTS)", its proposals are in section 7 from D25 on, and what it
found to be a task of its own is section 9. **No code was changed for this document.** The last column of section 7 is a PROPOSAL for step
3 of D60 (duplicates removed one at a time, each with its tests and its timing); nothing in it is decided.

How it was made: the modules were read in full, every reason below is the one the code's own docstring or comment
gives ("none stated" where it gives none), and the list of solver calls in section 3 was checked against a search
of the source for `splu`, `lu_factor`, `solve`, `inv`, `gmres`, `fgmres`, `factorize`, `lsqr`, `spsolve`, `.factor(`.
Nothing was run. The low-temperature rows are the low-temperature session's reading of its own modules, taken over
and not read again here.

Modules with no algorithm of these kinds: `circuits/ladder.py`, `em2d/_assemble.py`, `em2d/compressed.py` (builds, does
not solve), `thermal/interface.py`, `em3d/reduced.py`, `em3d/compressed.py`, `em3d/normal_field.py`, `em3d/mortar.py`,
`conductors/tape_cables.py`, `coils/windings.py`, `em3d/mesh.py`, `em3d/operators.py`, `em3d/field*.py`, `em3d/iron_bem.py`,
`kernels/`, `materials/`.

---

## 1. Time steppers and step control

| # | What | Where | Situation | Why (as the code says) |
|---|---|---|---|---|
| T1 | Implicit Euler step | `Model2D.step`, `step_net`; `Model3D.step`, `step_net`; `StriatedSheet.step`; cells `_cell_one`, `_row_one`; `HeatModel.step`; `VolumeModel.run` | the step kernel of every model; the scheme when `scheme="euler"`; in a BDF2 run the first step, the step after a breakpoint, and a step more than twice the one before | "the scheme of the reference values up to 0.37.0" |
| T2 | BDF2, variable step, as an Euler step of dt/a0 from a combination of the last two states | `Model2D._bdf2`, used by `Model2D.run`, `run_circuit` and `Model3D.run` | `scheme="bdf2"`, the default of these three since 0.38.0 | second order; the loss is then the trapezoid book (`Qtr`) |
| T3 | (Until 0.122.8; since 0.122.9 the variable-step BDF2 of T2, section 10.) BDF2 for EQUAL steps only, written out as (4 old - older)/3 over 2 dt/3 | `StriatedSheet.step` | `scheme="bdf2"` (default there: `"euler"`) and the step before had the same dt; any change of dt is an Euler step | none beyond the comment at the step |
| T4 | Variable-step BDF2 and BDF3 with coefficients of their own | `VolumeModel.run` | `scheme="bdf2"` (default), `"bdf3"` | BDF3: "fewer steps than bdf2 on a smooth excitation at the same error; not A-stable, which diffusion does not ask for" |
| T5 | Implicit Euler on the enthalpy; no second-order scheme | `HeatModel.step` | always | h is the exact integral of cv: "the energy that went in is the energy stored"; a lagged cv "is not energy-conserving" |
| T6 | Frequency domain, one complex solve per frequency | `VolumeModel.frequency`; `em3d.ac.frequency_response` | asked for by the user | linear (volume) or linearised (sheets, `rho_sc`) problems |
| S1 | Proposed step: `dI_max` on ramps, geometric growth on plateaus (`dt_plateau`, 1.25), short step behind a corner (`dt_corner`, dt/20 with BDF2), landing on breakpoints and record times | `Model2D.run` | `lte=None` (default) | "dI_max is the cost invariant on a ramp, not dt"; "the relaxation behind a corner is fastest at its start" |
| S2 | Proposed step: `dt0` after every breakpoint or event, growth 1.3, cap `dt_max` (number or function of t) | `Model2D.run_circuit` | `lte=None` | none stated |
| S3 | Proposed step: growth 1.3 to `dt_max`, corner step `dt_max/20` with BDF2 | `Model3D.run` | `lte=None` | as S1 |
| S4 | Fixed step (`run`), doubling every `per_doubling` = 8 steps on a plateau (`relax`); no rejection, a failed Newton raises | `StriatedSheet.run`, `relax` | always | measured +12.9 % loss at 2 per doubling, +0.8 % at 8 |
| S5 | Error-driven steps, `linalg.stepctl.LTEController` (order 1: Milne; order 2: distance to the quadratic through three states; max norm per block) | wired into `Model2D.run`, `run_circuit`, `Model3D.run`, `HeatModel.run` | `lte=` given; default off | Euler's own loss book "ran 10 % low while the state was right to 1e-3": quote `Qtr`. Max norm "so that a local event is not averaged away" |
| S6 | Error-driven steps with a controller written inline (Euler, BDF2, BDF3; error relative to the largest state of the run so far) | `VolumeModel.run` | always, it has no other step rule | relative to the instant's state "rejected a quarter of the steps" of an oscillating one |
| S7 | Halving on failure. At the smallest step `Model2D.run` and `HeatModel.run` ACCEPT the failed step, `Model2D.run_circuit` and `Model3D.run` raise | the four run loops | Newton, iron or thermal coupling failed | none stated for the difference |
| S8 | Thermal: redo at dt/2 where a node moves more than `dT_max`, grow by 1.5 below half of it | `HeatModel.run` | a heat model run alone | none stated |
| T7 | (LTS) BDF2 with the same coefficients, written out again | `StrandDynamics.step`, `circuits.bdf`, `thermal.lines.Lines`, `HeatModel` (a BDF2 option added on the branch) | the strand models and the lines | none: "one formula in seven places" with T2, T4 and `linalg.stepctl` |
| S10 | (LTS) `LTEController`, with its `atol` rewritten before every estimate for a tolerance relative to the largest value of a block | `StrandDynamics.run_adaptive` | persistent and coupling currents on a ramp | the controller has no such norm |
| S11 | (LTS) Given times, a failed step halved recursively, steps ending on switch, heater and detection times; the detection time interpolated | `StrandQuench.advance`, `protect`, `_events`, `_detect` | quench in the cross-section | events that depend on the solution are new to the package |
| S12 | (LTS) BDF2 with an error from the third divided difference and accept/retry rules of its own (rejection above 1.5, the controller's is 1); a tolerance on the enthalpy; an optional moving frame | `thermal.lines.Lines.run` | quench along the magnet | the states live on meshes that change, "so the stored history cannot be subtracted"; a tolerance in kelvin asks too much at 1.9 K |
| S13 | (LTS) Own stepper at given times, Euler or BDF2, no error control | `circuits.LumpedWindings.run` | an estimate from an inductance matrix, a stand-in in tests | — |
| S9 | Segments of `Model3D.run` on meshes that follow a front | `em3d.adapt.run_following` | asked for by the user | mesh adaptation, not a stepper of its own |

## 2. Nonlinear solvers

| # | What | Where | Situation | Why |
|---|---|---|---|---|
| N1 | Newton, update cut to 2 Kc of the superconductor's share, backtracking (12 halvings, sufficient decrease 1e-4) | `Model2D.step` | prescribed group currents | the cut "protects the power law": from far above Kc it comes back in n ln(K/Kc) iterations |
| N2 | The same with the circuit border; the line search stays out while the linear constraints are open | `Model2D.step_net` | `run_circuit` | "the line search, which watches the field equations only, stays out". **A row is closed in ITS unit** (0.122.38): its residual below 1e-9 of the current scale through the row's slope, or at the linear solver's accuracy. Until then the threshold was in amperes against volts; on a nano-ohm loop the search then ran on a field residual at round-off, cut steps at random, and a step failed or not by the last bit (found by CI disagreeing with a laptop) |
| N3 | Newton, cut to 2 Kc, full step first, then backtracking (11 halvings) | `Model3D.step` | `newton="primal"` (default), no network | one product with M per iteration, shared by all step lengths |
| N4 | Hybrid primal-dual Newton (`linalg.pdnewton.DualState`), no line search, full step beyond 10 Kc from a system solved to 1e-4 | `Model3D._step_pd` | `newton="pd"`, or by itself where an element starts a step above 3 Kc | "from K = x Kc the primal iteration needs n ln(x) iterations, and no shorter time step changes that" |
| N5 | Newton with a network, cut to 2 Kc, no line search, border by one more solve per free circuit | `Model3D.step_net` | `run(network=)` | none beyond its docstring; no primal-dual path (ROADMAP N9, open) |
| N6 | Newton on (macro unknowns, cells' normal field), halving on a scaled merit, no cut against Kc, a stall rule, a tangent predictor for new terminal currents | `StriatedSheet._solve` | always | the predictor: Newton "comes down from an overshoot by 1/e per iteration" |
| N7 | Cell Newton and row Newton: cut to 2 Kc, half back where the residual rose | `striated._cell_one` (one filament), `tapecell._row_one` (a tape's filaments together) | `cells=` and `rows=` (D57) | rows: the single cell is 19 % high on edge filaments with transport current |
| N8 | Iron in 2D: plain Newton, then damped Newton from the same start, each step by GMRES on the true Jacobian with a kept factorisation (`Iron.direction`, 0.122.33; replaced past 12 iterations, linear iron factorised once); solved at every residual of the sheet Newton, its linearisation, at a factorisation of the state itself, in the sheet Jacobian | `em2d.iron.Iron.solve` | `Model2D(iron=)` | "plain Newton first, as the research code ... except deep in saturation" |
| N9 | Iron in 3D: Newton with backtracking; inexact (forcing min(0.1, res)) on the compressed path | `em3d.iron.Iron3D.solve` | `Model3D(iron=)` | "mu(H) varies fastest at low field, where the full step overshoots" |
| N10 | Sheets and iron in 3D: fixed point with a secant, at most 12 passes | `Model3D.run` (`do_step`) | `Model3D(iron=)` | 3 passes against 6 of the plain fixed point |
| N11 | Heat: Newton-Krylov with the true Jacobian (`newton="full"`, default) or chord Newton | `HeatModel.step` | chord "only for laws whose k hardly depends on T" | a Picard iteration "stalls where k varies as fast as copper's does at low temperature" |
| N12 | Currents and temperature: fixed point, at most 4 passes to 0.05 K | `Model2D._coupled`, `Model3D._coupled` | `thermal=` | "the scheme of the research code's coupled 3D drivers" |
| N13 | (LTS) Newton on B and A at the strands, written twice (one drive or a series circuit; a network), with a stall rule (accepted after 4 iterations within 10 times the tolerance) | `StrandDynamics._solve`, `_solve_net` | round strands | another discretisation: "a strand is a dipole and a line current with its own law, not a sheet" |
| N14 | (LTS) Iron eliminated in every residual by its own Newton with an aged factorisation; its answer to a change by one back-solve per product | `em2d.strands.IronCoupling` | strands with a yoke | "cheaper where the yoke is large (one factorisation serves many steps)"; `Model2D(iron=)` does the same two things another way (N8) |
| N15 | (LTS) Field step and heat step iterated until the temperatures agree | `StrandQuench.step`; `QuenchAlong` and `QuenchFronts` replace the heat step | quench of strands | the same scheme as N12, with no hook in common |
| N16 | (LTS) Heat step that failed: explicit-source sub-steps limited to 0.5 K + 5 % | `StrandQuench._heat` | the onset of a quench, where "the implicit balance has no solution near the old state" | `Lines` handles the same by its step control |
| N17 | (LTS) Network with the strands: diodes' states fixed in a step, the step repeated until they agree (BDF2). With the sheets (`NetworkRows`): diodes switch inside Newton, backward Euler only | `circuits.Network.solve_with`, `NetworkRows` | a circuit with switches, diodes, capacitors | two answers to one question: a sheet run with BDF2 is first order in its network |
| N18 | (LTS) Newton with one kept factorisation as preconditioner, on a space that changes; h-p adaptivity from a reference solution | `thermal.lines.Lines` | quench along the magnet | — |
| N19 | (LTS) Fronts tracked and moved explicitly with a calibrated speed; hot spot by the midpoint rule in 8 sub-steps | `quench.fronts.QuenchFronts` | whole magnets, after calibration on short runs of `QuenchAlong` | about 20 times faster on a whole dipole |
| K1 | Kc(B) inside Newton with its Jacobian term by finite differences | `Model2D` (`jc_newton=True`, default) | a law depends on B | — |
| K2 | Kc(B) inside Newton WITHOUT its Jacobian term; falls back to passes where no step length lowers the residual | `Model3D.step` (`kc_in_newton=True`, default) | self field on, primal Newton, no network | — |
| K3 | Kc(B) held during a solve, a few passes | `Model2D.step` (`kappa_iters`), `Model3D.run` (`kappa_iters`, `kappa_iters_corner`), `StriatedSheet.step` (`kc_passes=2`) | 2D: `jc_newton=False`; 3D: primal-dual, a network, or the fallback of K2; striated: always | striated: "the scheme of passes of Model3D before it had Kc inside Newton" |
| K4 | Kc(B) lagged by a whole step | `Model2D.run_circuit` when `jc_newton=False` | — | "no fixed-point loop here" |
| P1 | Start of a Newton iteration: the best of the fractions (1, 0.5, 0.25, 0) of the extrapolated state | `Model2D._start`, `Model3D._start` | a state before the last exists | the full extrapolation "pushes the elements at a moving front above Kc" |

## 3. Linear solvers

### 3a. What `linalg/` offers

| What | Rule |
|---|---|
| `linalg.factor.factorize(A, sparse, spd, cholmod)` | dense LAPACK (Cholesky if symmetric positive definite, else LU) where n <= 200 or the matrix is at least 5 % full, and fits in 1 GB; else CHOLMOD where asked for, installed and the matrix is symmetric positive definite; else the caller's sparse factorisation (SuperLU). A dense factor is replaced by its inverse after 4 solves. Why: the near field "is sparse in name only" (23 % full on a stack; 0.78 s in SuperLU against 0.089 s in LAPACK); CHOLMOD 52 s against 225 s on a Laplacian of 216 000 unknowns |
| `linalg.gmres.fgmres` | flexible GMRES, right-preconditioned, zero start, NO restart, stops on the true residual. Why right: a left-preconditioned one "reported six digits on updates that were wrong by their own size"; why flexible: a single-precision or stale preconditioner is allowed |
| `linalg.hodlr.Hodlr.factor` | an approximate inverse of (scale K + S) by a hierarchical factorisation (weak admissibility), used as a preconditioner only. Why this format: a winding is long and thin, a cut meets a cross-section's worth of unknowns |
| `linalg.pdnewton`, `linalg.stepctl` | N4 and S5 above; no solve |

### 3b. The systems, and who solves them

| # | System | Where | Solver | Through `linalg/`? |
|---|---|---|---|---|
| L1 | 2D Newton matrix, dense | `Model2D._lin_solve` | `fgmres` (m = 40) with a single-precision inverse of an earlier matrix; a dense double solve where that fails or `linear="direct"` | gmres yes; `sla.inv` (l. 1021) and `sla.solve` (l. 992) direct |
| L2 | 2D Newton matrix, compressed | `Model2D._lin_solve_compressed` | `fgmres`, basis by a memory budget (60 to 400), with one of three preconditioners (section 4) | yes, except the Schur complements (`sla.lu_factor`, l. 1216, 1295) and `splu(Dx)` (l. 1191) |
| L3 | 2D shielded state | `Model2D.shielded_state` | `sla.solve` (l. 2152) | direct |
| L4 | 2D iron, FEM-BEM Jacobian | `em2d.iron.Iron.solve` | until 0.122.32 `spla.splu` at EVERY Newton iteration; since 0.122.33 a kept factorisation as GMRES preconditioner; mortar projection `np.linalg.solve` (l. 359) | direct |
| L5 | 3D Newton matrix, dense | `Model3D._solve` | below 1500 unknowns a dense LU per iteration (`sla.lu_factor`, l. 1595); above, `fgmres` (m = 30) with an earlier LU | gmres yes; LU direct |
| L6 | 3D Newton matrix, compressed | `Model3D._solve_compressed` | `fgmres` (m = 200), near-field factorisation or `Hodlr` | yes; SuperLU as the callback of `factorize` (l. 1474, 1478) |
| L7 | 3D network border | `Model3D.step_net` | one more L5/L6 solve per free circuit, then `np.linalg.solve` (l. 1327) | the small solve direct |
| L8 | Striated sheet, dense | `StriatedSheet._solve` | `np.linalg.solve` of the assembled Jacobian per iteration (l. 872, 893) | direct |
| L9 | Striated sheet, compressed | `StriatedSheet._krylov_step` | `fgmres` (m = 200, one continuation), `factorize(spd, cholmod)` | yes |
| L10 | Striated sheet, set-up least squares | `StriatedSheet.__init__` | `spla.splu` (l. 581, 634) | direct |
| L11 | Cells and rows | `striated._gauss` | Gaussian elimination written out in numba | own. Why: LAPACK's threads inside numba's "crashed on two cluster nodes" |
| L12 | 3D iron, BEM dense | `Iron3D._linear_solve` | interior block `spla.splu` per iteration (l. 893); Schur system by scipy `gmres` (l. 900) with a dense LU (l. 897); the dense Schur complement as fallback (l. 911); S factorised once (l. 612) | all direct |
| L13 | 3D iron, BEM compressed | `Iron3D._linear_solve_hmat` | scipy `gmres` restarted (l. 961), block-triangular preconditioner: `factorize` of the FEM block per iteration (l. 932), `Hodlr` inverse of the single layer once (l. 643) | preconditioner yes, GMRES no |
| L14 | 3D iron, set-up | `Iron3D.__init__`, `_hmat_bem` | `spla.splu` (l. 583), `np.linalg.solve` (l. 752), scipy `gmres` (l. 681) | direct |
| L15 | Volume conductor, time domain | `VolumeModel._solve_real` | dense: `sl.lu_factor` (l. 688); compressed: `fgmres` (m = 200) with `_spd_factor` | compressed yes, dense no |
| L16 | Volume conductor, frequency domain | `VolumeModel._frequency` | dense: `np.linalg.solve` (l. 656); compressed: scipy `gmres` (l. 670) with a REAL factorisation applied to both parts | preconditioner yes, GMRES no |
| L17 | Volume conductor, other | `VolumeModel` | `spla.splu` (l. 295, topology), `spla.spsolve` (l. 903, steady ramp), `sl.eigh` (modes) | direct |
| L18 | Sheets, frequency domain | `em3d.ac.frequency_response` | dense: `np.linalg.solve` (l. 69); compressed: scipy `gmres` (l. 81) with a COMPLEX factorisation (`factorize`, l. 72) | preconditioner yes, GMRES no |
| L19 | Transfer between meshes | `em3d.adapt` | `spla.splu` of a mass matrix (l. 53), `spla.lsqr` (l. 67) | direct |
| L20 | Heat | `HeatModel.step` | `fgmres` (m = 60) with `factorize(spd, cholmod)` of the symmetric part; `spla.splu` of the exact Jacobian as the last resort (l. 431) | yes, except the last resort |
| L21 | (LTS) Strands, 3N system | `StrandDynamics._solve_dense`, `_solve_gmres` | dense `lu_factor` kept while the step length stays (l. 668, 671); or `fgmres` with a block preconditioner: one 2 x 2 per strand, one dense LU per cable with its network (l. 705, 717) | gmres yes, LU direct |
| L22 | (LTS) Iron inside the strand model | `IronCoupling._newton` | scipy `gmres` (l. 408), "written as right-preconditioned by hand", with `_BorderedLU` (`em2d/iron.py` l. 97: SuperLU in a given order, 0.2 s against 1.2 s with its own) | direct |
| L23 | (LTS) Circuit networks | `circuits/` l. 209, 280, 288; `strands.py` l. 828 | `np.linalg.solve`, some ten unknowns; one of the four equilibrates its rows | direct |
| L24 | (LTS) Lines | `thermal.lines` `_factor_solve` (l. 134, 140), `_block_solver` (l. 677) | SuperLU with minimum degree on A + A^T, pivots on the diagonal, the solution checked, COLAMD if it fails; or SuperLU of the matrix without the entries between cables | direct |

**Direct calls outside `linalg/`, by file** (the coordinating session's list, confirmed): `em2d/model.py` 992, 1021,
1191, 1216, 1226, 1295, 1305, 2152; `em2d/iron.py` 359, 699; `em3d/model.py` 1327, 1474, 1478, 1595, 1600, 1608;
`em3d/iron.py` 583, 612, 681, 752, 891, 893, 897, 900, 911, 961; `em3d/volume.py` 295, 529, 531, 656, 670, 688, 903;
`em3d/striated.py` 581, 634, 872, 893; `em3d/ac.py` 69, 81; `em3d/adapt.py` 53, 67; `thermal/fem.py` 431 (442 after the merge).
Low-temperature modules: `em2d/strands.py` 106, 408, 668, 671, 693, 705, 717, 828; `circuits/` 209, 280, 288;
`thermal/lines.py` 134, 140, 677; `em2d/iron.py` 97; `io/roxie_iron.py` 103, 193 (2 x 2).

**One GMRES since 0.122.1** (`linalg.gmres.fgmres`, with `fgmres_continued` and `basis_size`); the rows L12, L13, L14, L16,
L18 and L22 above describe 0.122.0, where these six used scipy's restarted `gmres` (section 10). The parent repository's notes record what the restart and a discarded `info` cost the research
code; the five scipy calls check the true residual afterwards, three of them pass `atol=0`.

## 4. Preconditioners, and when a factorisation is replaced

| # | Preconditioner | Where | Replaced when | Why |
|---|---|---|---|---|
| R1 | single-precision inverse of an earlier dense Newton matrix | L1 | it has cost 50 iterations more than when new; a stale one failed. A new one must converge in 8 iterations or the system is solved directly, with a back-off. NO rule on dt | "single precision cannot invert that matrix" at iterates far above Kc |
| R2 | sparse factorisation with the near field of M (`near`), or with the far field of the net sheet currents restored (`sheet`) | L2, below 10 000 unknowns | dt moved by 30 %; iterations above max(40, 1.6 x when new); a stale one failed (once) | "the resistive term does NOT make it stale by itself"; 14 iterations against 53 with the sheet currents |
| R3 | hierarchical factorisation of all of M (`pc="hlu"`) | L2 from 10 000 unknowns (D31), or asked for | the extra iterations have cost as much as a new one (counted, not timed); once one system alone has, every system gets a new one | 1.8 to 19 times faster from 15 200 unknowns |
| R4 | factorisation of the shifted near field + law tangent (`pc="near"`, default; `pc_factor`) | L6 | (dt moved by 30 % or iterations above max(15, 1.6 x when new)) AND the extra iterations have cost a factorisation (`patience`); a failure | "with a volume conductor a factorisation costs as much as hundreds of iterations, with sheets alone a few" |
| R5 | hierarchical factorisation (`pc="hlu"`) | L6, asked for, sheets only | as R4 with any drift counted | — |
| R6 | an earlier dense LU | L5 above 1500 unknowns | GMRES failed or needed more than 10 iterations. No rule on dt, no count when new | "seven times faster at 3100" |
| R7 | near field + symmetric part of the law tangent, identity on the cells' field; with `rows=` a share of the rows' 2D potential left in to keep it positive definite | L9 | dt moved by 20 %; iterations above max(60, 1.6 x when new); a failure (then GMRES goes on once from its residual) | 0.119.1: with 60 alone, "104 of them in 140 steps". Why the matrix loses definiteness (found in 0.122.46, section 10): it is the Jacobian's block less the 3D flux of the moments the rows answer the macro currents with (dense). Where the rows are inductive their tangent less the potential is negative (the row's screening gain, to -1.16 mu0 / 2 pi per metre on five filaments) and that flux is what answers it between tapes: without it the matrix is below zero on modes with opposite currents in neighbouring tapes (24 of 2339 on six helical layers). Not the truncation of the near field. `pc_potential="clip"` takes the gain out station by station instead: 12 to 15 % fewer GMRES on a plateau, 19 Newton iterations against 3 on one first step; not the default |
| R8 | factorisation of the symmetric part of the heat Jacobian | L20 | (dt, number of free nodes) changed; more than 25 iterations; a stale one failed (once); a new one failed: exact Jacobian | "the symmetric part is no preconditioner here" for the last case |
| R9 | factorisation of R + c L_near (shifted kernel, `pc_factor` 0.25) | L15 | c moved by more than a factor 3. No rule on iterations, a failure only warns | "19 factorisations against 7 with 3, for 2 % more iterations" |
| R10 | real factorisation of R + w L_near (L16); complex factorisation of i w M_near + A0 (L18) | per frequency, not kept | — | none stated for the difference |
| R11 | dense LU of the boundary block (L12); [[K + Robin, -C], [0, S]] with the HODLR inverse of S (L13) | every Newton iteration; S once | — | forming the Schur complement "was 14.5 of the 16.5 s of a solve" |
| R12 | (LTS) blocks: one 2 x 2 per strand, one dense LU per cable with its network | L21 | — | "the near field of point dipoles is not what is stiff; the cable's own network is" |
| R13 | (LTS) the heat matrix without the entries between cables | L24, `Lines(blocks=)` | — | for windings insulated between conductors; not for windings without insulation |
| R14 | (LTS) an aged factorisation of the iron's Jacobian in a given order | L22 | by the caller (`Iron.factorise`) | one factorisation serves many steps |

Forcing terms of the inexact Newton iterations differ as well: 1e-6, or 1e-10 with a circuit border (L1, L2);
Eisenstat-Walker from 1e-2 down to 1e-7 (L6); `forcing x tol / f0` between 1e-7 and 1e-2 (L9); 1e-9 (L5); 1e-10 (L20);
min(0.1, res) (L13); a tenth of the step tolerance (L15).

## 5. Compression

| # | What | Where | Situation | Why |
|---|---|---|---|---|
| C1 | dense matrices | `Model2D`, `Model3D`, `VolumeModel`, `MixedDense`, `Iron3D(bem="dense")` | `compress=None`, the default everywhere: NO switch by size, the user asks for compression | 2D: "up to roughly ten thousand unknowns"; 3D: "a few thousand triangles" |
| C2 | H-matrix with ACA, kernel as a Python function | `linalg.hmat.KernelHMatrix` | 2D with `engine="python"` or a metric of one's own; `em3d.normal_field.NormalField` | the general one |
| C3 | H-matrix with ACA, compiled, all images in one matrix, 2D segment kernels | `em2d.hmat2d.HMatrix2D` | 2D `compress=` (default engine) | the Python one made "234 572 calls ... and a set-up longer than the run" |
| C4 | H-matrix with ACA, compiled, point kernel with images; plus a sparse exact near correction | `linalg.hmat_point.PointHMatrix` in `em3d.compressed`, `VolumeInductance`, `MixedCompressed` | 3D `compress=`, `far="hmat"` (default); tolerance 1e-5 (D37), factors in single precision there (D40) | — |
| C5 | H-matrix with ACA, compiled, single and double layer on triangles | `em3d.iron_bem.BEMHMatrix` | `Iron3D(bem="hmat")` | its own pivoting guards: partial pivoting left "8e-3 of the operator on a yoke, at any tolerance" |
| C6 | MLFMM (Project-Rat), a prototype | `linalg.mlfmm.MlfmmPointOperator` | `far="mlfmm"`, never the default (D34) | — |
| C7 | HODLR, for preconditioners only | `linalg.hodlr.Hodlr` | R3, R5, R11 | section 3a |
| C8 | Field of the sheet currents at the centroids: tree with first moments + exact near part; on a GPU `field_gpu.CentroidField` | `em3d.field.SheetField` | Kc(B) in 3D, dense and compressed models alike | a point source is "70 to 93 % wrong at 0.3 of the triangle's long edge" |
| C9 | Field at arbitrary points: direct sum up to 2e7 pairs, tree with third-order moments above | `SheetField.at_points`, `TetField`, `IronFieldTree` / `Iron3D.field_operator` (dense up to 8 GB) | post-processing; iron's field at the sheets | "where it fits, the dense operator wins on a long run" |
| C10 | Multipole tree of exact element moments, order chosen from an error bound | `em3d.fieldtree.FieldTree` | `em3d.derivatives` | field derivatives need more than C8/C9 give |
| C11 | 2D post-processing sums: direct, clustered from 20 000 points and 2e7 pairs | `kernels.pointsum2d`, `kernels.cluster2d` | field maps | — |
| C13 | (LTS) Strand operators: dense, or `linalg.hmat.KernelHMatrix` (C2) as it is | `em2d.strands._Op` | by size | no GPU route is connected |
| C12 | Normal field for the striated sheet: dense matrix (dense model), H-matrix (C2), or the tree C8 with a wider opening inside GMRES | `StriatedSheet._field_n_raw` | by the model and `normal_field=` | tree 0.93 s per evaluation against 0.008 s |

## 6. Other switches

- **Device.** `compress=dict(device="gpu")`: the H-matrix product (fused CUDA kernel, or the batched product kept as
  its tested twin) and the Krylov vectors on the device, the preconditioner on the host; below 4000 points the CPU
  (`linalg.device.GPU_MIN_POINTS`, and `em3d.field.FIELD_GPU_MIN` beside it). 3D only; 2D has no device path.
- **Precision.** Single precision for: the 2D dense preconditioner (R1), the far factors of the 3D H-matrix at
  tolerances from 1e-5 (D40), stored near corrections of the field, the iron's dense field operator. Sums are in
  double throughout.
- **Threads.** `linalg.threads.default_threads` = physical performance cores; an H-matrix product is threaded only
  above 2e6 entries (the parent repository's 3-6x loss on two cores).
- **Environment.** `REBCO_AI_DENSE_FACTOR`, `REBCO_AI_CHOLMOD`, `REBCO_RAT`, `REBCO_RAT_BACKEND`, `RAT_NUM_THREADS`,
  `NUMBA_NUM_THREADS`.

## 7. Duplicates, and what should happen to each (proposal for step 3 of D60)

"Extend" = one of the two takes over the other's situations; "share" = the common part becomes one function that
both call; "keep" = two on purpose, with the reason. Each line is a change of its own, with tests and timing; the
ones marked (result) can move a number and need the reference tests.

| # | Duplicate | Members | Proposal |
|---|---|---|---|
| D1 | DONE in 0.122.46 (section 10) for the four loops that can fail a step. The run loop: proposal, landing, extrapolation, BDF2 composition, reject and halve, the error-driven branch, the books | `Model2D.run`, `Model2D.run_circuit`, `Model3D.run` (and, smaller, `HeatModel.run`, `StriatedSheet.run`/`relax`) | share: one stepping driver in `linalg/` that the models give a step function and their books. The differences in S7 (accept or raise at the smallest step) and in whether the extrapolation is dropped at a corner are to be DECIDED, not carried over (result) |
| D2 | PART DONE in 0.122.9 (section 10): the striated sheet steps with the variable-step BDF2; the volume keeps its own form of the same coefficients, because it differences the flux and not the state. BDF2 | T2 (variable step), T3 (equal steps only), T4 (own coefficients) | extend T2 to `StriatedSheet` and `VolumeModel`: the sheet then keeps second order through a change of dt, which it loses today (result). BDF3 stays where it is, the volume's only |
| D3 | DONE in 0.122.9 (section 10): the volume's rule is an option of `LTEController` and stays its setting, by measurement. Error-driven step control | S5 (`LTEController`) and S6 (inline in `VolumeModel.run`) | extend `LTEController` by the volume's norm (largest state of the run) and by order 3, then remove S6 (result: different constants, 2/7 against 1/6) |
| D4 | DONE: 2D in 0.122.46, 3D in 0.122.47 (section 10). The sheet Newton loop | N1 and N2 in 2D; N3, N4, N5 in 3D | share the loop within each model (the border as an option); give the 3D network the primal-dual path (ROADMAP N9). 2D against 3D: keep for now, the unknowns differ |
| D5 | MEASURED in 0.122.10 (section 10): the same Newton iterations on all 25 quench tests; both rules are a switch (`cut_rule`) in both models, no default changed. The cut of a Newton update against Kc, on a law with a parallel conductance | `Model2D._cap_ratio` measures the superconductor's share 1 - g dE/dK of the update (0.119.2); `Model3D._update_size` measures the update against max(Kc, the current carried) and leaves out elements whose Kc is below 1e-3 of the model's largest (0.37.0, 0.40.0); cells and rows cut against the largest Kc | two rules for ONE problem, and the 2D one was written in 0.119.2 without looking at the 3D one, which D59 asks for. Share one rule: measure both on the 2D quench case and on a 3D quench reference, keep one (result) |
| D6 | Kc(B) | K1 with its Jacobian term (2D), K2 without (3D), K3 in three places, K4 | extend K2 by the Jacobian term or record why not; `StriatedSheet` takes Kc inside Newton and loses its passes (result) |
| D7 | STEP 1 DONE in 0.122.3 (section 10): one object, each model's rule as its options, no behaviour changed. Compressed Newton linear solve with a kept factorisation | L2 with R2/R3, L6 with R4/R5, L9 with R7 | share: one "kept preconditioner" object in `linalg/` with ONE replacement rule (count when new, drift 1.6, dt rule, counted cost, continuation after a failure). Today: floors 40, 15 and 60; dt 30 %, 30 % and 20 %; a cost model in two of three; a continuation in one |
| D8 | MEASURED in 0.122.46 (section 10): the two rules stay two. Dense Newton linear solve | L1 with R1, L5 with R6, L8 | extend R1's rule (count when new, budget) to L5 and take R6 out; L5's and L8's dense factorisations go through `linalg.factor.DenseFactor` |
| D9 | DECIDED (0.122.5 and 0.122.46; REORGANISATION, "last resort"). Last resort after a failed GMRES | direct solve (L1, L20), dense Schur complement (L12), a warning and an inexact step (L2, L6, L9, L15) | decide one behaviour and where it cannot be afforded |
| D10 | Two GMRES | `fgmres`; scipy's in L12, L13, L14, L16, L18 | DONE in 0.122.1: `fgmres` takes complex vectors and a start value (`x0`), `fgmres_continued` goes on from the iterate; the seven scipy calls are gone. Section 10 has what was measured |
| D11 | Frequency-domain solve | L16 and L18 | share one function; decide real or complex preconditioner by measurement |
| D12 | PART DONE in 0.122.2: every SuperLU call is in `linalg.factor` (section 10); the dense ones follow with D8. Direct factorisations outside `linalg.factor` | the list in section 3b | extend: route them through `factorize` (sparse) and `DenseFactor` (dense); `_spd_factor`'s scaled symmetric SuperLU becomes an option of `factorize`. The small ones (2x2, 3x3, set-up least squares) stay |
| D13 | Schur complement of the group rows and the circuit border, with equilibration | `Model2D._hlu_preconditioner`, `_sheet_preconditioner`, and the sweeps in `_scaling` | share one helper |
| D14 | ACA with partial pivoting | `linalg.hmat.aca` (Python, probes 8 columns), `hmat_point._aca_into` (stores the block exactly), `iron_bem._aca_into` (worst row + audit), `hmat2d.aca` | share one compiled ACA with the strongest guard; the kernels stay separate. The three dead-row rules are three answers to one problem (result at the level of the tolerance) |
| D15 | Block partition and cluster trees | `hmat.block_partition`, `hmat_point._partition`, `iron_bem._partition`, `hmat2d.block_partition_images`; `hmat.cluster_tree`, `field._build_tree`, the bisection in `Hodlr`; `_box_images` twice | share |
| D16 | H-matrix engines for the same 2D operators | C2 and C3 | keep C2 for a metric of one's own, as now |
| D17 | Cross approximation and truncation for HODLR | Python and compiled, which differ (the compiled one recompresses in place) | keep the compiled one, the Python one as its test only |
| D18 | Cartesian P entry | `hmat2d.p_cart_pair` (graded Gauss far away) and `compressed._hk_row` (closed form everywhere) | share; the far-field formula of the first is the one with a stated reason |
| D19 | DONE in 0.122.10 (section 10): `linalg.linesearch.backtrack`; the cells' compiled halving stays. Line searches | N1/N2, N3, N6, N8, N9, N11: six, with 8 to 12 halvings and three acceptance tests | share one function with the test as an argument |
| D20 | DONE in 0.122.46 (section 10). Cell and row Newton | `_cell_one`, `_row_one` | extend: a cell is a row of one filament (D57 already joined the sheets) |
| D21 | DONE in 0.122.46 (section 10); the cut-off stays an argument, by measurement. Shifted near matrix for a preconditioner | `CompressedInductance.near_matrix`, `VolumeInductance` (one global cut-off), `MixedCompressed.near_matrix` (per pair) | share; decide the cut-off rule by measurement |
| D22 | Field trees | C8, C9, C10 and the GPU walk | keep: different accuracy and cost per evaluation; one tree builder (D15) |
| D23 | Dense and compressed version of every operator, host and device version of every product | section 5, section 6 | keep: the dense and host ones are the references the others are tested against |
| D24 | PART DONE in 0.122.11 (section 10): the GPU size gate, the CUDA threads and the 200 000-entry switch are one number each. Small constants held twice | GPU size gate (two), CUDA `THREADS` (two), BLAS-3 weight 1/16 and 1/10, the 200 000-entry switch (two), image-set checks (four) | share |
| D25 | DONE in 0.122.9 (section 10): `linalg.stepctl.bdf`, `bdf2_weights`, `bdf2_as_euler`, `bdf3_weights`. (LTS) BDF2 coefficients | T2, T4, T7, `linalg.stepctl`: seven places | share: one function in `linalg.stepctl` (with D2) |
| D26 | DONE in 0.122.47 (section 10); with `Model2D`: not joined, by decision. (LTS) The strands' Newton loop | N13, twice; against the sheets' N1/N2 | join the two: "a prescribed current and a series circuit are networks". With `Model2D`: open, the residuals differ, the loop could be one (with D4) |
| D27 | (LTS) Stall rules | `StrandDynamics` (not reported to the user), `StriatedSheet._solve` (counted), `Model2D` (none: a line search and a shorter step) | share one rule, with a warning (with D19) |
| D28 | (LTS) scipy's GMRES in the strands' yoke coupling | L22 | DONE in 0.122.1: identical iteration counts and results (section 10) |
| D29 | DONE in 0.122.2 (section 10). (LTS) SuperLU with the same symmetric ordering, set up by hand | `thermal.lines._factor_solve`, `em3d.model` (l. 1474) and `em3d.volume` (l. 531) through `_ScaledLU`, a class that exists twice; `em2d.iron._BorderedLU` with a given permutation | extend `factorize` by an ordering, a permutation and a check of the solution; the four then go (with D12) |
| D30 | (LTS) Block-diagonal preconditioners | R12 and R13 | share: one in `linalg/` with the blocks' index sets given. This is the candidate D59 announced |
| D31 | (LTS) Iron inside a conductor's Newton | N8 with `Iron.linearization` (sheets), N14 (strands) | measured on a sheet case (0.122.33, PERFORMANCE): the iron's own Newton took 30 % of the run in factorisations; it now keeps its factorisation and solves each step by GMRES, the strands' rule, in `Iron.direction` (14 % of the run). The two outer couplings stay: the sheets need the iron's answer inside a dense Jacobian (`linearization`, 133 times in that run, 2 s), the strands one product at a time |
| D32 | DONE in 0.122.26 (section 10): one loop, three users; `QuenchAlong` keeps its own. (LTS) Coupling of field and heat | N12 (sheets, `quench.sheets2d`), N15 (strands) | join: one loop with the two field models behind it, once the conductor interface exists (D60 step 4) |
| D33 | MEASURED in 0.122.28 (section 10): each kept, the implicit alternative costs 5 to 6 times more. (LTS) What to do where a heat step fails at the onset of a quench | N16 (sub-steps), `Lines`' step control, `HeatModel.run` (halving) | join: one of them, measured on the same case |
| D34 | DONE in 0.122.25 (section 10): the scheme is one; it was wrong, not only first order. (LTS) Coupling of a network | N17: `Network.solve_with` (strands, BDF2), `NetworkRows` (sheets, backward Euler) | join (result: a sheet run with a network becomes second order in it) |
| D35 | PART DONE in 0.122.9 (section 10): the norm per block is `scale="block"`; `Lines.run` keeps its estimate. (LTS) Step control on states that live on changing meshes, and on the enthalpy | S12 against S5 | extend `LTEController` by a function that evaluates an old state where the new one lives, by a norm per block (S10) and by the enthalpy; then `Lines.run`, `StrandQuench.advance` and `LumpedWindings.run` use it (with D3) |
| D36 | DONE in 0.122.24 (section 10). (LTS) Adiabatic hot spot | `QuenchFronts._hot` (midpoint rule), `quench.sheets2d.Adiabatic` (exact enthalpy) | join: use the enthalpy (result) |
| D37 | (LTS) Cable and layup averages | `strand_quench.CableLaw`, `_Fit`; `materials.thermal.Layup`, `Law` | join into `Layup`; the differences (copper's conduction only, void) become options **Done, 0.122.32:** `thermal.Mixture(store, conduct, total)`; `Layup` and `CableLaw` are its constructors, each to round-off of its own formula (tested); `k_perp` and the range intersection stay with `Layup`. |
| D38 | (LTS) Copper and insulation fits | `materials.cryo` (ROXIE's database) and `materials.copper` / `materials.thermal` (NIST); two different fits are both called `k_cu_nist`, up to 2.7 % apart | join under one registry with the source in the name; no fit dropped silently. `materials/` belongs to the fitting session **0.122.30 (D72):** the sheets' copper is in the registry under its own names and the sheet laws take a `source=`; both sets kept. **0.122.31 (D73):** one default for tape and strand (k closed form, rho continued); the rational k warns outside RRR 50 to 500. Open: the default cv. |
| D39 | (LTS) Small dense network solves | L23 | keep dense; one helper that equilibrates |
| D40 | (LTS) h-p adaptivity from a reference solution (`Lines`) against windows from the bend of the temperature (`em3d.adapt`) | — | open: which of the two a 3D sheet model should use |

**Order proposed by the low-temperature session**, cheapest first, each with its test unchanged: D28; D25; D29 (removes
four SuperLU calls there and two in `em3d`); D30; then D35, which lets three steppers go; last, with the conductor
interface, one Newton loop (D26, D4), one coupling of heat and field (D32), one coupling of a network (D34).

## 8. Text that disagrees with the code (found while reading, not corrected here)

- `thermal/fem.py` module text: "SuperLU only (no CHOLMOD)"; the code passes `cholmod=True`.
- `VolumeModel._solve_real` docstring: replaced "when c has moved by more than 1.5"; the code uses 3.0.
- `linalg/__init__.py`: "H-matrices and Krylov wrappers follow"; they are there.
- `Model2D._lin_solve` (L1) passes no absolute floor to `fgmres`; every other caller does.
- `Model2D`: once the hierarchical preconditioner has gone to "a new one for every system" it never goes back.
- `QuenchAlong`: `E_heaters` is per metre of magnet while `H` is in joules (KNOWN_ISSUES).
- `circuits/ladder.py` only re-exports `circuits` since 2026-12-19: there is one circuit code under two names.

## 9. Low-temperature modules: what is a task of its own and stays

From the low-temperature session's table. `StrandDynamics` as the round-strand conductor type behind the common
conductor interface (D60 step 4); events that depend on the solution (`protect`, `_events`, `_detect`), to be
offered to the sheet models; `current_sharing` and `QuenchFronts._thresholds` (conductor law, closed form or
bisection); `miits`; `QuenchAlong` (the reference for a quench that travels) and `QuenchFronts` (the same on a
whole magnet, with fronts, speeds and a lumped cross-section only added: D59 applied); `Lines` (the space changes
in every step) with `replay`; `Network` against `TurnLadder` (open: whether the ladder is written as a network,
its Jacobian is far larger); `Iron.factorise`; the readers and pages of the `roxie` subpackage (no solver; the
pages belong beside the package's plots once the subpackage is dissolved); `em2d/outline.py` (free outlines to a
mesh, nothing of ROXIE's in it). Open there: the moving frame of `Lines` (off by default: keep or drop), a GPU
route for the strands' operators, `Lines(nodal=True)` against `HeatModel` on an extruded mesh.

## 10. Rules that were joined or removed, and what replaced them (D67)

Kept so that what was learnt is not lost with the code that carried it. Each entry: what there was, why, what there
is now, and what was measured on the case the old rule was found on.

### 0.122.1: one GMRES (dup. 10, 28)

**What there was.** Seven calls of scipy's restarted `gmres` beside the package's `fgmres`:

| Where | How it was called | Why it was so (commit, note) |
|---|---|---|
| `em2d.strands.IronCoupling._newton` (L22) | restart 60, one cycle; right-preconditioned BY HAND, the operator being A P^-1 | "from the left scipy stops on the preconditioned [residual], whose units are a potential's, and then reports failure on the true one" (c6cf861) |
| `em3d.ac.frequency_response` (L18) | complex, preconditioned from the left with a complex factorisation, restart 100, 10 cycles; true residual checked afterwards, a warning beyond 100 tol | the research code computed Q from a solution whose `info` it printed under `verbose` only (parent notes): the check is what was added here (aed302f) |
| `VolumeModel._frequency` (L16) | complex, from the left with a REAL factorisation applied to both parts, restart 100, 20 cycles; the same check | 67339c3 |
| `Iron3D._gmres_S` (L14) | restart min(n, 100), 5 cycles, right-preconditioned by hand with the HODLR inverse of S | 999ddd0 |
| `Iron3D._linear_solve` (L12) | from the left with the dense LU of K_dd + W, restart min(300, n), 2 cycles, rtol 1e-11; a miss within 1e-9 of the true residual is taken and counted (`gmres_near`), a real miss goes to the dense Schur complement | the left-preconditioned estimate "came back with 1.1e-11 to 1.9e-11 in a third of the solves and was sent to the dense Schur complement for it (several times the cost of the solve, until 0.56.0)" (a6adfb9) |
| `Iron3D._linear_solve_hmat` (L13) | right-preconditioned by hand on rows balanced by the operator (NOT in Newton's scaling, "a similarity transform with a condition of 1e30, under which GMRES does not move"), restart from `gmres_bytes` (20 to 300), up to 600 iterations, then up to three continuations from the iterate with a tighter tolerance, judged in Newton's norm | 999ddd0, `IRON_BEM_COMPRESSED.md` section 3 |

**What there is.** `fgmres(op, pre, b, eta, m, atol, xp, x0)`: right-preconditioned and flexible, stops on the true
residual, complex vectors allowed, a start value allowed. `fgmres_continued(..., passes)`: further bases that go on
from the iterate, counted. `basis_size(n, itemsize, ...)`: the basis by a memory budget (the compressed 2D model's
rule, which now calls it). Everything in the table's right column is kept: the balanced rows, the judgement in
Newton's norm and the three continuations of L13; the acceptance of a near miss and the dense fall-back of L12; the
warnings of L16 and L18 (now on GMRES's own flag, which is the true residual). What went: preconditioning from the
left (L12, L16, L18), the hand-written right preconditioning (L13, L14, L22: `fgmres` does it), and the fixed
restart at 100 of the frequency solves (a basis by memory, up to 400 vectors, then passes).

**Measured** (MacBook Pro M5 Pro, one numba thread; iterations before -> after, results compared to all digits printed):

| Case | Before | After | Result |
|---|---|---|---|
| strands with a yoke, the invented magnet of the tests, 5 and 20 steps | 813, 1660 | 813, 1660 | losses equal to 13 digits |
| thin ohmic ring, compressed, 16 frequencies | 2 to 3 each (45) | 2 to 3 each (42) | sum of Q equal to 12 digits |
| helical cable (2784 triangles), compressed, 7 and 6 frequencies | 38, 46 | 38, 45 | 10 and 13 digits |
| plate with a hole (volume, compressed), 50 Hz, 200 Hz, 5 kHz, 100 kHz | 13, 24, 75, 97 | 12, 21, 63, 83 | power equal to 11 digits |
| iron box, dense boundary, 9 and 15 nodes a side (15 and 17 Newton iterations) | 479, 1015; near misses 0, 2 | 439, 811; near misses 0, 0 | field equal to 13 digits |
| iron ball, compressed boundary, linear and steel | 5, 28 | 5, 28 | field equal to 13 digits |

The frequency solves and the dense iron need fewer iterations because the basis is not cut at 100 (the volume at
100 kHz needed 97 of them) and because the iteration stops when the TRUE residual is reached. Nothing needs more.

**Not tried, and why:** making the complex preconditioner of L16 complex as L18's is (dup. 11 will measure the two
against each other on one case and keep one).

### 0.122.2: SuperLU called in one place (dup. 29, the sparse part of dup. 12)

**What there was.** 22 calls of `scipy.sparse.linalg.splu` in ten modules, four of them set up by hand for a matrix of
a known kind:

| Where | What | Why (as its text said) |
|---|---|---|
| `em3d.model` (`_ScaledLU`, `krylov["ordering"] == "symmetric"`) | scaled to a unit diagonal by \|d\|^-1/2, minimum degree on A + A^T, no pivoting, symmetric mode; the general one on a zero pivot | symmetric and quasi-definite (positive on T and psi, negative on V): "20 turns of the Pancake3D coil: 11 s against minutes; residual of a solve 2e-2, which is a preconditioner's" |
| `em3d.volume` (`_ScaledLU` again, `_spd_factor`) | the same, only where the diagonal is positive; else the general one | "1.35 s and 30 million entries against 3.4 s and 39 million ... the same solves to 2e-13" on a ball of 18 239 tetrahedra |
| `thermal.lines` (`_factor_solve`, `_block_solver`) | minimum degree on A + A^T, pivot threshold 0.01, NO scaling; the solve checked (finite, residual 1e-8), COLAMD where it fails | "a third of COLAMD's fill here" |
| `em2d.iron` (`_BorderedLU`) | a permutation given by the caller (interior nodes in reverse Cuthill-McKee order, the dense boundary block last), no ordering by SuperLU | "1.2 s against 0.2 s on a yoke of 12000 triangles with 422 boundary elements" |

**What there is.** In `linalg.factor`: `splu` (the general one), `splu_symmetric(A, scale, pivot)` with `ScaledLU`,
`factor_solve` (checked, with the fall-back) and `PermutedLU`. The four reasons above are in their docstrings. The
callers keep their own decisions: when the symmetric ordering is asked for, what happens on a zero pivot, which
ordering the 2D iron computes (`_BorderedLU.ordering`). `factorize(A, sparse=...)` is unchanged; its `sparse`
callbacks now call these.

**Measured.** The calls to SuperLU have the same arguments as before, so the arithmetic is the same: the cases of
the 0.122.1 table above give the same iteration counts and the same digits (strands with a yoke, the frequency
solves, the iron). One difference in principle: the volume's scale was d^-1/2 and is \|d\|^-1/2 now, the same where
it is used (d > 0).

**Left as they are:** `spsolve` in `VolumeModel.steady_ramp` and `lsqr` in `em3d.adapt` (one call each, no factor
kept); the dense solves (`np.linalg.solve`, `lu_factor`), which go with the kept preconditioner (dup. 8).

### 0.122.3: the kept preconditioner, one object with each model's rule as options (dup. 7, step 1 of 2)

**What there was.** `PRECONDITIONER_RULES.md` has it in full: thirteen rules. The three closest were written out in
`Model2D._lin_solve_compressed`, `Model3D._solve_compressed` and `StriatedSheet._krylov_step`: the same scheme (a
factorisation kept for a step size, a baseline, a drift ratio of 1.6, a retry after a failure) with eleven
differences in the details.

**What there is.** `linalg.precond.KeptPreconditioner`. The scheme is written once; every difference between the
three is an option with a name, and each model sets the options that reproduce its rule:

| Option | Compressed 2D | Compressed 3D | Striated sheet |
|---|---|---|---|
| `refresh`, `drift` | 40, 1.6 (settings) | 15, 1.6; 0, 1.0 with `pc="hlu"` (settings) | 60, 1.6 |
| `key_change`, `key_ratio` | 30 % of dt, new/old | 30 % of dt, new/old | 20 %, old/new |
| `baseline`, `base_floor` | first CONVERGED solve; 3, or 1 with `pc="hlu"` | first solve, converged or not; 3 | first solve; 0 |
| `when` | lazy (before the next system) | eager (at once) | eager |
| `gate`, `patience` | no cost model | counted work, 1.0 | none |
| `waste_rule` | with `pc="hlu"`, with the switch for good | no | no |
| `on_fail` | retry from zero | retry from zero | continue from the iterate |
| `retry_needs_good` | yes | no | no |

**Measured: nothing moved.** A plugin recorded, for each of 262 unit tests of the 2D, 3D, striated, heat, volume and
quench models, the sequence of all GMRES solves (iterations, converged) and the number of factorisations, before and
after. 261 sequences are identical. The one that differs is the test that forces continuations
(`test_gmres_goes_on_from_where_it_stopped`, a basis of 3): its ten continuations now go through `fgmres(x0=)`,
which the plugin sees twice (83 solves and 218 iterations became 93 and 230 in the record: ten solves and their
twelve iterations counted double); the model's own counters, which the test asserts, are unchanged.

**What this step did not do**, on purpose (D67): choose between the options. The table is the list of what is to be
measured next, one row at a time, on the cases of the rules concerned (`PRECONDITIONER_RULES.md` names them and says
which constants have no test): the baseline at the first converged solve everywhere (in 3D and the striated sheet a
first solve that fails switches the drift rule off for that factorisation); the continuation after a failure
everywhere; `retry_needs_good`; lazy against eager (a November measurement in the research code has eager as a 6 %
loss once threading is right); the rule on dt gated by cost or not. And the rules not yet in the object: the dense
2D and 3D solves (R1, R6), heat (R8), the volume (R9), the lines.

### 0.122.4: the baseline is the count of the first converged solve, in every model (dup. 7, first option settled)

**What there was.** `baseline="first"` in the compressed 3D model and the striated sheet: the iteration count of a
factorisation's first solve was its baseline whether that solve converged or not (`PRECONDITIONER_RULES.md`,
difference 1). A new factorisation whose first solve failed got the whole basis as baseline (200), 1.6 times that
can never be exceeded, and only another failure replaced it.

**What there is.** `baseline="converged"` in all three models, as the compressed 2D model always had it. The option
stays in `KeptPreconditioner` (no model uses "first"). In the same change the options were made independent of each
other: in 0.122.3 the object's "converged" branch still carried the 2D model's lazy, ungated replacement with it,
which the first measurement showed (14 factorisations became 6 on a run without any failure) before it was released
to any model.

**Measured.** A 3D field ramp (the strip of `test_field_ramp_matches_the_dense_path`, 29 steps), GMRES iterations /
factorisations / failures, "first" against "converged":

| Case | first | converged |
|---|---|---|
| as released (basis 200) | 776 / 14 / 0 | 776 / 14 / 0 |
| basis cut to 6 | 686 / 32 / 10 | 644 / 32 / 7 |
| basis cut to 4 | 750 / 72 / 53 | 750 / 72 / 53 |
| preconditioner weakened (`pc_factor` 0.3), basis 12 | 1764 / 52 / 46 | 1740 / 52 / 46 |

The loss agrees with the dense run to 1.6e-10 in every row. And for the 262 unit tests of the 0.122.3 record the
sequences of solves are unchanged, the striated sheet's forced continuations included: none of them has a new
factorisation that fails and is then used again.

**Not measured:** a production-size case with failures (KNOWN_ISSUES 0.55.3: 9 of 2800 systems on steps where Kc
falls under the state). The rule can only matter there; nothing says it could do worse, since it differs from the
old one exactly where the old one had no baseline worth the name.

### 0.122.5: after a failed GMRES the iteration goes on from its iterate, in every model (dup. 7 and part of dup. 9)

**What there was.** `on_fail="retry"` in the compressed 2D and 3D models: a kept preconditioner that failed was
replaced and the system solved again from zero; a NEW one that failed was a failure at once, and its inexact
correction went to Newton with a warning. The striated sheet had the continuation since 0.119.1.

**What there is.** `on_fail="continue"` in all three: with a new preconditioner where the old one was not of this
state, GMRES goes on from the iterate (`fgmres(x0=)`); where the preconditioner was new it goes on once with the
same one. `retry_needs_good` (2D) still decides whether a preconditioner that never converged is replaced; it is not.
The warning comes after the continuation has failed too. In 2D the iteration runs in the preconditioner's scaling:
the start value is handed over as the correction and scaled there.

**Measured.** GMRES iterations / factorisations / failures / Newton iterations, retry against continue:

| Case | retry | continue |
|---|---|---|
| 3D ramp as released (basis 200) | 776 / 14 / 0 / 116 | 776 / 14 / 0 / 116 |
| 3D, basis 8 | 645 / 20 / 0 / 116 | 606 / 21 / 0 / 116 |
| 3D, basis 6 | 644 / 32 / 7 / 117 | 566 / 31 / 0 / 116 |
| 3D, basis 4 | 750 / 72 / 53 / 131 | 545 / 58 / 1 / 116 |
| 3D, weak preconditioner (`pc_factor` 0.3), basis 12 | 1740 / 52 / 46 / 124 | 1322 / 49 / 1 / 116 |
| 3D, weak preconditioner, basis 20 | 1370 / 16 / 2 / 116 | 1291 / 18 / 0 / 116 |
| 2D axisymmetric tapes, basis 6 and 3 | 215 / 3 / 0, 197 / 15 / 0 | 211 / 3 / 0, 172 / 15 / 0 |
| 2D Cartesian stack, with and without images, basis 6 and 3 | 370, 236, 492, 323 | the same |

The loss agrees with the dense run to 1.6e-10 in every 3D row. On the 262 recorded unit tests two sequences differ
from 0.122.4: the 3D test with a Kc that falls in every step, which has three real failures (7306 iterations in the
record became 7383, of which the continuations are counted twice by the recorder; 50 factorisations became 51), and
the 2D test that asks for a residual no iteration can reach (9 linear solves became 8).

**A fault found by the record, before release:** the first version handed the 2D continuation its start value
unscaled. The pathological 2D test then needed 117 Newton systems and a rejected step where 9 had served; its
assertions still passed. The 2D measurements made with that version showed "no difference", which was wrong.
`test_gmres_goes_on_from_its_iterate_in_the_models_scaling` holds it now.

**Still to settle** (dup. 9): the last resort where the continuation fails too. Today an inexact correction with a
warning in 2D, 3D and the striated sheet; a direct solve, an exact factorisation or an error elsewhere.

### Measured, not yet decided: an aged preconditioner replaced at once or before the next system (`when`)

Compressed 2D replaces lazily (the aged one has just converged; the new one is made at the NEXT system's state);
compressed 3D and the striated sheet eagerly, at the state just solved. On 2026-12-26, with nothing else changed,
GMRES iterations / factorisations, eager against lazy (results identical to all ten digits printed in every row):

| Case | eager | lazy |
|---|---|---|
| 3D strip, field ramp to 2 mu0 Kc, 29 steps | 776 / 14 | 734 / 14 |
| the same to 6 mu0 Kc | 775 / 15 | 775 / 15 |
| the same strip with twice the elements along it | 812 / 14 | 811 / 14 |
| 2D, ten tapes, axisymmetric and Cartesian, constant Kc and Kim, 7 of 8 cases | equal | equal |
| 2D Cartesian stack with images, Kim law | 2471 / 2 | 2241 / 2 |

Lazy is equal or better in every row, by 5 and 9 % where it differs, which agrees with the research code's
measurement (eager "is a 6 % LOSS once threading is fixed", the parent repository's notes). **Not adopted yet**: these
are cases of a few hundred unknowns with one to fifteen factorisations. The eager rule came with the 3D scheme
(404d1fc) and its cost gate (9decb52) from runs with a volume conductor, where a factorisation costs 130 iterations,
and the striated sheet's from a cable of 21 layers; the option is switched in a model only after a run of that kind
(the pancake and cable benchmarks, the striated cable), which is a job for the cluster and not for a laptop.

### 0.122.6: the dense 3D solve's kept LU in the same object (dup. 8, R6)

`Model3D._solve` kept a dense LU of an earlier Newton matrix as GMRES's preconditioner above 1500 unknowns: replaced
at once when a solve needed more than `krylov["refresh"]` = 10 iterations, with no baseline, no ratio and no rule on
the step; a new LU solved its own system directly, and so did the one made after a failure. That is
`KeptPreconditioner(refresh=10, drift=0, key_change=inf, when="eager")` with `solve(..., direct=)`: an exact
factorisation's baseline is zero iterations, and one made for this very matrix solves it without GMRES. Record of
solves for the 43 tests of the 3D model, its quench, circuit and Newton tests: unchanged (`test_krylov_solve_gives_
the_direct_answer`: 61 GMRES solves, 446 iterations, before and after). No rule was changed.

### 0.122.7: the last four rules in the same object, each as it was (R1, R8, R9, the lines)

Every kept factorisation of the package now goes through `linalg.precond.KeptPreconditioner`. No rule was changed:
each of the four came with something the object did not have, and that is now an option with a name, to be measured
against the others on the rule's own case before any is removed.

| Rule | What it is in the object | What had to be added |
|---|---|---|
| R1, dense 2D (`Model2D._lin_solve`) | `waste_rule` with `build` returning (P, budget, 1): the single-precision inverse is kept until it has cost `krylov["budget"]` = 50 iterations more than when new, replaced before the next system; no rule on the step (`key_change` = inf); after a failure a new one and the solve from zero | `for_good=False` (the hierarchical rule's "a new one per system from now on" is not part of it); `trust` = `k_ok` = 8: a NEW inverse that fails or needs more is dropped and the solve returns unconverged. What follows stays in the model: the direct solve in double precision and the back-off 1, 2, 4, 8, 16 |
| R8, heat (`HeatModel.step`) | `refresh` = 25, no ratio, lazy, retry from zero after a failure; key (dt, number of free nodes) by equality, in the caller | `judge_new=True`: a new factorisation that needs more than 25 is replaced before the next Newton iteration too. The exact Jacobian after a second failure stays in the model. Kept as it was, and visible now as one line: the verdict "aged" of a step's last iteration is dropped at the next step |
| R9, volume conductor, compressed (`VolumeModel._solve_real`) | key = the scheme's coefficient c, no rule on iterations (`refresh` = inf) | `key_ratio="larger"` (a factor `refactor` = 3 either way), `on_fail="report"` (nothing is done; the model warns) |
| the lines' whole factorisation (`Lines._newton`) | the `direct` scheme of 0.122.6 with no rule but failure, one object per Newton solve | nothing. The blocks' own factorisation, made once per solve with the whole matrix behind it, is not a kept preconditioner and stays as it is |

Not moved, and why: the volume conductor's dense LU (a direct solve, made again when c differs at all: no rule),
the strands' dense and block solves (nothing is kept across solves), `IronCoupling`.

Record of solves (the sequence of GMRES calls with their counts, test by test): the same as 0.122.6 on 377 tests of
the 2D model, heat, quench, circuits and the volume conductor, 166 of which solve, and on the 22 tests of the lines.

What this makes measurable, in the order of the expected gain: R8's verdict dropped at the step (one line);
`judge_new` against a baseline for the heat rule; a drift ratio and the continuation for the volume conductor, which
has neither; the budget against the ratio for dense 2D ("budgets of 5 to 200 change run time only", 0.8.0).

### Measured after 0.122.7: three of the four rules against their alternatives

Each on the rule's own tests, with the options of `KeptPreconditioner` set from outside and the solves counted.

**Volume conductor (R9): the rule on the coefficient alone is right, and stays.** The problem is linear, so a
factorisation of R + c L_near ages only through c. On the 12 tests of the volume model (720 solves, 8475
iterations, 37 factorisations) a drift rule of 1.6 on the baseline, with or without a floor of 15, lazy or eager,
never fires: the same solves, one for one. A new factorisation for every solve, the bound of what any rule on c
could gain, is 8251 iterations for 721 factorisations: 3 % for twenty times the factorisations. The continuation
after a failure changes nothing either, because no solve fails. `on_fail="report"` therefore stays untested by a
failing case; it is to be looked at with dup. 9.

**Dense 2D (R1): the budget beats the ratio, and stays.** 113 tests of the dense 2D model, its quench, circuits and
iron (26 000 to 28 000 Newton systems, 5716 of them solved directly in every variant):

| Rule | GMRES iterations | Inverses |
|---|---|---|
| budget 10 | 64 195 | 2148 |
| budget 20 | 68 513 | 1379 |
| **budget 50 (the setting)** | 79 159 | 779 |
| budget 200 | 94 298 | 320 |
| ratio 1.6 on the baseline, floor 3, before the next system | 78 944 | 1378 |
| the same, at once | 96 897 | 814 |

The ratio needs 77 % more inverses for the iterations of budget 50, or 22 % more iterations for its inverses. A
ratio retires an inverse that went from 2 to 4 iterations, which costs two iterations per system, and keeps one that
went from 20 to 30; the budget counts what the age has cost. Among the budgets the trade is the one 0.8.0 found
("only changes run time"): which is fastest depends on the size, an inverse being cubic and an iteration quadratic,
and these tests are too small to say (0.05 to 0.36 s of inverses in 70 s). That the budget is the better rule here
is a reason to try it on the compressed paths, where the 3D model already has it in counted work (`gate`) and the 2D
model has a ratio; not done.

**Heat (R8): not decidable on the tests.** With or without `judge_new`, with or without the verdict dropped at the
step: 21 263 solves, 108 895 iterations and 403 factorisations on 60 tests, the same in all four. The limit of 25
never fires there. It needs a case with a conductivity that depends strongly on the temperature.

### 0.122.8: one frequency-domain solve, the preconditioner by measurement (dup. 11)

`em3d.ac.frequency_response` (sheets) and `VolumeModel.frequency` each solved (R + i w L) x = rhs with the package's
GMRES since 0.122.1, with code of their own and different preconditioners. Both now call
`linalg.harmonic.harmonic_solve(R, L_near, apply_L, w, rhs, tol, passes, pre)`. The record of solves of the 39 tests
that use either is unchanged.

The row D11 asked for a measurement of the two preconditioners. Each on the other model's cases:

| Case | `pre="real"`: R + w L_near for both parts | `pre="complex"`: R + i w L_near |
|---|---|---|
| plate with a hole, 921 unknowns, 50 Hz to 100 kHz | 10, 18, 52, 66 iterations; 0.26 s | 10, 18, 56, 68; 0.28 s |
| the same, 6919 unknowns | 11, 18, 62, 127; 1.2 s | 11, 19, 65, 142; 2.2 s |
| sheets: helical cable, 7 frequencies at 1e-8 | 14 to 17; 0.39 s | 5 to 6; 0.65 s |
| the same, 6 frequencies to 3 MHz at 1e-11 | 14 to 24; 0.38 s | 6 to 8; 0.57 s |
| sheets: thin ring, 16 frequencies | 2 to 3 | 2 to 3 |

**Volume conductor: real, as it was.** No more iterations than the complex one (fewer at high frequency), and half
the time: the matrix is symmetric positive definite and real, so it is factorised by Cholesky in real arithmetic.
**Sheets: complex, as it was**, on the iterations: a third. At this size the real one is still faster in time,
because the factorisation is most of it; with the product costing more than the factorisation, as in every
compressed model of production size, the iterations decide. `frequency_response(pre="real")` is there for the case
where they do not, and the choice has to be looked at again on a cable of production size.
Why they differ: a volume's R is as large as w L at the frequencies of interest over the whole spectrum (diffusion),
so R + w L_near has the modulus right and the phase wrong by a bounded angle; a sheet model's contact and bridge
resistances make R small against w L for most of the modes, where the phase is what the preconditioner must get.
That is a reading, not a measurement.

### 0.122.8: the dense 3D solve replaces an aged LU before the next system (R6; the first rule changed)

`Model3D._solve` above 1500 unknowns kept the research code's scheme: when a solve needed more than 10 iterations a
new LU was made at once, of the matrix just solved, and the next system began with GMRES and that LU. With
`when="lazy"` the new LU is made of the NEXT matrix, which it solves directly, so that the factorisation does a
solve's work and is of a later state. A strip in a field ramp past penetration and back, 30 steps, on the Krylov
path (one run each, laptop on power, nothing else running):

| Unknowns | Rule | Time | LU | GMRES iterations |
|---|---|---|---|---|
| 345 | at once (until 0.122.7) | 0.4 s | 51 | 1596 |
| | before the next | 0.3 s | 32 | 1140 |
| 1645 | at once | 11.1 s | 117 | 2950 |
| | **before the next** | 8.6 s | 69 | 1838 |
| | budget 50, before the next | 7.9 s | 50 | 2897 |
| | budget 20, before the next | 7.0 s | 71 | 1981 |
| 3337 | at once | 82.8 s | 138 | 3604 |
| | **before the next** | 60.3 s | 83 | 2368 |
| | budget 50, before the next | 68.7 s | 68 | 3636 |
| | budget 20, before the next | 54.2 s | 87 | 2623 |

Newton iterations and steps are the same in every row (233 and 30; 255 and 30) and the loss agrees to 5e-16. On
the 58 tests of the 3D model forced onto this path: 1526 LU and 144 731 iterations against 2070 and 161 376.
Adopted: `when="lazy"`, the count of 10 as it was. The budget of dense 2D (R1) is as good or better in time at 20
and worse at 50, and which budget is best moves with the size (a factorisation is cubic, an iteration quadratic);
it is not adopted without a rule for the budget, which would be the counted cost that the compressed 3D model
already has (`gate`). That is the next thing to try here, and it would make R1 and R6 one rule (dup. 8).
Record of solves: two tests differ, both on this path (`test_krylov_solve_gives_the_direct_answer` 56 solves and
384 iterations against 61 and 446; one quench test 58 against 59); no result or tolerance moved.

This is the measurement that "eager against lazy" (above, not decided on small compressed cases) was waiting for,
on the dense path only. The compressed paths have no direct solve to gain, and stay as they are until a
production-size run.

### 0.122.8: what was looked at and not joined (dup. 13, dup. 30)

**The dense Schur block of the 2D preconditioners (dup. 13): joined as far as it is one thing.** The hierarchical
and the sheet-mode preconditioner each equilibrated their dense block by four sweeps and factorised it, with the
same lines; that is `linalg.factor.EquilibratedLU`, and the record of solves is unchanged. The sweeps in
`Model2D._scaling` are not the same computation (they scale the border of the WHOLE matrix against the group rows,
blocks apart) and stay. The two Schur complements themselves are different eliminations (all of J by a
hierarchical inverse; the internal nodes with the sheets' far field) and stay.

**The two block preconditioners (dup. 30): not joined.** The strands' (R12) is assembled from the formulation: a
2 x 2 inverse per strand and a dense LU per cable of that cable's own network with the operators inside it, on
index sets that overlap the strands'. The lines' (R13) is cut out of the assembled sparse Jacobian (the entries
inside a block of lines) and factorised as one sparse matrix. What they share is the sentence "solve block by
block", three lines of code. Section 7 of `REORGANISATION.md`: two rules are not joined because they look alike.

### 0.122.9: the BDF coefficients in one place (dup. 25), the striated sheet on unequal steps (dup. 2)

`linalg.stepctl` has the coefficients in the three forms the models use: `bdf(dt, dt_prev, order)` (the derivative
at the new time; circuits, strands), `bdf2_weights(w)` (the same without 1/dt; volume, lines), `bdf2_as_euler(dt,
dt_prev)` (a BDF2 step as an Euler step of dt / a0 from c1 old + c2 older; `Model2D.run`, `run_circuit`,
`Model3D.run`, `HeatModel.step`, `StriatedSheet.step`, the controller's own estimate) and `bdf3_weights` (volume).
`Model2D._bdf2` and `circuits.network.bdf` are gone (`circuits.bdf` is the same function, imported). Every caller
keeps its arithmetic to the last bit except the heat model's second-order option, which now forms c1 H + c2 H_old
in place of ((1 + w)^2 H - w^2 H_old) / (1 + 2 w): rounding.

**`StriatedSheet` (T3) now steps with BDF2 on unequal steps** (result). It had the scheme for equal steps only, any
change of step being an Euler step, so `relax`, which doubles its step, was first order at every doubling. Measured
on the case the rule of 8 steps per doubling was found on (six filaments, n = 30, a plateau of 254 s from steps of
1 s, against 32 per doubling; loss of the plateau):

| steps per doubling | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Euler at every doubling (until 0.122.8) | +35.6 % | +12.1 % | +3.4 % | +0.76 % | +0.14 % |
| BDF2 through the doubling | -22.7 % | -5.7 % | -1.3 % | -0.24 % | -0.04 % |

A third of the error at the same steps; the drift of the moment as before with the other sign (+1.9 % at 2, +0.09 %
at 8). The reason for the rule stands, so 8 stays the default. **Found on the way, and the one thing the old rule
did right by accident:** a plateau begins at a corner of the excitation, and the change of step there made the first
step an Euler step. With BDF2 across the corner the plateau's loss converges to a value 3.1 % low whatever the
steps per doubling, because the step differentiates through the kink. `relax` now drops the history at its start.
`run` on uniform steps across a corner has always done that and still does: give a run that ends at the corner and
a second one from it, or `relax`.

### 0.122.9: one step controller; the volume's rule is an option of it and stays the volume's (dup. 3, S6)

`LTEController` gained `order=3` (the distance to the cubic through four states, weighted with the errors of BDF3
and of the cubic on t^4 for the steps as they are; exact on a quartic, tested), `scale="run"` (rtol times the largest
value of the run so far), `scale="block"` (rtol times the block's largest value now) and
`estimate="extrapolation"`, which is the rule `VolumeModel.run` carried inline: the distance to the extrapolation of
one order LOWER than the scheme, times 1/2, w / (3 (1 + w)) or 1/4, with the exponent of the scheme. The inline
controller is gone; the volume's 15 measured runs (three schemes, three tolerances, a ramp and an oscillation) take
the same steps, rejections and errors to the last digit printed.

**The proposal was to replace the volume's rule by the local-error estimate ("different constants, 2/7 against
1/6"). Measured, it is not a matter of constants and the volume's rule is the better one**, so it stays (D67,
point 3). The table is in the module's text; in short, at equal error the extrapolation rule needs two thirds of
the steps on a 50 Hz oscillation with BDF2 (488 against about 750 for 1.4e-3) and 80 to 85 % elsewhere, and its
error follows rtol (0.6 to 1.4 times rtol) where the local-error estimate ends 2 to 70 times above rtol. With
implicit Euler the two are the same rule. **Not measured, and worth a measurement:** whether the sheet models,
which use the local-error estimate, would gain from the extrapolation rule too.

**The strands' adaptive run (S10)** rewrote the controller's `atol` before every estimate to get a tolerance
relative to the block's largest value; that is `scale="block"`. The rewriting added rtol times the largest value to
a tolerance that already had rtol times the local value in it, so at the largest entry the tolerance was 2 rtol.
Now it is rtol (result): on the unit test 350 steps for 6.9e-4 where it took 287 for 1.1e-3 at rtol 1e-5, 172 for
3.5e-3 against 141 for 5.6e-3 at 1e-4. The same error per step taken (287 steps scaled to 6.9e-4 are 363).

**Not joined: `Lines.run` (S12).** Its estimate is the third divided difference of states that live on meshes
which change from step to step, formed in a common space, with a tolerance on the enthalpy; the controller would
need the meshes to do the same. Its accept rules differ in constants (rejection above 1.5 where the controller's
is 1, growth between 0.3 and 2) with no reason stated and no case that shows one: open, a measurement on the
quench-along-the-magnet tests. `StrandQuench.advance` (given times, halving, events) and `LumpedWindings.run` (given
times, no control) are run loops and belong to dup. 1.

### 0.122.9: at the smallest step every field run raises (S7, decided)

`Model2D.run` accepted a step that Newton had not solved once the step was at `dt_min`, with no count and no
warning, where `run_circuit` and `Model3D.run` raise. It raises now, with the last good state in the exception
(`.state`). `HeatModel.run` keeps its rule on purpose: it accepts such a step, counts it
(`stats["unconverged_steps"]`), books its energy defect (`energy["residual"]`) and warns at the end of the run, so
nothing is hidden, and a heat step at the onset of a quench is the one place where the implicit balance can have
no solution near the old state.

### Package 2, what was left until 0.122.46 (below): the run loop (dup. 1)

Five loops (`Model2D.run`, `run_circuit`, `Model3D.run`, `HeatModel.run`, `StriatedSheet.run` / `relax`) and the
strands' (`StrandDynamics.run_adaptive`, `StrandQuench.advance`) still propose, land, extrapolate, reject and book
each for itself. They now share the coefficients, the controller and the rule at the smallest step. One driver
that the models hand a step function and their books is the remaining change of this package; it touches every
record a run makes and is done with the reference tests alone on the machine, not beside other work.

### 0.122.10: one backtracking line search (dup. 19)

`linalg.linesearch.backtrack(trial, accept, lam, halvings, lam_min)` replaces the loop that seven Newton iterations
wrote out: `Model2D.step` and `step_net`, `Model3D.step`, `StriatedSheet._solve`, `em2d.iron.Iron.solve`,
`em3d.iron.Iron3D.solve`, `HeatModel.step`, `StrandDynamics._solve`. What differs between them is an argument and
stays with its caller, with its reason in the module's text: sufficient decrease (sheets, iron in 2D) or any
decrease (iron in 3D, heat, strands); the 2D circuit's search that stays out while the constraints are open; the
striated sheet's merit with the iterate's scales; 8 to 12 halvings or a smallest length (1e-3, 0.02, 1e-4); and
what happens when no length is accepted (the last one is taken; in 3D with Kc following the step goes back to
passes with Kc held). No behaviour is changed: two callers apply half the last length tried when none was
accepted, as their loops did, now in a line of their own. The record of solves of the 259 tests of the sixteen
test files that use these loops is the same before and after. The compiled halving inside the cell and row
Newton (`striated._cell_one`, `tapecell._row_one`) is not a call of this function: it runs inside numba, on a
residual it has just formed (dup. 20).

**Not done here, done in 0.122.45 (below): one stall rule (dup. 27).** `StrandDynamics` accepts after 4 iterations within 10 times the tolerance
without telling the user, `StriatedSheet` counts its stalls, `Model2D` has none. Joining them changes when a step
is accepted and is a result; it goes with the loops (dup. 4, 26).

### 0.122.10: the two cuts of a Newton update measured against each other (dup. 5); not decided by the tests

Each sheet model now has the other's rule as `cut_rule`: "share" (`Model2D`'s default: the superconductor's share
1 - g dE/dK of the update against Kc) and "carried" (`Model3D`'s default: the update against max(Kc, the current
carried), without the elements whose Kc is below 1e-3 of the largest). On the 25 quench tests of both models
(`test_em2d_quench`, `test_em3d_quench`, the racetrack and the 3D pancake benchmarks), each run with each rule: **the
same number of Newton iterations in every test, and no failed step under either** (the 2D rule's own case 77
iterations in 36 steps either way; the normal zone along a tape in 3D 159 in 159). Both rules let a quenched tape
go, which is what each was written for (0.37.0 and 0.40.0 in 3D, 0.119.2 in 2D), and the tests hold nothing in
between that tells them apart. So neither default is changed and the switch stays, for the measurement that can
decide: a quench of production size with current sharing over many elements. The share rule needs no threshold
and follows from the law, which speaks for it if the costs stay equal.

### 0.122.10: small things of package 4

`em3d.iron_bem` had a copy of `linalg.hmat_point._box_images` (the boxes of a cluster tree under a symmetry map),
the same lines; it imports it now. The rest of package 4 was not started (the ACA and the partition: 0.122.45, below): the three compiled ACAs differ in their
guard against dead rows, and the two block partitions in the ORDER in which they split a pair (the larger column
node first in the iron's), so one of each changes which blocks are compressed and to what rank. That is a
change at the level of the ACA tolerance with a cost that only production sizes show (the parent repository's
notes: a noise floor under a kernel sent an ACA to kmax = 96 on a block of rank 4), and is measured on the
cluster, not on the unit tests.

### 0.122.10: the kept dense factorisations and `DenseFactor` (dup. 8, 12): one adopted, one tried and left

**`VolumeModel` without `compress=`: Cholesky.** The matrix c L + R of a time step is symmetric positive definite
and was factorised by LU. Through `DenseFactor(spd=True)` it is a Cholesky factorisation, which falls back to LU
where it finds the matrix is not definite. The conducting ball in a field ramp, rtol 1e-4 (one factorisation per
step, since c changes with the step): 3238 unknowns 12.9 s against 23.2 s, 9105 unknowns 176 s against 374 s,
the same 159 and 154 steps, Q equal to twelve digits.

**`Model3D`'s dense Krylov path: LAPACK's LU stays, `DenseFactor` is slower there.** `DenseFactor` forms the
explicit inverse once a factor has served more than four solves: one more factorisation's work, repaid where a
preconditioner serves hundreds of solves (the near fields: 0.7 ms a solve against 4.5 ms at n = 3047). The dense
3D LU serves about 28 solves before it is replaced. Strip of 3337 unknowns, ramp and back: 32.5 s against 26.8 s
with the same 83 factorisations and 2367 iterations; at 1645 unknowns 4.1 s against 4.0 s. So "the dense
factorisations go through `DenseFactor`" is not a rule: it holds where the factor is used often or is symmetric
positive definite. The one-off solves (`np.linalg.solve` in the frequency domain, the striated sheet's Jacobian,
the 3 x 3 borders) stay as they are.

### 0.122.11: constants that were held twice (dup. 24)

One number each now: the size above which a GPU is used (`linalg.device.GPU_MIN_POINTS`; `em3d.field.FIELD_GPU_MIN`
is that number, "so the two move together", as its comment asked), the threads per block of the two CUDA kernels
(`linalg.device.CUDA_THREADS`), and the number of entries above which the near matrix times a dense array runs in
parallel (`em3d.compressed.CSR_PAR_MIN_NNZ`, with the product itself as `near_times`; it stood in the sheets'
operator twice, in the mixed and in the volume operator). No number is changed.
Left: the weight of a BLAS-3 operation (1/16 in `linalg.factor`, 1/10 in the H-LU's cost model), which are two
measurements of two different things on different machines and are not obviously one constant; and the four checks
of an image set, which differ in what they accept.

### 0.122.12: the volume's step rule measured on the sheet models (the measurement 0.122.9 left open)

`run(lte=dict(estimate="extrapolation", scale="run"))` in `Model2D.run`, `run_circuit` and `Model3D.run`; the
defaults ("lte", "state") and every reference value are unchanged. Four cases against runs with thousands of fixed
steps, the table in `linalg/stepctl.py`. **With transport current the loss is 10 to 60 times closer at the same
number of steps** (a strip through 1.25 periods at rtol 1e-3: +0.25 % in 100 steps against +0.93 % in 108; a stack
of 12 tapes: +0.03 to +0.2 % against +1.1 to +3.5 %), because the local-error estimate lets the steps grow where
the state is smooth while the power, n + 1 times as sensitive, is not. **On a field ramp with a hold the two are
level** (2D and 3D), `scale="run"` with fewer rejected steps. Not made the default on four small cases; it is the
first thing to try where an error-driven run's loss does not converge with rtol, and the candidate for the default
once a production case has been run both ways.


### 0.122.24: the adiabatic hot spot on the enthalpy (dup. 36; package 5, the first of the couplings)

Two rules integrated the same equation, the heat of a normal conductor into its own capacity: `Adiabatic` (sheets)
on the enthalpy with the law's exact inverse T(h), `QuenchFronts._hot` (strands) on the temperature by a midpoint
rule in 8 sub-steps. Measured on one cable of the invented coil at a held 9 kA, 4.2 K to 173.97 K in 0.2 s (the
limit from 200 000 sub-steps, the same to 7e-6 K by either rule), error at the end in K:

| step | on T, 1 sub-step | on T, 8 | on the enthalpy, 1 | on the enthalpy, 8 |
|---|---|---|---|---|
| 0.5 ms | -2.5 | -0.039 | -0.0048 | -7.6e-5 |
| 2 ms | -20.7 | -0.66 | -0.075 | -1.2e-3 |
| 10 ms | +20.5 | -12.9 | -1.6 | -0.030 |
| 50 ms | (diverges) | -16.5 | -23.7 | -0.68 |

The enthalpy rule with ONE sub-step is better than the temperature rule with eight, at a quarter of the work. The
rule on T does not earn a place as an option: it is the same rule on a worse variable. `QuenchFronts` now uses the
enthalpy with the 8 sub-steps it had (the copper's heat still rises steeply with T, and the sub-steps are for
that). Kept: the sub-steps. Not joined: `Adiabatic` marches every sheet element with the field model's own steps
and has no sub-steps; the two share the variable now, not the code, since one is per cable and one per element.

### 0.122.25: one coupling of a network: the sheets' was not first order under BDF2 but wrong (dup. 34)

The plan read: "`Network.solve_with` (strands, BDF2), `NetworkRows` (sheets, backward Euler): join; a sheet run with
a network becomes second order in it". Reading the sheets' run loops for it showed that the network was not
merely first order. The sheet models write a BDF2 step as an Euler step of length h / a0 from y* = c1 y_n +
c2 y_(n-1) (`bdf2_as_euler`), for the currents, the yoke's potential and the circuit currents; the network was
handed the step h / a0 with z_n in place of z*. Its capacitors and inductors then formed (z - z_n) a0 / h: a rate
3/2 too large at equal steps, at any step size.

Measured, a capacitor discharged into a lossless ring through `Model2D.run_circuit` (half period and peak current
over the exact values):

| steps per period | Euler | BDF2 until 0.122.24 | BDF2, 0.122.25 |
|---|---|---|---|
| 50 | 1.0053, 0.908 | 1.2280, 1.169 | 1.0049, 0.979 |
| 100 | 1.0013, 0.952 | 1.2255, 1.198 | 1.0013, 0.995 |
| 200 | 1.0003, 0.976 | 1.2249, 1.212 | 1.0003, 0.9988 |
| 400 | 1.0001, 0.988 | 1.2248, 1.219 | 1.0001, 0.9997 |

and a 3D strip charged through a network inductor, current after one time constant against Euler at 640 steps:
-15.9, -16.2, -16.3 % at 20, 40, 80 steps before; -7.7e-4, +4e-5, +2.4e-4 after (the reference's own error is 3e-4).

The fix is the join in its smallest form: the models hand `rows` the combination z* they hand every other
quantity, and `NetworkRows` needs no scheme of its own. One trap on the way, kept in the code: a z of all zeros
means "the network's start", where the elements have initial values that z does not hold; combining it as a
history put 4/3 of the first step's voltage on the capacitor (peak 1.5 times too high), so the step after the
start is an Euler step. Why no test saw it: the one test with a capacitor on a sheet model ran `scheme="euler"`,
and the tests of second order with a network used rows without rates (`Diagonal`).

Not joined, and why: the strands' `Network.solve_with` solves the network WITH the windings' rows in one dense
system and commits the network's own two-level history (`state["vc"]`, `state["il"]`); the sheets carry the
network's unknowns inside their Newton. Two ways to hold the same history, each fitted to its model's solve; what
had to be one is the scheme, and it is now.

### 0.122.26: the coupling of field and heat, one loop (dup. 32)

`Model2D._coupled`, `Model3D._coupled` and `StrandQuench.step` each wrote the same alternation: field step at the
predicted temperatures, its losses into the heat step, again until the temperatures agree. It is
`linalg.fixedpoint.alternate(guess, step, agree, max_iter)` now, with each model's pass as the function `step`.
Bit-identical on 4077 coupled steps of the 35 quench tests (a hash of every returned array, before against after).

Kept as each model's own, with the reason:

- **The tolerance and what happens without agreement.** Sheets: 0.05 K absolute, at most 4 passes, the step is
  accepted (and counted, in both models since this release; 2D did not count) because the step control limits
  the temperature's move per step (`dT_max`) and rejects the step if it moved more than twice that. Strands: 1e-5
  relative on the cables' temperatures, at most 25 passes, an error: at the onset of a quench of a magnet a
  temperature that is not converged decides whether the next turn quenches.
- **The pass itself.** Sheets form element powers and give them to `thermal.try_step` (trapezoid of the two ends
  under BDF2); strands give the heat model a source FUNCTION of each node's temperature with its slope, since the
  Joule heat rises from nothing to all within a kelvin.

Not joined: `QuenchAlong.step`. Its loop tests the FIELDS for agreement before the heat step and then ends without
one (the lines were already stepped with these fields), and it replays the lines' steps on the second pass
(`Lines.replay`). That is a different iteration with a different exit, not this loop with options.

### 0.122.28: the heat step that fails at the onset of a quench (dup. 33): measured, each rule kept

Three rules for a heat step that does not converge or moves too far: `StrandQuench._heat` (N16: sub-steps with the
Joule heat of each sub-step's START, each limited to 0.5 K + 5 %), `HeatModel.run` (halves its own time step),
`Lines.run` (its error control). The plan said "join: one of them, measured on the same case".

Measured: the candidate for the strands is the heat model's own rule inside the field step, implicit sub-steps
halved until Newton converges and the move is within the same limit (B), against the rule in the code (A). Heater
quench of the test coil at 9 kA, 50 ms (`test_quench_heaters`), hottest cable at the end against the two finest
runs (A at 320 field steps: 39.61 K; B at 320: 39.73 K; the truth is between, so differences below 0.1 K say nothing):

| field steps | A: T_max - 39.61 | sub-steps | time | B: T_max - 39.61 | sub-steps, rejected | time |
|---|---|---|---|---|---|---|
| 20 | -0.60 K | 365 | 7.3 s | -0.03 K | 448, 130 | 44.1 s |
| 40 | -0.14 K | 291 | 8.3 s | -0.03 K | 374, 110 | 38.3 s |
| 80 | -0.17 K | 237 | 10.8 s | +0.16 K | 351, 111 | 44.5 s |
| 320 | (reference) | 114 | 21.9 s | +0.12 K | 158, 47 | 33.2 s |

B is better at 20 field steps and costs five to six times as much at every count, because each implicit sub-step
is a Newton iteration with the source's slope by differences (five evaluations of the Joule heat per iterate) and
a third of them are rejected. A with twice the field steps is as good as B and four times cheaper. A stays, B is
not added as an option: it does not earn the place (D67's rule: an option has to win somewhere).

Not joined, and why: the three rules belong to three loops. `HeatModel.run` and `Lines.run` own their time step
and shorten IT; `StrandQuench._heat` is handed a step by the field model and may only divide the heat's part of
it. The one thing they could share, a step that halves on failure, is three lines in each.

Until this release no test said that rule A is taken at all; `test_quench_heaters` now asserts it.


### 0.122.45: the leftovers that needed code before they could be measured

**One stall rule that warns (dup. 27).** `linalg.stall.Stall(below, rate, patience, after)`: an iteration has
stalled when, `patience` times in a row, its measure is at most `below` and has not fallen under `rate` times its
value one iteration before (or no step length was found), not counting the first `after` iterations. The strands
use it with (10 times the tolerance, 0.5, once, after 4), the striated sheet with (1e-6, 0.7, twice, from the
start): the steps accepted are the ones accepted before. New: the first stall of a model warns
(`StalledWarning`); the strands counted in silence. `Model2D` and `Model3D` get no such rule: they stop on the
size of the update and can always redo a step shorter, which the two models above cannot use (a kink of the
magnetisation law, a rounding floor of the cells' own solves).

**Kc(B) in the Newton matrix in 3D (dup. 6), as an option.** `Model3D.kc_jacobian = True` adds
dF/dKc . dKc/dB . dB/dx to the matrix as a product (`_kc_term`): dB/dx is the field evaluation, dKc/dB a central
difference of the fits in the three components of B (0.1 mT), dE/dKc a central difference of the law (so a law
with a parallel conductance is covered). The term is in the operator of the Krylov solve and not in its
preconditioner; a dense model solves by GMRES with the LU of the matrix without it. Three tapes 0.1 mm apart in
50 mT at 65 Hz, 40 steps: without the term 7 steps find no step length and are redone with Kc held (232 Newton
iterations, 212 field evaluations); with it none (181 iterations, 1243 evaluations; compressed 192 against 237).
The 2D model has had the term from the start, assembled (its field matrix exists). Off by default in 3D: every
Krylov iteration costs a field evaluation, about what a product with the operator costs, so it pays only where
steps are redone; stacks of 16 and 32 tapes are running both ways.

**One compiled ACA (dup. 14).** `linalg.aca.aca_into(entry, args, ...)`: numba compiles a loop that takes its
kernel as an argument once per kernel, with the kernel inlined (the time of the loop written out, to the digit).
The three loops (point kernel, 2D kernels, boundary elements) differed only in their guard against dead rows,
which is now an argument: `STOP` (a dead row ends the block as not compressible; the point kernel), `PROBE` (the
next pivot row is looked for on eight columns of the residual; the 2D kernels and the Python ACA), `CHECK` (the
worst of all unused rows, and 16 unused rows checked in full when the stopping test is met; the boundary
elements, for the double layer of a body with flat faces). Each operator keeps its guard. The stored factors of
55 arrays of the three operators, 3.6 million numbers, are bit for bit the old ones. What it costs: numba does
not cache a loop that takes a function (the key holds the function object, new in every process), so each
kernel's loop is compiled in every process that uses it: 3.3 s (point), 1.8 s (2D), 4.8 s (boundary elements) on
the M5. Not taken: one module per kernel generated from a template, which would cache, because two kernels whose
arguments have the same types would then share a cache entry.

**One block partition (dup. 15).** `linalg.hmat.partition` replaces two compiled and two Python traversals, in 2D
and 3D, one tree against itself or two trees, with images. What they differed in is an argument: a pair of two
inner nodes becomes the four pairs of their children (`SPLIT_BOTH`, the sheet operators) or the larger column node
is split first (`SPLIT_LARGER`, the boundary elements, whose trees differ). The same pairs in the same order,
also on regular grids, where a diameter equals eta times a distance and the last bit decides (tested). For an
operator of one tree against itself the order is not a choice: `SPLIT_LARGER` gives a partition that is not
mirrored, and the symmetric storage is lost.

**Switches for the measurement, not for use:** `REBCO_AI_ACA_GUARD` (stop, probe, check) and
`REBCO_AI_PARTITION_SPLIT` (both, larger; two-tree operators only) set one guard or split order for every operator
built while they are set. Whether one guard serves all (`CHECK` costs 16 rows per block and can only raise a
rank) and which split order the iron should have is read from the pancake, the block coil and the yoke on the
cluster. `docs/dev/profile_3d/set_rules.py` is the wrapper all these measurements run through: it sets a rule of
a model from outside a profile driver and prints the solvers' counters and the operators' sizes at the end.

**The volume's step rule on a production case (the measurement 0.122.12 left open).** The first ramp of the 14 T
block coil to 27 485 A and 600 s of flat top (`docs/dev/profile_2d/step_rule.py`, 3 lines per turn, 4560 unknowns,
nonlinear yoke, Kc(B), BDF2), against fixed steps of 0.5 s (3868 steps). Error of the loss (trapezoid book) at the
end of the ramp and after the flat top, of b3 after the flat top (units), steps (rejected), wall time on 4 cores:

| run | loss, end of ramp | loss, after the flat top | b3 | steps | wall |
|---|---|---|---|---|---|
| fixed 10 s | -2.4e-4 | +2.4e-3 | -4e-4 | 194 | 612 s |
| fixed 2 s | -5e-6 | +1.3e-4 | -5e-5 | 967 | 865 s |
| sheets' rule ("lte", "state"), rtol 1e-3 | -3.2e-5 | -2.5e-4 | +1.8e-3 | 409 (74) | 900 s |
| sheets' rule, rtol 1e-4 | -1.0e-5 | -1.5e-4 | +1.1e-3 | 478 (82) | 689 s |
| volume's rule ("extrapolation", "run"), rtol 1e-3 | -3.0e-4 | -1.2e-3 | +8.2e-3 | 147 (12) | 348 s |
| volume's rule, rtol 1e-4 | -1.1e-5 | -1.8e-4 | +1.4e-3 | 426 (47) | 671 s |

The four error-driven runs lie on one curve of error against steps: the "10 to 60 times closer loss" of the small
cases with transport current is not there at this size. What differs: the volume's rule does what its tolerance
says (1.2e-3 at 1e-3, 1.8e-4 at 1e-4) and rejects one step in nine; the sheets' rule barely answers to the
tolerance (2.5e-4 and 1.5e-4) and rejects one in six. Both reach in about 430 steps what fixed steps reach in
about 900. **The default stays** ("lte", "state"): no result of a run with the default tolerance gets better by
the change, and the same accuracy is available from either. The volume's rule is the one to take where the cost
should follow the tolerance; `rtol=1e-3` with it is a run of a third of the steps and five times the error.


### 0.122.46: the run loop, the 2D Newton loop, the cell as a row, the near matrix; two rules measured and left

**The run loop, once (dup. 1).** `linalg.runloop`: `Stops` (the times a run lands on and the landing rule),
`History` (the last step and whether a second-order step may be taken) and `RunLoop`, which a model hands four
functions: propose a step, attempt it, undo an attempt, commit an accepted one. `Model2D.run`, `run_circuit`,
`Model3D.run` and `HeatModel.run` are on it. Checked by recording, in every run of a time loop that the unit suite
makes (635 runs in 314 tests), the step counts and a hash of every array of the run's trace, with the old loops
and with the new: all 635 are identical to the last bit (two compressed 3D runs differ between two passes of the
whole suite with EITHER code and are identical in a pass of their own).

What became one rule, with what it was before:

| | before | now |
|---|---|---|
| landing on a stop | the same three lines in three loops | `Stops.land`, rule "even"; the heat model keeps "clip" (no breakpoints; its sequence is in every quench reference value) |
| a failed step | `Model2D.run`, heat: redone at half while it was longer than dt_min. `run_circuit`, `Model3D.run`: raised already when the HALF would be shorter | redone at half while it was longer than dt_min, everywhere: every step a run is allowed to take is tried |
| at the smallest step | all field runs raise (0.122.9), `Model2D.run` with the last good state | all three with the state (`runloop.Collapsed`, a `RuntimeError`); the heat model accepts and counts (0.122.28) |
| start value and BDF2 | `min(h / dt_prev, 2)` and `h <= 2 dt_prev` written out in each loop | `History.factor`, `History.bdf2` |

What stays with the model, and is not three copies of one thing: the PROPOSAL (the cap on the change of current
on a ramp and the geometric growth on a plateau in `Model2D.run`; growth from a restart step in the other two; the
largest nodal move in the heat model).

**Whether the extrapolated start value is dropped at a corner (left open in section 7): it need not be decided.**
`Model2D.run` and `Model3D.run` keep it, `run_circuit` forgets it at its hard stops (an event may have opened a
switch). Measured with the history forgotten at every corner in the first two (a stack of 8 tapes through two
periods of a triangular current, with the current cap and with error-driven steps; a strip in a field cycle, both
ways): steps, rejections, Newton iterations and loss are identical to every digit, 384 / 0 / 1695 and 506 / 168 /
2947 in 2D, 196 / 0 / 975 and 354 / 54 / 1756 in 3D. The start rule (`_start`) tries the fractions 1,
1/2, 1/4 and 0 of the extrapolation and takes the one with the smallest residual; behind a corner that is 0.
So the rule that exists already decides, step by step, and a second one would only save its trials.

**One Newton loop in `Model2D` (dup. 4).** `_newton` is the loop of `step` and of `step_net`: field equations
and group voltages, and with a network its rows as a border. The same iterates as before in both uses (the 2D
runs among the 635 above). What differs between the two uses is an argument with its reason in the docstring:
the line search stays out while the circuit's constraints are open; passes over Kc where it is not in the
Jacobian (`step_net(kappa_iters=)`, one by default as before); the scale of the convergence test.
In 3D `step` and `step_net` remain two loops (REORGANISATION, row E).

**A cell is a row of one filament (dup. 20).** `striated._cell_one` is gone; `_cells` calls `_row_one` with one
filament, the periodic kernel and the cell's own term `cvec` (the potential of the filament's mean current, zero
for a row). 20 000 cells through five steps: outputs, sensitivities and profiles agree to 1e-12 of their largest
value; 0.1 % more iterations, because the row's measure of the size of its terms is sqrt(sum q^2 + (dBn a / dt)^2)
where the cell took sqrt(sum q^2) + |dBn a / dt|, up to sqrt(2) larger; the same time within the scatter of
three runs each (0.11 to 0.16 s). At most 300 iterations for both (200 for a cell before; no test comes near).

**One shifted near matrix (dup. 21), and where its cut-off sits decided by measurement.** `shifted_near`: of the
pairs within `factor` sizes the exact value less what a point kernel gives at the cut-off. The sheets and the
mixed operator put the cut-off at each pair's own reach, the volume at the reach of the mesh's largest element.
Each keeps its rule:
- the volume with the cut-off per pair: at its reach of a quarter of a size the shift comes off the self terms
  almost alone and the matrix is indefinite (smallest over largest eigenvalue -8.6e-2 against +2.1e-3 on a ball
  of 757 tetrahedra, -8.2e-2 against +6.9e-4 on one of 3581); a field ramp takes 5289 GMRES iterations against
  1961, and 5937 with 7 failures against 1975. At a reach of half a size both are definite and the mesh's rule
  still wins (1065 against 1314; 1274 against 1522). On TEAM 7 at 50 and 200 Hz: 56 against 57.
- the sheets with the mesh's cut-off: no difference on a uniform strip (948 iterations either way), 4 % more on
  one graded 1 : 1.3 (1001 against 964).

**The counted budget for the dense 3D solve (dup. 8): measured, not taken.** The dense 2D model keeps an inverse
until it has cost a budget of iterations; the dense 3D model replaces its LU after a solve of more than 10. With
2D's rule in 3D (an LU counted as n^3 2/3 multiply-adds at the BLAS-3 weight against 2 n^2 per iteration, worth
n / 48 iterations), a strip through a field cycle in 78 steps: at 1501 unknowns 77 factorisations and 2983
iterations against 74 and 2555 (7.0 s, 6.3 s); at 2997 unknowns 69 and 4498 against 92 and 3078 (38.5 s,
40.2 s). The same cost, split differently, so the rule stays and the option was not added. With the other
measurement (the ratio rule in the dense 2D model: 77 % more inverses, section 10 above) the two dense rules are
settled as two.

**The volume's last resort (dup. 9).** After a failed solve GMRES goes on once from its iterate, with a new
factorisation where the kept one is of another step (`on_fail="continue"`, every other model's rule since
0.122.5). With failures forced by a basis of 10 vectors on a field ramp: 33 failures against 99, 4 rejected steps
against 14, the 173 steps of the run that never fails against 184. What is NOT done is to redo the step shorter:
(c L + R) with c = a0 / h is more and more L as the step shrinks, and the near field is then a weaker
preconditioner: 3, 5, 12, 31, 63, 83, 87 iterations at h = 1e-1 to 1e-7 s on a ball of 3238 unknowns.

**Why the striated sheet's preconditioner with `rows=` loses definiteness (R7, unexplained since 0.119.1).** The
matrix that is factorised is `Mn / dt + T - U / dt + R`: near inductance, the rows' tangent, the 2D potential `U`
of the uniform strips that the macro model gives up, the crossing resistance. The Jacobian's own block on the
macro unknowns is `(M - U)(1 + P dMc/dKm) / dt + T + R`: the preconditioner has it less ONE term,
`(M - U) P dMc/dKm / dt`, the 3D flux of the moments with which the rows answer the macro currents, left out
because it is dense. Where the rows are inductive, `T - U / dt` is negative: a row's filaments screen each
other's field, so its exact 2D inductance is below that of the uniform strips (five filaments of 0.39 mm, per
metre in units of mu0 / 2 pi: -1.16 to -0.16 with grooves of 0.026 of the filament, -0.69 to -0.06 at 0.128). For
a tape by itself that gain is real. Between tapes it is answered by the term left out: on a mode with opposite
currents in neighbouring tapes `M` is small, the gain is as large as ever, and the moments' flux restores what the
gain took. The preconditioner keeps the gain and not its answer.

| a plateau step after a ramp | block as factorised, lowest | on that mode: M / dt | T - U / dt | term left out | Jacobian's block |
|---|---|---|---|---|---|
| four stacked endless tapes, 128 unknowns | -7.4e-11 | +1.2e-10 | -2.0e-10 | +1.3e-10 | +5.9e-11 |
| six helical layers, 2339 unknowns | -3.3e-11 (24 negative) | +1.1e-10 | -1.3e-10 | +1.2e-10 | +9.3e-11 |
| one endless tape | +5.7e-10 | +8.2e-10 | -2.5e-10 | 0 | the block itself |

Checked on the dense matrices and excluded: the truncation of the near field (the whole inductance in its place
still leaves -4.5e-11), the symmetric part (the asymmetry is 2e-4), a sign or a transpose (with the term put back
the block is the Jacobian's to 2.5e-6). The share of 0.119.1 works because a fifth of `U` is large on every mode
(about 7 mu0 / 2 pi on a net current, against the 1 that is missing): it repairs the sign and distorts the rest
a little, which is why less share is not better.

Tried on the cause, GMRES per Newton system on a plateau (six and ten helical layers; single cells need 22.1 and
27.4): the search of 0.119.1, the default, 54.9 and 51.3; the matrix as it is by LU 83.1; fixed shares 0.6 to 0,
56.7 to 61.2; the term left out on the near pattern 71.8 and 63.7 (it is dense all the same, and the sum is still
indefinite); the gain removed station by station where the matrix is not definite (`pc_potential="clip"`) 48.4
and 43.8. "clip" is 12 to 15 % better on plateaus, but on the ten layers the first step of the run took 19 Newton
iterations against 3 (its tangent start is worse at the same residual tolerance), so the search stays the default
and "clip" an option. Reversing the negative part was 10 % better still on one case; no reason was found for it
and it was not kept. With `rows=` GMRES still needs about twice the iterations of single cells: what would close
that is the term left out together with the coupling to the cells' field (0.119.1 on a dense Jacobian), and no
sparse form of it was found. Two runs of a generic cable of 21 layers are on the cluster (`rowspd_search`,
`rowspd_clip`).


### 0.122.47: one Newton loop in the 3D model and in the strand model (dup. 4, 26)

**`Model3D._newton`** is the loop of `step` and of `step_net`. The network is a border object (`_NetBorder`): it
holds the circuits' currents, the network's unknowns and rows, gives the residual with its currents in it, solves
the bordered system (one more linear solve per free circuit) and takes its share of an update. The loop asks
`bordered` in two places: which solve, and what follows it. With a border the capped update is taken as it is
and the iteration ends when the full update is small in the sheet currents, the free currents, z and the
potentials; without one the test for a residual at rounding, the full step first and the line search follow, as
before.

**`StrandDynamics._newton`** is the loop of `_solve` and of `_solve_net`, with three borders: a transport factor
that is given, the one current of a series circuit (`_Scalar`), the currents of a network's windings
(`_Windings`). A border gives the sources for its currents, adds its rows to the measure of the residual and
eliminates its unknowns. The diodes' trials stay around the loop in `_solve_net`.

Checked the same way as the run loop: every 3D and circuit run of the unit suite by the hash of its trace (406
runs compared, all identical but the two compressed runs that depend on the order of the suite, see 0.122.46),
and every Newton solve of the strand model in the unit tests by a running hash of the states it returns (37 tests
with such solves: identical). New tests: a network whose only row prescribes the current gives the step without
a network, in 2D and in 3D, to rounding (2e-16 and 4e-16 of the largest entry).

**What the borders do not share with the plain step** is now a short list of flags instead of a second loop, and
each is a measurement that has not been made: in 3D no line search, no rounding test, no Kc inside the iteration
and no primal-dual path with a network; in the strand model no line search with a current as an unknown. In
`Model2D` the search comes back once the circuit's constraints are closed; that rule is not carried to 3D
unmeasured.

**Found on the way, and explained: one large step of a terminal current in 3D starts from a poor state.** The
test above takes a strip from rest to 30 % of its critical current in one step: the plain step needs 28 Newton
iterations, the bordered one 3 (in 2D 12 and 22). The plain step's start puts the new terminal current on the
old state, and the terminal's basis function carries it in ONE row of elements: 2.4 Kc there (40 of 320
elements above Kc) where the uniform current would be 0.3 Kc, and from x Kc the primal iteration needs n ln(x)
iterations. The bordered iteration starts from the old currents and its first solve distributes the new one
inductively. It is the first step of a run from rest, or a step with a jump of the current, that pays: a ramp to
80 % in 40 steps takes 91 iterations in all, 2.3 a step. Not changed. A start value from one linearised solve
with the terminal's column (what the bordered loop does) would remove it at the price of a linear solve where
there is no extrapolated guess.

**Two more loops on the run loop, and one landing rule less.** `VolumeModel.run` and `StrandDynamics.run_adaptive`
landed by a third rule: a step that ends within 1e-3 of itself of a stop takes the rest, otherwise the remainder
is left for the next step. Measured against the sheets' rule (half the rest where less than two steps are left):

| the volume: a ball in a field ramp, against its exact modal solution | steps, third rule | steps, even rule | largest error, third / even |
|---|---|---|---|
| no record times, BDF2 at rtol 1e-3 / 1e-4, BDF3 at 1e-4 | 61 / 173 / 83 | 61 / 173 / 83 | 4.3e-4, 7.9e-5, 3.4e-5 / 3.9e-4, 6.7e-5, 3.0e-5 |
| 40 record times | 113 / 252 / 170 | 103 / 236 / 139 | 3.3e-4, 7.3e-5, 1.5e-5 / 3.8e-4, 7.3e-5, 2.0e-5 |
| 200 record times | 263 / 415 / 572 | 245 / 367 / 438 | 9.3e-5, 2.4e-5, 2.4e-6 / 1.1e-4, 3.3e-5, 2.4e-6 |

A sliver of a step before a record time is followed by steps that may only double (1.5 times with BDF3), so the
third rule pays for every record. The strands (a cable in a field that rises and stays, one and four breaks, rtol
1e-3 to 1e-5): 85 / 172 / 350 and 95 / 183 / 364 states with either rule, the error at the end of the rise the same
to 10 % (1.9e-2, 3.5e-3, 6.8e-4). Both are on `RunLoop` with the even rule now. The volume never fails a step
(its problem is linear); what it does after a linear solve that fails is in `_solve_real` (0.122.46).

**The first of the border's flags measured: the start value (`Model3D.net_start`), an option.** A step without a
network starts on the line from the last state to the extrapolated one where the field residual is smallest
(`_start`); a step with a network started at the extrapolated state, whatever its residual. With the same search
for the bordered step, of the sheet currents and the free currents alike (`_NetBorder.start`), a strip driven by
a voltage source through a resistor, 100 steps: to 0.9 of its critical current 175 Newton iterations against 198,
to 1.2 (flux flow) 141 against 160, with error-driven steps 146 against 180, compressed 412 against 498 and
14 732 GMRES iterations against 19 023; the same current and loss. On a pancake of 6 turns with heat, charged
through a network, 331 against 324: there the iterations are those of the coupling passes. Off by default until
the pair of runs at production size is read (the no-insulation double pancake charged through a network, 40 turns,
`reorg3_pknet_base` and `reorg3_pknet_start` on the cluster).


### 0.122.47: the rules measured at production size (36 of 46 cluster runs read; the pancake runs are not finished)

Every run was made twice or more with ONE rule switched from outside (`docs/dev/profile_3d/set_rules.py`), on
CERN's batch nodes. Wall times of identical runs differ by up to a factor of two between nodes (the racetrack
quench with a switch that changes no count: 2594 s against 4638 s), so a rule is judged by its counters.

| Rule | Case | With the rule's default | With the other | Decision |
|---|---|---|---|---|
| replace lazily or at once, `Model2D` near field | 14 T block coil, 15 200 unknowns | lazy: 9700 GMRES, 20 factorisations | at once: 11 726, 21 | lazy stays |
| the gate on the counted cost, `Model2D` | the same | off | on: the same counts and results | stays off |
| the same two, `Model2D` with the hierarchical preconditioner | 45 600 unknowns | a factorisation at every Newton solve (291) | the same, whatever the rule | no rule applies: the factorisation is as cheap as an iteration |
| lazily or at once, `Model3D` | racetrack quench, 24 967 unknowns | at once: 63 factorisations, 22 968 GMRES | lazy: 73, 22 738 | equal here; the pancake decides |
| the gate, `Model3D` | the same | on: 63, 22 968 | off: 190, 16 271 | open: 127 factorisations more for 6697 iterations fewer is a gain only where a factorisation costs less than 53 iterations |
| the cut of a Newton update against Kc, 3D | the same | carried: 2351 Newton | share: 2372, and 2 GMRES failures | open until the pancake with a defect |
| judge a new factorisation, heat model | the same | judged: 189 factorisations, 10 250 GMRES | not judged: the same counts | no case shows a difference yet |
| lazily or at once, striated sheet | a cable through a cycle | one factorisation in the run | the same | nothing to decide on this case |
| Kc(B) in the Newton matrix, 3D (`kc_jacobian`) | stacks of 16 and 32 tapes | off: 319 and 304 Newton, 100 s and 182 s | on: 276 and 273, 266 s and 762 s; the loss equal to 2e-5; no step redone either way | stays off: an option for runs that report `kc_fallbacks` |
| the step rule, 3D | stack of 16 tapes, against 600 fixed steps | the sheets' rule: +0.69 % of the loss in 222 steps, +0.14 % in 527 | the volume's: +0.44 % in 201, +0.03 % in 657; fixed steps: +1.36 % with 60, +0.21 % with 150 | default stays, as in 2D (0.122.45) |
| the guard against dead rows in the ACA | block coil in 2D; a yoke | 2D "probe": 9700 GMRES; yoke "check": 743 exact far blocks, 401 MB | 2D "check": the loss moves by 1.5e-8, 9702 GMRES, set-up 10 % longer; yoke "probe": 618 exact blocks, 397 MB | each operator keeps its guard (the yoke's own test needs "check"); the point kernel waits for the pancake |
| the split order of the block partition, yoke | the same yoke | the larger node first: 6369 blocks, 401 MB, peak 1.38 GB | both nodes: 8833 blocks, 411 MB, 1.52 GB | larger first stays |

The racetrack's five runs give the same voltage, hot-spot temperature and front positions (3.3251 V and 261.49 K
at 4.276 s), so their differences are cost only. The block coil rerun with the code of 0.122.45 (one ACA, one
partition) reproduced the run with the three old ACAs to every digit.

**A fault in `run_circuit`'s books, found by the coil work: the trapezoid went across a jump of the network.** The
books of the network's elements (`Enet`) are trapezoids over the powers at the ends of a step. After an
`events=` time the powers are taken again with the network as the event left it; after a plain breakpoint they
were not. But an element may switch at a breakpoint by itself (`circuits.Switch(t_open=)`), and a prescribed
terminal current may jump there: the book of the next step then started from the power BEFORE the jump. A supply
behind a switch with a dump across a magnet of two ladder coils: the lead's book counted 0.125 mJ for a branch
that carried 1e-13 A, and the dump's missed half a step of its new power. Now the step after a breakpoint that is
not an event books the network by the end-point rule, as the supply's work has always been booked there
("after a corner the voltage has jumped").

It had been seen and misread (0.15.0: "the book of the first step after the jump starts from the power before
it, which hides part of the book's excess on a decay"): two tests compared the trapezoid books of an
implicit-EULER run with the field energy that had gone and found 3 % and 4e-4, by cancellation, since Euler's
trapezoid book is high by half a step over the time constant. With the fault removed that book is 9.6 % and
0.9 % high on those two cases, which is the documented reason to quote `Q` with "euler" and `Qtr`, `Enet` with
"bdf2"; and with "bdf2" the books close: 3.5e-3 and 3.8e-4 at half the steps on the pancake's discharge, 2.7e-5
and 7e-6 on the switch case. Both tests now check the second-order run. Results move: `Enet` of a run with
breakpoints, by the first step after each.


### 0.122.48: the 3D supply's work across a corner; the pancake runs

**The same fault as `run_circuit`'s (0.122.47), in `Model3D.run`.** The trapezoid book of the supply's work,
`Wsrctr`, went across every corner of the current, where the terminal voltage jumps with the rate; `Model2D.run`
has always booked the step after a corner from its end ("after a corner the voltage has jumped"), and the 3D loop
did not carry that rule. Found by asking the question of 0.122.47 of the other model. A strip with a terminal
ramped to 70 % in 1 s and held: the balance of the second-order books (work of the supply = change of the field
energy + loss) is 5e-4 of the loss up to the corner, and jumped to 2.8e-2 in the one step after it (1.6e-2 of the
loss at the end of the hold; 8e-3 at half the steps: first order, half the restart step times the jump). With the
step after a corner booked from its end: 4.5e-4 after the corner, 5.0e-4 at the end, 2.8e-4 at half the steps.
The network's work `Wnettr` takes the same rule, and a run that goes on from a state with current no longer
starts either book from zero power.

**And the heat a network gives the conductor in 2D.** 0.122.47 took the network's loss book from the step's end
after a breakpoint; the heat source of the coupled thermal model (`_coupled`, the mean of the powers at the two
ends of a second-order step) still went across. A turn held at its current and cut off at a breakpoint: the
thermal book 0.10903 J against 0.11151 J in the loss book, half a step apart. `_net_jump` now holds for both.

**The rules left open in 0.122.47, decided on the pancake.** The FiQuS no-insulation double pancake with a defect
(30 x 8 elements a turn, 40 turns, heat; 232 steps to 100 s), five runs with one rule switched; three had not
finished after seven hours on slow nodes and are compared at 84.36 s, the others at the end too.

| Run | Newton | GMRES | factorisations | at 84.36 s: field at the centre |
|---|---|---|---|---|
| as it is (at once, gate, carried cut, heat judged) | 429 (508 at the end) | 7188 (9574) | 5 (7) | -22.9134 mT |
| lazily | 430 | 6266 | 5 | -22.9156 mT |
| without the gate | 431 | 4356 | 50 | -22.9155 mT |
| the cut by the share | 555 (635) | 7078 (9373) | (5) | -22.9155 mT (one step redone) |
| heat model: a new factorisation not judged | 429 | 6765 | 5 | -22.9133 mT |

- **The scatter first.** The last run changes a rule of the HEAT model and the field model's GMRES count moves by
  6 % (6765 against 7188) at identical Newton counts: that is what a difference at the level of the tolerances
  does to a count, and smaller differences decide nothing.
- **The gate stays (3D).** Without it: 50 factorisations against 5 for 39 % fewer iterations here, 190 against 63
  for 29 % fewer on the racetrack: 63 and 53 iterations saved per extra factorisation. What a factorisation
  costs was then measured on the racetrack model at the size of the run (24 967 unknowns, on the M5): 3.1e10
  counted multiply-adds against 1.6e8 for an iteration, 190 iterations, and 6.1 s against 22.6 ms, 271
  iterations (at 12 487 unknowns 187 and 247). So running without the gate spends four to five times what it
  saves, and the counted cost the gate works with is within 30 % of the clock. The run times of the batch
  nodes said the opposite (3705 s against 4638 s), which is the node, not the rule.
- **At once or lazily (3D): each model keeps its own.** Lazily: the same factorisations and 13 % fewer
  iterations here (twice the scatter), 73 factorisations against 63 for 1 % fewer on the racetrack (at 190
  iterations a factorisation, 5 % more work). Not the same sign on two cases; `Model2D` stays lazy by its own
  measurement (0.122.47), `Model3D` stays at once.
- **The cut of a Newton update (3D): the model's own.** By the share: 25 % more Newton iterations here and a step
  redone, 1 % more and two failed linear solves on the racetrack. `Model2D` keeps the share: the two were equal
  on all its quench tests (0.122.10), and no 2D quench of production size has been run both ways.
- **The heat model's judging stays**: identical counts on the racetrack, and here within the scatter.
- Still running, and so still open: the ramp at 60 elements a turn (120 022 unknowns) with the other guard
  against dead rows in the point kernel's ACA and with the lazy rule, and the pancake charged through a network
  with the start-value search (`net_start`).


### 0.122.49: the first step of a continued run; the rows' preconditioner without CHOLMOD; the pancake runs at their end

**The third place where a trapezoid started from a power nobody knew.** `run_circuit(state=)` took the powers at
the start from the network's unknowns as handed over. A state without them (the nodes' potentials at zero) is a
network at rest, and the first step's trapezoid lost half a step of every element's energy: a dump across a
magnet of two ladder coils, a hundred steps of discharge, 6.894e-3 J against 6.944e-3 J with the potentials
given (0.72 %), with either scheme. The first step of a continued run is booked from its end now (the flag of
0.122.47 and 0.122.48); the two hand-overs then give the same energy to rounding, and the consistent one moves by
9e-5 (half a step times the change of the power in it). With the corner of the current (2D: always; 3D:
0.122.48) and the breakpoint of a network (0.122.47) the rule is one: **a trapezoid book does not start from a
power that a jump or a hand-over has made unknown.**

**The rows' preconditioner without CHOLMOD.** The search of 0.119.1 needs a Cholesky factorisation to tell whether
its matrix is positive definite; without CHOLMOD it factorises the matrix as it is by LU. Generic cable of ten
helical layers (3899 unknowns, ramped to 1 T and half its critical current), GMRES per Newton system on the plateau: with CHOLMOD the search 41.3 and "clip" 38.7; without it
50.4 and 34.9 ("clip" then clips every station, which needs no test). Twenty-one layers (12 900 unknowns, to 0.05 T and 0.3 of the critical current) on a
batch node without CHOLMOD, a first step of 11 s: the default did not converge in 80 Newton iterations (residual
9e-4), "clip" took 37 iterations in that step and 58.3 GMRES per system on the plateau. Not made the default
without CHOLMOD on one case each; said to the user.

**The pancake runs of 0.122.48 at their end.** The run with the lazy rule has finished: 512 Newton iterations, 8901
GMRES and 7 factorisations against 508, 9574 and 7 as it is, so 7 % fewer iterations at the end where the
comparison at 84 s said 13 %: about the scatter (6 %), as 0.122.48 took it. The runs without the gate and with the
heat model not judging have not finished after seven hours; neither can change a decision (the gate's is made on
the measured cost of a factorisation, the other shows no difference in any count).

**Noted, not changed: the quench heaters of the strand quench models fire one step early in the heat source.**
`heater_power(t)` is the full power AT the firing time, and the heat step takes its source at the step's end, so
the step that ENDS at the firing time is heated at full power for its whole length; `circuits.Switch` has the
opposite convention ("a step that ends at the switching time still has the old state"). The energy book
(`E_heaters`, a trapezoid) counts half that step. One step's worth of heater power, so it matters by the length
of the step before the firing against the heater's time constant. Whether the heater takes the switch's
convention is a change of the reference values of the quench cases, and is left to be decided with them.
(Changed in 0.122.50, below, once it had been measured: no reference value moved.)


### 0.122.50: a quench heater is off at its firing time

Noted in 0.122.49 and measured since. `heater_power(t)` was the full power at t = t_fire, and the heat step of the
strand quench models takes its source at the step's end; the documentation says to put the firing time among the
times stepped to, so the step that ended there was heated at full power for its whole length. ROXIE's pulse
(7e5 W/m^2, 38.5 ms) on five cables, no current, fired at 50 ms, 60 steps after it:

| step that ends at the firing time | enthalpy at the firing time | enthalpy at the end / the pulse's energy | book / the pulse's energy |
|---|---|---|---|
| 20 ms, before | 90 J/m | 1.384 | 1.263 |
| 5 ms, before | 29 J/m | 1.131 | 1.068 |
| 0.5 ms, before | 3.1 J/m | 1.026 | 1.010 |
| any of the three, now | 0 | 1.013 | 1.003 |

`heater_power(t, after=False)` is off at the firing time for a step that ends there (the convention of
`circuits.Switch`: "a step that ends at the switching time still has the old state") and on for the start of the
step from it (`after=True`, which the trapezoid book `E_heaters` takes). Heaters fired at the start of a run are
unchanged, source and book. It is the fourth of this night's faults with one root: a quantity that jumps at a time
the run lands on, taken on the wrong side of the jump.


### 0.122.51: the iron's vector potential in the rows of contacts and electrodes

The sheets' equations are int tau . (dA/dt + E + grad V) = 0 for every test current tau. For the closed ones,
tau = grad T x n, the iron's part of int tau . A is its flux, int T B . n less a line integral of A on the boundary
where T is not zero (0.50), and B is the boundary elements'. Contacts and electrodes add tau = grad psi, which has
no such form, and iron was refused with them "because the scalar-potential formulation does not give the vector
potential". It gives one: that of the magnetisation, M = B / mu0 - H per tetrahedron, which the boundary term used
all along. The psi rows now take int grad psi . A by a 3-point rule on the triangles.

**Two representations in one system.** On a sheet the closed test currents and the gradients are the two parts of
a Helmholtz decomposition, so taking A from the boundary elements in the first and from the magnetisation in the
second is one effective potential, whose normal curl is the boundary elements' B. The magnetisation's error (below)
therefore does not reach the flux that drives screening currents; it is in the gradient part, which is the iron's
share of the voltage along an open conductor, and in the boundary term of terminals and holes as before.

**The magnetisation's potential is the cruder one**, measured on a saturating block (circulation of A round a
3 mm square against the flux of the boundary elements' B through it):

| tetrahedra | 0.4 mm from the block | 2 mm | 6 mm | the flux itself |
|---|---|---|---|---|
| 432 | +12.9 % | +8.9 % | +4.4 % | 1.1043e-8 Wb |
| 3456 | +3.8 % | +2.9 % | +1.5 % | 1.0868e-8 |
| 11 664 | +2.2 % | +1.4 % | +0.7 % | 1.0723e-8 |

M = (mu_r - 1) H multiplies the iron's small, first-order H by mu_r. A potential consistent with the boundary
elements exists and is not built: the reaction field outside the iron as a double layer alone (a magnetic shell,
whose potential is that of the surface current n x grad tau on the boundary triangles), with tau from one more
solve of the double-layer operator per iron state. It would also be cheaper to evaluate (boundary triangles, not
tetrahedra). Proposed to the owner, not decided.

**Near tetrahedra exactly.** A uniformly magnetised tetrahedron is the surface current M x n on its four faces,
A = mu0 / (4 pi) sum (M x n) int dS / |x - y| with the exact triangle potential. Against all taken exactly, under a
block with 1 mm cells:

| distance | dipoles alone | exact within 2 edges | 4 (default) | 6 |
|---|---|---|---|---|
| 0.15 mm | 6.7e-2 | 1.6e-3 | 6.1e-4 | 1.1e-4 |
| 0.5 mm | 1.1e-2 | 1.5e-3 | 5.7e-4 | 1.1e-4 |
| 2 mm | 3.2e-3 | 1.8e-3 | 7.5e-4 | 1.9e-4 |

**Against an independent feed.** An ohmic strip (4 x 40 mm) under a block, ramped to 72 A in 50 ms: through a
terminal (closed current, flux and boundary term) and through two electrodes (grad psi, the new rows). Inductive
voltage at the end of the ramp 40.6 uV in air in both; the iron adds 12.8 uV through the electrodes and 12.9 uV
through the terminal (1.1 %); the work of the iron's field -2.305e-5 J against -2.329e-5 J.


### 0.122.52: an applied field as a current sheet on a boundary

A field without sources inside a closed surface is fixed there by its normal component on the surface. The
Kirchhoff integral of the scalar potential's Dirichlet and Neumann data gives B inside, but the two are not
independent, and the Neumann part is a layer of magnetic charge, which has no vector potential; the sheets'
equations need int K . A. So the normal component alone is taken, and the unknown is a surface current.

**3D.** A stream function T on the triangles of the surface, K = grad T x n, and the Galerkin form of "the
sheet's normal flux density is the prescribed one": M T = phi, phi_i = int T_i B . n dS, with M the sheets' own
inductance matrix. It is the system of a perfectly shielding shell with the sign turned: the shell's currents make
minus the applied field inside, these make the field. M is singular by the constant (no current), and the equation
that is dropped with it is the net flux through the surface, which is zero for a field without sources inside and
is checked. A and B then come from the sheet with the exact triangle potential and the sheets' field evaluation.

| a loop outside a sphere of 50 mm | 0.3 R | 0.7 R | 0.9 R | 0.97 R (prototype) |
|---|---|---|---|---|
| 200 nodes, edges to 18 mm | 4.5e-4 | 3.0e-3 | 3.3e-2 | 1.1e-1 |
| 800 nodes, 9 mm | 2.1e-4 | 2.1e-4 | 1.8e-3 | 2.4e-2 |
| 3200 nodes (prototype) | 1.4e-4 | 1.5e-4 | 2.2e-4 | 2.3e-3 |

The inductance with one point per far triangle (the default of `laplace_dense`) left 5.2e-4 at 0.3 R with 800
nodes; with six points beyond two sizes (the operator of D42) 2.1e-4. The floor of 1.4e-4 is not explained
(the reference loop is a polygon of 400 segments).

**2D.** A_z inside a closed curve is harmonic and fixed by its boundary values; B . n is its derivative along the
curve, so the values follow from B up to a constant. Line currents of constant density per segment, collocation
at the midpoints, a constant, and the condition that the densities carry no net current; the segment's potential
and its gradient in closed form. Second order: B at 0.9 R within 9.8e-4, 1.9e-4, 4.4e-5 with 64, 128, 256
segments (the prototype with the midpoint value as the mean of the corners' and Gauss points for the kernel:
4.7e-3, 1.1e-3, 2.8e-4).

**Inside or outside** is the surface's solid angle (3D, van Oosterom and Strackee) or the angle the segments
subtend (2D), summed in the same loop as the potential: a point outside is refused.


### 0.122.53: the strand model's yoke answers an applied field

`em2d.strands.IronCoupling` eliminates the yoke: its own Newton solve for the potential that the transport current,
the strands' moments and the interstrand currents make at the iron's collocation points. A prescribed field
(`source=`) entered the strands' equations beside it and never reached the yoke. Its potential at those points is
now added to the yoke's source, per time, when the source is a field object; the tangent is unchanged, because the
applied field does not depend on the state. A source that is a function of the time has values at the strands only
and is refused with a yoke.

The convention is the tape models': an applied field is the field of sources outside, without this yoke
(`Model2D._iron_applied`, `Model3D.iron_source`).

| two strands at 30 mm in a yoke (80 to 120 mm), four lines at 50 mm, ramped and held | linear, mu_r 800 | saturating, 6 T |
|---|---|---|
| the yoke's share of the field at the strands | 21 % | 15 % |
| field at the strands against the static magnet of the source wires in that yoke | 5.8e-6 | 8.5e-7 |
| before: the field at the strands lacked | that share | that share |

The reference is independent in its sources (wires as 2 mm sheets of a static `Magnet`, against lines) and shares
the iron's solver. In the ramp the interfilament moment is -(2 tau / mu0) area dB/dt of the total field, to 3e-6.

A boundary field with iron inside (0.122.52's classes) against the sources given directly, the iron answering both:

| | iron's effect on the loss | boundary | loss against direct |
|---|---|---|---|
| 2D strip beside a saturating disc, two lines | +25 % | circle, 64 / 128 / 256 segments | -3.1e-4 / -7.7e-5 / -1.9e-5 |
| 3D strip under a block, a loop | +20 % | sphere, 200 / 800 nodes | +2.5e-4 / +1.5e-4 |


### 0.122.54: the pancake runs of 0.122.48 and 0.122.49, read after those releases

Cluster runs that had not finished when their releases were written. They confirm the decisions and move no default.

**The no-insulation double pancake with a defect (60 022 unknowns), at its end, 232 steps:**

| run | Newton | GMRES | factorisations |
|---|---|---|---|
| as it is | 508 | 9574 | 7 |
| lazy replacement (in 0.122.49) | 512 | 8901 | 7 |
| without the gate | 511 | 5840 | 73 |
| cut of the update by the share | 635 | 9373 | 5 |
| heat model not judging the step | 511 | 9458 | 7 |

Without the gate 66 more factorisations save 3734 iterations, 57 per factorisation, where a
factorisation costs 190 (counted) to 270 (timed) iterations at 25 000 unknowns: the gate stays (0.122.48). The
heat model's own counts with and without its judging are 557 Newton, 61 factorisations, 2755 GMRES against 558,
61, 2758: no difference, as on the racetrack.

**The pancake's ramp at 120 022 unknowns**, as it is: 129 steps, 212 Newton iterations, 3583 GMRES, 2
factorisations, 13 122 s, 42.6 GB. Its four partners (the lazy rule, and the three settings of the guard against
dead rows in the point kernel's ACA) had written no log by 2026-12-30 midday, sixteen hours after they were
submitted; those two questions stay open at that size.

**`Model3D.net_start` at production size was not measured.** The two runs submitted for it were badly posed (a
voltage source of 0.13 V switched onto the coil at t = 0: 0.018 s of model time in three hours, 99 Newton iterations
a step). The option stays off; the measurement needs a ramped source.


### 0.122.54: the iron's vector potential from its boundary data

0.122.51 left the iron with two representations: the flux density of the boundary elements and the vector potential
of the magnetisation, 2 to 13 % apart. The first proposal, the reaction as a double layer alone with a density from
one more boundary solve, was tried and dropped: the equation is one per boundary triangle for one unknown per
boundary node and holds only approximately (circulation against flux at 2 mm: -1.0, -0.37, -0.16 % by least
squares on 432, 3456, 11 664 tetrahedra; +5.7, +0.55, -0.46 % tested with the mass matrix).

**Built instead, exact for the discrete boundary data.** In the air phi = D[phi_G] - S[q], B = -mu0 grad phi.
1. D[phi_G] is a magnetic shell of density phi_G n: the surface current K = grad_s phi_G x n, constant per
   boundary triangle, A = mu0 / (4 pi) sum K_e int dS / R with the exact triangle potential. No solve.
2. -S[q] is the field of the surface charge -q, which is the field of any magnetisation in the iron with
   div M = 0 and M . n = -q on the boundary. M = grad w with w the Crouzeix-Raviart solution (one value per
   face of a tetrahedron) of int grad w . grad v = -int q v: constant per tetrahedron, normal component continuous
   across inner faces, M . n = -q to 1e-9. A sparse SPD system on the faces, factorised once; its potential is the
   tetrahedra's sum of 0.122.51.

| circulation / flux - 1, 3 mm square under a saturating block | 432 tetrahedra | 3456 | 11 664 |
|---|---|---|---|
| 2 mm away, boundary data, all tetrahedra exact | +1.4e-4 | +1.2e-7 | +1.3e-8 |
| 2 mm away, default reach of the exact tetrahedra | +1.4e-4 | +2.4e-4 | +9.9e-5 |
| 2 mm away, magnetisation (0.122.51) | +8.9 % | +2.9 % | +1.4 % |
| 0.4 mm away, against the boundary field with every triangle split in 16 | +1.2e-6 | -5.8e-8 | -5.0e-8 |
| 0.4 mm away, against `field_at` | +1.7 % | -2.7e-6 | +6.2e-4 |
| 0.4 mm away, magnetisation | +13.4 % | +4.15 % | +1.8 % |

What is left against `field_at` a fifth of an element from the surface is `field_at`'s own 7-point rule for the
double layer.

| | magnetisation | boundary data |
|---|---|---|
| ring round a sphere against the series, 4 / 6 / 8 shells | -3.39 / -0.93 / -0.16 % | -2.66 / -0.59 / +0.05 % |
| strip, terminal against electrodes, strip mesh x1 / x2 / x4 | -1.05 / -1.29 / -1.34 % | +0.30 / +0.064 / +0.018 % |
| cost per call, 2000 points, 432 / 3456 / 11 664 tetrahedra | 37 / 93 / 63 ms | 51 / 120 / 107 ms |

Several bodies, permanent magnets, the H-matrix boundary elements, mirrors and sectors with the same triangles on
both cut faces are handled (part against whole to 1e-9); a sector with different triangles on its cut faces keeps
the magnetisation's potential.


### 0.122.54: paths of a winding, and the boundary field in the axisymmetric metric

**Paths** (`coils/paths.py`). A path gives stations along the middle of the tape with a tangent and the direction
of the width. `Spline` carries the width without twist (parallel transport by double reflection on at least 1024
steps, so that it does not depend on the mesh): over three planar quarter turns x to y to z to x it comes back
turned by a quarter turn, to 1e-18. `CantedCosTheta` is z = z0 + R / (n tan tilt) sin(n theta) + pitch phi / (2 pi);
a filament on it gives the dipole mu0 I / (2 pitch tan tilt) and the solenoid field mu0 I / pitch at the centre
within +7.4e-3 and -8.2e-3 at 120 turns, +1.9e-3 and -2.0e-3 at 240 (the ends cost (R / L)^2), and +7e-6 and
+1.1e-4 extrapolated. `FlaredRacetrack` is the flat racetrack with longer straights, bent: length -2.3e-5 and
area -9.1e-5 against the developed one. None of the three definitions is ROXIE's (DECISIONS D80).

**`BoundaryFieldAxi`.** Ring currents of constant density on conical bands of a curve in the (z, r) half plane,
collocation of psi = r A_theta at the midpoints, with the ring kernels of `kernels.ring` (no new kernel). Along the
curve d(psi)/ds = r B . n and psi = 0 on the axis, so B on a curve from the axis to the axis has no free constant;
on a curve that does not reach the axis the flux through the hole is missing, and A_theta is asked for. Second
order: three loops outside a half circle of 50 mm, B at 0.9 R within 1.3e-3, 2.8e-4, 6.4e-5 with 32, 64, 128
segments; on the axis 1.6e-4 with 64.


### 0.122.55: a network's history, and its book at the start

**"z is all zero" was the sign of a network without history.** `run_circuit` takes its second step by BDF2 only if
the first had a history, and judged that by `np.any(z)`. A `LadderNetwork`'s z holds the terminal currents too, so
a continued run with the network's own unknowns left at zero looked as if it had one: the choke's current, zero in
z and 50 A in truth, entered the BDF2 combination as zero. `LadderNetwork.at_start(z)` now says whether the
network's own unknowns are at their start, whatever the terminal currents.

**The book of the first step.** The root of the faults of 0.122.47 to 0.122.50 once more, a trapezoid that starts
from a power a jump has made unknown: a run from rest whose network is not at rest (a charged capacitor,
a source on at t = 0). The first step is booked from its end when the network has unknowns and its rows are not
satisfied at rest. A capacitor of 25 F at 10 mV into the contacts, energy missing from `Enet`:

| step | before | now |
|---|---|---|
| 1 ms | 7.5 % | 4.1e-3 |
| 0.5 ms | 4.0 % | 1.0e-3 |
| 0.25 ms | 2.0 % | 2.4e-4 |

**Turns of unequal length.** Lumping a turn's length into a cross-section model gives M_ij ell_i for the voltage of
turn i from the current of turn j, and M_ji ell_j the other way: not symmetric when the lengths differ, so there is
no energy the model conserves (books 3.0 % off with 0.5 and 0.7 m). Left as it is; a symmetric form (a mean length
per pair) would have an energy and would change the voltages of existing ladder models with unequal turns.

**The iron of the tables of 0.122.51 and 0.122.54 was not saturated.** The block holds 12 to 14 mT on a curve whose
first segment is mu_r 4775: the magnetisation's potential is 2 to 13 % off at HIGH PERMEABILITY, which is where
M = (mu_r - 1) H amplifies the error of H most.


### 0.122.55: iron with a volume conductor

Two terms were missing, and with the iron's vector potential of 0.122.54 neither is a formulation step. The volume's
current density J = curl T + grad psi (constant per tetrahedron) joins the sources of H_s at the iron's boundary
(`Model3D.iron_source`), and the iron's flux in every row of the volume is int J_i . A dV with A averaged over 8
points of a tetrahedron (`iron_flux`), the rule the source coils use on the volume. The iteration per step and the
books are unchanged: they act on the whole flux vector.

| check | measured |
|---|---|
| ring of tetrahedra round a sphere: x . flux against the flux of `field_at` through caps on the current's loops | -3.7e-5 (3 cells across), +2.2e-3 (one) |
| the iron's added inductance against the same ring as a sheet | -0.13 % |
| coupled run against one solve with the iron as a matrix | 2.2e-7 at the default `iron_tol`, 2.1e-11 at 1e-8 |
| copper plate over a block, iron's share of the ramp loss, volume against sheet | 21.44 % in both |
| bar through volume electrodes beside a block: the iron's dL dI/dt in the feed potential | 1.2e-4 |


### 0.122.55: the bordered Newton loop ends at rounding, as the plain one does

A network step of `Model3D` solves the sheets with the network's rows as a border. Its loop ended when the full
update was below 1e-8 Kc, and only then. The plain step has a second exit, `_residual_at_rounding`: a residual
below 1e-10 of the size of its own terms cannot be improved, whatever the update says. The border lacked it.

On the compressed path GMRES stops at an absolute floor (`krylov_compressed["floor"]` = 1e-13 of the residual's
scale). On the no-insulation pancake the update computed from a residual at that floor is 1e-8 to 4e-8 Kc, so the
one exit was a matter of chance. The trace of a step: updates of 1.3e-3, 4.5e-5, 4.6e-8 Kc (quadratic, so the
border's Jacobian is exact), then ten to sixty more of the last size. With the floor at 1e-15 and the old loop:

| old loop, 2 s of the charge | floor | steps | redone | Newton |
|---|---|---|---|---|
| 6 turns, 1018 unknowns | 1e-13 | 7 | 2 | 140 |
| 6 turns, 1018 unknowns | 1e-15 | 4 | 0 | 13 |
| 10 turns, 5214 unknowns | 1e-13 | 10 | 4 | 309 |
| 10 turns, 5214 unknowns | 1e-15 | 4 | 0 | 14 |

`_NetBorder.at_rounding` applies the plain step's test to the field rows and asks every network row to be below
1e-10 of its own terms (a row with no terms passes only at exactly zero). The Kc passes of a network step now start
from the last pass's currents, as the sheets' already did.

| pancake, 5214 unknowns, charged through a network in 10 s, 20 s | steps | redone | Newton | GMRES | factorisations | run |
|---|---|---|---|---|---|---|
| before | 794 | 293 | 27 784 | 210 176 | 537 | 911 s |
| before, `net_start` | 93 | 22 | 4 218 | 27 633 | 8 | 100 s |
| now | 50 | 0 | 52 | 546 | 3 | 7 s |
| now, `net_start` | 50 | 0 | 54 | 557 | 3 | 5 s |

| the exit's bound | steps | redone | Newton | sheet loss at 10 s |
|---|---|---|---|---|
| 1e-10 (taken) | 50 | 0 | 55 | 2.9163e-6 J |
| 1e-11 | 50 | 0 | 96 | 2.9117e-6 J |
| 3e-12 | 76 | 13 | 1446 | the stagnation is back |
| old loop, `net_start` | 93 | 22 | 4218 | 2.9114e-6 J |

A lesson for the list of the preconditioner rules: a convergence test on the UPDATE alone presumes a linear solve
that is exact to the update's bound. Where the linear solver has a floor, the loop needs the residual's exit too.
It hid because it needs the compressed operator and contacts together, and no unit test had both with a network.

`net_start` after the fix (Newton iterations, off against on): pancake to 126 A 52 / 54; to 563 A and 13.7 K
268 / 237; dense strips 191 / 171, 158 / 140, 104 / 85; compressed strips 532 / 311 and 495 / 410. The two cluster
runs submitted for it at 60 022 unknowns run the code before this fix: they will measure the stagnation.

## 0.122.64 (2027-01-01): the tree for surfaces by default, and kept between steps (D88)

The owner's point after 0.122.63: the tree may win with iron's boundary integrals and where it can be reused over
time steps. Measured, 4 threads, order 0, relative_to="sum" (direct, tree in all, of which setup):
a sphere's surface with current and charge, points outside at 1.2 to 3 radii: 100 points x 14 400 triangles 0.05,
0.21, 0.21 s; 1000 x 14 400 0.45, 0.26, 0.21; 10 000 x 14 400 4.51, 0.62, 0.21; 1000 x 57 600 1.79, 0.93, 0.88;
1000 x 230 400 7.36, 3.84, 3.77. The evaluation alone is 0.04 to 0.06 ms a point at every mesh size.
A tube's two surfaces (radii 60 and 150 mm, 0.6 m long), points in the bore, the default tolerance (direct, tree):
15 360 triangles: 200 points 1.31, 0.83 s; 1000 points 5.63, 1.82; order 4 29.4, 16.9; order 8 63.8, 39.0; 5000
points 24.5, 5.0. 61 440 triangles: 200 points 2.70, 1.95; 1000 points 12.8, 2.5; order 4 91.2, 26.3; order 8
284.1, 83.6; 5000 points 46.7, 4.7. Hence "auto": the tree from 500 points and 2000 triangles plus tetrahedra.

Where the setup goes (230 400 triangles, 8.9 s): the leaves' moments by quadrature 7.2 s, passing them up 1.1 s,
building the tree 0.5 s. The quadrature depends on the densities only as a factor: the moment of a leaf in channel
c is sum_e w[e, c] U_e with U_e the moments of element e for the density 1 about its leaf's centre (a segment: per
current times length, the direction being the factor). `FieldTree(unit=True)` keeps U (153 complex numbers an
element at p = 16) and `set_densities` forms the sums and passes them up. `KeptTree` holds such a tree per real
part, with a hash (blake2b) of the vertices and guards and the tree's settings to know the elements again, and
the densities' bytes to know that nothing changed. Per step, 1000 points (fresh tree, kept, kept with unchanged
densities): 14 400 triangles 0.71, 0.22, 0.12 s; 57 600 2.42, 0.46, 0.12; 230 400 9.6, 1.5, 0.17. What is left in a
kept step is the passing up, which is linear in the moments and could be kept as well; not done.

## 0.122.63 (2027-01-01): B of segments in closed form inside `field_derivatives` (D87)

B = mu0 I / (4 pi) (|r1| + |r2|) / (|r1| |r2| (|r1| |r2| + r1 . r2)) r1 x r2, r1 and r2 from the segment's ends
to the point (the owner's reference, eq. 5.51 of his book; the form `kernels.segments` has had since its port, with
l x r1 = r1 x r2 for l = r1 - r2). `em3d.derivatives._segments_field` is that sum with what `_direct` returns
besides: the distance to the nearest segment, 0 for a point within 1e-9 of a segment's length of it (that segment
left out, the point refused), and the sum of |contributions|. Error bound: 4 eps sum_abs / |B|. `method="auto"`
takes it for order 0, segments only, no `far=`; complex currents as two real parts.

Measured, 4 threads, on battery, a helix of 40 turns, points inside (points x segments: closed form, tree with
relative_to="sum"): 996 x 14 510: 23 ms, 447 ms; 2000 x 2 560 000: 9.4 s, 47.7 s; 10 000 x 640 000: 8.1 s, 20.6 s;
30 000 x 40 000: 1.4 s, 7.2 s; 30 000 x 160 000: 5.8 s, 15.7 s; 30 000 x 640 000: 23.5 s, 59.3 s. No size at which
the tree wins: an estimate of one (20 000 points on 300 000 segments, from the tree's setup and its cost a point
at 20 000 segments) was wrong, because the tree's cost a point grows with the segments. Hence no threshold.
Orders above 0, 996 x 14 510 (tree, direct; relative_to="value"): order 1 0.75, 2.14 s; order 4 4.53, 3.95 s;
order 8 11.36, 8.85 s. The default stays "direct" there.

## 0.122.62 (2026-12-31): the field on the conductor in 3D, its peak and the margins (D86)

`coils.field3d.WindingField`. Each part's conductor is cut into lines at (x, y) of its section, x along the path's
b and y along t x b: a tape nw lines at the middles of nw equal cells of the width, a stack the same for each of
its N tapes at y = (j - (N - 1) / 2) d, a cable n1 x n2 lines (default strands / 2 by 2) at the middles of n1 cells
of the width and at (2 j + 1) / n2 - 1 of the half thickness there (keystone included). A line is the polygon
r_i + x b_i + y n_i over the path's stations, each line the same share of the current. Field: the closed form of a
straight piece, B = mu0 I / (4 pi) (l x r1)(R1 + R2) / (R1 R2 (R1 R2 + r1 . r2)), summed in numba over all pieces
(`kernels.segments.segment_B`); at the middle of a piece that piece is skipped by its index, because on its own
axis the form is 0 / 0 and round-off decides the result. Components in the piece's frame: t the piece's direction on
the path's line, b the mean of the stations' made perpendicular to it, n = t x b.

Self field. Strand: |B| + mu0 I_s / (2 pi a), I_s = I / strands, as in 2D. Tape, rule "none": minus
sum_{l != a} mu0 I_l / (2 pi (x_a - x_l)) along n, the discrete straight-strip field of the tape's own lines (the
same sum the polygons give on a straight tape, so the remainder there is zero to 1e-7).

Margins. Strand: `materials.lts` as in 2D, load_line = B / quench_field(B, J, T), dT = tcs(B, J) - T. Tape, per
point: the scale s with s Kc(Bt / s, Bn / s, T) = K by bisection in log s over 1e-6 .. 1e6 (80 steps), Bt the size
of the field in the tape's plane (the part along the line included, as `Model3D` takes it), K = I / (N w). Per
tape and piece: s sum_lines Kc(B / s) dw = I / N. dT: bisection of Kc(B, T) = K between T and T_max.

The own line's neighbours. For a ring of radius rho cut into pieces of length ds, the others' field at the middle
of a piece is mu0 I / (4 pi rho) (ln(8 rho / ds) + 0.78), measured with 60, 240 and 960 pieces (10.22, 12.99,
15.76 mT for 1 kA on 50 mm; the constant 0.78 to 0.01): it grows with the logarithm of 1 / ds, which is the
measured 1 % a doubling on the cable end. A round strand of radius a has ln(8 rho / a) plus a constant instead;
not built.

Surface: per part and layer a ribbon of (pieces + 1) x (cells + 1) nodes at the cells' edges, two triangles a
cell with the cell's value; plotly `Mesh3d` with `intensitymode="cell"`.

## 0.122.60 (2026-12-31): multipoles in tesla for a canted layer; a coil end off the cylinder

**Tesla.** Far from its ends a round layer with z = sum a_n sin(n theta) + sum c_n cos(n theta) + pitch phi / 2 pi
carries the axial sheet current (I / pitch) (n / rho) (a_n cos(n theta) - c_n sin(n theta)) and makes
B_n + i A_n = -mu0 I n (a_n + i c_n) / (2 pitch rho) (r0 / rho)^(n - 1) at the reference radius r0. Inverted in
`cct_amplitudes`. The owner's Mathematica base line, z = sum_n g_n rad sin(n t) cot(tilt) / n + pitch t / (2 pi),
is the same line with a_n = g_n rad cot(tilt) / n: its g_n are the multipoles at the LINE's radius in units of
mu0 I cot(tilt) / (2 pitch), returned as `weights_normal`. Two things in that notebook do not follow from its own
line: the derivative used for the length element has rad^n where the line has rad (the same for a dipole only),
and its end ramps are differentiated as a quadratic step where the step is of fourth order now.

**The lift.** x + i y = (R + lift) exp(i u / R), derivatives by the product rule to the third order; the speed for
the length table is the wrapped line's own. With the bend beginning as t^4 (first control point off the line at
index 4), curvature grows as t^2 and the torsion over curvature as t^(p - 7) for a lift beginning as t^p: p >= 8
keeps the generators bounded and the width radial at the straight part, which is four control points later.
The cylinder's own curvature term is of that order, which is why the curve ON the cylinder is well behaved.

**The end of least strain** (`optimise_end`, D84). Objective: w_h int k_hard^2 + w_t int twist^2 + w_e int k_easy^2
along the line, the three from the frame's differences (`bending`), i.e. the strain energy with weights for
rigidities. Unknowns, each scaled to 0 .. 1 and bounded: (u, z) of the control points between the two lines, in
the box [line, line] x [0, highest control point], and the lift of those at least `onset` further in, 0 ..
max_lift; a Bezier curve stays in the hull of its points, so the bounds hold on the whole line. L-BFGS-B with
one-sided differences (1e-5), from the curve given. Measured, cable on edge, weights 0.7 / 0.3 / 0: objective
8.64 -> 2.40 with the lift and 2.49 without; hard 9.5 -> 0.43; easy 420 -> 1112 with and 3165 without.
Lift alone: 8.64 -> 8.42. Strip, four points added: twist 14.9 -> 9.1, no lift taken.

**The lean (0.122.61, D85).** b' = cos(psi) b + sin(psi) t x b after the lay's own width b, psi(L) a Bernstein
polynomial in the share of the length, or two, split at the apex (the maximum of the drawn z, by a bounded
scalar search between the two neighbours of the highest of 2001 stations). For the lay "edge" the hard-way and
easy-way curvatures of the leaned cable are those without, turned by psi, so the hard way vanishes at
psi = atan(hard / easy): 8.6 degrees at the apex of the example end, 0 in the straight parts. In `optimise_end`
the unknowns gain 2 x `lean_free` coefficients, scaled to 0 .. 1 over -pi/2 .. pi/2; the coefficient lists are
[start, start, free.., apex, apex] and [apex, apex, free.., end, end], which holds the three angles and the
lean's slope (zero) there. With the control points fixed the objective is a sum over the two semi-arcs with no
common unknown. Start: the free coefficients on the straight line between the given angles. Measured, shape and
lift held, weights 1 / 0 / 0, apex at 8.6 degrees, target block at 4: hard 9.52 (no lean) -> 0.047 (start) ->
0.002, twist 6.6 -> 10.6 -> 15.4. Apex at 20 degrees: 14.9 -> 9.0 with 3 coefficients, 7.5 with 5, 6.0 with 8,
the coefficients at the bounds and alternating: without a weight on the twist the minimiser approaches a jump of
the lean next to the apex. Default weights changed to 1 / 0 / 0: objective 9.52 -> 0.46, lift 0.06 mm,
easy 420 -> 1500; a strip's objective is then zero to 4e-10 of the three integrals and the curve is returned.

## 0.122.59 (2026-12-31): combined-function uni-layers

`uni_layer_angles` with several orders: the lines are the roots of
sum_k (N_k / 2) sin(n_k theta) + theta / (2 pi) = cut. Their signed density round the bore is the derivative of
the modulation, sum_k (N_k n_k / 2) cos(n_k theta), so C_m = sum sign exp(-i m theta) is real and proportional to
m N_m: the wanted ratios to the main order are n_k N_k / (n_0 N_0). The Newton step (least change of the
azimuths) now carries, beside the two conditions per unwanted harmonic, one per wanted order for its skew part
and one per further wanted order for its ratio to the main one: 2 (unwanted) + 2 (wanted) - 1 conditions, refused
when there are more than lines. Measured (dipole 17.5, quadrupole 2.625, 37 lines): 0.3009 for 0.3 as cut, others
up to 0.016; after the steps 0.3 to 1e-16 and others 4e-15 to order 10, lines moved by at most 1.01 degrees, gap
4.8 degrees. A 1 m layer at 25 mm radius: the field 8 mm off the axis is 1 + 0.3 (x + iy) / R to 1.1e-4
(7.0e-4 on the lines as cut). Three orders (2, 3, 1 with 20, -4, 3): ratios 1, -0.3, 0.075 held.

**The side of the strip.** `strip_frame` makes the binormal continuous along the curve and has one sign left to
choose. With `like` a single vector it is chosen at the first curved station; with one vector per station at the
station of largest |b . like|, after the continuity pass. A canted line's first station is a midplane crossing
with b . radial = 0 exactly: 0.122.58's pipeline (x86_64) returned the other side there than the Mac.

## 0.122.58 (2026-12-30): canted windings in general; coils drawn on a cylinder

**CCT.** The base line of Koratzinos et al. (eq. 1), with amplitudes in metres instead of the paper's angles per
multipole: the paper's own table gives corrections of a few degrees next to a main angle of 60, which its formula
R / (n tan(alpha)) would turn into amplitudes far larger than the main one, so the angle convention of the
corrections is not the formula's and amplitudes are unambiguous. Derivatives by seven-point differences in the
winding angle, step 5e-3 rad. The pitch's integral on a Gauss table.

**The lays.** For a curve on a cylinder with the width along the radius, the bending in the conductor's plane is
the cylinder's normal curvature along the curve, cos^2(psi) / rho, psi the angle to the azimuth: largest at the
apex, where the turn runs round the bore. The strip's width there is turned from the radius by
atan(tan(tilt) / n); on the midplane by a right angle. Relief turns the radial width by a share of that angle.

**The cone former** (van Nugteren, Koratzinos). The strip of a curve stands along a surface's normal where the
curve is tangent to a ruling of that surface, because the surface's normal curvature vanishes along a ruling.
On a cylinder the canted line crosses the rulings at the tilt angle, so its strip lies flat on the midplane. A
cone through two neighbouring crossings whose rulings there are the line's own directions has the line tangent to
a ruling at both. The paper's triangle for the tip assumes directions pointing to the tip; with the line's own
directions the angle at the tip is pi minus theirs, and the radius jumped by a quarter at every second crossing.
The tip is found as the meeting point of the two lines instead.

**The elliptic bore** (Brouwer, PRAB 27, 022402, tables I and III). In elliptic coordinates with focal distance a
and the winding on eta = eta0, a sheet current cos(n psi) / sqrt(cosh^2 eta0 - cos^2 psi) makes the n-th elliptic
harmonic; the circular harmonic of order n is that one plus the order n - 2 with the weight e^(-2 eta0) (n = 3, 4).
In the half axes A = a cosh(eta0), B = a sinh(eta0): e^(eta0) = (A + B) / a, so the weight is (A - B) / (A + B) and
the transfer function -2^(n-1) mu0 I B / (w tan(alpha) (A + B)^n), which for A = B is the round layer's. Checked by
the Biot-Savart field of the line itself, not against the paper's sheet.

**Curves on a cylinder.** r = (R cos(u / R), R sin(u / R), z) of a plane curve (u, z): an isometry of the plane
onto the cylinder. Arc length and the curvature in the surface are the drawn curve's; the derivatives to third
order by the chain rule, exactly.

**A uni-layer from a canted winding's cross-section** (the owner's observation). The conductor of a canted layer
crosses a plane z = c wherever F(theta) = (N / 2) sin(n theta) + theta / (2 pi) = c, theta running over all turns;
along the conductor these crossings alternate in direction, and each carries the full current through the plane
whatever the tilt (the tilt is in how densely they lie). The sum over crossings of g(theta) is, by Poisson,
the integral of g F' (the pure sheet) plus terms with exp(2 pi i j F): for the dipole the harmonic m of the
frozen cut is m J_(m-1)(pi N) per j = +-1 against the main one's pi N / 2. Measured 66 / 19 / 65 units at 2/3
radius for N = 17.5. Removing them: Newton on the azimuths with the least-squares step of smallest norm, the
conditions being real and imaginary part of every unwanted harmonic and the skew part of the main one.

**The uni-layer's order.** From the paper's figure 4, traced: the conductor comes down the line nearest pi / 2
on the left, crosses the far end through pi / 2 to the up-line nearest it, goes up, crosses the near end through
3 pi / 2 to the next down-line, and so on: the azimuth decreases all the way, by 2 pi per turn. An end is drawn
once, leaving along +z; joined after a line passed towards -z it is turned over, and its side with it.

## 0.122.57 (2026-12-30): a tape as a developable strip

Owner (D83): general Bezier base curves, the cloverleaf end as a special case, as in Project-Rat.

**The strip.** For a base curve r(u) with Frenet frame (T, N, B), curvature kappa and torsion tau, the rectifying
developable is r + v (tau T + kappa B). It is the one developable surface in which the curve is a geodesic, so a
tape in it has no geodesic curvature: no bending in its plane. The point at distance w from the base line is
r + w (B + eta T), eta = tau / kappa: d/ds of it is T (1 + w eta'), so the line at w has the length
L + w (eta(L) - eta(0)), the same as in the flat strip. That identity is the test: the sheet's edges against its
middle. It caught the one error made on the way (below).

**From Project-Rat** (`darboux.cpp`, analytic branch): kappa = |V x A| / |V|^3, tau = (V x A) . J / |V x A|^2,
B = V x A normalised, the generator B + (tau / kappa) T held away from the tangent by a smallest angle, one sign of
B along the curve, an extra twist zeta that turns B about T with kappa cos(zeta) left as easy-way curvature. And
(`pathbezier.cpp`, `pathclover.cpp`) the control points placed from the two ends in each end's own plane, the
cloverleaf's sequence of twelve pieces, its eight points per end and its default strengths.

**Changed against Rat.** (1) B turns over where the curvature changes sign. Rat turns the whole generator with it;
here B is turned and the curvature counted negative, which is the same line, and the first version here turned B
alone: the surface was then not developable, its edges 1.4 and 1.8 mm longer than its middle on a 0.17 m curve.
(2) Where the curve is straight, the generator is perpendicular (Rat: at its smallest angle, then overridden at the
ends). (3) "Straight" is judged relative to |V| |A|, not by an absolute number. (4) The sign of B and the straight
stations are settled on a table of 1024 steps per segment merged with the stations asked for, so `frame(L)` does
not depend on which lengths are asked. (5) Rat's run-out sections are plain straight pieces: with the control
points' rule the strip's own ends are already straight and flat.

**Joining.** A piece is moved by the rotation that takes its start frame (t, b, b x t) to the running end frame.
Mirrored and reversed, the width is the mirror image and the direction its negative, so b x t is the image of
b x t (a mirror turns a right-handed frame over, the reversal turns it back), and the skew changes sign.

## 0.122.56 (2026-12-30): the end of a cos-theta coil, from ROXIE's code

**Also in this release: `coils.Route`** (D82). A frame (position, tangent, width) is carried through a list of
pieces; each piece is a closed form of the length from its start: a translation, a rotation about the sheet's
normal through the point at `radius` along the width (hard), a rotation about the width through the point at
`radius` along the normal (easy), or a rotation about the tangent at an even rate (twist). The stations are shared
out among the pieces by length with largest remainders, one at least each, so every joint is a mesh line and a
curvature jump never falls inside an element. Checks that carry the physics: a strip with a quarter twist has
the straight strip's resistance times 1 + tau^2 W^2 / 24 (the outer fibres are longer), one with a quarter hard
bend the ring's (pi / 2) Rs / ln(r_out / r_in); the solver finds both, the second converging from -4.0e-4 at
60 x 4 elements to -2.6e-6 at 240 x 8.

Owner: "you can find the formulas in the roxie sources [...] in the coil_ function in the plancton.c file. the
baseline is a hyperellipse on a cylinder", and, while it was being written, "it is also important info to check that
the straight section x-section is 1:1 the 2D cos theta coil with the same 2D parameters" (D81).

**What ROXIE does** (`coils/cos_theta.py` states it in full). The base line is the first cable's edge on the mandrel:
in the developed cylinder u(z) = a sqrt(1 - (z / b)^order), a = (pi / 2 - phi) rho. Along it the Frenet frame, turned
about the tangent by an angle that goes from alpha - phi at the start to (natural beta) - beta at the pole on a
clamped cubic spline with four free knots. The cable's wide side lies in the developable surface with that frame's
normal; its generators are along the frame's Darboux vector without its geodesic part. The cable reaches along a
generator the length that gives it its width, corrected where the surface's edge of regression comes near (found
in the surface developed into its plane). The next cable is laid on the first, turned by the keystone, and moved
along its generator back onto the mandrel.

**How it was taken over.** Statement by statement, with the numerical methods: Romberg quadrature stopped at 1e-5,
bisection to 1e-6 mm, Ridders' differentiation with its one-sided ends, the spline with zero end slopes, the working
unit mm (ROXIE's tolerances are absolute). Better numerics would have been easy and would have moved the stations by
up to 1e-3 mm against ROXIE; with the same methods the port can be held to ROXIE's routine to rounding, which is a
much sharper test of the port than agreement to 1e-3 mm would be. Two things of the C code that look like slips are
kept because they are in what ROXIE returns: the wedge's point is found with the new cable's direction still zero,
and the test for a straight part is an integer `abs()` (a straight part under 1 mm counts as none).

**The reference.** ROXIE's routine compiled alone (its file needs no other part of ROXIE for this routine) and
called by a small driver; the tables are `tests/unit/data/roxie_coil_end_reference.json` with the inputs beside
them. Measured: corners within 1.8e-9 mm on all four blocks.

**The section at the start.** The owner's check was worth making. ROXIE's end construction and its 2D block agree
exactly for a cable without keystone and drift apart by about 10 um per turn for a keystoned one, because the end
moves each cable back onto the mandrel along its own generator with the half keystone angle in a different place
than the 2D rule has it. ROXIE knows: it replaces the first section by the 2D corners. `cos_theta_block_end` does
the same and derives phi and alpha from the block's last turn as ROXIE's 2D code does (where the line of its
insulated face meets the mandrel, and that line's angle). The mismatch then sits between the start of the end and
its next station, in ROXIE as here.

**Not ROXIE's:** the bare corners of the first section in `cos_theta_block_end` (the 2D block's, 1.6 um from
ROXIE's), and `CosThetaTurn`: a closed turn from one end's points by mirroring, on a monotone piecewise cubic
through the stations so that the straight part stays straight.

## 0.122.65 (2027-01-02): tapes that share their current (D90)

`coils.shared.SharedCurrent`. The sheets are cut into lines (a tape's width into `lines`, in 3D every piece of
the path its own), and a unit is the set of lines that share a current. With the power law and one electric
field per unit, K_i = P_u Kc_i and P_u = I_u / sum_i Kc_i dw_i.

**The field is linear in the line currents.** B = B_fix + G c, c the signed line currents. G is built once from
the closed forms (long lines in the plane, with the mirror images of a symmetric cross-section as further
terms; straight pieces in 3D): all pairs up to `dense` lines, else the pairs closer than `reach` in a sparse
matrix. B_fix = B(uniform currents) - G c_uniform holds everything else: other conductors, a background field,
the far pairs. A unit's current does not change when it moves, so what the far pairs miss is a dipole's field.
With a raw fit (self field "none") the pairs within a tape are taken out of G and out of the field.

**The shared state** is the fixed point c -> sign P(c) Kc(B(c)) dw, damped by 0.7, to 1e-10 in P. It is stable
for the physical reason: current moves to where Kc is high, which raises the field there.

**The load line of the self-consistent criterion** marches all currents up from the factor at which no unit is
critical (at most 1 / the largest P) in steps of 5 %, each step started from the last, and reads each unit's
crossing of P = 1 by interpolation in log P against log factor (1.3e-5 off on a pair of tapes). The other
criteria have a field proportional to the current and bisect I / s = capacity(B / s) per unit, as
`WindingField.margins` does. Temperature and field margins bisect the unit's capacity (the integral of Kc, or
the width times the least Kc for the uniform criteria) at the operating field, 60 halvings, all units at once.
No derivative of the fit is used anywhere.

