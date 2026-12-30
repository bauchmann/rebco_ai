# The kept preconditioners: every rule as it stood before they are joined

The inventory that DECISIONS D67 asks for before two rules become one (`REORGANISATION.md` section 7, step 1), for
package 1's kept preconditioner (`ALGORITHMS.md` dup. 7, 8, 9, 13, 30). Made on 2026-12-26 by reading the code, its
commit messages and the release notes; nothing was run for it. It describes 0.122.2 and is NOT updated as the rules
are joined: what replaces a rule, and what was measured, goes into `ALGORITHMS.md` section 10. Keep it: it is where
a constant's reason can be looked up after the code that carried it has changed.

**State read.** Branch `linalg-2`, HEAD `5b8ffc6` (0.122.1) plus the UNCOMMITTED working tree (the 0.122.2 change:
every SuperLU call through `linalg.factor.splu` / `splu_symmetric` / `factor_solve`). That change touches no rule
below (checked with `git diff`: only the calls to SuperLU moved). **All line numbers are of the working tree**, and
differ by a few lines from HEAD and by more from the numbers in ALGORITHMS.md section 3 (which are of 9d191d3).

**Count.** 13 rules that keep a factorisation and decide when to replace it, in the seven places asked for:
R1 (2D dense), R2 (2D compressed, near / sheet), R3 (2D compressed, hlu), R4 (3D compressed, near), R5 (3D
compressed, hlu: R4's code with two constants changed), R6 (3D dense), R7 (striated), R8 (heat), R9 (volume,
compressed), R9d (volume, dense), S-dense (strands, dense), Ln-whole (lines without blocks), Ln-blocks (lines with
blocks). Beside them: one preconditioner that is NOT kept at all (strands' block preconditioner, R12: rebuilt in
every linear solve), and one adjacent rule outside the list (R14, `IronCoupling`, `stale = 12`), given at the end
because it is the same idea a fourteenth time.

Shared machinery all of them call: `linalg.gmres.fgmres(op, pre, b, eta, m, atol, xp, x0)` (flexible, right
preconditioned, no restart, stops on the TRUE residual, target `max(eta |b|, atol)`; returns `(y, its, ok, rel)`),
`fgmres_continued`, `basis_size(n, itemsize, basis_bytes=4e8, m_min=60, m_max=400)`; `linalg.factor.factorize(A,
sparse, spd, cholmod)`, `factor_work(f)`, `DenseFactor` (inverse formed after `INVERT_AFTER = 4` solves),
`BLAS3_WEIGHT = 1/16`, `DENSE_FRACTION = 0.05`, `DENSE_BYTES = 1e9`, `DENSE_SMALL = 200`.

---

## Overview table

| Rule | Kept object | Replaced BEFORE a solve when | Replaced AFTER a solve when | Baseline "when new"? | GMRES eta / m / atol | Stale failure | Fresh failure | Cost model |
|---|---|---|---|---|---|---|---|---|
| R1 2D dense | float32 INVERSE of scaled Newton matrix + its scaling | none yet; size changed; `_pc_extra >= budget` (50) | — (accumulates `its - its0`) | yes, `_pc_its0`, set only on an accepted new one | 1e-6 (1e-10 with circuit) / 40 / **none** | new inverse, one retry | or `its > k_ok` (8) or LAPACK warning: DIRECT double solve, back-off 1,2,4,8,16 | budget in iterations (50) |
| R2 2D compr. near/sheet | sparse/dense LU of scaled [[M~/dt+R, C^T,0],[C,0,A0],[0,B1,D]] + scaling | none; n changed; dt moved > 30 %; `_lu_tired`; `always` | sets `_lu_tired` (lazy) if `its > max(40, 1.6 base)` | yes, `_lu_base = max(its, 3)`, set at the first CONVERGED solve | 1e-6 (1e-10) / by memory 60..400 / `1e-12 x` largest rhs of the run | new one, one retry (only if it had converged before) | warn + count + inexact correction returned | none |
| R3 2D compr. hlu | HODLR inverse of G (per dt, hd) + dense Schur LU + scaling | as R2, plus `_hlu_eager` | `_lu_tired` if accumulated waste >= cost of a new one; `_hlu_eager` (for ever) if ONE system's extra >= that cost | yes, `max(its, 1)` | as R2 | as R2 | as R2 | counted multiply-adds, `_hlu_cost` |
| R4 3D compr. near | LU / Cholesky of M_near/dt + J (`_slu[0]`) | none; `always`; (dt moved > 30 % AND worn) | eager `factor()` at this state if not ok, or (`its > max(15, 1.6 base)` AND worn) | yes, `_slu[2] = max(its, 3)`, set at first use EVEN IF NOT CONVERGED | Eisenstat-Walker 1e-2 .. 1e-7 (cap 0.1), or caller's / 200 / `1e-13 x` size of the residual's terms | new one at this state, one retry | warn + count + inexact | counted multiply-adds, `patience` (1.0) |
| R5 3D compr. hlu | HODLR inverse of M/dt + J | as R4 | as R4 with `refresh = 0`, `drift = 1.0` | as R4 | as R4 | as R4 | as R4 | `inv.factor_cost` vs `inv.solve_work + _op_cost` |
| R6 3D dense | dense double LU of M/dt + J (`_lu`) | none; `linear == "direct"`; `auto` and N < 1500 (then a direct solve, no GMRES) | eager `factor()` if not ok or `its > 10` | **no** | 1e-9 / 30 / `1e-14 x` size of residual's terms | direct solve with the new LU | (cannot occur: a new LU is used as a direct solve) | none |
| R7 striated | Cholesky/CHOLMOD/LU of M_near/dt + sym. law tangent (`_lu[0]`), `_pc_share` | none; `|dt_old/dt - 1| > 0.2` | eager `factor()` if `its > max(60, 1.6 base)` | yes, `_lu[2] = its` (no floor), set at first use EVEN IF NOT CONVERGED | `forcing x tol/f0` in [1e-7, 1e-2]; predictor 1e-3 / 200 / `1e-13 x |rhs|` of THIS system | new one, then GMRES GOES ON from the residual (once) | GMRES goes on from the residual (once), same factorisation; then warn + count + inexact | none |
| R8 heat | SPD factorisation of sym. part dt K + diag(Jd) on the free nodes (`_fac`) | none; `reuse=False`; key (dt, n_free) differs (exact equality) | local `fac = None` if `its > 25` (lazy: next Newton iteration) | **no** | 1e-10 / 60 / `0.01 Escale tol_R` | new one, one retry | EXACT Jacobian by SuperLU, direct (not kept) | none |
| R9 volume compr. | SPD factorisation of R + c L_near (`_lu = (c, f)`) | none; c moved by a factor > `refactor` (3.0); start of every `run` | never | **no** | `_lin_tol` (rtol/100, <= 1e-6) relative to |rhs| / 200 / `1e-14 |rhs|` | warn + count + inexact; **no new one, no retry** | same | none |
| R9d volume dense | dense LU of c L + R | c differs at all (exact equality) | — | — | direct | — | — | — |
| S-dense strands | dense LU of the 3N Jacobian (`_lu = (a, lu)`) | not `self.linear`; a differs (exact equality) | — | — | direct | — | — | — |
| R12 strands GMRES | NOTHING kept but the local operator blocks (`_Kloc`, `_own_cell`); the 2x2 inverses and the cables' LUs are made in EVERY solve | every solve | — | — | 1e-11 / 300 / `0.1 min(sB, sA/LEN)` of Newton's tolerance | — | count + **RuntimeError** | none |
| Ln-whole lines | SuperLU of the Jacobian of Newton iteration 0 (local to one `_newton`) | first iteration of every solve (direct, checked) | new `factor_solve` if GMRES fails or gives non-finite | **no** | 1e-9 / 25 / `1e-12 max(1, max|R|)` | new whole factorisation, direct | — | none |
| Ln-blocks lines | block factorisation of the first Jacobian (local to one `_newton`); the pattern cached across solves | first iteration of every solve | — | **no** | 1e-9 / 120 / same | WHOLE matrix factorised (then Ln-whole for the rest of the solve) | same | none |

---

## 1. R1 — `Model2D._lin_solve`, dense (L1)

`src/rebco_ai/em2d/model.py:952-1049`; settings l. 379-382; state l. 426-428; scaling `_scaling` l. 884-913;
matrix `_newton_matrix` l. 924-950; operator `_jacobian` l. 1051-1076.

**(a) Kept.** `self._pc = (P, dr, dc)`: `P` the explicit INVERSE (`sla.inv`, l. 1020) of the SCALED Newton matrix
`dr [J C^T 0; C 0 A0; 0 B1 D] dc`, assembled and inverted in `np.float32`, applied as `P @ v.astype(float32)`;
`dr, dc` the scaling it was built with (the operator is scaled with the SAME dr, dc: `dr * jac(dc * v)`, l. 1033, so
the kept object carries its scaling). Companions: `_pc_fresh` (bool), `_pc_extra` (iterations spent beyond the
baseline), `_pc_its0` (baseline), `_skip` (direct solves still to do), `_backoff` (1..16).

**(b) Replaced when.**
- `self._pc is None` (start; after a poor one), l. 1028.
- its size differs from the system's (`self._pc[0].shape[0] != len(rhs)`: "the network changed its unknowns"), l. 1026.
- `self._pc_extra >= kr["budget"]` with `krylov["budget"] = 50`: the sum over solves of `max(0, its - _pc_its0)`
  (l. 1046). Baseline `_pc_its0` = iterations of the first solve with it, set only when that solve converged within
  `k_ok` (l. 1039). So: baseline = "when new", yes; the rule is a BUDGET of extra iterations, not a ratio.
- a kept one did not converge in `m_max` (l. 1048).
- **No rule on dt, none on hd.** (PROFILE_2D: "The old rule refactored on a 30 % change of dt or above 30
  iterations, and solved to 1e-10 ... A preconditioner lives far longer than the old rule let it.")

**(c) Failure.**
- Stale one fails (`not ok`, not fresh): `build()` and ONE more attempt (loop of 2, l. 1030, 1048).
- New one "not trusted" (l. 1037-1044): LAPACK raised `LinAlgWarning`/`LinAlgError`/`ValueError` during the
  inversion (warning turned into an error, l. 1017-1022, `_pc = None`), OR GMRES failed, OR `its > kr["k_ok"]`
  (`k_ok = 8`). Then: `_pc = None`; `_skip = _backoff`; `_backoff = min(2 _backoff, 16)`;
  `stats["poor_preconditioners"] += 1`; the system is solved by `direct()`. The next `_skip` systems go straight to
  `direct()` (l. 1007-1009). `_backoff` returns to 1 only when a new inverse is accepted (l. 1039).
- `direct()` (l. 981-995): double-precision scaled matrix, `sla.solve(..., assume_a="gen")`;
  `stats["factorisations"] += 1`, `stats["direct_solves"] += 1`; LAPACK's ill-conditioning warning is COUNTED not
  printed (`stats["ill_conditioned"]`), "what protects the result is Newton's own convergence test";
  `LinAlgError`/`ValueError` -> a vector of nan ("the step is rejected upstream").
- `hd` not finite -> nan at once (l. 1003).
- Last line: `raise AssertionError("unreachable: ...")`.
- No warning text to the user anywhere on this path. Counters: `linear_solves`, `gmres`, `factorisations` (inverses
  AND direct solves), `preconditioners`, `direct_solves`, `poor_preconditioners`, `ill_conditioned`.

**(d) GMRES.** `eta = krylov["eta"] = 1e-6`; with a circuit border `min(eta, krylov["eta_circuit"] = 1e-10)`
(l. 977). `m = krylov["m_max"] = 40`. **No `atol`** (the only caller without a floor; ALGORITHMS section 8).
`step_net` allows a slack `10 x min(eta, eta_circuit)` on the linear constraints (l. 726).

**(e) Cost model.** `budget = 50` iterations. KNOWN_ISSUES 0.8.0: "`budget` (5 to 200 tested) only changes run time".

**(f) Reasons quoted.** Docstring: "A new preconditioner that LAPACK flags as ill-conditioned, or that needs more
than `k_ok` iterations, is not trusted: single precision cannot invert that matrix (condition number above
~1e5-1e7, which happens at Newton iterates far above Kc)." "With a circuit border the tolerance is `eta_circuit`
(1e-10) ... at 1e-6 Newton stalls (60 iterations, steps rejected), at 1e-8 and below it takes the direct solve's
3.7 iterations per step." `_scaling`: "unscaled, LAPACK reports rcond ~1e-17. Scaled, the condition number is ~1e3
at a converged state."

**(g) Commits.**
- `dbd1be7` 2026-11-25 "2D solver 3.2-5.7x faster: Newton-Krylov with a kept single-precision inverse" introduced
  `budget=50`, `k_ok=8`, `_backoff`, `_pc_extra`, `poor_preconditioners`. Findings: "kept until it has cost 50
  extra iterations: 110 inverses for 2428 Newton iterations on E1"; "A double-precision explicit inverse ... would
  have LOST: it costs three factorisations and needed a preconditioner to live 70 iterations where the old rule
  gave it 20"; "A single-precision inverse costs one double-precision factorisation and applies 13x cheaper than
  two triangular solves"; "the first version stopped GMRES on |P (b - A y)| ... GMRES certified six digits on
  updates wrong by 65-110 % of their size"; "solves such systems directly in double precision (2-6 % of the systems
  on E3)"; "eta looser than 1e-6 is NOT safe (1e-4: a rejected step and 4e-5 on the E3 NI loss)".
- `6da9b2d` 2026-11-26 introduced `eta_circuit`: "Circuit systems are therefore solved to 1e-10, at 8-12 GMRES
  iterations per system instead of 2-3."

**(h) Tests** (`tests/unit/test_em2d_model.py`): `test_krylov_and_direct_solves_agree`,
`test_an_ill_conditioned_newton_matrix_goes_to_the_direct_solve` (poor_preconditioners, direct_solves,
preconditioners, `_pc is None`, the back-off), `test_a_run_through_ill_conditioned_iterates_lands_on_the_direct_result`.
`tests/unit/test_em2d_circuit.py::test_cartesian_ladder_charge_and_extraction_match_the_old_code[linear]`. No test
sets `budget` or `k_ok`.

---

## 2. R2, R3 — `Model2D._lin_solve_compressed` (L2), with `_near_preconditioner`, `_sheet_preconditioner`, `_hlu_preconditioner`, `_scaling`

`em2d/model.py:1078-1158`; settings l. 383-402; `_near_preconditioner` l. 1160-1171; `_hlu_preconditioner`
l. 1173-1231; `_sheet_modes` l. 1233-1239; `_sheet_preconditioner` l. 1241-1311; `PC_HLU_FROM = 10000` l. 61.

Settings: `krylov_compressed = dict(basis_bytes=4e8, m_min=60, m_max=400, refresh=40, drift=1.6, dt_change=0.3,
atol=1e-12, sheet_modes="auto", sheet_bytes=1.5e9, always=False)`.

**(a) Kept.** `self._lusp = dict(solve, dr, dc, n, dt, good, waste)`: `solve` a closure that inverts the SCALED
block matrix; `dr, dc` its scaling (from `_scaling(dt, hd, ext)` at the state it was built); `dt` the step it was
built for; `good` the number of converged solves with it; `waste` (hlu only) counted work beyond the baseline.
Companions: `_lu_tired` (bool, lazy retirement), `_lu_base` (baseline), `_rhs_scale` (largest scaled |rhs| of the
whole life of the model: never reset), `_hlu_eager` (bool, never reset), `_hlu_cost` (tuple), `_hodlr`, `_Dxlu`,
`_Tsheet`. Three kinds of `solve`:
- `near` (`self.pc is None`, sheet modes off): `factorize(A, lambda: splu(A))` of
  `dr [[M_near/dt + Dx^T diag(hd) Dx, C^T, 0],[C, 0, A0],[0, B1, D]] dc`; double; dense LAPACK LU where dense enough
  (never Cholesky: no `spd`), else SuperLU (COLAMD).
- `sheet` (default where `8 (N - ns) ns <= sheet_bytes`): change of basis to per-sheet uniform currents; sparse/dense
  LU of A11 scaled by `d1 = 1/sqrt|diag|` (l. 1270-1272: "M_near is indefinite: LU"); `W = inv(A11) A12` in
  float32, (N - ns, ns), 64 columns at a time; a dense `sla.lu_factor` of the equilibrated Schur complement
  (l. 1288-1294, 4 sweeps, `LinAlgWarning` ignored).
- `hlu` (`pc="hlu"`: asked for, or the default from `PC_HLU_FROM` = 10 000 unknowns, D31): `self._hodlr.factor(MU0/dt,
  hd)` (HODLR of G = mu0 P/dt + diag(hd) on the ELEMENTS, compressed once per model to `pc_tol` 1e-3, `pc_leaf`
  128), `inv(J) = inv(Dx) inv(G) inv(Dx^T)` with `_Dxlu = splu(Dx)`; group rows and circuit border by a dense Schur
  complement, equilibrated by 4 sweeps (l. 1209-1215, `clip(1e-300)`, `initial=0.0`).

**(b) Replaced when** (l. 1114, before the solve): `lu is None`; `lu["n"] != n`; `abs(dt / lu["dt"] - 1.0) >
kc["dt_change"]` (0.3; new over old); `self._lu_tired`; `kc["always"]`; `self._hlu_eager`.
After a CONVERGED solve (l. 1135-1150):
- baseline: `if self._lu_base is None: self._lu_base = max(its, 1 if self.pc == "hlu" else 3)`. `_lu_base` is reset
  to None at every build (l. 1128), so it is "the count of the first converged solve with this one": the count
  when new if the new one converged, a later count if it did not.
- near / sheet (R2): `its > max(kc["refresh"], kc["drift"] * self._lu_base)` i.e. `max(40, 1.6 base)` ->
  `_lu_tired = True` ("retired lazily: this solve has converged"): the NEXT system builds one, at ITS state.
- hlu (R3): `extra = max(its - base, 0) * _hlu_cost[1]`; `lu["waste"] += extra`; `_lu_tired = waste >=
  _hlu_cost[0]`; `_hlu_eager = _hlu_eager or extra >= _hlu_cost[0]` (one system alone has cost a factorisation ->
  a new one for EVERY system from then on, for the rest of the model's life). `refresh` and `drift` are NOT used
  with hlu in 2D.
- "The resistive term (hd) does NOT make it stale by itself" (docstring): no rule on hd.

**(c) Failure** (l. 1152-1158).
- `not ok` with a kept one that HAS converged before (`lu["good"] > 0`, not fresh): `lu = None`, build, one more
  attempt.
- `not ok` with a new one, OR with one that never converged (`not lu["good"]`): `stats["gmres_failures"] += 1`,
  `warnings.warn("compressed Newton system: GMRES did not reach {eta:g} in {its} iterations with a new
  preconditioner; the correction is inexact. Raise krylov_compressed['basis_bytes'] or 'm_max', or widen the near
  field (larger leaf, smaller eta).")`, and the inexact `dc * y` is returned "for Newton's line search to judge".
  No direct solve exists on this path (`linear = "direct"` raises with `compress=`, l. 998).
- Consequence to know (code, not stated): a factorisation whose first solve failed has `good == 0` and is neither
  tired nor refreshed; it is used again for the following systems, and fails again without a new one, until dt
  moves by 30 %. The warning then still says "with a new preconditioner" although it is not new. The test's own
  comment: "at most one per change of step size" (`test_a_gmres_failure_warns_and_does_not_factorise_again`).
- Building fails (`RuntimeError`, `LinAlgError`, `ValueError`: "exactly singular"): nan returned, step rejected
  upstream (l. 1125-1126).
- Counters: `sparse_factorisations` (EVERY build, hlu included), `gmres`, `gmres_failures`, `hlu_factor_s`
  (seconds, hlu), `linear_solves`. `direct_solves` stays 0.

**(d) GMRES.** eta as R1 (1e-6; 1e-10 with a border). `m = min(basis_size(n, 8, basis_bytes=4e8, m_min=60,
m_max=400), n)`. `atol = kc["atol"] * self._rhs_scale` with `atol = 1e-12` and `_rhs_scale = max` over ALL systems
so far of the scaled `|dr rhs|` (l. 1132-1133).

**(e) Cost model.** R2: none. R3 (l. 1194-1198): `ops = M.storage (+ Bxo.storage + Byo.storage if Kc(B) is in
Newton)`; `_hlu_cost = (Ginv.factor_cost + ng * Ginv.solve_work / _hodlr.BLAS3, 2.0 * ops + Ginv.solve_work)` =
(a new factorisation with its Schur solves, one iteration), in multiply-adds; `linalg/hodlr.py:69 BLAS3 = 10.0`,
`factor_cost = factor_work / BLAS3` (l. 602), `solve_work = 2 megabytes 1e6 / 8` (l. 601). Note: 1/10 here, 1/16
(`BLAS3_WEIGHT`) in `linalg.factor` (ALGORITHMS D24).

**(f) Reasons quoted.** Docstring l. 1092-1106: "no restart ... Restarting throws away exactly the directions that
converge slowly"; "the LU is kept while dt stays within 30 % and it has not drifted: its iteration count when new
is the baseline, and it is retired, lazily, once a solve needs more than `drift` (1.6) times that and more than
`refresh` (40)"; "an absolute floor under the residual, relative to the largest right-hand side of the run: on a
plateau the Newton residual collapses and a purely relative target falls below rounding"; "A LU that is new, or has
never converged, and does not converge is a failure ... Factorising the same matrix again could not help, and in
the research code it was most of the cost of a run that was failing for another reason." Comment l. 1140-1144:
"measured at 15 200 unknowns: 349 iterations and 20 s against 528 and 27 s with the lazy rule alone." Measured in
the docstring: "14 iterations per system with the sheet currents, 53 with the near field alone, 135 with the near
field as the research code truncated it, and 6 on the dense path" (block coil, 4560 unknowns, iron and Kc(B)).

**(g) Commits.**
- `2b12869` 2026-11-26 "0.14.0: compressed 2D operators; the research code's near field was a truncation of P, not
  of M": `dt_change=0.3`, `refresh=40`, `drift=1.6`, `basis_bytes`, `_lu_tired`, `_rhs_scale`, `lu["good"]`,
  `sheet_modes`, `gmres_failures`, `atol=1e-12`. "23 671 GMRES iterations against 1173"; "Keeping an entry of M
  only if every element pair it is made of is stored: 135 -> 53"; sheet currents "53 -> 14. Costs 8 (N - ns) ns
  bytes"; "Not the research code's: flexible GMRES without restart on the true residual; a preconditioner that
  never converged is not factorised again"; "Not ported: far-field lumping."
- `d2af049` 2026-11-29 (0.58.0, D29) `pc="hlu"`: `_hlu_eager`, `_hlu_cost`, `1 if self.pc == "hlu" else 3`,
  `always=False`. "2D is factorised on the ELEMENTS ... a factorisation then costs about one iteration and is made
  anew for nearly every Newton system"; iterations per system 2.6 / 3.9-5.4 / 8.1 against 6.8 / 29-45 / 240.
- `74ff121` 2026-11-29 `PC_HLU_FROM = 10000` (D31): "slower at 4560 (1.6 s against 0.7 s ...)".
- `870b41e` 2026-11-30 (0.84.0): `factorize` in the near and sheet preconditioners ("LU: M_near is indefinite").
- `5b8ffc6` 2026-12-26 (0.122.1): the basis rule moved to `linalg.gmres.basis_size`.

**(h) Tests.** `tests/unit/test_em2d_compress.py`: `test_a_compressed_run_matches_the_direct_solve`
(`gmres_failures == 0`, `direct_solves == 0`, `sparse_factorisations <= 3`),
`test_a_quench_on_the_compressed_path_matches_the_dense_one`, `test_a_second_order_run_matches_the_direct_solve`
(`sparse_factorisations` against Euler's + 3), `test_a_field_dependent_run_matches_the_direct_solve`,
`test_a_circuit_run_matches_the_direct_solve`, `test_iron_on_the_compressed_path` (`gmres < 25 linear_solves`),
`test_the_preconditioner_is_exact_where_nothing_is_truncated[sheet_modes]`,
`test_the_sheet_currents_far_field_in_the_preconditioner` (`sheet_bytes` fall-back),
`test_a_gmres_failure_warns_and_does_not_factorise_again` (eta 1e-300, `atol=0`, `m_min = m_max = 1`: one warning
per failure, `sparse_factorisations <= nsteps + nrej + 1`),
`test_a_drifting_preconditioner_is_retired_on_its_iteration_count` (`refresh=1, drift=1.0` costs more
factorisations; default `<= 5`), `test_the_run_report_records_the_compression` (`settings["drift"] == 1.6`).
`tests/unit/test_hodlr.py`: `test_a_2d_run_with_the_hierarchical_preconditioner_matches_the_direct_solve`
(asserts `b._hlu_eager` and `sparse_factorisations <= linear_solves`),
`test_the_iteration_count_does_not_grow_with_the_mesh` (`always=True, sheet_modes=False`),
`test_a_circuit_run_with_the_hierarchical_preconditioner`, `test_the_default_follows_the_size`,
`test_the_run_report_names_the_preconditioner` (`hlu_factor_s`). No test of `dt_change`; none of the
never-converged case beyond the warning test.

### D13: the three equilibrations in this file
| Where | What is equilibrated | Sweeps | Order | Guards |
|---|---|---|---|---|
| `_scaling` l. 902-912 | the border blocks only: group rows x extra columns (`top`), extra rows x group columns (`low`), D | 4 | COLUMNS first (`cq`), then rows (`rq`); the field part is scaled from the diagonal, not swept | `where(cm > 0, cm, 1)`, `initial=0.0` |
| `_hlu_preconditioner` l. 1209-1212 | the whole Schur complement S (groups + border), `nb = ng + nq` | 4 | ROWS first, then columns | `.clip(1e-300)`, `initial=0.0`; LU skipped if `nb == 0` |
| `_sheet_preconditioner` l. 1288-1291 | the dense block S (sheet currents + groups + border), `n2 = ns + ng + nq` | 4 | ROWS first, then columns | `.clip(1e-300)`, no `initial` |
All three divide by the square root of the largest entry; the two Schur LUs ignore `LinAlgWarning`. The scaling of
the field part (`d = 1/sqrt(Mdiag/dt + Dx2T hd)`, group rows to largest entry 1) replaced "three Ruiz passes" in
dbd1be7: "Better conditioned at the bad iterates".

---

## 3. R6 — `Model3D._solve`, dense (L5)

`src/rebco_ai/em3d/model.py:1574-1597`; settings l. 408-412.

**(a) Kept.** `self._lu = sla.lu_factor(self.M / dt + J.toarray())`: dense double LU of an earlier Newton matrix,
no scaling. Nothing else is stored (neither dt nor a count).

**(b) Replaced when.** Direct path (factor + solve at EVERY call, no GMRES): `linear == "direct"`, or `linear ==
"auto"` (default) and `N < linear_auto` (1500), or `_lu is None`. Otherwise after the solve: `not ok or its >
kr["refresh"]` with `krylov = dict(eta=1e-9, m=30, refresh=10)` -> `factor()` AT ONCE, of the current matrix.
**No baseline, no rule on dt** (a new dt shows only as iterations).

**(c) Failure.** `not ok`: the new LU solves the system DIRECTLY (`y = sla.lu_solve(self._lu, rhs)`), l. 1595-1596.
No counter of failures, no warning. A fresh failure cannot occur. Counters: `factorisations`, `gmres`.

**(d) GMRES.** `eta = krylov["eta"] = 1e-9` — the `eta` and `decrease` ARGUMENTS of `_solve` are ignored on the
dense path (the primal-dual `pd_eta`, the network columns' 1e-8 and Eisenstat-Walker apply to the compressed path
only). `m = 30`. `atol = 1e-14 * self._scale + 1e-300`, `_scale` = size of the terms of the residual at the
iterate, set by the Newton loops (l. 1072, 1153, 1275).

**(e) Cost model.** None.

**(f) Reasons.** Docstring: "replaced when GMRES needs more than `krylov["refresh"]` iterations (the research
code's scheme, with the true residual as the stopping test)". Comment l. 408-410: "direct below `linear_auto`
unknowns (no faster at 900) and krylov above (seven times faster at 3100)".

**(g) Commits.** `80e71d7` 2026-11-27 (0.21.0) `krylov = dict(eta=1e-9, m=30, refresh=10)` and the rule.
`9decb52` 2026-11-27 (0.37.0) `linear_auto = 1500`: "Dense models refactorised at every Newton iteration at any
size. Above 1500 unknowns the factorisation is now kept (linear="auto"): 19.0 s -> 2.9 s on the normal-zone case
with 3117 unknowns." (KNOWN_ISSUES 0.37.0: "one factorisation, 158 GMRES iterations for 159 Newton systems".)
`5d810b8` 2026-11-27 (0.24.0) `1e-14 * self._scale`.

**(h) Tests.** `tests/unit/test_em3d_model.py::test_krylov_solve_gives_the_direct_answer` (`linear = "krylov"`
against `"direct"`, fewer factorisations). Nothing tests `refresh = 10` or the failure branch.

---

## 4. R4, R5 — `Model3D._solve_compressed` (L6), `_hlu_factor`

`em3d/model.py:1430-1525`, `_hlu_factor` l. 1527-1572; settings l. 413-431; `pc_factor`, `shift` l. 248-262.

Settings: `krylov_compressed = dict(eta_0=1e-2, eta_max=0.1, eta_min=1e-7, gamma=0.9, m=200, refresh=15, drift=1.6,
dt_change=0.3, floor=1e-13, always=False, ordering=None, patience=1.0)`; with `pc == "hlu"`:
`.update(refresh=0, drift=1.0)` (l. 422-425).

**(a) Kept.** `self._slu = [factorisation, dt, base]`; companions `_lu_cost`, `_it_cost`, `_lu_waste`, `_near_spd`,
`_eta` (the last forcing term), `_op_cost = 3.0 * cop.megabytes() * 1e6 / 8.0`, `_hodlr`.
- near (R4): `A_ = (self.Mn / dt + J).tocsc()`, `Mn` = the near matrix within `pc_factor` sizes with the shifted
  kernel (`pc_factor` 2.0; 1.0 with the needle far field; `shift=True`; `MixedCompressed`: `max(2.0, pc_factor)`).
  `factorize(A_, sparse, spd=not self.nV and self._near_spd)`: dense Cholesky where dense enough and no potential
  V; if it came back as "lu" then `_near_spd = False` for the rest of the model's life ("do not try Cholesky
  again"); sparse route: `ordering == "symmetric"` -> `splu_symmetric(A_)` (scaled, no pivoting; `RuntimeError` ->
  the general one), else `splu(A_, permc_spec = ordering or ("COLAMD" if self.nV else "MMD_AT_PLUS_A"))`. **No
  CHOLMOD**: `factor_work` cannot count it (KNOWN_ISSUES 0.90.0).
- hlu (R5): `self._hodlr.factor(1.0 / dt, sp.csr_matrix(J))`, the compression once per model (`pc_tol`, `pc_leaf`,
  `pc_coords`); sheets only (`NotImplementedError` with `volume=`).

**(b) Replaced when.** `worn = lambda: self._lu_waste >= kr["patience"] * self._lu_cost`.
- before the solve (l. 1488): `_slu is None`; `kr["always"]`; `abs(dt / self._slu[1] - 1.0) > kr["dt_change"]`
  (0.3) **AND** `worn()`.
- baseline (l. 1509-1512): at the first solve with it, `self._slu[2] = max(its, 3)` — set whether or not that solve
  converged; afterwards `self._lu_waste += max(its - base, 0) * self._it_cost`.
- after the solve (l. 1513): `not first_use and (not ok or (its > max(kr["refresh"], kr["drift"] * base) and
  worn()))` -> `factor()` at once, of the CURRENT dt and J ("it has drifted: the next system gets a new one").
  near: `max(15, 1.6 base)`; hlu: `max(0, 1.0 base)`, i.e. any solve above the baseline once worn.
- With `patience = 0` every out-of-date one is replaced ("0 is the rule up to 0.36.0", KNOWN_ISSUES 0.37.0).

**(c) Failure.** Stale (`not first_use and not ok`): `factor()`, solve again from zero, `self._slu[2] = max(its, 3)`
(l. 1515-1518). Still not ok, or a first use that failed: `stats["gmres_failures"] += 1` and
`warnings.warn("Model3D: GMRES did not reach {eta:g} in {m} iterations with a new preconditioner; the Newton
correction is inexact. Widen the near field of the preconditioner (compress=dict(pc_factor=...)) or raise
krylov_compressed['m'].")`; the inexact y is returned. No direct solve, no continuation. Note: a first use that
fails leaves the baseline at `max(its, 3)` = m = 200, so the drift rule cannot fire for that factorisation
(1.6 x 200 > m); only another failure replaces it. Counters: `factorisations`, `gmres`, `gmres_failures`,
`hlu_factor_s`.

**(d) GMRES** (l. 1435-1441, 1492). Forcing by Eisenstat-Walker's second choice unless the caller gives `eta`:
first Newton iteration of a step (`decrease is None or self._eta is None`): `eta_0 = 1e-2`; else `e_new = gamma
decrease^2`, `guard = gamma eta_prev^2`, `eta = clip(max(e_new, guard) if guard > 0.1 else e_new, eta_min = 1e-7,
eta_max = 0.1)`, `gamma = 0.9`. Callers' own: `pd_eta = 1e-4` (primal-dual, l. 1078, 1084, with a second solve
"again, to the tolerance such a step needs", `stats["pd_tight"]`), `1e-8` for the columns of a network border
(l. 1313). **All of these go through the same baseline and waste accounting**: the count "when new" is the count
at whatever tolerance that solve happened to have. `m = 200`. `atol = kr["floor"] * self._scale + 1e-300`, `floor
= 1e-13`. On a device (`self._res`): the Krylov vectors and products there (`xp=`), the preconditioner on the host
(`be.wrap_host`).

**(e) Cost model.** near (l. 1479-1481): `self._lu_cost, nnz_lu = factor_work(lu)`; `self._it_cost = 2.0 * nnz_lu
+ self._op_cost`; `_lu_waste = 0.0`. `factor_work`: SuperLU = sum over pivots of (column of L) x (row of U);
`DenseFactor` = `BLAS3_WEIGHT (n^3/2 Cholesky | n^3 LU)`, nnz = n^2/2. hlu (l. 1570): `_lu_cost =
inv.factor_cost`, `_it_cost = inv.solve_work + self._op_cost`. `patience = 1.0`. "counted, not timed, so that a run
does not depend on the load of the machine".

**(f) Reasons quoted.** l. 1484-1486: "a factorisation that is out of date ... is replaced only once the extra
iterations it has cost add up to the work of a new one (`patience` times it): with a volume conductor a
factorisation costs as much as hundreds of iterations, with sheets alone a few". l. 1490-1491: "the floor of the
residual is the rounding of its terms, which cancel: it scales with them and not with a right-hand side that Newton
has already driven to zero". l. 422-424: "a hierarchical factorisation costs a few iterations: any drift counts".
l. 248-249 (pc reach with needles): "1511 GMRES and a run of 54 s against 1261 and 90 s with 2, for a sixth of
the pairs". `ordering == "symmetric"`: "20 turns of the Pancake3D coil: 11 s against minutes; residual of a solve
2e-2, which is a preconditioner's".

**(g) Commits.**
- `404d1fc` 2026-11-27 (0.23.0): `refresh=15`, `drift=1.6`, `dt_change=0.3`, `eta_0=1e-2`, `max(its, 3)`. "My
  first forcing rule (eta at most 1e-3) cost 2523 GMRES iterations and 20.3 s on that case; the research code's
  measured rule (Eisenstat-Walker's second choice, eta up to 0.1) needs 1350. Adopted, with its rule for replacing
  a factorisation."
- `5d810b8` 2026-11-27 (0.24.0): `floor=1e-13`, `always`. "the compressed GMRES had a floor relative to its own
  right-hand side (1e-14 |rhs|), which is no floor ... It is now 1e-13 of the size of the residual's terms. **A
  first attempt, scaled to the largest right-hand side of the run, moved the AC result by 2e-7 (an overshooting
  iterate has a huge residual) and was dropped.**" (That dropped scaling is exactly R2's `_rhs_scale`.)
- `9ee60ba` 2026-11-27 (0.27.0): `ordering` (COLAMD with contacts, MMD_AT_PLUS_A without).
- `9decb52` 2026-11-27 (0.37.0): `patience`, `_lu_waste`, `_op_cost`. "Compressed models replaced their
  preconditioner whenever the step changed by 30 %. With a volume conductor one factorisation costs 130 GMRES
  iterations: 25 of the 31 s of the current ramp. It is now kept until its extra iterations have cost as much as a
  new one, counted in operations ...: 11.5 s. Strip and cable benchmarks unchanged (same counts)."
- `d2af049` 2026-11-29 (0.58.0): `refresh=0, drift=1.0` for hlu, `_hlu_factor`. "in 3D the iterations ... come from
  the resistive Jacobian moving under a kept factorisation, not from the far field (2.2 against 1.2 per system
  with a new preconditioner every time)".
- `870b41e` 2026-11-30 (0.84.0): `_near_spd`, `factor_work`, `BLAS3_WEIGHT`. "counted honestly the dense
  factorisation looked 5x dearer than SuperLU's while it is 6x faster, so the model refactorised half as often (11
  against 23) and GMRES did 33 % more iterations (3351 against 2517; run 56 s). A BLAS-3 multiply-add now counts
  1/16 (measured rate 32x SuperLU's): 20 factorisations, 2405 GMRES".
- `694b04b` 2026-11-30 (0.93.0): the device path of the solve.

**(h) Tests.** `tests/unit/test_em3d_compress.py`: `test_field_ramp_matches_the_dense_path`,
`test_model_with_far_points_in_inductance_and_field`. `test_em3d_newton.py`:
`test_compressed_solves_have_a_floor_on_a_flat_top`, `test_narrow_elements_and_a_kc_that_falls_in_every_step`.
`test_em3d_windings.py::test_symmetric_factorisation_of_the_preconditioner_gives_the_same_run`
(`krylov_compressed["ordering"]`). `test_hodlr.py::test_a_3d_run_with_the_hierarchical_preconditioner_matches_the_dense_path`
(`gmres < 0.7 x` near: "305 against 646"). `test_em3d_contact.py::test_copper_under_two_filaments_matches_the_research_code[hlu]`.
`test_kernels_needles.py::test_preconditioner_pairs_beyond_the_needle_near_field` (`pc_factor`).
`test_device_resident.py::test_sheet_run_resident_matches_the_cpu_path`. `test_em3d_mixed.py`, `test_em3d_circuit.py`,
`test_em3d_strands.py`, `test_em3d_cables.py`, `test_em3d_galvanic.py`, `test_em3d_field.py` assert
`gmres_failures == 0`. **No test sets or asserts `patience`, `dt_change`, `refresh`, `drift` or `always` in 3D.**

---

## 5. R7 — `StriatedSheet._krylov_step` (L9) and `_pc_share`

`src/rebco_ai/em3d/striated.py:974-1080`; settings l. 657 (`krylov = dict(eta=1e-7, m=200, theta=0.4, forcing=0.3,
eta_max=1e-2)`), l. 672 (`self._lu, self._pc_share = None, 1.0`); callers l. 872 (predictor) and l. 885-898.

**(a) Kept.** `self._lu = [f, dt, base]`; `f` a factorisation of `A_ = model.Mn / dt + Jl` on the N macro unknowns
(`Mn`: the MODEL's near matrix, so its `pc_factor`), `Jl` = the symmetric part of the law's tangent (cells: `Gy^T A
sens0 Gyc + Gs^T A rho_y Gs + Gs^T A Ky sens8 Gsc`; rows: `0.5 (Jr + Jr^T) + ...` with `Jr = Gy^T A sens.matrix(0,0)
Gy - Uw/dt`; plus the `within` term). The preconditioner is block diagonal: that factor on the macro unknowns
(applied as `solve(s1 * v)`) and the IDENTITY times `s2` on the cells' normal field. `factorize(A_, lambda:
splu(A_), spd=True, cholmod=True)`: dense Cholesky, CHOLMOD, or SuperLU. `stats["factor_kind"]`.
`self._pc_share` (rows only, l. 1009-1030): the share of the rows' 2D potential left out; tried from `min(1,
round(last + 0.2, 1))` downward by 0.2 until Cholesky/CHOLMOD succeeds; at 0 the LU; kept in
`stats["pc_potential_share"]`; only where `have_cholmod() or use_dense(N, nnz, 8)`.

**(b) Replaced when.** Before the solve (l. 1039): `_lu is None` or `abs(self._lu[1] / dt - 1.0) > 0.2` (OLD over
new: not the ratio R2 and R4 use; 20 %, a literal, no setting). Baseline (l. 1049-1050): `if fresh: self._lu[2] =
its` — no floor, and set whether or not the solve converged. After a converged solve (l. 1055, 1073-1074): `stale =
not fresh and its > max(60.0, 1.6 * self._lu[2])` -> `factor()` at once, at this state (literals 60 and 1.6).

**(c) Failure** (l. 1056-1079). `not ok`: if not fresh, `factor()` first; then `res = rhs - op(y)`; if `nr >
max(eta nb, atol)` a second `fgmres(op, pre, res, eta * nb / nr, m, atol=atol)`, `y = y + y2`,
`stats["gmres_restarts"] += 1`; if not fresh the baseline becomes `its if ok else m` — the count of the
CONTINUATION, to a looser relative target, not of a whole solve. Still not ok: `stats["gmres_failures"] += 1`,
`warnings.warn("StriatedSheet: GMRES did not reach {eta:g} in 2 x {m} iterations; the Newton correction is
inexact.")`, y returned. A non-finite residual: `ok = False`. This is the only rule with a continuation; it is
written by hand (it predates `fgmres(x0=)` / `fgmres_continued`). Counters: `gmres`, `gmres_restarts`,
`gmres_failures`, `factorisations`, `factor_kind`, `pc_potential_share`, `seconds["factor"]`, `seconds["precond"]`.

**(d) GMRES.** `eta`: Newton iterations `min(max(forcing * tol / f0, krylov["eta"]), krylov["eta_max"])` = between
1e-7 and 1e-2 with `forcing = 0.3` (`forcing = 0` -> always 1e-7); the tangent predictor `min(1e-3, eta_max)`.
`m = 200`. `atol = 1e-13 * nb + 1e-300`, `nb = |rhs|` of THIS system (rows scaled by the residuals' scales s1, s2).
Newton's own tolerance is raised to `max(tol, 30 * krylov["eta"])` on the compressed path. Inside the products the
field tree is opened wider (`theta = 0.4`).

**(e) Cost model.** None (which is why CHOLMOD is allowed here and not in R4).

**(f) Reasons quoted.** l. 1051-1054: "Until 0.119.1 the rule was 60 alone: where a new factorisation itself needs
more than 60 ..., every Newton system paid a factorisation that could not help, 104 of them in 140 steps."
l. 1057-1059: "Until 0.119.1 it started again from zero after a factorisation: the m iterations already done were
thrown away, also where the factorisation was new." l. 1010-1019: "290 to 500 GMRES a step where the definite one
of the step before needed 130 ... With less of the rows' 2D potential taken out it is definite again and good (180
to 190) ... WHY the matrix loses definiteness there is not known". l. 894-896: "Solving every correction to eta =
1e-7 (until 0.113.0) spent about half of the GMRES iterations on digits Newton's own error covers."

**(g) Commits.** `ebe005e` 2026-11-29 (0.75.0): the step, `> 0.2`, `its > 60` ("6.4 GMRES per Newton system, one
factorisation, no failure"). `303328c` 2026-11-30 (0.95.0): `cholmod=True`, `theta`. `af6e918` 2026-12-10
(0.113.0): `forcing=0.3`, `eta_max` ("2174 GMRES iterations against 4613, 240 Newton iterations"). `1a58451`
2026-12-19 (0.119.1): `max(60.0, 1.6 ...)`, the continuation, `_pc_share`, `1e-13 * nb`: "ten plateau steps of 1 s,
1971 GMRES and 2 factorisations against 9748 and 36, no failure against 18, 127 s against 804 s"; "My first
explanation was wrong and is not in the code".

**(h) Tests.** `tests/unit/test_em3d_striated.py::test_compressed_model_gives_the_dense_result`
(`gmres <= 10 newton`, `factorisations <= 2`, `factor_kind`, `forcing = 0` against 0.3: `gmres < 0.8 x`).
`tests/unit/test_em3d_tapecell.py`: `test_sheet_with_rows_compressed_gives_the_dense_result`,
`test_gmres_goes_on_from_where_it_stopped` (`krylov["m"]` = 3: `gmres_restarts > 0`, `gmres_failures == 0`,
`factorisations <= full + restarts`), `test_rows_preconditioner_that_is_not_positive_definite`
(`pc_potential_share` 1.0 and 0.0, kinds "cholesky" and "lu"). No test of the 20 % rule.

---

## 6. R8 — `HeatModel.step` (L20)

`src/rebco_ai/thermal/fem.py:354-476` (the solve l. 403-444); state l. 277-278.

**(a) Kept.** `self._fac` = the `.solve` of `factorize(Jsym, splu, spd=True, cholmod=True)` with `Jsym = (dt K +
diag(Jd))[free][:, free]`, the symmetric part of the heat Jacobian (dense Cholesky, CHOLMOD or SuperLU), and
`self._fac_key = (dt, len(fi))`; `dt` is the EFFECTIVE step (BDF2: `dt (1 + w)/(1 + 2w)`).

**(b) Replaced when.** Taken over at the start of a step only if `reuse` (argument, default True) and
`self._fac_key == key` — exact equality of the float dt and of the NUMBER of free nodes (not of the set). Inside
the Newton loop: `elif its > 25: fac = None` — "converged, but slowly: a new factorisation at the next iteration";
only the local name is cleared, so if that was the step's last iteration `self._fac` survives into the next step
with the same key. `newton == "chord"`: `fac = None` if `r1 > 0.3 r0 or lam < 1.0`. **No baseline.** The literal 25
has no setting.

**(c) Failure.** `not conv and not fresh` ("a stale preconditioner: one attempt with a new one"): a new one, stored,
one more `fgmres`. Then `if not conv`: "the symmetric part is no preconditioner here: factorise the exact Jacobian":
`Jfull = Jsym + dt jac_extra_matrix(T)`, `splu(Jfull).solve(-R)`, `stats["exact_factorisations"] += 1`; that LU is
used once and dropped; the symmetric one stays as `self._fac`. No warning; no count of GMRES failures as such
(`exact_factorisations` is their count). Counters: `factorisations` (symmetric ones only), `gmres`,
`exact_factorisations`, `newton`, `unconverged_steps`.

**(d) GMRES.** `eta = 1e-10`, `m = 60`, `atol = 0.01 * Escale * tol_R` with `Escale = max(max|H_old| 1e-6, dt
sum|F|, 1e-300)`, `tol_R = 1e-12` — an absolute floor "tied to Newton's residual tolerance". All literals.

**(e) Cost model.** None.

**(f) Reasons.** l. 404-405: "the factorisation of the symmetric part is kept from the previous iteration or step
while dt and the free set are unchanged and GMRES still converges quickly with it". Module text: "the Krylov
solve's convergence flag is checked (the research code discarded it) and has an absolute floor; when it fails, the
exact Jacobian is factorised instead".

**(g) Commits.** `598dd1c` 2026-11-26 (0.11.0): `its > 25`, `exact_factorisations`, `_fac_key`, `0.01 * Escale *
tol_R`. "The research code's Newton step discarded GMRES's convergence flag and passed atol=0: both of its own
recorded rules broken in one line. Now the flag is acted on (a stale factorisation is rebuilt once, then the exact
Jacobian is factorised), with an absolute floor tied to Newton's residual tolerance." `7d1ae16` 2026-11-30 (0.90.0,
D40): `cholmod=True`.

**(h) Tests.** `tests/unit/test_thermal.py::test_every_ingredient_at_once_matches_the_old_code` and
`::test_dirichlet_sector_of_an_annulus_and_the_kirchhoff_transform` assert `exact_factorisations == 0`. Nothing
exercises `its > 25`, the retry or the exact Jacobian.

---

## 7. R9, R9d — `VolumeModel._solve_real` (L15)

`src/rebco_ai/em3d/volume.py:671-705`; `_spd_factor` l. 510-524; settings l. 566-574; `run` l. 738-742.

**(a) Kept.** `self._lu = (c, f)`, `c = a0 / dt` of the scheme. Dense (R9d): `sl.lu_factor(c L + R)`. Compressed
(R9): `_spd_factor(R + c Lnear)`: `factorize(A, sparse, spd=all(diag > 0), cholmod=True)`; sparse = scaled
symmetric SuperLU (`splu_symmetric`), the general one where a diagonal entry is not positive. `Lnear`: pairs
within `pc_factor = 0.25` sizes with the shifted kernel. `run` sets `self._lu = None` at its start.

**(b) Replaced when.** Dense: `self._lu[0] != c` (exact). Compressed: `max(c / c_old, c_old / c) > self.refactor`,
`refactor = 3.0`. Since c holds the scheme's coefficient, a change of order at the same dt moves it too (Euler 1,
BDF2 1.5). **No rule on iterations; nothing after a failure.**

**(c) Failure.** `stats["gmres_failures"] += 1`; `warnings.warn("VolumeModel.run: GMRES did not converge in 200
iterations; the step is inexact.")`; `x0 + dx` returned. No new factorisation, no retry, no direct solve. Counters:
`gmres`, `factorisations`, `gmres_failures` (the last two created by `run` with `setdefault`).

**(d) GMRES.** Solves for the CORRECTION to the predictor x0 (`r0 = rhs - A x0`): `eta = self._lin_tol * scale /
|r0|`, `scale = |rhs| + 1e-300`, i.e. the target is `_lin_tol |rhs|`; `_lin_tol = time_tol` if given, else `min(1e-6,
1e-2 * rtol)`. `m = 200` (literal). `atol = 1e-14 * scale`. (Written before `fgmres(x0=)` existed: it is that.)

**(e) Cost model.** None.

**(f) Reasons.** l. 572-574: "1.5 until 0.51.0: 19 factorisations on that case against 7 with 3, for 2 % more
iterations (10: 4, and 8 % more)". l. 568-570: "It was 1e-8 whatever the step tolerance: on RAT-EC's sphere case
(rtol 1e-4) half of the 2887 GMRES iterations bought nothing". `VolumeInductance`: "pc_factor = 0.25 (0.5 before):
a third of the preconditioner's entries for the same GMRES counts ... Below about 0.2 the shifted near field is no
longer positive definite."

**(g) Commits.** `9eaeaf8` 2026-11-27 (0.32.0): the solve. `057d314` 2026-11-28: `_spd_factor` ("A run of the
RAT-EC sphere case refactorises 19 times"). `f4fe16f` 2026-11-28 (0.51.0): `refactor` a setting (1.5). `b64b5fa`
2026-11-28 (0.51.1): `refactor = 3.0`, `time_tol`, `pc_factor` 0.25, the fall-back of the symmetric factorisation.
`694b04b` 2026-11-30: device path.

**(h) Tests.** `tests/unit/test_em3d_volume.py::test_settings_of_the_compressed_time_integration` (`refactor` 3
against 1.5: fewer factorisations, `gmres < 0.75 x`; `pc_factor`), `::test_time_stepping_against_the_exact_modal_solution`
(`gmres_failures == 0`), `::test_compressed_operator_and_a_distant_coil`;
`test_device_resident.py::test_volume_resident_matches_the_cpu_path`.

---

## 8. S-dense, R12 — `StrandDynamics._solve_dense`, `_solve_gmres` (L21)

`src/rebco_ai/em2d/strands.py`: `_solve_dense` l. 651-671, `_solve_gmres` l. 673-723, `_lin` l. 732-738; settings
l. 517-518, 565-569.

**S-dense. (a)** `self._lu = (a, lu_factor(J))`, the full 3N x 3N Jacobian, kept only if `self.linear` (`pc is None
and not callable(tau)`). **(b)** refactorised unless `self.linear and self._lu[0] == a` (exact equality of the
scheme's coefficient); a nonlinear problem refactorises in EVERY Newton iteration. Taken when `ops.compress is None
and self.iron is None and (self.linear or self.N <= self.dense_newton)`, `dense_newton = 300`. **(c)** direct; no
failure handling. **(g)** `fbcc561` 2026-12-18; `dense_newton`: `0fbe791` 2026-12-18.

**R12 (GMRES). (a) Nothing of the preconditioner is kept between solves.** Cached: `self._Kloc` (per cable, the
dense block of the operators inside it) and `self._own_cell` (the 2x2 diagonal blocks of the near field). Built in
every call: `Pb = inv(I - own @ D)` (N 2x2 inverses) and `Pc` = one dense `lu_factor(I - (Kl + own) Dl + a (Kl +
ownc) Tl)` per cable. Rows weighted by `w = [1 (2N), 1/LEN (N)]`. **(b)** — (every solve). **(c)**
`stats["gmres_fail"] += not ok`, then `_lin` raises `RuntimeError("GMRES did not converge within {gmres_m}
iterations at t = {t1:g}; the correction is not used")`. `StrandDynamics.run` lets it pass; `StrandQuench.advance`
(`quench/strands.py:448-452`) catches any RuntimeError of a step and halves the step. **(d)** `eta = gmres_rtol = 1e-11`, `m = gmres_m = 300`, `atol = 0.1 * min(sB, sA / LEN)`
with sB, sA Newton's own tolerances; for the border columns scaled by `max|c| / max|rB|` (l. 782, 864). **(e)**
none. **(f)** docstring: "preconditioned by what is local: each strand's own field equation, and each cable's own
network and magnetisation with the operators inside that cable". (ALGORITHMS R12 quotes "the near field of point
dipoles is not what is stiff; the cable's own network is": that sentence is from the low-temperature session's
table, not in this file.) **(g)** `fbcc561` 2026-12-18 (`gmres_fail`), `591c60e` 2026-12-18 (`_Kloc`,
`gmres_m=300`). **(h)** `tests/unit/test_em2d_strands.py::test_a_stack_dense_compressed_and_with_two_currents_per_cable`,
`test_materials_persistent.py::test_coupled_with_the_strands_by_newton` (`dense_newton` 300 / 0),
`test_roxie_dynamics.py::test_the_yoke_in_the_loop` (`gmres_fail == 0`).

---

## 9. Ln-whole, Ln-blocks (R13) — `Lines._newton`, `_block_solver`, `_reference` (L24)

`src/rebco_ai/thermal/lines.py`: `_block_solver` l. 649-665, `_newton` l. 667-710, `_reference` l. 796-805;
`gmres_rtol = 1e-9` l. 348.

**(a) Kept.** Only inside ONE call of `_newton` (one solve on one space; the space changes between calls):
- without `blocks`: `lu` from `factor_solve(J, -R)` at the first iteration (`splu_symmetric(scale=False,
  pivot=0.01)`, accepted if the solve is finite with residual 1e-8, else `splu`); the later iterations use it as
  preconditioner for the NEW Jacobian.
- with `blocks`: `pre = self._block_solver(J, blocks, z, cache)`: the Jacobian of the first iteration without its
  entries between blocks, ordered block after block and along z, `splu_symmetric(B, scale=False, pivot=0.01)`;
  made "once per solve". Across solves only the PATTERN is kept (`cache["intra"]`, in `terms[2]`).

**(b) Replaced when.** GMRES fails or returns non-finite (`d = None`) -> `lu, d = factor_solve(J, -R)`: a new WHOLE
factorisation that also solves this system directly. With blocks, after one failure `lu is not None` and the rest
of that solve runs as Ln-whole (m = 25). No count, no dt.

**(c) Failure.** As (b); `stats["block_fail"]` (blocks), `stats["lu"]` (whole factorisations), `stats["block_lu"]`,
`stats["gmres"]` (number of GMRES SOLVES with a whole factorisation, not iterations), `stats["gmres_its"]`
(iterations). `RuntimeError("the heat step's Newton iteration left the numbers")` / `("... did not converge")`,
caught by `run` (l. 1099: dt quartered, `rejected`). No warnings.

**(d) GMRES.** `eta = self.gmres_rtol = 1e-9`; `m = 25` (whole) or `120` (blocks); `atol = 1e-12 * max(1.0,
max|R|)`. `_reference`: `eta = 1e-5`, `m = 120`, same floor, a block factorisation made for it alone, `factor_solve`
on failure.

**(e) Cost model.** None.

**(f) Reasons.** `_block_solver`: "line after line inside a block it was four times slower than factorising the
whole matrix". `_newton`: "it stops on the true residual, and its preconditioner may be inexact or in single
precision, which is what a GPU route needs".

**(g) Commits.** `dbb1ae2` 2026-12-19: "Newton factorises once; later iterations use GMRES with that factorisation
(a new one where GMRES fails)" (before: "redone at each of 4.7 Newton iterations per solve"). `572fe5f` 2026-12-19:
`_block_solver`, `block_fail`: "11.0 s -> 8.4 s"; "with joined half-turns in separate blocks a third of the solves
fell back, because a joint is as strong as the copper it joins". `4744784` 2026-12-19: `fgmres`, `m=25`, `m=120`:
"3.5 s -> 3.1 s, fewer fall-backs to the whole factorisation (4 against 7)". `e49c80e` 2026-12-19: symmetric
ordering, `gmres_rtol = 1e-9`.

**(h) Tests.** `tests/unit/test_em2d_strand_quench_z.py::test_the_block_per_cable_solver_gives_the_same_quench`
(`block_lu > 10`, `lu < 0.1 block_lu + 2`). No test names `stats["gmres"]` / `"gmres_its"` of the whole path.

### D30: the two block preconditioners side by side
| | R12 strands | R13 lines |
|---|---|---|
| blocks | one 2x2 per strand + one dense block per cable (index sets `self._zi`, overlapping the strands' 2x2) | one sparse band per block of lines (`self.blocks`, joined through links by `connected_components`) |
| factorisation | `np.linalg.inv` (2x2), `scipy.linalg.lu_factor` (dense) | `splu_symmetric(scale=False, pivot=0.01)` of the block-diagonal matrix in one go |
| kept | no (every solve); the operator blocks cached | within one Newton solve; the pattern cached |
| failure | RuntimeError | the whole matrix |
| eta / m | 1e-11 / 300 | 1e-9 / 120 |

---

## 10. Adjacent, not in the list: R14 — `IronCoupling._newton` (L22), `em2d/strands.py:389-428`

Kept: `state["lu"]`, a factorisation of the iron's Jacobian (`Iron.factorise`). Replaced: `worst > self.stale`
(`stale = 12`: the largest GMRES count of ANY Newton iteration of this solve), then `fe.factorise(Jm)` at the
converged state, `refactored += 1`; `refresh()` by the caller. GMRES `eta = 1e-8`, `m = 60`, `atol = 1e-12 scale /
MU0 sqrt(nf + Nb)`. Failure: `return None` -> the iron's own damped Newton (`full += 1`), `RuntimeError` if that
fails. `chord_max = 12`. Commits `c721e91`, `c6cf861` 2026-12-18 ("one fresh iron solve and 26 factorisations serve
the whole ramp of the LHC dipole"). Test: `test_roxie_dynamics.py::test_the_yoke_in_the_loop`.

---

## 11. D9: what happens after a failed GMRES, in one place

| Rule | Stale failure | Then | Counter | Warning |
|---|---|---|---|---|
| R1 | new single-precision inverse, retry | direct double solve + back-off | `poor_preconditioners`, `direct_solves`, `ill_conditioned` | none |
| R2/R3 | new one, retry (only if it converged before) | inexact correction to Newton | `gmres_failures` | yes |
| R4/R5 | new one at this state, retry from zero | inexact correction | `gmres_failures` | yes |
| R6 | new LU | exact (the LU is the matrix's) | none | none |
| R7 | new one, CONTINUE from the residual | inexact correction | `gmres_restarts`, `gmres_failures` | yes |
| R8 | new one, retry | exact Jacobian, SuperLU | `exact_factorisations` | none |
| R9 | nothing | inexact step | `gmres_failures` | yes |
| R12 | — | RuntimeError (`StrandQuench.advance` halves the step; a plain `run` stops) | `gmres_fail` | none |
| Ln | whole factorisation, direct | exact | `lu`, `block_fail` | none |
| R14 | — | the iron's own Newton | `full` | none |
Names differ: `gmres_failures` (2D, 3D, striated, volume), `gmres_fail` (strands; also `Iron3D`), none (heat, 3D
dense, lines).

---

## 12. Where code and text disagree (found while reading)

1. `VolumeModel._solve_real` docstring (volume.py l. 673): "replaced when c has moved by more than 1.5"; code:
   `self.refactor = 3.0` (already in ALGORITHMS section 8).
2. ALGORITHMS section 4, last paragraph: L15's forcing is "a tenth of the step tolerance"; code and its comment:
   `min(1e-6, 1e-2 * rtol)`, a HUNDREDTH.
3. `thermal/fem.py` module text l. 53 and KNOWN_ISSUES 0.11.0 ("SuperLU only"): the code passes `cholmod=True`
   (since 0.90.0).
4. ALGORITHMS R4: "(dt moved by 30 % or iterations above max(15, 1.6 x when new)) AND the extra iterations have
   cost a factorisation; a failure" — right, but the comment at model.py l. 413-416 still describes the rule
   without `patience`.
5. ALGORITHMS R5 "as R4 with any drift counted": true through `refresh=0, drift=1.0`; in 2D (R3) the same idea is
   written as different code with a different currency (`_hlu_cost`, `hodlr.BLAS3 = 10`) and the irreversible
   `_hlu_eager`, which 3D does not have.
6. R2's warning says "with a new preconditioner" also when the preconditioner is an old one that never converged.
7. `Model3D._solve` (dense) ignores its `eta` and `decrease` arguments; the docstring does not say so.
8. R7's docstring (l. 977-979) says "kept until GMRES needs more than 60 iterations with it and 1.6 times"; it
   omits the 20 % rule on dt, which is in the code (l. 1039).
9. `Lines`: `stats["gmres"]` counts solves, `stats["gmres_its"]` iterations; every other model's `stats["gmres"]`
   counts iterations.
10. ALGORITHMS section 3b line numbers are of 9d191d3 and no longer match (stated there).

---

## 12a. The striated sheet's `rows=` matrix: why it is not positive definite (0.122.46)

The cause is in `ALGORITHMS.md`, section 10, 0.122.46: the preconditioner keeps the rows' screening gain (tangent
less 2D potential, negative where the rows are inductive) and leaves out the dense term that answers it between
tapes, the 3D flux of the rows' moments. **Tried and not better, so that it is not tried again:** the term left
out on the near pattern (dense anyway, still indefinite: 71.8 and 63.7 GMRES per system against 54.9); fixed
shares of the potential below 0.8 (56.7 to 61.2); a partly kept negative part (49.1 to 66.1) or a reversed one
(41 to 47, no reason found). `pc_potential="clip"` (the gain removed station by station where the matrix is not
definite) is 12 to 15 % better on plateaus and cost 19 Newton iterations against 3 on one first step: an option.

### 12b. A Newton loop that tests the update needs the residual's exit too (0.122.55)

Where the linear solver stops at a floor of the residual (GMRES with `atol`, every compressed path), the update it
returns near convergence is the floor's image under the inverse Jacobian, and that can sit above the loop's bound on
the update for ever. The 3D step with a prescribed current has the second exit (`_residual_at_rounding`: below 1e-10
of the size of the residual's own terms); the network's bordered loop was written without it in 0.122.47 and
iterated on after convergence: 27 784 Newton iterations where 52 do (a no-insulation pancake with contacts,
compressed, 5214 unknowns). It needs the compressed operator AND rows whose update is sensitive to the floor
(contacts) together, which no small test had. **Any new Newton loop: both exits, and a test on a compressed case
with contacts.** The bound's margin is thin there (the rows rest at 0.6e-11 to 2.5e-11 of their terms); at 3e-12
the stagnation is back.

## 13. Entries in the documents

### docs/user/KNOWN_ISSUES.md (heading: gist)
- **0.119.1** (l. 228-250): striated `rows=`: three faults — matrix not positive definite (share of the potential,
  0.8 enough each time; needs CHOLMOD on the sparse route), "replaced as soon as GMRES needed more than 60" -> AND
  1.6 x when new, restart from zero -> continuation. Old: 88 ... 2000 GMRES per plateau step, 4 to 5
  factorisations a step.
- **0.113.0** (l. 874): `forcing = 0.3`, `eta_max = 1e-2`; forcing 0 is the old rule.
- **0.95.0** (l. 1448): coarser field tree inside the Krylov products; CHOLMOD for the sheet's preconditioner.
- **0.90.0** (l. 1543): CHOLMOD "**Not** for the 3D sheet model's near preconditioner, whose refactorisation
  schedule counts the factor's work (`factor_work`), which cholespy does not expose".
- **0.84.0** (l. 1662-1668): dense route; `patience` model with `BLAS3_WEIGHT` 1/16: "20 factorisations against 23,
  2405 GMRES against 2517"; the loss moved by 2.6e-4 on a run with Kc(B) fallbacks.
- **0.60.0** (l. 2268): 3D iron: a miss counted and warned (`gmres_fail`).
- **0.58.0** (l. 2316-2332): hlu. "A new factorisation is made for nearly every Newton system in 2D" (0.04 s at
  15 200 unknowns); what is left of the iterations is the Kc(B) term and the iron's term; **NEGATIVE in 3D**: "pays
  in time in one case of three" (pancake 102 s against 48 s; needle tapes 14 s against 7 s).
- **0.55.3** (l. 2645): GMRES can miss 1e-4 in 200 iterations on steps where Kc falls under the state (9 of 2800
  systems; "a preconditioner factorised for an earlier state"); warned, counted, the step converged each time.
- **0.51.1** (l. 2901): volume: `time_tol`, `refactor` 3.
- **0.51.0** (l. 2946): **NEGATIVE** `compress=dict(pc_size="width")` removed after measurement.
- **0.40.0** (l. 3498): `krylov_compressed["ordering"] = "symmetric"`.
- **0.37.0** (l. 3637-3646): `linear = "auto"` (19.0 -> 2.9 s); `patience` ("12 factorisations in the 22 steps of
  the current ramp, 25 of 31 s. Now 11.5 s"; a factorisation = 130 iterations with a volume, 3 with sheets, 18 on a
  cable).
- **0.35.0** (l. 3744): the research code refactorised 76 times on a generic cable, "which it does not do here".
- **0.24.0** (l. 3999): the floor of the compressed 3D GMRES (5 to 15 iterations for nothing without it; the
  primal-dual Newton failed on it).
- **0.19.1** (l. 4095-4101): **OPEN** 45 600 unknowns, short steps from a penetrated state: 13 of 51 systems did
  not reach 1e-6 in 400 iterations; "Cause not investigated"; workaround `m_max = 800`. (Predates hlu.)
- **0.14.0** (l. 4284-4317): wider near field halves the iterations at 3x the cost of a preconditioner; sheet part
  has nothing to act on with one tape per group; "A new preconditioner is built whenever the time step changes by
  more than 30 %"; "Error-driven steps (`lte`) on the compressed path have not been measured";
  `gmres_failures` must be zero; **NEGATIVE, not ported**: "the far-field row-sum lumping of the near part
  (measured in the research code as 2.5 times MORE iterations)".
- **0.11.0** (l. 4433): heat: an unconverged step accepted with a warning; "SuperLU only" (out of date).
- **0.10.0** (l. 4463): circuit systems to 1e-10.
- **0.8.0** (l. 4517-4531): `krylov["eta"]` must not be loosened; `budget` 5 to 200 tested; the counters.

### docs/dev/PERFORMANCE.md
- l. 22 (2026-11-25): `linear = "direct"` as cross-check; 0.7.0 "switched to its stale-LU GMRES" above N 2000.
- l. 66-67 (2026-11-28): **NEGATIVE** the preconditioner's pattern by width on needle stacks: 12 815 to 33 868
  GMRES with failures against 532; with a diagonal shift 2110; a smaller `pc_factor` gives the lean pattern for 620.
- l. 75: the needle far field's preconditioner pairs (`NearField.beyond`).
- l. 852-858 ("Dense factorisation of the near field"): the refresh cost model and `BLAS3_WEIGHT`.
- l. 1300-1320 ("The hierarchical factorisation as preconditioner"): **NEGATIVE / diagnostic**: with `always=True`
  on a stack of 6 tapes the near LU needs 2.2 iterations per system and hlu 1.2; "kept as the rules keep them, 7.0
  and 4.0. The count is the resistive Jacobian moving under a kept factorisation, and Eisenstat-Walker's loose
  tolerances; the far field is one iteration."
- l. 1611 (3D iron compressed): "the `surfT_fast` rule: retire it past 1.6 times its fresh count" (the origin of
  drift 1.6).
- l. 1841-1846 (0.119.1): 127 s against 804 s.
- l. 1880: the yoke ramp with `IronCoupling`.

### docs/dev/PROFILE_2D.md
- l. 94-95: options 1 (explicit inverse) and 2 (refactor less often; **not built**: "update the preconditioner
  only where dE moved").
- l. 136-147: **NEGATIVE** "Option 1 as written loses" (a double-precision inverse costs three factorisations);
  single precision costs one and applies 13x cheaper; the old rule (30 % of dt or above 30 iterations, to 1e-10)
  let a preconditioner live ~20 iterations.

### Parent repository's notes (`../CLAUDE.md`, read-only), the negative results the rules rest on
- "Do not key the preconditioner's staleness on `hd`": 2 % fewer GMRES for 4x the factorisations.
- "The adaptive LU-retirement rule pays for itself ~7x, but only where the conductor is resistive ... A
  preconditioner-staleness rule cannot be judged on a shielded run" (2337 GMRES/step against 14152).
- Far-field lumping: 2.5x more iterations; block diagonal of M: 889 against 76; a uniform coarse space: worse; no
  low-rank correction (rank ~0.18 N).
- "a current LU is never refactored"; "Never discard GMRES's `info`"; "Pass a nonzero `atol` to GMRES, scaled to
  the problem"; eager refactorisation "is a 6 % LOSS once threading is fixed".

---

## 14. What differs between the rules (for the join)

1. **The baseline.** R2/R3 set it at the first CONVERGED solve, floor 3 (1 for hlu), at a FIXED eta. R4/R5 and R7
   set it at the first solve whether it converged or not (a failed first solve gives base = m and switches the
   drift rule off), R7 without a floor and, after a continuation, from the continuation's count; and in R4/R5/R7
   eta varies by five decades between solves (Eisenstat-Walker, `forcing`, `pd_eta`, the network's 1e-8, the
   predictor's 1e-3), so "more iterations than when new" mixes drift with a tighter tolerance. R1 keeps a budget
   of extra iterations instead of a ratio. R6, R8, R9 and the lines have no baseline (10, 25, never, failure).
2. **The absolute floor.** None (R1); 1e-12 x the largest rhs of the run (R2/R3: the scaling that 5d810b8 tried in
   3D and dropped because "an overshooting iterate has a huge residual"); 1e-13 x the size of the residual's terms
   (R4/R5), 1e-14 x the same (R6); 1e-13 x this system's own |rhs| (R7), 1e-14 x |rhs| (R9) — "which is no floor"
   in 5d810b8's words; Newton's energy tolerance (R8); Newton's own tolerances (R12); 1e-12 max(1, |R|) (lines).
3. **When the new one is made, and of which state.** Lazily, at the next system's state (R2/R3 flag, R8); eagerly
   after the solve, at the state just solved (R4/R5, R6, R7, R14); before the solve on dt (R2: 30 %, unconditional,
   new/old; R4: 30 % AND worn; R7: 20 %, old/new; R8: any change, and of the number of free nodes; R9: a factor 3
   in c = a0/dt; R1 and R6: no rule on dt at all).
4. **After a failure.** Seven behaviours (section 11): direct solve with back-off, exact LU, retry from zero then
   inexact, continuation then inexact, inexact at once, raise. Plus R2's "never converged, never replaced" and its
   `good` count, R1's test of a NEW one (`k_ok = 8`, LAPACK's warning), and three names for the counter.
5. **The cost model and what it excludes.** R4/R5 count multiply-adds (`factor_work`, `BLAS3_WEIGHT` 1/16,
   `patience`), which rules out CHOLMOD there; R3 counts in another currency (`hodlr.BLAS3` = 10) and can switch for
   good to a new one per system; R1 counts iterations; R2, R7, R8, R9 have none (and R7, R8, R9 use CHOLMOD). All
   solves feed R4's account, the network's border columns and the primal-dual re-solves included.

Smaller ones: the kept object must carry its scaling (R1, R2/R3: `dr`, `dc`; R7: s1, s2 are of the current system,
not kept); R1 is a single-precision inverse, everything else a double factorisation (`DenseFactor` forms a double
inverse after 4 solves); the device path (R4, R9) needs the preconditioner wrapped on the host; `always` exists in
2D and 3D only; R7's `_pc_share` is a search inside `factor()`, not part of the replacement rule; heat and volume
key on the scheme's effective step, the sheet models on dt.
