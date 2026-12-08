# Profile of the old 2D solver (sc2d), 2026-11-25

Purpose: decide where the 2D port should spend its optimisation effort, and whether C++/CUDA kernels
(DECISIONS D2) pay off in 2D. The 3D solver has its own profile, `../../../docs/PROFILE_3D.md` (2026-10-08),
which already includes a measured comparison with Rat's MLFMM. Rat has no 2D code, so it does not enter here.

## Setup

- Old code at github.com/bauchmann/rebco_ai_archived (private) commit 291f50c, unmodified, run by `profile_2d/prof2d.py` under
  cProfile. Raw output in `profile_2d/`.
- MacBook Pro, Apple M5 Pro (6 performance + 12 efficiency cores), 24 GB. Python 3.15, numpy 2.5 on Apple
  Accelerate, scipy 1.18. Thread counts left at their defaults.
- The lxplus times are the recorded production runs of the same cases (`~/Documents/surfT/results/sc2d/`).
  Their node type and thread count were not recorded, so the Mac/lxplus ratio is indicative only.

## Results

| Case | N | Mac wall | lxplus wall | Result (Mac) | Documented |
|---|---|---|---|---|---|
| PSI stack INS, ne 50 | 250 | 4.4 s | — | 1.3278 mJ/m | 1.3278 |
| PSI stack INS, ne 200 | 1000 | 40 s | 315 s | — | — |
| PSI stack INS, ne 400 | 2000 | 137 s | 529 s | — | — |
| HTS14 `dev_par`: first ramp + 600 s plateau, 3 lines × 20, iron | 4560 | 547 s | 2713 s | ramp 102.92, +plateau 118.48 kJ/m; b3 end −25.84 | 103.02, 118.64; −25.84 |

The HTS14 losses are 0.1 % below the documented run. That run recorded every 10 s, and record times are
breakpoints of the step control (parent CLAUDE.md), so it took more steps; this one recorded twice.

### Where the time goes

Shares of the profiled run time.

| Part | PSI ne 200 (dense solve each Newton) | PSI ne 400 (GMRES + stale dense LU) | HTS14 `dev_par` |
|---|---|---|---|
| Dense LU factorisation / direct solve | 52 % | 11 % | 34 % |
| Applying the dense LU as preconditioner (triangular solves) | — | 48 % | 29 % |
| Dense matrix–vector product in GMRES | — | 16 % | 8 % |
| Assembling the dense Newton matrix, equilibration, array copies | 29 % | 9 % | 17 % |
| Kc(B) Jacobian (dense Ne × Ne) | 7 % | 9 % | 3.5 % |
| Iron FEM-BEM solve | — | — | 3.5 % |
| Material laws, residual, fields, everything else | < 10 % | < 7 % | < 5 % |
| **Operator setup (all kernel integrals)** | **0.2 %** | **0.2 %** | **1 %** |

Counts for `dev_par`: 194 time steps, 1243 Newton iterations, 718 dense factorisations, 15,369 GMRES
iterations (12 per Newton iteration).

### Dense linear algebra on the Mac

| N | LU factorisation | One LU solve | One matvec | Matrix |
|---|---|---|---|---|
| 4560 | 0.24 s | 7.3 ms | 1.1 ms | 0.17 GB |
| 15,200 | 7.6 s | 80 ms | 15 ms | 1.85 GB |

A triangular solve costs 5–7× a matrix–vector product of the same size, although both are O(N²).

### The H-matrix path (`compress=`) on HTS14

Same model, 100 s of ramp, `compress=dict(tol=1e-7)`, `NUMBA_NUM_THREADS=1`:

| | Dense | Compressed |
|---|---|---|
| Wall | 22 s | 182 s |
| GMRES iterations | 263 | 23,671 |
| Factorisations | 25 dense | 2 sparse |
| Peak memory | 2.2 GB | 0.76 GB |
| b3 | −115.157 | −115.157 |

At this size the compressed path is 8× slower. Two causes: its sparse near-field preconditioner needs
~270 GMRES iterations per solve where the dense LU needs 12, and one H-matrix product (four image terms,
1.3 ms each) is slower than a dense BLAS product (1.1 ms). It gives the same answer with a third of the
memory. It was built for the 10⁵-unknown axisymmetric solenoid, where dense is impossible.

*0.14.0 (2026-11-26):* the 270 iterations per solve had a cause, found while porting: the near part of M was a
truncation of P, not of M, and the preconditioner lacked the far field of the sheet currents. With both fixed
the compressed path of this package needs 14 (`PERFORMANCE.md`, `MIGRATION_MAP.md`). Finding 5 below is
revised by that: dense and compressed now cross near 10 000 unknowns, not above 20 000.

## Findings

1. **Kernel evaluation is irrelevant in 2D.** All Green-function integrals together are 0.2–1 % of a run.
   Porting the 2D kernels to C++ or CUDA would gain nothing measurable.
2. **80–90 % of the time is dense linear algebra in the Newton solve**: factorising, triangular solves and
   products with an N × N matrix. It is already running in optimised LAPACK/BLAS.
3. **About 15–30 % is avoidable overhead**: rebuilding the dense Newton matrix from scratch at each
   factorisation, a Python-level equilibration, and array copies (`ravel` alone is 8 % of `dev_par`).
4. **The Mac is 4–8× faster than the recorded lxplus runs.** The 28-hour `conv_n5` run (N = 15,200; 2234
   factorisations, 53,208 GMRES iterations) extrapolates to about 7 hours on the Mac with the code unchanged.
5. **H-matrices do not help at 2D cross-section sizes** (N up to ~2·10⁴). Dense is the right representation
   there; compression is for the very large axisymmetric windings.

## Options for the 2D port, by gain over effort

| # | Change | Expected gain | Effort | Basis |
|---|---|---|---|---|
| 1 | Apply the preconditioner as an explicit inverse (one product instead of two triangular solves) | ~25 % of `dev_par`, ~40 % of PSI ne 400 | small | solve 7.3 ms against product 1.1 ms; costs ~2 extra factorisation-times per refresh, so combine with 2 |
| 2 | Refactor less often: the Jacobian changes by a diagonal in element space, `Dᵀ diag(h dE) D`; update the preconditioner only where dE moved | up to the 34 % factorisation share | medium, needs care | 718 factorisations for 1243 Newton iterations |
| 3 | Remove the assembly and copy overhead | 10–15 % | small | finding 3 |
| 4 | Dense LU and solves on a GPU (CUDA, double precision) | large for N ≳ 10⁴: factorisation is the classic GPU case | medium; lxplus only | not measured. The Mac's GPU cannot do it: Metal has no float64, and these systems need it (rcond ~1e-17) |
| 5 | C++ kernels for 2D | none | — | finding 1 |

Options 1–3 are algorithmic and run everywhere. Together they suggest roughly 2× on the Mac before any GPU
work. Option 4 only matters for the largest 2D models; whether it is worth building should be decided with
a measurement on an lxplus GPU node once 1–3 are in.

## What this means for D2 (Python + C++/CUDA)

- **2D core: stay in Python/NumPy.** The port should reproduce the old results first, then take options 1–3.
  A CUDA dense back-end (CuPy would do, with no C++ of our own) is an optional later step.
- **C++/CUDA belongs to 3D.** `PROFILE_3D.md` found the opposite cost structure there: 45–82 % in the
  matrix–vector product (H-matrix far field plus exact near field), where Rat's GPU MLFMM is the candidate.
  Its CPU build measured 6–10× slower than our stored H-matrix at cable-cell sizes; the GPU benchmark on
  lxplus (step 3 of that document's plan) was never run and is the next measurement to make before Phase 3.
- **The volume eddy-current solver** is the one place where a GPU gain is already measured: RAT-EC ~50×
  faster than `volT` (`MIGRATION_MAP.md`).

**Amendment, 0.14.0 (2026-11-26). Does "no GPU for 2D" still hold?** For kernels, yes: the setup is seconds.
For the solve, the picture has two parts now, neither measured on a GPU:

- *Below about 10⁴ unknowns (dense).* The run is single-precision inverses and double-precision dense products
  (62 % of the HTS14 ramp at 4560 unknowns, `PERFORMANCE.md`; estimated at most of the 89 s at 15 200, where 7
  inverses of a 15 276² matrix and 244 products of 80 ms are done). That is GPU work, and since 0.8.0 the
  inverse no longer needs float64. A CUDA dense back-end (CuPy) would have a window from a few thousand to
  roughly 25 000 unknowns (a 24 GB card), with a gain bounded by the rest of the run (iron, assembly, Python):
  at most 3 at 4560, more above. On the Mac only the inverse could move (Metal has no float64 for the
  products).
- *Above 10⁴ unknowns (compressed).* 80 % of the run is H-matrix products: the cost structure of 3D. A GPU
  product built for 3D would serve large 2D models unchanged; nothing 2D-specific is worth building.
  The iteration count (39 at 15 200, 91 at 45 600) is the other half of the cost and is an algorithmic
  matter (H-matrix LU or a better coarse space), not a hardware one.

## What was built from this (0.8.0, 2026-11-25)

Options 1-3 were taken together, in a different form than the table proposes, because two of its estimates did
not survive measurement.

**What the measurements changed.**

- *Option 1 as written loses.* A double-precision inverse costs about three factorisations (474 ms against
  173 ms at N = 4000), and saves 4.6 ms per GMRES iteration. With the old refresh rule a preconditioner lived
  for ~20 iterations; it would have had to live for 70 to pay for itself.
- *A single-precision inverse costs one double-precision factorisation* (166 ms at N = 4000, 1.0 ms at 500)
  and is applied as one product, 13x cheaper than the two triangular solves (0.4 against 5.4 ms). The scaled
  Newton matrix has a condition number of ~1e3 at a converged state, so the single-precision inverse is good
  to ~5e-4 and GMRES needs 2-3 iterations with a new one.
- *A preconditioner lives far longer than the old rule let it.* The old rule refactored on a 30 % change of
  dt or above 30 iterations, and solved to 1e-10. Kept until it has cost 50 extra iterations, one inverse now
  serves 10-25 Newton iterations: 110 inverses for 2428 Newton iterations on PSI E1, where 0.7.0 factorised
  2426 times.
- *The dense Jacobian is never needed between refreshes.* GMRES applies M, the tangent and the Kc(B) term
  matrix-free; the dense Kc(B) matrix R (three passes over Ne x Ne per Newton iteration) is no longer formed.
- *Assembly (option 3)* is one compiled pass that writes the scaled matrix directly in the precision wanted
  (`em2d/_assemble.py`), and the scaling is computed from the diagonals instead of by three passes over the
  matrix.

**What went wrong on the way, and decides the design.** The first version used left preconditioning and
stopped on |P (b - A y)|, an estimate of the error of the update. On PSI E1 it was right to 11 digits. On E3
(500 A per tape) a slightly different refresh budget gave 3-41 rejected steps and losses off by 1e-5 to 1e-4.
Cause: intermediate Newton iterates far above Kc have scaled condition numbers of 1e9 to 5e13. There a
single-precision inverse is meaningless and a stale one misjudges the error by the ratio of old to new
tangents; GMRES reported six digits in 3-6 iterations on updates that were wrong by 65-110 % of their size, and
Newton stalled on the same state until it ran out of iterations. Refreshing more often made it worse, because
more preconditioners were then built at such iterates. This is the research code's "never discard GMRES's
info" trap in a different coat: the flag was read, but it certified the wrong quantity.

The version that shipped stops on the true residual (flexible GMRES, `linalg/gmres.py`), distrusts a new
preconditioner that LAPACK flags or that needs more than 8 iterations, and solves such systems directly in
double precision. Checked on E1, E3 and E3-NI against a direct solve of every system (3300-3450 solves per
case): the Newton convergence decision was the same in every one of the 400 steps, and at the solves that
declared convergence the update differed from the direct one by at most 3e-3 of the Newton tolerance. Budgets
from 5 to 200 give no rejected step and losses equal to 1e-12.

**A relative residual looser than 1e-6 is not safe.** With 1e-4 or 1e-3 one of the two E3 cases rejects 1-2
steps and its loss moves by 4e-5. The default stays at 1e-6.

**Result** (PSI stack, MacBook Pro M5 Pro, default threads, wall time of the whole run):

| Case | N | 0.7.0 (old algorithm) | 0.8.0 | Speed-up | Loss, relative difference |
|---|---|---|---|---|---|
| E1, insulated | 500 | 6.7 s | 1.19 s | 5.6 | 3e-14 |
| E2, joined | 500 | 6.3 s | 1.11 s | 5.7 | 5e-14 |
| E3, insulated, 500 A per tape | 500 | 19.2 s | 5.0 s | 3.8 | 3e-15 |
| E3, joined | 500 | 18.3 s | 5.7 s | 3.2 | 5e-14 |
| E1, ne 200 | 1000 | 37.5 s | 6.8 s | 5.6 | 5e-14 |
| E1, ne 400 | 2000 | 137 s | 39 s | 3.5 | 3e-14 against `linear = "direct"` (the 0.7.0 loss at ne 400 was not recorded) |
| E1, ne 800, one cycle | 4000 | 582 s | 145 s | 4.0 | 5e-14 |

From N ~ 1000 the run is bound by memory traffic: each GMRES iteration reads M, the two field operators and
the preconditioner once (3.5 N^2 doubles). At N = 1000 the four matrices (8 MB each) no longer stay in cache
together: the four products of one iteration cost 264 us, against 78 us when each is timed in a loop of its
own. At N = 2000 and above a single product is memory-bound already. Stacking the operators into one array
does not help (measured: 253 against 264 us). What would: fewer iterations per solve (5.8 at N = 2000, 7.0 at
4000, against 3.9 at 500), or a GPU (option 4).

**Not measured: HTS14.** The 547 s `dev_par` baseline needs iron, which is not ported. Its matrix is of the
size of the last row; the gain there is an expectation, not a result.

## Newton iterations per step (2026-11-26)

Question: does a kind of mesh make Newton converge faster? Asked because the benchmark's first ramp with every
tape resolved (15 lines per cable x 20 and x 40 elements, compressed) takes 12 to 15 Newton iterations per step
in its first minutes (162 over 13 steps, 75 over 5 steps), and the development mesh (3 x 20) had been quoted
at "about 4". **That comparison was wrong:** 4 is the average over a whole ramp (703 over 194 steps on a 1 x 10
mesh); at the same early stage the development mesh takes 7 to 8.

Measured (`profile_2d/newton_count.py`; 14 T block coil, yoke, Kc(B) in the Jacobian, n = 30, first 100 s in
steps of 10 s, dense, MacBook M5 Pro):

| lines x elements | unknowns | Newton iterations in steps 1 to 10 | loss at 100 s (J/m) |
|---|---|---|---|
| 1 x 20 | 1520 | 3 1 1 1 1 2 2 2 2 2 | 6e-11 |
| 3 x 8 | 1824 | 3 1 1 1 1 2 2 2 2 2 | 0.002 |
| 3 x 20 | 4560 | 3 1 1 1 2 4 8 7 7 7 | 3.35 |
| 5 x 12 | 4560 | 3 1 1 2 2 5 8 7 7 6 | 6.13 |
| 5 x 20 | 7600 | 3 1 2 4 9 9 8 7 8 7 | 9.26 |
| 15 x 2 | 2280 | 3 1 1 2 3 7 7 7 6 6 | 43.5 |
| 15 x 4 | 4560 | 3 1 2 4 9 8 8 7 10 8 | 44.4 |
| 15 x 8 | 9120 | 3 2 5 12 10 9 11 11 13 11 | 48.4 |

On 15 x 4: n = 15, 30, 60 give 6, 8, 12 iterations per step once the count has risen (totals 50, 60, 81);
without the yoke 46 instead of 60; with an exact linear solve (`linear="direct"`) 59 instead of 60; without
grading towards the tape edges 55. On 3 x 20 without grading the count stays at 2 for the whole 100 s.

What it means:

1. **The count is set by the power law, not by the mesh.** A step needs 1 to 3 iterations as long as no
   element carries its critical sheet current, and 7 to 13 once some do. The history of such a step (option
   `history=8`): the residual falls by a factor of about 3 per iteration for three iterations (1.47e-4,
   5.05e-5, 1.58e-5), then quadratically (3.7e-6, 4.1e-7, 7.3e-9, 2.5e-12). The first phase is Newton's
   known behaviour on E ~ K^n from a start above the solution: each iteration lowers K by the factor
   (1 - 1/n), the residual by (1 - 1/n)^n = 1/e. Its length grows with n and with how far the predicted
   start lies above the solution in the worst element; hence 6, 8, 12 for n = 15, 30, 60.
2. **A mesh that needs fewer iterations has not reached that state yet, and its loss shows it.** One line per
   cable, or 3 lines with 8 elements, stay at 2 iterations and report no loss at 100 s; every tape resolved
   reports 44 to 48 J/m, 3 lines 3.4. The coarse mesh is cheaper per step because it does not see the
   penetration of the tape edges, which is the physics of the early ramp. Finer meshes (more lines, more
   elements, grading) reach the critical state earlier and in more elements: more iterations, 8 to 13.
3. **So there is no mesh to recommend for Newton's sake.** Choose the mesh for the result; budget 7 to 15
   Newton iterations per step at n = 30 while the tapes are being penetrated, falling later in a ramp (the
   whole-ramp average on a coarse mesh was 3.6).
4. **The linear solver is not the cause** (exact solves: one iteration fewer in 60), nor the yoke alone.

Tried and dropped: steps longer than Newton's along the Newton direction (doubling up to 16 times while the
residual norm fell by 30 % or more). 60 -> 50 iterations on 15 x 4, 41 -> 35 on 3 x 20, results equal to 1e-12,
no gain in time (each trial costs a residual with a yoke solve). One step length for all elements is held back
by the elements that are not in the slow phase. Not tried: a better predictor for elements at their critical
current, a looser Newton tolerance (1e-8 of the current scale costs the last of the 7 iterations above).

**Correction (2026-11-27): the research code already has a remedy for this, in 3D.** Its hybrid primal-dual
Newton (`striation/pdnewton.py`, `../docs/PROFILE_3D.md` section 4.8) treats exactly the slow elements one by
one: an element above Jc carries its field E as a dual variable and is linearised through the inverse law,
which is flat where the power law is stiff. Measured there: Newton iterations 38 -> 26 and 29 -> 18 on two
magnets' heavy steps, 195 -> 134 on a strip above Ic, unchanged where elements are only mildly above Jc; same
solutions to 1e-7 or better. It was not ported with the 2D solver (the 2D research code did not use it), and
what was said here and to the user, that nothing reduces the Newton count, was wrong. It comes with the 3D
port (`linalg`), after which it can be tried on the 2D sheets.

**Ported and measured in 3D (0.24.0), and the larger finding is about the predictor.** `linalg.pdnewton` is in
and `em3d.Model3D.newton = "pd"` uses it: it pays on heavy steps and with transport current (467 -> 326
iterations at 0.9 Ic) and gains nothing where no element goes far above Kc, the research code's own finding.
But most of the slow phase did not come from Newton at all: **the linear extrapolation that starts a step pushes
the elements at a moving front above Kc**, and the iteration spends 8 of its 14 iterations coming back by 1/e
each. Starting from the fraction of the extrapolation with the smallest residual (1, 1/2, 1/4 or 0) takes the 3D
strip from 172 to 134 iterations (field ramp) and from 732 to 442 (AC), with the same solution. The 2D model
has the same extrapolation, and on this benchmark's development mesh (3 x 20, first ramp and flat top, 194
steps):

| start of a step | Newton iterations | GMRES | factorisations | wall |
|---|---|---|---|---|
| the full extrapolation (to 0.24.0) | 1244 | 10 745 | 148 | 148 s |
| half of it | 936 | 7494 | 95 | 105 s |
| a quarter of it | 971 | 7338 | 92 | |
| none (the last state) | 1084 | 8658 | 113 | 124 s |
| smallest residual among 1, 1/2, 1/4, 0 (**0.25.0**) | 1001 | 8280 | 108 | 125 s |
| smallest residual among 1/2, 1/4, 0 | 935 | 7313 | 91 | 107 s |
| smallest residual among 1/2, 0 | 949 | 7568 | 95 | |
| the same four, the smaller preferred unless 1.5 times worse | 1075 | 8961 | 119 | |
| BDF2 at 20 s: the full extrapolation | 1006 | 10 897 | 279 (42 poor, 93 direct solves) | 184 s |
| BDF2 at 20 s: smallest residual among 1, 1/2, 1/4, 0 | 667 | 6211 | 83 | 90 s |
| BDF2 at 20 s: smallest residual among 1/2, 1/4, 0 | 654 | 6099 | 82 | 84 s |

Ramp loss, total loss and b3 equal in all digits printed within each scheme. (Walls with the finest benchmark
run on 4 threads beside them.)

**Why 1 stays in the list although the lists without it do better here:** at the start of a ramp everything is
below Kc, the problem is linear in time and the full extrapolation is the solution: 11 Newton iterations for 9
steps (and 19 GMRES iterations), against 27 (162) from half of it. The list (1, 1/2, 1/4, 0) is never worse than
the full extrapolation by more than its trials, in any regime tried: shielded start, penetrated ramp, flat top,
AC, transport current, network with free currents, BDF2.

## Which loss book: Euler's, Euler's plus its numerical dissipation, or the trapezoid (2026-11-26)

Implicit Euler's energy identity for a step is

    work of the supply (end-of-step voltage x end-of-step current x dt)
        = change of the magnetic energy + dt x (dissipated power at the end of the step) + Dnum,
    Dnum = 1/2 dx^T M dx   (for one coil 1/2 L dI^2: the magnetic energy of the CHANGE of the currents).

Dnum is what the identity needs to close with all three other terms taken at the END of the step. It is not
a physical quantity, and which of the other terms it "belongs" to depends on the case
(`profile_2d/heat_books.py`; a no-insulation pancake of 5 turns; deviations from converged references):

| case | steps | Euler | Euler + Dnum | trapezoid |
|---|---|---|---|---|
| discharge, terminals open (only the winding can take the energy) | 22 (growth 1.3) | -12.7 % | 0.00 % | +17.3 % |
| | 28 (growth 1.3, finer start) | -7.5 % | 0.00 % | +9.7 % |
| | 97 (growth 1.05) | -2.8 % | 0.00 % | +3.0 % |
| charging through the contacts, 0.8 s | 28 | -0.8 % | +70 % | -1.9 % |
| | 125 | -0.1 % | +21 % | -0.4 % |
| turns in series, current ramp to 0.75 Ic: loss at the end of the ramp | 10 | +2.8 % | +234 % | -14.5 % |
| | 50 | +0.6 % | +47 % | -3.2 % |
| the same, after 1 s of hold | 20 | -1.6 % | +152 % | -2.2 % |

- **Free decay:** the current was higher during the step than at its end, Euler books the end, and Dnum is
  exactly the heat it misses (the field's energy can go nowhere else).
- **Driven by a supply:** the stored energy (1.07 J on the ramp) is 20 times the loss (0.047 J), and Euler's
  book of the supply's WORK is 9.9 % high at 10 steps (4.9 % at 20, 0.5 % at 200). Dnum is that excess: energy
  the supply never delivered. Adding it to the heat multiplies the loss by 3.3.
- **A book from the energy balance** (trapezoid book of the supply's work minus the stored energy) is no
  better than the trapezoid loss book on the ramp (-15.2 %) and as bad as Euler + Dnum after the hold (+151 %).
- **No book is right in every regime, and neither of Euler's two books is reliably the closer one.** On the
  ramp Euler's own book was +2.8 % and the trapezoid book -14.5 %; on the decay -12.7 % and +17.3 %; while
  charging both are low. Where the two differ the steps are too long for the loss; they do not always
  bracket the answer. Why the trapezoid book is low on the ramp has not been investigated.
- **Correction (same day).** The first version of this table gave the trapezoid book on the discharge as
  +0.4 %, +6.3 %, -0.4 %, and the text concluded that the trapezoid book is the one for decays. Those numbers
  were an accident: the terminal current was a function that jumped at the opening, and the book took the
  power just BEFORE the jump as the start of the first step, so half of that step's heat was missing and
  cancelled the book's real excess. With the discharge's own start power it is +17.3 %, +9.7 %, +3.0 %.
  **A terminal current that jumps must be an event of `run_circuit`** (the books are restarted after an
  event), not a discontinuous function; the unit tests that use such a function for a discharge
  (`test_energy_books_of_a_charge_and_a_discharge_close`, 3 %) pass with the help of the same accident.

Consequence for the thermal coupling: its heat source stays Euler's book. Dnum is NOT added: right on a free
decay, wrong by factors whenever a supply is connected, and with a dump resistor there is no telling which part
of it belongs to the winding. On a discharge the remedy is the step size; `Dnum` against the change of the
magnetic energy is the indicator. A second-order, damped time integrator for currents and heat together
(BDF2 or TR-BDF2) is what would reduce all of these at once; it has not been examined.

## A second-order integrator (examined 2026-11-26; built into the solver as `scheme="bdf2"` in 0.17.0)

BDF2 with variable steps, prototyped OUTSIDE the solver (`profile_2d/second_order.py`: a BDF2 step is an
implicit-Euler step of length dt / a0 from a combination of the last two states, so `Model2D.step` and
`step_net` do it unchanged), an Euler step after every corner of the excitation. Same pancake, same
references, same steps for both schemes; books "rectangle" (dt x power at the end of the step) and "trapezoid".

| case | steps | Euler rectangle | Euler trapezoid | BDF2 rectangle | BDF2 trapezoid |
|---|---|---|---|---|---|
| current ramp to 0.75 Ic, loss at the end | 10 | +2.7 % | -14.5 % | +17.9 % | -1.5 % |
| | 20 | +1.4 % | -7.9 % | +9.5 % | -0.3 % |
| | 50 | +0.5 % | -3.3 % | +3.9 % | 0.00 % |
| charging through the contacts | 16 | -2.9 % | -3.0 % | +0.8 % | +0.7 % |
| | 80 | -0.9 % | -0.9 % | +0.2 % | +0.2 % |
| discharge, terminals open | 22 (growth 1.3 from 5 ms) | -12.7 % | +17.3 % | -23.8 % | +4.6 % |
| | 28 (growth 1.3 from 1 ms) | -7.5 % | +9.7 % | -15.6 % | +0.5 % |
| | 97 (growth 1.05) | -2.8 % | +3.0 % | -5.6 % | +0.2 % |
| relaxation in the 1 s after the ramp, uniform steps | 10 | -10.1 % | +21.9 % | -14.1 % | +22.2 % |
| the same, the hold started with 1/20 of the step, growing by 1.3 | 18 | -8.0 % | +0.6 % | -11.2 % | -2.3 % |
| | 28 | -4.4 % | +2.2 % | -7.9 % | -1.3 % |
| | 58 | -1.9 % | +2.1 % | -4.6 % | -0.5 % |

- **BDF2 with the trapezoid book is the closest on the ramp, the charge and the discharge**, by factors of 2
  to 20 at equal steps, and it converges at second order (the ramp: -1.5 %, -0.3 %, 0.00 %).
- **On the relaxation after a corner it is no better than Euler at coarse steps.** Uniform steps are wrong by
  20 % in every scheme: the relaxation is fastest just after the corner and needs short steps there. With
  them BDF2 converges steadily (-2.3, -1.3, -0.5 %); Euler's trapezoid book is closer at the coarsest steps
  (+0.6 %) but does not improve (+2.2, +2.1 %), which says the +0.6 % is a cancellation.
- **BDF2's rectangle book is useless** (the end-of-step power of a second-order state is not a first-order
  integral of it): with BDF2 the trapezoid book is the only one.
- **Cost:** the same number of Newton iterations on the ramp and the charge, fewer on the discharge
  (45 against 64; 471 against 1449 at the finest steps). One more state vector to keep.
- **Not examined, so not known:** BDF2 with the yoke (its reaction potential needs the same two-level
  difference), with Kc(B), with an applied field and lumped inductances; with the thermal coupling (the heat
  source would be the trapezoid of the powers); stability with n = 30 on a real ramp (BDF2 is damped at
  infinity but less than Euler; step ratios must stay below 2.4); what replaces the error estimate of the
  error-driven steps. A one-step alternative (TR-BDF2) would not need the Euler step after corners; not tried.

### In the solver, on the benchmark (0.17.0, 2026-11-27)

`profile_2d/time_scheme.py`: the 14 T block coil's first ramp and 600 s of flat top on the development mesh
(3 lines per cable x 20 elements, 4560 unknowns, yoke, Kc(B) in the Jacobian, n = 30). The RUN started with
a twentieth of the step, growing by 1.3; the flat top continued with the ramp's step. (As first written this
said the flat top started with the short steps. It did not: `dt_plateau[0]` is the first step of a run and a
lower bound afterwards, not a restart at a corner. That is why the flat-top column below gains less than the
ramp column. `dt_corner`, added in 0.19.1, is the restart; the measurement with it follows the table.) Reference: BDF2 with steps of 2.5 s (782 steps): ramp loss
103 417 J/m, with the flat top 119 202 J/m, b3 -27.193 at the end of the ramp and -25.823 at the end of the
flat top; its energy balance closes to 7e-6 and 2e-4 of the loss.

| step | scheme | steps | Newton iterations | ramp loss | loss with flat top | b3 after the flat top |
|---|---|---|---|---|---|---|
| 20 s | implicit Euler | 105 | 1002 | -0.93 % (its own book), -3.00 % (trapezoid) | -1.17 %, -1.23 % | -0.029 units |
| 20 s | BDF2 | 105 | 1007 | -0.11 % | +0.64 % | -0.001 |
| 10 s | implicit Euler | 202 | 1244 | -0.48 %, -1.52 % | -0.61 %, -0.64 % | -0.015 |
| 10 s | BDF2 | 202 | 1244 | -0.02 % | +0.21 % | -0.000 |
| 5 s | implicit Euler | 397 | 1774 | -0.24 %, -0.77 % | -0.32 %, -0.36 % | -0.007 |
| 5 s | BDF2 | 397 | 1766 | 0.00 % | +0.01 % | +0.000 |

- **The same number of Newton iterations at every step size, and BDF2 with steps of 20 s is closer on the
  ramp than implicit Euler with steps of 5 s** (1007 Newton iterations against 1774). On the flat top it
  takes steps of 10 s to beat Euler's 5 s: the relaxation behind the corner again.
- **The reference values of the benchmark (implicit Euler, 10 s) are 0.5 to 0.6 % below the time-converged
  ones on this mesh**: loss 102 924 against 103 417 J/m at the end of the ramp. That is inside the 1 % asked
  of the comparison with GetDP, and it is now known.
- **The energy balance of the BDF2 run tracks its error**: -0.02 %, 0.00 %, 0.00 % of the loss at the end of
  the ramp, -0.77 %, -0.26 %, -0.06 % after the flat top. Implicit Euler's is +5.3 %, +2.6 %, +1.3 %.
- Larger steps cost more Newton iterations each (9.5 per step at 20 s, 6.2 at 10 s, 4.5 at 5 s, 3.5 at
  2.5 s), so halving the step is far from doubling the cost: 1002, 1244, 1774, 2700 iterations.
- Wall times were taken with two other jobs on the machine and are not quoted.

**The same with short first steps on the flat top** (`dt_corner` = a twentieth of the step, growing by 1.3;
uniform steps on the ramp; `time_scheme.py corner=1`, 0.19.1). Reference, BDF2 at 2.5 s with the same rule:
ramp loss 103 417 J/m, with the flat top 119 167 J/m (119 202 with uniform flat-top steps of 2.5 s: 0.03 %
apart), b3 after the flat top -25.822.

| step | scheme | steps | Newton iterations | ramp loss | loss with flat top | b3 after the flat top |
|---|---|---|---|---|---|---|
| 20 s | implicit Euler | 106 | 1004 | -0.93 %, -2.99 % | -1.05 %, -2.05 % | -0.021 units |
| 20 s | BDF2 | 106 | 1006 | -0.11 % | -0.17 % | +0.005 |
| 10 s | implicit Euler | 203 | 1267 | -0.48 %, -1.52 % | -0.55 %, -0.93 % | -0.012 |
| 10 s | BDF2 | 203 | 1258 | -0.02 % | -0.06 % | +0.002 |
| 5 s | implicit Euler | 396 | 1780 | -0.24 %, -0.77 % | -0.28 %, -0.42 % | -0.007 |
| 5 s | BDF2 | 396 | 1774 | 0.00 % | -0.02 % | +0.001 |

(Implicit Euler: its own book, then the trapezoid book.) With the flat top started short, BDF2 at 20 s is
closer than implicit Euler at 5 s on the flat top as well (-0.17 % against -0.28 % and -0.42 %), for 0.57 of
the Newton iterations, and its flat-top loss converges as the ramp loss does (-0.17, -0.06, -0.02 %) where
with uniform flat-top steps it was +0.64, +0.21, +0.01 %. The statement above that the flat top needs steps
of 10 s to beat Euler's 5 s belongs to the uniform flat-top steps of the first measurement.
