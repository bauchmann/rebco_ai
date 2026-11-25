# Profile of the old 2D solver (sc2d), 2026-11-25

Purpose: decide where the 2D port should spend its optimisation effort, and whether C++/CUDA kernels
(DECISIONS D2) pay off in 2D. The 3D solver has its own profile, `../../../docs/PROFILE_3D.md` (2026-10-08),
which already includes a measured comparison with Rat's MLFMM. Rat has no 2D code, so it does not enter here.

## Setup

- Old code at github.com/bauchmann/rebco_ai commit 291f50c, unmodified, run by `profile_2d/prof2d.py` under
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
