# Performance record

One row per measured case. Note the machine, the thread count (`NUMBA_NUM_THREADS` and OMP), and
whether the old code ran on the same machine. Timings from shared CI runners or cloud containers are
not comparable (see the parent repo's CLAUDE.md on numba threading).

| Date | Case | Machine | Old code | New code | Speed-up | Notes |
|---|---|---|---|---|---|---|
| 2026-11-25 | PSI stack INS ne 200 (N 1000) | MacBook Pro M5 Pro, default threads | 40 s (lxplus record: 315 s) | — | — | baseline for the port; `PROFILE_2D.md` |
| 2026-11-25 | PSI stack INS ne 400 (N 2000) | same | 137 s (lxplus: 529 s) | — | — | baseline |
| 2026-11-25 | HTS14 `dev_par`, first ramp + plateau (N 4560) | same | 547 s (lxplus: 2713 s) | — | — | baseline; ramp loss 102.92 kJ/m |
| 2026-11-25 | PSI stack E1 INS ne 100 (N 500), 800 steps | same, default threads | 6.9 s | 6.7 s (0.7.0) | 1.0 | faithful port, bit-identical loss; 2426 dense factorisations |
| 2026-11-25 | PSI stack E3 INS ne 100, COMSOL parameters | same | 19.8 s | 19.2 s | 1.0 | 6821 Newton iterations, ill-conditioning warnings |
| 2026-11-25 | PSI stack E1 INS ne 200 (N 1000) | same | 38.5 s | 37.5 s | 1.0 | the 40 s baseline above, re-measured |
| 2026-11-25 | PSI stack E1 INS ne 100 (N 500) | same | 6.9 s | 1.19 s (0.8.0) | 5.6 against 0.7.0 | Newton-Krylov with a kept single-precision inverse (`PROFILE_2D.md`, last section); 110 inverses for 2428 Newton iterations; loss equal to 3e-14 |
| 2026-11-25 | PSI stack E2 NI ne 100 | same | 6.5 s | 1.11 s | 5.7 | |
| 2026-11-25 | PSI stack E3 INS ne 100, COMSOL parameters | same | 19.8 s | 5.0 s | 3.8 | 136 of 6880 systems solved directly (ill-conditioned iterates); no LAPACK warnings any more |
| 2026-11-25 | PSI stack E3 NI ne 100 | same | 18.8 s | 5.7 s | 3.2 | 421 of 6736 systems solved directly |
| 2026-11-25 | PSI stack E1 INS ne 200 (N 1000) | same | 38.5 s | 6.8 s | 5.6 | |
| 2026-11-25 | PSI stack E1 INS ne 400 (N 2000) | same | 137 s | 39 s | 3.5 | memory-bound: 5.8 GMRES iterations per solve, 3.5 N^2 doubles each |
| 2026-11-25 | PSI stack E1 INS ne 800 (N 4000), one cycle | same | not run; 0.7.0: 582 s | 145 s | 4.0 against 0.7.0 | 0.7.0 run from `git archive c81ba53`; loss equal to 5e-14 |
| 2026-11-25 | same cases, `linear = "direct"` | same | — | E1 5.9 s, E3 15.5 s, ne 400 207 s | — | the cross-check path: a dense solve per Newton iteration. Slower than 0.7.0 above N 2000, where 0.7.0 switched to its stale-LU GMRES |

Reproduce a row with `python docs/dev/profile_2d/time_psi.py CASE [krylov|direct]`.

**Caveat on the 2026-11-25 rows at N = 4000.** A video call started on the machine during that afternoon. The
0.8.0 times up to N = 2000 were reproduced several times before and during it and agree. The 0.7.0 time at
N = 4000 (582 s) and the last 0.8.0 time (145 s; 158-164 s for two earlier variants) were each measured once,
during the call but before it loaded the machine visibly. Later the same afternoon the load multiplied every
time by 4-6 (E1: 7.1 s instead of 1.19 s, code unchanged), which shows how much a busy machine can distort a
BLAS-bound run. Treat "4.0" as "about 4"; re-measure both on a quiet machine before quoting it.
