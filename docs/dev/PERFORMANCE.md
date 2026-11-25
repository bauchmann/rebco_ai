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
