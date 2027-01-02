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
| 2026-11-25 | Axisymmetric double pancake, 10 turns x 50 elements (N 500), ramp to 300 A + hold, 200 steps; setup + run | same, quiet, default threads | 1.87 + 2.68 = 4.6 s | 0.34 + 0.57 = 0.91 s (0.9.0) | 5.0 | loss equal to 1e-14; setup is the ring-kernel matrices |
| 2026-11-25 | same, 20 turns x 50 (N 1000) | same | 7.55 + 17.2 = 24.8 s | 1.23 + 3.63 = 4.9 s | 5.1 | 60 % of the in-field critical current |
| 2026-11-25 | same, 20 turns x 100 (N 2000) | same | 30.3 + 97.3 = 128 s | 4.34 + 27.3 = 31.6 s | 4.0 | 62 of 1672 systems solved directly |
| 2026-11-25 | same, 20 turns x 200 (N 4000) | same | 109 + 644 = 753 s | 15.8 + 350 = 366 s | 2.1 | 619 of 2336 systems solved directly, 11.7 Newton iterations per step: see below |
| 2026-11-25 | same, `Axisymmetric(graded=False)` | same | — | setup 2.04 s (N 500), 8.10 s (N 1000); run unchanged | — | the research code's uniform Gauss order: setup 6x slower |
| 2026-11-25 | same, `linear = "direct"` | same | — | run 1.90 s (N 500), 13.0 s (N 1000) | — | the cross-check path |
| 2026-11-26 | No-insulation double pancake with contact resistance (every turn a free circuit), 10 turns x 50 (N 500): charge, hold, open terminals; 172 steps; setup + run | same, default threads | 1.77 + 2.79 = 4.6 s | 0.37 + 0.83 = 1.2 s (0.10.0) | 3.8 | turn currents equal to 1e-15; `time_circuit.py` |
| 2026-11-26 | same, 20 turns x 50 (N 1000) | same | 7.35 + 16.7 = 24.0 s | 1.26 + 4.97 = 6.2 s | 3.9 | 10 GMRES iterations per Newton system (tolerance 1e-10 for circuit systems), 167 preconditioners |
| 2026-11-26 | same, 20 turns x 100 (N 2000) | same | 31.7 + 102.7 = 134 s | 4.83 + 31.8 = 36.6 s | 3.7 | 12 GMRES iterations per system, 258 preconditioners for 172 steps: the step grows by 1.3 each time, which ages the preconditioner |
| 2026-11-26 | same, N 1000, `linear = "direct"` | same | — | run 12.9 s | — | the cross-check path; currents equal to 1e-15 |
| 2026-11-26 | Heat conduction, copper square 50 x 50 cells (2601 nodes), heated corner, cooled side, 40 steps | same, default threads | 0.38 s | 0.26 s (0.11.0) | 1.5 | Tmax equal to 1e-12; one factorisation for the run, 6 GMRES iterations per Newton system; `time_thermal.py` |
| 2026-11-26 | same, 150 x 150 (22801 nodes) | same | 3.47 s | 2.23 s | 1.6 | |
| 2026-11-26 | same, axisymmetric (r = 30-40 mm) | same | 3.48 s | 2.23 s | 1.6 | same algorithm and the same Newton and factorisation counts as the old code; where the gain comes from was not profiled |
| 2026-11-26 | HTS14 14 T block coil with nonlinear yoke, 3 lines x 20 (N 4560), first 100 s of the ramp, 10 steps; setup + run | same, default threads | 6.2 + 15.9 = 22.1 s | 6.5 + 3.5 = 10.0 s (0.12.0) | 2.2 (run alone 4.5) | loss, B1, b3 equal to 14 digits; the setup is the iron's boundary operators, unchanged; `time_hts14.py` |
| 2026-11-26 | same, `dev_par`: first ramp to 27485 A + 600 s plateau, 194 steps | same | 6.4 + 551.6 = 558 s | 6.9 + 135.7 = 143 s | 3.9 (run alone 4.1) | losses 102923.709199222 and 118478.443487272 J/m, B1 -13.8020328727909 T, b3 -25.8373660959325 in both codes (14 digits); 1244 Newton systems, 148 preconditioners, 8.6 GMRES iterations each; 1439 iron solves with 4562 sparse factorisations. Both runs shared the machine with test runs |
| 2026-11-26 | HTS14 with yoke, 3 lines x 20 (N 4560), first 100 s of the ramp, 10 steps, COMPRESSED (`tol=1e-7`), Kc(B) lagged (the research code's only mode); run | same, quiet; research code with `NUMBA_NUM_THREADS=1` (356 s with numba's default threads) | 114.7 s, 23 671 GMRES | 6.4 s, 1173 GMRES (0.14.0) | 18 | loss equal to 2.5e-11, b3 to 1e-12: the same compressed operators; the gain is the preconditioner (section below). Peak memory 0.73 and 0.75 GB |
| 2026-11-26 | same, Kc(B) in the Newton Jacobian (not possible in the research code's compressed path) | same | — | 7.0 s, 576 GMRES for 41 systems; 5.6 s with `threads=4` | — | against this code's dense path (3.4 s, 2.2 GB): loss 1.5e-6, b3 9e-8 relative, from the ACA tolerance |
| 2026-11-26 | same, near-field preconditioner only (`sheet_modes=False`) | same | — | 22.2 s | — | 53 GMRES per system instead of 14 |
| 2026-11-26 | HTS14 with yoke, 5 lines x 40 (N 15 200), first 50 s, 5 steps, Kc(B) in the Jacobian; setup + run | same, quiet | not run | dense: 63.4 + 89.2 s, 16.7 GB peak. Compressed: 13.7 + 68.0 s, 2.5 GB; 13.6 + 35.3 s with `threads=4` | — | same 35 Newton systems; 39 GMRES per system compressed, 7 dense; loss equal to 6e-7, b3 to 2e-7. Dense: 7 single-precision inverses of 15 276 x 15 276 are most of its run |
| 2026-11-26 | HTS14 with yoke, the benchmark's converged mesh, 15 lines x 40 (N 45 600), first 20 s, 2 steps, compressed, `threads=4`; setup + run | same | not possible (58 GB dense) | 50.1 + 218.5 s, 7.3 GB peak | — | 25 Newton systems, 91 GMRES per system, one preconditioner. About 110 s per step: the whole first ramp would take hours. Not run further |
| 2026-11-27 | HTS14 with yoke, development mesh (N 4560), first ramp and flat top: `scheme="bdf2"` against implicit Euler at equal steps (`profile_2d/time_scheme.py`) | same | implicit Euler only | Newton iterations 1002 / 1244 / 1774 (Euler) against 1007 / 1244 / 1766 (BDF2) at steps of 20 / 10 / 5 s | 1.0 | BDF2 at 20 s is closer on the ramp loss (-0.11 %) than Euler at 5 s (-0.24 % / -0.77 %): the same accuracy for 0.57 of the iterations. Wall times not clean (two other jobs running) and not quoted |
| 2026-11-27 | 3D near-field integrals on triangles, 1e6 pairs of a random mesh (`kernels.tri3d.pair_integrals` against `nearfield_nb.exact_pairs_nb`), 18 numba threads, two other jobs running | same | 76 ms | 82 ms | 0.93 | the same arithmetic; 1e5 pairs cut 4 x 4: 95 against 97 ms; 3000 self terms: 5.3 against 5.2 ms, and 0.4 ms by the closed form |
| 2026-11-27 | 3D dense stream-function model, strip of 1920 triangles (897 unknowns) in a field ramp, 100 steps (`em3d.Model3D` against `surfT.rect_mesh` + `build` + `ramp`); two other jobs running | same | 0.76 + 2.13 s | 0.22 + 2.5 s | 0.9 to 1.1 | setup 3.5x faster (numba near field); the run solves a dense system at every Newton iteration where the old code iterated on a stale factorisation to 1e-5: equal within the noise. With GMRES on a kept factorisation (`linear="krylov"`) 2.4 s. Dense is not the path for large models |
| 2026-11-27 | Point-kernel H-matrix, 30 000 points in a thin slab, tol 1e-7: `linalg.hmat_point.PointHMatrix` against `hmat.HMatrix` (no images) and `hmat_img.ImgHMatrix` (5 periodic images); two other jobs running | same | setup 1.1 s / 2.0 s; product of 3 densities 21 / 19 ms; 495 / 512 MB | setup 0.3 s / 0.4 s; product 15 / 16 ms; 255 / 263 MB | 3.7 / 5 (setup), 1.4 / 1.2 (product) | blocks compressed in parallel threads; a symmetric image set stored once; products equal to 6e-8 and 8e-8 |
| 2026-11-27 | 3D compressed model, flat strip of 12 288 triangles (5921 unknowns) in a field ramp, 20 steps (`docs/dev/profile_3d/time_strip.py`: `Model3D(compress=...)` against `surfT_img.Problem` + `run_waveform`, SuperLU); one other job running | same | 2.1 s set-up + 24.1 s; 150 Newton (primal-dual), 1458 GMRES, 2000 products of 12 ms | 1.5 s + 11.8 s; 172 Newton (primal), 1350 GMRES, 1584 products of 6 ms; 105 MB | 2.0 | max T equal to 2e-10. The product is twice as fast (parallel near field, symmetric storage, threads), the Newton count 15 % higher (no primal-dual Newton yet). Before the research code's forcing rule was adopted the new run took 20.3 s with 2523 GMRES iterations |
| 2026-11-27 | the same strip with the safeguarded start of the Newton iteration and the floor of the linear solves (0.24.0); field ramp of 20 steps, and one period of AC at 0.8 Kc in 50 steps (`time_strip.py wave=ac steps=50`); the finest 2D benchmark run on 4 threads beside it | same | ramp 21.5 s (primal: 156 Newton, 1460 GMRES) and 21.7 s (primal-dual: 150, 1458); AC 91 s (primal: 556 Newton to 1e-7, 6033 GMRES) and 136 s (primal-dual: 565, 9837) | ramp 9.1 s (134 Newton, 965 GMRES, 1180 products); AC 34.0 s (442 Newton to 1e-8, 3850 GMRES); with `newton="pd"` 8.7 s and 35.2 s | 2.4 (ramp), 2.7 (AC) | before: 11.8 s (172 Newton) and 56 s (732). The research code's Newton counts are to a ten times looser tolerance. A new factorisation at every Newton iteration (`always`) halves the GMRES count and gains nothing in time at this size |
| 2026-11-27 | 14 T block-coil benchmark, development mesh 3 x 20 (4560 unknowns, dense, yoke), first ramp and 600 s of flat top, before and after the safeguarded start of the 2D Newton iteration (0.25.0); the finest run on 4 threads beside it | same | not applicable (the research code's 2D solver has the full extrapolation) | Euler at 10 s: 148 s -> 125 s (1244 -> 1001 Newton); BDF2 at 20 s: 184 s -> 90 s (1006 -> 667 Newton) | 1.2 and 2.0 against 0.24.0 | results equal in all digits printed. With BDF2 the full extrapolation also cost 42 poor preconditioners and 93 direct solves |
| 2026-11-27 | 3D field of the sheet currents at the triangle centroids, flat strip of 12 288 and of 57 600 triangles (`docs/dev/profile_3d/time_field.py`: `em3d.field.SheetField` against `bsfield.TreeBS` + `bsnear.NearB`); the finest 2D run on 4 threads beside it | same | set-up 1.3 s and 7.0 s; evaluation 123 ms and 656 ms (opening 0.4) | set-up 1.1 s and 6.2 s; evaluation 7.2 ms and 41 ms at an opening of 0.1 (2.2 ms and 8.8 ms at 0.4); 48 MB and 256 MB | 17 and 16 at four times the tree's resolution; 56 and 75 at equal opening | the same arithmetic. Faster because the near correction is one compiled parallel loop over 18 bytes per pair instead of numpy cross products and three bincounts over 60 bytes per pair, and the tree's moments are built in parallel. At equal opening the two agree to 1.3e-4 (12 288) |
| 2026-11-27 | 3D sheets with resistive contacts: a copper strip under two superconducting filaments, non-matching meshes, field ramp of 10 steps (`docs/dev/profile_3d/time_contact.py`: `Model3D(contacts=..., compress=...)` against `surfT_contact.MultiSheet` + `ramp_multi`), 7168 and 16 128 triangles (10 997 and 24 557 unknowns); the finest 2D run on 4 threads beside it | same | 0.9 + 41.8 s (74 Newton, 1184 GMRES, 20 factorisations) and 2.3 + 168 s (88, 1931, 24) | 1.6 + 9.9 s (68 Newton, 476 GMRES, 6 factorisations) and 3.7 + 33.1 s (69, 570, 6) | 4.2 and 5.1 | max T and the span of V equal to 9 digits. With the column ordering MMD_AT_PLUS_A, which is the better one without contacts, the 7168-triangle run took 115 s: the saddle-point factors fill in. COLAMD is now used whenever there are contacts |
| 2026-11-27 | 3D endless helical cable of three striated tapes with ohmic grooves, 1.25 periods of a transverse AC field in 50 steps (`docs/dev/profile_3d/time_cable.py`: `em3d.cables.helical_tapes` + `Model3D(compress=...)` with 7 periodic images against `cable_mesh.scsc_cable` + `surfT_img.Problem` + `run_waveform`), 3312 and 14 112 triangles; generic dimensions; the finest 2D run on 4 threads beside it | same | 1.4 + 25.4 s (324 Newton, 2727 GMRES) and 5.6 + 251.9 s (368 Newton, 4361 GMRES, 76 factorisations) | 1.3 + 12.9 s (311 Newton, 2134 GMRES) and 6.1 + 71.0 s (380 Newton, 2902 GMRES, 38 factorisations; 278 MB) | 2.0 and 3.5 | loss and max T equal to 8 digits. Before the near-field product ran in parallel at small sizes: 20.6 s at 3312 triangles. A cable is the expensive geometry: long thin triangles make 640 pairs per triangle near, and the far field compresses 4 to 7 times only |
| 2026-11-27 | Volume eddy currents, TEAM 7 on the research code's mesh of 23 174 tetrahedra (18 730 unknowns), frequency domain at 50 and 200 Hz (`docs/dev/profile_3d/team7.py mesh=...` against `striation/team7.py 7 50 200`), same machine | same | set-up 7.4 s; 50 Hz 3.3 s (25 GMRES); 200 Hz 4.8 s (43 GMRES) | set-up 6.4 s; 50 Hz 3.2 s (25 GMRES); 200 Hz 4.6 s (43 GMRES); 344 MB | 1.0 to 1.2 | the same arithmetic and the same answers (power in the plate 4.63 W and 8.919 W in both). A plain port: the levers are the ones of the sheet operator (GPU, leaner far field) |
| 2026-11-27 | SCSC cable benchmark, one pitch with 7 periodic images, 14 112 triangles (6912 unknowns), 1.25 periods at 50 mT and 65.44 Hz in 200 steps (`docs/dev/profile_3d/scsc.py ac B=0.05` against `striation/scsc_ac.py 50 65.44 954100 4 48 15 40`); machine otherwise idle | same | 114 s (695 Newton, 5023 GMRES, 5 factorisations) | 86 s (654 Newton, 4538 GMRES, 4 factorisations); 280 MB; the frequency sweep of 13 points for the time constant 37 s | 1.3 | losses 1.392 and 1.377 mJ/m (the two runs differ in the cable's radius and the groove resistance). Per GMRES iteration 23 against 19 ms: the far-field product, equal in both. The generic cable of the row above, re-timed on the idle machine: 204 s against 58 s, factor 3.5 as before (there the research code refactorises 76 times) |
| 2026-11-27 | Normal zone along a tape, heat conduction coupled to the currents: 4 x 60 mm, 1920 triangles, 150 steps of 20 us (`docs/dev/profile_3d/nzp_tape.py` against `striation/val_nzpv_tape.py f=0.9 dx=0.25 ny=4 dt=2e-5 t_end=3e-3 L=60 hot=16`); machine otherwise idle | same | 2.0 s (1205 unknowns: terminals on the tape's long edges, T only) | 2.9 s (3117 unknowns: electrodes, with psi and V on every node; 1 factorisation, 158 GMRES for 159 Newton systems). 19.0 s before dense models above 1500 unknowns kept their factorisation (`linear="auto"`) | 0.7 | front speed against the line model: -2.8e-5 (research), +1.3e-6 (new). **Slower, for a stated reason:** three unknowns per node instead of one. Terminals on open sheets would remove it; electrodes are what a joint with a block needs |
| 2026-11-27 | A tape soldered on a copper block, quenched by a heater: currents, contact, volume conductor and heat in one run, compressed; 1600 triangles, 4320 tetrahedra, 8310 unknowns, 2025 heat nodes; ramp to 720 A, 40 mJ pulse, to 200 K (`docs/dev/profile_3d/quench_block.py P=20 f=0.9`); machine otherwise idle | same | no counterpart (the research code has no heat with a sheet-volume contact) | 2.2 s set-up + 72 s: 67 steps (12 redone for dT_max), 484 Newton, 3878 GMRES, 164 coupling passes. The recovery at 0.8 Ic with 10 mJ, 60 ms: 34 s | — | the ramp alone (22 steps) took 31 s while an out-of-date preconditioner was replaced at every change of step, 11.5 s since it is kept until it has cost as much as a new one (a factorisation is 2 s here, 130 GMRES iterations: the volume's near field is three-dimensional); the whole run took 4348 Newton iterations on a coarse mesh before the update of shunted elements was measured against their current instead of a Kc at its floor (463 after). Strip and cable rows above re-timed with the new rule: 6.8 s, 27.3 s, 60.4 s, counts unchanged. Not pulled: a narrower near field for the preconditioner (`pc_factor=1`: 8.7 s for the ramp), terminals instead of electrodes |
| 2026-11-27 | FiQuS Pancake3D benchmark: no-insulation double pancake, 2 x 40 turns, charge to 130 A with heat (`docs/dev/profile_3d/pancake3d.py`), 30 x 4 elements per turn: 19 200 triangles, 31 214 unknowns, 13 090 heat nodes; near field 2 sizes; machine otherwise idle | same (24 GB, 18 cores) | the research code on the same mesh, on its 2-core container, with PARDISO: 1.6 h for the ramp (156 steps), 1.45 h for the defect and ramp-down. FiQuS at 60 x 8 on 4 cores of lxplus: 1.5 h (ramp), 3.1 h (0 to 100 s) | set-up 9 s; ramp to 60 s: 163 s (129 steps, 173 Newton, 1663 GMRES, 3 factorisations of 6.6 s); 0 to 100 s with the defect: 477 s (232 steps, 448 Newton, 6021 GMRES, 10 factorisations); 12 GB | about 35 (ramp), not on the same machine | voltage 3.368 mV in both codes, energy 0.5057 against 0.5060 J, temperatures to 1 mK. What made it possible on this mesh: the symmetric factorisation of the preconditioner (the general one had not finished after 8 minutes), a near field of 2 instead of 4 sizes (memory), and no rejected steps. Not a like-for-like timing: other machine, other step control (the research code's error-driven steps, 156 against 129) |
| 2026-11-27 | the same with 8 elements across the tape (30 x 8): 38 400 triangles, 60 022 unknowns, 23 178 heat nodes; near field 1 size | same; the defect case with other work on the machine for part of it | not run by the research code at this mesh (its 60 x 8 run: 43 334 s for 211 steps on 4 threads of lxplus) | set-up 15 s; ramp 663 s (129 steps, 202 Newton, 2370 GMRES, 2 factorisations); 0 to 100 s with the defect 2694 s (232 steps, 450 Newton, 10 500 GMRES, 8 factorisations); 12 GB | — | the remanent field lands on FiQuS's (-22.7 against -21.9 mT; -14.9 on 30 x 4). GMRES per Newton system rises from 10 to 23 with the mesh; the product is the cost (1.3 GB operator). FiQuS's 60 x 8 does not fit in 24 GB: about 250 bytes per near pair during set-up |
| 2026-11-27 | Normal zone along a tape (row above), fed through a terminal on open ends instead of two electrodes (`nzp_tape.py feed=terminal`); machine idle | same | 2.0 s (research code, terminals) | 1.5 s with 723 unknowns (direct solves); 2.7 s with electrodes (3117 unknowns) | 1.3 | the gap of the row above is closed: the same formulation as the research code's, the same front |
| 2026-11-27 | Tape on a copper block, quenched (row above), with the defaults that the convergence study found (0.25 mm along the tape, 1.5 mm in the block, dT_max 2 K, BDF2): 1600 triangles, 1200 tetrahedra; machine idle | same | no counterpart | 63 s, 136 steps (38 redone for dT_max) | — | within 0.3 % of the mesh limit in the time to 200 K. The earlier row's 72 s bought a result 4 % off: implicit Euler, and a block mesh that does not matter (KNOWN_ISSUES 0.41.0) |
| 2026-11-27 | 3D iron alone: a rectangular yoke 300 x 230 x 240 mm with a through hole of 96 x 170 mm in the field of a current loop, structured tetrahedra of 15 and of 10 mm (22 464 tetrahedra / 4264 boundary triangles, and 74 880 / 9760); `docs/dev/profile_3d/time_iron.py h=15|10 old=...`: `em3d.iron.Iron3D` against `striation/iron3d.py` on the same mesh and source; machine otherwise idle | Mac (ARM), both codes | h = 15: set-up 5.16 s, linear solve (mu_r 1000) 0.87 s, nonlinear 3.15 s (9 Newton), field operator at 2000 points 14.3 s. h = 10: 26.3 s, 11.2 s, 49.4 s, 32.3 s | h = 15: 0.75 s, 0.23 s, 1.58 s (8 Newton), 0.58 s. h = 10: 6.45 s, 1.45 s, 12.9 s, 1.31 s | set-up 6.9 and 4.1; linear solve 3.8 and 7.7; nonlinear 2.0 and 3.8; field operator 25 | Where it went: the research code built (points, triangles, 3) arrays in numpy; here the kernels are compiled and assemble row by row. The Newton system first spent 14.5 of 16.5 s eliminating the interior nodes against a dense right-hand side; it is solved by GMRES on the boundary nodes now, preconditioned by the LU of the boundary block (5.4 to 1.1 s per iteration at h = 10). psi agrees with the research code to 1.5e-10 in the linear case; B in the bore differs by 1.4 % / 0.5 %, the research code's central difference of the potential (step 0.25 sqrt(area)) against the analytic gradient here. Not compared: a coupled run (the research coupling lacks the flux through holes, so the two solve different problems). Remaining cost: the dense single-layer factorisation, cubic in the boundary triangles |
| 2026-11-27 | Endless cable of two layers of three striated tapes, opposite helicity, all six tapes joined at the ends; transverse AC field with a transport current, 1.25 periods in 50 steps; 16 704 triangles, 8069 unknowns (`docs/dev/profile_3d/time_cable.py nfil=10 cf=2 layers=3,3 conn=parallel I0=3 steps=40 [old=...]`: `em3d.cables.helical_layers(parallel="all")` + `Model3D(compress=...)` against `corcN.corc_layer_mesh` + `surfT_pc.StrandProblem(connection="parallel")` + `run_strands`); the bridged-sample sweeps started beside the end of the research run | Mac (ARM), both codes | set-up 8.1 s, run 593.2 s (460 Newton, primal-dual; 7650 GMRES, 118 factorisations) | set-up 3.2 s, run 224.1 s (715 Newton, primal; 6470 GMRES, 38 factorisations, 2 steps redone; 441 MB) | 2.6 | loss 41.83 against 41.78 (0.12 %: each code at its own default tolerances and Newton variant; on a small mesh with both tightened they agree to 6e-10), the six tapes' currents to 3e-6. The new code takes 1.55 times the Newton iterations (primal against primal-dual on a heavily driven case) and still wins on the cost per iteration; `model.newton = "pd"` not timed here |
| 2026-11-28 | A long tape on needle elements against the isotropic mesh, field ramp of 20 steps and a hold (`docs/dev/profile_3d/needle_strip.py L=96 nx=16`, `L=384 nx=12`): rows of w / nx at the ends growing by 1.6, the extruded pair rule (`kernels.needles`, `Model3D(pair_rule="extruded")`) | Mac (ARM), other runs beside it | not applicable (the research code has no rule for needles; the method is htsbem's) | 4 x 96 mm: 12 288 isotropic triangles 0.7 + 9.6 s; 704 needles (aspect 69) 0.7 + 0.2 s, loss +0.006 % (classic rule +0.38 %). 4 x 384 mm: 27 648 triangles 1.1 + 10.8 s; 624 needles (aspect 176) 2.3 + 0.2 s, loss -0.010 % (classic +0.49 %) | run 40 to 54 | the rule itself: 0.01 ms (end to end) to 3 ms (a common edge) per pair, as its authors measured; translated pairs computed once: set-up of 12 288 isotropic triangles with the rule 1.0 s instead of 26 s |
| 2026-11-28 | FiQuS Pancake3D benchmark, the charge to 130 A with heat, at FiQuS's 60 x 8 elements per turn: 76 800 triangles, 120 022 unknowns, 46 338 heat nodes; near field 1 size (`docs/dev/profile_3d/pancake3d.py n_az=60 n_z=8 nf=1 t_end=60`) | Mac (ARM, 24 GB), other runs beside it | the research code's run at 60 x 8 was a cluster job; its time is not in the notes | set-up 22 s; run 65 min of computing (129 steps, 212 Newton, 3696 GMRES, 2 factorisations of 848 million entries); peak 15.2 GB | not comparable | the preconditioner's factorisation is 10 of the 15 GB and its two triangular solves are most of a GMRES iteration. Results against FiQuS: KNOWN_ISSUES 0.48.0 |
| 2026-11-28 | FiQuS Pancake3D benchmark against FiQuS itself, the charge to 130 A with heat (0 to 60 s), **on 4 threads** as FiQuS's run had 4 cores (`NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4`, `docs/dev/profile_3d/pancake3d.py n_az=30 n_z=4|8 t_end=60`) | Mac (ARM), other runs beside it | FiQuS (finite elements, thin-shell insulation, CERNGetDP) at 60 x 8 per turn on 4 cores of an lxplus batch node: 5332 s wall (job 655 of the research code's records) | 30 x 4: set-up 15.3 s, run 300 s. 30 x 8: set-up 23.8 s, run 1077 s. 60 x 8 (FiQuS's own mesh along and across the tape) was run on all cores only: 3900 s with other runs beside it (row above) | not like for like: 18 (30 x 4) and 5 (30 x 8) on coarser meshes and another machine; about 1.4 at FiQuS's mesh with more cores | what the comparison can and cannot say: the voltage, energy and temperatures agree at 30 x 4 already (KNOWN_ISSUES 0.48.0), so at the accuracy the benchmark's observables need this code is 5 to 18 times faster; at equal mesh the two are within a factor of 2, and the equal-machine number (60 x 8 on 4 cores of an lxplus batch node) is a cluster job that waits for the job box's first run. FiQuS meshes the air and the insulation's shell as well; its unknown count is not in the notes |
| 2026-11-28 | RAT-EC's sphere verification case (arXiv 2610.21315, Table II: ball of 20 mm, 1.77e-8 ohm m, dB/dt stepping to 2 T/s, to 40 ms, rtol 1e-4) with the volume model on the research code's gmsh meshes (`docs/dev/profile_3d/sphere.py mesh=.../ec3d_sphere_h2|h1.5.npz [dense=1]`), 4 threads | Mac (ARM), **other runs beside it, and before the symmetric factorisation of 0.50.1**: to be measured again on an idle machine | RAT-EC, on an AMD EPYC 9654 node with up to 64 cores and an H200 GPU: S3 (10 240 tetrahedra, 9601 unknowns) assembly 4.4 s, solve 98 s in 231 steps, errors 2.1 % (power) and 0.11 % (time constant); S4 (81 920, 79 361) 264 s + 582 s in 258 steps, 0.6 % and 0.007 % | 18 239 tetrahedra, 16 664 unknowns: set-up 14.6 s, run 281 s in 155 steps (2887 GMRES, 19 factorisations), 0.84 % and 0.17 %. 40 373 tetrahedra, 37 660 unknowns: set-up 33 s, run 1047 s (3074 GMRES, 18 factorisations), 0.48 % and 0.08 %. Dense at 16 664 unknowns: set-up 63 s, run 1566 s (159 factorisations): the compressed path is 5.6 times faster there | per step and unknown this code is SLOWER: 1.8 s per step at 16 664 unknowns and 6.8 s at 37 660, against RAT-EC's 0.42 s at 9601 and 2.3 s at 79 361, on very different hardware (4 laptop threads against 64 cores and a GPU) | where the time goes at 16 664 unknowns: a product is 64 ms (the H-matrix on the centroids 50, the near part 13), a preconditioner solve 12 ms, a factorisation 3.4 s (1.35 s since 0.50.1). The run time grows faster than the unknowns (3.7 times for 2.3 times): the near field and the factorisation's fill. Levers not pulled: the H-matrix tolerance (1e-4 instead of 1e-6: product 44 instead of 61 ms), fewer refactorisations, a GPU product. The errors are smaller than RAT-EC's at equal size because the meshes are gmsh's, not because of the method |
| 2026-11-28 | The preconditioner's pattern on a stack of needle tapes, compressed 3D path with the extruded rule (0.50.1): 6 tapes of 4 x 384 mm, 0.3 mm apart, 2304 triangles, rows up to 55 mm long, field ramp to 50 mT in 10 steps; and 12 tapes of 1.5 m (5760 triangles, rows up to 225 mm). The pattern by the triangles' longest edge (2 and 0.5 sizes) against the pattern by their width, as the htsbem notes advise for needles, 4 threads | Mac (ARM) | not applicable | 6 tapes: edge 2 sizes (default) 0.44 M entries, 532 GMRES, 1.6 s; edge 0.5 sizes 0.09 M, 620, 1.7 s; width 2 sizes 0.04 M: 33 868 with 95 failures (shifted kernel), 12 815 with 14 failures (no shift), 2110 with a diagonal shift that makes it positive definite (relative shift 42), 5.6 s; width 4 sizes 0.09 M: 8558 with 4 failures, 1829 with the diagonal shift. 12 tapes: edge 2 sizes 2.73 M, 498, 4.7 s; edge 0.5 sizes 0.46 M, 662, 4.8 s; width 2 sizes with the diagonal shift 0.12 M, 2511, 15.5 s; 4 sizes 0.32 M, 3038, 19.1 s | the pattern by width: 0.2 to 0.3 | **the option is removed.** On a stack the pattern by width cuts the strong couplings to the needle's own neighbours along its length: the truncated matrix is indefinite (smallest eigenvalue of the scaled matrix -42), and the shift that repairs it is larger than the matrix. The lean pattern that works is the same rule with a smaller factor: `compress=dict(pc_factor=0.5)` has a fifth of the entries for 16 to 33 % more iterations. The set-up, not the solve, is the cost on needles: 15 s and 86 s here, the extruded rule on every near pair |
| 2026-11-28 | RAT-EC's sphere case again, with the settings of 0.51.1 (linear solves at rtol / 100 instead of 1e-8, the preconditioner renewed at a step ratio of 3 instead of 1.5 and factorised as a symmetric matrix, H-matrix tolerance 1e-5 instead of 1e-6, preconditioner within 0.25 instead of 0.5 sizes): `docs/dev/profile_3d/sphere.py mesh=.../ec3d_sphere_h2|h1.5|h1.2.npz`, 4 threads | Mac (ARM), idle but for one test run during the first mesh | RAT-EC (64 cores of an EPYC 9654 and an H200): 9601 unknowns 4.4 + 98 s (231 steps), 2.1 % and 0.11 %; 79 361 unknowns 264 + 582 s (258 steps), 0.6 % and 0.007 %. This code before 0.50.1: 281 s at 16 664 unknowns, 1047 s at 37 660 | 16 664 unknowns: set-up 13 s, run 86 s (66 s undisturbed with tolerance 1e-4), 155 steps, 1503 GMRES, 7 factorisations, 472 MB; errors 0.84 % (power) and 0.17 % (time constant). 37 660: 33 + 255 s, 1479 GMRES, 1.4 GB; 0.48 % and 0.08 %. 73 877 (78 196 tetrahedra): 64 + 596 s, 153 steps, 1416 GMRES, 3.2 GB; 0.31 % and 0.05 % | against the settings before: 3.3 at 16 664 unknowns, 4.1 at 37 660. Against RAT-EC at its finest mesh: the same solve time and a quarter of the assembly, on 4 laptop threads against 64 cores and a GPU | what each setting bought at 16 664 unknowns (run time, GMRES, factorisations): symmetric factorisation 281 -> 221 s; linear tolerance 1e-8 -> 1e-6: 134 s, 2887 -> 1511; step ratio 1.5 -> 3: 112 s, 19 -> 7 factorisations; H-matrix 1e-6 -> 1e-4: 83 s; preconditioner 0.5 -> 0.25 sizes: 66 s, 1494. Not taken: a linear tolerance of rtol / 10 (50 s, 1056; the power at 40 ms moves in the fifth digit), a step ratio of 10 (71 s). The dissipated energy stayed within 1.5e-7 over all of them. GMRES per step does not grow with the mesh (9.7, 9.5, 9.3); the run time goes as N^1.3. On 8 threads instead of 4: 8.6 + 62 s at 16 664 unknowns and 42 + 435 s at 73 877 (1.4 times faster for twice the threads: the product is bound by memory, the factorisation and its solves are serial). The time-constant error is larger than RAT-EC's at equal size (0.05 % against 0.007 %), the power error smaller (0.31 % against 0.6 %): different meshes and step controls; which of the two, not looked into |
| 2026-11-28 | TEAM 7 at 50 Hz as RAT-EC runs it, in the time domain: the coil current sin(2 pi f t) from rest, five periods, at most 1 / (100 f) per step, rtol 1e-4 (`docs/dev/profile_3d/team7.py mesh=.../ec3d_team7_h7|h5.npz tol=1e-5 transient=5`), settings of 0.51.1, 4 threads; and the same answer from the frequency domain | Mac (ARM), idle | RAT-EC (arXiv 2610.21315, Tables IV and VI; 64 cores and an H200): M1, 4901 unknowns: 586 steps in 2.4 min; M2, 51 989: 772 steps in 8.6 min (0.5 s per step, 23 GMRES per step); M3, 175 249: 718 steps in 25.6 min (1.8 s per step, 25) | 18 730 unknowns: set-up 17 s; time domain 912 s, 1535 steps, 0.59 s per step, 16.5 GMRES per step, 4 factorisations; the mean power of the last period is +0.03 % from the frequency domain's. 48 340 unknowns: set-up 44 s; 2957 s, 1534 steps, 1.93 s per step, 17.0 GMRES per step; +0.16 %. **Frequency domain, the same periodic state without the swing-in: 1.9 s and 6.3 s** (25 and 26 GMRES) | time domain against RAT-EC's M2 at about the same size: 0.17 (5.7 times slower: twice the steps, and 2.9 times per step on the average of the run, 1.93 s against 0.67 s; against the 0.5 s RAT-EC quotes for its periodic regime, 3.9). Frequency domain against the same: 80 | where the time-domain run loses: (1) **twice the steps**: the step control holds the state to rtol with a second-order scheme, 307 steps per period where the cap of 100 per period would do for RAT-EC's IDA (variable order up to 5); with rtol 1e-3 the estimate allows about 80 per period (not run). (2) 17 GMRES per step against 9.5 on the ball: the steps are short, so the inductance dominates the system and the preconditioner, R plus the near field within a quarter of a size, covers less of it. (3) the product itself, on 4 threads against 64 cores and a GPU. **Run since, 18 730 unknowns with rtol 1e-3: 381 s, 516 steps (the cap of 100 per period binds), 21.4 GMRES per step, the mean power of the last period +0.06 % from the frequency domain's: 2.4 times faster than rtol 1e-4 for the same power to the digits that matter.** rtol here is close to a bound on the state's error (the estimate is first order), not the local tolerance of a variable-order integrator: RAT-EC's 1e-5 and this 1e-3 are not the same quantity. For a sinusoidal excitation the frequency domain is the tool; the time domain is for ramps and nonlinear laws |
| 2026-11-28 | Set-up of the compressed 3D operator with the extruded (needle) rule: 12 tapes of 4 mm x 1.5 m, 0.3 mm apart, 5760 triangles in rows up to 225 mm long, 16.8 million near pairs (2914 per triangle: the near radius follows the longest edge, so half of all pairs are near), 4 threads | Mac (ARM) | 0.50.1: 86 to 89 s | 40 s; the run after it 4 to 7 s, the same loss (1.104624e-02) and 498 GMRES | 2.2 | where the 88 s went: 27 s sorting the 15 coordinates of every pair to find the translated ones (now a hash per pair: the copies are still compared with what they copy), 12 s the needle rule on the 1.0 million distinct pairs (6.8 %; 12 us a pair), 7 s a general rule for every pair whose result the needle rule then replaced (now only for the pairs that take it), and translates not found across the row ranges of 300 000 pairs (now 2 million with this rule). **What is left is structural:** nine near pairs in ten are near only because a needle is long. A far field that knows the needle (entries by a few Gauss points along both long axes, clusters by the elements' boxes instead of their centroids) would leave about 600 near pairs per needle, those that overlap along the length: not built (ROADMAP, list of 2026-11-28, B) |
| 2026-11-28 | **On an lxplus batch node, through the job box:** RAT-EC's sphere case at 73 877 unknowns on 8 cores (`sphere.py mesh=ec3d_sphere_h1.2.npz`, 0.51.1 defaults; job `sphere_h1.2_8c`, node b9p17p5877) | HTCondor at CERN, 8 cores | RAT-EC on its node (64 cores of an EPYC 9654 and an H200), 79 361 unknowns: 264 + 582 s | set-up 115 s, run 1493 s; 153 steps, 1416 GMRES, 7 factorisations; errors 0.305 % and 0.046 %: the same steps, iterations and errors as on the Mac to every printed digit | against the Mac on 8 threads (42 + 435 s): 0.3. Against RAT-EC's published solve: 0.39, on 8 cores against 64 and a GPU | **a batch core is 3.4 times slower than a core of the laptop for this code** (set-up 2.7, run 3.4; TEAM 7's frequency solve on 4 cores 3.8: 23.7 s against 6.3 s). Every time measured on the Mac in this file has to be read with that factor before it is set against a time from lxplus, FiQuS's included. The first test job had already shown that the results are the same across the two architectures |
| 2026-11-28 | TEAM 7 in the time domain again (18 730 unknowns, five periods of 50 Hz from rest, at most T / 100 per step, 4 threads) with the third-order scheme and the step tolerance relative to the run's largest state (0.53.1): `team7.py mesh=.../ec3d_team7_h7.npz tol=1e-5 transient=5 rtol=1e-4 scheme=bdf3` | Mac (ARM), idle | 0.51.1, BDF2 at rtol 1e-4: 912 s, 1535 steps | BDF3 at rtol 1e-4: 293 s, 515 steps (the cap of 100 per period binds), 16 GMRES per step; the mean power of exactly the last period -0.03 % from the frequency domain's. BDF2 at rtol 1e-4 with the new tolerance: 687 s, 1174 steps. BDF2 at rtol 1e-3: 379 s, 511 steps, 21 GMRES per step, +0.02 % | 3.1 against 0.51.1 at the same tolerance | on a ball against the exact periodic state, exactly one period: BDF3 at 105 steps per period is +0.007 % in the mean power, BDF2 +0.15 % at 104 and +0.04 % at 247. **The 'mean power of the last period' in the rows above was taken over a window that began at the first step after the period's start, up to 0.8 % of a period late: its third digit means nothing there** (the script now lands a step on the period's start). Against RAT-EC's 772 steps at about this accuracy: fewer steps now; per step it stays about 3 times slower on 4 laptop threads than RAT-EC on 64 cores and a GPU (1.9 s against 0.67 s at 50 000 unknowns) |
| 2026-11-28 | **On lxplus batch nodes, through the job box:** TEAM 7 in the time domain, 48 340 unknowns, five periods, BDF2 at rtol 1e-3, 4 cores (job `team7_h5_4c`, code 1a57938: before the third-order scheme) | HTCondor at CERN, 4 cores | RAT-EC's M2 on its node (51 989 unknowns, 64 cores and an H200): 516 s in 772 steps | set-up 111 s; frequency domain 23.7 s (50 Hz) and 29.0 s (200 Hz); time domain 3441 s, 516 steps, 6.67 s per step, 21.2 GMRES per step | against RAT-EC's node: 0.15 (6.7 times slower) | per step 3.5 times the laptop's (1.93 s at 17 GMRES; here 21 at the looser tolerance). The frequency domain gives the same periodic state in 24 s on the same 4 cores: 21 times faster than RAT-EC's transient on its node |
| 2026-11-28 | SCSC cable WITH bridges every 21 mm (period of 3 pitches, 42 924 triangles, 21 024 unknowns), magnetisation loss per cycle at 65.44 Hz, 200 steps per 1.25 periods, compressed (`scsc.py ac B=0.05|0.02 bridges=21`; jobs `scsc_bridged21_*`) | HTCondor at CERN, 8 cores | the research code ran a bridged sample over three pitches at 60 444 triangles in 14 973 s (its notes; other mesh, other machine) | 50 mT: set-up 16 s, run 1018 s (765 Newton, 5983 GMRES, 29 factorisations), loss 1.830e-3 J/m. 20 mT: set-up 31 s, run 1273 s (710 Newton, 5497 GMRES, 5 factorisations), loss 2.876e-4 J/m | not comparable | the first loss runs of a bridged sample with this code. Against the reading of the measurement of the sample WITHOUT bridges (the only loss curve read from the source): +42 % at 50 mT, +11 % at 20 mT. No measured loss of the bridged samples is in the benchmark's data, so these are predictions, not a comparison (KNOWN_ISSUES 0.53.1) |
| 2026-11-28 | The needle far field's preconditioner (0.55.1): the pairs within its reach that are not near by width, with the far field's value (`NearField.beyond`). Stacks of 4 mm tapes 0.3 mm apart on `graded_nodes`, field ramp in 10 steps, 4 threads (scratch scripts; the cases: 24 tapes of 14 m with 6 and with 12 elements across, 12 tapes of 1.5 m with 12) | Mac (ARM) | 24 x 14 m, 6 across (10 944 triangles), needle far field before the change: 2705 GMRES, 22 factorisations, run 41.8 s. 24 x 14 m, 12 across (24 192 triangles), point far field: set-up 701 s, 12 185 near pairs per triangle, 3.7 GB, 1424 GMRES, run 248 s | 6 across: 574 GMRES, 4 factorisations, 9.2 s with reach 2; 690 and 7.3 s with reach 1; 1313 and 12.6 s with reach 0.5. 12 across: reach 2: set-up 395 s, 1987 near pairs per triangle, 0.8 GB, 1261 GMRES, run 90 s; reach 1 (the default now): set-up 316 s, 1511 GMRES, run 54 s. 12 tapes of 1.5 m: 797 GMRES, 10.6 s (reach 2), 784 and 6.1 s (reach 1) | 6 across: 4.7 in GMRES, 4.5 to 5.7 in the run. 12 across against the point far field: set-up 2.2, memory 4.5, run 4.6 | the same loss to 7 digits before and after, and to 3e-6 against the point far field. Small stacks (6 tapes of 3 m) show no difference between before and after: the lost pairs matter once a row's needles are much longer than the stack is wide. The 9656 iterations recorded in the afternoon were this defect. Not solved: the set-up's memory (peak 5.9 GB of the process at 24 192 triangles, the operator 0.8 GB): candidates by the centroids' distance. Disturbed timings: a test suite ran beside the 12-across point and reach-2 runs |
| 2026-11-28 | **The first whole runs with the far field on a GPU** (`compress=dict(device="gpu")`, 0.55.0), through the job box, each beside a CPU twin of the same code submitted at the same minute: RAT-EC's sphere at 73 877 unknowns (`sphere.py mesh=ec3d_sphere_h1.2.npz [device=gpu]`, 8 cores; jobs `sphere_h1.2_gpu`, `sphere_h1.2_8c_v055`) and the SCSC cable's loss at 50 mT, 14 112 triangles (`scsc.py ac B=0.05 [device=gpu]`, 4 cores; jobs `scsc_B0.05_gpu`, `scsc_B0.05_4c`) | HTCondor at CERN: a GPU node (b9g57n0024, b9g47n2007; the first test's was an H100 NVL) against CPU nodes (b9p19p2108, b9p09p2759) | CPU twin. Sphere: set-up 110.9 s, run 1319.6 s. SCSC: set-up 19.9 s, run 617 s | GPU. Sphere: set-up 119.9 s, run 605.5 s. SCSC: set-up 23.0 s, run 426 s. The same run in both: sphere 150 steps, 1320 GMRES, 7 factorisations, errors 0.305 % and 0.045 %; SCSC 200 steps, 654 Newton, 4538 GMRES, loss 1.3765e-3 J/m | run: sphere 2.18, SCSC 1.45 (with the set-up 1.97 and 1.42) | **Against RAT-EC's published sphere run** (79 361 unknowns, 64 cores of an EPYC 9654 and an H200: 264 + 582 s): 120 + 606 s here at 73 877 unknowns on 8 cores and a GPU. The same time, for the first time. The profile on the laptop had promised 2.7 for both from a far field ten times faster: the sphere gets most of it, the cable half. The cable's operator is small (280 MB against 3.2 GB): its blocks are small and many, the product on the device is far from the 17.7 of the 80 000-point test, and every product carries a transfer. The two nodes of a pair are not the same CPU (the GPU nodes' cores are not the batch nodes'), so the factor is of the two machines as HTCondor gives them, not of the device alone. The queue for a GPU machine was 11 to 15 minutes this time (3 h 56 min for the first test in the afternoon). **TEAM 7 in the time domain** (48 340 unknowns, five periods, rtol 1e-3, 4 cores; jobs `team7_h5_gpu`, `team7_h5_4c_v055`): 1714 s with the GPU against 4917 s for the twin, both 511 steps and 21.3 GMRES per step: **2.87**. (The afternoon's run of older code on another batch node took 3441 s for 516 steps: batch nodes differ by that much, which is why each GPU run has a twin of the same minute.) RAT-EC publishes 8.6 min at 51 989 unknowns with 772 steps: 0.67 s per step against 3.35 s here. Against the first cluster run of the sphere in the afternoon (0.51.1, 8 cores: 115 + 1493 s) the CPU run is 1.13 times faster: the near-field product threaded in 0.54.3 |
| 2026-11-28 | A far field that knows the needle (`compress=dict(needle_far=10)`, 0.54.0) against the point far field, extruded rule, on stacks of needle tapes 0.3 mm apart, field ramp in 10 steps, 4 threads: 6 tapes of 0.384 m (2304 triangles) and 12 tapes of 1.5 m (5760 triangles, rows up to 225 mm) | Mac (ARM) | point far field (0.53.0): 6 tapes: set-up 6.0 s, 1246 near pairs per triangle, 39 MB, run 1.7 s, 532 GMRES. 12 tapes: set-up 38 to 40 s, 2914 near pairs per triangle, 220 MB, run 4.1 s, 498 GMRES | 6 tapes: set-up 3.1 s, 469 near pairs per triangle, 17 MB, run 1.5 s, 588 GMRES. 12 tapes: set-up 11.4 s, 762 near pairs per triangle, 77 MB, run 2.2 s, 581 GMRES; the same loss to 1e-6 | set-up 3.4, memory 2.9, run 1.9 on the 12 tapes (set-up 7.7 against the 88 s of 0.50.1) | accuracy against the matrix with EVERY pair integrated exactly (6 tapes): the point far field with its near field of 4 lengths 2.9e-7 in the operator and +2.5e-7 in the loss; the needle far field with needles near within 4 widths 6.9e-5 and -2.6e-5 (the width that points on the median ignore), within 8 widths 5.8e-7 and +7e-9: 8 widths is the rule. The number of points per needle does not matter from 6 on. 15 % more GMRES iterations: the preconditioner holds the near pairs only. **At 24 tapes of 14 m (15 360 triangles, rows up to 2.4 m, aspect 4700) the solve pays for it:** point far field: set-up 332 s, 7798 near pairs per triangle, 1.5 GB, run 40 s (90 Newton, 682 GMRES); needle far field: set-up 120 s, 1416 pairs, 365 MB, run 132 s (310 Newton, 9656 GMRES, none failed), the loss the same to 1.4e-6. In all 252 s against 373 s and a quarter of the memory, but 14 times the iterations: with so few near pairs the preconditioner is too weak for needles of this length. The preconditioner, not the far field, is the next thing to look at |
| 2026-11-28 | **FiQuS Pancake3D benchmark at FiQuS's mesh on the batch system FiQuS ran on:** the charge to 130 A with heat (0 to 60 s), 60 x 8 elements per turn (76 800 triangles, 120 022 unknowns, 46 338 heat nodes), near field 1 size, 4 cores (job `pancake3d_ramp_60x8_4c`, code 1a57938: `pancake3d.py n_az=60 n_z=8 nf=1 t_end=60`) | HTCondor at CERN, 4 cores | FiQuS (finite elements with the air meshed, thin-shell insulation, CERNGetDP), the same mesh along and across the tape, 4 cores of an lxplus batch node: 5332 s (job 655 of the research code's records) | set-up 79 s, run 7676 s: 129 steps, 208 Newton, 3537 GMRES (none failed), 2 factorisations; 7755 s in all | 0.69 (1.45 times slower than FiQuS) | **the like-for-like number, and FiQuS wins it.** Against FiQuS at 60 s: field at the centre -679.0 against -673.6 mT (+0.8 %), voltage 3.362 against 3.458 mV (-2.8 %: without the notch and the terminal tubes, which are worth 2 of it), stored energy 0.5092 against 0.5138 J (-0.9 %), temperatures 4.790 / 5.067 against 4.819 / 5.116 K. The same run on the laptop on all its cores: 22 + 3900 s. Where this code is ahead is the coarser mesh that gives the same observables (30 x 4: 300 s on 4 laptop threads, about 1000 s on 4 batch cores at the measured factor of 3.4): at equal accuracy of the benchmark's observables about 5 times faster than FiQuS, at equal mesh 1.45 times slower. The peak memory printed by the job (0.0 GB) was a unit error of the profile script on Linux, since corrected; on the laptop it was 15.2 GB |
| 2026-11-28 | The same sphere case on 4 batch cores with 8 GB asked for (job `sphere_h1.2_4c`) | HTCondor at CERN | — | set-up 221 s, then nothing for 110 minutes; the job left the queue without an exit code and the box marked it 'lost' | — | most likely the memory: the operator alone is 3.2 GB and the laptop's run peaks above 8; the 8-core job, which HTCondor gives 16 GB, went through. HTCondor at CERN gives 2 GB per core: **ask for the memory the job needs, and the cores that go with it** |
| 2026-11-28 | Kc(B) inside the 3D Newton iteration against the passes (0.46.0): field ramp and hold in 48 steps with a Kim law, a strip of 4608 triangles and a stack of 8 tapes of 3200 (compressed); reference: Kc converged to 1e-7 | Mac (ARM); the bridged-sample sweep ran beside it | not applicable (the research code lags Kc a step) | strip: extrapolated Kc 10.3 s (276 Newton, loss -6.5e-4), two passes 15.1 s (427, -4.1e-5), inside Newton 10.3 s (271, +1.3e-6). Stack: 12.6 s (294, -6.3e-5), 14.6 s (383, -9.4e-5), 13.7 s (269, -5.9e-7) | 1.0 against the old default, 1.1 to 1.5 against two passes | the gain is accuracy at the same cost: one field evaluation per residual is added, a pass (a whole Newton solve) is saved |
| 2026-11-28 | Set-up of the compressed 3D operator on a wound stack (two pancakes of 20 turns, 30 x 4 per turn: 9600 triangles, 7.9 million near pairs at 2 element sizes), near part built by row ranges (0.47.0) against all at once (0.46.0) | Mac (ARM), other runs beside it | 0.46.0: 4.0 to 8.6 s, peak 1.38 GB | 4.2 to 4.8 s, peak 0.66 GB | time 1, memory 2.1 | 66 instead of 157 bytes per pair at the peak; the operator itself is 27. The research code is not compared: its near field of this case was timed in the Pancake3D row above |
| 2026-11-28 | 2D compressed path, 14 T block coil with yoke, the width of the near field the preconditioner factorises (H-matrix leaf 64 / 128 / 256), 4 threads, machine idle (`docs/dev/profile_2d/time_compress.py lines=5|15 ne=40 leaf=...`) | Mac (ARM) | not applicable | 15 200 unknowns, 10 steps: 83 / 196 / 98 s (44.5 / 24.8 / 20.8 GMRES per Newton system). 45 600 unknowns, 2 steps: 260 / 218 / 392 s (209 / 128 / 85) | at best 1.19 (45 600, leaf 128); 0.4 to 0.85 elsewhere | fewer iterations, dearer factorisations and solves: the default stays. KNOWN_ISSUES 0.48.0 |


## Clustered post-processing (2026-12-13, 0.116.0; D56)

The table, the cost per pair and the count of kernel evaluations are in `CLUSTERED_POSTPROCESSING.md` section 6
(MacBook Pro M5 Pro, 4 threads). In short, direct against clustered at 1e-8: 250 000 points on 20 000 sources
30.1 s -> 2.7 s (Cartesian) and 188 s -> 16.2 s (axisymmetric); a 45 000-point map with axisymmetric iron 7.3 s
-> 2.1 s; a map's triangle search 12.1 s -> 0.002 s; the 3D iron at 30 000 points 29.4 s -> 0.2 s. No old code
to compare with: the research code formed the points x elements matrices.

## A field map with axisymmetric iron without its matrices (2026-12-13, 0.115.2)

`FieldMap` on a coil in a barrel with two end plates, 596 interface edges, MacBook Pro M5 Pro, 4 threads.

| grid | before (six matrices of air points x edges, as many temporaries) | now (compiled sums per frame) |
|---|---|---|
| 1800 points | not timed | build 0.07 s, frame 0.48 s |
| 45 000 points (42 074 in air) | 1.2 GB of matrices held, as much again while building | build 1.6 s, frame 16.8 s, peak 1.06 GB for the whole process |

Rates: field 3.2e6 pairs/s, potential 4.8e6 pairs/s (far pairs, 4 threads); with the near pairs, 1.5e6 pairs/s
for both together on the fine map.

**The reporting project's case, measured by that project on 0.115.3** (M3 Max, 18 threads; 151 200 grid points,
107 553 in air, 876 interface edges, 21 860 iron triangles): set-up of the map 25.6 s, one frame 14.7 s, peak
1.80 GB for the whole process and unchanged by the map (the Newton solve before it peaks there), the same
largest |B| as before. On 0.115.0 the same call reached 14 GB with swap full. The set-up is now the larger
part: it is the search for the triangle that holds each grid point, grid points x triangles in numpy.

## The iron's reaction potential at points, compiled (2026-12-13, 0.115.1)

`Model2D.psi_at` with axisymmetric iron, the iron's part only. MacBook Pro M5 Pro, 4 threads; a barrel with two
end plates, 596 interface edges, 4000 points on a grid from the axis to outside the yoke.

| | time | |
|---|---|---|
| `Iron.A_points` (points x edges matrices in Python; what `psi_at` used) | 4.13 s | reference |
| `pointsum2d.iron_axi_psi` (far pairs compiled in threads, near pairs by `ring.dl_linear_axi`) | 0.54 s | 1.5e-11 of the largest value apart |

The reporting project's case (1500 edges, 42 000 points: 480 s, against 8 s for `field_at`) was not rerun here.

## Anisotropic iron laws (2026-12-13, 0.115.0)

No old code to compare with: the research code had no such law. What the new laws cost against the isotropic
curve on the same mesh, MacBook Pro M5 Pro, `NUMBA_NUM_THREADS=1`, a saturated body in an oblique field.

| case | law | FEM assembly per Newton iteration | whole solve | Newton iterations |
|---|---|---|---|---|
| 3D ball, 48 870 tetrahedra, dense boundary elements | isotropic packed curve | 45 ms | 9.9 s | 12 |
| | separable (`AnisotropicBH`) | 71 ms | 8.1 s | 9 |
| | plates (`LaminatedBH`) | 85 ms | 8.5 s | 10 |
| 2D disc, 28 560 triangles | isotropic packed curve | 6.5 ms | 0.33 s | 6 |
| | separable | 17 ms | 0.33 s | 5 |
| | plates | 37 ms | 0.44 s | 5 |

The general assembly (B and dB/dH per element) is 1.6 to 1.9 times the scalar one in 3D and 2.7 to 5.7 times
in 2D, the plates' law the dearer for its scalar equation per element (a bracketed Newton iteration over all
elements at once). The assembly is a small part of a solve, which is no slower in 3D and 1.3 times in 2D at
most. One isotropic curve everywhere takes the scalar assembly as before.

## Vectors resident on the GPU, and a fused GPU product (2026-11-30, 0.93.0; runtime audit R5)

With `compress=dict(device="gpu")` until now only the far-field H-matrix product ran on the GPU. Each product sent
its vector there and back. The near correction, the maps to the current densities, J v and the Krylov arithmetic
ran on the CPU. Now (`linalg.device`) the sheet operator in `Model3D`'s Newton-Krylov solve, and the volume operator
in `VolumeModel`'s time-domain and frequency solves, keep the vectors on the device through a whole product and the
flexible GMRES. Only the preconditioner's solve runs on the host: one vector each way per GMRES iteration.

**The finding that mattered: the transfers were never the problem; the GPU product was.** A vector there and back
costs 0.04-0.3 ms. The batched cupy product groups blocks by shape and launches a few kernels per group, for
hundreds of groups, so it cost 15-60 ms whatever the size. `linalg.hmat_gpu` replaces it with two fused CUDA
kernels, one launch for all low-rank blocks and one for all stored blocks. They read the factors as stored, keeping
float32, with float64 sums and atomic adds. `to_device("gpu")` uses them by default; `gpu_kernel="batched"` keeps
the old kernel.

### One product, ms (`gpu_resident.py kind=both`, one lxplus GPU node against its 8 cores)

Job `20261130_111824_r5_prod_fused_69d6be` (node b9pgpun205). Operators at tol 1e-5. Sheets: a bent strip.
Volume: a plate, 3 layers. "far-gpu": only the far field on the GPU, as before. "resident": v there, whole product,
result back. "on-device": without the transfers. Every path equals the CPU's to 1e-15.

| kind | points | CPU | batched far-gpu | batched resident | fused far-gpu | fused resident | fused on-device | transfer |
|---|---|---|---|---|---|---|---|---|
| sheet | 3 996 | 1.40 | 15.2 | 14.2 | 1.08 | **0.89** | 0.78 | 0.04 |
| sheet | 9 976 | 3.10 | 21.1 | 19.4 | 2.71 | **1.58** | 1.50 | 0.06 |
| sheet | 30 000 | 11.1 | 26.8 | 23.0 | 7.15 | **4.10** | 3.98 | 0.06 |
| sheet | 60 066 | 25.3 | 42.6 | 35.5 | 14.7 | **8.02** | 7.85 | 0.09 |
| sheet | 120 000 | 55.3 | 58.6 | 43.6 | 30.5 | **16.3** | 16.1 | 0.14 |
| volume | 4 050 | 1.43 | 16.9 | 16.3 | 1.05 | **0.79** | 0.65 | 0.04 |
| volume | 10 368 | 3.94 | 13.5 | 12.3 | 2.32 | **1.31** | 1.19 | 0.07 |
| volume | 30 258 | 15.7 | 35.0 | 30.6 | 6.83 | **3.42** | 3.26 | 0.09 |
| volume | 60 552 | 35.8 | 48.5 | 39.4 | 15.8 | **7.06** | 6.84 | 0.14 |
| volume | 121 032 | 97.6 | 98.4 | 74.1 | 39.6 | **16.3** | 15.7 | 0.23 |

The earlier job `20261130_104605_r5_prod_sizes_3b06db` (batched kernel only, node b9g57n0025) gave 27-60 ms for
the batched resident product on the same cases. With the fused kernel the resident product beats the CPU at every
size measured, so **`linalg.device.GPU_MIN_POINTS` = 4000**. Below that `device="gpu"` runs on the CPU (not
measured; such runs are short).

### Whole runs, each job's variants one after the other on one node (`gpu_ab.py`, under `where.py`)

**SCSC cable, AC loss at 50 mT** (`scsc.py ac B=0.05`, 14 112 triangles, tol 1e-7, 8 cores). Jobs
`20261130_111824_r5_scsc_ab2_c978f3` and `20261130_104606_r5_scsc_ab_030a95`, both on b9g57n0025. Every variant:
loss 1.3765300809e-3 J/m, 654 Newton, 4538 GMRES, 4 factorisations, 0 failures.

| path | run | far field | near field | triangular | krylov | transfer |
|---|---|---|---|---|---|---|
| CPU | 163 s | 57.4 | 34.8 | 45.5 | 4.9 | - |
| far field on the GPU, batched (until now) | 312 s | 199.5 | 40.7 | 46.8 | 4.8 | (in far field; 4.1 GB) |
| resident, batched | 269 s | 176.6 | 7.0 | 43.6 | 11.3 | 2.3 (1.2 GB) |
| far field on the GPU, fused | 116 s | 9.8 | 35.6 | 45.3 | 4.9 | (in far field) |
| **resident, fused (default now)** | **102 s** | 6.5 | 7.0 | 44.9 | 12.2 | 2.5 |

The default GPU path is 1.60 times faster than the CPU and 3.06 times faster than the old GPU path, which was
slower than the CPU at this size.

**TEAM 7, h4 mesh** (`team7.py mesh=ec3d_team7_h4.npz tol=1e-5 device=gpu transient=1 scheme=bdf3 rtol=1e-4`,
103 371 tetrahedra, 89 886 unknowns, 8 cores). Jobs `20261130_104607_r5_t7h4_ab_e677d4` (batched) and
`20261130_111824_r5_t7h4_fused_fcaa89` (fused), both on b9pgpun205. Every variant: power 4.707788345 W (50 Hz) and
9.444898026 W (200 Hz), 26 / 72 GMRES; one period 126 steps (3 rejected), 23.0 GMRES per step, 5 factorisations,
mean power 4.223653531 W.

| path | one period | whole job | far field | near field | triangular | krylov |
|---|---|---|---|---|---|---|
| far field on the GPU, batched (until now) | 434.9 s | 559 s | 211.8 | 95.7 | 131.9 | 12.4 |
| resident, batched | 328.6 s | 479 s | 214.7 | 17.1 | 117.0 | 2.8 |
| far field on the GPU, fused | 257.4 s | 369 s | 33.0 | 90.0 | 127.5 | 11.4 |
| **resident, fused (default now)** | **170.0 s** | **297 s** | 29.4 | 17.3 | 123.4 | 3.2 |

The time domain is 2.56 times faster than the old GPU path; the whole job 1.89 times. Transfers fell from 16.1 to
5.1 GB. No CPU twin of TEAM 7 h4 was run (a period would take hours on 8 cores). The variants that keep the
near part, maps and Krylov on the CPU reproduce the same ten digits.

### What is NOT resident, and where the time is now

- **The preconditioner's triangular solves** (SuperLU on the host): **42 % of TEAM 7's run (123 s of 297, 24 % before
  the fused kernel) and 41 % of SCSC's**. They are now the largest part, followed by TEAM 7's set-up (96 s, the near
  integrals on the CPU). Sparse triangular solves port badly to a GPU; levers are fewer of them (pc="hlu", a
  stronger or cheaper preconditioner) or a GPU-friendly preconditioner.
- **`MixedCompressed`** (sheets with a volume conductor, `Model3D(volume=...)`): still the old path, far field only.
- **The MLFMM far field** (`far="mlfmm"`): RAT keeps its own device and is reached through the host.
- **`SheetField`** (Kc(B)): on the GPU since 0.99.0 (next section); the conductor law stays on the CPU.
- The GPU test (`test_fused_gpu_product_is_the_compiled_one`) and the resident runs against the CPU path ran in GPU
  jobs `20261130_104656_r5_gpu_tests_5070ea` and `20261130_111823_r5_gpu_tests2_f2319a` (`gpu_check.py`).

### `SheetField` on the GPU (Kc(B), 2026-11-30, 0.99.0; Phase 2 of R5)

`SheetField.at_centroids` runs on the GPU with `field=dict(device="gpu")`. This is the default with
`compress=dict(device="gpu")`; `field=dict(device=None)` keeps it on the CPU. It is four fused CUDA kernels
(`em3d.field_gpu`):

1. the point sources;
2. the moments of every tree node, one CUDA block per node;
3. the walk, one thread per target;
4. the exact near pairs, one warp per row, with the float32 values read as stored.

K goes to the device and B comes back, because the conductor law runs on the host.

**Not what the plan said.** The plan recorded interaction lists per target leaf. Instead, the tree is laid out in
the CPU walk's own pre-order, with a skip index per node, so a walk needs no stack and nothing is stored per
target. A warp steps through the union of its 32 targets' walks in lockstep, and each thread acts only on the nodes
its own walk reaches. Every target therefore makes the CPU walk's decisions with the same terms. The same walk
compiled for the host (`device="batched"`) equals the CPU's field bit for bit on ARM.

**Accuracy.** On the strip the GPU's B equals the CPU's to 2-6e-15, and on the smallest stack to 4.6e-15. On the
larger stacks it differs by 2.5e-6 to 1.3e-5 of the largest field. That is not rounding, and it is not a bug:
- It is an opening test that sits on its threshold, decided one way on the GPU and the other on the CPU.
- The CPU field moves just as much when nothing but θ changes by one part in 1e12: 2.4e-5 at 9216 triangles and
  1.8e-5 at 25 600 (measured on the Mac).
- So the GPU field matches the CPU field to the CPU field's own reproducibility, which at θ = 0.1 on a close stack
  is about 1e-5, not to the 1e-6 that was hoped for.
- Whole runs are unaffected: the stack's loss and every count are the same (table below).

Float32 was not tried.

**The field alone** (`gpu_field.py`; job `20261130_215654_p2_field_bench2_1a2742`, node b9pgpun003, H100 NVL
against its 8 cores; ms per evaluation, median of 10). Stack: 8 tapes 2 mm wide, 0.1 mm apart, 12 mm period with
3 periodic images each way. Strip: a bent strip, no images. The "gpu" column includes K there and B back.

| case | triangles | near pairs per triangle | CPU | GPU | on device | speed-up | GPU memory MB | max diff / max B |
|---|---|---|---|---|---|---|---|---|
| stack | 5 184 | 2194 | 18.1 | 1.74 | 1.70 | 10.4 | 231 | 4.6e-15 |
| stack | 9 216 | 2759 | 43.5 | 2.87 | 2.82 | 15.2 | 515 | 1.1e-5 |
| stack | 25 600 | 3430 | 190.1 | 6.29 | 6.14 | 30.2 | 1772 | 2.5e-6 |
| stack | 50 176 | 3512 | 483.0 | 12.07 | 11.82 | 40.0 | 3556 | 5.8e-6 |
| stack | 102 400 | 3153 | 1262.3 | 17.71 | 17.33 | 71.3 | 6521 | 1.3e-5 |
| strip | 5 000 | 173 | 6.71 | 1.26 | 1.20 | 5.3 | 18 | 2.0e-15 |
| strip | 9 976 | 179 | 17.0 | 1.81 | 1.72 | 9.4 | 37 | 2.9e-15 |
| strip | 25 024 | 186 | 58.6 | 3.24 | 3.07 | 18.1 | 97 | 3.8e-15 |
| strip | 50 050 | 190 | 145.9 | 4.65 | 4.35 | 31.4 | 197 | 5.5e-15 |
| strip | 99 918 | 192 | 347.4 | 6.12 | 5.56 | 56.8 | 398 | 5.8e-15 |

The GPU's set-up (copying the tree and near pairs) takes 0.01-2.5 s. The first job
(`20261130_162110_p2_field_bench_46701b`) gave the same first row and then stopped on an odd cell count in the
script.

**Size gate.** The GPU is ahead at every size measured: 5.3x at 5000 triangles on the strip, 10.4x on the stack.
Its floor is about 1.2 ms, three kernel launches and two transfers, so it would stop paying only near 1000
triangles. **`field.FIELD_GPU_MIN` = 4000**, the same as `GPU_MIN_POINTS`, so the field and the operator move to
the GPU together; below that size was not measured. `field=dict(gpu_min=...)` changes it.

**Whole runs** (`gpu_ab.py`, under `where.py`, each job's variants on one node).

Stack, `time_stack.py N=8 nu=20 nz=20 compress=1 steps=40`: 6400 triangles, the database Kc(B, angle) fit inside
Newton. Job `20261130_174517_p2_stack_ab_971c20`, node b9pgpun501. Every variant gave a loss of 4.61002e-3 J/m,
340 Newton, 2405 GMRES, 20 factorisations, 293 field evaluations and 9 Kc fallbacks.

| path | run | set-up | field (Kc) | far field | near field | triangular | factorisation | krylov | rest |
|---|---|---|---|---|---|---|---|---|---|
| CPU | 64.1 s | 27.2 | 12.5 | 13.9 | 17.3 | 3.4 | 4.1 | 1.2 | 3.6 |
| GPU-resident, field on the CPU (0.93.0) | 37.0 s | 7.6 | 9.3 | 2.9 | 2.1 | 2.4 | 4.0 | 3.2 | 10.6 |
| **GPU-resident, field on the GPU** | **21.0 s** | 8.0 | **0.8** | 2.7 | 1.6 | 2.2 | 4.3 | 2.7 | 3.9 |

The field's share falls from 21 % to 2.8 %, and the run is 1.76x faster than 0.93.0's GPU path and 3.05x faster
than the CPU. The CPU set-up of 27 s includes the numba compilation of a fresh environment. The 6.7 s more "rest"
in the middle variant was not explained.

SCSC, `scsc.py ac B=0.05`, job `20261130_174523_p2_scsc_ab_f19532`: constant Kc, so the field is never evaluated.
CPU 139 s, GPU 79 s, the same loss 1.3765300809e-3 J/m and the same counts. The triangular solves are now 55 % of
the GPU run.

**Tests** (`tests/unit/test_em3d_field_gpu.py`; GPU cases in jobs `20261130_162109_p2_field_tests_082d5b` and
`20261130_215642_p2_field_tests2_45b16e` through `gpu_check.py`):
- the GPU's B against the CPU's on flat, mirrored, periodic, far_points and needle_far fields, to 1e-12. These are
  small, and no opening test sits on its threshold there;
- a Kim run with the GPU field. On lxplus the CPU run is not reproducible: its loss moved by 5.9e-9 to 5.9e-7, and
  its GMRES count by 1, between two runs of the same case in one process. The batched and GPU runs differed from it by
  7.8e-8 to 5.6e-7 and 2 GMRES, with the Newton counts the same (jobs `20261130_222209_p2_field_tests3a_0754bd`,
  `20261130_222210_p2_field_tests3b_f1c495` and `20261130_224918_p2_field_tests4_22ed09`, which passes). The test
  asks for 2e-6, about three times the CPU's own largest spread. The first two GPU test jobs had asked for 1e-7 and
  failed on that alone (`20261130_215642_p2_field_tests2_45b16e`).

On ARM (the Mac) the batched run equals the CPU's to the bit.

**What remains:**
- `at_points` stays on the CPU (third-order moments and a cache of near pairs per point set);
- K comes from the host, because the Newton state is there;
- the triangular solves are now the largest part.

## Compiled 2D ACA, one H-matrix for all image terms (2026-11-30, 0.88.0; runtime audit R10)

`em2d.hmat2d` (engine "compiled", the default): the 2D kernels as compiled functions of one pair, the ACA of
`hmat.aca` compiled and run in threads, and one H-matrix per operator holding all image terms (a block admissible
only if far from every image of the other cluster). `compress=dict(engine="python")` is the old path: one
`KernelHMatrix` per image term, Python ACA on the numpy kernels.

Cluster job **20261130_101618_aca2d-bench2_1a4a6c** (x86_64, 8 CPUs, threads default = 8), old and new in one job,
`docs/dev/profile_2d/bench_aca2d_job.sh`: `bench_2d_kernel.py engine=... lines=5 ne=40 T=100 pc=hlu`, the 14 T
block coil with yoke, 15 200 unknowns, quarter model (4 images), 10 steps:

| engine | set-up s | of which M / Bxo / Byo / HLU s | peak RSS after set-up | run s | H-matrix products | Newton / GMRES |
|---|---|---|---|---|---|---|
| python | 84.9 | 18.7 / 20.2 / 20.2 / 23.6 | 1.42 GB | 69.3 | 5432 in 24.7 s | 65 / 350 |
| compiled, first (numba compiles) | 27.3 | 13.6 / 1.4 / 1.3 / 19.9 | 1.55 GB | 59.0 | 1358 in 6.7 s | 65 / 350 |
| compiled, cached | 19.6 | 3.8 / 1.6 / 1.6 / 20.5 | 1.49 GB | 60.0 | 1358 in 6.8 s | 65 / 350 |

- The three operators: 59.1 s -> 7.0 s (8.5x; 16.3 s with the compilation, which is cached after the first run).
  Set-up 4.3x, set-up plus run 154 -> 80 s (1.9x). The HODLR preconditioner's compression (20 s, of which ~7 s
  numba compiling its closure, not cached) is now most of the set-up.
- Products: 4 times fewer (one matrix instead of four per operator), 3.7x less time. Storage: P 94.6 -> 82.8 MB
  (held halved whole), Bxo/Byo 195 -> 177 MB each.
- Peak memory after set-up 5-9 % higher (1.42 -> 1.49 / 1.55 GB). A first version held every block's (m, kmax)
  ACA work array until all blocks were done: 2.5 GB in job 20261130_095721_aca2d-bench_270ed5. Fixed (copies to the
  rank); what is left is mostly numba's compilation (the cached run is the lower one).
- Results: Newton and GMRES counts identical; Q 11.1947812 -> 11.1947678 J/m (1.2e-6), b3 -127.385364 ->
  -127.385338 (2e-7). Which of the two is nearer the truth was checked where the dense path fits (4560 unknowns,
  `lines=3 ne=20 T=50`, Mac): dense Q 4.7358925e-6, python 4.7361722e-6 (6e-5 off), compiled 4.7358780e-6 (3e-6
  off). The folded matrix meets the tolerance relative to the sum of the images, which cancel; one matrix per
  term met it relative to each term.
- Job 20261130_095721_aca2d-bench_270ed5 (the first version, a noisier node): set-up 131 / 163 s (python) against
  31.5 / 22.5 s (compiled), the same results and counts.

**The log kernel's far-field noise floor.** `log2d.seg_seg` (closed form) is a difference of antiderivatives
(d/L)^2 larger than the entry: relative error 4e-15 at 2.5 lengths, 1.3e-13 at 20, 2e-12 at 100, 6e-12 at 200,
3.4e-10 at 1000, against a 30-point Gauss rule (Mac, random orientations). Gauss at the ring kernel's graded orders
(8 at <= 3 lengths ... 3 beyond 200) is within 1e-15 of that rule from 2.5 lengths. Per image term the floor sat
below the tolerance; the sum over odd images lifted it to it (a 64 x 64 block of the folded P: rank 37 at tol
1e-10, 9 with Gauss). The compiled entries integrate pairs beyond 2 lengths by Gauss; the dense path keeps the
closed form.
## H-matrix product kernel (2026-11-30, 0.82.0; runtime audit R1, R8, R9; D40)

The product of every compressed operator (`linalg.hmat._matvec_serial` / `_matvec_threads`: `PointHMatrix`, the
iron BEM, the 2D `KernelHMatrix`) was rewritten for throughput. Before, it accumulated into Y inside the reduction
loop with the 1-3 column loop innermost, read each half-stored (symmetric) block twice, and dealt blocks to threads
round-robin: the audit measured it at 3-12 % of memory bandwidth. Now: local sums written once per row; the rank
loop (and the column loop of a stored block) innermost and contiguous, on a transposed input; one pass over U and
over each row of D serving both a block and its transpose; own loops for 1 and 3 columns; per thread one
contiguous range of blocks balanced by stored entries; a row-parallel reduction of the per-thread slabs.

**Cluster job `20261130_085910_hmat-kernel-bench_ef076a`** (lxplus HTCondor, x86_64 node b9p29p0113, 8 CPUs,
`NUMBA_NUM_THREADS=8`; old and new kernel in the same process, `docs/dev/profile_3d/bench_hmat_kernel.py`, median of
7). `PointHMatrix` of N points on 20 tapes 0.3 mm apart, tol 1e-5, symmetric storage, mean rank 15.9:
1e4 points 153 MB (102 MB with float32 factors), 1e5 points 2.35 GB (1.55 GB).

| N | columns | threads | old ms | new ms | new, float32 ms | speed-up | speed-up float32 |
|---|---|---|---|---|---|---|---|
| 1e4 | 1 | 1 | 97.4 | 27.1 | 25.1 | 3.6 | 3.9 |
| 1e4 | 1 | 4 | 25.7 | 7.1 | 6.3 | 3.6 | 4.1 |
| 1e4 | 1 | 8 | 13.3 | 4.0 | 3.3 | 3.3 | 4.0 |
| 1e4 | 3 | 1 | 121.7 | 40.3 | 36.1 | 3.0 | 3.4 |
| 1e4 | 3 | 4 | 32.6 | 10.7 | 9.5 | 3.0 | 3.4 |
| 1e4 | 3 | 8 | 17.0 | 5.5 | 4.9 | 3.1 | 3.5 |
| 1e5 | 1 | 1 | 1523.9 | 379.3 | 393.9 | 4.0 | 3.9 |
| 1e5 | 1 | 4 | 395.0 | 108.8 | 92.9 | 3.6 | 4.3 |
| 1e5 | 1 | 8 | 198.4 | 55.0 | 46.6 | 3.6 | 4.3 |
| 1e5 | 3 | 1 | 1787.6 | 546.2 | 518.3 | 3.3 | 3.5 |
| 1e5 | 3 | 4 | 470.4 | 138.0 | 130.6 | 3.4 | 3.6 |
| 1e5 | 3 | 8 | 245.7 | 74.4 | 67.5 | 3.3 | 3.6 |

- **Equal:** new against old 1.3-1.8e-15 of the largest entry, every row.
- **float32 factors (D40):** the product moves by 2.2-3.0e-8 (relative, 2-norm) against float64; against the exact
  kernel 1/r on 300 rows both are off by 8.8e-6 to 1.5e-5 (the ACA error), identical in the first two digits. The
  rounding sits 300-500 times inside the tolerance 1e-5, which is the condition D40 set; hence float32 by default
  at tol >= 1e-5 (`hmat_point.FP32_MIN_TOL`). Speed: 10-18 % faster than float64 at 4-8 threads on this node, no
  gain on one thread. On the Mac (M5 Max, local, noisy) no gain at all: the kernel is limited by arithmetic there
  (1e5 points at 18 threads: 23 ms, ~100 GB/s), not by bandwidth. The memory saving, 34 %, holds everywhere.
- **Still not at the roofline:** 6 GB/s on one thread, 43 GB/s at 8 on this node. Ranks of ~16 make short inner
  loops; a further step would batch several rows of U per pass, or move to compiled C++ (D2).
- Local numbers on the Mac (M5 Max, other benchmarks running, not for the record): 1e5 points 399 -> 168 ms
  (1 column, 1 thread), 1110 -> 216 ms (3 columns, 1 thread), 70 -> 27 ms (1 column, 8 threads).

**2D, whole run** (same job; `docs/dev/profile_2d/bench_2d_kernel.py`, which runs `time_compress.py lines=5 ne=40
T=100 pc=hlu`, 15 200 unknowns, and times every H-matrix product; 5432 products per run):

| kernel | threads | products s | run s (setup 66 s not included) |
|---|---|---|---|
| old | 1 (the old 2D default) | 78.1 | 125.0 |
| old | 8 | 17.1 | 59.6 |
| new | 1 | 26.1 | 71.8 |
| new | default (8 on this node) | 8.8 | 52.7 |

The run with the new defaults is **2.4 times faster** than with the old (125.0 -> 52.7 s); Q, Qtr, B1 and b3 agree
to 1e-14 relative across all four. The set-up (66 s, the 2D ACA in Python, audit R10) is now larger than the run.

**Threads (R8):** `linalg.threads.default_threads()` = numba's threads capped by the physical performance cores.
On this node: 32 physical cores, numba 8 (set from the job's CPUs) -> 8. On the M5 Max: 6 "Super" + 12
"Performance" -> 18. The old 3D cap of 8 and the 2D default of 1 are gone; products below
`hmat.PAR_MIN_ENTRIES` (2e6 stored entries x columns) stay serial.

## H-matrix set-up (2026-11-30, 0.87.0; runtime audit R7)

The set-up of `PointHMatrix` (and of the iron BEM's `BEMHMatrix`) ran its block partition as a Python loop (a numpy
norm per pair of clusters) and compressed through one `ThreadPoolExecutor` future per admissible block (63 000 at
1e5 points), with per-block copies, a Python loop for the metadata and a float64 concatenation of all factors
before the cast to float32. Now the dual-tree traversal is compiled (same stack order, so the same pairs in the
same order), and `hmat.compress_blocks` runs the ACA of all blocks in one `prange` per batch: blocks largest first,
round-robin to one lane per thread, each into a bounded slot (m + n) x min(kmax, m, n) of a workspace of at most
1 GB (`SETUP_WORKSPACE_BYTES`; 2 GB was 15 % faster on the Mac, 8 GB 3x slower from fresh pages), then compacted in
parallel straight into the storage dtype. The near-block fill now uses the operator's thread count (it used all of
numba's threads whatever `threads=` said).

**Cluster job `20261130_095827_hmat_setup_r7_30c681`** (lxplus HTCondor, x86_64 node b9p29p1112, 8 CPUs,
`NUMBA_NUM_THREADS=8`; old and new constructor in the same process, `docs/dev/profile_3d/bench_hmat_setup.py`, which
holds the old constructors verbatim; best of 2; numba's thread count set to `threads` for both). `PointHMatrix` of
N points on 20 tapes 0.3 mm apart, tol 1e-5, float32 factors, symmetric storage:

| N | blocks (low rank) | MB | threads | old s | new s | speed-up |
|---|---|---|---|---|---|---|
| 1e4 | 6 480 | 102 | 1 | 1.68 | 1.23 | 1.37 |
| 1e4 | 6 480 | 102 | 8 | 1.18 | 0.25 | 4.73 |
| 1e5 | 62 762 | 1 539 | 1 | 23.95 | 20.18 | 1.19 |
| 1e5 | 62 762 | 1 539 | 8 | 12.89 | 4.49 | 2.87 |
| 3e5 | 260 467 | 4 488 | 1 | 84.58 | 66.30 | 1.28 |
| 3e5 | 260 467 | 4 488 | 8 | 52.49 | 15.24 | 3.44 |

Iron BEM (`BEMHMatrix`, tol 1e-6, float64) on the yoke of `time_iron_bem.py`:

| mesh | layer | triangles | MB | threads | old s | new s | speed-up |
|---|---|---|---|---|---|---|---|
| 10 mm | single | 9 760 | 219 | 1 | 13.27 | 10.77 | 1.23 |
| 10 mm | single | 9 760 | 219 | 8 | 2.65 | 1.92 | 1.38 |
| 10 mm | double | 9 760 | 182 | 1 | 19.10 | 16.98 | 1.12 |
| 10 mm | double | 9 760 | 182 | 8 | 3.19 | 2.99 | 1.07 |
| 5 mm | single | 38 608 | 1 175 | 1 | 65.75 | 51.97 | 1.27 |
| 5 mm | single | 38 608 | 1 175 | 8 | 11.90 | 9.43 | 1.26 |
| 5 mm | double | 38 608 | 1 015 | 1 | 107.4 | 97.1 | 1.11 |
| 5 mm | double | 38 608 | 1 015 | 8 | 16.83 | 16.84 | 1.00 |

- **The same operator, bit for bit**, in every row: the same blocks in the same order, the same ranks, factor and
  stored-block differences 0, product difference 0. The ACA arithmetic is unchanged (`_aca_into` is the old `_aca`
  writing into given slots); only the scheduling and the bookkeeping moved.
- **What is left is ACA itself.** On one thread the set-up of `PointHMatrix` is the kernel evaluations of ACA (and
  the near fill); at 8 threads 1e5 points take 4.5 s against 20.2 / 8 = 2.5 s of perfectly parallel work: the rest
  is the cluster tree (0.27 s, still Python recursion), the near fill and the tail of each batch (static lanes).
- **The iron BEM gains little**: its entries (exact triangle potentials, 7-point double layer over a node's patch)
  cost far more than the bookkeeping, and on the double layer the cost per block varies (dead rows, the
  `_worst_row` probes), which static round-robin lanes balance worse than the old executor's dynamic queue: at
  8 threads on the 5 mm double layer the two are equal. A dynamic schedule (an atomic block counter) would be the
  next step there.
- This node is 3-4x slower per thread than the Mac the audit measured on (1e5, 1 thread: 24 s against 5.5 s).

## Where the time goes, and what a GPU could buy (2026-11-28, 0.54.1)

Asked by the owner: "you are now profiling the code to find out what could still be accelerated, e.g. by moving
to gpu?" `docs/dev/profile_3d/where.py SCRIPT ARGS` times the package's Python-level entry points while any profile
script runs (exclusive times) and prints the shares. Laptop (ARM), 4 threads, other work beside it (a test suite):
the shares are what counts, not the seconds.

| case | run (s) | far field | near field | triangular solves | factorisation | field for Kc(B) | law | heat | set-up | rest |
|---|---|---|---|---|---|---|---|---|---|---|
| Pancake3D 30 x 4, the charge to 130 A (`pancake3d.py n_az=30 n_z=4 t_end=60`) | 412 | 31.5 % | 6.0 % | 18.9 % | 6.9 % | 18.4 % | 1.0 % | 3.4 % | 10.8 % | 3.2 % |
| Pancake3D 30 x 8, the first 30 s (`n_az=30 n_z=8 nf=1 t_end=30`) | 541 | 27.5 % | 1.3 % | 27.7 % | 15.3 % | 14.4 % | 0.6 % | 2.1 % | 7.1 % | 4.1 % |
| SCSC cable, AC loss at 50 mT (`scsc.py ac B=0.05`) | 161 | 67.5 % | 9.8 % | 12.8 % | 1.4 % | none (constant Kc) | 2.7 % | - | 3.2 % | 2.7 % |
| TEAM 7 at 48 340 unknowns, both frequencies and one period in time (`team7.py ... transient=1 scheme=bdf3`) | 559 | 52.6 % | 32.4 % | 3.4 % | 0.5 % | - | - | - | 10.2 % | 1.0 % |
| Sphere at 37 660 unknowns (`sphere.py mesh=...h1.5.npz`) | 344 | 59.9 % | 17.3 % | 4.7 % | 3.6 % | - | - | - | 14.1 % | 0.4 % |
| 2D block coil, compressed, 15 200 unknowns (`../profile_2d/time_compress.py lines=5 ne=40`) | 239 | 73.4 % | in the far field | 13.6 % | 1.9 % | in the far field | not separated | - | 7.1 % | 4.0 % |

What it says:

- **The far-field product is the largest single part everywhere, and it is the part that is ready for a GPU**
  (`PointHMatrix.apply_batched`; the 2D `KernelHMatrix` is not yet). At ten times its present speed the run
  (without the set-up) would be 1.4 to 1.5 times faster on the wound coil, 2.1 on TEAM 7, 2.7 on the cable and on
  the sphere, 3.5 on the 2D coil. With the near-field product on the GPU as well (a sparse product: also easy) the
  ceiling is 4 to 7 on the cable and the volume cases. **The first GPU number of our own (19:17, after 3 h 56 min
  in the queue): the far-field product at 80 000 points (3 GB of blocks, `gpu_farfield.py n=80000`) takes 33.0 ms
  on an H100 NVL against 583.4 ms compiled on the same node's 4 cores, a factor 17.7, equal to 1.8e-15.** The
  factor of ten assumed above is met by the product. **Whole runs with `compress=dict(device="gpu")` (0.55.0), back at
  20:10: the sphere at 73 877 unknowns 2.18 times faster than its CPU twin (606 s against 1320 s), the SCSC cable 1.45
  (426 s against 617 s).** The table at the top has the row.
- **On the wound coil a GPU far field alone buys little.** There the preconditioner (triangular solves 19 to 28 %,
  factorisation 7 to 15 %, growing with the mesh) and the field of the currents for Kc(B) (14 to 18 %) weigh as
  much as the far field together. Sparse triangular solves do not move well to a GPU; the field evaluation would
  (it is a sum over sources like the far field, by a tree code today). The order of work there: the field
  evaluation, then the preconditioner.
- **The volume solver's near-field product was a third of a time-domain run, and serial**: scipy's sparse
  product, where the sheet operator has had a threaded one since 0.47.0. Changed the same evening (0.54.3):
  one product at 48 340 unknowns from about 240 ms to 130 ms on 4 threads.
- **The set-up is 7 to 14 %** on runs of a few minutes, more on short ones (on a run of 90 s it was half, part of
  it the compilation of the kernels at their first use in a process).
- **The conductor law, the heat steps and "the rest" (the Krylov iteration's own arithmetic, the books, Python)
  are small**: 1 to 4 % each. There is nothing to gain in Python overhead.

### Stacked tapes with Kc(B): the field evaluation was 45 to 72 % of the run (0.54.4)

The cable project's stack of three tapes (2 mm wide, 0.1 mm apart, the database fit of Kc(B, angle) inside the
Newton iteration, 50 mT at 65 Hz, BDF2; `rebco_cable/runs/ac_loss.py cable=stack3 B=0.05`, under `where.py`),
laptop, 4 threads:

| case | before (0.54.3) | 0.54.4 | field evaluations | Newton iterations | loss (J/m) |
|---|---|---|---|---|---|
| 864 triangles, dense, 40 steps | 22.5 s | 2.1 s | 11 045 -> 230 | 1121 -> 318 | 5.52276e-3, unchanged |
| 864 triangles, dense, 150 steps | 3.0 s | 3.9 s (the same work: timing noise) | 768 -> 768 | 618 -> 618 | 5.45946e-3, unchanged |
| 3456 triangles, dense, 40 steps | 174 s, field 71.6 % | not rerun | 15 061 | 1496 | 5.47662e-3 |
| 13 824 triangles, compressed, 150 steps | 616 s, field 45.5 % | 317 s, field 16.3 % | 5924 -> 1133 | 1234 -> 879 | 5.43272e-3 -> 5.43251e-3 |
| T² cable, jump variant, 4320 triangles, compressed, 20 mT (`cable=t2_jump B=0.02 res=0.5`; before: the cable project's run, 3 threads beside other jobs) | 1021 s | 140 s, field 9.6 % | not counted -> 1895 | 8351 -> 2814 | 4.15464e-4 -> 4.15514e-4 |

The same case without the cable project: `python docs/dev/profile_3d/time_stack.py steps=40` (864 triangles; `nu=48
nz=48 compress=1` for the largest).

The cost of one field evaluation was not the matter (7 ms at 3456 triangles, 47 ms at 13 824, against 10 ms for
the operator's far field there): their number was. The Jacobian leaves dKc/dx out, and on a step where the self
field's hold on Kc is strong no step length along the Newton update lowers the residual with Kc following. The
line search then tried its 12 lengths, each with a field evaluation, took the shortest, and the iteration went
on like that to its limit of 60 before the step was redone with Kc held. Since 0.54.4 the field of the update is
evaluated once (it is linear in the state) and the first exhausted line search ends the iteration.

On the T² cable the iteration still takes 18 Newton iterations per step (the stacks 4 to 8): its notches have
stations 2 um apart. Looked into in 0.55.3, next section: two causes, neither removed for the default scheme.

### The T² cable's Newton iterations, and a Kc that falls under the state (0.55.3)

The cable project's `t2_ladder` at res 0.5 (6912 triangles, 3026 unknowns, compressed, 20 mT at 65.44 Hz, 150
steps in 1.25 periods, implicit Euler), laptop, beside other jobs (times are indicative, iterations are not).

The first 40 steps in the toolkit's own scheme (`Model3D.run`):

| iteration | Newton per step | GMRES | Kc fallbacks | time | loss to there (J) |
|---|---|---|---|---|---|
| primal, Kc inside (the default) | 14.7 | 5734 | 13 of 40 steps | 72 s | 5.96596e-6 |
| primal, Kc held (`kc_in_newton = False`) | 10.8 | 7071 | | 80 s | 5.96823e-6 |
| primal-dual (Kc held), 0.55.2 | 8.5 | 5131 | | 69 s | 5.96823e-6 |
| primal-dual (Kc held), 0.55.3 | 8.8 | 5976 | | 59 s | 5.96823e-6 |

So the 18 (here 14.7) of the default have two causes. A third of the steps fall back: the iteration with Kc
inside does not converge (the Jacobian has no dKc/dx: roadmap N4 b), and the step is done again with Kc held.
And with Kc held the primal iteration still takes 10.8 where a stack takes 4 to 8: the notch walls' triangles are
microns wide beside triangles of a quarter millimetre, have no inductance to speak of and below Kc no
resistance, so a Newton update overloads them and the line search cuts the step. The primal-dual iteration is
at 8.5 to 8.8. Version 0.55.3 changes none of the first three rows.

The cable project's own loop on the same model (`rebco_cable.acloss.research_step`: Kc set once per step from
the old state, here from an emulated point-source self field that reaches 3.2 T on notch-wall triangles of
2.5e-10 m^2, Kc 1.1 to 1.4 kA/m there against 50 kA/m; up to a hundred triangles then START a step at up to 27
times their Kc):

| | 0.55.2 | 0.55.3 |
|---|---|---|
| steps 1 to 5, Newton iterations | 37, 39, 18, 22, 18 | 37, 13, 18, 22, 15 |
| step 6 | primal 60, primal-dual 60, both again at half and a quarter of the step: failed | 16 |
| all 188 steps | not reached | 2760 iterations (14.7 per step, at most 51), no step repeated or halved, 37 steps handed to the primal-dual iteration, 29 systems solved a second time to 1e-4, 9 of 2800 GMRES solves short of their tolerance; 417 s |

The same failure without the cable project: `tests/unit/test_em3d_newton.py`
(`test_narrow_elements_and_a_kc_that_falls_in_every_step`: 576 triangles, three columns a hundredth as wide as
the rest, a tenth of the triangles at 5 % of Kc before each step; the test takes two such steps). Newton iterations of four:

| | 0.55.2, primal | 0.55.2, primal-dual | 0.55.3, either |
|---|---|---|---|
| dense | 58, then failed | 34, 49, 34, 33 | 21, 18, 16, 18 |
| compressed | failed in the first | failed in the first | 18 to 22, 20 to 21, 30 to 31, 21 to 22 |

A uniform strip whose four most loaded triangles lose Kc between two steps (`test_kc_lowered_under_the_most_loaded_elements`):
to a tenth, primal 33 -> 9, primal-dual 8 -> 9; to a hundredth, primal failed (it needs n ln 100 = 115) -> 5,
primal-dual 55 -> 5. The four cases of that file that existed before take the iterations they took (primal 122,
272, 173, 444; primal-dual 134, 311, 155, 326).

After the change the shares at 13 824 triangles are: far field 24.8 %, factorisation 18.0 % (23 of them, 2.5 s
each: the near field of three tapes 0.1 mm apart is nearly dense), triangular solves 15.8 %, field 16.3 %,
near field 11.1 %, set-up 10.4 %.

The field evaluation's own accuracy and cost on that mesh, against the opening angle of its tree (error against
the direct sum, relative to the largest field; one call on 4 threads):

| theta | 3456 triangles | 13 824 triangles |
|---|---|---|
| direct | 48 ms | 763 ms |
| 0.1 (the default) | 7.0 ms, 1.3e-4 | 47 ms, 1.5e-4 |
| 0.2 | 5.2 ms, 2.2e-3 | 28 ms, 2.0e-3 |
| 0.4 | 3.5 ms, 2.9e-2 | 20 ms, 1.9e-2 |

About 15 ms of the 47 are the exact near pairs (1438 per triangle: everything within 4 long edges, in three tapes
0.1 mm apart), read from 400 MB at the memory's speed. A wider angle buys little and costs accuracy.

Reproduce a PSI row with `python docs/dev/profile_2d/time_psi.py CASE [krylov|direct]`, an axisymmetric one
with `python docs/dev/profile_2d/time_axi.py NT NE [graded=0] [linear=direct] [old=/path/to/research/code]`, a
circuit one with `python docs/dev/profile_2d/time_circuit.py NT NE [linear=direct] [old=...]`, a thermal one with
`python docs/dev/profile_2d/time_thermal.py N [axi=1] [old=...]`. The HTS14 rows: `python docs/dev/profile_2d/time_hts14.py [ramp=short] [old=/path/to/research/repo]`. The compressed rows: `python docs/dev/profile_2d/time_compress.py [lines=3] [ne=20] [T=100] [picard=1] [dense=1] [threads=4] [old=...]`.

**Caveat on the 2026-11-26 rows before the compressed ones.** A forgotten background job of the porting session
(a parameter scan, one core at 100 %) ran from about 09:10 to 14:25 that day, so the circuit, thermal and HTS14
rows of that date were measured with one of the machine's six performance cores taken, old and new code alike.
The compressed rows were measured after it was stopped; the dense HTS14 time re-measured then (3.4 s for the
100 s case) agrees with the earlier 3.5 s, so the effect was small. Ratios stand; treat absolute times of that
day as up to one core pessimistic.

**Caveat on the 2026-11-25 rows at N = 4000.** A video call started on the machine during that afternoon. The
0.8.0 times up to N = 2000 were reproduced several times before and during it and agree. The 0.7.0 time at
N = 4000 (582 s) and the last 0.8.0 time (145 s; 158-164 s for two earlier variants) were each measured once,
during the call but before it loaded the machine visibly. Later the same afternoon the load multiplied every
time by 4-6 (E1: 7.1 s instead of 1.19 s, code unchanged), which shows how much a busy machine can distort a
BLAS-bound run. Treat "4.0" as "about 4"; re-measure both on a quiet machine before quoting it.

## Project-Rat's MLFMM against the H-matrix (2026-11-29, 0.57.0)

Open since `PROFILE_3D.md` section 7, which had RAT on a laptop CPU only, 6 to 10 times slower per product than
the H-matrix at 2e4. **RAT's MLFMM on a GPU beats our H-matrix on a GPU at every size from 1e4 to 1e6, in both
geometries, on product time (2 to 8 times), set-up (15 to 600 times) and GPU memory (1.5 to 30 times); at 1e6
the H-matrix cannot reach 1e-3 at all inside 64 GB, and RAT does it in 33 to 41 ms with 0.7 to 1.9 GB. On a CPU
the H-matrix's product is faster than RAT's, 2.4 to 16 times at 1e-5 but only 1.1 to 5 times at 1e-3, the gap
closing with N; with its set-up counted it pays off after 21 products (sheets 1e5, 1e-5) to about 1700 (sheets
2.9e5, 1e-3).** Recommendation below.

**What was measured.** The same kernel on both sides: sum over j != i of Q_j / |x_i - x_j| for N vector charges at
the N source points. RAT's point-current elements (`CurrentSources`, van Lanen kernel off) compute exactly this
times 1e-7: RAT's own direct sum agrees with ours to 1.1e-15 to 2.1e-15 (sheets 1e4 and 3.24e4, sphere 1e4,
3e4 and 1e5).
Two geometries: points on a jittered lattice in a ball of radius 0.1 m, and the centroids of 20 stacked tapes
4 mm wide, 0.3 mm apart (`stack_cable`), the thin-sheet case where RAT's interaction list matters. Accuracy is
e_max = max_i |Y_i - R_i| / max_i |R_i| against a direct sum on 1000 sample targets. Each code was swept: the
H-matrix over tol 1e-2 to 1e-7 (leaf 64, eta 1.5), RAT over num_exp 2 to 12 with the small and the large
interaction list (`L` below), and fp32 and fp64 device builds. The table takes the cheapest configuration that
reaches the target: the loosest tolerance, the lowest num_exp. A product is what a solver does at each Krylov
step: the vector to the device, the product, the result back (H-matrix `to_device("gpu")` then `apply`; RAT
`set_currents` then `calculate`), timed as the mean of 5. Set-up is the build of the operator (H-matrix) or of
the tree and its interaction lists (RAT `setup`). Memory is peak host RSS on the CPU columns, and on the GPU
columns the device's own use from nvidia-smi, including the 0.5 GB CUDA context; RAT's shortest GPU runs ended
between two polls ("n/a").

**Node.** lxplus batch, 8 threads (`NUMBA_NUM_THREADS`, `RAT_NUM_THREADS`), one node type per row: AMD EPYC 7313
with an NVIDIA A100-PCIE-40GB up to 3e5, Intel Xeon Platinum 8468 with an H100 NVL at 1e6. Both codes ran in the
same job on the same node. RAT 3.003.2, built as in `RAT_BUILD.md`, fast math on (RAT's default). Scripts:
`profile_3d/rat_vs_hmat.py` (the benchmark), `rat_bench.cpp` (RAT's driver), `rat_build.sh`, `rvh_table.py`
(this table, from the jobs' jsonl files). Entries: set-up s / product ms / memory GB (e_max reached, setting).

e_max <= 1e-3:

| geometry | N | H-matrix CPU | H-matrix GPU | RAT CPU (fp64) | RAT GPU fp32 |
|---|---|---|---|---|---|
| sheets | 1e4 | 1.6 / 12 / 0.28 (4.7e-4, tol 1e-4) | 2.0 / 33 / 0.62 | 0.1 / 63 / 0.19 (6.7e-4, p=3 L) | 0.1 / 10 / 0.42 (4.6e-4, p=6) |
| sheets | 3.24e4 | 4.1 / 52 / 0.80 (2.5e-4, tol 1e-4) | 4.7 / 40 / 1.32 | 0.1 / 84 / 0.21 (6.2e-4, p=5) | 0.1 / 9 / 0.42 (6.2e-4, p=5) |
| sheets | 1.02e5 | 25.2 / 205 / 3.09 (3.2e-4, tol 1e-4) | 27.0 / 44 / 3.80 | 0.2 / 499 / 0.34 (8.7e-4, p=5) | 0.2 / 16 / 0.45 (8.7e-4, p=5) |
| sheets | 2.92e5 | 114 / 830 / 13.2 (3.0e-4, tol 1e-4) | 121 / 147 / 13.8 | 0.3 / 896 / 0.44 (7.5e-4, p=5) | 0.2 / 20 / 0.52 (7.5e-4, p=5) |
| sheets | 1e6 (H100) | not reached: tol 1e-2 gives 2.0e-2 with 20.8 GB of operator; tol 1e-3 (29 GB) refused | same; tol 1e-2 used 48 GB of the H100 | 0.6 / 1287 / 1.34 (7.0e-4, p=5) | 0.7 / 41 / 1.89 (7.0e-4, p=5) |
| sphere | 1e4 | 3.0 / 20 / 0.40 (1.6e-4, tol 1e-4) | 3.5 / 43 / 0.81 | 0.1 / 34 / 0.19 (7.2e-4, p=5) | 0.1 / 9 / 0.42 (7.2e-4, p=5) |
| sphere | 3e4 | 8.0 / 99 / 1.27 (2.6e-4, tol 1e-4) | 8.9 / 44 / 1.79 | 0.1 / 267 / 0.25 (9.4e-4, p=5) | 0.1 / 11 / 0.54 (9.4e-4, p=5) |
| sphere | 1e5 | 40.2 / 356 / 5.71 (2.2e-4, tol 1e-4) | 43.6 / 83 / 7.04 | 0.2 / 418 / 0.29 (5.9e-4, p=5) | 0.2 / 14 / 0.44 (5.9e-4, p=5) |
| sphere | 3e5 | 170 / 1310 / 22.7 (2.6e-4, tol 1e-4) | 180 / 221 / 24.2 | 0.3 / 2186 / 0.69 (6.5e-4, p=5) | 0.3 / 27 / n/a (6.5e-4, p=5) |
| sphere | 1e6 (H100) | not reached: tol 1e-2 gives 2.0e-2 with 30.3 GB; tol 1e-3 (42 GB) refused | same; tol 1e-2 used 71 GB of the H100 | 0.5 / 1361 / 1.01 (6.7e-4, p=5) | 0.5 / 33 / 0.66 (6.7e-4, p=5) |

e_max <= 1e-5:

| geometry | N | H-matrix CPU | H-matrix GPU | RAT CPU (fp64) | RAT GPU fp32 |
|---|---|---|---|---|---|
| sheets | 1e4 | 1.6 / 14 / 0.32 (2.7e-6, tol 1e-6) | 1.9 / 31 / 0.68 | 0.2 / 218 / 0.41 (4.5e-6, p=7 L) | 0.3 / 13 / n/a (2.9e-6, p=12) |
| sheets | 3.24e4 | 4.5 / 74 / 1.16 (1.6e-6, tol 1e-6) | 5.2 / 41 / 1.60 | 0.3 / 294 / 0.42 (4.0e-6, p=7 L) | 0.4 / 14 / n/a (3.0e-6, p=12) |
| sheets | 1.02e5 | 25.2 / 334 / 5.08 (2.4e-6, tol 1e-6) | 28.2 / 49 / 6.07 | 0.3 / 1530 / 0.52 (9.9e-6, p=6 L) | 0.3 / 24 / 0.48 (9.9e-6, p=6 L) |
| sheets | 2.92e5 | 124 / 1366 / 22.1 (3.1e-6, tol 1e-6) | 131 / 186 / 20.4 | 0.4 / 3227 / 0.75 (7.1e-6, p=10) | 0.4 / 33 / 0.42 (7.5e-6, p=10) |
| sheets | 1e6 (H100) | not reached | not reached | 1.0 / 4546 / 2.40 (8.6e-6, p=6 L) | 1.0 / 99 / 2.42 (6.1e-6, p=12) |
| sphere | 1e4 | 3.5 / 27 / 0.51 (1.5e-6, tol 1e-6) | 4.1 / 35 / 0.98 | 0.2 / 181 / 0.39 (3.5e-6, p=7 L) | 0.3 / 11 / 0.43 (2.1e-6, p=12) |
| sphere | 3e4 | 8.0 / 125 / 1.92 (1.6e-6, tol 1e-6) | 9.1 / 46 / 2.45 | 0.3 / 1383 / 0.48 (3.1e-6, p=7 L) | 0.3 / 22 / 0.47 (3.4e-6, p=7 L) |
| sphere | 1e5 | 43.0 / 570 / 9.59 (1.5e-6, tol 1e-6) | 47.0 / 103 / 9.97 | 0.3 / 1778 / 0.52 (4.6e-6, p=7 L) | 0.4 / 20 / n/a (2.9e-6, p=12) |
| sphere | 3e5 | not reached: tol 1e-5 gives 1.8e-5 (16.8 GB of operator, 32 GB of the A100); tol 1e-6 refused | same | 0.6 / 14148 / 1.28 (3.8e-6, p=7 L) | 0.7 / 117 / 0.99 (3.6e-6, p=7 L) |
| sphere | 1e6 (H100) | not reached | not reached | 0.7 / 5340 / 1.60 (6.3e-6, p=7 L) | 0.7 / 63 / 1.34 (3.4e-6, p=12) |

The H-matrix GPU column reaches the same e_max as its CPU twin (the same operator, equal to 1e-15). "Refused"
is the benchmark's own guard: the next tolerance's estimated operator, times 2.2 for the working copies, above
85 % of the job's memory (48 GB at 3e5, 64 GB at 1e6). RAT's fp64 device build gives the same e_max as fp32 at
the same speed on the A100 and H100 (rvh_table.py prints it); fp32 reached 2.9e-6, below the 1.5e-5 that RAT's
comments give as its single-precision floor. The CPU-only twins on Xeon 4216 batch nodes (`jobs=rvhcpu_`) give the
same picture for the H-matrix, 1.3 to 2.4 times slower.

What the numbers mean:

- **Set-up.** RAT builds its tree in 0.1 to 1 s at every size; the H-matrix takes 1.6 s at 1e4 and 2 min at 3e5,
  growing like N log N with a large constant (the ACA of every far block). For a fixed geometry that is paid once
  per run and is not what decides; for a geometry that changes every step (a moving or deforming conductor,
  a Kc(B) field on a remeshed front, a time-dependent iron mesh) it decides everything.
- **Memory at large N.** The H-matrix stores the operator: 13 to 23 GB at 3e5 for 1e-3, and 1e-3 at 1e6 would need
  42 GB of blocks, which neither the 64 GB job nor the 94 GB H100 holds with its working copies. RAT stores
  multipole and local expansions, not the operator: under 2.5 GB at every size measured. **Above about 3e5 points
  the H-matrix is memory-bound and the MLFMM is not.**
- **Product on a GPU.** RAT fp32 is 9 to 41 ms for 1e-3 from 1e4 to 1e6; our H-matrix 33 to 221 ms up to 3e5.
  At 1e4 the H-matrix GPU path is slower than its own CPU (33 against 12 ms: launch and transfer overhead), RAT's
  is not. RAT's advantage is 2 to 6 times up to 1e5 and 5.6 to 8.2 times at 3e5. At 3e5 sphere points and 1e-5,
  where the H-matrix stops at 1.8e-5, RAT's GPU takes 117 ms and its CPU 14 s per product.
- **Product on a CPU.** Here the H-matrix is faster on the same 8 threads: 2.4 to 16 times at 1e-5, but at 1e-3
  only 5.3 times at 1e4 falling to 1.1 at 2.9e5 sheets and 1.7 at 3e5 sphere. Break-even counting the set-up:
  sheets at 1e5 and 1e-5, 25.2 s + 0.334 s per product against 0.3 s + 1.53 s, so 21 products; sheets at 2.9e5
  and 1e-3, 114 s + 0.830 s against 0.3 s + 0.896 s, so about 1700. A solver does thousands per operator, so on a
  CPU with a fixed geometry the H-matrix stays the right path up to about 1e5; above that, and for 1e-3, the two
  are close on a CPU and RAT's memory decides.
- **Thin sheets do not hurt RAT at these settings.** The large interaction list helps at 1e-5 on the CPU at
  some sizes (p=7 L against p=10 or 12), not on the GPU, where more expansion orders cost little.

**Recommendation: build an MLFMM path for the far field on the GPU, by linking RAT, for N above about 3e4, and
keep the H-matrix for CPU runs.** Specifically:

1. A far-field operator with the same `apply` interface as `PointHMatrix`, backed by RAT's MLFMM through a small
   C++ extension (RAT is MIT; link, do not copy: nothing in `THIRD_PARTY.md` changes for linking), chosen by
   `compress=dict(device="gpu")` above a size threshold. Where it would land first: the sphere and SCSC whole runs
   that 0.55.0 made 2.2 and 1.45 times faster with the H-matrix on the GPU.
2. Below about 3e4, and on any CPU-only run with a fixed geometry, keep the H-matrix: its product is faster there.
3. Above about 3e5, the MLFMM is the only one of the two that fits; that is the size at which 3D coils with
   Kc(B) are heading.
4. ~~What the MLFMM does not give: the near-field blocks, which the H-matrix also supplies to the preconditioner
   (`M_near`).~~ **Corrected the same day: wrong.** Every far field in the package is already the point kernel over
   all pairs plus a sparse exact-minus-point correction `C`, and none of the preconditioners reads the H-matrix
   (`near_matrix` and `Lnear` come from the near pairs, `pc="hlu"` from `entry_blocks`). The MLFMM replaces
   `H.apply` alone. What does need agreeing is that it reproduces exactly the point kernel `C` was made against
   (images, needle sub-points, RAT's 1 um mask), and the accuracy, which was measured the same day: on SCSC and Pancake3D the
   H-matrix at tol 1e-4 gives the same results as at 1e-7 (within 2e-5, no GMRES failure), so RAT's fp32 build at
   num_exp 5 to 6 suffices. The fear that eta_min 1e-7 lay below the MLFMM's "noise" was a confusion of truncation
   (a fixed linear change of the operator) with rounding. Draft: `MLFMM_FARFIELD.md`. The field for Kc(B) (`SheetField`, a tree code with no
   stored operator) is a different competitor and is to be measured separately, not given the 3e4 threshold.

Caveats: RAT's timed products reuse the same currents (`set_currents` is called each time, so RAT recomputes); RAT's
GPU memory on short runs is a polled lower bound or missing; the 1e6 rows ran on the H100 node type, not the A100.
Timings are single jobs, not repeats: the product time of the same H-matrix configuration varied by about 20 %
between two jobs on the same node type (sphere 1e5, tol 1e-5: 482 and 570 ms).

## Trees for the three quadratic 3D field paths (`at_points`, `TetField`, `IronFieldTree`, 0.85.0)

Audit item R3: `SheetField.at_points`, the volume conductor's field (`tet3d.field`, in `Model3D._volume_field`) and
`Iron3D.field_operator` were direct sums or a dense map, quadratic in size. All three now sum fixed points with a
`em3d.field.PointTree` (Barnes-Hut, moments to third order); what is near is exact as before. The old paths stay
as the reference (`at_points(method="direct")`, `tet3d.field`, `field_operator(method="dense")`).

Measured old against new in one job: `20261130_093357_r3-field-trees-o3_29cd60` (lxplus batch, 8 threads,
`NUMBA_NUM_THREADS=8`; the script is in the job's payload, `bench_r3.py`). That node was 2.6 times slower than
the one of the first job (`20261130_085523_r3-field-trees_b48816`, same direct sum 10.3 s against 27.0 s): read
the ratios, not the seconds. "Again" is a second call on the same points (the tree and the near pairs are kept);
JIT compilation (66 s in all) is excluded. Errors: largest over the largest field, against the old path.

**`at_points`**: a 16- or 8-tape `stack_cable`, random currents, 20 000 points 1 to 3 mm below the stack.

| Triangles (7-point sources) | direct | tree, first call | tree, again | speed-up | error | theta 0.1: again / error |
|---|---|---|---|---|---|---|
| 4 800 (33 600) | 34.2 s | 1.49 s | 0.45 s | 76 | 8.2e-8 | 0.26 s / 5.3e-6 |
| 19 200 (134 400) | 19.7 s | 2.31 s | 1.20 s | 16 | 1.5e-7 | 0.61 s / 6.0e-6 |
| 76 800 (537 600) | 19.2 s | 8.04 s | 5.02 s | 3.8 | 5.0e-7 | 1.91 s / 1.3e-5 |
| 96 000 (672 000) | 27.0 s | 9.42 s | 5.58 s | 4.8 | 3.5e-7 | 2.01 s / 1.4e-5 |

(The direct sum of the smallest case is slower than of the next, on both nodes: not explained.) On the large stacks the gain is only 4 to 5 at the default `points_theta` 0.05, 13 at 0.1: at an
accuracy of 1e-7 a Barnes-Hut walk per target opens nearly every cell within a few mm of a dense stack. With
moments to second order only (`c5ca100`, first job) it was 1.4 at theta 0.025. What would gain the factor of 10 to
100 the audit expected is a dual-tree or FMM evaluation (targets clustered too), not a smaller theta.

**`TetField`** (8 points per tetrahedron, exact within 4 longest edges, theta 0.05): a 0.1 x 0.1 x 0.005 m plate,
5000 points, half in a layer 0.5 to 3 mm above it and half at centroids inside it.

| Tetrahedra | `tet3d.field` | set-up | first call | again | speed-up | error |
|---|---|---|---|---|---|---|
| 10 800 | 12.9 s | 0.30 s | 2.37 s | 0.63 s | 21 | 3.1e-7 |
| 45 000 | 49.1 s | 1.40 s | 4.77 s | 1.92 s | 26 | 2.9e-7 |
| 115 200 | 121.3 s | 4.65 s | 9.34 s | 4.67 s | 26 | 3.6e-7 |

**`IronFieldTree`** (theta 0.05) against the dense operator in float32, as the model holds it: an iron slab
0.2 x 0.2 x 0.02 m, a random iron state, points 1 to 5 mm above it. Error against the float64 dense operator on
2000 of the points; the float32 operator's own error in the last column.

| Boundary triangles / points | dense: GB, build, product | tree: MB, build, product | tree error | float32 error |
|---|---|---|---|---|
| 4 080 / 20 000 | 1.5, 39 s, 0.039 s | 39, 0.68 s, 1.14 s | 2.3e-8 | 6.4e-7 |
| 15 360 / 20 000 | 5.5, 169 s, 0.16 s | 43, 1.09 s, 1.97 s | 3.5e-7 | 1.7e-6 |
| 33 840 / 20 000 | 12.2, 408 s, 0.44 s | 47, 1.61 s, 3.70 s | 1.6e-6 | 1.6e-5 |
| 80 640 / 100 000 | 145 (refused) | 169, 4.4 s, 21.3 s | | |

The tree is more accurate than the float32 operator throughout and needs a hundredth to a thousandth of the memory, but each
product costs 7 to 30 dense products: a run of a thousand coupling iterations pays less for the dense build where it
fits. So `method="auto"` (what `Model3D` takes) keeps the dense operator up to `max_bytes` (8 GB) and takes the tree
only where the dense one used to be refused. At 1e5 sheet centroids that is the difference between possible and not;
21 s per coupling iteration on this node is the next thing to make faster.

## The near part of the sheet field, compiled (`SheetField`, 0.64.0)

`docs/dev/profile_3d/time_near_build.py`: 21 flat tapes of 2 mm, 50 um apart, 20 mm long with 3 periodic images
each way; M3 Max, 18 threads unless stated. The old build is the same release with `near_build="numpy"`.

| Triangles | Near pairs (per triangle) | numpy build (to 0.63.0) | compiled, 18 threads | compiled, 4 / 1 thread | Stored |
|---|---|---|---|---|---|
| 12 096 | 38.6 M (3193) | 49.8 s, 1289 ns per pair | **0.5 s**, 12 ns per pair | 1.3 s / 4.6 s (33 / 119 ns) | 778 MB |
| 32 256 | 188.8 M (5852) | not run (about 4 min by the rate above, and more by its temporaries) | **2.7 s**, 14 ns per pair | | 3.8 GB |

A factor of 100 on 18 threads and 11 on one. The cable project measured 6.4 us per pair for the old build at its
full size (571 s for 89 M pairs), five times the rate here: there the temporaries of 2 GB each were the cost.
`tri3d.potential_gradient` alone, 400 000 random pairs: 108 ms in numpy, 2.7 ms compiled.

## CHOLMOD for sparse SPD factorisations (`linalg.factor`, 0.90.0, D40)

Job `20261130_101025_cholmod_team7_iron_fd761c` (lxplus, 8 cores, cholespy 2.2 installed in the job), the same
job with `REBCO_AI_CHOLMOD=off` and `auto`:

| case | SuperLU | CHOLMOD | results |
|---|---|---|---|
| TEAM 7 h4, 89 886 unknowns: frequency solve 50 Hz / 200 Hz (26 / 46 GMRES) | 63.9 s / 88.7 s | 50.8 s / 79.3 s | P, Bz, |J|max, x identical to 1.6e-14 |
| 3D iron, `time_iron.py h=8` (153 000 tets): set-up / nonlinear solve / field operator | 98.5 / 153.5 / 23.6 s | 83.0 / 135.1 / 16.8 s | 9 Newton, residual 3.8e-10 both |
| 3D Laplacian, 216 000 unknowns (Mac M5 Pro): factorisation / one solve | 224.8 s / 3.7 s | 51.7 s / 82 ms | 4.2e-14 |

The whole-solve gains are 1.1-1.25x: in TEAM 7's frequency domain the H-matrix products and the near field's
set-up dominate, in the iron its BEM. The factorisation itself is 4x faster, the solves 45x.
## Dense factorisation of the near field (`linalg.factor`, 0.84.0, audit R2)

The near-field preconditioners factorised with SuperLU, serial, whatever the matrix. The near field of an integral
operator is sparse in name only: on the 8-tape stack (`time_stack.py N=8 nu=20 nz=20 compress=1 steps=40`, 3047
unknowns) `M_near/dt + J` holds 716 entries per row, 23 % of n^2, and SuperLU fills it to 57 %. `linalg.factor.factorize`
now takes LAPACK's blocked, threaded dense route when nnz >= 5 % of n^2 (or n <= 200) and the n^2 doubles fit in 1 GB
(n <= 11 180): Cholesky where the caller knows the matrix is SPD, LU otherwise, and from the fifth solve on the explicit
inverse, so that a preconditioner application is one threaded matrix-vector product. Below the threshold the caller's
own SuperLU call is unchanged. `REBCO_AI_DENSE_FACTOR=off` restores the old route for comparisons.

All on lxplus batch, 8 cores (Intel Xeon Silver 4216), OpenBLAS 0.3.34, `NUMBA_NUM_THREADS=8`.

**One matrix of the stack** (`dense_factor.py capture`, job `20261130_005249_dense-lu-stack_e0ca1a`):

| | SuperLU (before) | dense LU | dense Cholesky + inverse (used) |
|---|---|---|---|
| factorisation | 1.23-1.26 s | 0.06-0.07 s | 0.13 + 0.07 s |
| one solve | 3.9-5.0 ms | 2.1-3.3 ms (serial triangular) | 0.45-0.49 ms (`dgemv`) |
| agreement | | 1.8e-12 | 1.3e-12; inverse against factor 1.3e-15 |

**The whole run** (same job, `where.py`):

| | run (total) | factorisation | triangular | factorisations | Newton | GMRES | loss per cycle (J/m) |
|---|---|---|---|---|---|---|---|
| SuperLU, two runs | 75.9-100.0 s (82.2-109.5) | 28.8-29.5 s | 10.1-10.4 s | 23 | 346 | 2517 | 4.61121e-3 |
| dense, refresh cost counted at face value | 49.6-50.3 s (56.2-56.3) | 1.7-1.8 s | 2.5-2.9 s | 11 | 372 | 3351 | 4.61136e-3 |
| **dense, BLAS-3 weighted 1/16 (as released)** | **41.6 s (47.5)** | 3.3 s | 2.0 s | 20 | 340 | 2405 | 4.61002e-3 |

1.7-2.3x on the whole run; factorisation and triangular solves from 39-40 s to 5.3 s. The far field is now the largest
share (29 %), with the near field's products (21 %) and Kc(B) (16 %).

*The refresh cost model.* `Model3D` replaces a preconditioner once the extra GMRES iterations it costs add up to a new
factorisation, both counted in multiply-adds. Counted at face value a dense factorisation (n^3/2 with the inverse)
looked five times dearer than SuperLU's (0.29 n^3/3) while it is six times faster, so the model kept stale factors
twice as long: 11 factorisations instead of 23 and 33 % more GMRES. A multiply-add of the dense route now counts
`BLAS3_WEIGHT = 1/16` (measured: 7e10 per second for Cholesky and inverse, 2.2e9 for SuperLU, 32x), which brings the
counts back near SuperLU's. The loss moves by 2.6e-4: the run has 7-9 Kc(B) fallbacks either way and the Newton path
differs with them; the two routes' solves agree to 2e-12.

**The threshold** (`dense_factor.py sweep`, job `20261130_005248_dense-lu-sweep_7b5012`; synthetic SPD near fields of a
flat region, SuperLU with `MMD_AT_PLUS_A`):

| n | nnz/n^2 | SuperLU fill | SuperLU | dense Cholesky + inverse | solve SuperLU | solve dense (inverse) |
|---|---|---|---|---|---|---|
| 1000 | 0.047 / 0.191 / 0.386 | 0.15 / 0.41 / 0.61 | 7 / 24 / 68 ms | 15-17 ms | 0.13 / 0.23 / 0.35 ms | 0.14 ms |
| 2000 | 0.047 / 0.192 / 0.387 | 0.18 / 0.44 / 0.61 | 34 / 124 / 335 ms | 52-55 ms | 0.48 / 0.82 / 1.33 ms | 0.22-0.27 ms |
| 4000 | 0.048 / 0.192 / 0.387 | 0.20 / 0.46 / 0.61 | 0.22 / 0.83 / 2.69 s | 0.30-0.31 s | 1.9 / 3.8 / 5.1 ms | 0.7-1.2 ms |
| 8000 | 0.019 / 0.048 / 0.193 / 0.388 | 0.11 / 0.21 / 0.46 / 0.62 | 1.4 / 1.1 / 6.5 / 18.5 s | 1.22-1.29 s | 7.0 / 8.9 / 13.7 / 20.4 ms | 3.7-10 ms |

With about a hundred solves per factorisation (a preconditioner's), the two routes break even at 5-10 % for n = 1000-4000
and at 2-5 % for n = 8000; at 20 % the dense route is 2-5x faster, at 40 % 4-15x. LAPACK's own triangular solves
(`lu_solve`, `cho_solve`) are serial and as slow as SuperLU's (15 ms at n = 8000): the inverse is what makes the
solves fast. On OpenBLAS `cho_factor` was slower than `lu_factor` (0.13 against 0.07 s at n = 3047); on Accelerate
the other way round (0.08 against 0.12 s).

**Not changed.** TEAM 7 h4 (`team7.py`, 103 371 tetrahedra, 89 886 unknowns, job
`20261130_005249_dense-lu-team7_fe047a`): the volume preconditioner has nnz/n^2 = 1.6e-4 and stays on SuperLU, 5 s per
factorisation and 68 ms per solve (2 factorisations and 156 solves, 6 % of the run; the set-up is 59 %, the far field
30 %). The FEM matrices measured sparse in the unit tests and grow sparser with size: the 3D iron tangent and its other
solves (`em3d/iron.py`, 0.2-0.5 % of n^2), `em2d/iron.py` (2 %), `thermal/fem.py` (0.3 %). They keep SuperLU.

*What a supernodal threaded factoriser would add* (CHOLMOD, MUMPS, Pardiso; not added): the matrices between the two
regimes. TEAM 7's 5 s factorisation and 68 ms solve, the 3D iron's FEM tangent refactorised every Newton iteration,
and near fields too large for the dense budget (more than 11 180 unknowns) or between 0.1 % and 5 % dense, where
SuperLU is serial and fills heavily (the 8000-row sweep: 11-21 % fill at 1-5 % density).

## Volume near field: one evaluation per pair, graded by distance (`volume.pair_values`, 0.89.0, audit R4)

Before, `near_values` integrated every near pair of tetrahedra twice, the exact potential of one at the 27 points of
the other and the other way round, and averaged, whatever the distance. Now each unordered pair is integrated once, by
a rule that is symmetric in the two by construction (`tet3d.pair_integrals_graded`, compiled and prange-parallel):

- pairs that share a vertex, an edge or a face: the old rule (exact inner potential both ways, averaged), equal to the
  old values to 1e-14. The exact potential now takes its geometry once per tetrahedron, the four vertex distances
  once, one logarithm per tetrahedron edge (it is the same in both faces) and one atan2 per face edge, not two:
  about 2x per point;
- pairs apart: Gauss-Gauss, 1 / |r - r'| between the points of two rules, 64 x 64 for q < 1, 27 x 27 for 1 <= q < 1.5,
  the symmetric 14-point degree-5 rule (`tet_rule_14`) beyond; q = (|c_i - c_j| - r_i - r_j) / (2 max(r_i, r_j)),
  the gap between the spheres about the centroids that hold the two, over the larger diameter (`tet3d.pair_geometry`).

`near_rule="uniform"` keeps the old rule (with one evaluation per pair). All on lxplus batch, 8 cores (Xeon Silver
4216); script `profile_3d/vol_near_rule.py`, and the audit's `bench_vol.py` with the old code.

**The order table, by measured error** (largest relative error per class against the exact-inner rule with 216
outer points; in brackets against the old values; TEAM 7 h4, job `20261130_095955_volnear-team7-table_2bc0be`):

| class | share | GG 8 | GG 14 | GG 27 | GG 64 | old (exact inner, 27, both ways) |
|---|---|---|---|---|---|---|
| sharing a face | 0.017 | 9e-2 | 9e-2 | 5e-2 | 3e-2 | 7e-4 |
| sharing an edge | 0.056 | 3e-2 | 1e-2 | 9e-3 | 4e-3 | 8e-4 |
| sharing a vertex | 0.210 | 6e-3 | 2e-3 | 9e-4 | 1e-4 (4e-4) | 3e-4 |
| apart, q < -0.25 | 0.007 | 4e-3 | 3e-4 | 4e-4 | 5e-5 (3e-4) | 2e-4 |
| q -0.25..0 | 0.141 | 2e-3 | 2e-4 | 1e-4 | 1.2e-5 (6e-5) | 5e-5 |
| q 0..0.25 | 0.376 | 7e-4 | 6e-5 | 3e-5 | 1.6e-6 (1.7e-5) | 1.5e-5 |
| q 0.25..0.5 | 0.192 | 6e-4 | 2e-5 | 2e-5 | 5.5e-7 (1e-5) | 1e-5 |
| q 0.5..0.75 | 0.001 | 2e-4 | 3e-6 | 3e-6 | 5e-8 (1.2e-6) | 1.3e-6 |

On the structured box (48 000 tetrahedra, job `20261130_095954_volnear-48k-new_88ad6b`) the same picture an order
lower: the old rule 9e-5 to 1.2e-4 on touching pairs, 2.5e-5 to 3.6e-5 at q < 0, 9e-6 at 0..0.25; GG 64 3e-6, 3e-7.
**The old 27-point values are themselves 1e-5 to 2e-4 off on pairs apart**, so against them the new entries move by
up to 4e-5 (box) and 4e-4 (TEAM 7), rms 6.5e-6 and 3.2e-6, while being 5-20x nearer the integrals. Touching pairs
need the exact inner potential (Gauss-Gauss 64 is 3e-2 off on a shared face). At q >= 1 (only with `near_factor`
above about 2.5; measured on a Delaunay ball at near_factor 4) GG 27 is 3e-7 and GG 14 1e-7, as near as the old rule.
The near field at `near_factor = 1.5` reaches q of about 0.75: in practice everything apart is GG 64.

**Time** (8 cores):

| | 48 000 tets, 9.27 M pairs | TEAM 7 h4, 103 371 tets, 11.2 M pairs |
|---|---|---|
| pair integrals, old (both orders) | 92-101 s | 123 s |
| the same rule once per pair | 41 s | 64 s |
| graded (as released) | **27 s** (3.4-3.7x) | **48 s** (2.6x) |
| `VolumeInductance`, old code | 123 s (`20261130_095955_volnear-48k-old_a0f485`) | |
| `VolumeInductance`, new | 61-70 s | 55 s (72 s with the uniform rule) |
| TEAM 7 frequency run (`team7.py`, `where.py`): set-up / run | | 224.8 / 385.9 s -> **104.2 / 249.5 s** |

TEAM 7 runs: old `20261130_095956_volnear-team7-old_19d15a`, new `20261130_095954_volnear-team7-new_21389f`. The
whole run is 1.55x faster; set-up from 58 % to 42 % of it, and the far field (43 %) is now the largest part. The pairs
are no longer the whole of `VolumeInductance`: at 48 000 tetrahedra 61 s = 27 s pairs + 6 s H-matrix + 28 s
elsewhere (near pairs, the two sparse assemblies of C and of `Lnear = W^T P_n W`; not profiled further).

**Accuracy of the operator** (L x, graded against the old rule, same H-matrix):

| | random x | eddy currents of a field ramp (R x = -b) |
|---|---|---|
| box, 48 000 tets | 2.3e-5 (far field at tol 1e-5 alone: 3.9e-5) | **2.7e-7** (far field alone: 1.3e-5) |
| TEAM 7 h4 | 8.6e-6 | **7.0e-7** |

For a physical current the product moves by 2-7e-7, about a fiftieth of what the far field's own tolerance moves it.
For a random vector, which weighs the near field far more, it moves by 1-2e-5, comparable to the far field's
tolerance; both rules are then 3.4e-4 from the reference operator (216 points, tol 1e-8), the touching pairs' error,
which neither rule changes. **TEAM 7, old against new** (out.npz): power 3.2e-8 (50 Hz) and 9.2e-8 (200 Hz), Bz on
the two lines 1e-8 to 2.3e-8, |J|max 2.5e-9 and 2.9e-8, the solution 1.6e-8 and 4.8e-8; GMRES counts identical (26, 72).

*What a GPU kernel would add* (not done): the per-pair work is pure arithmetic with no memory traffic beyond 24
coordinates, ideal for CUDA. After this change, on TEAM 7, roughly 18 of the 48 s are the touching pairs' exact
potential (28 % of the pairs, transcendentals) and 30 s the 64 x 64 reciprocal square roots of the pairs apart
(inferred from the uniform rule's 64 s for all pairs). Cheaper on the CPU: GG 27 for q >= 0 would roughly halve those
30 s at twice the old rule's error there (3e-5 against 1.5e-5); not taken. Expected 10-30x on the pair integrals; on TEAM 7 that is
at most the 48 s of 104 s of set-up, so the sparse assembly and the far field would then dominate.

## The memory of building the compressed 3D inductance (0.80.0)

Peak resident memory above the start of the process, `CompressedInductance` alone, on the striated stack mock
(21 layers, 3 periodic images each way, extruded rule, tol 1e-5; M3 Max). Table and what is not fixed:
KNOWN_ISSUES 0.80.0. Where the old build's 3.65 GB at 15 120 triangles went, by the high-water mark after each
stage: 2.36 GB when the near pairs were integrated, 2.68 after the lists were joined, 3.59 after the
symmetrisation, 3.80 after the preconditioner's pairs were joined. Set-up time 17 s against 19 to 20 s.

## Several far points per triangle in the compressed inductance (`compress=dict(far_points=6)`, 0.73.0)

`docs/dev/profile_3d/time_far_points.py layers=21 ny=20`: a mock of a striated cable's stack, 21 layers 50 um
apart, tapes of 5 filaments of 0.392 mm with 10 um grooves, elements 1 mm long, 7560 triangles, 3 periodic images
each way, tol 1e-5; M3 Max. The difference is that of a product with a random state against the first row.

| `CompressedInductance(...)`, all with the extruded pair rule | Set-up | Near pairs (per triangle) | Stored | Product | Difference |
|---|---|---|---|---|---|
| `far_points=6, near_factor=2` (the reference here) | 5 s | 11.1 M (1463) | 194 MB | 5 ms | |
| default | 9 s | 23.6 M (3126) | 325 MB | 5 ms | 7.0e-4 |
| `needle_far=10` | 8 s | 20.4 M (2694) | 308 MB | 6 ms | 7.3e-4 |
| `far_points=6, near_factor=1` | 2 s | 3.5 M (459) | 103 MB | 5 ms | 5.3e-4 |
| `far_points=6, near_factor=1, needle_far=10` | 3 s | 4.3 M (573) | 120 MB | 5 ms | 5.3e-5 |

Without the extruded rule the first four rows have the same pairs and megabytes; the general rule's own error on
the groove needles is then 5e-3 of the product (the difference between the two rules at the same far field).

## A striated tape as an anisotropic sheet with a filament cell (`em3d.striated`, 0.70.0, experimental)

Accuracy against the resolved model: `ANISOTROPIC_SHEET.md` section 10 (the table). Times on the M3 Max, both
models dense and implicit Euler at the same steps; the new code is a first build and nothing in it is optimised
but the cells (compiled, parallel over the triangles).

| Tape, 6 filaments | Resolved | Macro with cells |
|---|---|---|
| endless, 250 steps | 424 triangles, 208 unknowns, 2 s | 48 triangles, 20 unknowns, 5 s (760 Newton iterations) |
| 6 mm long, 250 steps | 2544 triangles, 1196 unknowns, 20 s | 288 triangles, 115 unknowns, 3 s (533 Newton iterations) |
| 6 mm long, resolved with 16 elements per filament | 4848 triangles, 2300 unknowns, 75 s | the same |

No claim of speed is made from this: the meshes are too small for it, and the macro model has no compression yet.

## Several far points per triangle in the sheet field (`far_points`, 0.66.0)

A mock of the cable project's striated stack: 21 layers 50 um apart, each tape 5 filaments of 0.392 mm with 10 um
grooves, elements 0.6 mm long, 12 474 triangles (5544 of them needles), 3 periodic images each way; M3 Max, 18
threads. The difference is against the default evaluation, whose own error is about 2e-4.

| Options of `SheetField` | Near pairs (per triangle) | Stored | Build | One evaluation | Difference to the default |
|---|---|---|---|---|---|
| default (one point, near_factor 4) | 39.1 M (3133) | 787 MB | 0.4 s | 27 ms | |
| `needle_far=10` | 23.9 M (1917) | 509 MB | 0.7 s | 43 ms | 6.0e-4 |
| `far_points=3, near_factor=1.5` | 8.8 M (704) | 193 MB | 0.3 s | 37 ms | 3.4e-4 |
| `far_points=6, near_factor=1.0` | 3.4 M (272) | 103 MB | 0.6 s | 56 ms | 4.3e-4 |
| `far_points=6, near_factor=1.0, needle_far=10` | 2.5 M (196) | 91 MB | 0.7 s | 59 ms | 3.7e-4 |
| `far_points=6, near_factor=0.75, needle_far=10` | 1.2 M (93) | 65 MB | 0.7 s | 58 ms | 4.1e-4 |

Sixteen times fewer pairs and a ninth of the memory for an evaluation twice as slow. Against all pairs exact (on 6
layers, 2160 triangles, where that can be computed): 2.3e-4 for the default, 1.3e-4 for the fifth row.

## RAT in process instead of through a pipe (`ext/rat`, 2026-11-30, audit R6, D34 point 4)

The MLFMM far field's product, pipe (n_img x M x 3 float64 to `rat_bench`'s serve mode, image copies stacked in
Python) against the extension (q in, M x 3 out, copies made in C++). Same RAT archive
(`20261129_120717_rat_build_7ca19e`), same node per row, fp32, num_exp 6, GPU. Points on a jittered lattice in a
slab, images periodic -3..3 along z. Mean of 5 products after a warm-up, as `apply` sees it.
Job `20261130_110337_ratext_tests_bench2_c8586f` (`docs/dev/profile_3d/rat_ext_bench.py`, node b9g57n0025).

| points | images (sources) | product, pipe | product, extension | gain | set-up pipe / ext | max |ext - pipe| / max |pipe| |
|---|---|---|---|---|---|---|
| 1e5 | 1 (1e5) | 62 ms | 38 ms | 1.6 | 0.46 / 0.41 s | 2e-16 |
| 1e5 | 7 (7e5) | 116 ms | 60 ms | 1.9 | 1.23 / 1.03 s | 5e-8 |
| 1e6 | 1 (1e6) | 396 ms | 172 ms | 2.3 | 3.0 / 2.4 s | 2e-16 |
| 1e6 | 7 (7e6) | 1224 ms | 381 ms | 3.2 | 11.9 / 9.9 s | 4e-8 |

- **The gain grows with what the pipe carried**: 7e6 sources x 24 bytes = 168 MB per product in, plus the
  `np.vstack` of the copies, against 24 MB of q now. The difference with 7 images is fp32 run-to-run rounding on
  the device (the extension feeds RAT the same w_m q_j bits); without images the two are equal.
- **What remains is RAT**: the extension's own record of RAT's time (`set_direction` to `get_field`, averaged with
  the warm-up product, so an overestimate) is at or above the measured product: the binding adds nothing
  measurable. A further gain needs RAT itself (images inside RAT instead of n_img x M sources).
- **The price is memory in the Python process**: RAT's host side, which lived in the separate process, rose the
  process's resident memory by 0.3 to 0.5 GB at 1e5 points and 1.1 / 2.2 GB at 1e6 (1 / 7 images).
- RAT's 41 ms at 1e6 points of the benchmark (`Project-Rat's MLFMM against the H-matrix`) was on another node and
  point set; here RAT's own product at 1e6 is about 0.16 s.

**Whole run**, SCSC AC loss at 50 mT (`with_rat.py ARCHIVE --ext rat ... scsc.py ac B=0.05 far=mlfmm nexp=6
device=gpu`), both backends one after the other in job `20261130_110337_ratext_scsc_gpu2_9afaf8` (node b9pgpun205,
8 cores):

| backend | set-up | run | Newton / GMRES (failed) | loss J/m per cycle |
|---|---|---|---|---|
| extension | 7.5 s | **181 s** | 654 / 4517 (0) | 1.3765e-3 |
| pipe | 5.0 s | 198 s | 654 / 4534 (0) | 1.3765e-3 |
| pipe, 2026-11-29 (`mlfmm_scsc_gpu`, H100 NVL, 4 cores) | 11.6 s | 217 s | 654 / 4517 (0) | 1.3765e-3 |

9 % on the whole run: at 14 112 triangles (1e5 sources with the images) the product is a small part of a step.
The GMRES count moves by 17 between two pipe runs and the extension run: fp32 rounding on the device, not the
backend. The set-up difference (7.5 against 5.0 s) is not investigated; the extension ran first, in a fresh
process.

## RAT's MLFMM as the far field of whole runs (`compress=dict(far="mlfmm")`, 0.63.0, D34)

Measured on lxplus by the session that wrote the prototype (2026-11-29; `MLFMM_FARFIELD.md`, "Status of the
prototype"); RAT as a separate process, vectors over a pipe, fp32, num_exp 6. Not re-measured at the merge: the
Mac has no RAT build.

| Case | far="mlfmm" on a GPU (H100) | far="hmat", tol 1e-7 | Result |
|---|---|---|---|
| SCSC cable, AC loss at 50 mT, 14 112 triangles, 3 periodic images | 217 s (set-up 11.6 s), 654 Newton / 4517 GMRES, 0 failed | 426 s on a GPU (A100), 617 to 683 s on the CPU, 654 / 4538 | loss 1.3765e-3 J/m per cycle both |
| Pancake3D with heat, 19 200 triangles | 494 s, 187 Newton / 1916 GMRES, 0 failed; operator 345 MB | 611 s on a CPU node, 190 / 1737; 737 MB | the FiQuS table the same but Bz0 at 25 s (-329.86 against -329.85 mT) |

The node types differ between the columns, so the factors are node and code together. Without `far=` nothing
changes: the default path is the same code as in 0.62.0.

### TEAM 7, the bulk T-formulation (`VolumeModel`, 0.72.0, 2026-11-29)

`team7.py mesh=ec3d_team7_h4.npz` (103 371 tetrahedra, 89 886 unknowns), 8 cores and one GPU, jobs `t7h4_*`. The
reference is the H-matrix at tol 1e-8 (frequency domain only); errors are relative to it. The first five rows ran on
the same node (b9g47n4003); the last on another (b9pgpun301), so its time is node and code together.

| far field | operator | power 50 / 200 Hz | Bz on the lines | GMRES 50 / 200 Hz | frequency solves | time domain, 1 period of 50 Hz (BDF3, rtol 1e-4, 126 steps) |
|---|---|---|---|---|---|---|
| H-matrix tol 1e-8 (reference) | 3458 MB | - | - | 26 / 46 | 84 + 106 s | - |
| H-matrix tol 1e-5 | 2139 MB | 5e-7 / 4e-6 | 3e-6 | 26 / 46 | 77 + 91 s | 2702 s, 23.0 GMRES/step |
| RAT fp32, num_exp 6 | 284 MB | 2e-6 / 2e-5 | 2e-5 | 1519 / 1604, stalled | 461 + 484 s | **456 s**, 24.3 GMRES/step |
| RAT fp32, num_exp 8, large list | 284 MB | 8e-9 / 1e-8 | 6e-8 | 1519 / 1608, stalled | 513 + 544 s | 531 s, 25.4 GMRES/step |
| RAT fp64, num_exp 8, large list | 284 MB | the same digits as fp32 | | 1519 / 1608, stalled | 512 + 534 s | 516 s |
| RAT fp32, num_exp 8, large list, frequency tol 1e-6 | 284 MB | 8e-9 / 2e-8 | 8e-8 | **30 / 51** | **8.8 + 12.2 s** | - |

- **The time domain is 5 times faster with RAT** at the same GMRES per step; every run gives the same mean power,
  -10.284 % from the frequency domain's (that difference is the transient of one period, not the far field).
- **At the frequency domain's old tolerance of 1e-8, GMRES stalled** at a relative residual of 3-5e-7 on RAT's
  products and ran to its limit; at 1e-6 it needs about as many iterations as the H-matrix, and the frequency domain
  is then about 8 times faster (on the other node). Hence `frequency(tol=None)`: 1e-6 with `far="mlfmm"` (KNOWN_ISSUES 0.72.0).
- fp32 is enough: fp64 gives the same digits and stalls at the same iteration counts, so the stall is not fp32
  rounding; its cause is open (`MLFMM_FARFIELD.md`, end).
- The set-up (126 s; 74 s on the other node) is the near field's, which RAT does not replace.

## Kc on a subset of the elements (0.61.0)

`Model3D.kc_on` against `update_kc`, 7200 triangles, the signed SuperOx fit at 15 K, the field per triangle given
(no field evaluation in either), Mac (ARM), mean of 200 calls, two runs each: `update_kc` 822 and 877 us before
the change, 822 and 925 us after (it now shares `_kc_of` with `kc_on`: unchanged within the run-to-run scatter).
`kc_on`: 48 to 53 us for 72 triangles (1 %), 97 to 140 us for 450 (6 %), 939 to 979 us for all 7200. So a
sample of 6 % costs an eighth of the whole mesh, not a sixteenth: about 45 us is the call's fixed cost (the fit's
set-up per call), which is what a reduced model with a few dozen sampled elements will see.
## The far field's tolerance for sheets: 1e-5 instead of 1e-7 (2026-11-29)

`CompressedInductance` and `MixedCompressed` defaulted to an ACA tolerance of 1e-7, which gives e_max about 1.7e-7 of
the far field. Swept on three sheet models of different kinds and on the volume sphere, with the code as it is (lxplus
batch, one job per tolerance, jobs `epsop_*`):

| case | 1e-7 | 1e-6 | 1e-5 | 1e-4 | 1e-3 |
|---|---|---|---|---|---|
| SCSC cable, AC loss at 50 mT (`scsc.py ac B=0.05 tol=`, 4 cores): loss J/m, Newton / GMRES, run | 1.3765e-3, 654 / 4538, 683 s | 1.3765e-3, 654 / 4539, 509 s | 1.3765e-3, 654 / 4547, 545 s | 1.3765e-3, 654 / 4563, 409 s | - |
| Pancake3D 30 x 4, charge with heat, Kc(B) (`pancake3d.py ... tol=`, 8 cores): largest change of V, Bz0, W, T over the run against 1e-7; operator | reference; 737 MB | 2.2e-5, 1e-6, 1e-6, 3e-7; 679 MB | 2.2e-6, 3e-7, 1e-7, 4e-9; 624 MB | 2.7e-6, 1.3e-6, 1.8e-6, 3e-8; 573 MB | - |
| stack of 6 tapes, Kc(B) inside Newton, periodic images (`time_stack.py N=6 nu=16 nz=16 compress=1 tol=`, 8 cores): loss J/m, Newton / GMRES | 4.73251e-3, 660 / 4378 | - | 4.73250e-3 (-2e-6), 666 / 4730 | 4.73329e-3 (+1.6e-4), 660 / 4635 | 4.78205e-3 (+1.0e-2), 671 / 4809 |
| eddy-current sphere, volume model, 73 877 unknowns (`sphere.py tol=`, 8 cores; its default is 1e-5): eps_P, eps_tau, run, operator | - | 0.305 %, 0.045 %, 1240 s, 4.0 GB | 0.305 %, 0.045 %, 831 s, 3.2 GB | 0.305 %, 0.045 %, 607 s, 2.5 GB | 0.305 %, 0.050 %, 604 s, 1.9 GB |

No GMRES failed in any of the runs. On SCSC and Pancake3D, the changes do not fall with the tolerance, so they are
the inexact Newton's own stopping. On the stack with Kc(B), 1e-4 is visible (1.6e-4 of the loss) and 1e-3 is not
acceptable. **The sheet default is now 1e-5**: within 2e-6 of 1e-7 on all three, with 15 % less operator memory
on Pancake3D. Where 1e-4 is wanted (a large model without a strongly field-dependent Kc), it is one option away.
The volume model keeps its 1e-5, chosen on TEAM 7 (`volume.py`). The sphere would take 1e-4 at no visible cost,
but TEAM 7's largest current density moved by 4e-4 there. The benchmarks that pass `tol=1e-7` explicitly (SCSC's
`build`) keep it, so their reference results do not move.

## Kc(B) on needle elements (0.57.0)

`field.SheetField(needle_far=10)` against the evaluation with one point per triangle, stacks of 4 mm tapes 0.3 mm
apart, 12 elements across, `pair_rule="extruded"`, `compress=dict(needle_far=10)`, a Kim law, a field ramp of 10
steps, 4 threads, laptop beside other jobs (the table is in KNOWN_ISSUES 0.57.0). 12 tapes of 1.5 m (5760
triangles): field set-up 18.5 s -> 4.6 s, 233 -> 69 MB, peak 3.5 -> 2.3 GB, the run 27 s -> 25 s (56 Newton
iterations and 66 field evaluations either way), the loss the same to 3e-8. 24 tapes of 14 m (24 192
triangles), the case the operator's far field was measured on: operator set-up 231 s, field set-up 46 s, run
288 s, peak 3.5 GB; the old evaluation would hold 102 million exact pairs there (1.8 GB) and was not run.

## T² with its rows by the slope of the notch edge (0.56.2)

`t2_cable(stations="slope")` against the default rows of the research code, on the cable project's `t2_ladder`
(20 mT, 65.44 Hz, the first 40 of 150 steps, implicit Euler, Kc inside the Newton iteration, compressed, 4
threads, laptop beside other jobs). The table is in `docs/user/KNOWN_ISSUES.md`, 0.56.2: Newton iterations per
step 14.7 -> 7.8 and the run 55 s -> 22 s on the default notch at resolution 0.5; 12.8 -> 5.2 and 132 s -> 23 s
on a notch rounded all the way. At resolution 1 (about 24 000 triangles) the default notch: 29.8 per step with
11 rejected steps and 1035 s on the walls mesh, 14.9 and 365 s on the slope mesh; the rounded notch on the slope
mesh (31 104 triangles) 4.8 per step and 95 s. Generating the mesh costs the same (milliseconds).

## The 3D iron as one sector (0.56.0)

A ring of steel, 20 to 40 mm in radius and 20 mm high, in a quadrupole's source field (steel at 2 T), structured
tetrahedra; `tests/unit/test_em3d_iron_sector.py` has the generator. Laptop, beside other jobs:

| | tetrahedra | boundary triangles | set-up | solve (11 Newton) | field operator, 1000 points |
|---|---|---|---|---|---|
| the whole ring | 82 944 | 9216 | 10.9 s | 91 s (4 dense fallbacks) | 1.8 s |
| a quarter, `sector_images(4)` | 20 736 | 2304 | 0.7 s | 2.7 s (3 fallbacks) | 1.0 s |

The set-up is cubic in the boundary triangles (the dense single layer), so a quarter costs a sixteenth; the cut
faces (144 triangles each) are not surface. The field operator sums over the four images and gains less.

**0.56.1: no dense fallbacks.** They were near misses of GMRES's tolerance by rounding (KNOWN_ISSUES 0.56.1),
each answered by forming the interior's Schur complement densely. With the iterate taken instead: the whole
ring's solve 91 s -> 30 s, the quarter's 2.7 s -> 1.6 s (measured on a machine at load 16, where the same
set-ups took 14.5 and 0.7 s). A brick of 23 040 tetrahedra (1506 boundary nodes) in 14 source fields, 118
Newton iterations in all: 21 fallbacks before (20 in 0.55.3, at other fields), none after.

A body WITHOUT images runs the code of 0.53.0 operation for operation (the reduction T is the identity and is
skipped). `docs/dev/profile_3d/time_iron.py h=15` (22 464 tetrahedra, 4264 boundary triangles), 0.55.3 against
0.56.0, the second of two runs each: set-up 1.03 / 1.11 s, linear solve 0.28 / 0.31 s, nonlinear 1.92 / 1.96 s,
field operator 0.91 / 0.89 s: the same within the noise of a shared machine (the search for cut faces is skipped
without images). What does vary between runs and versions is the number of dense fallbacks of the linear solve
(KNOWN_ISSUES 0.56.0): a brick of 23 040 tetrahedra solved in 0.93 s without one and 1.3 s with two, and which
of the two versions had them changed with the source field.

## Axisymmetric setup: Gauss order graded by distance (0.9.0)

In the Cartesian metric the element integrals are closed forms and the setup is negligible (0.1 s for the
potential matrix at 1000 elements). In the axisymmetric one every pair needs a quadrature over the ring kernel,
and the research code used 12 x 13 points for every pair: 6.6 s at 1000 elements with one mirror image, more
than the run itself once the solver was fast.

Measured on 4000 random pairs per class (element lengths 1e-5 to 1e-2 m, radii from half a length to 3000
lengths, any orientation), the largest relative error of an n x n rule against order 24, by
q = (distance to the nearest singularity of the kernel) / (length of the longer element), where the
singularities are the other element and its image in the axis:

| q | n = 2 | 3 | 4 | 5 | 6 | 7 | 8 | used |
|---|---|---|---|---|---|---|---|---|
| 2-3 | 1e-3 | 2e-5 | 2e-7 | 3e-10 | 2e-11 | 4e-13 | 1e-14 | 8 |
| 3-4 | 6e-4 | 1e-6 | 1e-8 | 5e-11 | 2e-13 | 1e-14 | | 7 |
| 4-6 | 3e-4 | 6e-7 | 2e-9 | 3e-12 | 1e-14 | | | 6 |
| 6-20 | 1e-4 | 3e-8 | 6e-11 | 4e-14 | | | | 5 |
| 20-200 | 2e-6 | 2e-10 | 3e-14 | | | | | 4 |
| above 200 | 3e-8 | 5e-14 | | | | | | 3 |

(The floor of 1e-14 to 5e-14 is the rounding of the kernel's elliptic branch.) Pairs with q <= 2 keep the full
order with the singular split. On a tightly wound pancake (10 turns x 50 elements, one image) the potential
matrix takes 0.26 s instead of 1.84 s and the two field operators 0.30 s instead of 0.73 s (at 1000 elements);
entries agree with the uniform rule to 2e-14 and 5e-14.

This table could only be measured after the kernel itself was repaired: with the research code's
elliptic-integral form at every modulus the floor of the same table was 1e-11 to 1e-10 at q = 10-50, 1e-9 at
50-200, 1e-8 at 200-1000 and 1e-2 beyond: the kernel's own cancellation (`MIGRATION_MAP.md`, 0.9.0).

## Fine meshes on a self-field-limited coil (0.9.0, open)

The double pancake at 200 elements per turn (N 4000) needs 11.7 Newton iterations per step (6.2 at 50 elements
per turn) and 26 % of its Newton systems go to the direct double-precision solve because the single-precision
inverse is rejected (208 times). That is the behaviour of PSI case E3, here at 60 % of the critical current,
and it makes the run 13x slower than at N 2000 for the same number of steps (the research code: 6.6x); on the PSI stack (case E1, no
fallbacks) the same doubling cost 7x per step. Not investigated: whether it is the 6 um edge elements (their tangents span more decades), the strong Kc(B)
coupling of a coil (0.35 T of self field, Kc down by 4 to 5), or both. Loss differences between the meshes:
8e-4 from 50 to 100 elements per turn, 4e-4 from 100 to 200, so the fine mesh buys little here.

## With iron (0.12.0; profiled 2026-11-26)

Does the iron need acceleration? Not now. Profile of the HTS14 ramp (130 s, `cProfile`):

| Part | Time | Share |
|---|---|---|
| single-precision inverses of the sheet solver's Newton matrix (148 of them, 4636 x 4636) | 41.7 s | 32 % |
| matrix-free Jacobian products in GMRES (10745, each a dense 4560 x 4560 product) | 39.4 s | 30 % |
| **iron: 1439 nonlinear solves** | **20.0 s** | **15 %** |
| ... of which sparse factorisations (4562) | 12.5 s | 10 % |
| ... of which finite-element assembly (6001) | 4.3 s | 3 % |
| assembling the scaled Newton matrix (148) | 10.1 s | 8 % |
| applying the preconditioner (10745) | 8.3 s | 6 % |
| sheet fields for Kc(B) (2683) | 3.9 s | 3 % |

The iron is 15 % of the run. The sheet solver is 80 %, and its numbers differ from the PSI stack's: 8.6 GMRES
iterations per Newton system (2 to 3 there) and a new preconditioner every 1.3 steps. Halving either would
gain more than removing the iron's cost altogether. Not investigated: whether the staleness comes from the
iron's term in the Jacobian, from Kc(B) at 14 T, or from the 10 s steps. Candidates for the iron itself, if it
ever matters: chord steps (keep the factorisation across its Newton iterations), eliminating the boundary
unknowns once.

## The hierarchical factorisation as preconditioner (`compress=dict(pc="hlu")`, 2026-11-29, D29)

Asked by the owner: "H-matrix LU [...] we should just get it done so that it doesn't come up anymore." What was
to be cured: with the near field alone as preconditioner the GMRES count of the compressed solvers grows like
sqrt(N). MacBook Pro (M5 Pro, 18 cores, 24 GB), `NUMBA_NUM_THREADS=4` and `threads=4` for the 2D H-matrices,
everywhere below. **The machine was shared all night** (two other sessions' runs, a test suite, load average 12
to 25 at first): the "before" and "after" of a row were run within minutes of each other on the same code, and
the rows marked (quiet) were repeated at the end with nothing else of this session running. Iteration counts do
not depend on any of that; times to 20 % at best.

**The baseline, and the measurement the design rests on.** The rank of the block between the two halves of a
geometric bisection, of the inductance matrix scaled to a unit diagonal (dense models, singular values above
the tolerance; the largest block of the first six levels):

| matrix | unknowns | 1e-2 | 1e-3 | 1e-4 | 1e-6 |
|---|---|---|---|---|---|
| 14 T block coil (2D), stream-function unknowns | 4560 | 66 | 85 | 93 | 113 |
| | 9120 | 100 | 137 | 142 | 161 |
| the same on the elements (what is factorised) | 4560 | 46 | 60 | 69 | 96 |
| | 9120 | 64 | 82 | 95 | 130 |
| stack of 8 / 12 / 16 tapes, one period (3D), as thick as wide | 1415 | 179 | 254 | 475 | 625 |
| | 4331 | 370 | 586 | 997 | 1371 |
| | 8527 | 622 | 1034 | 1692 | 2312 |

2D: sqrt(N), and small. The 3D stack is the worst case there is (it fills a volume, and with its period the
first cut has two faces): N^0.7. The ranks the factorisation actually keeps are lower, because its tolerance is
relative to each block: 40 at most at 45 600 unknowns in 2D at 1e-3.

**2D: the 14 T block coil, nonlinear yoke, Kc(B) in the Jacobian** (`profile_2d/time_compress.py lines= ne= T=
threads=4 [pc=hlu]`; the first 30 s of the ramp in 3 steps, or 100 s in 10). GMRES iterations of the run (per
Newton system); run time without the model's set-up, WITH the one-off compression of P for `pc="hlu"`; peak
memory of the process.

| unknowns, steps | default (near field + sheet currents' far field) | near field alone | `pc="hlu"`, pc_tol 1e-3 | pc_tol 1e-4 | faster by |
|---|---|---|---|---|---|
| 4560, 3 (quiet) | 34 (6.8); 0.7 s; 0.75 GB | 188 (38); 1.9 s | 13 (2.6); 1.6 s of which 1.3 compression; 0.70 GB | | 0.4 |
| 15 200, 3 (quiet) | 351 (29); 10.4 s; 2.5 GB | 1267 (106); 63.9 s | 47 (3.9); 5.9 s of which 3.8; 2.2 GB | | 1.8 |
| 15 200, 10 (quiet) | 2895 (45); 76.5 s; 2.5 GB | | 349 (5.4); 19.0 s of which 3.8; 1.9 GB | | 4.0 |
| 45 600, 3 (quiet) | 5281 (240); 570 s; 6.6 GB | not finished in 50 min | 179 (8.1); 29.9 s of which 13.8; 5.5 GB | 100 (4.5); 29.2 s of which 16.3; 6.1 GB | 19 |
| 91 200, 3 (`lines=15 ne=80`) | not run | not run | 452 (12) for 37 systems; 108 s of which 30.3; 11.9 GB | | |

- **The iterations per system no longer follow the mesh**: 2.6 / 3.9 to 5.4 / 8.1 (4.5 at 1e-4) / 12 where the
  default has 6.8 / 29 to 45 / 240 and the near field alone 38 / 106 / more. (The mesh of 91 200 unknowns has twice
  the elements across each tape and takes 37 Newton iterations where the others take 22: not the same systems.) What is left grows slowly and is
  what the preconditioner leaves out (the Kc(B) term, the iron's term): with a constant Kc and no iron a new
  factorisation needs 1.4 and 1.7 iterations at 120 and 960 unknowns, against 2.5 and 7.3 for the near field
  (`tests/unit/test_hodlr.py`).
- **The results are the same**: loss, B1 and b3 of the 45 600 run agree with the default path's to 1e-10, 1e-13
  and 4e-12 relative (both stop on the same true residual).
- **A factorisation costs about one iteration** (0.04 s at 15 200 unknowns, 0.11 s at 45 600; an iteration
  0.04 and 0.08 s), and the compression it starts from is made once: 1.3 / 3.8 / 13.8 s. So the model
  makes a new one for nearly every Newton system (64 for 65 systems): kept until the lazy rule retired it, the
  10-step run needed 528 iterations and 26.6 s instead of 349 and 25.1 s (same load; 20.3 s with a new one
  for every system from the start).
- **Memory**: the compressed P is 30 MB at 15 200 and 91 MB at 45 600 (151 MB at 1e-4), beside 95 and 340 MB of
  H-matrices; the default preconditioner's sparse LU and sheet-current arrays are larger, so the peak falls.
- **Switch-over: about 10 000 unknowns**, which is where `compress=` begins to pay against dense at all. At
  4560 it loses 0.9 s in a run of 0.7 s (the compression); at 15 200 it wins 1.8 over three steps and more over
  ten. Proposed: `pc="hlu"` as the 2D default of `compress=`. (Agreed by the owner the same day and made so
  from 10 000 unknowns: D31. The "default" column of the table is `pc="near"`.)

**3D: where it helps and where it does not.** Three cases, GMRES of the run; run time (with the compression);
peak memory. Default: sparse LU of the near field.

| case | unknowns | default | `pc="hlu"`, 1e-3 | |
|---|---|---|---|---|
| Stack of 6 tapes, one period, AC field, constant Kc (`profile_3d/time_stack.py N=6 nu=16 nz=16 steps=20 compress=1 kc=const`) | 1445 | 933; 4.3 s; 0.8 GB | 536; 4.3 s; 0.8 GB | even |
| the same, 12 tapes (`N=12 nu=24 nz=32`) | 8843 | 1627; 233 s; 6.3 GB | 1203; 159 s (39 compression, 41 in 19 factorisations); 4.8 GB | 1.5 faster |
| the same, 24 tapes (`N=24 nu=32 nz=48`) | 35 664 | not finished in 61 min on the shared machine; stopped | not run | |
| No-insulation double pancake, T-psi-V with contacts and heat, first 10 s (`profile_3d/pancake3d.py n_az=30 n_z=4 turns=10 t_end=10`) (quiet) | 7814 | 68; 4 s; 1.2 GB | 21; 6 s; 1.3 GB | 1.5 slower |
| 20 turns (quiet) | 15 614 | 106; 13 s; 3.7 GB | 49; 23 s; 4.2 GB | 1.8 slower |
| 40 turns (quiet) | 31 214 | 160; 48 s; 6.7 GB | 96; 102 s; 9.3 GB | 2.1 slower |
| 12 tapes of 4 mm x 1.5 m on needle elements, field ramp in 10 steps (`profile_3d/needle_stack.py tapes=12 L=1.5`) | 4092 | 784; 6.8 s; 1.8 GB | 495; 14.1 s (6.2 compression, 2.8 in 22 factorisations); 1.7 GB | 2 slower |

- **The iterations fall everywhere** (to 0.3 to 0.75 of the default's), and on the coil they grow more slowly
  (4.9 / 7.1 / 10 per system by default, 1.6 / 3.5 / 5.6).
- **But in 3D the iterations are not where the far field is.** With a new preconditioner for every Newton system
  (`krylov_compressed["always"] = True`, stack of 6 tapes) the near-field LU needs 2.2 iterations per system
  and the hierarchical one 1.2; kept as the rules keep them, 7.0 and 4.0. The count is the resistive Jacobian
  moving under a kept factorisation, and Eisenstat-Walker's loose tolerances; the far field is one iteration.
- **And a factorisation is not cheap there.** Ranks of the compressed operator at the first cuts: stack of 12
  tapes 1302, 657, 658 (the volume-filling case of the table above); coil of 10 turns 388, 199 (a plane through
  a coil cuts every turn twice); needle tapes 132 at every level, whatever the length (the case the format
  suits). To these the sparse part adds what it has across a cut, exactly, one column per unknown there: on the
  coil 665 more at the first cut (T, psi and V of every node on it), so 1053. At 31 214 unknowns: compression
  80 s and one factorisation 47 s, measured on the loaded machine.
- **Where it wins is where the sparse LU is worse**: the stack of 12 tapes, whose near field holds hundreds of
  pairs per triangle in all directions (the sparse LU's fill is what the 6.3 GB are).
- **Proposed for 3D: no change of default.** Worth trying on a stack that fills a volume; not on wound coils
  with contacts as it stands. What would change that: cuts that follow the conductor (between turns, where a
  cut meets one turn's unknowns instead of all turns'), single precision, and for compact volumes the
  strongly admissible format (D29).
- **Not reached: 5e4 unknowns in 3D.** The stack's baseline at 35 664 did not finish in an hour beside the other
  sessions' runs and was stopped; the coil at 60 x 8 was not tried with a preconditioner that already took
  9.3 GB at half its size.

**Cuts that follow the winding (asked by the owner the same day: "Yes, try it").** `model.pc_coords` (per mesh
node) replaces the positions in the bisection; for the coil, pancake number and turn coordinate
(`pancake3d.py ... pc=hlu cuts=turns`). A cut then separates a stretch of tape from the rest and meets one turn's
unknowns instead of every turn's. The coil's first 10 s again, GMRES; run (compression, one factorisation); peak:

| turns, unknowns | default | `pc="hlu"`, planes | `pc="hlu"`, by turns |
|---|---|---|---|
| 10, 7814 | 68; 4 s; 1.2 GB | 21; 6 s; 1.3 GB | 19; 9 s (5.0, 0.4); 1.3 GB |
| 20, 15 614 | 106; 13 s; 3.7 GB | 49; 23 s; 4.2 GB | 27; 44 s (33.7, 1.1); 3.4 GB |
| 40, 31 214 | 160; 49 s; 6.7 GB | 81; 162 s (80, 42); 6.1 GB | 71; 380 s (342, 4.8); 5.3 GB |

- **What was expected of it holds:** the rank no longer grows with the coil (about 420 at every level between
  turns, where planes have 1364 at the first cut of 40 turns), the largest block of the factorisation has 976
  columns for 3812, the factors take 1.4 GB for 3.6 GB, and a factorisation 4.8 s for 42 s.
- **It does not pay, because the compression does not.** 342 s at 40 turns, for a run of 49 s by default: in
  Python, one cross at a time, and with this ordering it needs more of them at more levels. Without the
  compression the 20 steps take 38 s against the default's 49 s, with less memory: a gain of 1.3 that a run of a
  few hundred steps would see and this one does not.
- **A defect found on the way, in the compression itself.** Bisected by turns, one row in a hundred of a block
  touches the cut; the sixteen random rows that confirm the stopping test missed them, and the compressed
  operator was 1.1 % off where 0.1 % was asked: 339 iterations and a preconditioner whose residual was of order
  one. The rows that carry most of the block are now asked as well (`cross_approximation`): 0.3 %, residual 6
  to 9 %, 71 iterations. Plane cuts gained too (96 iterations before, 81 now); the 2D case is unchanged (46
  iterations at 15 200 unknowns for 47). The numbers of the 3D table above are from before this change.
- **What would make it pay:** the compression compiled as a whole (the entries already are), which is where all
  of the time is. Not built.

**The compression compiled (2026-11-29, asked by the owner: "runtime sensitive code should be compiled - maybe
also for 2D?").** The cross approximation of a block as one compiled routine (`linalg.hodlr._cross_compiled`),
with the rows and columns from compiled functions (`em3d.compressed._hk_*` on the point kernel and the near
correction; `em2d.compressed._hk_*` on the closed-form pair integral, Cartesian metric only), the blocks in
threads. In it: the crosses are replaced by their own truncation a tenth below the tolerance whenever they
have grown by half (partial pivoting takes three crosses per column kept on a block that is not smooth, and
every update costs the number of crosses), and it stops when half as many crosses again add nothing to the
truncated rank (without that the 20-turn coil's first blocks took 1706 and 2301 crosses for 369 and 456 kept).

2D, the compression alone, in one process, `NUMBA_NUM_THREADS=4`, load average about 3:

| unknowns | through Python (as 0.59.2) | compiled, first call of a process | compiled, 4 threads | compiled, 1 thread |
|---|---|---|---|---|
| 15 200 | 4.7 s | 5.3 s | 0.72 s | 1.4 s |
| 45 600 | 20.1 s | 6.9 s | 2.4 s | 5.5 s |
| 91 200 | 44.8 s | 10.2 s | 5.5 s | 13.0 s |

- **3.4 to 3.7 times faster on one thread, 6.5 to 8.5 on four; the same ranks to 1 in 2000.**
- **The first model of a process pays 4.6 s of compilation**, so at 15 200 unknowns it gains nothing the first
  time (5.3 s for 4.7 s) and everything after. It could not be kept on disk: the routine is a closure over the
  entry functions and calls LAPACK through pointers, neither of which numba's cache takes. Not pursued.
- The runs of the table at the head of this section were repeated: the same iterations or fewer (47 / 350 /
  170 / 376 for 47 / 349 / 179 / 452; other crosses, the same ranks to a few). Their times were taken beside other sessions' jobs (load 9 to 12) and are
  not quoted.

3D, the runs of the tables above again (`NUMBA_NUM_THREADS=4`; GMRES; run; compression, one factorisation (the mean
where a run made several); peak):

| case | default | `pc="hlu"` through Python (0.59.2) | compiled |
|---|---|---|---|
| stack of 12 tapes, 8843 unknowns (load 9 to 12) | 1627; 233 s; 6.3 GB | 1203; 159 s (39, 2.2); 4.8 GB | 1155; 118 s (17.5, 2.0); 5.7 GB |
| 12 needle tapes of 1.5 m, 4092 (load 9 to 12) | 784; 6.8 s; 1.8 GB | 495; 14.1 s (6.2, 0.13); 1.7 GB | 569; 16.0 s (7.9, 0.21); 1.8 GB |
| coil of 40 turns, 31 214, plane cuts (load 4 to 5) | 160; 45 s; 7.0 GB | 81; 162 s (80, 42); 6.1 GB | 75; 111 s (55, 21); 11.2 GB |
| the same, cuts by turns | | 71; 380 s (342, 4.8); 5.3 GB | 48; 151 s (115, 6.1); 10.3 GB |

- **The compression is 2.2 times faster on the stack and 3.0 on the turn-ordered coil, 1.5 with plane cuts, and
  not at all on the needle tapes** (132 columns per block: the 4.6 s of compilation are most of its 7.9 s).
- **The coil still does not pay**: 111 and 151 s against the default's 45 s. With cuts by turns the factorisation
  is cheap (6 s) and the iterations are the fewest (48 for 160); it is the 115 s of compression that a run of 20
  steps cannot earn back. A run of a few hundred steps would.
- **Memory rose on the coil, from 6.1 to 11.2 GB**: four blocks are compressed at once, each holding its crosses
  before truncation. `compress=dict(threads=1)` gives the time back for the memory.
- **The timings here are from a shared machine and are the weakest numbers of this section**: the stack's and the
  needle tapes' were taken at load 9 to 12 and are upper bounds.

**What nearly kept this out: a defect of Apple's Accelerate, not of the code** (`KNOWN_ISSUES`, the entry at the
head; `accelerate_dgeqrf/dgeqrf_overrun.c`). The truncation used `numpy.linalg.qr`; Accelerate's `dgeqrf` writes
outside its buffers for about one shape in four between 600 and 1500 rows on macOS 26.5.2, and the stack of 12
tapes, compressed in threads, then crashed five times in six. It was taken for a thread fault for a day. The
released 0.59.2 did the same, 4 times in 16. With the pivoted routine (`linalg.hodlr._qr`: dgeqp3, dorgqr) the
stack ran 16 times in 16, four threads, two runs side by side. The pivoted factorisation of 4400 x 1300 takes
0.7 s where the unpivoted one would take about 0.2 s; it is a small part of a compression.

**Things that cost time to find** (all in D29 and the module's text): a tolerance relative to a block resolves
only the largest KIND of unknown in it unless the matrix has a unit diagonal; with psi and V the recursion kept
1e-2 of 1e-9 until the unknowns of a node were kept in one cluster; the entries of M between unknowns cost
(triangles of the row) x (triangles of the columns) per ROW if every pair of triangles is evaluated once, and
nine times that if each entry is summed on its own (compression of the 10-turn coil: 17 s, then 4.7 s);
compressing the blocks in threads was slower with numpy kernels (5.4 s on one thread, 10.4 s on four);
a crash that comes and goes with the size of the case and with what else the machine is doing is not thereby a race
(the paragraph above): count the controls and reduce the case first.

## The field's derivatives at points: direct sum against the multipole tree (2026-11-29, D33)

`docs/dev/profile_3d/field_derivatives_time.py`: a sphere of 100 820 flat triangles (longest edge 0.0174 R) with
the surface current of a uniform magnetisation, points at random between 1.1 and 3 radii from the centre,
`tol = 1e-6`, `guard=0`, 6 numba threads, Mac (ARM, 6 performance cores), the machine otherwise idle; compilation
not timed. `method="tree"` with its defaults (p = 16, 16 elements per leaf): 171 MB, set-up 1.3 to 1.4 s at every
call (it is in the totals).

`tol` relative to each derivative (`relative_to="value"`, the default: two evaluations per point):

| order | direct, 1000 points | tree, 1000 points | tree, 10 000 points | tree per point (evaluation) | direct / tree at 1000 | tree against direct |
|---|---|---|---|---|---|---|
| 0 | 7.4 s | 1.33 s | 1.70 s | 0.026 ms | 5.5 (290 without the set-up) | 5e-11 |
| 4 | 32.5 s | 1.86 s | 6.44 s | 0.50 ms | 17 (65) | 1.4e-10 |
| 8 | 78.6 s | 4.78 s | 33.9 s | 3.3 ms | 16 (24) | 1e-9 at the points the default guard gives, 6e-9 at all |

Direct at 10 000 points was not run: it is linear in the points (74 s, 5.4 min and 13 min by the per-point cost).
At order 8, 9 of 9000 point-orders are reported as not reached (`info["tolerance_not_reached"]`).

The same sphere in 1 003 520 triangles (longest edge 0.0055 R), 10 000 points, tree only (the direct sum would be
12 minutes, an hour and 2 hours by its cost per pair): set-up 14 to 16 s, 1.4 GB.

| order | tree, 10 000 points | per point (evaluation) | cells / elements per point evaluation |
|---|---|---|---|
| 0 | 14.4 s | 0.025 ms | 35 / 0 |
| 4 | 19.1 s | 0.45 ms | 96 / 0 |
| 8 | 47.3 s | 3.1 ms | 244 / 62 |

Ten times the elements: the same cost per point, ten times the set-up and the memory.

One pass, `tol` relative to the sum of the contributions (`relative_to="sum"`):

| order | direct, 1000 points | tree, 1000 points | tree, 10 000 points | tree per point | tree against direct |
|---|---|---|---|---|---|
| 0 | 3.5 s | 1.39 s | 1.55 s | 0.011 ms | 3e-9 |
| 4 | 15.4 s | 1.51 s | 3.21 s | 0.17 ms | 1.8e-6 |
| 8 | 31.1 s | 2.19 s | 8.64 s | 0.71 ms | **5.4e-4** |

- **The one-pass numbers are why the default is the other one.** Both paths meet "tol times the sum in absolute
  value" and are still 5e-4 apart in the 8th derivative, because that derivative is a 60th (median) to a 3e6th of
  the sum on this mesh. The second pass costs 2 to 4 times and gives 1e-9.
- **Per pair, the direct sum costs** 0.2 core-microseconds at order 0, 0.9 at order 4, 2 at order 8 (most triangles
  are beyond the distance of the 7-point rule here; near ones cost 10 to 20 kernel evaluations each).
- **The tree's cost per point hardly depends on the number of elements**, but does on the order: 37, 98 and 209
  cells per point at orders 0, 4 and 8, and 0, 29 and 267 elements taken one by one (the tighter second pass opens
  more leaves). Its set-up is what a small number of points pays: below a few hundred points on 1e5 elements, or
  below a few thousand elements, the direct sum is as fast.
- **Where the time of order 8 goes:** the multipole-to-point sums, (degree + 1)^2 terms per order and cell. A
  rotation of the multipoles onto the line to the point would take them from p^2 P^2 to p^3; not built.

## The field's derivatives in 2D (2026-11-29, D35)

`docs/dev/profile_3d/field_derivatives_time2d.py`, 6 numba threads, Mac (ARM), compilation not timed.

Cartesian (closed forms; nothing to tune): 20 000 segments, 10 000 points.

| order | time | per pair |
|---|---|---|
| 0 | 0.79 s | 24 core-ns |
| 4 | 1.67 s | 50 core-ns |
| 8 | 2.74 s | 82 core-ns |

Axisymmetric: two solenoids of 1000 bands each (radius 0.15 m and 1 m long; radius 2 m and 4 m long), 1000 points
within 3 cm of the axis, `tol = 1e-8`.

| order | `relative_to="value"` (two evaluations) | `relative_to="sum"` (one) | per band and point evaluation | kernel evaluations per pair |
|---|---|---|---|---|
| 0 | 2.2 s | 1.3 s | 3.3 to 3.8 core-us | 19 to 26 |
| 4 | 8.4 s | 4.3 s | 13 core-us | 45 to 48 |
| 8 | 32.7 s | 13.2 s | 40 to 43 core-us | 70 to 83 |

- **A band costs 500 times a Cartesian segment** at order 8: the azimuthal quadrature (the trapezoid rule's points
  times the generator's). It is linear in bands times points; there is no tree for bands.
- At order 8, 78 points in order 7 and 250 in order 8 are reported as not reached at 1e-8: near the axis of a long
  solenoid the high orders are small against one band's contribution, and the bound is on the safe side
  (KNOWN_ISSUES 0.65.0). The measured errors against closed forms on the axis are 4e-13.
- **With the expansion about the axis (D39), the same case:**

  | order | `relative_to="value"` | `relative_to="sum"` | against band by band |
  |---|---|---|---|
  | 0 | 0.12 s | 0.07 s | 18 times faster |
  | 4 | 0.30 s | 0.11 s | 28 |
  | 8 | 0.44 s | 0.14 s | 74 |

  0.2 to 0.6 core-microseconds per band and point evaluation: two rings per band, each a recurrence to degree 9
  to 40, and one shift per point. All 1000 points are within the expansion's reach here (3 cm against windings at
  0.15 and 2 m).

## Fields at points and field maps in 2D: compiled direct sums (0.83.0, audit R11)

Until 0.83.0 `FieldMap`, `Model2D.field_at` and `psi_at` formed the points x elements matrices with numpy on one
thread (1.6 GB for 5000 points x 20 000 segments) and `FieldMap` capped itself at 2e8 (Cartesian) and 5e6
(axisymmetric) kernel evaluations. `kernels.pointsum2d` sums the same closed forms, Gauss rules, graded orders
and near splits per pair in a `prange` over the points, without the matrix. Cluster job
`20261130_085533_field2d-r11_114d94` (lxplus batch, 8 cores, x86_64), `docs/dev/profile_2d/bench_field2d.py`, old
and new in the same process; "max diff" is relative to the largest value.

| case | old (numpy, 1 thread) | new, 1 thread | new, 8 threads | gain at 8 | max diff |
|---|---|---|---|---|---|
| Cartesian 5000 points x 20 000 segments, B | 8.51 s | 6.60 s | 1.18 s | 7.2x | 9e-15 |
| the same, B and A | 17.95 s | 8.41 s | 1.67 s | 10.7x | 4e-14 |
| Cartesian 4000 x 5000 x 4 images, 12 states, B and A | 14.56 s | 6.75 s | 1.36 s | 10.7x | 1e-13 |
| axisymmetric 2000 x 5000 x 2 images, B | 12.62 s | 5.00 s | 0.94 s | 13.5x | 1e-14 |
| the same, B and psi | 27.21 s | 8.24 s | 1.50 s | 18.1x | 9e-15 |
| `FieldMap` 150 x 150, 3000 elements x 4 images, iron (384 edges), 12 frames | 54.2 s | 22.8 s | 5.35 s | 10.1x | 3e-14 |

- Per core the new sums are faster than the numpy matrices already (1.3 to 2.2x on x86, 2 to 2.5x on the Mac):
  the subtended angle is one `atan2` instead of two arctangents that cancel far from a segment (more accurate
  too), the ring series is summed as four short chains in k^4 and truncated at 1e-18, and nothing is written
  to memory. The threads scale 5.6 to 6.6x on 8 cores.
- 1e4 points x 1e5 segments: 11.8 s on 8 threads (11.8 ns per pair). **1e5 x 1e5 is 1e10 pairs, about 2 minutes
  for B and 3 with A on 8 threads**: the direct sum is still the limit there. A 2D FMM in complex arithmetic
  (B_y + i B_x is analytic; a segment's multipole moments are closed forms) at p of about 25 for 1e-12 would cost
  O((N + M) p) plus O(boxes p^2): estimated well under a second on 8 threads, 100 to 500x at 1e5 x 1e5 and
  worthwhile from about 1e9 pairs. Not built. It does not cover the axisymmetric metric, whose ring kernel is
  not analytic in z + i r; there a tree of ring expansions as in 3D (`em3d.fieldtree`) would be the route.
- The axisymmetric iron's reaction in a map is still a pair of (air points x edges) matrices, hence
  `budget_axi_iron`; the Cartesian iron is in the compiled sum.

The 2D derivative paths, same job: `segments_field` (Cartesian, closed forms) scales 6.1x at order 0 (5.76 to
0.95 s, 2000 x 20 000) and 7.0x at order 8 (14.2 to 2.03 s). The axisymmetric `field_derivatives` (2000 points x
1000 bands x 2 images, order 4, points off the axis expansion's reach) scales 5.4x (91.0 to 17.0 s), and of its
17.3 s profiled, 17.18 s are inside the compiled band kernels called from `_Evaluator.run`; the Python around them
(Gauss rules, sorting, coefficients) is 0.15 s. **Both 2D derivative paths are parallel end to end; nothing
serial is hot.** Note that order 0 of `segments_field` costs 144 core-ns per pair on x86 against 66 for the
field sum: for the field alone, `field_at` is the cheaper call.

## Six far points per triangle as the default of the 3D sheets (0.101.0, 2026-12-01, D42)

Old default (`far_points=1`, exact within 4 edges) against the new one (6 points, 2 edges); Mac.

| Case | | old | new |
|---|---|---|---|
| dense operator, 864 / 4608 triangles | build | 0.03 / 0.39 s | 0.01 / 0.18 s |
| | error of a product against all pairs exact | 4.3e-4 / 4.4e-4 | 6.1e-7 / 3.9e-7 |
| strip 4 x 12 mm, field ramp up and down, 576 triangles | loss against all pairs exact, dense | +8.3e-4 | +3.7e-8 |
| | the same, compressed (tol 1e-5) | +8.3e-4 | -1.2e-6 |
| stack of 4 tapes, 20 480 triangles, Kim Kc(B), compressed, ramp in 10 steps | set-up | 6.8 s | 2.3 s |
| | run | 39.2 s | 36.4 s |
| | operator / field near part | 247 / 262 MB | 142 / 68 MB |
| | near pairs per triangle | 637 | 146 |
| | GMRES iterations | 1255 | 1207 |
| | peak memory of the process | 2253 MB | 2159 MB |

The far part costs more per pair (36 point pairs instead of one, compiled) and there are far fewer exact pairs,
which are what a set-up spends its time on. The peak memory is the preconditioner's factorisation, not the
operator, and does not move.

## The 2D iron's set-up for a source-only model (0.100.0, 2026-12-01)

`Iron.attach` on a mock of a solenoid in its yoke (axisymmetric, 16 layers of 528 elements = 8448 sheet elements,
barrel and two end plates with 596 interface edges; Mac, the script's profile):

| part of `attach` | time | used by a source-only model |
|---|---|---|
| reaction field at the element centres (`_rep_matrices_grad`: `Gq`, `GA`) | 23.9 s | no |
| reaction potential over the elements (`_rep_matrices_int`: `Rq`, `RA`) | 13.8 s | no |
| the iron on itself (`V`, `KA`) and the sheets at the edge midpoints (`S`) | 3.1 s | yes |
| **whole attach, 0.99.0 / 0.100.0 with `source_only=True`** | **40.8 s / 3.2 s** | |

The two builds a source never uses are skipped for it (built if `B_sheets` or `Ar_sheets` is asked). The iron's
state and every field are the same bit for bit (`tests/unit/test_em2d_source_only.py`). A model that solves for
its sheet currents pays what it paid. The model of the session that asked, on 0.98.0: 81 s of set-up, all attach.

## The 3D iron compressed (`Iron3D(bem="hmat")`, 2026-11-29, D32)

The yoke of `profile_3d/time_iron.py` (300 x 230 x 240 mm, a through hole of 96 x 170 mm, a loop of 3e5 ampere-
turns through it), structured tetrahedra; `docs/dev/profile_3d/time_iron_bem.py h=... bem=dense|hmat`, one path per
process (peak RSS is that path's own), 4 numba threads, Mac (ARM), the machine otherwise idle except where said.
Set-up / a linear solve (mu_r 1000) / the nonlinear solve (the curve of `time_iron.py`, to 1e-9) / peak memory.

| h | boundary triangles (nodes, all nodes) | dense | compressed (tol 1e-6) | dense / compressed | dense against compressed |
|---|---|---|---|---|---|
| 15 mm | 4264 (2132, 4862) | 1.7 / 0.94 / 2.2 s (8 Newton) / 1.07 GB | 2.3 / 0.22 / 0.68 s (8 Newton) / 0.57 GB | 0.7 / 4.3 / 3.2 / 1.9 | psi 3.4e-8, B in the bore 3.8e-8 |
| 10 mm | 9760 (4880, 15 000) | 14.4 / 2.8 / 24.1 s (10) / 3.72 GB | 8.7 / 0.88 / 3.8 s (10) / 1.27 GB | 1.7 / 3.2 / 6.4 / 2.9 | 1.1e-7, 5.9e-8 |
| 7.5 mm | 17 712 (8856, 35 640) | 63.2 / 12.2 / 104.0 s (9) / 11.6 GB | 14.2 / 4.5 / 21.2 s (10) / 2.80 GB | 4.5 / 2.7 / 4.9 / 4.1 | 8.2e-7, 5.0e-7 |
| 5 mm | 38 608 (19 304, 109 074) | not run: about 55 GB by the N^2 of the rows above, on a 26 GB machine | 40.0 / 32.2 / 158 s (11) / 9.06 GB | — | — |

**What it says.** The compressed path is faster from the smallest mesh on in the solves and from 1e4 triangles on in
the set-up, and its memory grows like N log N where dense grows like N^2: 11.6 GB at 17 712 triangles, where it
takes 2.8. The iron that a laptop could not hold at all (5 mm) solves in under four minutes. GMRES does 2 to 3
iterations per Newton system at every size (26 in 13 systems at 5 mm, no miss); the Robin term calibrates to 0.856
of the equal-area sphere's on the yoke at every size. The answers agree with the dense path to 1e-7 (5e-7 at 7.5 mm),
the compression's accuracy.

**Where the time goes now.** Not in the boundary elements: at 5 mm the operators are 2.2 GB (mean ranks 15 and 17),
the HODLR 0.65 GB with ranks 293 at the root falling to 31 at the leaves (the sqrt(N) growth of section 9 of
`IRON_BEM_COMPRESSED.md`: 118, 180, 209, 293 at the root for 4264 to 38 608 triangles), and a GMRES iteration is
cheap. Presumably it is the sparse LU of the FEM tangent plus the Robin term over all 109 074 nodes, redone at
every Newton iteration (NOT profiled: inferred from 2 GMRES per system and an operator of 2.2 GB in a 9 GB peak). The levers, not pulled: keep the LU across
Newton iterations while the GMRES count stays low (the `surfT_fast` rule: retire it past 1.6 times its fresh count),
or an iterative inner solve of the FEM block (AMG).

**Before the ACA guard** (`IRON_BEM_COMPRESSED.md` section 10) the same runs agreed with dense only to 1e-3 in the
bore field at 10 mm, at any tolerance: a wrong operator, not an inaccurate one. The table is after it.

## Compressed operators (0.14.0)

Where dense and compressed cross, on the 14 T block coil with its yoke and Kc(B) in the Newton Jacobian:

| Unknowns | Dense: run, peak memory | Compressed: run (1 thread / 4), peak memory | GMRES per Newton system, dense / compressed |
|---|---|---|---|
| 4560 | 3.4 s, 2.2 GB | 7.0 / 5.6 s, 0.75 GB | 6 / 14 |
| 15 200 | 89 s, 16.7 GB | 68 / 35 s, 2.5 GB | 7 / 39 |
| 45 600 | does not fit (58 GB) | — / 219 s for 2 steps, 7.3 GB | — / 91 |

The crossover is near 10 000 unknowns, in time and long before that in memory. `PROFILE_2D.md` (finding 5) put
it above 20 000 on the research code's compressed path, which needed 270 iterations per system.

Where the compressed time goes at 15 200 unknowns: 1372 Jacobian products of about 40 ms (M, Bxo and Byo, four
image terms each: 12 H-matrix products, memory-bound) are 55 of the 68 s. Threads give 1.9. The iteration
count grows with the mesh (14, 39, 91): that, not the product, is what an H-matrix LU or a better coarse
space would attack.

What the preconditioner changes bought, same case at 4560 unknowns (GMRES per Newton system; run time):
the research code's near field 135 (56 s); near field as a truncation of M 53 (22 s); with the far field of
the sheet currents 14 (7.0 s).

## Field derivatives in another frame, and of an axisymmetric model at 3D points (2026-12-07, 0.102.0)

Mac (ARM), 6 numba threads, order 8.

| what | time |
|---|---|
| `FieldDerivatives.rotated(Q)`, 10 000 points, one Q | 0.02 s |
| the same, one Q per point | 0.5 s |
| 2000 bands, 2000 points within 0.3 of the radius (axis expansion): in the meridian plane | 0.8 s |
| the same points at random azimuths, evaluated there | 1.4 s |
| the first, then `rotated` per point | 0.8 + 0.1 to 0.5 s |
| 2000 bands, 200 points at 0.5 to 0.9 of the radius (band by band): in the plane / at random azimuths | 27 s / 27 s |

There is no old code to compare with: the rotation is new. Two routes to the same numbers (rotate the result of
the meridian plane; evaluate at the point) agree to 3e-14 near the axis; near the winding they agree within the
error bound each reports (orders 4 to 8 are not reached there at tol = 1e-8, and both say so). The slow line is
the known cost of a band off the axis (about 0.1 ms per band and point, D39); a request to bring it down for
models with iron is open (2026-12-07).

## Field derivatives of bands off the axis: points in clusters, the axis series to degree 200 (2026-12-08, 0.103.0, D45)

Mac (ARM), 6 numba threads, order 8. "Before" is 0.102.0, where every band is integrated round the axis for every
point beyond 0.35 to 0.4 of the axis point's distance.

| case | before | 0.103.0 |
|---|---|---|
| winding with iron, 4572 bands; 2000 points on a line from 0.05 to 0.9 of the radius; tol = 1e-8 relative to each order | 19.4 s per 100 points | 7.1 s (32 centres on the axis and 17 clusters, over all passes) |
| the same, 2000 points scattered over that region | the same rate | 42 s |
| 800 bands about a tilted axis, 20 000 points at random azimuths to 0.93 of the radius; one pass, tol = 1e-8 of the sum | 117 s | 3.5 s |
| 4000 bands, 3000 points at 0.67 to 0.93 of the radius; one pass, tol = 1e-10 of the sum | 128 s | 16 s |

Where the time goes now: the points that neither route takes (fewer than 6 neighbours within a centre's reach,
which is what "scattered, close to the winding" means) still cost 0.1 ms per band and point, more in a later pass
at a tight tolerance. A centre of a cluster costs about as much as 4 such points (two seeds per degree to degree
48 for every band), a shift 30 microseconds. A centre on the axis costs the series of all rings to degree 200
(about 10 ms for 4572 bands) and serves every point within a tenth of its distance along the axis.
Accuracy against the bands one by one: 2e-12 of an order's size where both reach the tolerance (first case),
8e-11 of the sum of the terms at order 8 in the unit test; the orders 6 to 8 are reached at 99 % of the line's
points, 76 to 86 % before.

## The striated sheet's coupling time constant in the time domain (2026-12-08, 0.103.1)

SCSC cable, five macro columns (1440 triangles, 576 unknowns, dense), 0.15 mT, BDF2 at 160 steps per cycle, two
and a quarter cycles per frequency: 32 s per frequency on the Mac (6 threads); 8 columns about 4 times, 10
columns about 7 times that. The resolved model's whole sweep of 13 frequencies in the frequency domain
(`em3d.ac`, 14 112 triangles, compressed) is the reference and is not recomputed. There is no old code to
compare with. Numbers: ANISOTROPIC_SHEET.md section 23.

## Columns graded towards a tape's edges (2026-12-08, 0.104.0)

Same case, three frequencies, 24 elements along a tape per pitch, dense, Mac (6 threads); error of the coupling
loss against the resolved model with 16 elements per filament (24 336 triangles, 228 s in the frequency domain).

| Macro columns | unknowns | three frequencies | error |
|---|---|---|---|
| 5 equal | 288 | 13 s | -14.1 % |
| 10 equal | 648 | 104 s | -7.3 % |
| 20 equal | 1368 | 719 s | -3.9 % |
| 11 graded (`edge_columns(interior=3)`) | 720 | 134 s | -2.8 % |
| 13 graded (`interior=5`) | 864 | 205 s | -2.1 % |

The dense macro model costs about the cube of its unknowns per step (its Newton matrix is factorised at every
iteration); graded columns buy the accuracy of 20 equal ones at a fifth of the time.

## The quench yardstick on today's elements (2026-12-08, 0.107.0)

`benchmarks.racetrack_quench`, 12 turns, 3 m of tape; the tables of error against wall time for its three
variants are in `QUENCH_YARDSTICK.md` section 4 (24 s to 5541 s on 1344 to 15 360 triangles; the first mesh
that has the supply-held variant's hot spot right takes 1727 s). There is no old code to compare with. These
are the numbers every item of the solver programme (D46) is to be set against.

**With a heat mesh of its own (0.108.0):** the supply-held variant with the currents on 24 per half circle and
the heat on 48 takes 586 s (1052 s with the heat on the current mesh, where more steps are redone; 1727 s for
the uniform 48) and has the hot spot at 155 K and 246 K at 0.1 and 0.2 s (145 and 228 K; 170 and 250 K). The
heat solve on 9605 nodes does not show in the run time. `QUENCH_YARDSTICK.md` section 7.

**With the mesh fine along the tape only at the hot spot (0.109.0):** 12 per half circle, four times finer
within 30 mm of the heater in every turn: 7296 triangles, 622 s, the uniform 48's hot spot and voltage to 0.3 %
(1727 s): a factor 2.8. Eight times finer: 2098 s against the uniform 96's 6143 s, to 0.4 %: a factor 2.9.
`QUENCH_YARDSTICK.md` section 8.

**With the window found by the run (0.110.0):** coarse to the switch in 94 s, set-up of the fine model and the
transfer of the state 6 s, then the quench on 7872 triangles. In all 1.33 times the run with the window by hand
(7328 s against 5500 s on a machine that was swapping that day; the window by hand is 622 s on a free one). The
heat on a mesh of its own, eight times finer in the window, with the currents four times finer: 5483 s, the
same as without. `QUENCH_YARDSTICK.md` section 9.

**Where the yardstick's time goes (2026-12-09), and a single-precision preconditioner that was tried and is not
in the code.** Supply-held variant to 4.08 s on a window mesh (4992 triangles, 8119 unknowns of which 1869 are
the stream function, 3124 psi and 3126 the potential): dense 748 s, of which 292 s in 179 LU factorisations and
287 s in 8102 triangular solves (35 ms each) inside GMRES; compressed (`compress={}`) 467 s with the same
voltage, field and temperatures, with 13 factorisations (193 s with the explicit inverse) and 9591 products with
the inverse (12 ms each). The window runs of `QUENCH_YARDSTICK.md` sections 8 and 9 were dense. Tried: the dense
factors of `linalg.factor` in single precision behind a switch. The run was a hundred times slower AND wrong
(17.6 K and 11.8 mV at 1.2 s of the charge, where the double-precision run has 6.3 K and 2.07 mV): GMRES no
longer converged with it, and not every dense factor on this path is a preconditioner behind a residual test.
Reverted; a single-precision factor would have to be introduced at one call site with its own failure handling.

**Quadrilateral cells (0.111.0).** The same unknowns as triangles on the same nodes, so the same factorisations;
four times the element pairs in the assembly and twice the elements for the laws and the field. Yardstick,
"held" to 4.2 s, 12 x 8 x 4 (6247 unknowns), back to back on the same machine: 858 s on cells (7680 pieces,
set-up 4.8 s, 308 steps, 1690 Newton) against 668 s on triangles (3840, set-up 1.8 s, 301 steps, 1516 Newton):
1.28. (The triangles' 333 s in `QUENCH_YARDSTICK.md` section 4 was on a free machine.) 24 x 16 x 4 on cells:
7487 s with other jobs on the machine and no triangle run beside it; not a comparison. `QUAD_SHEETS.md`
section 8.

**A mesh that follows a front (0.112.0).** `benchmarks.travelling_front`, 1 m of tape, 250 base cells cut into 8
in the windows, to 400 K (62 ms of the event, one thread): 52 s in 17 segments and 336 steps on 1000 to 2848
triangles, against 596 s and 334 steps on the 8000 triangles of the mesh cut everywhere: a factor 11, with the
front's speed (3.431 against 3.43 m/s) and the time of 400 K (0.061997 s both) the same. The 16 switches are
inside the 52 s. `HP_ADAPTIVE.md` section 8.

**`StriatedSheet.relax` (0.112.1).** A plateau with 8 equal steps per doubling takes about three times the steps
of 2 per doubling (57 against 18 over 1022 s from 1 s) for a loss that is 0.8 % instead of 12.9 % off.


**The striated sheet's step with transport current (0.113.0).** Three layers of a striated cable (5760 triangles,
2321 unknowns, compressed, Kc(B) in two passes, bdf2), 60 steps of a ramp of field and transport current to the
layers' nominal share at twice the rate, 6 threads on the laptop: 124 s, 527 Newton and 8109 GMRES iterations
before (the iterations per step rising from 8 to 18); **81 s, 240 Newton (4 a step throughout) and 4613 GMRES**
with the tangent start and the second Kc pass started from the first, 60 predictor solves included; the loss
8.0349 J/m both. Two helical layers of two tapes, dense, 20 steps to 1.2 Ic: 140 iterations and a failed step at
0.36 Ic before; 51 iterations for all 20 steps now. The full cable of 21 layers was not timed.
With the linear solves only as exact as Newton can use (`krylov["forcing"]`, same release) the three layers take
2174 GMRES iterations for the same 240 Newton iterations and the same loss, 82 s on 4 threads: on three layers
the cells and the set-up of a step dominate, so the time does not follow; on 21 layers a GMRES iteration costs
seconds and it should, which is not measured here.

**The striated sheet's normal field as an H-matrix operator (0.114.0).** Nine helical layers of a striated cable
(17280 triangles, 6965 unknowns, 7 periodic images, six far points per triangle), one evaluation of the normal
field at the centroids on 4 threads of the Mac, error against the tree opened to 0.03:

| | time | error |
|---|---|---|
| tree, opening 0.1 (the residual until 0.113.0) | 0.93 s | 1.0e-4 |
| tree, opening 0.4 (the Krylov products until 0.113.0) | 0.033 s | 9.9e-3 |
| operator, tol 1e-4 (293 MB, built in 59 s) | 0.008 s | 8.8e-6 |
| operator, tol 1e-5 (406 MB, built in 82 s; the default) | 0.009 s | 1.9e-6 |
| operator, tol 1e-6 (501 MB, built in 102 s) | 0.012 s | 1.8e-6 |

Three ramp steps of that cable, profiled: 3.9 s a step after the build against 8.7 s on 0.113.0 (products 2.0 s,
residuals 0.8 s, cells 1.0 s, the Kc passes' field 0.7 s). Three layers, 60 steps: 59 s after a build of 36 s
against 82 s, 215 Newton and 2000 GMRES iterations against 240 and 2174, the loss 8.03483 against 8.03486 J/m.
Wall times on this machine vary with what else runs on it: one unprofiled nine-layer run took 10.7 s a step.
The build is slow for a stated reason: the cross approximation calls a numpy kernel per row and column (1.0e6
calls of 90 microseconds on nine layers).

**The same operator on the full 21 layers, and its build compiled (0.114.1).** 42240 triangles, 17027 unknowns.
The cable project's batch run (8 cores) on 0.114.0: 93.6 s a step against 94.2 s on 0.113.0, the build 1783 s,
1.56 GB: no gain. On the Mac (6 threads, SuperLU), profiled on 0.114.0: the operator's product 0.081 s and the
inductance's 0.077 s, both bound by the memory they read; the build 578 s, of which 537 s in the numpy kernel
(3.2e6 calls of 170 microseconds). With 0.114.1 (compiled kernel, near blocks in float32): build 60 s, 1.25 GB,
and steps 3 and 4 of the ramp 12 to 14 s each: field 3.6 s, inductance 3.5 s, preconditioner solves 2.8 s, Kc
passes 1.3 s, cells 1.2 s (`ss.stats["seconds"]`). Nine layers: build 11 to 18 s against 82 to 101 s, 327 MB
against 406 MB. The factor of seven to the batch node is not explained by these numbers.

**Holding a group's macro current uniform (0.114.2).** One more sparse product per residual and per Jacobian
action (the projector on the triangles' currents). Two helical tapes, nine graded columns with groups, 20 steps,
dense: 52 Newton iterations against 57 without it (the free currents inside the groups cost iterations), the
test's wall time unchanged within its scatter.

**The group hold per line across the tape (0.116.1).** No change in cost: the SCSC coupling curve with graded
columns and groups (three frequencies, 360 steps each) 146 s on an M5 Pro, 141 s before.

**The row kernel (`em3d.tapecell`, 2026-12-14).** Three filaments of 16 elements solved together, 400 implicit
steps: 0.1 s on an M5 Pro after compilation (2.8 s the first time); the 2D solver on the same case 0.2 to 0.3 s.
There is no old code to compare with.

**0.120.0** (the low-temperature branch merged, no file moved: is anything that 0.119.2 had slower?). Same machine
(MacBook Pro M5 Pro), one numba thread, the same day. The 2D reference tests (the stack and the block-coil magnet
with its yoke, 13 tests, which go through `em2d.iron` and `em2d.quench`, both changed by the merge): 169 s against
205 s on 0.119.2, the same 13 passing; the first ramp with screening currents alone 145 s. The 0.119.2 run had
other work on the machine beside it, so this says "not slower", not "faster". The unit suite in a clean clone: 1248
tests in 1323 s against 1100 in 1213 s, that is 148 more tests for 110 s. The 3D reference tests and the lxplus
benchmarks were not timed for the merge: it changes no 3D module.

**0.121.0** (modules moved, no solver line changed: does a moved module cost anything?). Same machine, one job. The
unit suite in the working tree: 1258 tests in 663 s (10 new ones for the old import paths, 1 s). The reference tests
that run locally: 24 passed in 563 s; the block-coil magnet's first ramp with screening currents 147 s against 145 s
on 0.120.0, the coupling time constant of the helical cable with filament cells 174 s. No difference beyond the
scatter between two runs. An import by an old path costs one warning and one entry in `sys.modules`.

**0.122.0** (the second set of moves, no solver line changed). The unit suite in the working tree: 1280 tests in
658 s (22 more for the old names). The reference tests that run locally: 24 passed in 550 s against 563 s; the
block-coil magnet's first ramp 144 s against 147 s, the helical cable's coupling time constant 170 s against 174 s.
No difference beyond the scatter.

**0.122.1** (one GMRES). Iterations before and after on the case each scipy call was introduced for are in
`ALGORITHMS.md` section 10: equal on the strands' yoke coupling (813 and 1660), the compressed iron (5, 28) and the
sheets' frequency response; lower on the volume conductor's frequency solve (97 to 83 at 100 kHz) and the iron with
a dense boundary (1015 to 811, 1.16 s to 0.96 s for the solve). Nothing needs more iterations.

**0.122.2** (SuperLU called in one module). The same calls with the same arguments: the cases of 0.122.1 run in the
same times with the same iteration counts (strands with a yoke 3.1 and 5.4 s; the iron box of 15 nodes a side 0.97 s
against 0.96 s; the volume's frequency solves 0.02 to 0.12 s).

**0.122.3** (one kept-preconditioner object for the compressed 2D, 3D and striated solves). The same solves in the
same order: for 262 unit tests the sequences of GMRES iteration counts and the numbers of factorisations are those
of 0.122.2 (`ALGORITHMS.md` section 10). The object adds a few attribute reads per linear solve.

**0.122.4** (the baseline of a kept preconditioner is its first converged solve, also in 3D and the striated sheet).
No run without GMRES failures changes (the same solves in the same order on the 262 recorded tests). With failures
forced on a 3D ramp: 644 iterations and 7 failures against 686 and 10 (`ALGORITHMS.md` section 10).

**0.122.5** (GMRES goes on from its iterate after a failure, in 2D and 3D as in the striated sheet). Unchanged
where no solve fails. With failures forced on a 3D ramp: 545 iterations and 116 Newton iterations against 750 and
131 (basis 4), 1322 against 1740 (weak preconditioner), 0.5 s against 0.5 s and 0.7 s against 0.8 s.

**0.122.6** (the 3D dense solve's kept LU in the common object; the dated warnings). The same solves in the same
order on the 43 tests of the 3D model (61 GMRES solves and 446 iterations in the test of the dense Krylov path,
before and after).

**0.122.7** (dense 2D, heat, the volume conductor and the lines keep their factorisations through the common
object). The same solves in the same order on 399 tests, so no run time is expected to move; the 377 tests of the
2D model, heat, quench and the volume conductor took 357 s against 287 s in one run each with other work on the
machine, which is not a measurement.

**0.122.32** (one mixture law). The same sums in the same order with one division by the total more (by 1 for a
cable): no measurable change; the new test takes 0.02 s.

**0.122.31** (the default copper). `thermal.Copper` now always asks the registry: building one takes the same time
(the enthalpy table dominates), a call of k or rho goes through one dictionary lookup more. Unit suite 606 s
against 598 s for 0.122.30 on the Mac (M5 Pro, mains), within its scatter.

**0.122.30** (the sheets' copper in the registry). No change on the default path (the same functions are called);
a `thermal.Copper(source=...)` builds in the same time as one without. The new test takes 0.05 s.

**0.122.29** (documentation). No code changes; the new test of the two tables takes under 0.1 s.

**0.122.28** (the failed heat step, measured). Heater quench of the test coil at 9 kA to 50 ms on the Mac (M5 Pro,
on battery): 7.3, 8.3, 10.8, 21.9 s at 20, 40, 80, 320 field steps with the rule in the code; 44.1, 38.3, 44.5,
33.2 s with implicit sub-steps (not adopted).

**0.122.27** (documentation). No code changes; the new test of the page's examples takes 1.6 s.

**0.122.26** (one loop for field and heat). The same passes: the 35 quench tests of the three models in 69.5 s
before and 69.5 s after (on battery, nothing else running).

**0.122.25** (the network's history under BDF2). One more vector kept per run; the 57 unit tests of the circuits
and of BDF2 in 73 s (with another suite beside them). Runs with a network start with two Euler steps in place of
one, which costs nothing and loses one step of second order.

**0.122.24** (hot spot on the enthalpy). Per step and cable with a normal stretch the rule costs two inverse
enthalpies per sub-step more than before: 0.13 s against 0.08 s for 100 steps of one cable on the Mac (M5 Pro), a
millisecond per step beside a field step of tens of milliseconds. The seven tests of the front tracker: 57.5 s
(with another suite running beside them), as before within the noise of that.

**0.122.23** (one answer for "is this a power law"). The masks are set once per model; no shipped law changes its
mask, so no run changes. Nothing to time.

**0.122.22** (`Rutherford`). `Coil.dynamics` builds one `Rutherford` per turn with interstrand currents in place of
calling `band_conductance` directly: the same matrix, microseconds per turn beside the network itself. The 79 unit
tests of the strand models: 184 s with the full suite running beside them (not a clean timing; no path changed).

**0.122.21** (tape cables as objects). No solver path changes: the object hands `Model3D` the arguments a script
wrote. Building the model of a cable with contacts on the Mac (M5 Pro), contacts included: Roebel of 3 to 6 strands
(nu = 4, 8 stations per move) 0.1 to 0.5 s; T^2 of 3 tapes 1.3 s ("jump", 3888 triangles) and 2.7 s ("step", 5928),
of 4 tapes 8.8 s (9728 triangles, six touching pairs). The time is the dense inductance, not the contacts.

**0.122.20** (the heat law from the tape). The same law and thickness reach the same model: nothing to time.

**0.122.19** (temperature as an argument of the strand model's step). The same values reach the same functions: the 32 strand unit tests take 124 s as before.

**0.122.18** (the cable's own network). Where the numbers come from changed, not the numbers: identical states, nothing to time.

**0.122.17** (the strand quench models ask `Strand`). The 22 strand quench unit tests: 121 s before and after on the Mac (the field is evaluated per conductor as it was per critical-current law).

**0.122.16** (`Strand`). A new object that no model calls yet: no run changes.

**0.122.15** (`Tape`). A model given a tape computes with its law: identical results and time; nothing to measure.

**0.122.14** (two type questions answered in one place). No arithmetic changed for any law of the package; nothing to time.

**0.122.13** (one parallel law). `current_sharing` on 20 000 values with n = 40: 2.4 ms against 7.6 ms (Newton in ln e,
at most 40 iterations and usually fewer than ten, in place of 60 bisections). The sheet laws call the same lines as
before: no change.

**0.122.12** (the volume's step rule as an option of the sheet models). Defaults unchanged, so no run moves. With
the option, strip with transport current, rtol 1e-3: 100 steps and 7 rejected for a loss +0.25 % off, against 108
and 39 for +0.93 % with the default; 3D strip in a field ramp and hold: 48 steps, -0.75 %, against 45, -0.66 %.

**0.122.11** (constants held twice). No arithmetic and no threshold changed; nothing to time.

**0.122.10** (one line search; the cut rules as a switch). No arithmetic changed: the sixteen test files that use
the seven Newton loops take the same solves (259 tests, the record of every GMRES call compared). The two cut rules
on the 25 quench tests: equal Newton iterations in every test under either rule, in both models.
The dense volume conductor factorises by Cholesky (`DenseFactor(spd=True)`): a conducting ball in a field ramp at rtol
1e-4, one factorisation per step, 3238 unknowns 12.9 s against 23.2 s (159 steps), 9105 unknowns 176 s against 374 s
(154 steps), on the Mac with two test suites running beside it. Tried and not adopted: `DenseFactor` for the dense 3D
sheet solve's kept LU, 32.5 s against 26.8 s at 3337 unknowns (its explicit inverse does not pay at 28 solves per
factorisation).

**0.122.9** (stepping, first part). No solver's arithmetic is changed, so no run is slower or faster per step.
What moves is the number of steps where a rule changed: the strands' adaptive run takes 350 steps where it took
287 on its unit test at rtol 1e-5 (error 6.9e-4 against 1.1e-3; equal error per step taken), the striated sheet's
`relax` takes the same steps for a third of the loss error, and the volume conductor takes the same steps as
before on all 15 measured runs (74 / 207 / 626 with BDF2 and 53 / 101 / 199 with BDF3 on the ramp at rtol
1e-3 / 1e-4 / 1e-5). Measured and not adopted for the volume: the local-error estimate, which needs 1.2 to 1.5
times the steps for the same error (`linalg/stepctl.py`, module text).

**0.122.8** (dense 3D Krylov path: an aged LU replaced before the next system). Strip in a field ramp past
penetration and back, 30 steps, `linear="krylov"`, MacBook Pro M5 Pro on power, one run each: 1645 unknowns 8.6 s
against 11.1 s (69 LU and 1838 iterations against 117 and 2950); 3337 unknowns 60.3 s against 82.8 s (83 and 2368
against 138 and 3604). Loss equal to 5e-16. The frequency-domain solves are the same solves as before (39 tests).
There is no old code to compare with: the research code has the rule that was replaced.

**0.119.2** (`Model2D`: the cut of a Newton update to 2 Kc measures the superconductor's share). One stabilised
turn at 55 kA/m with Kc = 0.3 A/m, a resistor switched in, twelve steps of 0.5 ms: 25 Newton iterations and 12 steps
against 5642 and 103; with Kc = 30 kA/m 34 and 12 as before. The seven runs of the report's table take 0.25 s
against 1.3 s. A tape of 20 elements driven through twice its critical current and back: 69 against 71 iterations.
Runs without a parallel conductance are unchanged. KNOWN_ISSUES 0.119.2. There is no old code to compare with.

**0.119.1** (the striated sheet's Krylov step with `rows=`: a preconditioner kept positive definite, when a
factorisation is replaced, and GMRES going on from its residual). A cable of 21 layers with `rows=`, 21 120
triangles, 8579 unknowns, compressed, `pc_factor=0.5`, BDF2, M5 Pro, 8 threads. A ramp of four steps: 205 s against
234 s (the same GMRES counts; CHOLMOD in place of SuperLU). Ten plateau steps of 1 s: **127 s against 804 s** (1971
GMRES and 2 factorisations against 9748 and 36, no failure against 18). Ten plateau steps of 1, 1, 2, 2, ... 16, 16 s:
1540 GMRES and 10 factorisations against 2217 and 25; a BDF2 step 21 to 23 s against 33 to 48 s, of which about 5 s
are the Cholesky attempt that fails before the one that holds; the whole not timed on a quiet machine. The loss
equal to ten digits in each pair. Six layers (5760 triangles), where none of the old rules bit: the same counts and
loss, 21.5 s against 23.3 s for eleven steps. KNOWN_ISSUES 0.119.1 for what is left.

**0.119.0** (the sign of a strand's current, D58): one sign in the mesh's map from unknowns to nodes; the same
operators and the same number of unknowns, so no change of cost is expected; not timed apart (the unit suite ran
in 896 s on one thread of an M5 Pro with the change, as before it).

**0.118.0** (left-handed tapes numbered from the other edge): the same mesh size and operators, so no change of cost
is expected; not timed apart (the two two-layer reference tests ran in 127 s together on two threads of a loaded
machine). The timing of 2026-11-27 for two layers of opposite helicity against the research code is of the faulty case
in both codes, which a timing can live with.

**The cells' and rows' small systems without LAPACK (0.117.2; M5 Pro, 19 steps, seconds, before and after).** 576 rows of
five filaments with 16 elements: 3.36 and 2.86 on one thread, 0.60 and 0.47 on eight; with 32 elements 13.5 and 17.0,
2.13 and 2.60 (slower on the Mac, whose LAPACK uses its matrix unit; 3.1 and 2.8 in a Linux container on the same
machine). 2880 single cells with 16 elements: 0.83 and 0.48, 0.16 and 0.08. A plain elimination, one pivot at a
time, was 1.5 to 3 times slower than LAPACK on the rows: eight pivots at a time is what is in.

**Rows in the striated sheet (0.117.0; M5 Pro).** No change without `rows=` (the unit tests of the striated
sheet: 75.6 s, as before). With rows the cells are one dense system of nf (n - 1) unknowns per station:

| case | single cells: run, cells | rows: run, cells |
|---|---|---|
| endless tape, 5 filaments, 4 stations, 300 steps, one thread | 1.2 s, 0.81 s (569 Newton) | 2.1 s, 1.47 s (366 Newton) |
| two helical layers, 144 stations of 5, 100 steps, four threads | 34.3 s, 5.2 s (200 Newton) | 29.2 s, 4.9 s (145 Newton) |
| SCSC coupling curve, 72 stations of 10, 3 x 360 steps, four threads | 120 s, 2.7 s per frequency | 158 s, 13.6 s per frequency |

The sensitivities take one inverse of the row's Jacobian and 3 nf right-hand sides per evaluation; nothing of
it has been optimised (the kernel sums are plain loops).


| 2026-12-18 | Nonlinear yoke in 2D, one Newton solve (`em2d.iron.Iron.solve`): the LHC dipole's two-in-one yoke, 11 963 triangles, 6207 free nodes, 422 boundary elements; warm solve at 55 % of nominal current, 5 iterations | MacBook Pro M5 Pro, default threads | 6.0 s: one SuperLU factorisation of the whole Jacobian per iteration with its own column ordering, 1.2 s each (the dense boundary block fills) | 1.1 s: the same matrix ordered for its shape, the interior as a band (reverse Cuthill-McKee), the boundary's nodes and the boundary elements last, 0.2 s each (`_BorderedLU`) | 5.5 | the same iterations and results; a Schur complement on the boundary block was slower (0.45 s, the back-substitutions for 425 columns). The ramp of the dipole with persistent and coupling currents in the yoke: 412 s to 87 s (1 x 5 points per cable), 426 s to 105 s (every strand); ROXIE 1600 s |
| 2026-12-18 | The LHC dipole's ramp in its yoke with persistent, interfilament and interstrand currents, 80 steps (0 to 11.85 kA and 600 s of flat top), yoke of 11 963 triangles (`em2d.strands.IronCoupling`) | MacBook Pro M5 Pro, default threads | 87 s (1 x 5 points per cable) and 105 s (every strand) with the reordered factorisation alone: 72 of the 80 steps fell back to the iron's own Newton solve, 332 factorisations of 0.2 s | 19.5 s and 38.5 s: the iron is corrected by Newton with its exact Jacobian, each iteration one GMRES solve preconditioned from the right with a factorisation that is kept until a solve needs more than 12 iterations: 26 factorisations, 1 fresh iron solve; the tangent is assembled into a fixed sparsity pattern | 4.5 and 2.7 (21 and 11 against the morning's 412 and 426 s; ROXIE 1600 s) | energies unchanged in the first six digits. Two traps met on the way, both in the parent CLAUDE.md's list: a relative GMRES target below round-off near convergence (absolute floor from the sources' scale now), and scipy's GMRES stopping on the left-preconditioned residual and then reporting failure on the true one (preconditioned from the right now). What is left: 6.7 s in 4900 back-substitutions (1.4 ms each, the factor has 1.9 M entries), 5 s in the 26 factorisations, 2.7 s in assembling the iron. A factorisation with nested dissection (CHOLMOD, UMFPACK or Pardiso; none installed here) would cut the first two several times |
| 2026-12-19 | Quench of the LHC dipole in the cross-section (`em2d.strand_quench`): heaters, dump, cold diode, persistent and interfilament currents, 93 steps to 0.6 s, coil alone | MacBook Pro M5 Pro, default threads | 488 s with every strand (8960 points, compressed operators), the only discretisation that ran: 1 x 5 points per cable failed at the first step | 119 s with 1 x 5 points per cable (1600 points, dense operators): the points are uniformly magnetised cells (`StrandOperators(cells=...)`), and the critical current is evaluated per conductor in one call, not per cable (3.5 million calls of the fit were 27 s of a 47 s profile; 292 s before that change) | 4.1 | 28.32 MIITs and 201.6 K against 28.29 and 200.7 K with every strand. What is left in the profile: the heat model's Newton with the Joule source (4700 sub-steps at the onset of the quench) and 20 000 dense products of the strand operators |
| 2026-12-20 | Quench along the magnet with heaters, invented coil of 88 cables, 1 m half-turns, 9 kA, crowbar, whole discharge to 5 % of the current (430 ms): `em2d.strand_quench_z.QuenchAlong` against `em2d.strand_quench_r.QuenchFronts` with 10 segments | MacBook Pro M5 Pro, default threads | 2916 s, up to 44 000 unknowns (h-p adaptive, moving frame). Before the fix of the frame's shift at line ends (9655d78) it reached 60 ms in 2253 s (1107 s after) and stalled at 73 ms | 158 s, 7876 unknowns: fronts tracked on a fixed coarse mesh | 18 | Current within 0.3 %, resistance within 5 %, 12.55 against 12.61 MIITs; hottest temperature 8 K high (adiabatic). `QUENCH_REDUCED_MODEL.md` section 6b |
| 2026-12-20 | The same discharge with the reduced cross-section, `QuenchFronts(lumps=3)`: one line per cable, 3 lumps through each insulation layer, 10 segments | MacBook Pro M5 Pro, default threads | 158 s with the full cross-section (4 nodes per cable, 3 elements through the insulation: 7876 unknowns) | 51 s, 3916 unknowns (49 s with one lump and 2024 unknowns: the lines are no longer what costs) | 3.1 against the reduced model before, 57 against the full model (2916 s) | Results within the reduced model's distance from the full one (`docs/dev/QUENCH_REDUCED_MODEL.md` 6c) |
| 2026-12-23 | Ignition of the heated sections in the LHC dipole in its yoke, one period of the strips (`QuenchFronts`, lumps=3, 11 456 unknowns), 1.9 K | MacBook Pro M5 Pro, 1 numba thread | about 10 minutes for 6 ms, about 1500 steps of 1 us per 1.4 ms (Newton failing on nodes below the temperature floor) | 29 s for the 10 ms from 10.6 to 20.6 ms after firing, 201 steps | about 20 to 30 in the ignition |
| 2026-12-24 | The same heater case with the integrals at the nodes and elements of at most a quarter of a heated section (`QuenchFronts` default, lumps=3, 20 nodes on one period, 36 992 unknowns), whole discharge to 1 % of the current (0.84 s) | MacBook Pro M5 Pro, 1 numba thread, other jobs running beside it | to 23.5 ms after firing: 285 s with 6 nodes and 11 456 unknowns (five runs at once), 2 h with the h-p adaptive model | to 23.5 ms: 305 s (three runs at once); whole discharge 1736 s, 1938 steps, 280 rejected | about 20 against the full model; none against 6 nodes | The price of the mesh is small because the steps stay as many (218 against 203) for 3.2 times the unknowns. Within 4 % of the full model in normal length (`docs/dev/QUENCH_REDUCED_MODEL.md` 6e) |

**0.122.33** (the iron's Newton keeps its factorisation; D31 measured). HTS14 first ramp, 4560 unknowns, yoke of 1154
free nodes and 116 boundary elements, MacBook Pro M5 Pro, one run each. Before: 138.6 s, of which `Iron.solve` 51.9 s
(1512 solves, 7353 Newton iterations, 7353 sparse factorisations at 5.7 ms, 42 s), the sheets' dense preconditioner
28 s (108 inverses) and the sheets' Jacobian products 28 s. After: 119.2 s, `Iron.solve` 32 s, 3268 factorisations,
56626 GMRES iterations. Variants (threshold, step tolerance): (12, 1e-8) 119.2 s; (20, 1e-8) 118.5 s, 2687
factorisations, 80708 GMRES; (40, 1e-8) 125.8 s, 2299 and 145757; (20, 1e-4) 110.9 s, 1 solve damped; (40, 1e-4)
107.6 s, 697 factorisations, 10 solves damped. The absolute floor of the step's residual: 1e-12 of the source's
scale changed a cold static solve by 8e-8 against the old code (the iron rows are scaled by its reluctivity);
1e-14 gives the Newton counts of before and is what is used; 1e-16 costs 1 s more.

**0.122.34** (the residual floor of the strands' iron correction, 1e-12 to 1e-14). Yoke of the tests, 6 steps of the
ramp: 57 corrections of the iron by Newton against 56, 4 full solves as before; no time measurable.

**0.122.35** (the sheets' copper takes the heat capacity `NIST`). A change of one table entry: the heat capacity is
tabulated once per law as before, and no runtime moved. The unit suite takes the time of 0.122.34.

**0.122.36** (`coils.CrossSection` as the base of `Coil`). A split of one class in two, no computation touched: the
154 unit tests on coils, strands and quench take 413 s as before, and a hand-built cross-section gives the coil's
strand model and its magnet in a yoke bit for bit (`tests/unit/test_coils_cross_section_object.py`, 5 s).

**0.122.37** (`CrossSection.model()` for tapes). HTS14 through the cross-section against `benchmarks.hts14.build`,
no yoke: the same number of unknowns (9120 with 15 lines and 8 elements, 1824 with 3 lines), B1 and the stored energy
equal to all digits, b_n to 2.5e-13 units, the harmonics after three steps of the ramp to 6e-17 T. Building costs
what it cost (the matrices are the same); the new tests take 14 s.

**0.122.38** (the circuit rows' closing threshold in the rows' unit, `Model2D.step_net`). One turn discharging through
a copper contact that warms with it (the unit test's case, 1 unknown, 100 steps, 109 thermal passes): 218 Newton
iterations and 480 GMRES iterations, against 387 to 861 and 811 to 1822 before, depending on the last bit of the
copper table; no step redone, against up to 34 extra passes. Where the rows are of order one volt per ampere the old
threshold was already below the linear solver's accuracy and nothing changes.

**0.122.39** (`coils.Winding`). No computation of its own: it calls the generators and `Model3D` with the arguments
the benchmarks wrote out, and the two models are equal bit for bit, so they cost the same. Its three tests take
0.5 s.

**0.122.40** (`contact=` on `CrossSection`). It writes the groups and the ladder that the scripts wrote; the two models
and their runs are equal bit for bit, so nothing costs more. Its three tests take 0.5 s.

**0.122.41** (`Winding.cross_section()`). A list of turns from the paths' numbers; nothing computed. Its two tests take
under a second.

**0.122.42** (the benchmarks through the coil objects; `Winding.heat`). The 3D benchmarks' models are the same bit for
bit and cost the same. HTS14's first ramp and the tape stack (reference tests, 13 cases, 340 s with other jobs on
the machine) pass with their lines in the other order; no runtime moved beyond the noise of a shared machine.

**0.122.43** (`Magnet` for several coils). No solver changed: a magnet's models are the ones a script built before,
with the same sheets in the same order (bit for bit on two tape coils). Building a magnet solves its source model
once, as before; `model()` assembles a second `Iron` where there is a yoke (an `Iron` serves one model), which is the
iron's assembly again and no more. The nine new tests take 10 s together.

**0.122.44** (`CrossSection.heat`). No solver changed. Building the heat model of the HTS14 quarter (76 turns): the
facing turns are found in 5 ms (a k-d tree on the turns' centres, then four candidate line pairs per pair of turns);
the whole heat model takes 0.16 s with 3 lines per turn (1140 nodes, 220 interfaces) and 0.20 s with all 15 tapes
(5700 nodes, 1132 interfaces). The two cases compared with their hand-built form run in the same time.

**0.122.45** (one ACA, one partition, Kc(B) in the 3D Newton matrix as an option). The compressed operators'
set-up is unchanged in a warm process (the same machine code: 900 points with three image sets, 400 segments with
two kernels, four iron bodies: 0.4 s, 0.4 s, 1.0 s before and after, compilation apart). New: the ACA loop is
compiled in every process, 3.3 s (point kernel), 1.8 s (2D), 4.8 s (boundary elements) on the M5; the price of one
loop for three kernels, since numba keeps no cache of a loop that takes a function. `kc_jacobian` on three tapes
0.1 mm apart (40 steps): dense 1.9 s against 5.1 s (no step redone), compressed 2.3 s against 2.3 s (192 Newton
iterations against 237, 1507 field evaluations against 221). The step rules on the block coil: `ALGORITHMS.md`,
section 10, 0.122.45.

**0.122.46** (one run loop, one Newton loop in 2D, a cell as a row, one near-matrix rule). No run of the unit
suite takes another step or another Newton iteration (635 runs compared by hash), so run times are those of
0.122.45. The cells of a striated sheet, 20 000 cells through five steps, three runs each way with the machine
under the same load: 0.11, 0.13, 0.16 s before and 0.16, 0.12, 0.12 s after. Measured and not adopted: the dense
2D model's budget rule in the dense 3D solve (7.0 s against 6.3 s at 1501 unknowns, 38.5 s against 40.2 s at
2997), the cut-off per pair in the volume's near matrix (2.7 times the GMRES iterations). `ALGORITHMS.md`,
section 10, 0.122.46 has the counts.
The coil objects added in 0.122.46 change no existing path; their tests take 0.5 to 2.3 s a file (five files,
22 tests). The striated sheet with `rows=`, generic cables of helical layers (2 mm tapes of five filaments, 16
elements a pitch, a ramp of four steps and a plateau of eight, BDF2), GMRES per Newton system on the plateau and
on the ramp in all: six layers (2339 unknowns) single cells 22.1 and 238, the default 54.9 and 308,
`pc_potential="clip"` 48.4 and 301; ten layers (3899 unknowns) 27.4 and 864, 51.3 and 894, 43.8 and 1880 (the
first step: 19 Newton iterations against 3). The runs take 10 to 16 s and 49 to 62 s.

**0.122.47** (one Newton loop in `Model3D` and in the strand model). No run and no strand solve of the unit suite
changes (compared by hash), so run times are those of 0.122.46. Measured on the way, a strip of 320 triangles
with a terminal: one step from rest to 30 A of 100 A takes 28 Newton iterations with the current prescribed and 3
with a network that prescribes it; a ramp to 80 A in 40 steps 91 in all (`ALGORITHMS.md`, section 10, 0.122.47).
`VolumeModel.run` on the run loop's landing rule: a ball in a field ramp with 40 and 200 record times, steps at
rtol 1e-3 / 1e-4 / 1e-4 with BDF3: 103, 236, 139 and 245, 367, 438 (before 113, 252, 170 and 263, 415, 572).
The coil cases added in 0.122.47 change the cost of no existing path; their four test files take 2 to 6 s each.

**0.122.48** (books of the 3D supply after a corner; the pancake runs). No solve changes, so no run time does.

**0.122.49** (the first step of a continued `run_circuit`; `rows=` without CHOLMOD). No solve changes. Generic
cable of ten helical layers with `rows=` (3899 unknowns, a ramp to 1 T and half the critical current in four steps
and a plateau of eight; M5), GMRES
per Newton system on the plateau and wall time: with CHOLMOD the default 41.3 in 38 s and "clip" 38.7 in 32 s;
without it 50.4 in 39 s and 34.9 in 36 s.

**0.122.50** (the heaters' convention at their firing time). No solve changes, so no run time does.

**0.122.51** (3D iron with contacts and electrodes). New capability, no old code to compare with. The iron's
vector potential with near tetrahedra exact: 20 000 points under 432 tetrahedra 0.29 s against 0.003 s with dipoles
alone (laptop, on battery), once per pass of the iron iteration. A strip of 517 unknowns with electrodes under a
block of 432 tetrahedra, 20 steps: 1.9 s with its twin through a terminal, both models; 0.1 s without iron.
Models with iron and holes or terminals pay the exact part on their boundary edges' midpoints only.

**0.122.52** (an applied field from a boundary). New capability. Building a `BoundaryField3D` (dense inductance of
the surface, one Cholesky): 0.07 s with 200 nodes, 0.06 s with 800 (after compilation), 3.2 s with 3200 in the
prototype through `Model3D`. Evaluation is every triangle against every point (exact triangle potential), as
`FieldTable3D`'s interpolation is not: a strip of 192 triangles in the field of an 800-node sphere, the
sphere's build included: 0.2 s for ten steps. `BoundaryField2D`: one dense solve of the number of segments.
Laptop, on battery.

**0.122.53** (the strand model's yoke answers an applied field). One evaluation of the field object at the iron's
collocation points per step; no solve changes. Two strands in a yoke of 48 boundary edges, 30 steps: under 1 s.

**0.122.54** (the iron's vector potential from its boundary data; paths; the axisymmetric boundary field). The
iron's potential per call of 2000 points: 51, 120, 107 ms with 432, 3456, 11 664 tetrahedra, against 37, 93, 63 ms
for the magnetisation's (single runs on the laptop, noisy: 1.3 to 1.7 times); its sparse factorisation once, 4, 46,
225 ms. The strip with electrodes under a block: 1.58 s before, 1.59 s after; with the iron twice as fine 5.31 s
before, 6.54 s after. The path tests take 1.8 s together. A band of 40 elements in an axisymmetric boundary field:
0.03 s, the ring kernels at the model's points being kept between steps.

**0.122.55** (network faults in `run_circuit`; the cases built and not run). No solve changes. The new test files:
9 tests in 4 s, 8 in 2 s, 9 in 25 s (the slowest 5.3 s), 7 in 4 to 9 s, on the laptop under load.
Iron with a volume conductor: a copper plate of 480 tetrahedra over a block of 288, 34 passes of the iron iteration,
2.3 s; the same plate as a sheet 0.23 s. `iron_flux` 51 ms a pass, `iron_source` 5 ms.
A 3D network step that ends at rounding: the no-insulation pancake of 5214 unknowns charged through a network, 20 s
of model time, 911 s before and 7 s after (794 steps and 27 784 Newton iterations against 50 and 52).

**0.122.64** (the tree by default for surfaces; kept trees). `field_derivatives` with its defaults on 61 440 surface
triangles and 1000 points in the bore: order 0 12.8 s before, 2.5 s now; order 4 91 -> 26 s; order 8 284 -> 84 s;
5000 points at order 0 46.7 -> 4.7 s. A step of a transient on 230 400 triangles, 1000 points: 9.6 s with a fresh
tree, 1.5 s with `KeptTree`. All tables: ALGORITHMS. A fresh tree costs what it did (the same routines in the same
order). `tests/unit/test_em3d_derivatives.py` 24 s (was 21 s).

**0.122.63** (B of segment coils). `Coil.B`, 996 points x 14 510 segments: 51 ms before, 23 ms now (4 threads; 200
and 105 ms on one). `field_derivatives(order=0)` of a segment coil with its defaults, the same case: 3157 ms before
(direct, two passes), 23 ms now (closed form); the tree 447 ms (`relative_to="sum"`) and 547 ms ("value"). 1.2 to
1.9 ns a pair of point and segment on 4 threads, 4.0 ns on one. Larger cases and the orders above 0: ALGORITHMS.
All on the Mac on battery with nothing else running. The old research code's `coil.py` is the arithmetic of
`segment_AB`, so `Coil.B` is now twice as fast as it.

**0.122.62** (peak field and margins in 3D). No solve changes. `WindingField.margins`, a cable of 36 lines through a
coil end, on the Mac on battery: 0.14 s for 200 pieces (7200 points on 7200 pieces), 0.28 s for 400, 1.45 s for 800;
with 144 lines 0.96, 4.2 and 17.7 s for 200, 400, 800 pieces (the square of the count: 1.3e-9 s a pair). A canted
layer of 40 turns, 10 lines: 0.24, 0.73, 3.4 s for 36, 72, 144 pieces a turn. The bisections are a few ms.
`tests/unit/test_coils_field3d.py` 1.3 s. Old code: none to compare with (ROXIE's 3D peak field is not ported).

**0.122.61** (the cable's lean; default weights of `optimise_end`). No solve changes. A `CylinderCurve` with a
lean costs what one without does. `optimise_end` with the new default: 20.5 s (3683 evaluations; was 25 s and 6757
with 0.7 / 0.3), 1.3 s with two points added and 200 elements. The lean alone, three coefficients a semi-arc, 200
elements: 1.2 to 2.6 s (119 to 252 evaluations); five: 3.9 to 11.5 s. Lean, shape and lift together, two points
added: 21 s (2941 evaluations). `tests/unit/test_coils_mandrel.py` 12 s (was 5.6 s: the default search and the
lean's, 1.3 and 2.6 s, and one more curve's tables).

**0.122.60** (multipoles in tesla; a lifted coil end). No solve changes. `cct_amplitudes`: closed form. A
`CylinderCurve` with a lift costs what one without does (the same table, one more coordinate). `optimise_end`: 25 s
for the default (eight points added, 400 elements, 6757 evaluations of 4 ms: differences in 36 unknowns), 2.1 s
with two points and 200 elements, 0.2 s for the lift alone.
`tests/unit/test_coils_cct.py` 2.6 s (was 1.6 s: Biot-Savart of 80, 160 and 320 turns), `test_coils_mandrel.py` 5.6 s (3.3 s of it the search).

**0.122.59** (combined-function uni-layers). No solve changes. `uni_layer_angles` for two orders, 37 lines, with the
Newton steps: 2 ms. `tests/unit/test_coils_mandrel.py` 2.1 s (was 1.2 s: one more test with two 1 m layers).

**0.122.58** (canted windings in general, curves on a cylinder). No solve changes; geometry only. `CCT._line` with 720
stations per turn, 3 turns: 6 ms (seven evaluations of the line per station for the differences). `uni_layer` of
seven lines with its clearance check: 0.1 s. `tests/unit/test_coils_cct.py` 1.6 s, `test_coils_mandrel.py` 1.2 s,
each with 3D runs.

**0.122.57** (developable strips, joined paths, the cloverleaf turn). No solve changes; geometry only, no old code
to compare with. `BezierStrip.strip` on 401 stations of a 16-point curve: 4 ms (it evaluates a table of 1024 steps
with them, each time). The cloverleaf turn's sheet of 608 x 2 elements: 0.05 s. `tests/unit/test_coils_strip.py`
0.7 s, `test_coils_joined.py` 0.8 s, both with a 3D run.

**0.122.56** (the cos-theta coil end). No solve changes. `cos_theta_end` against ROXIE's routine `coil_` on the same
block (4 cables, 24 intervals, hyperellipse of order 2.3): 36 ms in Python against 30 ms for ROXIE's compiled routine
started as a process (the process start is most of that; the routine alone was not timed). 10 cables with 60
intervals: 0.13 s. The Python is slower per operation and it does not matter at this size; the quadrature is the one
part written with arrays. `tests/unit/test_coils_cos_theta.py`: 0.8 s. `coils.Route` is closed forms piece by piece
(no old code to compare with); `tests/unit/test_coils_route.py`, with three 3D runs of 480 triangles: 0.9 s.

**0.122.65** (tapes that share their current, `coils.shared`; no older code to compare with). The HTS14 benchmark
cross-section without yoke at 27 485 A, 76 turns of 15 joined tapes in the quarter, 8 lines per tape = 9120
lines, the benchmark's 20 K law as a raw fit, Mac (ARM). "shared", "uniform" and "perpendicular": 0.9 s each,
nearly all of it building the near operator. "self-consistent": 17.1 s for 1013 products with the operator
(7.5 million pairs within 12 mm, 269 MB), most of them on the march up the load line. The coil's limits by the
four definitions, fraction of Ic / fraction of the load line: self-consistent 0.644 / 0.781, shared 0.642 /
0.781, uniform 0.811 / 0.891, perpendicular 0.733 / 0.836.
What the choices cost, self-consistent load line of the weakest turn: reach 6 / 12 / 24 mm 0.7827 / 0.7811 /
0.7843 in 2.9 / 17.1 / 63.2 s (77 / 269 / 832 MB), so the reach is NOT converged at one tape width: the spread is
0.4 %, and a far field that follows the currents would be the cure; lines per tape 4 / 8 / 16 0.7796 / 0.7811 /
0.7814 in 3.7 / 17.1 / 71.1 s. Tapes that do not share (`share="tape"`): 0.809. A pair of tapes in 3D (640
lines, dense): 0.36 s for all four definitions. Where the time would come down next: an accelerated fixed
point (the march spends about 15 products per step) and the operator in single precision.

