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
| 2026-11-28 | Kc(B) inside the 3D Newton iteration against the passes (0.46.0): field ramp and hold in 48 steps with a Kim law, a strip of 4608 triangles and a stack of 8 tapes of 3200 (compressed); reference: Kc converged to 1e-7 | Mac (ARM); the bridged-sample sweep ran beside it | not applicable (the research code lags Kc a step) | strip: extrapolated Kc 10.3 s (276 Newton, loss -6.5e-4), two passes 15.1 s (427, -4.1e-5), inside Newton 10.3 s (271, +1.3e-6). Stack: 12.6 s (294, -6.3e-5), 14.6 s (383, -9.4e-5), 13.7 s (269, -5.9e-7) | 1.0 against the old default, 1.1 to 1.5 against two passes | the gain is accuracy at the same cost: one field evaluation per residual is added, a pass (a whole Newton solve) is saved |
| 2026-11-28 | Set-up of the compressed 3D operator on a wound stack (two pancakes of 20 turns, 30 x 4 per turn: 9600 triangles, 7.9 million near pairs at 2 element sizes), near part built by row ranges (0.47.0) against all at once (0.46.0) | Mac (ARM), other runs beside it | 0.46.0: 4.0 to 8.6 s, peak 1.38 GB | 4.2 to 4.8 s, peak 0.66 GB | time 1, memory 2.1 | 66 instead of 157 bytes per pair at the peak; the operator itself is 27. The research code is not compared: its near field of this case was timed in the Pancake3D row above |
| 2026-11-28 | 2D compressed path, 14 T block coil with yoke, the width of the near field the preconditioner factorises (H-matrix leaf 64 / 128 / 256), 4 threads, machine idle (`docs/dev/profile_2d/time_compress.py lines=5|15 ne=40 leaf=...`) | Mac (ARM) | not applicable | 15 200 unknowns, 10 steps: 83 / 196 / 98 s (44.5 / 24.8 / 20.8 GMRES per Newton system). 45 600 unknowns, 2 steps: 260 / 218 / 392 s (209 / 128 / 85) | at best 1.19 (45 600, leaf 128); 0.4 to 0.85 elsewhere | fewer iterations, dearer factorisations and solves: the default stays. KNOWN_ISSUES 0.48.0 |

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
