# Roadmap

Phases are ordered; items inside a phase can run in parallel sessions when they touch different files.
Status markers: `[ ]` open, `[~]` in progress, `[x]` done.

## Phase 0 — Scaffold
- [x] Repository, CLAUDE.md, docs skeleton, CI with unit and reference tiers
- [x] Licence: GPL-3.0-or-later, Copyright CERN (D6)
- [x] EOS reference-data area and CI account (D4): `rebcoai` reads `rebco_ai_reference`, tested 2026-11-25
- [x] Migration map (`MIGRATION_MAP.md`); one item left open: volT vs RAT-EC, after a same-node timing comparison

## Phase 1 — Foundations
- [x] Run-report library (D3), 0.6.0: `rebco_ai.report`; the solvers of Phase 2 must fill it. Was:: provenance capture (inputs, versions, git state, runtime, peak memory),
      HTML writer with embedded interactive plots
- [~] Materials (first stage done 2026-11-25: Kc models, sheet laws, SuperOx fit evaluation, copper and
      thermal laws; second stage same day: loader, fitter, FFJ fit, approach to Tc;
      SST tape law withdrawn (D11); open: D11 audit of the remaining extrapolations (RRI fits below 15/20 K and above 8 T, in field above 85 K; Fleiter low-field repair; Hastelloy k; assumed densities; silent clamps outside 4-300 K), a refit using the single self-field points between and above the temperature nodes). Scope: Ic fits (Fleiter with the low-field fix, Senatore Lorentzian/Gaussian fitter, RRI datasets
      13708690 and 23536374, SuperPower), cp, k, ρ — each with
      its data source and validity range recorded in the report
- [x] Profiling study of the old 2D code (`PROFILE_2D.md`): 80-90 % dense linear algebra, kernels < 1 %;
      2D stays in Python, C++/CUDA is a 3D matter
- [x] Rat MLFMM GPU benchmark on lxplus against the H-matrix (open since `PROFILE_3D.md`), before Phase 3. Done 2026-11-29 (`PERFORMANCE.md`, "Project-Rat's MLFMM against the H-matrix"): RAT on a GPU wins on product, set-up and memory from 1e4 to 1e6; the H-matrix keeps the CPU. Recommended: an MLFMM far field by linking RAT, GPU only, above about 3e4; the formulation (point-kernel contract, accuracy and the solver's tolerances; not the near field, as first written) is drafted in `MLFMM_FARFIELD.md` for agreement.
- [x] Cluster job flow (D8): EOS drop box + scheduled job on lxplus, replacing the ssh bridge. (Done and in use: `rebco_ai.cluster`, the box `rebco_ai_jobs` on EOS, deployed 2026-11-28; 77 jobs had come back through it by the morning of 2026-11-29, the toolkit's and the cable project's. This line was stale. What is still open is in `CLUSTER.md`.)

## Phase 2 — 2D core (D5)
- [~] T-V-ψ thin-sheet: Cartesian dense core ported 2026-11-25 (0.7.0, bit-identical to the old code on the PSI stack);
      axisymmetric metric and ring kernels ported 2026-11-25 (0.9.0: old code reproduced to 1e-13, setup 7x faster);
      circuits with free currents ported 2026-11-26 (0.10.0: networks in the Newton system, finite turn-to-turn
      contact resistance, a time loop with events and energy books; old code reproduced to 1e-15, 4x faster);
      compression ported 2026-11-26 (0.14.0: H-matrices with a preconditioner that is not the research code's,
      see `MIGRATION_MAP.md`); open: an H-matrix LU if the iteration counts at 5e4 unknowns and above hurt
- [x] Solver options 1-3 of `PROFILE_2D.md`, taken together as a Newton-Krylov solve with a kept
      single-precision inverse (0.8.0, 2026-11-25): 3.2-5.7x on the PSI stack at N = 500-4000, losses equal to
      1e-13. HTS14-size timing: done with the iron (0.12.0, `PERFORMANCE.md`). Open: GPU dense back-end (option 4)
      only if that is not enough
- [~] Reference: PSI 5-tape straight stack (E1–E3) done (`tests/reference/test_psi_stack.py`); 14 T block-coil
      cross-section done (0.12.1, D13): `benchmarks.hts14`, `tests/reference/test_hts14.py`. Every tape resolved
      (15 lines x 20 elements, 22 800 unknowns): run 2026-11-27, ramp loss 109.1 kJ/m and b3 -27.93 against
      GetDP's 109.8 and -27.5 (numbers in the test's text). 15 x 40 (45 600 unknowns, BDF2) finished 2026-11-27:
      109.5 kJ/m and -27.80; the mesh across the tape is converged to 0.13 units in b3 and 0.4 % in the loss.
      With that, BDF2 became the default time integration (0.38.0, with short steps after corners 0.39.0)
- [x] BEM-FEM non-linear iron (0.12.0, 2026-11-26): `em2d.iron`, both metrics, with the axisymmetric
      double-layer kernel corrected; HTS14 reproduced to 14 digits. Permanent magnets (not in the research code's 2D solver): 0.18.0, `materials.bh.PermanentMagnet` as
      the law of a mesh region, tested against closed forms
- [x] Mortar coupling between layers: nothing to port in 2D (checked 2026-11-26). The research code's mortar
      (`striation/mortar.py`) is the resistive contact between two sheets whose potentials vary ALONG the
      conductor, with non-matching meshes: 3D only, used by `surfT_contact` and the cable codes; `sc2d` never
      used it. A cross-section has one voltage per group, so current transfer between tapes is the lumped
      contact of `em2d.circuit`. The thermal mortar interfaces between non-matching meshes are in
      `thermal.Interface` since 0.11.0. Stays on the list of Phase 3
- [x] A second contact branch per turn: not built (D15)
- [x] 2D thermal (0.11.0, 2026-11-26): `heatfem` and the 2D part of `heat_iface` ported as `rebco_ai.thermal`,
      Cartesian and axisymmetric, resolved insulation layers now tested in 2D in both; `sc2d/thermal2d.py`
      retired. Electro-thermal coupling (quench): done 0.13.0 (`em2d.quench`, adiabatic and with conduction).
      Joule heat of turn-to-turn contacts into both variants: 0.15.0. The implicit-Euler heat source
      under-books a discharge by its numerical dissipation; adding that term, or a trapezoid source, was
      examined and rejected (`PROFILE_2D.md`, "Which loss book"). A second-order integrator (BDF2) was
      prototyped outside the solver: with the trapezoid book 2 to 20 times closer on ramp, charge and
      discharge, no better on the relaxation after a corner (`PROFILE_2D.md`). Built into the solver in
      0.17.0 as `scheme="bdf2"` (agreed 2026-11-26): yoke, Kc(B), applied field, lumped inductances, thermal
      source, compressed path. Open: an error estimate of its own for error-driven steps; a second-order
      heat conduction; whether it becomes the default (the reference values are implicit Euler's). Contact resistance as a function of the
      temperature: 0.16.0

## Phase 3 — 3D core (started 2026-11-27; 2D speed work is done here, where it serves both)
Proposed order, each stage with its reference test and its runtime against the research code:
- [~] 0. What every 3D solver needs: exact near-field integrals on triangles (`nearfield_nb`: ported 0.20.0
      as `kernels.tri3d`, with full-precision quadrature constants and the closed-form self term), the field of
      surface currents with its exact near part (`bsfield`, `bsnear`), the point-kernel H-matrix with image
      sums (`hmat`, `hmat_img`), sparse factorisation back-ends (`pcsolve`), the hybrid primal-dual Newton
      (`pdnewton`), surface meshes
- [~] 1. (0.21.0: the dense model of `surfT.py` is in, `em3d.Model3D`: Brandt-Indenbom within 1.1 %, a flat
      ring against the axisymmetric solver within 0.5 %, the research code to 2.5e-10. 0.22.0: mirror and
      periodic images, endless strips with transport current against the 2D solver within 1 %, and the
      point-kernel H-matrix. 0.23.0: the compressed model, twice as fast as the research code on a strip of
      12 288 triangles. 0.24.0: the safeguarded start of the Newton iteration (22 to 40 % fewer iterations) and the
      primal-dual Newton as an option; 2.4 to 2.7 times the research code's speed on that strip. 0.26.0: Kc in the
      field of the sheet currents (exact near part, tree), against the 2D solver within 0.2 %. 0.27.0: resistive contacts between
      sheets with the exact mortar form, the research code's contact solver to 6e-10 and 4 to 5 times its speed.
      The striated tape against the 2D solver (B1) within 0.2 %.
      Next: periodic strand cables.) Surface-T solver for one conductor or a few: `surfT`, `surfT_img`, `surfT_fast` (images, transport
      current, waveforms, AC loss, moment). References: Brandt-Indenbom strip in 3D (A1), image sums (A3),
      striated tape against the 2D long-tape result (B1), the research code's regression tests
- [x] 2. (0.27.0 planar; 0.36.0 curved faces, a winding against its next wrap, a curved face of a volume.) Resistive contacts between sheets with the exact mortar (`surfT_contact`, `mortar`): B2, B3
- [~] 3. (0.29.0: helical cable meshes. 0.35.0: frequency response, and the SCSC cable without bridges against
      its source: within 7 % from 20 to 100 mT, too low below. Open: the bridged samples (mesh and run time
      only), several layers (contacts on curved faces: 0.36.0), the strand model, G1 to G7.) Periodic multi-strand cables (`surfT_pc`): G1 to G7
- [x] 4. (0.44.0: sphere and Halbach cylinder against closed forms, coupled to sheets with the flux through holes.
      Open: the iron in the sheets' Jacobian, images, compression of the boundary operator, a cut.) 3D iron and permanent magnets (`iron3d`, `surfT_iron`, `halbach`)
- [~] 4b. (Built 2026-11-29, D32, `Iron3D(bem="hmat")`: the BEM block as H-matrices with images, GMRES with the
      block-triangular HODLR + Robin preconditioner, inexact Newton; dense against compressed to 1e-7 on the yoke, the
      5 mm yoke (38 608 boundary triangles) solved in 9 GB where dense needs about 55 (`PERFORMANCE.md`). Dense stays
      the default. OPEN: the two coupling evaluations below, and the default switch. Asked by the owner 2026-11-29: "I am sure large BEMFEM cases need iterative solve. We should do that
      today.") **The 3D iron's boundary operator compressed, and its solve iterative.** Today the BEM block (single
      and double layer on Gamma) is dense, LU-factorised once and eliminated, and each Newton iteration on mu solves
      a dense system on the boundary nodes: N^2 storage and N^3 factorisation in the boundary size. To build: the two
      layers as H-matrices (the package's ACA on the BEM kernels, mirror and sector images included, as
      `hmat_point` does for the sheets); the iron's linear solve by GMRES on the boundary unknowns, preconditioned by
      a HODLR factorisation (`linalg.hodlr`) of the compressed block; the inner tolerance tied to the outer Newton on
      mu. With it, the two coupling evaluations: iron -> sheets (`field_operator`, a dense map refused above 8 GB)
      and sheets -> iron (`iron_source`, a direct sum over 7 points per triangle), compressed or by a tree. Not the
      MLFMM for the block (it gives products, not a factorisation: `MLFMM_FARFIELD.md` section 6a). Formulation
      written down and agreed first (the preconditioner, the inexact inner solve inside Newton, the tolerances);
      reference tests: the sphere and the Halbach cylinder against their closed forms, and the dense path against
      the compressed one to the compression's accuracy, with images and with a sector.
- [~] 5. (0.37.0: face-to-face and edge-to-face interfaces, the coupling to `Model3D`, a normal zone along a tape
      against 1D to 3e-5, a tape on a copper block quenched. 0.40.0: the FiQuS Pancake3D benchmark at 30 x 4
      elements per turn: field +0.7 %, energy -1.6 %, voltage -2.6 %, temperatures within 0.05 K of FiQuS, the
      research code's run reproduced. Open: FiQuS's own mesh count (memory of the near field in a stack).) 3D thermal (face-to-face and edge-to-face interfaces, coupling); FiQuS Pancake3D benchmark
- [~] 6. (Decided 2026-11-27, D17: port `volT`. 0.31.0: tetrahedral meshes, edge elements, dense and
      compressed operators, frequency domain; the research code to 1e-14, TEAM 7 at 50 Hz within 1.5 to 2.7 % of
      the measurement. 0.32.0: time stepping. 0.33.0: sheets and a volume in one
      model, coupled through the inductance (`em3d.mixed`). 0.34.0: current between a sheet and the volume, and
      electrodes (D18): Ohm's law to 1e-8, a lap joint against the transmission line to 0.03 %. Open: circuits
      and voltage sources. Heat: stage 5, 0.37.0.) Volume eddy currents: port `volT` or build on RAT-EC (to be decided on a same-hardware timing);
      then the coupled operator for sheets, volumes and circuits (`ec3d_*`)
- [ ] Found missing from the stages above in the review of 2026-11-27 (`REVIEW_2026-11-27.md`, section 5; the
      order is one of its open decisions): a source field that is not uniform (coils with prescribed currents: done in 0.28.0; a prescribed A(x, t) from a table is not);
      the cable mesh generators before the cables (they are in Phase 4); small-signal frequency response and
      Debye fit; contacts on curved faces; terminals on open sheets, current through a joint, a supply circuit;
      sheet-volume contact; signed field angles in 3D; Kc(B) inside the 3D Newton iteration; error-driven steps
      in 3D; reference data with a publishable provenance for SCSC, TEAM 7 and the SuperPower Jc fit; a speed
      target per benchmark.
      Status 2026-11-27 (0.41.0): done are the frequency response (0.35.0), contacts on curved faces (0.36.0),
      current through a joint and the sheet-volume contact (0.34.0), terminals on open sheets (0.40.0), the
      reference data (D17, D19). Status 2026-11-28 (0.51.1): done since are the supply circuit in 3D (0.42.0,
      `network=`), error-driven steps in 3D (0.43.0, `lte=`), signed field angles in 3D (0.45.0), Kc(B) inside
      the 3D Newton iteration (0.46.0). Done 2026-11-29 (0.57.0, D28): a source field from a table, `kernels.tables`. STILL OPEN: a speed target per
      benchmark (the measured times against FiQuS and RAT-EC are in PERFORMANCE: a target can now be set)
- [ ] GPU paths for the matvec and near field, measured on lxplus once stage 1 runs; with them the
      preconditioner work for large models (the research code's shifted near kernel made its truncated
      near field positive definite: GMRES 221 -> 4.7 per Newton iteration on 24-tape stacks)

## Overnight list of 2026-11-27 (B. Auchmann: "all should be done, except for homogenised models")
Scope: "a rather general-purpose toolkit. parts that are clearly specific to a single application need not be
on this gitlab"; "speed matters (a lot!)". In this order; each item is ticked here when it is pushed.
- [x] a. (0.42.0) Circuits and voltage sources in 3D (terminals, electrodes and source coils with free currents)
- [x] b. (0.43.0, with a second-order estimate for BDF2 in 2D and 3D) Error-driven time steps in 3D
- [x] c. (0.44.0) 3D iron and permanent magnets (`iron3d`, `surfT_iron`, `halbach`)
- [x] d. (0.45.0: strands joined at the ends as unknowns of the mesh, `helical_layers`, contacts between joined strands; research
      strand solver reproduced to 7e-10 and 2.6 times faster. The bridged samples' time constants: 17.5 / 15.6 / 20.4 us against
      19 measured. Open: a loss run of a bridged sample, G1 to G7 (item i's generators).) Periodic multi-strand and multi-layer cables (`surfT_pc`, `cable_layers`); the bridged SCSC samples
- [x] e. (0.45.0: signed angles. 0.46.0: Kc inside the Newton iteration, the default, at the old cost and some hundred times
      closer; heat across a periodic seam; the resolved layer between two shells. Open: dKc/dx in the Jacobian.) Signed field angles in 3D; Kc(B) inside the 3D Newton iteration; heat with periodic images; a resolved
      layer between surfaces tested in 3D
- [x] f. (0.47.0: near part built by row ranges, half the peak memory. 0.48.0: the ramp case at FiQuS's 60 x 8 run here, 15 GB and
      65 minutes: field +0.8 to +1.2 %, energy -0.7 to -1.4 %, voltage -2.7 %, as on the coarser meshes. Open: the defect case on
      that mesh; a lighter preconditioner than a 10 GB factorisation.) A leaner near field for wound stacks; Pancake3D at FiQuS's 60 x 8
- [x] g. (0.47.0: TEAM 7 at 200 Hz is a phase of 2.9 degrees. 0.48.0: SCSC below 20 mT was half the mesh across the filaments and
      is not the n value; the readings' frequency slope there is unexplained. Pancake3D voltage: an estimate (terminal tubes and
      the notch give 0.5 to 0.6 of the missing 0.74 micro-ohm), not run.) Discrepancies: TEAM 7 at 200 Hz, SCSC below 20 mT, the Pancake3D voltage (FiQuS's notch)
- [x] h. (0.48.0: measured. A wider near field for the preconditioner halves the iterations and does not pay in time:
      83 s at the default against 98 to 196 s at 15 200 unknowns; 260 against 218 s at 45 600. Default unchanged. Open, and
      not a night's work: a coarse space or deflation, an H-LU, a GPU product. **2026-11-29: the hierarchical factorisation is built,
      `compress=dict(pc="hlu")`, D29: 19 times faster at 45 600 unknowns; in 3D it pays on a volume-filling stack only, PERFORMANCE.**) 2D speed at the converged mesh
- [x] i. (0.47.0, as far as it goes without a login or a GPU: `rebco_ai.cluster` as a proposal, tested locally, not deployed; `PointHMatrix.apply_batched` for an array
      library, never run on a GPU; stack and Roebel generators. Open: everything that needs lxplus or a GPU.) Cluster job flow (D8), as far as it can be built without the user's login; GPU paths: what can be
      prepared without a GPU; cable generators (stack, Roebel, ...)
## While the owner is away, 2026-11-28 (answers given before leaving)

Allowed: jobs on HTCondor through the job box under the owner's account, tests and real runs. Chosen to work on:
Pancake3D, 2D speed, sector symmetry; and the T² cable is to be ported here (D22). Not chosen: the bridged SCSC
loss runs and the cable cases G1 to G7.

- [~] 1. (code done and tested locally: `submit(gpus=)`, a GPU environment built on demand, `gpu_farfield.py`. First run of the
      runner on lxplus, by the owner at 10:29 on 2026-11-28: failed on the Python it chose (3.11.9; the pinned numpy
      needs 3.12) and had started a venv in the synced EOS home. Both repaired the same morning: the environment is
      one archive in the box, built from the newest Python on CVMFS (`CLUSTER.md`). The acrontab entry was not
      there (`acrontab -l` empty). WAITS for the owner to run the runner again and to make the entry.) GPU jobs in
      the flow, the first CPU job through the box, a GPU test
      of `PointHMatrix.apply_batched`
- [~] 2. (the ramp: done on 4 batch cores, 7755 s against FiQuS's 5332 s, PERFORMANCE; the defect case is running, at t = 40 of 100 s after 2.3 h.) Pancake3D: the defect case on FiQuS's 60 x 8 mesh, as a cluster job; and the ramp on 4 cores, for a
      time on the batch system that FiQuS's 5332 s (4 cores) can be compared with
- [x] 3. (run on 30 x 4: the voltage is -0.6 to -0.8 % of FiQuS's with both, where it was -2.6 %; the notch's resistivity from
      FiQuS's input on disk, its length from the mesh count.) Pancake3D: the terminal tubes' resistance and the transition notch in the benchmark
- [x] 4. (measured, not built: the preconditioned inductance has N / 45 outlying eigenvalues, 89 at 4560 unknowns and 219 at
      9120, so about a thousand at 45 600: a few dozen recycled vectors cannot do it. KNOWN_ISSUES 0.50.0.) 2D speed at 45 600 unknowns: deflation
- [x] 5. (2D: 0.50.0, `Images.sector`. 3D: 0.51.0, `sector_images`; `SECTOR_SYMMETRY.md` says what is not built: sheets across the cut.) Sector symmetry for the sheets, 2D and 3D
- [x] 6. (`docs/dev/SECTOR_SYMMETRY.md`, with two questions for the owner.) Sector symmetry for the iron: a written proposal only
- [x] 7. (0.49.0) The T² cable generator into `em3d.cables`
- [x] 8. (asked while away: "needle elements", a colleague's note.) `kernels.needles`, `Model3D(pair_rule="extruded")`: 0.49.0.
      **0.50.1: the rule was wrong on stacked tapes with the same mesh** (a division by zero swallowed by the parallel
      loop; KNOWN_ISSUES 0.50.1), found by the preconditioner comparison below.
      Open from the note: a needle-aware far field, block-Toeplitz straights. The preconditioner pattern by width
      is measured (see PERFORMANCE): it loses to the pattern by edge on a stack.
- [~] 9. (asked while away; the owner, later the same day: "feel free to run any benchmark cases you would like; you can also
      download from the rat and fiqus gitlab whatever suits you") Speed benchmarks against FiQuS, RAT and RAT-EC, 3D first.
      FiQuS: its times are on disk (ramp 5332 s, defect 3.1 h, 4 cores on lxplus); ours on 4 threads of the Mac are in
      PERFORMANCE (300 s at 30 x 4, 1077 s at 30 x 8); the equal-mesh, equal-machine run waits for 1.
      RAT-EC: its paper (arXiv 2610.21315) has the times of its sphere, ring and TEAM 7 cases on a 64-core node with a GPU.
      The sphere case is run here on the same definition (`profile_3d/sphere.py`): per step this code is slower
      (PERFORMANCE). Open: the levers found there (linear tolerance, H-matrix tolerance, refactorisations), TEAM 7 in the
      time domain (`profile_3d/team7.py transient=5`), the ring, and the same on a batch node.

### The list of 2026-11-28, 15:40 (B. Auchmann: "very good, work off the list please")

Asked what there is to do while the cluster jobs run; the five candidates, to be worked off in this order:

- [x] A. (0.52.0: `IronMesh(cut=)`, `cut_face_tie`, `sector_mesh`; one sector against the whole ring 1e-12.) 2D iron with sector symmetry. Decided (D23): the cut faces need NOT have matching meshes (a weak tie),
      and iron and conductors always share one symmetry. Formulation written down in `SECTOR_SYMMETRY.md` first.
- [x] B. (0.54.0: the needle-aware far field is built, `compress=dict(needle_far=10)`: set-up 11 s on that case, 762 near pairs per triangle instead of 2914; `NEEDLE_FAR_FIELD.md`. Open beyond it: the field evaluation for Kc(B) on needles, block-Toeplitz straights. Before that: OPEN, the structural step: a needle-aware far field, entries of the H-matrix by Gauss points along the needles' long axes and clusters by element boxes, which would cut the near pairs from 2900 to about 600 per needle; and block-Toeplitz storage of straight sections.) Long magnets on needle elements: the set-up cost of the near field with the extruded rule (86 s for 5760
      triangles on a stack of 12 tapes; the solve takes 5 s). The colleague's note: reuse along straight sections,
      a needle-aware far field.
- [x] C. (0.53.0: `Iron3D(images=)`; a half, a quarter, an eighth against the whole 1e-12, with sheets 1e-6. A sector in 3D: refused, `SECTOR_SYMMETRY.md` says what it needs.) Mirror symmetry for the 3D iron (it has no images at all). The owner's "work off the list" covers it;
      the formulation follows the 2D iron's and is written down before it is built.
- [x] D. (0.53.1: `scheme="bdf3"`, and the tolerance relative to the run's largest state: TEAM 7's five periods in 293 s and 515 steps, from 912 s and 1535.) Fewer time steps in the volume solver: a third-order option (TEAM 7 in the time domain takes twice the
      steps of RAT-EC's variable-order integrator).
- [~] E. (submitted 16:04: the loss of the sample with bridges every 21 mm at 20 and 50 mT, 42 924 triangles each, 8 cores. NOT submitted: G1 to G7, whose definitions are the cable project's and not in this repository (the owner proposed a cable project the same afternoon); the RAT benchmark needs RAT built on lxplus, not started.) On the cluster, what was set aside as too heavy for the laptop: the bridged SCSC loss runs, the cable
      cases G1 to G7, the RAT multipole benchmark on a GPU against the H-matrix.
- [ ] F. (standing) The results of the six jobs submitted at 15:20 into PERFORMANCE and KNOWN_ISSUES as they
      arrive: GPU far field, Pancake3D ramp and defect at 60 x 8 on 4 cores, the sphere on 4 and 8 cores, TEAM 7
      in the time domain. Then pin the cupy version (14.2.0 was installed) in `requirements-gpu.txt`.

### The night of 2026-11-28 to 29 (B. Auchmann, 17:55: "keep it [the restart clock] for the moment - I think we'll work through another night")

No list was given for the night; this one is the toolkit session's own, in the order it will be worked, from what
the day left open. The cable project has its own session (`rebco_cable`, D24), started at 17:20.

- [x] N1. (closed, not as written: `v0.54.0` itself was never tagged. The first tag is `v0.54.1`; then 0.54.2, 0.54.4, 0.55.0 to 0.55.3, 0.56.0 to 0.56.2. The cable project pins v0.54.4 or later, so nothing waits for a `v0.54.0`.) Tag `v0.54.0` once the pipeline of the last push is green (the cable project pins it).
- [x] N2. (0.54.1: `meander_tape`, `meander_pair`; the research code's nodes and triangles to rounding; an endless pair with a contact runs.) A mesh generator for meander-striated (DTM) tapes in `em3d.cables`: port of `striation/meander_mesh.py`, with
      the research code's mesh as reference. The cable project needs it and must not write it itself.
- [x] N2b. (asked by the owner at 18:00: "you are now profiling the code to find out what could still be accelerated, e.g. by moving to gpu?") The profile of six benchmark cases, `profile_3d/where.py`, the table in PERFORMANCE: the far field is 28 to 73 % of a run; a GPU for it buys 1.4 (wound coil) to 3.5 (2D); on the wound coil the field evaluation and the preconditioner come first.
- [x] N3. (0.55.1: `NearField.beyond` gives the preconditioner the pairs within its reach that are not near by width, with the
      far field's value; default reach 1 length with the needle far field. 24 tapes of 14 m, 10 944 triangles: 2705 -> 574
      GMRES, run 41.8 -> 9.2 s. At 24 192 triangles against the point far field: set-up 701 -> 316 s, 3.7 -> 0.8 GB, run
      248 -> 54 s. The set-up's memory, 0.55.2: 4.4 -> 1.6 GB at 9216 triangles (the recognition of translates held a kilobyte per pair), but still 5.7 GB at 24 192, spread over the integration ranges, the lists and the preconditioner: see KNOWN_ISSUES 0.55.2 before trying again.) The preconditioner for long needles with the needle
      far field (24 tapes of 14 m: 9656 GMRES iterations against 682 with the point far field).
- [x] N4. (a: DONE, 0.57.0, `SheetField(needle_far=q)`: 2021 -> 562 exact pairs per triangle on 12 tapes of 1.5 m, 24 tapes of 14 m with Kc(B) run; KNOWN_ISSUES 0.57.0. b, dKc/dx: NOT built; the T² cable's fallbacks (13 of 40 steps, PERFORMANCE) are the case that would show whether it pays, the needle stacks have none.) The field evaluation for Kc(B) on needles (`field.SheetField` has its own near field by the longest edge).
      Done in 0.54.4: the cable project's slow stack was not the field evaluation's cost per call (47 ms at 13 824
      triangles) but a Newton iteration with Kc inside that stood still at long steps, 780 field evaluations per
      such step; now 2. Open: (a) the near field by the longest edge (1438 exact pairs per triangle on that
      stack at aspect 6; on needles far more): sub-points along a needle as in the inductance's far field;
      (b) dKc/dx in the 3D Jacobian, matrix-free (one field evaluation per Krylov iteration), so that long steps
      converge with Kc inside instead of falling back (2D has the term).
- [~] N5. Cluster results as they arrive: the Pancake3D defect case at 60 x 8 (at t = 61 of 100 s after 13 117 s at 19:10), the GPU far-field test (DONE 19:17: 17.7 times the node's 4 cores on an H100; cupy 14.2.0 pinned; 0.55.0 puts the
      product into the solvers, `compress=dict(device="gpu")`; whole runs submitted: sphere, TEAM 7, SCSC, each with a CPU twin of the same code).
- [~] N6. (standing. Since: N9 in 0.55.3 and its request 9, the T² stations, in 0.56.2 (N10). Its first list, `rebco_cable/docs/TOOLKIT_REQUESTS.md`, is worked off in 0.54.2; the slow stack and the T² Newton counts in 0.54.4, told to the cable session at 19:36, which recorded it: none of its baselines move.) Whatever the cable session reports as missing, slow or wrong in the toolkit.
- [x] N8. (asked by the owner at 19:40: "the STEAM team at CERN says that this physics-informed ML method works well and
      is fast to evaluate for Kc(B). please check it out. might be an alternative to Gaussian Lorentzian") D. Pracht et
      al., ASC 2026, 2MOr2B-07: a closed-form two-component pinning law in (B, T, theta) with an irreversibility
      roll-off (88 parameters), times exp(r) with r a small network (13-64-64-1, |r| <= 0.25), fitted to RRI data
      after a self-field correction of the measured Ic by FE. Read and compared 2026-11-28; the answer given:
      * accuracy on the FFJ tape (theirs, 20-80 K, 0-8 T, against corrected data): median 0.34 %, 95 % of points
        within 0.6 %; their analytic law alone 1.43 % and 4.9 %. OURS on the same database tape (`senatore.ffj`,
        against the raw data it was fitted to, 17 495 points): median 1.28 %, 95 % within 9.7 % (20-50 K: median
        0.9-1.0 %, 95 % within 2.3-5.9 %; the tail is 65-80 K). Ours is at the level of their analytic law.
      * speed is no argument for us: ours takes 115-143 ns per point (numpy, one laptop core); theirs 616 ns as a
        function, 80 ns as a table; and the law is 1 to 4 % of our runs.
      * what it has and we have not: one closed form in T (we interpolate fits per temperature), and the
        SELF-FIELD CORRECTION OF THE DATA (their slide 19: up to x 1.34 at B -> 0 and 20 K, gone above 0.5-1 T).
        Our fits are of the raw Ic(applied field), and our solvers add the sheet currents' field to the applied
        one: at low applied field the self field is in the answer twice. Not quantified for our fits. TO DO
        whatever is decided about the network: correct the RRI points with our own 2D solver and refit.
      * what it has not: an n-value (their next step), data below 20 K or above 8 T (their irreversibility field at
        20 K is 82 T with the network and 65 T without: the data do not fix it), a licence (their next step: "all
        fits open-sourced"; the STEAM material library has none today, DECISIONS D6).
      * to use it: the owner asks STEAM for the parameter files and a licence statement; the toolkit then needs an
        adapter of about a hundred lines (`KcFromFit` takes any fit object). The closed-form law with its 88 numbers
        is on their slide 17 and could be ported from the publication under D6.
      * 2026-11-28, later: self field quantified and the correction proposed (`KC_SELF_FIELD.md`); the whole chain from
        reel data to the magnet, and a statistics toolkit `rebco_ai.conductor` (TapeStar and supplier readers, lift
        factors, ensembles), planned in `IC_CHAIN.md`. Branch `kc-fitting`.
      * BUILT (step 2) and MERGED into master on 2026-11-29 on the owner's word, released as 0.57.0: the corrected
        fits, the Pracht family, the explicit choice in every fitter, the tests. Numbers in `KC_SELF_FIELD.md`
        (Results). The solvers' mismatch warning is in `Model2D` and `Model3D` with the same release. Open: the
        statistics toolkit of `IC_CHAIN.md`.
- [x] N9. (0.55.3. Reproduced: step 6 fails in 0.55.2 as reported. The reading given below was half of it. The causes:
      (1) Kc falls under the state, so that a hundred triangles START the step at up to 27 Kc: the primal iteration needs
      n ln(K / Kc) iterations from there, and no shorter step changes the start; (2) the notch walls' triangles are too
      small to have an inductance and below Kc have no resistance, so the linearised system overloads them by tens to
      thousands of Kc, the cut to 2 Kc of each element left a few percent of every update, and one element was put right
      per iteration; (3) the primal-dual iteration's linear systems were solved to a forcing tolerance that follows a
      residual which jumps there. Changed: such a start goes to the primal-dual iteration, which begins those elements at
      the threshold; an update beyond 10 Kc is taken in full from a system solved to 1e-4. All 188 steps of the probe
      pass without a retry; `tests/unit/test_em3d_newton.py` has the failure in small; KNOWN_ISSUES and PERFORMANCE have
      the counts. The 18 iterations per step of T² in the toolkit's own scheme: a third of the steps fall back for
      want of dKc/dx (N4 b), and the small triangles cost the primal iteration 11 against a stack's 4 to 8: NOT changed.
      Open: the networks' step (`step_net`) still has the cut to 2 Kc and no primal-dual path. Since 0.119.2 the cut in `Model2D` measures the superconductor's share of an update, so a quenched stabilised sheet is no longer held by it (a second reason, reported 2026-12-23); the open point as written stands.) The Newton
      iteration stalls when a few elements have a Kc far below the rest. Case: `rebco_cable` `t2_ladder`, res 0.5 (6912
      triangles), 20 mT, 150 steps, implicit Euler through `Model3D.step`, Kc held per step from an emulated point-source
      self field, which reaches 3.2 T on notch-wall triangles of 1.4e-10 m^2 (Kc 1.4 kA/m against 50 kA/m elsewhere). In
      step 6 the primal Newton, `newton="pd"` and 12 halvings all fail; the research code's primal-dual Newton got
      through the same field. Its probe script was in that session's scratchpad (`probe_t2.py`: may be gone; ask it).
      Its reading, not verified: `_update_size` caps every update at 2 Kc of EACH element and tests convergence
      relative to each element's Kc, so one element at 3 % of the others' Kc holds the whole update. The field is
      wrong physics, but a defect, a quench or a Kc near its floor makes such elements in a real model. Related: T²
      takes 18 Newton iterations per step in the toolkit's scheme (stacks 4 to 8).
- [x] N10. (asked by the cable project at 21:55 for the owner, its request 9; it reached this session at 01:10.) `t2_paths(stations="slope")`,
      0.56.2: the rows of a notch by the edge's slope, a wall one row of `dz_min`, none on a rounded notch; the default stays
      the research code's. Newton per step 14.7 -> 7.8 (default notch) and 12.8 -> 5.2 (rounded) at resolution 0.5; 29.8 ->
      14.9 for the default notch at resolution 1, where the rounded one takes 4.8. The loss on the two meshes differs
      (3.6 % at resolution 0.5, 1.1 % at 1) and is converged on neither at 20 mT: KNOWN_ISSUES 0.56.2.
- [x] N7. (0.56.0, after the owner agreed scope and master rule in D25: `Iron3D(images=sector_images(...))`; the cut faces found
      and tied by the L2 projection on the product of the two meshes (`em3d.iron.cut_face_tie`), the coarser face the
      master; one sector of a ring and of a cylinder against the whole 1e-12, non-matching faces by a patch test and
      second-order convergence, sheets with iron 1e-7. Two details the proposal left open are decided and written down
      for the owner in `SECTOR_SYMMETRY.md`: the source's surface potential on the rim, and which constant of it is
      free. Before that: PROPOSAL written 21:15, `SECTOR_SYMMETRY.md`: the condition, what is new (the product of two meshes of one face), three choices for the owner. No code: the house rule halts here.) If the night is long enough: the sector symmetry of the 3D iron (the tie of two cut SURFACES).

## Noted by the owner, 2026-11-28: periodic and antiperiodic symmetry

"We may need periodic and antiperiodic boundary conditions in 2D (for quadrupole, sextupole, etc. symmetries) and
in 3D (same symmetries, but also a longitudinal periodic symmetry)."

**Status 2026-11-29: built, in all four places** (`SECTOR_SYMMETRY.md` has the table and what each test shows).
Sheets in 2D: `Images.sector(n, antiperiodic, mirror)`, 0.50.0. Sheets in 3D: `sector_images`, joined with mirrors
or a period by `combine_images`, 0.51.0. Iron in 2D: `IronMesh(cut=)`, the cut faces tied weakly, 0.52.0 (D23).
Iron in 3D: mirrors 0.53.0, a sector 0.56.0 (D25), the cut faces found and tied, their meshes need not match.
The longitudinal period for the sheets exists since 0.22.0.
Still missing: a period along the axis for the 3D IRON (iron that spans a period ends at the period's planes;
the tie of 0.56.0 leaves translations alone); sheets, contacts or a volume conductor across a sector's cut;
helical symmetry (excluded in D25).
As first noted (kept for the record): 2D images were mirrors in x and y with a sign; 3D images mirrors and
translations only; the 2D iron had mirrors, the 3D iron no images at all; the iron's part was a formulation
step to be agreed before it was built.

Not on the list: homogenised models ("a project apart"; the user is thinking of a vector Preisach model).

## Field and derivatives at points (D33, 2026-11-29)

- [x] B and all its spatial derivatives to order 8 at arbitrary points, exact, for sheets, volume, iron, coils
      (`em3d.derivatives`), with refusal per order near the sources.
- [x] Accelerated: a multipole tree with exact element moments and an error budget per order (`em3d.fieldtree`).
- [x] A seam for an outside far field of point sources (`far=`), with the reference `point_sum`.
- [x] In 2D, both metrics (D35): Cartesian closed forms (`em2d.derivatives`); axisymmetric bands as sources in space
      (`Sources.add_bands`), with the iron.
- [x] Bands near the axis: one expansion about the axis point, shifted to the point (D39; to degree 200 with
      shared centres since 0.103.0, `_axis_centres`).
- [x] Bands off the axis: the points in clusters of the meridian plane, one expansion per cluster from two seeds
      per degree (D45, `_cluster_centres`).
- [ ] Off the axis where the nearest band is further than the point's radius and the axis series does not reach
      (between an inner and an outer winding): the cluster recurrence loses 1.2 D / r per degree there (D45 item 3).
- [ ] Bands close to their surface: a cylinder reduces to its two end circles (d/dz of its potential is the
      difference of two rings); a cone needs another idea. Until then only the low orders there (D35 item 4).
- [ ] `kernels.ring.seg_field_axi` close to a band: 1e-3 at 0.02 lengths (KNOWN_ISSUES 0.65.0).
- [ ] Bind Project-Rat's MLFMM to `far=` on a GPU. Needs from RAT what it does not expose today: the local
      expansion's coefficients at the targets to degree order + 1 (it gives first derivatives only), for four
      scalar channels. Its owner is the session of `MLFMM_FARFIELD.md`.
- [x] `tol` relative to the derivative itself: a second pass where the contributions cancel (`relative_to="value"`).
- [ ] The bound the second pass works to is on the safe side by about 100 (measured errors 0.01 tol): a
      sharper one would save part of the second pass.
- [ ] Keep the tree between calls for a fixed geometry (moments are linear in the densities: the geometric part
      per element could be stored where memory allows), for field maps at every time step.
- [ ] `Iron3D.field_at` and `field_operator` near the iron's surface: 3 to 7 % off within half an element size
      (7-point rule for the double layer; KNOWN_ISSUES 0.62.0). The exact element expansion at order 0 is the fix;
      for the iron's own session.
- [ ] The Gauss plan of the element expansions is on the safe side by about 100 (tol = 1e-8 gives 1e-12):
      calibrating it would save some 20 to 30 % of the direct sum.
- [ ] Images of the volume conductor's currents (also missing in `field_at`).

## Phase 4 — Cables and homogenisation
- [ ] Cable generator: stack, Roebel, T², DTM, SCSC, oblong SCSC
- [ ] Homogenised models for screening-current loss and field-quality distortion, 2D and 3D,
      validated against the resolved models; SCSC and oblong SCSC are the hard cases

## Requests of 2026-11-30 from a field-model session (a detector solenoid, 2D axisymmetric with iron; toolkit 0.80.0)

- [x] `IronMesh.merge` for a yoke of several pieces (0.92.0).
- [x] (0.97.0: `Model2D(source_only=True)`, `Sheet(..., None, ...)`, `uniform_state`; a thick winding as one object is NOT built.) A documented way to build a prescribed-current source, axisymmetric and Cartesian, with iron and its iron
      state, without a conductor law: sheets or a thick winding with a total current. (Today: any law, e.g.
      `Ohmic(1e-12)`, and `model.Uinc @ currents` for the uniform state; `benchmarks.hts14.uniform_state` is not
      public API.)
- [x] (0.98.0: `pointsum2d.iron_axi_field`, compiled; 0.17 s against 5.6 to 6.6 s on a mock, the same field to 6e-10. No tree: the direct sum in threads is enough at these sizes.) `Model2D.field_at` with iron: the iron's reaction by the tree or far-field expansion that
      `field_derivatives` has, in threads. Measured by that session on 0.80.0: 7 ms per point at 400 points, 16 to
      22 ms per point in batches of 4000, one core; a map of 30 000 points 8 minutes. To be re-measured on 0.83.0
      or later, where the sheets' part is compiled and parallel.
      Re-measured by that session on 0.89.0: 47.9 s for 3478 points, of which the sheets 0.05 s; the iron's
      reaction is 99.9 % (13.7 ms per point, 9 us per point and interface edge), and the iron's set-up 38 s.
      **Tried here and not kept (2026-11-30):** the same sum evaluated directly for chunks of points in threads,
      without the points x edges matrices. Identical values (4e-16) and 2.4 times SLOWER on 18 cores (14.3 s
      against 5.9 s for 3000 points beside 316 edges): the ring kernels' numpy code is dominated by interpreter
      work on small arrays and the threads contend for the lock. What it needs is the kernels compiled
      (`metric.single_field` and `double_field` for points, as `kernels.pointsum2d` did for the sheets) and then
      a far-field rule or a tree.
- [ ] The field at arbitrary points that may lie inside the iron: the FE field of the containing triangle,
      flagged. `FieldMap` has the point location inside; it is not public.
- [x] (0.100.0: 40.8 s -> 3.2 s on a mock.) (a second field-model session, on 0.98.0.) **A faster iron attach for a source-only model**: its
      set-up was 81 s (285 s as a full model, identical results), all of it `Iron.attach`; 92 % of that were the
      iron's reaction matrices on the sheet elements, which a source never uses. Its other times: iron solve 82 s,
      `field_derivatives` 25 s, `field_at` at 170 000 points 24 s. The solve is the next largest and is not touched.
- [x] (0.97.0.) (a second field model's 2D cross-check, toolkit 0.89.0, same day.) **A source-only `Model2D`**: for prescribed currents
      with iron, `Model2D(metric="axi")` still assembles the dense inductance matrix, by numpy on one thread
      (`ring.potential_matrix_axi`): 0.1 s at 300 elements, 1 to 5 s at 1200, 24 s at 2400, over 10 min at 4800;
      a screening solenoid of 11 000 elements never finished its set-up. Wanted: no M (a flag, or M built when
      first needed), so that the set-up costs the iron's operators only; or the compiled ring entries of 0.88.0
      on the dense path too. What exists: `compress=dict(tol=1e-7)` builds M as an H-matrix with compiled entries
      (0.88.0) and never forms the dense one.
      Measured by that session on 0.89.0 with `compress=`: 10 920 sheet elements beside an iron of 19 872
      triangles set up in 285 s (the dense path never finished); at 1880 elements 23.8 s against 24.2 s dense,
      where the set-up is the iron's. Identical results dense and compressed (Bz(0) 3.089301 T). The iron's solve
      93 to 115 s; `field_derivatives` at 141 points to order 8 in 3 to 8.5 s. So the 285 s are the cost of an M
      the query never uses: a source-only model would remove them.
- [ ] (Same session.) A mesh helper for an axisymmetric iron body of TOUCHING rectangles (a barrel joined to end
      caps) with conforming internal edges. `IronMesh.merge` is for pieces that do not touch: an edge shared by two
      merged pieces would be an interface edge of both.

## After the reorganisation (B. Auchmann, 2026-12-30)

Added by the owner while the reorganisation's list was being worked off, "for after the reorganisation":

- [ ] **The winding shapes**: straight cables, cables on a Bezier spline, racetracks with flared ends, cos-theta
      ends, canted cos-theta. With them the ROXIE functionality is complete (owner, 2026-12-29). Started on
      2026-12-30 as paths of `coils.Winding`. The cos-theta end is ROXIE's own since 0.122.56 (`coils.cos_theta`, D81);
      the others still have definitions that are not ROXIE's.
      Owner, 2026-12-30, the further shapes: "a simple hard-way bend (needed for customary rutherford-cable layer
      jumps), simple easy-way bend. twist sections (both sometimes needed in interconnect regions), then there is
      the bezier-spline differential-geometry path. and then we need to look at different types of CCT coils."
      The first three are `coils.Route` (0.122.56, D82). **Open:** the Bezier-spline differential-geometry path
      (`Spline` carries the width without twist; the owner's rule for the cable's surface along a Bezier base line
      is to be stated or pointed to), and the kinds of CCT. ROXIE's helix block (`roxieHELIX.f90`) has, beyond what `CantedCosTheta` has (one
      multipole order, a tilt, a pitch, a straight round cylinder): a sum of four orders with their weights, a
      skew part ("swing") beside the normal one ("tilt"), a roll angle, an elliptic bore, a radius that grows
      along the axis, and a curved axis (a CCT on a torus). Which of these to build is the owner's.
      Owner, 2026-12-30 (D83), with five papers and Project-Rat's code as the definitions: general Bezier base
      curves; cloverleaf ends as a special case; Bezier-based cos-theta ends beside ROXIE's; uni-layer coils, and
      serpentine coils as their special case; CCT of arbitrary order with a geometry that varies along the axis;
      CCT with minimal hard-way bend; CCT for winding with tapes for n > 1. **Built:** the first two (0.122.57, `coils.strip`,
      `coils.joined`) and a first form of the other six (0.122.58, `coils.cct`, `coils.mandrel`). **Open in them:**
      the optimum cable position of the MT-25 design, the uni-layer's transition section (combined-function line
      positions: 0.122.59), a cloverleaf coil of several turns, ROXIE's helix options (curved axis, elliptic bore).
- [ ] **3D dynamic effects in strands and Rutherford cables.** The strand model (`em2d.strands`: interfilament,
      interstrand and persistent currents, every strand seeing all others) is a cross-section model, and Cartesian
      only: it has no axisymmetric form either (asked by the owner the same day; a solenoid of strands is not
      covered).
- [ ] **Persistent-current magnetisation in the presence of flux jumps.**
- [ ] **Ic and margin calculations in REBCO cables.** BUILT in a first form (0.122.65, D90: `tape_margins` in
      the plane and in 3D, four definitions, five margins). Open: the axisymmetric plane, cables with their own
      mesh (Roebel, CORC), sharing through the terminals alone, a far field that follows the currents.
      The entry as noted: Owner, 2027-01-02: "note as todo the Ic and margin
      calculations in rebco cables". What exists is per tape (2D: a tape's critical current and margins in the
      field of the coil; 3D: `coils.WindingField`, margins per point and per tape of a tape, a stack or a cable's
      envelope); a cable of tapes as a whole is not covered (which Ic of a cable is meant, the sharing of the
      current between its tapes, the self field of the cable, D26) and is to be agreed before it is built.

