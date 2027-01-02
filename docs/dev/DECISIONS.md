# Decisions

Each entry: what was decided, by whom, when, and why. Do not delete superseded entries; mark them.

## D1 — Repository (2026-11-24, B. Auchmann)
The refactored code is its own repository, gitlab.cern.ch/auchmann/rebco_ai, checked out at
`~/Documents/rebco_ai/code`, inside the old research repository (github.com/bauchmann/rebco_ai_archived since 2026-12-08: private and archived; the name bauchmann/rebco_ai is to be a mirror of THIS repository), which
ignores `code/`. Development happens on the Mac. lxplus/HTCondor is for production runs and GPU work.
The old code stays where it is, read-only, as the reference.

## D2 — Language architecture (2026-11-24, B. Auchmann)
Python API, drivers and run reports; performance kernels in C++ with CUDA, bound with nanobind
(build: scikit-build-core + CMake), reusing Project-Rat code where it fits (MIT, compatible with our GPL). Until the first
kernel lands the package is pure Python (numba allowed) so CI stays simple.
Consequences: the Mac has no CUDA (Apple GPU), so every kernel needs a CPU path that is tested on every
push. CUDA paths are tested with `-m gpu` on a machine that has one (lxplus GPU nodes / HTCondor).

**Refined 2026-11-25 (B. Auchmann), after `PROFILE_2D.md`:** the 2D core (`em2d`) stays in Python/NumPy.
Its time is 80–90 % dense linear algebra already running in LAPACK/BLAS, and kernel integrals are under 1 %,
so compiled 2D kernels would gain nothing. C++/CUDA is reserved for 3D (`em3d`, volume eddy currents),
where the matrix–vector product dominates. A GPU dense back-end for the largest 2D models remains an
option to be measured, not a plan.

## D3 — Run reports (2026-11-24, B. Auchmann)
Every computation writes one self-contained, offline HTML file: inputs, material laws, Ic fit,
thermal and electrical properties, runtime, memory, code versions and first interactive plots.
Spec: `docs/user/DOCUMENTATION_STANDARD.md`.

## D4 — Reference data in CI (2026-11-24, B. Auchmann)
Private reference data stays on EOS. CI reads it with a Kerberos login from masked CI variables
(`ci/fetch_reference_data.sh`). Account: the CERN service account `rebcoai` (available 2026-11-24).
The reference folder is `~/Documents/rebco_ai_reference/` on the Mac, synced by CERNbox to
EOS (`REF_EOS_PATH`, a CI variable), and shared read-only with `rebcoai`. Public data does not
go there: it ships with the package (D9).

## D5 — Order of work (2026-11-24, B. Auchmann)
After the scaffold: the 2D (sc2d) core first, Cartesian and axisymmetric, with the 5-turn coils and the
14 T block-coil cross-section as reference tests. See `ROADMAP.md`.

## D6 — Licence (2026-11-24, B. Auchmann)
**GPL-3.0-or-later, "Copyright (C) 2026 CERN".** Chosen for compatibility with the STEAM codes, so that
code can move between this repository and FiQuS/CERNGetDP in both directions.
*Superseded the same day:* MIT was chosen first (commit b495d33), to match Project-Rat. MIT code can
still be copied in here, so Rat remains reusable; the cost of GPL is that our code can no longer go
into closed or MIT-only projects.

Licences of the STEAM projects (gitlab.cern.ch/steam, checked 2026-11-24):

| Project | Licence | Consequence here |
|---|---|---|
| fiqus | GPL-3.0 | Compatible: may be copied or adapted, keeping its notices. |
| cerngetdp | GPL-2.0 or later | Compatible, same. |
| steam_sdk, steam_models, steam-material-library | no licence file (all rights reserved by default) | Do not copy until the STEAM team grants it in writing. The material library matters most (cp, k, ρ): the alternative is to reimplement from the published fits it cites. |

Reimplementing a published formulation or material fit from the paper is always fine; copying code is
what the licence governs.

## D7 — Tool, not applications (2026-11-24, B. Auchmann)
This repository is the numerical tool. Applications (a magnet, a design study, a measurement campaign) live in their own
Claude Code sessions, versioned elsewhere if needed, and use this package through its public API and
`docs/user/`. Application-specific geometry, drivers and post-processing are not ported here.
Benchmarks with confirmed results stay here as reference tests.
Consequence: when an application needs a missing feature, the feature is built here, generically, with a
test; the application keeps only its own definitions.

## D9 — Public conductor data in the repository (2026-11-24, B. Auchmann)
The two Robinson Research Institute datasets are public under CC BY 4.0 and go into the repository with
their fits, so the package works without the private data folder:
- Pantoja, Wimbush, Strickland (2023), Faraday Factory Japan YBCO 2G, doi:10.6084/m9.figshare.23536374.v4
- SuperOx YBCO 2G, doi:10.6084/m9.figshare.13708690.v1
Included: each dataset's "All data" table and `Description.txt`, unmodified, plus our fitted coefficient
tables, each with a README giving the citation, DOI and licence (CC BY requires attribution, and that
changes are stated). Not included: the per-condition plots and the IV-curve archives. CC BY data can sit
beside GPL code; the data keeps its own licence, stated in `THIRD_PARTY.md`.
Private data (measurements from magnet tests, data received under no public licence) stays out.

## D10 — Ic of the SuperOx fit between 85 K and Tc (2026-11-25, B. Auchmann)
Ic(B, θ, T) = Ic(B, θ, 85 K) · ((Tc − T)/(Tc − 85))^1.64 with Tc = 88.2 K, zero above. Chosen after looking at
the dataset's self-field points above the fitted range (111 A/cm at 85 K, 9.2 at 87.5 K, measurement floor
from 90 K), which the fit never used: the exponent is set by the first two, and Tc agrees with the n fit's.
A linear approach was considered first and is 2.6× too high at 87.5 K. In field the factor is an assumption.
To be replaced by a refit that includes those points once the fitter is ported.

## D11 — Only models and data we can stand behind (2026-11-25, B. Auchmann)
"I want this new code repository to be a stable source, so we cannot include models or material data that we
cannot stand behind. Other people will use it." A law is shipped only over the range where it rests on
data or a published source; an estimate of the research code is not carried over just because results exist
that used it. 
**SST tape law withdrawn (same day).** The research code's `sc2d/sst.py` was ported as 0.3.0, cut at 55 K in
0.3.1 and removed in 0.3.2 after B. Auchmann: "If that does not constitute a coherent SST dataset, then we
better let it be." What exists publicly: Babouche et al., Supercond. Sci. Technol. 39 085021 (2026),
doi:10.1088/1361-6668/ae940e, CC BY 4.0 (checked), and Senatore's HiTAT 2025 slides, which show a subset.
Why it is not a dataset we can stand behind:
- No numbers are published. The law was read off figures at their pixel limit (~5 %); the first reading was
  8-14 % off at 90 degrees and had to be corrected.
- The angular data start at 10 T (5 K), 7 T (10 K), 5 T (20 K) and 1 T (40-55 K). Everything below, which is
  where screening currents live, was our own construction from five full-width curves, each a different
  sample, with no 55 K curve.
- The paper's two measurements of the same tape disagree: microbridge 15-30 % above full width.
- Nothing above 55 K, no n-values; the slides label the tape YP-509, the paper YP-506, and show a factor 2
  between SST batches at 4.2 K, 19 T.
- A published comment disputes the reproducibility of the paper's SST fit (SSRN 10.2139/ssrn.7389178; found
  in Crossref, not read).
What would change this: the authors' tabulated data (Ic versus B, angle and T, with low-field points), which
could then be fitted with `materials.fitting` like the RRI datasets. The RRI datasets remain the standard:
full numeric tables, Ic and n, 15-85 K, 0-8 T, all angles.
Open (Claude's audit of 2026-11-25, to be decided item by item, see `ROADMAP.md`): the extrapolations that
remain in the shipped laws.

## D12 — Extrapolation rule and the Fleiter law (2026-11-25, B. Auchmann)
Agreed after the D11 audit:
- A law states the range its data cover. Outside it an Ic law refuses by default; a documented continuation
  is opt-in and shows in the run report. Thermal laws do not refuse (a Newton iterate that overshoots would
  kill a valid run): they hold or continue, and the run report flags it.
- RRI fits below their lowest temperature and above 8 T: to be constrained by the FFJ/SuperOx tape of
  Babouche et al. (2026), which has 4.2 K and 19 T data, AFTER an overlap check at 20 and 40 K, 1-8 T shows the
  two tapes have the same shape. "The fit parameters are tuned to the RRI data and their qualitative behaviour
  beyond 8 T and below 15 K is borrowed from the Senatore data."
- In field between 85 K and Tc the RRI fits keep the D10 factor.
- **Fleiter law.** Three forms: the note's own parameters (verified against the note, supplied by B. Auchmann);
  the HTS14 benchmark set, which is a fit to 20 K data only and must say so; and a fitter, so that users can
  fit the law to their own datasets. Reason: "some software will only accept Fleiter, and for cross-checking
  purposes we must allow that a Fleiter fit is used."
- Hastelloy k from Lu et al. (2008); densities kept with a citation.

**D12, built (same day).** The overlap check passed for the dependence on B and T at fixed angle (7-8 % rms,
no bias in T) and failed for level and anisotropy, which are therefore not borrowed
(`overlap_check_babouche/`). B. Auchmann, told that the result would reach about 10-15 %: "Yes, build it."
Built as `fitting.constrain_with_ratios`; shipped as `senatore.superox(T, extended=True)` and
`senatore.ffj(T, extended=True)`; the plain fits stay as they are and stay the default. Two choices made by
Claude while building, both forced by the hidden-data test: (1) below the other tape's lowest field nothing
can be borrowed, and tying those fields to the lowest measured node alone was 16-18 % high, so the dataset's
own continuation in T is used there, shifted to meet the borrowed values; (2) that shift is made independent
of the angle at zero field, since Ic at zero field cannot depend on it. Measured error: 5-7 % rms in T,
6-11 % in B. In B the borrowing is not better on average than the fit's own continuation.

## D13 — The 14 T block-coil benchmark is published (2026-11-26, B. Auchmann)
Asked whether the benchmark's geometry, yoke mesh and B-H curve may go into the public repository: "Yes, add
it". The definition is his (`Benchmark_14T_Block_Coil.rtf`, from a ROXIE design). In the package as
`benchmarks.hts14` with its data (`benchmarks/data/hts14`: the B-H table, which is ROXIE's BHiron2 times the
filling factor 0.985, and two yoke meshes), and as tests in both tiers. This is the benchmark, not a magnet
study (D7 unchanged): no other iron table is shipped, and D11 still holds for iron in general.

## D14 — Reports of 2D computations show the geometry to scale and a field picture (2026-11-26, B. Auchmann)
"In 2D, always add to-scale 2D geometry and maybe a result / result movie with field across coil and yoke (if
applicable). possibly field lines. all that gives immediate visual feedback on what was computed which is
essential for us humans." Prompted by a report in which he could not find the iron: it was in a second,
separate geometry figure. Built in 0.12.2: one geometry figure for conductor and iron; `em2d.fieldmap` (|B|,
field lines, a frame per record with slider and play button; a second map around the conductor when it is
small in the first); a temperature movie in heat reports. On by default (`Model2D.report_options`).

## D15 — No model element without a physical reason: no second contact branch (2026-11-26, B. Auchmann)
"I want to model what I can physically understand. not a fit to measurements I don't understand." Asked about
a second turn-to-turn contact branch per turn, which would let the ladder model fit a measured metal-insulated
discharge with a fast and a slow part. Nobody here can say what the second branch IS physically, so it is not
built: it would be two fit parameters. The ladder keeps one contact per turn, with the known limit (about
10 % on the early part of such a discharge) stated in `KNOWN_ISSUES.md`. The same rule applies to any new
element or correction term: say what it is physically and show it against references before it goes in
(see also the rejected numerical-dissipation heat term, `PROFILE_2D.md`). If a physical cause of the second
time constant is identified (candidates nobody has examined: current paths that are not uniform around the
turn, which a 2D model cannot hold; eddy loops in the co-wound tape; contact resistance that differs between
turns), it is modelled as that cause.

## D16 — 3D: order, benchmarks, speed, and what it is for (2026-11-27, B. Auchmann)
Move on to 3D and do the speed work there. Order as proposed in `ROADMAP.md` (shared pieces, one conductor,
contacts, periodic cables, iron and magnets, thermal, volume eddy currents). Benchmarks to use: FiQuS
(Pancake3D), TEAM, SCSC. "don't forget to strive for fast performance. in 3D this is of the essence."
- **SCSC reference values may be published**: "we took them from a published paper." (The research code's
  notes cite them as read off slides of a talk; the paper has to be named in the test that uses them.)
- **Volume eddy currents: RAT-EC or a port of our own (`volT`)**: to be decided "based on performance and
  compatibility with our BEM-FEM and sheet-current formulations. RAT-EC runs with FMM compression and on GPU."
- **A use case to design towards:** "one day I want to be able to model a tape that, on its connection
  terminal, is soldered to a copper block, and see the behavior of the copper block in case of quench". That
  is a sheet (stream function) joined to a volume conductor (eddy currents and current transfer through a
  contact) with heat in both: the coupled operator of stage 6 plus 3D thermal.
- **BDF2 becomes the default time integration** once the finest-mesh benchmark run has finished cleanly
  (2026-11-27, "After the big run"). **Done in 0.38.0** (confirmed the same day: "then the 3D heat and BDF2
  default"): `Model2D.run`, `run_circuit`, `Model3D.run`. Everything that had a documented number names
  `scheme="euler"`. Left open and put to the user: whether `dt_corner` gets a default with it (KNOWN_ISSUES
  0.38.0: without it the loss after a hold is +14 % at 10 steps in 3D). Answered the same day: D20.

## D17 — After the review of the 3D benchmarks (2026-11-27, B. Auchmann)
Answers to the decisions listed in `REVIEW_2026-11-27.md`, section 6:
- **Volume eddy currents: port our own (`volT`) into the common operator**, RAT-EC as an external cross-check
  ("ok" to that recommendation). Reasons recorded there: one system for sheets, volumes, contacts and time
  integration, which the copper-block quench case needs; accuracy on par; the speed gap is the GPU, which the
  operator needs anyway.
- **TEAM 7 data come from the TEAM problem description**, to which the NGSolve TEAM-problems page links
  (https://ngsolve.github.io/TEAM-problems/TEAM-7/team7.html ->
  https://www.compumag.org/wp/wp-content/uploads/2018/06/problem7.pdf). Done in `benchmarks/team7.py`; the
  research code's table had one row wrong (see there).
- **2D speed at the converged mesh: after the 3D work** ("let's get back to it after the 3D").
- **SCSC:** the paper offered as the source (N. Amemiya et al., IEEE Trans. Appl. Supercond. 33 (2023) 4701507,
  doi:10.1109/TASC.2023.3251305) is about four-layer cables with metal and GFRP cores. It is not where the
  research code's values come from (one layer of three tapes, pitch 9.48 mm, copper bridges): none of those
  numbers is in it. **Their source is the presentation** N. Amemiya, "Development of round cables with small
  magnetization using striated REBCO coated conductors", HiTAT-2, CERN, 23-24 October 2025 (checked against
  the slides the same day: pitch, critical current, bridges, time constants and the 65.44 Hz series are on its
  slides 13 to 23; it cites no publication for them). So the premise of D16 ("from a published paper") does not
  hold, and the earlier rule does: nothing from the presentation is committed. Open: whether to compare
  against it from the private data folder at run time, to ask the author, or to benchmark the published
  four-layer cable instead.
- **SuperPower Jc fit:** "just publish the SuperPower fit parameters together with the FiQuS benchmark, but
  don't make it available otherwise." So its parameter set lives in the Pancake3D benchmark module only, with
  its origin stated (FiQuS material HTSSuperPower, STEAM material library CFUN_HTS_JcFit_SUPERPOWER_v1); it is
  not offered as a conductor law in `materials`.
- **Next stage: volume eddy currents with TEAM 7**, then the others ("ok" to the proposal).
- **Kc(B) in 3D stays as it is by default**: evaluated at the extrapolated state, one solve per step;
  `kappa_iters = 2` where Kc collapses within a step (a quench).

## D18 — Current between a sheet and a volume conductor (2026-11-27, B. Auchmann)
"Yes, as proposed" to the formulation in `REVIEW_2026-11-27.md`, section 5b: the volume's current is
J = curl T + grad psi with an electric potential V on its nodes, the lift of the sheets' K = grad T x n + grad psi;
the contact between a face of the volume and a sheet is the exact mortar form. Chosen over the research code's
electrode (the block as one potential), which shows nothing inside the block. Built in 0.34.0. Decided by me
within that, to be revisited if wrong: current is fed through ideal electrodes (node sets at one potential)
with prescribed currents; a grounded electrode fixes the potential.

## D19 — The two HiTAT presentations (2026-11-27, B. Auchmann)
- **Amemiya's HiTAT-2 presentation is public: reading the data points from it is allowed.** ("The presentation
  of Amemiya is also public, so reading the data points from it should be allowed.") This replaces the open
  point of D17: the SCSC benchmark uses the one-layer cable of that presentation, cited as a presentation, with
  the values that are plotted there marked as readings of a plot.
- **Senatore's HiTAT slides were attached on a misunderstanding** (the SuperPower Jc fit was thought to come
  from them; it comes from FiQuS, D17). Nothing is taken from them, as before.

## D20 — Short steps after a corner by default with BDF2 (2026-11-27, B. Auchmann)
Asked "Should a hold after a corner start with short steps by default (dt_corner = step/20) under BDF2?":
"Yes, step/20". In force since 0.39.0: with `scheme="bdf2"` and `dt_corner` not given, the step after every
breakpoint is a twentieth of the nominal step (`dt_max`; in 2D the ramp's step where `dI_max` set it), growing
back by at least 1.3 per step. Implicit Euler keeps its steps, so that the reference values stand.
`dt_corner=False` switches it off. Not covered by the answer and left as it was: the first step of a run.
The figure given with the question (-0.3 % at 10 steps in 3D) included short steps at the start of the run;
the default as decided gives -2.3 % there (the ramp's own error) against +14 % without (KNOWN_ISSUES 0.39.0).

## D8 — Cluster job flow (2026-11-24, B. Auchmann; design to be agreed)
Replace the ssh bridge on the Mac with an EOS drop box: the Mac (or any session) writes a job directory
into a queue folder on EOS via CERNbox; a scheduled job on lxplus picks it up, submits it to HTCondor,
and results and run reports come back to EOS. No ssh, no 2FA prompt, and the Mac may be off. See
`ROADMAP.md` Phase 1.
**2026-11-28:** a proposal is implemented and tested on one machine (`rebco_ai.cluster`, `docs/dev/CLUSTER.md`);
not deployed, and its open questions (where the box is, the environment on the workers, the scheduler,
cleaning up) are the owner's to answer.
**Answered 2026-11-28 (B. Auchmann), details in `docs/dev/CLUSTER.md`:** the box is `rebco_ai_jobs` on the service
account `rebcoai`, shared read/write with the owner and synced to the laptop; the runner runs under the owner's
personal account (the service account has no lxplus), from its acrontab every 5 minutes; the workers use a venv
with pinned versions ("isn't tight control better?"), built by the runner; a finished job's directory is deleted
after 30 days, results never. Jobs may be submitted under the owner's account without asking, tests and real runs.

## D21 — Kc(B) inside the 3D Newton iteration: tolerance 1e-4 (2026-11-28, B. Auchmann)
Asked which tolerance the default of 0.46.0 should use: "1e-4": the cost of the old scheme, loss within about
1e-6 of a converged Kc, a step's energy balance closing to about 1e-6 rather than to rounding. 1e-5 was the
alternative (15 % more Newton iterations, ten times tighter). `model.kc_newton_tol` where a balance is the check.

## D22 — The T² cable generator is ported into this repository (2026-11-28, B. Auchmann)
Asked whether the T² transposed-tape cable (one cable concept: `striation/t2_mesh.py`) should stay out as an
application under D7 or be ported: "Port it here". An exception to D7 by the owner's decision: the generator
goes into `em3d.cables` with the other cable generators; the studies made with it do not.

## D23 — Sector symmetry of the iron: non-matching cut faces, one symmetry for iron and conductors (2026-11-28, B. Auchmann)
Asked the two questions of `docs/dev/SECTOR_SYMMETRY.md`: "the two faces of the mesh better do not need to have
the same mesh. iron and conductors always shall have the same symmetry." So the potential on the two cut faces of
a sector of iron is tied weakly (a mortar condition, as between the sheets in 3D), not by eliminating matching
nodes; and a model has ONE set of images, which the iron and the sheets share.

## D24 — Cables are a project of their own, `rebco_cable`; this repository is where the tool is developed (2026-11-28, B. Auchmann)
"so we do all work on formulation, performance, etc. in rebco_ai, and all cable-specific modeling in rebco_cable."
The owner created the private project `gitlab.cern.ch/auchmann/rebco_cable` for cable development, n-value
analysis and homogenisation (2D, and faster 3D runs), starting with the cable definitions (T² in two variants,
DTM, and what the research project holds). It uses this package at a named version (git tags `vX.Y.Z` from
0.54.0 on) and the cluster through the job box. This sharpens D7: generators and methods that are general are
here (D22 put the T² generator here); a cable's dimensions, conductor data, studies and homogenised models are
there; what the cable work finds missing or wrong in the tool is changed here, with a test.

## D25. The 3D iron in a sector: scope and master face agreed; magnet yokes stay in their projects (2026-11-28)

The owner, on the proposal in `SECTOR_SYMMETRY.md`: "agreed with 3d iron sector scope and master proposal", and
"the [two magnets'] yokes do not belong in the rebco_ai gitlab. they are project files. unless you want to use
them for a unit test."
- Scope: rotation about z, combined with mirrors (`combine_images`). No helical or screw symmetry.
- The master of the two cut faces is the one with the coarser trace.
- Acceptance on generic bodies (a ring of iron in an n-pole field, a sector against the whole; a sector of
  sheets with its iron against the whole). No magnet's yoke is added as a reference case (D7 stands).

## D26. Critical-current fits: the self-field correction is the user's explicit choice; the Pracht law is offered (2026-11-28)

The owner: "We should probably ask the user of the fitting tools whether they want the self-field correction or
not. and we might correct our existing fits", and "shall we provide the Pracht fit as another option next to
Senatore and Fleiter?" Agreed with the solver session: no silent default, the fit file records its kind, the
corrected fits ship beside the raw ones (which do not change), the correction is made with our own 2D solver,
and the closed-form law of D. Pracht et al. (ASC 2026) is re-implemented from its publication as a fit family
(D6: nothing is copied from the STEAM libraries; the network's weights are not published). The work is a
session of its own on the branch `kc-fitting`, which proposes the method before it fits anything.


## D27. Self-field correction: the method agreed; the user is asked in every session (2026-11-28)

On the proposal of `KC_SELF_FIELD.md`, the owner: "ok, but it should be noted in the .md files that are loaded into
every session that the user shall be asked whether they want to use raw or self-field corrected", and then "now
please execute Step 2". Agreed with that:
- The correction uses the mean of the two faces, as both solvers do. The corrected law is the sheet law of OUR
  solvers, not the film's local Jc.
- Correction factors on the data, iterated with the Senatore law and shared by every fit family
  (`fitting.correct_self_field`, `SelfFieldCorrection`).
- "Corrected = raw above 1 T" is tested only outside the ab peak; in the peak the round trip in the bridge decides.
- `senatore.superox`/`ffj` keep raw as their default and gain `self_field="raw" | "corrected"`. The fitters have
  NO default: they refuse to run without `self_field=`.
- The 88 numbers of Pracht's slide 17 are not shipped: the kernels, the skew and the range map are unpublished.
  The form is fitted by us with stated choices (`materials.pracht`).
- No network correction.
The rule to ask is in `CLAUDE.md` (house rules) and at the head of `docs/user/MATERIALS.md` (until 0.122.28 the materials section of `USAGE.md`).
The owner's synthesis of the wider question (reel data, lift factors, the variation along a reel, and a statistics
toolkit `rebco_ai.conductor`) is the plan in `docs/dev/IC_CHAIN.md`. It is not built.

**Merged 2026-11-29.** The owner, to the coordinating session: "Let's have everything merged and whatever needs to be
done." The branch `kc-fitting` (5 commits on 0.56.2, `materials/` and documents only, no private data) went into
master with a merge commit and was released as 0.57.0, together with the warning in `Model2D` and `Model3D`
(`materials.SelfFieldMismatchWarning`) that the two sessions had agreed on.

## D28. A source field from a table: what is asked of the table, and what is done outside it (2026-11-29)

The owner, through the coordinating session: "one could prescribe an external field. So we're gonna need that
rather often, so why not?", with "I'm going to trust your recommendations" for the night. The choices, taken by
the solver session as recommended, and accepted by the owner on 2026-11-29 (D30):
- **The table may hold B, A or both, on a regular grid.** The equations need A (they are d/dt of a flux); what
  people have is B. From B alone, A is integrated in the Poincare gauge about a stated origin, at the nodes,
  and interpolated. The gradient that B does not fix is named in the documentation as what it is: it matters
  for open conductors and for a 2D conductor whose return is outside the model, and nowhere else.
- **Linear interpolation, no smoothing.** A table is taken as the data it is.
- **No extrapolation and no clamp at the edge:** a point outside the grid is an error that names the bounds
  (D11's rule for material data, applied to fields).
- **Time is a scale per table** (3D: the model's source currents; 2D: the table's own function): a field whose
  shape changes in time is a sum of tables. No 4D tables.
- **A table that fails a divergence check is refused** when A must be integrated from it.
- **In 2D the table's flux density enters Kc(B)**; the field of a plain `aext` function still does not (unchanged).

## D29. The hierarchical factorisation: off-diagonal low rank on a bisection, not the textbook H-LU (2026-11-29)

The owner, through the coordinating session: "H-matrix LU, this has been coming up every now and then, so I guess
we should just get it done so that it doesn't come up anymore", with "I'm going to trust your recommendations"
for the night. Decided by the session that built it, as recommended and open to being overruled. What it is for:
with the near field alone as preconditioner the GMRES count of the compressed solvers grows like sqrt(N).

**Result** (`PERFORMANCE.md`): in 2D the iterations per Newton system stop following the mesh and the 14 T block
coil runs 4 times faster at 15 200 unknowns and 19 times at 45 600; proposed as the 2D default of `compress=`,
not switched. In 3D it lowers the iterations but pays only on a stack that fills a volume; no change proposed.

**Chosen: `linalg.hodlr`.** The unknowns are bisected geometrically down to leaves; the block between the two
halves of every cluster is one low-rank product, to a tolerance (`pc_tol`, the one knob); the leaves' blocks are
dense. This is an H-matrix with the WEAK admissibility condition (HODLR). Its inverse is the Woodbury recursion,
which written out is a sum of low-rank terms that all act on the same right-hand side. Option
`compress=dict(pc="hlu")` in `Model2D` and `Model3D`; the default preconditioner is unchanged.

**Why, in one measurement.** The rank of the block between two halves is the number of unknowns next to the
cut (at 1e-2; 1.6 times that at 1e-3). On the 14 T block coil's scaled inductance matrix: 85 at 4560 unknowns
and 137 at 9120 for the largest block at 1e-3, sqrt(N). On a stack of tapes in 3D that is as thick as it is
wide: 254, 586, 1034 at 1415, 4331 and 8527 unknowns, N^(2/3)-(3/4). Conductors are long and thin (a
cross-section in 2D, a winding or a cable in 3D): a cut across them meets few unknowns.

**Rejected:**
- *The H-LU on the existing cluster tree with strong admissibility* (blocks low rank only when far apart; block
  recursion with truncated additions and H-matrix products). Its ranks stay at 10 to 20 whatever the geometry
  and its cost is O(N log^2 N), so it is the right tool for a conductor that fills a volume compactly at 1e5
  unknowns and more. But its arithmetic is of the order of C^2 N log N / leaf truncated operations on small
  blocks (C, the blocks per cluster and level, is 15 to 30 here): tens of millions at 5e4 unknowns. In Python
  that is minutes per factorisation unless the whole recursion is compiled, and it would not have been
  finished, tested and measured in a night. The chosen format does the same work in a few thousand large
  matrix products. If a volume-filling case of that size comes, this is what to build, and `linalg.hodlr`
  stays as the tool for everything long and thin.
- *A coarse space or deflation on top of the near-field LU.* Measured before (KNOWN_ISSUES 0.50.0): N / 45
  outlying eigenvalues, about one or two per leaf cluster. A space of that size is a second solver.
- *Widening the near field* (0.48.0): halves the iterations, does not pay in time.
- *Sampling the blocks through products with the existing H-matrices* (randomised, "peeling"): 5 times the
  largest rank in products per model; the entries are cheaper and exact.
- *A Schur-complement LU in the same format* (updating the lower levels' blocks with truncation): its
  recompressions cost L N r^2 where the Woodbury form costs about 3 N r^2 and never modifies a block.

**What goes with the choice:**
- *2D is factorised on the elements, not on the unknowns.* Dx is square and invertible, so
  M / dt + Dx^T diag(hd) Dx = Dx^T (mu0 P / dt + diag(hd)) Dx: a kernel matrix plus a DIAGONAL. Nothing sparse
  crosses a cut, the compression is of P alone and is done once per model, and a factorisation for a new dt and
  hd takes 0.04 to 0.3 s (15 200 to 91 200 unknowns). The group rows and a circuit border are a dense Schur complement around it.
- *3D is factorised on the unknowns* (Dx is not square there), from entries of M evaluated through the
  operator's own kernel and near correction (`em3d.compressed.entry_blocks`). The resistive Jacobian and the
  contacts enter exactly; what of them crosses a cut is added to the block as (columns) x (unit vectors).
- *The unknowns of one mesh node are never separated.* With contacts the matrix is a saddle point between the
  current potential psi and the voltage V, and a diagonal block with one and not the other is nearly singular
  beside its coupling: the recursion then kept 1e-2 of an accuracy of 1e-9 (measured on the no-insulation
  double pancake; with the nodes kept together 9e-9).
- *The matrix is scaled to a unit diagonal before it is compressed and again before it is factorised.* A
  tolerance relative to a block's norm otherwise resolves only the largest kind of unknown in it.
- *When it is redone.* The iteration count of a new factorisation is the baseline, as for the sparse LU. It is
  retired once the iterations beyond that have cost as much as a new factorisation, in counted work (a dense
  product's multiply-add taken as 1/10 of an indexed one's, `hodlr.BLAS3`), and when dt changes by 30 %. In 2D
  a factorisation costs about one iteration, so once a single system with a kept one has cost that much, every
  system of the run gets a new one.
- *Left out of it, as before:* the Kc(B) term of the Jacobian and the iron's low-rank term. They are what the
  remaining iterations are.

**Not done:** volume conductors (`Model3D(volume=)` refuses `pc="hlu"`; `VolumeModel` has no option); single
precision for the factors (half the memory); threads in the compression. The numbers: `PERFORMANCE.md`,
"The hierarchical factorisation"; limits: KNOWN_ISSUES.

## D30. The choices taken overnight as recommended are accepted (2026-11-29)

The owner, in the solver session on the morning of 2026-11-29: "decided in the parent session to follow your
recommendations". Recorded as accepting what that session had built as its own recommendation and had listed as
open to being overruled:
- **The 3D iron in a sector (D25, `SECTOR_SYMMETRY.md`, "as built"):** the source's surface potential is carried
  from rim to rim by linear interpolation; the free constant is found by walking the surface with the ties' signs.
- **A source field from a table (D28):** all six choices as listed there.

**Three further points, on which the solver session then wrote its recommendation and the owner answered "yes to
all three" the same morning:**
- **Hastelloy's thermal conductivity above 200 K** (KNOWN_ISSUES 0.57.0): the value stays held at 200 K
  (conservative for hot spots; no second source has been checked) and a warning is given when a run goes above
  it. Done in 0.59.1 by the fitting session (`materials.MaterialRangeWarning`).
- **`pc="hlu"` as the 2D default of `compress=`:** yes, from about 10 000 unknowns, with the HTS14 reference
  tests passing. Done: D31.
- **A GPU far field by linking Project-Rat:** nothing is built yet; first a written proposal for the owner to
  agree. As the solver session worded it, the proposal was to be about "the near-field blocks the preconditioner
  needs". **That premise was wrong** (taken over from the benchmark's 0.58.1 recommendation without reading the
  operators): the near field and every preconditioner are built from the geometry and never read the H-matrix,
  so the MLFMM replaces the far product alone. The proposal, `MLFMM_FARFIELD.md` (a draft; its section 1 is the
  correction, its section 7 the five points that do need the owner's decision), is about the point-kernel
  contract, the accuracy against RAT's single-precision floor, and the build.

## D31. `pc="hlu"` is the 2D default of `compress=` from 10 000 unknowns; 3D stays as it is (2026-11-29, B. Auchmann)

Asked after the measurements of D29: "Make pc="hlu" the 2D default of compress=?" The owner: "Yes, 2D default".
- `Model2D(compress=...)` without `pc=` takes the hierarchical factorisation from `em2d.model.PC_HLU_FROM` =
  10 000 unknowns and the near-field LU below. The threshold is where it was measured to win (slower at 4560:
  the one-off compression; 1.8 times faster at 15 200 over three steps, 4 over ten; 19 at 45 600) and where
  `compress=` itself begins to pay against dense. A `pc=` that is given is kept at any size.
- One geometry stands behind it (the 14 T block coil). The results do not depend on the choice, only the cost.
- `Model3D`: no default change. There it pays on a stack that fills a volume and costs a factor of two on a
  wound coil with contacts (PERFORMANCE.md), and nothing in the model says which of the two a mesh is.

## D32. The 3D iron's boundary elements compressed, and its solve iterative: the formulation agreed (2026-11-29)

The owner: "I am sure large BEMFEM cases need iterative solve. We should do that today", and on the formulation
(`docs/dev/IRON_BEM_COMPRESSED.md`) "yes build it". Agreed: the single and double layer as H-matrices with the
images in the kernel; GMRES on all psi unknowns and q together (q kept as an unknown, because a compressed S gives
no exact S^-1), right-preconditioned block-triangularly by a HODLR of the single layer and the sparse LU of the
FEM tangent plus a Robin term calibrated on each body's constant; forcing term min(0.1, res_k) in Newton's scaled
norm, the true residual judged, a miss counted and never silent; `bem="dense"` stays the default until the
reference tests agree. The owner asked whether an MLFMM will beat the H-matrix at some size: for the products
yes (they go behind an interface for that), but the preconditioner it cannot replace is the real limit
(section 9 of that file).

## D33. The field's derivatives to order 8 at points: local expansions, elements by their edges, refusal per order (2026-11-29)

The owner: "field evaluations from sheet currents, volume eddy-currents, and BEM boundaries. not only should they
all be accelerated with H-matrix and/or MLFMM, but it would be interested to evaluate also their exact derivatives,
since their kernels are all C^infty, that is much more accurate than a numerical derivative. I'd need up to 8th
order or so in all three spatial direction"; the points "are probably all in free space [...] but point grids will
be selected independently, and points could land on the coil by 'accident'. we may need many thousand evaluation
points at times." He trusts recommendations where a formulation choice is needed; these are the choices, taken
without a check-in, with what was rejected. Code: `em3d.derivatives`, `kernels.solid`, `kernels.local3d`.

1. **One form for every source: B = mu0 / 4 pi (curl a + grad s)**, a and s sums of 1/r potentials of triangles,
   tetrahedra and segments with constant densities. Sheets and the volume are that already. The iron is brought
   to it: the gradient of a double layer with a continuous, piecewise linear density is the field of the sheet
   current grad phi x n, so the iron's reaction is a sheet current and a charge per boundary triangle.
   *Rejected:* differentiating the double layer with its linear density directly (products of linear functions with
   the potentials, which are not harmonic term by term; a second kernel to carry through everything).
   Checked: equal to `Iron3D.field_at` to 2e-9 far away, with mirror images.
2. **Local expansion in solid harmonics at every point**, to degree order + 1 of the four potentials; B and its
   derivatives follow by exact operations on the coefficients (the degree-n coefficients are the n-th derivative
   tensor: 2 n + 1 numbers, Laplace's equation built in). Both forms are given: coefficients and Cartesian tensors.
   *Rejected:* Cartesian recurrences for the derivatives of 1/r (286 terms to order 10 against 121, per source and
   per channel, and no connection to a multipole method); numerical differentiation (the owner's point).
3. **An element is taken down to line integrals along its edges, exactly** (grad U = -sum n_f u_f,
   grad u = -sum nu_e w_e - n Omega, grad Omega = sum t_e x grad w_e), with u, Omega and U at the point in closed
   form; the line integrals by Gauss-Legendre, the number of points and the halving of an edge set by the Bernstein
   ellipse of the kernel's singularity. One error control at any distance; measured to round-off from 0.001 to 10
   element sizes, per degree, against brute force and against the tolerance (`test_kernels_solid.py`).
   *Rejected:* (a) quadrature points on the element everywhere: at degree 10 a 7-point rule needs 26 to 60 sizes
   for 1e-8 to 1e-10 (measured constant 4e-4 C(n + 6, 6) eta^-6), and subdividing a near triangle until it does
   takes some 1e4 points per pair; (b) closed forms for every derivative of the triangle's potential: they exist,
   but to order 10 with every special position it is weeks of work for no gain in accuracy over (3).
   Beyond eta sizes, eta from the tolerance and the order, the point rule (degree 5; tetrahedra also degree 7) is
   used: there the edges cancel to size / distance and lose digits (1e-8 at 1e4 sizes for degree 0).
4. **Refusal is per order, and its default is about the DISCRETE source, not about our arithmetic.** The
   evaluation itself is exact down to 1e-9 of an element size. But a current that is constant per triangle jumps at
   every mesh edge, and its n-th derivative near an edge is that of a line source. Measured on a sphere against the
   dipole (720 to 11 520 triangles): at k element sizes order k is within about 1 % of the smooth source's (0.1 to
   0.5 % for k = 1, 0.6 to 3.5 % for k = 8), at half that 2 to 40 %, at one size order 8 is wrong by factors of
   1e2 to 1e6. And at a fixed number of sizes it gets WORSE as the mesh is refined, because the true derivative
   stays and the artefact grows like 1 / d^k. Default: order k is given from k sizes (the longest edge) of every
   triangle and tetrahedron, NaN closer, with a mask, the distances and a warning; `guard=` changes it, 0 gives the
   discrete source's own derivatives everywhere off the elements. Segments have no guard (a straight filament is
   not a discretisation); a point on one is refused.
   *Rejected:* refusing by numerical accuracy alone (it would return, silently, numbers that are right for the
   mesh and wrong for the magnet by orders of magnitude).
5. **`tol` is relative to the derivative itself, order by order and point by point** (`relative_to="value"`,
   the default). What a summation can control is the error relative to the sum of the contributions in absolute
   value. That is not what the user means by a tolerance, and for high orders it is far from it: on a sphere of
   100 820 triangles, at the points the default guard gives, the contributions to the 7th derivative are up to
   3e6 times the derivative (median 60), and at 1e-6 "relative to the sum" the direct evaluation was 4e-5 off and
   the tree 1e-5. So a first pass (at 1e-5 or tol, whichever is larger) measures the cancellation per point and
   order, and the points that need it are evaluated again with the working tolerance tol / (4 x cancellation), not
   below 1e-13. The result carries the bound reached (`error_bound`), counts the orders that could not be reached
   (an order that vanishes by symmetry has no relative accuracy), and `relative_to="sum"` gives the one-pass
   statement for those who want it. Cost: 2 evaluations per point, the second at the tighter tolerance.
   *Rejected:* leaving the statement relative to the sum, with the cancellation reported for the user to act on
   (first built that way; every user would have had to do the second pass by hand, or would not have known to).
6. **Acceleration: a multipole tree over the elements, one target at a time** (`em3d.fieldtree`,
   `method="tree"`). Cells carry the EXACT moments of their elements to degree p (a rule of that degree on each
   element, exact shifts upwards), so that using a cell has one error, the truncation, bounded per derivative
   order j by C(n + j, j) (a / d)^n: the binomial is "each derivative order costs about one order of expansion".
   The degree used is chosen per cell, point and order from that bound. A cell's allowed error is tol times the
   larger of its own contribution and its share (by |density|) of the sum of all contributions in absolute value,
   which a first pass down the tree bounds from below: the total stays below 2 tol times that sum (the working
   tolerance of item 5), and cells much further away than the nearest elements are not evaluated for the high orders at all
   (their contribution falls like d^-(j+1)). A leaf too near for its degree hands its elements to the exact
   expansions of item 3.
   *Rejected:* (a) an H-matrix (one matrix per derivative component and per set of points; the owner's brief);
   (b) moments from quadrature points of the elements: the cell is then only good from where the point rule is,
   26 to 60 element sizes at order 8 (item 3), and everything nearer would be element by element;
   (c) a tree of the targets with local expansions shifted to the points (an FMM): the points are few against the
   sources and arbitrary, the translation costs p^4 at the degree the derivatives need, and a local expansion
   shifted to a point loses the orders again; (d) one tolerance relative to each cell's own contribution: correct,
   and 1.6 times the work at order 8 and tol = 1e-6 (measured on 100 820 triangles: 135 cells per point against
   119, at higher degree), on cells that contribute nothing visible.
7. **The seam for Project-Rat's MLFMM is `far=`**, not the tree: a callable that returns the local expansions at
   the targets of POINT sources (7 per triangle, 27 per tetrahedron, 4 per segment: `point_sources`); the elements
   near each point are then corrected by exact minus the same rule, as every other operator of the package is
   built (`MLFMM_FARFIELD.md`, the contract "exactly the point kernel the correction was made against"). What RAT
   has to deliver for it: the local expansion's coefficients at the targets to degree order + 1, of four scalar
   channels (it exposes first derivatives only today, and no local expansions). `point_sum` is the reference
   implementation and the test. RAT is not bound here.

## D34. Project-Rat's MLFMM as a far field: the six points of `MLFMM_FARFIELD.md` section 7 agreed (2026-11-29, B. Auchmann)

The owner: "yes to all six points in section 7". Agreed, as written there:
1. the contract: images as weighted source copies, coordinates scaled past RAT's 1 um mask, a zero distance to
   another image refused, needle sub-points as a diagonal correction;
2. accuracy: e_max about 1e-4 is enough for the sheet solver (fp32, num_exp 5 to 6), the Krylov forcing floor
   tied to fp32 rounding;
3. `compress=dict(far="mlfmm")` on the GPU above about 3e4 points, chosen by `far="auto"`; the H-matrix stays
   the CPU path and the default; sheets first, the volume and mixed operators later with the same contract;
4. an optional extension package linking RAT (MIT, linked, not copied), built from `rat_build.sh`'s archive on
   lxplus, a CPU-only RAT build in CI for the contract tests, listed in `THIRD_PARTY.md`; it replaces the
   prototype's pipe to a RAT process;
5. `pc="hlu"` unchanged, its memory at 1e5 to 1e6 to be measured before it is offered with an MLFMM far field;
6. the field for Kc(B) by RAT on its own threshold (section 6b), the iron's boundary-element products behind
   the same switch (section 6a); field derivatives are another session's work (D33).

The prototype on `claude/mlfmm-nearfield-draft` may be merged as an option; it is not the default.

## D35. The field's derivatives in 2D: closed forms in the Cartesian metric, bands as sources in space in the axisymmetric one (2026-11-29)

The owner, after D33: "let's do the derivatives in 2D first, both, axi-symmetric and cartesian symmetry please",
for a first application, a field map with derivatives of the detector solenoid and the screening solenoid of the
a detector solenoid's field model. The choices, taken as recommended, with what was rejected. Code: `em2d.derivatives`,
`em3d.derivatives.Sources.add_bands`, `kernels.local3d._band`.

1. **Cartesian: no quadrature at all.** B_y + i B_x is an analytic function of z = x + i y, and that of a
   straight segment with a constant density is (c / 2 pi tau) ln((z - a) / (z - b)). Its Taylor coefficients about
   a point are every derivative of the field there (d/dy = i d/dz) and the multipoles about that point, two
   numbers per order, in closed form at any distance: no tolerance, round-off only. The iron's reaction is the
   same form: an edge of its boundary is a segment with the complex density q + i sigma A' and two point terms at
   its ends. The result is its own small class (`FieldDerivatives2D`), not the 3D one: a 2D field has no use for
   solid harmonics. *Rejected:* the 3D machinery on an extruded cross-section (an endless prism is not a
   source of the 3D evaluation, and the closed form is exact and a thousand times cheaper).
2. **Axisymmetric: a conical band about ANY axis in space is an element of the 3D sources**, and the result is
   the 3D one. A solenoid can then be tilted, off-centre, and summed with 3D sheets, coils and iron in one call,
   which is what the application needs (solenoids at an angle to the beam); `Model2D.field_derivatives` at (z, r)
   is that result at (r, 0, z). *Rejected:* derivatives in (z, r) of the ring kernels (elliptic integrals,
   differentiated by recurrences or on power series): the coordinates are singular on the axis, where the
   application's points are; the result would be a third form; and it could not be turned or summed.
3. **How a band is integrated.** Along its generator, a straight segment for every azimuth, by the segment
   rule of D33 with a linear weight. Round the axis by the trapezoid rule, which converges like exp(-M beta) in
   the strip of analyticity, cosh beta = 1 + d^2 / (2 r rho); the number of points follows the tolerance AND the
   degree, because the kernel of degree P has a singularity of order P + 1/2 on the strip's edge (measured: at
   M beta = 33 degree 0 is at round-off and degree 9 at 4e-3). Above 160 points, Gauss panels halved towards the
   point. The iron's double layer is, edge by edge, a charge on the band and on the circles through its ends
   (found by fitting against the iron's own kernel: the coefficients are +-1 exactly).
4. **Just above a band the high orders cannot be had, and the evaluation says so.** The terms of degree j of a
   surface integral are of the size d^-j there and their sum of the size L^-j (it comes from the rims), so they
   cancel by (L / d)^j: 4e13 at 0.02 band lengths for degree 9. No surface quadrature in double precision gives
   that. The flat triangle escapes by its edges (D33 item 3); a cone has no such reduction (a cylinder has: to
   its two end circles; not built). From one band length away every order is reached; inside the default guard
   (order k from k lengths) nothing is affected; with the guard off, such orders are counted as not reached,
   with a bound. The field itself is exact at any distance. *First built without this:* the cancellation was
   taken from the sum, which had already cancelled, and wrong high orders came back as "reached".
5. **The refusal is the same rule, on better grounds here.** On a uniform mesh the mesh's artefact falls off
   exponentially with the distance in element lengths (a lattice of line sources): order k at k lengths is within
   3e-3 in the Cartesian metric and 2e-4 in the axisymmetric one, order 8 at 8 lengths at 5e-9 to 2e-6; at 2
   lengths order 8 is wrong by factors of 330 to 2e10. Default as in 3D: order k from k element lengths.

## D36. The SuperOx fit outside its range: permitted, with a warning (2026-11-29, B. Auchmann)

Asked what a run above 8 T or below 15 K may do with the SuperOx fit (data: 15 to 85 K, 0 to 8 T; a 14 T magnet
at 4.5 K or 20 K is outside), the owner, in the coordinating session: "give a warning, but permit the
extrapolation to be used."
- The extrapolation is the fit's own continuation, unchanged (`SenatoreFit(extrapolate=True)`: a power law in B
  above `Bmax`, the log-rate of the two lowest nodes below the lowest temperature). No number of any fit changes.
- It is never silent: a `MaterialRangeWarning` naming the fit (its DOI and kind), its range and the value asked
  for; for the temperature when the fit is made, for the field at the first evaluation above `Bmax`, once per
  fit object. The run report has it among the warnings raised during the run, and `params()` carries
  `extrapolated_in_T`, `extrapolated_in_B` and `B_max_requested`.
- **Not changed, and so recorded as this session's reading of the decision:** without `extrapolate=True` the fit
  still raises outside its data. "Permit" is taken as "a run may ask for it", not as "it happens by default": a
  default that extrapolates would let a run leave the data without anyone having asked.
- It applies to every `SenatoreFit` (SuperOx and FFJ, raw, corrected and extended). `PrachtFit` has the same
  flag and no warning yet.

## D37. The far field's tolerance of the 3D sheet solver: 1e-5 by default, 1e-7 an option (2026-11-29, B. Auchmann)

The owner, in the coordinating session, on the proposal of `PERFORMANCE.md` ("The far field's tolerance for
sheets"): "go ahead", on condition that the reference tests pass.
- `em3d.compressed.CompressedInductance` and `em3d.mixed.MixedCompressed` take `tol=1e-5` where they took 1e-7;
  so does `Model3D(compress={})`. `compress=dict(tol=1e-7)` gives the old operator. 2D is not touched
  (`Model2D(compress=)` keeps 1e-7), nor the volume model (1e-5 already).
- The grounds are the sweep of that section: on the SCSC cable, Pancake3D and a stack with Kc(B), 1e-5 agrees
  with 1e-7 to 2e-6 or better; 1e-4 moves the stack's loss by 1.6e-4, 1e-3 by 1 %.
- **What the condition was worth, said plainly:** the reference tests passed, but none of them runs the 3D
  compressed solver (`tests/reference` holds the 2D HTS14 and stack cases and the Ic fits). What does exercise
  the new default is the unit suite (13 files of 3D tests with `compress=`), which passed unchanged, and the
  three measurements above, which are batch runs recorded in `PERFORMANCE.md`, not tests. A 3D reference case
  is what is missing (ROADMAP).

## D38. A striated tape as an anisotropic sheet with a filament cell: the formulation agreed (2026-11-29, B. Auchmann)

On the six points of `ANISOTROPIC_SHEET.md` section 9, the owner: "Yes, all six". Agreed: the split of the stream
function into a macro part and a cell part, the macro field seeing the macro part plus the cells' mean moment;
two kinds of cell (inner and edge); the crossing current inside the cell's law; the cell's own field in Kc; the
limits of section 6 as the scope of a first version, bridges left out; the verification cases A to D with their
thresholds, B deciding whether the work goes on.
- B passed (0.70.0, section 10 of the note), so the work goes on.
- **Departure from what was agreed, confirmed by the owner on 2026-11-30 ("Yes, keep it"):** the edge cell is not the kernel of a half-infinite row,
  which has no energy (it is not symmetric), but the row's interaction counted on one side: half the periodic and
  half the isolated kernel. Measured, it is better than periodic cells everywhere (2.1 % against 4.8 % in loss on
  the decoupled finite tape).
- The cell's own field in Kc is agreed and not built: the first build has a constant Kc. (Built in 0.74.0.)
- **The same agreement reached the coordinating session ("agreed"), with one amendment of that session's, which
  it reads as included:** design S has exactly five filaments per tape, the note's own lower limit for a
  continuum across the tape. So by default the macro mesh lines sit on the groove centres, one row of elements
  per filament: Tm at a groove node is then the groove's value and the filaments' net currents are the
  differences of the unknowns. Coarsening across several filaments per element stays an option for tapes of many
  filaments, and case B measures both.
  - As built: the tests of case B have one column per filament, and `striated.cells_across` is the option
    (0.77.0). Both measured (`ANISOTROPIC_SHEET.md` sections 10 and 14): on ten filaments, three to ten columns
    give the same loss where the filaments are decoupled; where the grooves conduct well five columns are 4 %
    low and three 14 %.
  - Not built as a default: nothing in the tool makes the mesh. One column per filament is a choice of the
    caller's mesh (`helical_tapes(nfil=1, wf=tape_width, cf=number_of_filaments)` puts the lines at equal
    spacing, which is the groove centres to half a groove's width, 5 to 9 um).



## D39. Bands near their axis: one expansion about the axis point, shifted to the point (2026-11-29, B. Auchmann: "Yes, build it")

After D35 a field map near the axis of a solenoid cost one azimuthal quadrature per band and point (40
core-microseconds at order 8), and the owner's first application is such a map. Built (`em3d.derivatives._bands_axis`):
1. **An axisymmetric harmonic function is its values on the axis continued.** Per point and per axis: the Taylor
   series on the axis of d s / d z of all its bands, where a ring is a closed form with a three-term (Gegenbauer)
   recurrence for its coefficients and a band a Gauss rule of rings; then s(c + h) = sum_n (G_(n-1) / n) |h|^n
   P_n(h^ . e3) is turned into solid harmonics of the fixed frame by the addition theorem (the axis may point
   anywhere), and shifted exactly from the axis point to the point. The currents need no vector potential here:
   everything is in the scalar channel.
2. **Its error is the truncation of the shift, bounded as in the tree** (sum_(j > p) C(k + j, k) (rho / D)^j, D
   the distance of the axis point from the nearest ring); it is used where the tolerance is met within degree 64:
   to about 0.35 to 0.4 of the way from the axis to the nearest winding at order 8, 0.6 at order 0; beyond, the bands of that axis are taken
   one by one as before. Nothing is tuned by the user (`axis_expansion=False` is the reference).
3. *Rejected:* tabulating the series along the axis and interpolating (an interpolation error to control, for a
   cost that is already 0.4 ms per point for 2000 bands); a multipole tree for bands (a band is as large as the
   winding: nothing to cluster).
Measured: 2e-11 against every band by itself at tol = 1e-8 with a tilted axis and the iron's charges; 2000 bands
and 1000 points within 3 cm of the axis in 0.12 / 0.30 / 0.44 s at order 0 / 4 / 8 against 2.2 / 8.4 / 32.7 s.

## D40. Runtime audit: float32 far-field factors by default, and a threaded sparse factoriser as a dependency (2026-11-30, B. Auchmann)

An outside runtime audit (2026-11-30; report in the side-session notes, `audit_runtime_2026-11-30/AUDIT_RUNTIME.md`)
found the CPU H-matrix product at 3-12 % of the memory bandwidth and the serial SuperLU of the near-field
preconditioner up to 47 % of a run that more threads do not shorten. The owner, asked for the two choices that
were held back as options: "ok for float32" and, for CHOLMOD, "whatever helps with speed and memory usage I support".

1. **The low-rank far-field factors are stored in float32 by default**, accumulated in float64. Condition, set when
   it was agreed: the measured error of a product must sit well inside the far field's tolerance (1e-5 for sheets,
   D37); if it does not on some operator, that operator keeps float64 and the owner is told. float64 stays an option.
2. **A threaded supernodal sparse factoriser may be added as a dependency** (CHOLMOD through scikit-sparse, or
   another; licences as in D6), where it is measured to be faster or smaller than SuperLU, with SuperLU kept as
   the fallback when it is not installed. Dense LAPACK where the near matrix is dense enough comes first; it needs
   no dependency.

## D41. The refusal near a source is a property of each source: a whole conductor is not guarded (2026-11-30)

Asked by a 2D field-model session (through the solver session): the 12 mm tape bands of a screening
winding are whole turns with a uniform prescribed current, one band each, so their edges are physical, not a mesh
artefact; yet the default guard (order k from k element sizes, D33 item 4) returned orders 7 and 8 as NaN within
8 x 12 mm of the winding, and the only lever was the global `guard=`.
The guard exists because a density that is constant per ELEMENT of a mesh jumps at the mesh's nodes, which the
smooth density it stands for does not. A band, triangle or tetrahedron that IS the conductor has no such
artefact: its field and its derivatives are those of the real source at any distance off it.
- Every element carries a flag: `Sources.add_bands`, `add_triangles`, `add_tets` take `guard=` (one flag or one
  per element; default True). An unguarded element does not count for the distance in element sizes (`near`);
  a point ON it is still refused in every order (its derivatives do not exist there), and its distance is still in
  `dmin`. Segments were never guarded.
- `Model2D`, both metrics: a sheet of ONE element is a whole conductor and is not guarded; a sheet meshed into
  several elements is. (A sheet's two end nodes are physical edges too, but its interior nodes are not, and the
  guard is per element; a finer rule was not needed.)
- Unchanged: just above a band's surface the high orders cannot be had in double precision (D35 item 4); they
  are still counted in `tolerance_not_reached` with their bound. The guard is about the model, that report about
  the arithmetic.
*Rejected:* a guard per source object passed to `field_derivatives` (the sources are already merged into one
`Sources` by then, and the flag belongs to the element that is or is not a piece of a mesh).

## D42. Six far points per triangle are the default of the 3D sheets (2026-12-01, B. Auchmann)
Asked "Make six far points the default for 3D sheets?" (the open point of KNOWN_ISSUES 0.73.0: "a change of every
3D result needs the owner's word"): "Yes, default".
- **Since 0.101.0** a triangle beyond the exact pair integrals is six quadrature points (`tri3d.FAR_RULES[6]`,
  degree 4) and the exact part ends at two longest edges: `Model3D(far_points=6)` with `near_factor=2.0`, in the
  dense inductance, the compressed inductance and the field for Kc(B). Until then: one point at the centroid,
  exact within four edges.
- **Why.** The one-point operator is 2.4e-4 to 4.4e-4 from the inductance with every pair integrated, whatever
  the compression tolerance; six points at two edges are 4e-7 to 7e-7, with a third of the near pairs. On a
  strip in a field ramp the loss was 8.3e-4 high and is now 4e-8 from the all-pairs result.
- **`Model3D(far_points=1)` is the old operator** (it sets `near_factor` back to 4): the switch for reproducing a
  number computed up to 0.100.1, and what the comparisons with the research code use. `near_factor=`,
  `compress=dict(far_points=)` and `field=dict(far_points=, near_factor=)` still override each part.
- **Not changed:** models with a volume conductor (`volume=`: the mixed operators have one point), `VolumeModel`,
  the 3D iron, everything in 2D. `em3d.operators.laplace_dense` and `SheetField` called directly keep their own
  defaults (one point): the decision is about the model.
- Where memory is the limit (cables of many layers): `near_factor=1.0` with six points is 5e-5 to 1.2e-4, still
  better than the old default, with a tenth of its near pairs (KNOWN_ISSUES 0.73.0).

## D43. Before a mirror: who submits to the cluster, what is named, third-party notes (2026-12-01, B. Auchmann)
Answers to the audit before publication (the project has been public on gitlab.cern.ch since 2026-11-24; a mirror
outside CERN is planned; the cable project is to become public too):
- **Cluster: every user under their own account**, with a job box in their own EOS space and the runner in their
  own acrontab; `rebcoai` is for the pipeline's read access to the reference data only ("yes" to that proposal).
  No box is a default anywhere in the package or its scripts; a job learns its box as `$REBCO_JOB_BOX`.
- **Unpublished studies are not named** in the repository's head ("named studies I'd rather remove the names ...
  Why tell the whole world?"). Their requests and measurements stay, described neutrally (a field-model session, a
  detector solenoid with iron, a no-insulation racetrack). HTS14 stays: it is a shipped benchmark (D13). Names in
  the history are not rewritten unless he decides so.
- **ROXIE's table BHiron2** in the HTS14 benchmark data may be redistributed ("ROXIE BH data no problem").
- **The SuperPower fit parameters** (D17) stay as they are; before they go to a mirror outside CERN he asks the
  STEAM team, whose material library has no licence. Open.
- **CLAUDE.md** opens with the split "using the package: AGENTS.md; changing it: this file" (his "Yes, edit
  CLAUDE.md as proposed", given in the solver session).
- New commits carry his CERN address; the old commit identities are left.

## D44. No magnet study is named, published or not (2026-12-02, B. Auchmann)
On the names D43 had left in the head (five more studies and the research module called after one): "remove them
all, yes, this is the solver, people don't need to care what I simulated with it". They are described neutrally
now, also where they were file names of the research code in `MIGRATION_MAP.md`; the script that made the
materials reference takes the name of the research module on its command line. The shipped benchmarks keep their
names (HTS14, the PSI stack, Pancake3D, SCSC, TEAM 7: D13). The history is not rewritten. On the history, asked
2026-12-07 whether the names should go from it too: "Leave history".
Amended 2026-12-26 by D65: public reference magnets of the low-temperature work may be named in `docs/dev/`.

## D45. Bands off their axis: one expansion per cluster of points; the axis series to degree 200 (2026-12-08, B. Auchmann: "Yes, do it")
A field-model session reported 209 s for 2283 points at order 8 on a solenoid with iron: beyond the reach of D39
every band was integrated round the axis for every point. Proposed and agreed: one local expansion of all bands of
an axis about the centre of a cluster of points, shifted exactly to each point, truncation bounded as in the
tree. Built (`em3d.derivatives._band_seeds`, `_cluster_centres`, `_cluster_points`):
1. **Clusters live in the meridian plane.** The field is axisymmetric, so a point is its (z, r) and an azimuth;
   the centre's expansion is shifted in the plane and turned to the point's azimuth by a phase per order (and to
   the fixed frame by one rotation per axis, 0.102.0). Points on a cylinder are a line of clusters.
2. **Two seeds per degree, not a full tensor.** An expansion to degree 48 has 1225 coefficients, and the
   azimuthal quadrature of each band for all of them would cost a centre as much as 40 points. The axial symmetry,
   (x d/dy - y d/dx) s = 0, ties them together: about a point at the radius r_c,
   s_(n+1)^(m+1) = -s_(n+1)^(m-1) - (2 m / r_c) s_n^m. Only s_n^0 and s_n^1 (the z-derivatives of B_z and B_r) are
   integrated, by the quadrature of D35 with the two lowest orders of the kernel's recurrence; a centre costs
   about 4 points. As in D39 the currents need no vector potential: everything is in the scalar channel.
3. **The recurrence is not stable everywhere, and that is measured, not assumed.** It carries an error of degree n
   into degree n + 1 with the factor 0.9 to 1.16 over r_c while the coefficients grow by 1 / D (D: the centre's
   distance from the nearest band): no loss to degree 48 where D < 0.85 r_c, a factor 1.2 D / r_c per degree
   beyond. The other direction (from m = n downwards) is worse where this one is good and no better where it is
   bad. So each centre carries its error through the degrees (the seeds' tolerance, 1e-6 of the working one and no
   less than 1e-14, times that growth) and uses the degree to which it stays below half the tolerance; points it
   cannot serve stay with the bands one by one.
4. **The band of radii this leaves is closed from the axis' side.** D39's series is now made in units of the
   centre's distance, with the factorials of the shift taken together, to degree 200 in place of 64 (which
   overflowed beyond 170): it reaches about 0.7 of the axis point's distance at order 8 in place of 0.35 to 0.4,
   where D / r is 0.43. Its centres are shared along the axis (a tenth of the distance), so the series of all
   rings is made once for many points.
5. **The terms' size is taken at the point.** With shared centres an order that vanishes by symmetry at a point
   does not vanish at its centre, so the size that the error bound is relative to is the shift of the terms in
   absolute value to the point (D39 took the centre's ratio).
6. *Rejected:* the full tensor at the centre by quadrature (40 points per centre: no gain for a line of points);
   a z-line of seeds with interpolation in r (an interpolation error to control); extending the cluster's degree
   beyond 48 (the cost of a centre and of a shift grow with its square, the reach only from 0.36 to 0.46).
Measured (Mac, 6 threads, order 8, 4572 bands of a winding with iron, tol = 1e-8 relative to each order): 2000
points on a line through the bore 7.1 s (band by band 19.4 s per 100 points), 2000 scattered points 42 s; against
the bands one by one 2e-12 of an order's size where both reach it, and the orders 6 to 8 reached at 99 % of the
points in place of 76 to 86 %.

## D46. Solver development goes ahead without a stop for agreement at each formulation step (2026-12-08, B. Auchmann)
His words, first through the coordinating session: "as far as I am concerned, no need to stop for confirmation on
solver development. please "plough ahead" until you really need my input on this", and then in this session:
"plough ahead". This lifts, for solver development, the rule "halt before a hard formulation step and agree it".
What replaces it:
- A formulation step is still WRITTEN before it is built: the proposal goes into `docs/dev` and a decision here,
  with what was chosen, what was rejected and why. The record is the same; the wait is gone.
- He is asked only where the choice is his: a change of a published result or of a default that a user would
  notice; a capability dropped; something that cannot be undone; two routes that differ in what the tool is FOR
  and not in how it is built.
- Unchanged: reference tests are the contract and every change lands with its test; the push procedure; speed
  recorded; no private data, no unpublished study names, nothing application-specific; no blocking on a long
  computation; critical-current fits are still asked (D26).
The programme this was said about, in his order (2026-12-08): decoupled thermal and electromagnetic meshes;
quadrilateral sheet elements with efficient integration ("I still think that's better than triangles which
would anyways also be flat"); adaptivity in the thermal mesh along the tape only, with a constant element count
across ("that's how the quench front progresses anyways"); higher-order elements last. Before them, as the
yardstick (proposed by the coordinating session, not objected to): a generic racetrack coil with turn-to-turn
contact resistance, open circuit, a local quench started in the peak-field zone.
First use of the freedom, the same day: the SCSC benchmark's groove resistance is calibrated on a mesh that is
not converged (ANISOTROPIC_SHEET.md section 25). Changing it changes published numbers, so it is left and put
to him.

## D47. The SCSC benchmark's groove resistance is calibrated on a converged mesh (2026-12-08, B. Auchmann)
Put to him by the coordinating session with the recommendation to recalibrate ("a benchmark against a
measurement whose calibration only holds on a coarse mesh will confuse the first outside user who refines it");
his words: "ok, recalibrate then, I follow your recommendation."
- `benchmarks.scsc.GROOVE_SHEET_RESISTANCE` = 2.475e-3 ohm (was 2.585e-3): the value at which the small-signal
  time constant of the resolved model, extrapolated from 4, 8 and 16 elements per filament (48 along a tape per
  pitch, 13 frequencies from 0.3 to 316 kHz, Debye fit), is the measured 14.0 us. The extrapolation is
  Richardson's with the measured ratio of the two steps (0.54), and its own uncertainty is about 0.05 us (0.4 %).
- The default mesh of the benchmark (4 per filament) is then 4.5 % above the measurement, and the docs say so.
- Every number of the benchmark was recomputed or, where it scales exactly, scaled; what was neither is named
  (KNOWN_ISSUES 0.105.0). The cable project, whose SCSC definitions use the constant, was told.
- *Rejected:* keeping the constant and documenting the mesh it belongs to (what 0.104.0 did for a day): the
  number a user compares with a measurement should not depend on a mesh he is free to change.

## D48. The striated sheet: triangles narrower than a filament are driven as one filament (2026-12-08; built under D46, not put to the owner)
A change of the macro-cell coupling of D38, made without a stop because it changes no published result and
no default (a mesh with one column per filament gives the same numbers to the last digit) and repairs a run that
did not converge (the cable project's, with the graded columns of 0.104.0 under transport current).
- The cell of D38 stands for a filament, and its drive is the filament's net current per period. A macro
  triangle narrower than a filament does not have that quantity: its own dTm / dy is a local current density.
  So the triangles of one station whose columns are narrower than 0.75 of the period and lie in one filament
  form a group, and their cells are driven by the group's area-weighted mean (current along, current across,
  change of the normal field, Kc profile). `striated.filament_groups`, `StriatedSheet(groups=)`.
- The weak form keeps each triangle's own test function; the mean is self-adjoint in the area weight, so the
  energy book is unchanged in form.
- *Rejected:* forbidding columns narrower than a filament (it gives up the gain of 0.104.0 in the coupling
  loss); grouping also the two triangles of a column of one filament's width (it changes every existing
  result by up to 4 % on a coarse case and is no closer to the resolved model: ANISOTROPIC_SHEET.md section 26);
  one cell state per group (saves cell time that is not the cost).
- Opt-in, not automatic: `StriatedSheet` does not know the mesh's stations. A graded mesh without groups is
  wrong under transport current and is not refused; KNOWN_ISSUES 0.106.0 says so in bold.

## D49. The quench yardstick: a generic racetrack coil in three variants (2026-12-08; built under D46)
The measure for the programme of D46 (`docs/dev/QUENCH_YARDSTICK.md`, `benchmarks.racetrack_quench`). The owner's
description was: a racetrack coil with a number of turns, partial insulation between the turns, open circuit, a
local quench started by an excess temperature in the peak-field zone, left to progress.
- Built as described ("open"), it has no propagating quench at a size that is cheap: the coil protects itself.
  Two variants were added by me, with the supply held: "held" (the winding is bypassed through its contacts and a
  hot spot stands at the heater) and "insulated" (the classical hot spot). None has a front that travels far;
  the note says why (a thinly stabilised tape at 4 K burns out first) and what would be needed.
- The conductor's critical current is a Kim law with numbers chosen for the case, linear in temperature: a
  shape, not a fit, so D26 (raw or self-field corrected) does not arise. The case is named after nothing.
- What is compared is fixed in the note's section 5 (hot spot and voltage of "held" at 0.1 s to 2 %; time to
  300 K of "insulated" to 1 %; "open" as the control), on today's elements first.
- *To put to the owner when he next looks:* whether a variant with a travelling front is wanted (more
  stabiliser and a stronger heater, or a much larger coil). Until then the programme is measured on a hot spot
  that hardly moves.
- His answer the same day: yes, and the way to get one with REBCO is a partially insulating layer of tunable
  resistivity between the REBCO (with its silver and a few microns of copper) and the stabiliser, whose transfer
  heating accelerates the propagation. Tried on a straight tape (`QUENCH_YARDSTICK.md` section 6): it works on
  today's elements, 1.5 to 30 m/s for 1e-7 to 1e-5 ohm m^2, and the front is as wide as the transfer length.

## D50. A heat mesh of its own on a sheet: one transfer matrix, taken in a shared chart (2026-12-08; built under D46)
(D54, 2026-12-10: what the yardstick showed of its gain, "a third to a half" and "no gain this yardstick can
show" in the notes, is that case's number. The feature is kept and developed as a first-class one.)
Item (2) of the programme. `docs/dev/DECOUPLED_MESHES.md` was written first.
- W[e, j] = the mean over the electromagnetic triangle e of the heat mesh's nodal function j. T_e = W T,
  F = W^T P: the pair is adjoint and conserves the energy; the contacts' nodal heat crosses with the normalised
  overlap of the two meshes' nodal functions.
- The overlap is taken in a CHART that both meshes share (height and length along a winding), not in space: on
  a winding the next turn is 0.11 mm away and the facets of two triangulations of a 20 mm arc differ by more.
- The law still sees one temperature per electromagnetic triangle. Measured on the yardstick: that is now the
  limit (QUENCH_YARDSTICK.md section 7). Not changed here, because it touches every law's interface.
- *Rejected:* interpolating nodal temperatures at the triangles' centroids (not conservative with any load
  transfer, and blind to a hot spot between two centroids); the overlap in space with a gap tolerance (above).

## D51. Where the programme stands after the yardstick, and what its order should be (2026-12-08; for the owner; its general conclusions withdrawn by D54)
**Read with D54 (2026-12-10).** Every statement below is a finding on ONE case, the racetrack yardstick with a
stationary hot spot. Where it reads as a conclusion about the features ("needs no refinement", "not what
needs it", "not asked for"), it was premature: the owner corrected it.
Measured on `benchmarks.racetrack_quench` ("held") and the two-sheet tape; nothing here is decided by me beyond
what was built.
- The sharp feature of a quench ON THIS YARDSTICK is a HOT SPOT that stays where it started, in every turn of
  a thin winding at once. A front that travels (with a resistive layer under the stabiliser: 1.5 to 30 m/s) is
  as wide as the transfer length, 0.1 to 1 m, with the interface resistances tried, and needed no refinement
  there. A lower interface resistance or another conductor (LTS) gives a sharp, fast front that does.
- A window that is fine along the tape at the hot spot, with a constant count across, gives the uniform fine
  mesh's answer at a third of its cost (0.109.0). The owner's "constant element count across the tape, but
  adaptivity along the tape" is confirmed in its static form; "that's how the quench front progresses" is not
  what needs it on this yardstick.
- A heat mesh of its own (0.108.0) helps by a third to a half and is free, but the current mesh must be fine
  in the window too: the laws see one temperature per current triangle.
- So for item (4) the adaptive step that is worth building is: find the hot spots early (in all turns), refine
  BOTH meshes there, once or a few times in a run, with a conservative transfer of the state. A mesh that
  follows a front was not asked for by the cases run so far; that says the cases were too few (D54).
- Items (3) quadrilaterals and (5) higher order have not been touched. The yardstick now gives them a number to
  beat: 622 s for 0.3 %.

## D52. The adaptive step is built in its simplest form; what it showed (2026-12-09; for the owner; its general conclusion withdrawn by D54)
**Read with D54 (2026-12-10).** "Not more adaptivity" below is a finding on the yardstick (cheap history, a
hot spot that does not move), not on adaptivity.
Built under D46 (docs/dev/ADAPTIVE_HOT_SPOT.md, 0.110.0): one switch from a coarse mesh to one that is fine
where the temperature jumps along the tape, in every turn, with the state carried over.
- It finds the place and is inside the yardstick's 2 %. It is NOT faster than a window put by hand on this
  case (1.33 times its run): the history before the quench is cheap here, and the quench itself needs the fine
  mesh all the way.
- So the time of a quench run is now set by the fine window itself: 7296 triangles, dense, about a hundred
  steps of the event. What would lower it is fewer unknowns for the same resolution in the window (items (3)
  quadrilaterals and (5) higher order) or a cheaper step on them (the compressed path on windings); on this
  case, not more adaptivity. Item (3) is next.
- Not built, because the yardstick did not ask for it (now asked for by the owner, D54): a mesh that is coarsened again or follows a front; the
  relative indicator; meshes that nest across a cut (the transfer's 2 mV transient).

## D53. Quadrilateral sheets: measured before built, and not worth building as measured (2026-12-09; OPEN, the owner's call)
The owner asked for quadrilateral sheet elements with efficient integration (D46). Before building them:
docs/dev/QUAD_SHEETS.md. A quadrilateral mesh has the nodes, so the unknowns and the factorisations, of the
triangle mesh it replaces; a gain has to come from accuracy per unknown. Measured on a square plate with a
stand-in that has the bilinear function space on the existing integrals: 30 % less error than triangles where
the current is smooth (ohmic), 6 to 8 times MORE in the critical state, same order of convergence.
- Recommendation: do not build item (3); go to what lowers the cost of the fine window (the compressed path
  on windings, then item (5)).
- Nothing is dropped from the package by this; nothing was built. The stand-in's script stays in
  docs/dev/profile_3d. If the owner wants the true element regardless (e.g. for curved cells, which this test
  does not have), the closed forms of QUAD_SHEETS.md section 3 are the route.

**D53 decided (2026-12-09, the owner, through the coordinating session):** "I still want quadrilaterals as an
option." They are built as an option beside triangles; triangles stay the default and nothing existing changes.
Where they are worse (currents that turn sharply inside a cell: the saturated plate's diagonals) is to be
documented plainly, so that the choice is made knowingly. A long strip in the critical state is part of the
validation (the coordinating session's remark: the intended use is tape-aligned cells on long tapes and
windings).

**D53 as built (0.111.0):** `rect_mesh(cells="quad")` and the windings; four flat pieces about a tied centre, the
triangles' unknowns. On a long strip in the critical state the same as triangles (0.20 %); on the yardstick the
hot spot at 0.1 s gains a refinement level, voltage and field do not, the run costs 1.28 times. Where cells are
worse (a saturated current turning across them) is the first thing the user documentation says about them
(`KNOWN_ISSUES.md`, 0.111.0). `docs/dev/QUAD_SHEETS.md` section 8.

## D54. Adaptivity, the heat's own mesh and higher order are features to develop, not findings of one case (2026-12-10, the owner, through the coordinating session)
The owner, on D50 to D52: "I think your conclusions on automatic adaptivity and also on heat on its own mesh are
premature and related to the particular test case. fast moving quench fronts will need them. I would not
exclude that we will also at some point simulate LTS magnets (even though the software is called rebco_ai), so
it's good to have these parts as properly developed and unit-tested features. higher-order could also be used
in an h-p adaptive scheme, so nothing that does not need refinement is refined, higher-orders are used where
they pay off, and same for mesh refinement."
- **What was wrong.** D51 and D52 and the notes drew from one case (a racetrack with a hot spot that does not
  move and a cheap history) that a mesh following a front "is not asked for", that the adaptive step is "not
  faster" and that the heat's own mesh shows "no gain". Those are that case's numbers. They are reworded as
  such where they stand; the measurements themselves are unchanged.
- **Decided.** (1) The decoupled heat mesh and `em3d.adapt` are first-class features: documented, unit-tested,
  developed further. (2) Refinement is repeated and undone: a mesh that follows a front, with the state
  transfer and its energy books tested. (3) A case that needs it is part of the work: a fast, sharp front.
  (4) Nothing in the machinery is specific to REBCO; LTS-like fronts (tens of m/s, sharp) are in scope.
  (5) Higher order enters as part of an h-p scheme, order and refinement chosen per place by an indicator, not
  as a global switch.
- The design is `docs/dev/HP_ADAPTIVE.md`, written before the build (D46). (2) to (4) are the coordinator's
  reading of the owner's words, which the note follows.
- **Stage A built (0.112.0):** `em3d.adapt.run_following` with refinement and coarsening along the tape, and a
  case that needs it (`benchmarks.travelling_front`: a factor 11 at the uniform mesh's answer). The indicator
  is the bend over a base cell, not the jump first written: the jump falls with refinement and the slope never
  lets go behind a front.


## D55. Anisotropic, homogenised iron; and the B-H curve's continuation above its table (2026-12-13; the first approved by the owner through the field-model project's session, the second decided by the owner: left as it is)
The detector field-model project asked for a B-H law for iron in plates (calorimeter tiles stacked along the
beam) and in rods (towers of tubes that point at the interaction point), in the 2D and the 3D iron, with the
owner's approval as relayed by that project's session, and with the request that the law be the gradient of an
energy so that Newton's matrix stays symmetric (the owner had once built an anisotropic packing factor whose
matrix was not, and had to rewrite a solver's preconditioner for it).
- **Built (0.115.0, under D46; `ANISOTROPIC_IRON.md`):** the separable law that was asked for (`AnisotropicBH`),
  and, not asked for, the exact homogenised law of a stack of plates (`LaminatedBH`), because the separable law
  measured 11 to 30 % off against plates meshed one by one wherever the iron saturates under oblique flux, and
  the exact law costs one scalar equation per element and is as symmetric. Plates default to the exact law.
- **Kept out of this repository (D7, D43):** any detector. The request's geometries are the asking project's.
- **Was open, the owner's call (decided below):** a `BHCurve` above its last point (`ANISOTROPIC_IRON.md` section 7, `KNOWN_ISSUES.md`
  0.115.0). The continuation through points at 10 and 50 T, interpolated in nu(B^2), is softer than free space
  just above the table (dB/dH up to 4.4 mu0) and stiffer further up (0.64 mu0 above 8 T). Options: (a) leave it
  and say so (done); (b) continue on the slope of free space exactly (H = H_last + (B - B_last) / mu0), which
  changes every result with iron above its table, among them reference results ported from the research code.
  Recommended: (b) as the default with (a) kept as an option for reproducing old numbers, after a look at
  which reference tests move.
- **Decided (the owner, 2026-12-13): "Leave as is".** The continuation stays the research code's, no option is
  added, and no result changes. The behaviour is documented (`KNOWN_ISSUES.md` 0.115.0, `USAGE.md`): a table
  must reach the fields of its run. Do not reopen without a new reason.

## D56. Field post-processing is to be clustered: source and field points, in 2D, axisymmetric and 3D (2026-12-13, the owner, through the coordinating session)
The owner, on the note with 0.115.2 that the field-map sums are direct and scale with points x sources: "why is
the post-processing in 2D (and 3D??) not compressed by clustering source and field points?", and then: "yes, I
want clustered post-processing".
- **Asked for.** The field (and potential) at many points evaluated by clustering sources and field points,
  for sheet sources and for the iron's reaction: `field_at`, `bz_axis`, `psi_at`, `FieldMap` in both 2D metrics
  and their 3D counterparts.
- **How it is to be built (the coordinator's reading and this session's, under D46; not the owner's words):** a
  general, unit-tested feature (D54's spirit); accuracy controlled against the direct sum, which stays as the
  reference path and as the choice for few points; the formulation written in `docs/dev` before the build.
- **What exists and is not that.** 2D, both metrics: compiled direct sums (`kernels.pointsum2d`), linear in
  points x sources in time. 3D: trees already serve parts of it (`em3d.fieldtree` for derivatives, the sheets'
  field tree, `IronFieldTree`); what is direct there is to be surveyed first, not assumed.
- **First step, before any clustering:** the cost per pair. The axisymmetric iron's double layer takes its
  normal derivative as a four-point difference of the ring kernel at every Gauss point, some 2.5 microseconds a
  pair; on models with a few hundred sources that constant may matter more than the clustering.
- **Order of work (this session's proposal, for the owner to change):** this first, then the filament cell for
  transport current at low field (`ANISOTROPIC_SHEET.md` section 16), then h-p stages B and C (D54).
- **The owner (2026-12-13): "go ahead with the clustered post-processing".**
- **Built (0.116.0, `CLUSTERED_POSTPROCESSING.md`):** in 2D the FIELD POINTS are clustered (boxes of points, far
  sources interpolated per box, near ones exact), because maps have more points than sources; the sources are
  not merged, and the note says what that leaves. In 3D the iron's reaction at many points goes through its
  existing tree. 250 000 points on 20 000 sources: 11 to 12 times faster at 1e-8.
- **Decided here, for the owner to overrule:** the clustered path is the default from 20 000 points and 2e7
  pairs, at `post_tol` = 1e-8, so default results above that size change at that level (and the 3D iron's at
  2e-7). `post_tol = None` and `method="dense"` restore the direct sums. No operator is stored for maps.
- **Open, if a case needs it:** merging the sources too (a dual scheme), for many sources against few points.

## D57. The row kernel is joined to the striated sheet as a choice per run; the single cell stays the default (2026-12-14, the owner, through the coordinating session)

- **The owner's words:** "join the row kernel as opt-in".
- **Why it was asked.** With transport current in a field that does not saturate the filaments, the striated
  sheet's loss is 3 to 25 % off in every variant (KNOWN_ISSUES 0.114.2). Measured cause (2026-12-14): the loss
  is in the edge filaments, whose neighbours are not in their state, and a cell of one filament takes its
  neighbours to be images of itself. The filaments of one cross-section solved together (`em3d/tapecell.py`)
  hold it: within 0.3 % of the 2D solver as a kernel.
- **What was decided.** Join it to `StriatedSheet` as an option of a run (`rows=`), not as the new default: the
  single cell is cheaper per station on wide tapes and is what every result so far was made with.
- **Built as (0.117.0).** `StriatedSheet(model, TapeCell(wf, g, nf), ..., rows=dict(across=, width=, station=))`.
  The macro model leaves out the 2D field and the 2D mean potential of the station's own cross-section (as
  uniform strips), which the row has exactly; the unknown normal field is the field that is not the station's
  own. Formulation and measurements: `docs/dev/ANISOTROPIC_SHEET.md`, "Rows joined to the sheet".
- **Decided here, for the owner to overrule:** the first build refuses what it does not hold instead of
  approximating it: macro columns that cross from one filament into the next (`edge_columns`' interior
  columns), and the model's Kc(B) law (a given Kc only). Both are extensions, not changes of what is built.
  (The law was added in 0.117.1, asked by the cable project the same day.)

## D58. A positive strand current runs towards +z, along the strand's direction (2026-12-19, the owner)

- **The owner's words:** "positive current should go in +z-direction, no worries about changing cases".
- **What was there.** On every endless strand of `em3d` a positive transport current ran AGAINST the strand's
  direction: towards -y on `rect_mesh(periodic=True)`, towards -z on the helical, stacked, Roebel and transposed
  cables of `em3d.cables` (measured on each, 2026-12-19). Inherited from the research code, never written down
  before 0.118.0, and found when the cable project compared a cable's field with a wire's.
- **Why it was asked and not just done.** Turning it round changes the sign of the current and of its field in
  every existing 3D run with a transport current (D46: a default that changes published results is the owner's).
- **Built as (0.119.0).** One place, the mesh: a terminal's current I is the stream function T = -I on the
  strand's second edge (it was +I), and the shares of joined strands likewise. With K = grad T x n a positive
  current then runs along n x a, a pointing across the strand from its rim to its terminal. No generator and no
  model code changes; currents, strand currents and voltages keep their meaning (V I is still the power fed in).
- **What changes for a run:** a run with `currents=I` is the run of 0.118.0 with `-I`. Alone, or with a field that
  has no preferred sense along the strand, the loss is the same. With a field ALONG a helical cable, a field
  gradient, a source coil in the same circuit or a neighbouring conductor, the two differ, and the new one is
  what the sign says.

## D59. No parallel algorithm where an existing one can be extended (2026-12-19, the owner, through the coordinating session)

- **The rule, as relayed:** do not add a parallel algorithm where an existing one can be extended.
- **Why.** Later, once the 2D electromagnetism with 3D thermal quench of the low-temperature branch is stable and
  fast, the owner wants ONE code for low- and high-temperature superconductors, with little duplication and a clear
  recipe of which solver, preconditioner and time stepper is used in which situation and why. That reorganisation is
  NOT started now, and nothing already built is removed or reworked for it.
- **What it means for a change here.** Before adding a time stepper, a nonlinear solver, a linear solver or a
  preconditioner: check whether an existing one can be extended or reused, and prefer that. Where a new one is
  really needed, write down (here or in the design note) why the existing ones do not serve and in which situation
  the new one is to be used.

## D60. One code for low- and high-temperature superconductors: the reorganisation is started, in seven steps (2026-12-25, the owner, through the coordinating session)

- **The owner's words, as relayed:** "we have finished work on 2D LTS electrodyanmic simulations, 2D quench, and
  2+1 D quench. time to refactor the code / folder structure. ... make sure the code base is in one block. no
  roxie_ai or LTS subfolder. only different conductor and cable types and different physics linked to that."
  Approved: "Start steps 0 and 1" of the plan below. This is the reorganisation D59 announced and held back.
- **The plan, in the agreed order.**
  0. Merge the low-temperature branch (`roxie-lts`) into master with NO file moves, and release.
  1. One table of all algorithms (`ALGORITHMS.md`): every time stepper, nonlinear solver, linear solver,
     preconditioner and compression scheme and the switches between them; where it lives, in which situation it is
     used and why; duplicates marked with what should happen to each. No code changes in this step.
  2. File moves only. Old import paths are kept, with a warning, for two releases. (Until the end of January 2027:
     amended by D68.)
  3. Duplicates removed one at a time, each with its tests and its timing.
  4. A common conductor interface.
  5. Documentation.
  6. The name.
- **What is started and what is not.** Steps 0 and 1 are. Steps 2 onwards are NOT: no file is moved or renamed yet.
- **Why this order.** The merge without moves keeps every test and timing comparable with the two branches as they
  were; the table says what is duplicated before anything is touched; moves and removals are separate so that a
  change in a result can only come from a removal, never from a move.
- **Who.** The session that owns master does the merge and the table. The low-temperature session closes its
  branch and writes its own table (`ALGORITHMS_LTS.md`), which is folded into the one table after the merge.
- **Side branches.** They are listed with their state (merged, superseded, unmerged work); none is deleted without
  the owner's word.

(D61 to D64 were written on the branch `roxie-lts` as D58 to D61 and renumbered when it was brought together with
`master` on 2026-12-25, where D58 to D60 had been given out. Commit messages of that branch say the old numbers.)

## D61. Low-temperature superconductors and coil geometry are in scope; ROXIE compatibility is a subpackage (2026-12-17, B. Auchmann)

The owner: "most is really going into rebco AI"; the ROXIE part "is just a submodule of that allows to load a Roxy
input file and produce Roxy-like outputs. But all the physics descriptions, the JC fits, the relevant heat
capacities for LTS, the physics models for persistent currents, etc., and the coil geometries, all of that should
stay in rebco AI." The name stays, although the scope is now superconducting magnets and cables. And, on starting:
"make sure not to duplicate anything".
- **In the toolkit:** critical surfaces and heat capacities of Nb-Ti and Nb3Sn, Rutherford cables, coil generators for any
  cable (`rebco_ai.coils`), persistent, interfilament and interstrand currents, quench of strands and cables.
- **`rebco_ai.roxie` (not built yet):** translates ROXIE input into the toolkit's objects and results into ROXIE-like
  output. No physics in it, and nothing else imports it (this session's reading, for the owner to overrule).
- **Magnet input files** are applications and stay outside (D7).
- **ROXIE's source may be read, and ROXIE run in its Docker image** (the owner, the same day: "Yes, read it"; "you can also
  install and run roxie in a VM or get a docker if you need it"). Its header reserves copying, modification and
  translation to CERN's written authorisation, and this repository is public under the GPL: rules are described in
  words and implemented from the description, no Fortran is ported, and no ROXIE file is committed here.
  Reference values in tests come from runs on invented magnets.
- **What was found to exist and is therefore reused:** field, harmonics, field maps and nonlinear iron of a coil with given
  currents are `Model2D(source_only=True)`; the symmetry of a 2m-pole magnet is `Images.sector(2 m, mirror=1)`. A layer
  of a Rutherford cable is a sheet to them, as a tape is.

## D62. The strand's self field: never added silently, and by the rule the data were corrected with (2026-12-17, B. Auchmann)

The owner: "We always need to clarify whether measurements that we got are self-field corrected or not. And if they are
self-field corrected, then we have to use a compatible model ... so that we add the self-field again in the same way that
it was taken out from the measurement. It's actually better if we receive data that is not self-field corrected and we do
not compute the strand self-field neither." And: there are several corrections (at the strand's radius, at the radius where
the sub-elements are, from a resolved strand model), and which one is offered must be plain, ROXIE's own among them.
This is D26 for strands.
- **Built:** a law of `materials.lts` carries `kind` ("raw", "self_field_corrected", "not stated") and the rule of its
  `correction`; `RoxieCoil.margins(self_field=)` offers "none", "cell" (ROXIE's), "strand" (the strand's radius) and any
  radius; a pair that does not match warns. A resolved strand is not offered yet.
- **What ROXIE does (read in its source, confirmed strand by strand):** by default no self field. With LSELF=T the
  largest field at the middles of the sides of the strand's cell in the n1 x n2 division of the cable: its help says "at
  the strand-radius", which it is nearly, if n1 x n2 is the number of strands.
- **Size, for an LHC dipole coil without iron at 11.85 kA:** 0.15 T on the peak field, 1.2 to 1.4 points on the load line,
  0.1 K in the temperature margin. Between the rules 0.2 points.
- **Corrected here:** the Nb-Ti sets of Bottura's paper were labelled raw; the paper does not say, so they are "not stated".

## D63. ROXIE yokes are read from the .iron description; a half circle's side is the user's choice (2026-12-17, B. Auchmann)

The owner: an HMO file (ROXIE's finished mesh) is easy to read and "we don't need a feature for that. But producing an iron
description from a .iron file, that is really important." And, on arcs whose two points lie on a diameter: "include an
option that lets the user decide on which side a half circle should end, inwards or outwards of the area where it is
used, because that has always been a problem in Roxy, that you depended on the rounding errors".
- **Built:** `roxie.read_iron` (the language with its includes, outlines), `em2d.outline.mesh_outlines` (outlines to an `IronMesh`
  with gmsh; general, not ROXIE's), `RoxieCoil.with_iron`. The yoke's unit, symmetry lines and design variables come from the
  .data file.
- **Checked:** the outlines of 21 of the owner's files (private) against ROXIE's mesher, point by point, to 4e-6 of the
  size; one LHC dipole in its yoke against ROXIE: B1 to 2e-6, b3 to 0.007 units, strand fields to 0.1 mT on the finest mesh.
- **Half circles:** `half_circles="in"`, `"out"`, or per line and area. The default draws what ROXIE draws and warns, or
  raises where ROXIE 26.1 refuses. What ROXIE does was found from its source: its programs pass points on with six
  digits, and the rounded distance against the diameter decides. The same insert flipped between two versions of one
  dipole because of a 0.2 % contraction.
- **Decided here, for the owner to overrule:** mirrored lines are mirrored geometrically; meshed air (BHair) is left to the
  boundary elements; macros of m4 other than include() are refused.
- **Addendum 2026-12-24: gmsh is the standard mesher and part of the test environment.** The owner, on tests with a yoke
  that CI skipped because its image has no gmsh: "is gmsh your standard way of producing 2D and 3D meshes? if so, add
  it". It is, for iron outlines in 2D; volumes come as nodes and tetrahedra from outside. gmsh is now in the `dev` extra,
  and CI imports it as a step of its own, so that its absence fails and is not a skipped test. **Taken by the session,
  for the owner to overrule:** below version 5, because 5.0 (2026-12-18) moved from GPL-2.0-or-later to
  AGPL-3.0-or-later.

## D64. LTS dynamic effects: one coupled Newton solve over strands, with the yoke in it (2026-12-18, B. Auchmann)

Decided by the owner on 2026-12-18, in this order:
- **Persistent currents**: ROXIE's filament model with its full history dependence, and nothing else; solved by Newton
  together with the other two effects; in the cross-section a dipole moment per strand (ROXIE: a pair of line currents an
  epsilon apart).
- **Interfilament currents**: an LR loop per strand and direction with the time constant as input, as LEDET's, but with
  mutual inductances to ALL other loops. (LEDET couples each loop to the magnet circuit only: both papers, the 2013
  notes and the code were read; `docs/dev/LTS_DYNAMICS.md` section 2.)
- **Interstrand currents**: the strand network of one periodic band, as in ROXIE (R. De Maria's thesis), its strand currents
  line currents in 2D, the contact currents not represented. Wilson's magnetisation model is offered beside it for choice.
- **All mutual couplings through matrix compression**, everything from one consistent solution and one Newton algorithm.
- **The coupling extends to the iron boundaries and back.**

Why: in ROXIE the persistent currents are relaxed against the field, the coupling currents are computed once per step
from the field without them, magnetised strands closer than a diameter are left out and the network excludes nonlinear
iron. What was built and what it showed: `em2d.strands`, `materials.persistent`; Wilson's model is the network restricted
to two current patterns per cable (`reduced_conductance`), within 0.3 % of it in moment on a stack and no faster as built.
Open: the meaning of tau (taken: a single free strand), the strand's own field on its filaments (taken: included).

Added the same night, on the owner's instruction to go on without stopping for formulation steps (2026-12-18):
- **Reduced discretisation** (fewer points than strands per cable, as ROXIE offers): each point carries its strands' total
  magnetisation; the cable's real network is projected onto the points (currents and moments from the rates of A and B);
  the points' own inductance is the cell's, not a strand's. A model whose cells are wider than three cable thicknesses
  is refused: it turned singular on the LHC dipole with 2 x 2 points.
- **Time stepping**: variable-step BDF2 with the toolkit's error controller, on the field and potential that the
  magnetisation and coupling currents make. The sources themselves are not controlled (they are rates; controlling
  them drove the step to 4e-9 s).
- **Circuit**: the current as one more unknown of the Newton step; the inductive voltage is the rate of the weighted
  potential at the strands, so no separate differential inductance is computed.
- **Still open, in the owner's order**: the comparison with ROXIE's own transient run (reference runs made, see
  `docs/dev/LTS_DYNAMICS.md`); the good-field-region plot; quench (LTS heat capacities from a citable source, turns as
  heat-conduction blocks with the polyimide resolved through its thickness, the extruded model first, then 3D); a CLIQ
  discharge of an LHC dipole from E. Ravaioli's thesis as the test of circuit, coupling currents and quench together.
- **Addendum 2026-12-18, the owner's review of the night's work.** (a) The pages (`roxie.view`): cross-section and
  graphs are two panes that are shown together or alone, with a divider to drag; each has its own controls in a
  present-day style, no ROXIE blue in the controls; the logo is ROXIE with "ai" as a subscript; field arrows are heads
  without a line, as ROXIE draws them in a coil; a second, dark look with other colours next to the classic one;
  graphs take any number of quantities at once with an axis per unit (left, right, then further ones on the right) and
  time or current as the abscissa (ROXIE's classical graphs: multipoles against excitation, LHC Project Report 446).
  (b) Material data for quench: from G. Manfreda's Internal Note 2011-24, the formulas from ROXIE's Fortran, where the
  note's misprints are corrected. (c) Quench is not started before its plan is agreed with the owner.
- **Addendum 2026-12-18, evening: the owner on the pages, on speed and on quench.** (a) The pages take the shape of a
  modelling program: a tree of results on the left (cross-section plots with coil, yoke, aperture and overlay; graphs
  with axes and curves), the settings of the chosen node next to it, and the display, where plots share the space as
  tabs, top and bottom, or left and right. The pictures look exactly like ROXIE's, so that its community recognises
  them: the nineteen colours, blue ink, scales whose boxes keep their shape, graphs in black without an inner grid (a
  grid is an option), field vectors over the cross-section with their line and vectors inside a coil as heads only.
  Scale limits, the place of the scales, titles, axis names and names in the key can be set. No coloured controls; the
  dark look is set aside for now. (b) "2D should take no time at all": speed of the 2D models is a goal in itself.
  (c) Quench in three steps. First purely 2D, like LEDET: an external circuit, quench heaters (a steel strip behind an
  insulation sheet, as in ROXIE's quench input), energy extraction, CLIQ and ESC; thought of as one element of a 3D
  model, so that extruding it is natural, and coupled to the 2D field and magnetisation model. Second, propagation
  along the magnet in the extruded model, for detection thresholds and times; the 2D coupling losses may be applied
  wherever the coil has not quenched yet. Third, a closed 3D coil, which needs 3D persistent, interfilament and
  interstrand currents by an inexpensive homogenisation. (d) Material data: every source ROXIE offers, the choice read
  from the quench table of the ROXIE input where there is one; NIST as the default otherwise. (e) Time stepping of at
  least second order with step control throughout; p- or hp-adaptivity matters for the extruded and the 3D models.

- **Addendum 2026-12-18, night: more on the pages, and the electrical connection.** Graphs are square as ROXIE's; every
  feature of a cross-section plot has its own switch in the tree; all scales stay on screen, in the corners; the
  aperture plot is ROXIE's good-field region (IRIS): coloured only below a limit in units of 1e-4, in its actual shape;
  the layout choice is icons, not words. The electrical order of the turns is taken from the input by ROXIE's own rule
  (`RoxieCoil.electrical_order`: block groups in the LAYER table's order, a negative number of conductors turns a group
  round, every conductor followed by its return) and shown as a coil quantity, because quench voltages depend on it and
  it is not obvious from the geometry. ROXIE's full list of plot options is in the private notes
  (`quench_notes/PLOT_OPTIONS.md`); the pages offer those the static model has.
- **Addendum 2026-12-19: quench, as far as the owner settled it overnight.** Heat and electrodynamics are coupled
  strongly in every time step by a converged block iteration, on their own discretisations, with one shared time step
  (not one matrix, not a co-simulation). Existing REBCO machinery is to be reused, not rewritten: the first heat side
  of the LTS quench model duplicated the heat model and was removed. The two circuit modules are one. Time stepping is
  second order for REBCO and LTS alike. The temperature feeds back into the persistent currents and, through the
  copper's resistivity, into the interfilament time constant. Pages show the circuit that ran; a coupling to a network
  program such as SPICE is for later (`Network.spice` writes the netlist). The first ESC use case is the LHC dipole
  with copper coils on its outer diameter, as on MQXFS9; it needs normal-conducting windings in the cross-section.
  Separate meshes for heat and fields, as started for REBCO, are the way into the extruded and 3D models.
- **Addendum 2026-12-19, morning: "reduced strands first, then ESC".** The owner's order of work. Both are done
  (`docs/dev/LTS_QUENCH.md`): points that stand for several strands are uniformly magnetised cells, and copper windings
  can be added to a ROXIE coil. **Not decided by the owner, taken by the session and open:** how the ESC coils are
  connected (one capacitor unit per coil, all fired together), and their numbers (20 mF, 1 kV), which are invented.
- **Addendum 2026-12-19, later: "One unit each".** The owner's answer on the connection: each ESC coil has its own
  capacitor unit, which is what `circuits.esc(n_coils=…)` builds and what the LHC case ran with. The units' numbers
  (20 mF, 1 kV, fired at 1 ms) remain the session's invention and are not a design.

- **Addendum 2026-12-19, quench along the magnet: what the owner decided during the day.**
  (1) The adaptivity along the magnet is a generic h-p algorithm driven by an error estimate, "not trying to guess what
  is a quench front" (`thermal.lines`). (2) The copper-plated pattern of the heater strips "is important and SHOULD be
  modelled"; uniform strips are not an acceptable stand-in for the LHC dipole. Two of four heater circuits firing is a
  fault scenario, and is the case to run. (3) The start of a quench is a Gaussian temperature profile, about 1 cm above
  12 K, three sigma about 8 cm. (4) Three models are to exist side by side, the user choosing: the full model with a
  moving frame (built), a reduced model calibrated on small runs of the full one, and the analytical formula.
  (5) Step control on enthalpy is to be tried (built: `T_heat`). (6) In the reduced model the heat input (coupling
  losses, conduction from a heater or a neighbour) is an input of every calibrated factor.
  (7) **The default of 3 elements through the insulation stays for now**, although it ignites 8 to 18 % early
  (`docs/user/KNOWN_ISSUES.md`): "keep 3 for now but keep it in mind and bring it up again". Open; to be raised again
  before any delay through insulation is quoted or compared with a measurement.
  (8) No parallel algorithm where an existing one can be extended (relayed by the coordinating session): the reduced
  model (`em2d.strand_quench_r.QuenchFronts`) is the full model's class on a fixed coarse mesh with tracked fronts,
  with no stepper or solver of its own.
- **Addendum 2026-12-20: 6 elements through the insulation are the default** ("make 6 the default"), closing item
  (7) above. The owner asked what 12 cost against 3: 1.6 to 1.9 times the wall time on the case uniform along the
  magnet (3.1 times the unknowns), 6 cost 1.2 to 1.4 times and are within 2 to 3 % of 12 in the delay, where 3 are
  8 to 18 % early. `StrandQuench(n_layer=6)`, and with it `QuenchAlong` and `QuenchFronts(lumps=None)`. Results
  before this date that did not pass `n_layer` were made with 3.
- **Addendum 2026-12-20, later: where the third dimension is needed.** The owner: "we need the 3D only for the
  heating stations. For EE, CLIQ and ESC the 3D thermal model adds almost no information, only the initial hot
  spot, which adds a tiny bit to the coil resistance; otherwise a hot spot can also be computed in a pure 2D model."
  So: the heater-pattern model along the magnet (with iron and all cable eddy currents) and a 3D page for it;
  energy extraction, CLIQ and ESC with `StrandQuench`, uniform along the magnet. Taken by the session from this,
  not said by the owner: one period of the pattern stands for the half-turn (`QuenchAlong(repeat=)`), and the time
  of the validated detection comes from a separate run with the spot alone.
- **Addendum 2026-12-20: CLIQ on the LHC dipole follows E. Ravaioli's thesis** (Twente 2015, section 5.3.1; the
  owner pointed to it): the taps are at the joints between poles and apertures, and of aperture to aperture, one
  unit pole to pole and two units pole to pole only the last protects the magnet within safe voltage and
  capacitance. A split between inner and outer layer, which a session ran first because it keeps the yoke model's
  symmetry, has no taps on this magnet.
- **Addendum 2026-12-21: unfolding the yoke is an option of the ROXIE magnet.** The owner: "put the unfolding into
  the toolkit". `RoxieCoil.with_iron(unfold="x" | "y" | "xy")` mirrors the input's yoke mesh across the line and joins
  the halves (`IronMesh.merge(weld=True)`); the coil's symmetric part then keeps both sides. Chosen by the session:
  an option of `with_iron`, not a change of the input's symmetry flags by hand, because the mesh of the input's part
  must be mirrored with it.
- **Addendum 2026-12-24: the reduced quench model's undershoot is corrected together with its calibration at 1.9 K**
  (proposed by the session, the owner: "ok, start it"). Chosen by the session: the rule is an option of the existing
  `thermal.lines.Lines` (`nodal=True`), not a second solver; `QuenchFronts` has it on by default, with a default mesh of
  at most a quarter of a heated section; the speed factor's coefficients for the dipole stay with the private data,
  the toolkit's documents give the form and its error (`docs/dev/QUENCH_REDUCED_MODEL.md` 6e).

## D65. D44 amended: the LHC main dipole may be named in the development notes (2026-12-26, B. Auchmann)
Before the low-temperature branch went to master (D60 step 0) the session asked, because master is what the public
mirror carries: the branch's notes in `docs/dev/` name the LHC main dipole about 45 times, with results of runs on
it, and `docs/dev/PERFORMANCE.md` names it too; D44 says no magnet study is named and D61 to D64 do not lift it.
Offered: amend D44, make the names neutral before the merge, or merge and make them neutral afterwards. The owner:
"Yes, amend D44". So:
1. **The LHC main dipole may be named in `docs/dev/`**, with the results of runs on it. It is a public reference
   magnet with published geometry, conductor and protection data, which is what the low-temperature models are
   checked against. The merge went to master as the branch was.
2. **D44 stands for everything else.** No study of the owner's own magnets is named, in the development notes or
   anywhere.
3. **Taken by the session from this, not said by the owner.** The question said "development notes", and the count
   it gave was of `docs/dev/`. The dipole is also named where the branch states what a rule was found on: in
   `docs/user/` (`KNOWN_ISSUES.md`, `USAGE.md`), in docstrings and comments of `em2d`, `coils`, `roxie` and in
   `materials.lts` (the published strand fit). These went to master with the merge "as it is", under the same
   reason. MQXFS9, MQXFS1 and HQ, each named once in `docs/dev/` as public magnets a published measurement belongs
   to, were left too. Any of these is made neutral on the owner's word.
4. **No private data comes with a name.** Coefficients fitted to the dipole stay with the private data (D64,
   addendum 2026-12-24); the notes give forms and errors.

## D66. No "roxie" in the numerical code tree; the project's name stays open (2026-12-26, B. Auchmann)
On the proposal for the clean-up (`REORGANISATION.md`), which had kept `rebco_ai.roxie` as a thin folder of readers and
pages as D61 described it: "\"roxie_ai\" shall not figure in the numerical code tree either. only in the
post-processing bits. we may still decide to rename the entire project from rebco_ai into roxie_ai after
consultation with CERN stakeholders". So:
1. **The subpackage `rebco_ai.roxie` is dissolved** in the reorganisation (D60 step 2 onwards). This replaces the
   second item of D61. What computes (the coil and magnet objects, the strand and cable descriptions, the construction
   of a strand model) goes to the folders of its physics under neutral names.
2. **The name ROXIE appears in post-processing only**: the ROXIE-like pages and outputs.
3. **The project's name is not decided.** A change from `rebco_ai` to `roxie_ai` is possible after the owner has
   consulted CERN's stakeholders; step 6 of D60 waits for that, and the reorganisation writes the package's name into
   no new place.
4. **A reader of ROXIE's file formats may be called after ROXIE** (the owner, the same day, after the session had
   proposed neutral names for the readers too: "a ROXIE file-format reader can be called ROXIE, or ROXIE_classic").
   So the name is allowed in two places: the reader of the formats and the post-processing. Chosen by the session:
   `io/roxie.py` for the reader of `.data`, `.cadata` and `.iron`, with no method that computes in it. Nothing is
   moved until the layout is agreed.

## D67. The clean-up is agreed as proposed; no experience is lost for compactness (2026-12-26, B. Auchmann)
On `REORGANISATION.md` and its three questions (the layout, with `conductors/` and `quench/` as new folders and `em2d`
and `em3d` kept; whether results may move in the stepping, Newton and coupling packages, each stated with its size in
the release that makes it; one session at a time on `master`, package by package, the using sessions on a tag): "agreed
to all three, over time you have gathered lots of experience with Newton and gmres pre-conditioners. make sure that
no experience is getting lost for the sake of compactness". So:
1. **The layout and the order of `REORGANISATION.md` stand**, with D66 for the name ROXIE. The conductor interface
   (its section 5) is still a written note to be agreed before code.
2. **Results may move** where two rules become one, each stated with its size and its reason in `KNOWN_ISSUES.md` of
   the release that makes it; reference values then change with that reason.
3. **One session at a time on `master`.**
4. **No experience is lost.** A rule that is removed leaves three things behind, and the change that removes it is
   not complete without them (`REORGANISATION.md` section 7 has the procedure): the case it was found on, as a test of
   the rule that replaces it; its reason and its measured numbers, in the docstring of that rule; and where the one
   rule does worse on that case than the rule it replaces, the old behaviour stays as an option with its reason. Two
   rules are not joined because they look alike.

## D68. Old import paths are kept until the end of January 2027; `Layup` stays in `materials.thermal` (2026-12-26, B. Auchmann)
Two points the session had left for the owner after the first releases of the reorganisation, answered through the
coordinating session: "keep the old import paths until end of January, Layup stays".
1. **A date, not a count of releases.** D60 kept old import paths "for two releases", and the warnings of 0.121.0 and
   0.122.0 named 0.123.0 and 0.124.0. The reorganisation then released seven times in a day, so two releases would have
   passed before a user saw a warning. The old paths and names answer, with their warning, until the end of January
   2027 (`rebco_ai._moved.UNTIL`, one place); the warnings and the release entries were corrected in 0.122.6. They are
   removed in the first release after that date, and that release says so.
2. **`materials.thermal.Layup` stays where it is.** The plan (`REORGANISATION.md` section 2) had it move to
   `conductors/`. Every script builds a layup from the laws of `materials.thermal` in one expression. Taken by the
   session from this: when the layup and the cable average are joined (`ALGORITHMS.md` dup. 37) the joined law is
   reachable from `materials.thermal` too.

## D69 (2026-12-27): the third-order scheme stays, as an option of the volume solver and of nothing else

The owner, 2026-12-27: "see whether you want to keep also the third-order stepper that you once used". The choice
was left to the session; this is its reasoning, to be overruled if the owner sees it otherwise.

**Kept:** `VolumeModel.run(scheme="bdf3")` (0.53.1). By the rule of D67 a method that earns its place stays as an
option, and this one has a measurement and tests: on a field ramp 101 steps against BDF2's 207 at half the error, on
a forced oscillation 87 steps per period against 244 at a fifth of the error (`tests/unit/test_em3d_volume.py`
holds both), TEAM 7 over five periods in 293 s against 687 s at the same tolerance. It is the only way the package
reaches a periodic state of a volume conductor in the time domain at a cost near the frequency domain's.

**Not extended to the sheets, the strands or heat:** it is not A-stable, which a linear diffusion problem with a
smooth excitation does not ask for and which nothing shows to be harmless with a power law of n = 30 or with a
quench front; and those problems have corners (ramp ends, a front that arrives), after which every multistep
scheme starts again at first order, so the third order would be in use on a small part of the steps.
"bdf2" stays the default everywhere.

**What changes for it in package 2 (stepping):** its coefficients come from the one function for BDF
coefficients, and its step control from `LTEController`, which gains order 3 for this (growth of at most 1.5 per
step, error constant a quarter of the distance to the quadratic predictor). The inline controller in
`VolumeModel.run` then goes. Its two tests are the contract for that move.

## D70 (2026-12-28): the conductor interface of `CONDUCTOR_INTERFACE.md` is agreed

The owner, 2026-12-28, to the note's seven questions: "ad 4: what does a "field" mean? ad 7: cable n-values will be
a subject of future studies, for now is ok as you propose. yes to all other questions".

So, with the note's numbering:

1. One signature for a sheet and a strand, each in its own measure (A/m of width, A): agreed.
2. `Ec` per conductor (1e-4 V/m for the tape fits, 1e-5 V/m for the strands), stated in every run report: agreed.
3. Temperature only as an argument, never a mutable attribute: agreed.
4. Twist pitch, Rc, Ra and the contact resistance of tape cables stored in the cable object, with
   `Coil.dynamics(Rc=...)` as an override: the owner asked what "field" meant. It meant a data member of the
   object, not a magnetic field; the note says "stored property" now. After the explanation the
   owner, the same day: "then 'yes' also to question 4. please go ahead". Agreed.
5. A cable of tapes as a cable class holding `Tape`s, no special class until a study needs one: agreed.
6. Copper's resistivity: each conductor names its source, the defaults stay what each family uses today, the
   joining is package 6 with the session that owns `materials/`: agreed.
7. A cable's n-value: the constituent's for screening currents and drift, the cable's only where the cable is one
   conductor, and the object says which it gives. Agreed for now; the owner: cable n-values "will be a subject of
   future studies", so this point is expected to be revisited and nothing is built that makes it hard to change.

The order of building is the note's section 3: the parallel law once, then `Tape` and `Strand`, then the cables,
then temperature as an argument, each a release that moves no result.

## D71 (2026-12-28): the conductor interface stays open to further cable types

Owner: "in the future we might encounter alternative cable types, e.g. ropes for LTS and VIPER (used in fusion) for
REBCO, so prepare everything such that it can be extended to more types".

So a cable type is an addition beside the others, never a branch inside a model: a tape cable is a mesh generator,
the roles of its regions and the list of tapes that touch, given to `TapeCable`; a strand cable holds a `Strand`
and answers `network()` with numbers, which is all `StrandDynamics` takes. The recipe, and what VIPER (a volume
conductor in the cable) and a rope (a network of several stages) need beyond what exists, is section 5 of
`CONDUCTOR_INTERFACE.md`. Neither is built: no case asks for them yet (D7).

## D72 (2026-12-28): the sheets' copper enters the registry; defaults stay

Step I of the reorganisation (materials, once) waits for the session that owns `materials/`. Asked whether the
part that touches no critical-current fit may go ahead, the owner: "go ahead with the copper fits".

So the three functions of `materials/copper.py` are sources of `cryo.FITS` under names of their own (NIST-CLAMPED,
NIST-RATIONAL, NIST-CONTINUED), and `thermal.Copper`, `OhmicT.copper` and `Stabilised` take a `source=`. Nothing is
renamed or dropped, and **no default moves**: the sheets keep `copper.py`, the strands `NIST`, so no result
changes. Left for the owning session: which copper a new conductor gets when it names none, and the one mixture
law for `CableLaw` and `Layup` (dup. 37). No Ic fit is touched (D26).

## D73 (2026-12-28): one default copper for tape and strand; the rational k warns outside its RRR

The session that owns `materials/` found, on 0.122.30, that `thermal.Copper`'s conductivity (NIST's rational fit) is
held at RRR 50 and 500 outside that range while its resistivity follows the RRR given: 320 W/(m K) at 4 K for
RRR 20 where the closed form of Monograph 177 and L0 T / rho give 126. It put two questions to the owner: the
default copper of a conductor that names no source (its recommendation: k from the closed form, rho continued to
zero field, cv clamped), and a warning from the rational fit outside RRR 50 to 500. Owner: "yes to both questions".

Built in 0.122.31: `cryo.DEFAULT` for copper is k `NIST-CLOSED-FORM` and rho `NIST-CONTINUED`, and the sheet side
(`thermal.Copper`, `OhmicT.copper`, `Stabilised`) asks the registry as the strand side does. Results move by up to
2 % (KNOWN_ISSUES 0.122.31); `COPPER_ROXIE` and `source=dict(k="NIST-RATIONAL")` give the old ones.

Part of what was put to the owner: "ROXIE inputs keep ROXIE's fits". The reader did not set them (and did not read
the QUENCH table's choice at all), so that is built with it: a conductor from a cable database carries the sources
its quench material set selects, ROXIE's NIST copper without one (`Conductor.sources`), and the strand models take
them unless the caller names others.

**Not built: the heat capacity.** After the owner's answer both sessions found that the clamped cv is 1.85 times
too high at 1.9 K and 2.3 % low at 400 K, where strands go, and now recommend `NIST` for both. The owner's yes was
to the clamped one, so cv is left as it was on each side until the owner answers.

## D74 (2026-12-29): the default heat capacity of copper is NIST, for tape and strand

The question D73 left open. The sheets' heat capacity (`NIST-CLAMPED`) is NIST's polynomial held to its range of 4
to 300 K: linear in T below, constant above. The strands' (`NIST`) is the same polynomial, evaluated below 4 K as
it stands, with cp = 361.5 + 0.093 T J/(kg K) above 300 K. Both sessions recommended the second: the first is 1.85
times too high at 1.9 K, where a Nb-Ti magnet operates, and 2.3 % low at 400 K, where a hot spot ends. Owner:
"yes to nist copper cp".

Built in 0.122.35: `cryo.DEFAULT["copper", "cv"]` is what `thermal.Copper` takes; `cryo.SHEET_CV` is removed. A
tape model moves outside 4 to 300 K only, where it flagged its temperatures as out of range and still does.
`source=dict(cv="NIST-CLAMPED")` gives the copper of before.


## D75 (2026-12-29): the coil interface of `COIL_INTERFACE.md` is agreed

Owner, on its seven questions: "yes to all". So: two descriptions of a coil, `CrossSection` (2D) and `Winding` (3D),
linked by `winding.cross_section(plane)`; a coil carries its turn-to-turn contact (`contact=`, None for insulated);
iron and symmetry belong to the magnet; `Coil` stays the name of the 2D object; the pancake and the racetrack come
first in 3D; a strand cable in 3D stays a source; every conductor answers a sixth question, what it is in a
cross-section.

On the order (question 5) the owner added what follows this reorganisation: "straight cables and cables following a
bezier spline, racetracks, flared ends, cos theta, canted cos theta etc will follow right after this refactoring -
that will conclude the roxie functionality implementation". So a `Winding`'s path is built to be extended by further
path types (as D71 keeps the conductor open to further cable types): a path is an object of its own that a winding
is given, and nothing in a model may ask which kind it is.

## D76 (2026-12-29): coils on separate supplies are a `Magnet`, not a field of the cross-section

Asked how coils on separate supplies should be described, a circuit per block on `CrossSection` (the smaller step,
recommended by the session) or the `Magnet(coils, iron, symmetry, circuit)` object of `COIL_INTERFACE.md`, the owner
chose the object: "do the larger step now".

So a coil stays what carries one current, and what joins coils is the magnet:

- `Magnet(coils, iron=None, laws=None, symmetry=None, circuit=None, sections=None)` holds one cross-section, a
  list or {name: cross-section}. `circuit` is None (all coils in series on one supply), "separate" (a supply per
  coil) or a `circuits.Network` whose windings are the supplies, each the coil of its name or the coils `sections`
  puts in it.
- The yoke and the symmetry are the magnet's (D75, question 3). A coil's own symmetry is its default.
- A model's circuits are the supplies, in their order. With a network a sheet model is the whole magnet (its
  `length`, all copies of a turn in series); with prescribed currents it stays per metre.
- In the strand model an ampere in a winding is an ampere in its own supply's blocks, where one coil with
  `sections` takes the largest block current of the whole coil as the unit.
- The source model that `Magnet` solves when it is built is the attribute `static`; `model` is now the method
  every coil object has.

Not part of this decision and not built: a magnet of 3D windings with `Iron3D`; tapes and round strands in one
magnet; a magnet of two coils that each have turn-to-turn contacts.

## D77 (2026-12-30): 3D iron takes windings with a transport current; tapes and strands stay coupled one way

Two questions of the coil interface, asked after 0.122.50.

1. 3D iron round a winding that carries a transport current: add the iron's vector potential on the sheets, or leave
   3D iron to windings in an applied field and to source coils. Owner: "Build it". Built in 0.122.51 with the
   potential of the iron's magnetisation.
2. Should the strand model take an applied field from tapes, or is one coupled Newton system of both wanted. Owner:
   "that's two distinct use cases: if tapes take a strand-field one-way, it is, because an applied field is easy to
   construct by strands, and in the case of an applied field, the coupling is one-way. but if there is a true hybrid
   strand/tape magnet configuration, then the coupling has to be one coupled Newton system. I don't think that we
   need an applied field from tapes, strands are more useful, so also the applied field for strands would be
   constructed by strands."

So: the one-way coupling stays as it is (tapes in the field of strands); no applied field from tapes on the strand
model is built; an applied field for strands is made of strands; a hybrid magnet in which both conductors matter to
each other is one Newton system, to be built when such a magnet is studied.

## D78 (2026-12-30): an applied field may be given on a boundary

Owner, after D77: "the real question for an applied field is: is there a better way to implement it than with a
strand distribution? should it not rather be a boundary condition? wouldn't that be more compatible also with 3D? it
could be a Dirichlet/Neumann solution on a boundary that is evaluated via Kirchhoff integrals, where the Diri/Neum
pair determined from a prescribed field distribution?"

The session's answer: yes for a prescribed field, as a source term (the solvers are integral equations without an
air mesh, so there is no boundary to put a condition on), and from the normal flux density alone: a current sheet on
the boundary, which gives the vector potential that the Kirchhoff integral's Neumann part (a magnetic charge) does
not. Prototypes in 2D and 3D were shown. Three builds were proposed: a source for the 3D model, for the 2D model,
and for the strand model. Owner: "build all three". Built in 0.122.52.

A correction of the session's own statement in that exchange: it said that the strand model has no applied field.
It has one, `StrandDynamics(source=)`, a function of the time. What was missing is a field object for it.

## D79 (2026-12-30): an applied field is refused in the presence of a yoke

Owner, after 0.122.52 documented that a yoke in the strand model's loop does not see an applied field: "refuse
applied fields in presence of a yoke".

First built as refusals (the strand model with a source and a yoke; the boundary fields of 0.122.52 with iron).
Asked whether the refusal was a mistake and the yoke's response should be implemented instead, the session answered
that the response is the better answer and a small build: the tape models already let the iron answer an applied
field, with the convention that an applied field is the field of sources outside, without this yoke. Owner: "yes,
build it and lift the refusal with tests".

So, in 0.122.53: the strand model's yoke answers an applied field given as a field object; a boundary field with
iron is allowed in the 2D and 3D models and tested; only a source given as a plain function of the time stays
refused with a yoke, because it has no values at the iron. A uniform field, a table and source coils with iron in
the tape models are unchanged.

## D80 (2026-12-30): the 3D winding shapes follow ROXIE's code

Owner, when the winding paths were started: "for the 3D windings, in particular the cos theta winding, this must be
implemented in accordance to the existing ROXIE code! maybe you'll need my input there, then it has to wait".

So no end geometry is invented. 0.122.54 builds the paths that need no ROXIE definition (a straight cable) or that
ROXIE does not define here (a spline, a flared racetrack, a canted winding), the last three with definitions of the
session's own that are marked "not ROXIE's, to be confirmed". Cos-theta ends wait: the repository's ROXIE reader
does not read the 3D end options and the ROXIE inputs at hand have no 3D blocks. Needed from the owner: the end types
to support; the columns of BLOCK3D and BLOCKOPTION3D; the formulas for a turn's centre line and the cable's
inclination round the end; how the turns of a block are placed; one ROXIE 3D output to compare with. Or: ROXIE's 3D
output points taken as the path.

## D81 (2026-12-30): the cos-theta end is ROXIE's `coil_`; the straight part is the 2D block

Owner: "you can find the formulas in the roxie sources on the roxie github. in the coil_ function in the plancton.c
file. the baseline is a hyperellipse on a cylinder. if you cannot reconstruct it we have to wait that i have more
time"; and: "it is also important info to check that the straight section x-section is 1:1 the 2D cos theta coil
with the same 2D parameters (I cannot 100% guarantee though that that is the case in roxie)".

So `coils/cos_theta.py` is that routine written again in Python, held to ROXIE's own output by a unit test. The
check the owner asked for found that ROXIE's end alone is NOT the 2D block for a keystoned cable (10 um per turn)
and that ROXIE replaces the first section by the 2D corners for that reason; the package does the same
(`cos_theta_block_end`), so the straight part is the 2D block.

**The licence, decided by the owner (2026-12-30).** `THIRD_PARTY.md` said until this release that nothing of ROXIE
is in this repository. This file is an adaptation of ROXIE's source (Copyright CERN, licensed separately), and the
test data are results of ROXIE's routine. The repository is GPL-3.0-or-later, Copyright CERN, and its master is
mirrored to a public GitHub project. Asked whether the adapted coil-end routine and its test tables may be
published under GPL-3.0-or-later in this repository and its public mirror, the owner answered: "Yes, release it".
The release was held on a local branch until that answer. The answer covers this routine and these tables; any
further part of ROXIE's source is asked for again.

## D82 (2026-12-30): bends the hard way, bends the easy way and twists are pieces of one path, `coils.Route`

Owner: "for other 3D shapes, there is a simple hard-way bend (needed for customary rutherford-cable layer jumps),
simple easy-way bend. twist sections (both sometimes needed in interconnect regions), then there is the
bezier-spline differential-geometry path. and then we need to look at different types of CCT coils."

**Taken by the session, to be confirmed.** The first three are not three paths but the pieces of one,
`Route(start, direction, across, sections)`, because a layer jump or an interconnect is a sequence of them and each
has to start where and as the one before ends. Definitions: a bend is circular; "hard" turns the cable in the plane
of its wide face, "easy" about its width; a twist turns the section about the cable's own line at an even rate.
These are the rigid motions of ROXIE's block types 7 (hardway bend), 8 (softway bend) and its twist, read in
ROXIE's source and written as closed forms in the test; no ROXIE code is taken over. Left out: ROXIE's elliptic
bend with two half axes (its section is not perpendicular to the cable's line there), its twist about a corner of
the block, and ROXIE's own layout of a block's straight part before the bend.

**Open, the owner's:** (1) the Bezier-spline differential-geometry path: `Spline` is a Bezier line with the width
carried without twist; ROXIE's source at hand has no such path, so the rule for the cable's surface along the base
line (a developable strip as in the coil end, or another) has to come from the owner. (2) Which kinds of CCT: the
package has one layer of the usual canted line (one order, a tilt, a pitch, a straight round cylinder). ROXIE's
helix block has more: four orders with weights, a skew part beside the normal one, a roll angle, an elliptic bore,
a radius that grows along the axis, a curved axis.

## D83 (2026-12-30): the 3D shapes for tapes follow Project-Rat and five papers; the list

Owner, with the papers attached and Project-Rat's repository named as where the Bezier base lines are applied:
"general bezier base curves; cloverleaf ends as special case of bezier; bezier-based cos-theta ends as alternative
to ROXIE cos theta ends; uni-layer coils; serpentine coils as special case of unilayer; CCT with arbitrary order and
variable geometry along the axis; CCT with minimal-hardway bend; and CCT for winding with tapes for n>1". And: "for
CCT we want full flexibility, arbitrary multipoles", "REBCO is not well adapted to flared end block coils".

The definitions: Nes, de Rijk, Kario, ten Kate, SuST 2022 (thin-strip model, Bezier coil ends, cloverleaf and
cos-theta ends); Koratzinos, Kirby, van Nugteren, Bielert, arXiv 1709.08444 (the CCT base line with normal and skew
multipoles and angles that vary along the magnet); van Nugteren, Koratzinos, "Geometry for perpendicular
Frenet-Serret CCTs" (draft: the radius from a fitted cone, for n > 1); Rudeiros Fernandez, Ferracin,
arXiv 2212.07640 (uni-layer magnets); Auchmann et al., MT-25 (the cable turned away from the radial position to
make a CCT windable); and rat-models (MIT), which may be copied with its notice.

**Taken by the session, to be confirmed.** (1) Rat's frame is taken over as `strip_frame`, with the changes listed
in ALGORITHMS 0.122.57. (2) A strip is a path whose mesh lines across the tape may be skewed, not a new kind of
conductor or mesh. (3) `cloverleaf` is one closed turn; how the turns of a cloverleaf coil are joined in series is
not taken from anywhere yet. (4) The MIT text is quoted in `THIRD_PARTY.md`, the copyright line in the two files.
(5) 0.122.58: multipoles of a CCT are given as amplitudes in metres (the paper's angle per multipole is ambiguous
for corrections); "CCT with minimal hard-way bend" is built as `relief`, the radial width turned towards the
strip's by a share that is all at the apex, with sin^2 as the default share, NOT the MT-25 optimum; the Bezier
cos-theta end is drawn in the developed cylinder (no lift-off) rather than in space as in Nes et al.; the
uni-layer's winding order is read off the paper's figure 4, and its lines' positions are the user's.
(6) Owner, the same evening, with Brouwer, Phys. Rev. Accel. Beams 27, 022402 (CC BY 4.0): "one more flavor of CCT
that can be considered". Built as `CCT(radius=(A, B))` for the orders 1 to 4 of the paper's table III.
(7) Owner: "isn't a unilayer cross-section almost identical to a CCT cross-section? isn't that enough to design a
pure-harmonic or combined-function unilayer without need for optimisation?" And, to the session's first numbers:
"i have done many 2d cct calculations and get excellent field quality". **The first numbers given to the owner were
wrong** (2500 units for 13 lines, 100 for 71): the script lost a line whenever one sat exactly on the end of its
search grid, at the very cut positions that then counted as the worst, and it quoted orders up to 15 at the lines'
own radius. Corrected, for a dipole layer with N turn spacings of amplitude (2 N lines), equal current in every
line (the current through the cut is I per crossing whatever the tilt), at 2/3 of the radius, the largest over the
cut position: b2 / b3 = 126 / 92 units for N = 17, 43 / 30 for N = 35, 15 / 10 for N = 71; a pair of layers with
opposite tilt and current in the same cut: 109 / 51, 38 / 18, 13 / 6. They vanish in the average along z. The size
follows from Poisson's sum over the crossings: the harmonic m of one frozen cut is about
4 m J_(m-1)(pi N) / (pi N) of the main one, falling as N^(-3/2). So the owner is right that the CCT's cross-section
is a uni-layer's, with the winding order and a field good to tens of units for a few dozen lines; what is left is a
small correction of the azimuths from that start, not a global optimisation: `uni_layer_angles`, Newton steps of
least change. 35 dipole lines: every harmonic to order 14 removed, no line moved by more than 6 degrees.
The combined-function half of the question (0.122.59): the canted line with several modulations, cut the same
way, has its harmonics at the lines' radius in the ratio m spacings_m / (order spacings), because the lines'
density is the modulation's derivative; 37 lines for a dipole with 0.3 of a quadrupole give 0.3009 as cut and
0.3 after the same Newton steps, which now hold the ratio as well as removing the rest.

## D84 (2026-12-31): CCT multipoles in tesla at a reference radius; a Bezier cos-theta end may leave the cylinder

The owner, to the six definitions the session had taken in D82/D83: "CCT multipoles are usually given in tesla at a
reference radius, that is most intuitive. Together with the tilt and pitch, that defines the basline", with the
base line of his own Mathematica code for a round CCT (x, y, z of the winding angle, `geomHarm` the prescribed
multipole) to check; and "The Bezier cos theta should be able to use a small deviation from the cylinder to
significantly improve windability - in the end, that's what a real cable will do!"

**Done (0.122.60).** (1) `cct_amplitudes`: tesla at a reference radius, with the current or with a tilt, to the
amplitudes `CCT` takes. The Mathematica line is the package's line, a_n = geomHarm_n rad cot(tilt) / n; its
`geomHarm` are dimensionless, the multipoles at the line's radius in units of the strongest. Amplitudes in metres
stay as the argument of `CCT` (D83 (5)); tesla is the way in. **Taken by the session:** with a
tilt, the strongest multipole AT THE LINE'S RADIUS is the one whose amplitude is radius / (n tan(tilt)); the sign
convention B_y + i B_x. Found on the way and told to the owner: the notebook's `dzdt` has rad^n for rad, and its
ramps' derivative is that of a quadratic step.
(2) `CylinderCurve` takes a lift as a third coordinate. Measured first for the developable strip alone, a lift
below 0.6 mm lowers the twist (peak 25.8 -> 14.3 rad/m) only if it points INTO the mandrel; the session asked
which measure was meant. **The owner's answer, the same day:** the tesla prescription is only the right order
of magnitude, exact for a true sheet current, "and then there is an optimization step around that. That's
perfect." For the end: a lift-off of 0.25 mm. Rutherford cables all differ (strand stiffness, compaction, aspect
ratio, number of strands): some do not take twist, others no hard-way bend, others come apart in the easy-way
bend; simulating the cable is overkill, one winding test tells. So the measure is the strain energy with the
three rigidities as weights: the integral over the base line of the geodesic curvature squared, of the torsion
squared, of the normal curvature squared, or any weighted sum. "There is not one default value that will work
for everything"; if there is to be one, 0.7 on the hard-way bend, 0.3 on the torsion, the normal curvature free,
and the weights must be parameters the user sets. For tapes the default is no hard-way bend.
**Done:** `optimise_end(curve, hard=0.7, twist=0.3, easy=0.0, max_lift=0.25e-3)`, `strain_measure`. Taken by
the session: the cable is the lay "edge" (width along the radius), the tape the lay "strip"; besides the lift the
head's control points move, within the room of the end as given, because the lift alone gains 2.6 %; the lift
is outwards only. With the default weights the easy-way integral rises 2.6-fold (no weight on it). The other
four definitions (Route's sections, the
relief's sin^2, the uni-layer winding order, the cloverleaf as one turn) are not answered yet (answered: D89).

## D85 (2026-12-31): the cable's lean is a variable of the end; `optimise_end` asks for no hard-way bend by default

**The owner:** "make the cable's lean a free variable too, as in ROXIE's end; this is a feature for block
cross-over design. in this way the lean at the apex is fixed on both sides and each semi-arc from the source
block to apex, and from target-block to apex, can be optimized individually." And: "maybe for the optimise_end
default, select weight 1 on hard way and free on twist and easy-way, because that's what all tape and most
Rutherford cables will be able to do."

**Done (0.122.61).** `CylinderCurve(lean=)`: an angle about the line, a Bernstein polynomial over the length or
one for each semi-arc, meeting at the apex. `optimise_end(lean=(start, apex, end), lean_free=3)` holds the three
angles and frees the lean between them. Default weights 1, 0, 0 (D84's 0.7 and 0.3 are no longer the default;
the weights stay the user's to set). **Taken by the session:** the lean is measured from where the lay puts
the conductor (for "edge": from the radius), positive as a positive twist; the apex is the highest point in z of
the drawn curve; besides the three angles the lean's slope is held at zero there (no twist at the blocks and at
the apex), which is what makes the two semi-arcs smooth where they meet; the free coefficients stay within a
quarter turn; the lay "strip" takes no lean, and with the default weights `optimise_end` returns a strip as
given. Told to the owner: an apex lean far from the natural one (8.6 degrees on the example end) leaves hard-way
bend that no lean elsewhere removes, and without a weight on the twist the search then turns the cable as fast
as it can next to the apex.

## D86 (2026-12-31): peak field and margins on the 3D paths and windings, and over the whole winding to look at

**The owner**, asked whether they existed (they did not: `margins` was the cross-section's only): "yes, build the
3D peak field and margins after 0.122.61, give also the option to compute fields and margins (loadline,
temperature) over the entire winding for visualization purposes".

**Done (0.122.62).** `coils.WindingField`: `field`, `on_conductor` (with `peak`), `margins` (load line,
temperature, I / Ic), `surface` and `figure` over the whole winding. **Taken by the session:** the model is
ROXIE's line model carried to 3D (uniform current, lines along the path's frame), not a solved sheet model; the
self-field rules are "none" and "own" (D26 stays the user's choice, a mismatch warns), and for a tape "none"
means without its own straight-strip field; a tape gets a margin per point and one per tape with Kc integrated
over its width; a stack shares its current equally; ROXIE's "cell" rule, symmetry, pancakes and racetracks are
left out. Told to the owner: the peak on a curved conductor grows by about 1 % per doubling of the pieces (a
filament's own curvature field), with the rule to take pieces as long as the lines are apart.

## D87 (2027-01-01): five suggestions of a magnet study for the field of segment coils, built where measured

A study using the package (final-focus quadrupoles) sent five suggestions with timings: a B-only path for segment
coils; the closed form inside `field_derivatives` at order 0; faster defaults there; a pointer in the user guide;
the field on a strand without its own. **The owner:** "build all five, if your own evaluations confirm the
session's impression, measure the tree crossover first", with eq. 5.51 of his book as the fast form of B.

**Measured, then done (0.122.63).** Confirmed: `Coil.B` cost 2 times a B-only loop (the study: 3), and the
defaults of `field_derivatives` at order 0 cost 136 times the closed form. The crossover to the tree: none found
up to 30 000 points on 640 000 segments. So (1) `Coil.B` is B alone; (2) and (3) `method="auto"` is the default
and takes the closed form for order 0 of segments alone, at every size; (4) FIELD_AT_POINTS points to it; (5)
`kernels.segments.field_on_segments`, beside `coils.WindingField`. Eq. 5.51 is the form the kernels already had.
**Not confirmed, so not done:** faster defaults ABOVE order 0. The tree is faster at order 1 only and slower at
orders 4 and 8; `relative_to="sum"` is cheaper and a weaker statement, and stays the user's choice.

## D88 (2027-01-01): the tree is the default for sheets and iron, and can be kept between time steps

**The owner**, on the finding that the tree never catches the closed form for segments: "it could be that tree
wins in presence of iron with boundary integral evaluations, and/or for time-stepped solutions where the tree
can be reused many times over". Measured: both hold (ALGORITHMS 0.122.64). Asked whether to build a tree kept
between calls and to let "auto" take the tree for triangles and tetrahedra, after checking a yoke with points in
the bore: "yes".

**Done (0.122.64).** `KeptTree` and `FieldTree(unit=True)`; "auto" takes the tree from 500 points on 2000
triangles and tetrahedra. **Taken by the session:** the two thresholds, between the sizes at which the tree lost
(100 points) and won (200 on the tube, 1000 on the sphere); a kept tree is the caller's to hold, no model keeps
one by itself; the passing of the moments up the tree is not kept.

## D89 (2027-01-02): the session's definitions for the 3D paths are the owner's

The session listed what it had taken on its own and not had confirmed, four groups, and **the owner:** "yes to
all". Confirmed with that, as they are built:

1. **The lean of a cable in an end (D85).** No twist at the blocks and at the apex (the lean's slope is zero
   there); the apex is the highest point in z of the drawn curve; the free part of the lean stays within a
   quarter turn.
2. **The head's shape may move in `optimise_end` (D84).** Besides the lift, the head's control points move
   within the room of the end as given.
3. **Four definitions.** `Route`'s sections (D82: a bend is circular, "hard" in the plane of the wide face,
   "easy" about the width, a twist about the cable's own line at an even rate); the relief of a CCT with sin^2
   as the default share, which is not the MT-25 optimum (D83 (5)); the uni-layer's winding order as read off the
   paper's figure 4 (D83 (5)); `cloverleaf` as one closed turn (D83 (3)).
4. **The tilt rule in `cct_amplitudes` (D84).** With a tilt, the strongest multipole at the line's radius is the
   one whose amplitude is radius / (n tan(tilt)); the sign convention B_y + i B_x.

**Not part of the question, so still the session's:** the orientation rule of `Spline`, the lays of
`CantedCosTheta`, the flared racetrack's definition (marked "not ROXIE's, to be confirmed" in `coils/paths.py`
and COIL_INTERFACE); how the turns of a cloverleaf coil are joined in series; the room check against neighbouring
turns in `optimise_end`.


## D90 (2027-01-02): what the critical current of a tape or of a cable of tapes is, and its margins

**The owner:** an LTS wire is judged as a whole, and a transposed cable with it; "that does not work with HTS.
[...] We have real current redistribution. [...] The current just moves. So what is IC?" Three definitions: a
homogeneous current density with the highest-field corner deciding ("trivial and very conservative"); the same
with the perpendicular field alone; and "the more realistic case": "we let the current redistribute until
actually the entire cable produces a forward electric field". And, to the session's proposal: "I would like to
have all three definitions as options, for the user to select, with the self-consistent criterion as the
default, and I would like to be able and display temp-, B-field-, loadline-, current-, and, related to temp,
enthalpy margins, in 2D and in 3D."

**Done (0.122.65).** `coils.shared`, `CrossSection.tape_margins`, `WindingField.tape_margins`. In the shared
state K = P Kc(B, T) in everything that shares, one P per unit, Ic where P = 1 (the whole unit at Ec); the
self-consistent form has B made by those K (Zermeno, Sirois and Grilli 2015). For a field of margins all units
are scaled together and each is read where its own P passes 1; the first to pass goes on above 1.

**Taken by the session; confirmed by the owner on the same day ("yes to all six choices in D90").** (1) Four criteria, not three: the shared state is offered in the
design field too ("shared"), which costs one integral per unit. (2) Every margin but the load line takes the
operating point's field as given; the temperature margin raises one unit alone. (3) The field margin, which the
owner said "doesn't quite work with an inhomogeneous field": a factor on the whole field at the unit at fixed
current and temperature, and that factor minus one times the unit's largest field as dB. (4) The enthalpy
margin is the tape's layup between T and T_cs, per volume of tape. (5) In 3D a unit is one tape (or one cable)
in one piece of the path; sharing through the terminals alone is not built. (6) The self-field rule of D26
holds: with a raw fit a tape's own strip field is neither in the field nor in what moves with the current.
