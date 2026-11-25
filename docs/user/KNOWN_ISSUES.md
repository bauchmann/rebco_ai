# Known issues

Per version. Each entry says what goes wrong, how to recognise it, the workaround, and the version that
fixed it. Issues of the old code that the new code still has are carried over here when the module is
ported (see `../dev/MIGRATION_MAP.md`); the parent repo's `CLAUDE.md` lists them.

## 0.8.0 (2D solver: Newton-Krylov linear solves)

- **Results changed at the level of the solver tolerance, not beyond.** The Newton systems are now solved by
  GMRES to 1e-6 of their residual instead of by a dense solve. Losses of the PSI stack cases agree with 0.7.0
  to 1e-13 or better and the step sequences are identical, but states are no longer equal bit for bit.
- **Group currents are kept to the solver residual, not exactly.** An iterative update satisfies the current
  constraint to 1e-6 of the residual and the next Newton iteration corrects it. A current that should be zero
  comes out as ~1e-23 A instead of 0; a prescribed 100 A is right to better than 1e-9.
- **`Model2D.krylov["eta"]` must not be loosened.** With 1e-4 or 1e-3 the strained PSI case (E3) rejects
  steps and its loss moves by 4e-5. 1e-6 is the tested value. `budget` (5 to 200 tested) only changes run time.
- **`Model2D.linear = "direct"` is the cross-check, not the fast path**: one dense double-precision solve per
  Newton iteration, 3-5x slower. Use it when a result is in doubt; the two must agree to the Newton tolerance.
- **`Model2D.direct_max` is gone**, and `stats` has new counters: `preconditioners` (single-precision inverses
  built), `direct_solves`, `poor_preconditioners` (inverses rejected because the matrix was too
  ill-conditioned for single precision). `factorisations` is the sum of the O(N^3) operations.
- **Speed above N ~ 1000 is bound by memory traffic** (3.5 N^2 doubles per GMRES iteration); the gain is 3.5-4x
  at N = 2000-4000 against 5.6x at N = 500-1000. Models with iron (HTS14) are not measured: iron is not ported.
- **The first linear solve compiles the assembly kernel** (numba, cached on disk afterwards): 0.4 s, once.
- Fixed from 0.7.0: no speed-up; LAPACK ill-conditioning warnings on case E3 (the new scaling of the Newton
  matrix removes them on both solver paths; a reference test now fails if one appears).

## 0.7.0 (first solver: 2D Cartesian)

- **Only the Cartesian, dense, current-driven core of the 2D solver is ported.** Not yet: axisymmetry, iron,
  circuits with free currents (voltage sources, resistors, diodes), H-matrix compression. `Model2D` has no
  such arguments yet.
- **No speed-up yet.** The port is the old algorithm line for line: same results to the last bit, same run
  time. Every Newton iteration assembles and factorises the dense matrix (2400-6800 factorisations per PSI
  stack run). *Fixed in 0.8.0: 3.2-5.7x faster.*
- **Fully penetrated tapes give ill-conditioned Newton matrices.** PSI case E3 (500 A per tape) raises
  LAPACK's ill-conditioning warning (rcond 1e-16 to 1e-18) on some steps and needs 8.5 Newton iterations per
  step against 3 for E1. The result reproduces the old code, and is within 3 % of GetDP, but the warning is
  real. It shows in the run report. *Since 0.8.0 the warning is gone (better scaling). The 8.5 iterations per
  step are not: intermediate iterates still reach condition numbers of 1e9-1e13, and 2-6 % of the systems are
  solved directly for that reason.*
- **Mesh dependence of case E3 is not settled.** The research code's notes quote 1.186 / 1.203 J/m at
  ne = 200; this code and the old one give 1.145 / 1.164 J/m at ne = 100, a 3.5 % change, where case E1
  changes by 0.6 %. Not investigated.
- **The field of `aext` does not enter Kc.** A model driven through an applied potential with a field-dependent
  critical current sees only its self field (and a uniform `Bext`) in Kc.
- **`harmonics` refuses a model with an applied field**, and a mirror symmetry forces some harmonics to zero.
  The research code's notes state the forced zeros of `quarter_odd` "about the magnet axis" as b2, b4, b6, a3,
  a5. Tested here, that set belongs to `half_odd_x`; with `quarter_odd` and the aperture at the centre only
  a2, a4, a6 survive. Whoever compares harmonics of ROCCO, HTS14 or RS1 should check which symmetry and
  aperture position those models use.

## 0.6.0

- **An editable install reports the version it had when it was installed.** `pip install -e .` is not rerun when
  `pyproject.toml` changes, so `rebco_ai.__version__` can be stale (it said 0.2.0 at 0.5.2). The run report
  reads the source tree's version and says when the two differ; the git commit is the real identity of a run.
- **The run report has no solver-specific content yet** (current distributions, harmonics): there is no solver.
  A report of a 2D cross-section shows it at true aspect ratio, so a thin stack needs zooming.
- **A file larger than 20 MB cannot be embedded** in a report; it is recorded by name, checksum and location.

## 0.5.0

- **`extended=True` is a constrained estimate below 15/20 K and above 8 T, not data of that tape.** The ratios
  come from one full-width tape (FFJ/SuperOx #3155) at five angles, read off a published figure (1-2 %).
  Tested by hiding and rebuilding RRI data: temperature, over 20 K, 5-7 % rms, bias within 6 %, worst point
  18 %; field, 4 to 8 T, 6-11 % rms, bias down to -9 %, worst 24 %. The real steps are 11-16 K and 8 to 19 T.
- **In field the borrowing is no better on average than the fit's own continuation** (it only removes the
  worst outliers). Its value is at 4.2 K, where it halves the error and removes a +10 % bias.
- **At 4.2 K nothing is borrowed below 2 T (15 and 80 degrees), 4 T (90 degrees) or 6-7 T (0 and 7.5 degrees)**:
  the other tape has no data there. Those fields use the dataset's own trend in T, shifted to meet the
  borrowed values. That is the screening-current region; the hidden-data test gives 5-7 % rms there too, but
  over a different temperature interval.
- **Artefact: at 4.2 K in the tape plane the extended fits are not monotonic in field below 6 T**: Ic rises by
  5 % (SuperOx) and 12 % (FFJ) between 1 and 4 T. The zero-field value depends on the angle by +-2 %.
- **The ratio tape is far from the RRI FFJ tape** in level and anisotropy (0.32-0.67 of its lift factor) and
  closer to the SuperOx tape (0.60-1.00). Prefer `superox(T, extended=True)`.
- **n below the dataset's lowest temperature**: the n model's temperature terms are held at that temperature.
- **Above 40 K the extended fits still stop at 8 T**, and they still stop at 4.2 K at the lower end.

## 0.4.0

- **`KcFleiter()` and `KcFleiter.hts14()` are a fit to 20 K data only**, not the original Fleiter-Ballarino fit.
  Up to 0.3.3 the package described them as the note's law with its 4.2-77 K range. Against the dataset they
  were fitted to they are within 8 % at 20 K, 56 % off at 40 K and a factor 3 at 77.5 K. They now warn at any
  other temperature. The note's own parameters are `KcFleiter.fujikura_2014`. Old-code results that used
  `KcFleiter` away from 20 K (its default there was the same set) are affected.
- **The published Fleiter law has no low-field repair.** `fujikura_2014` and fits made with `Beps=0` refuse
  B < 0.5 T. A screening-current model always has such fields, so it needs `Beps > 0` and `cap=True`, which are
  the benchmark's additions, or a different law.
- **The RRI fits now refuse below their lowest temperature (15 K SuperOx, 20 K FFJ) and above 8 T.** Up to
  0.3.3 they extrapolated silently, and 4.2 K values were always too high: measured by hiding nodes, +4 % over
  10 K and +7 to +8 % over 15 K on average, +12 to +14 % in the ab plane. `extrapolate=True` restores the old
  behaviour and is recorded in `info()`. Since 0.5.0 `extended=True` is the supported way to 4.2 K and 19 T.
- **Thermal laws are held or continued outside 4-300 K (Hastelloy k: 4-200 K), without an error.** Use
  `law.in_range(T)` on the solution. A quench that exceeds 300 K runs on held values.
- **Densities of G-10 (1850), 316 steel (7990) and Kapton (1420 kg/m^3) are handbook values without a cited
  source** in this package; G-10 varies by a few percent between products.
- **The copper resistivity fit is cited only as 'as used in CUDI/STEAM'**; its primary publication has not
  been traced.
- **A Fleiter fit over all temperatures of a dataset is poor** (17-18 % rms on both RRI datasets, 37-43 % at
  77.5 K with Tc0 = 93 K left at the note's value). Check `rms_by_T` and `at_bound` of the fit.

## 0.3.2

- **There is no SST tape law.** Versions 0.3.0 and 0.3.1 shipped `materials/sst.py`; it was withdrawn in 0.3.2
  because it does not rest on a coherent dataset (DECISIONS D11 has the reasons). Do not use those two
  versions for SST conductors. For a generic REBCO tape use the RRI fits (`senatore.superox`, `senatore.ffj`),
  scaled with `s_T`; they are not a description of an SST tape.

## 0.1.0 (materials only; no solver yet)

- **Between 85 K and Tc the SuperOx Ic is an extrapolation.** Ic = Ic(85 K) ((88.2 - T)/3.2)^1.64, zero from
  88.2 K. It passes through the dataset's self-field points at 85 and 87.5 K; in field the same factor is an
  assumption (at 85 K Ic is already below 1 A/cm at 1 T). n is held at its 85 K value, and is 1 from Tc up.
  `t_high="hold"` reproduces the old code, where Ic stayed at its 85 K value and never reached zero.
- **Kc is exactly zero from Tc up.** `PowerLaw.E` divides by Kc: a solver must switch such elements to an
  ohmic or copper-parallel law (`PowerLawCu`) before they reach Tc.
- **Between the fit's temperature nodes ln Ic is interpolated linearly**, which is low where Ic(T) falls
  steeply: at 82.5 K and self field the fit gives 202 A/cm against 234 measured (-14 %).
- **`sigma_c` and the sheet laws take an unsigned field angle, but a single tape is not mirror symmetric.**
  Its ab peak is tilted, so the two mirror orientations differ: 12 % at 15 K, 1 T, 45° for the SuperOx tape.
  With `f2f=False` one orientation is used everywhere (the dataset's 180° − θ); `f2f=True` gives the mean,
  exact for face-to-face pairs. A model in which the orientation of single tapes matters must use
  `sigma_c_signed`. This is inherited from the old code and applies to every 2D model built on `KcFromFit`.
- **Both RRI fits are extrapolations at 4.2 K**: 11 K below the SuperOx data, 16 K below the FFJ data.
- **The FFJ tape is the database's 'best ever' sample** (Ic/w 9190 A/cm at 20 K self field). Scale it.
- **The same fit is weaker at 75-85 K**: rms residual 8-10 % in ln Ic, against 1.4-4 % at 15-70 K.
- **Below 15 K and above 8 T the fit extrapolates** (log-rate in T; power law in B with a minimum slope).
  4.2 K values are an extrapolation over 11 K. Calibrate with `calibrate_sT` against a measured point.
- **The fitted n** comes from one sample and is clipped to [3, 60] in `PowerLawFitN`; check `n_clipped`.
  Use tape n for field drift, never cable n.
- **`KcFleiter` needs its low-field repair** (`Beps = 0.6`, `cap=True`, the defaults). Without it the c-axis
  term diverges below ~1 T.
- **Hastelloy k was an unsourced ramp** (0.1 T W/mK below 30 K), half the measured value at 20 K and 30-45 % low
  up to 200 K. Fixed in 0.3.3: measured values of Lu et al. (2008), 4-200 K, ±20 %. Above 200 K the 200 K value
  is held, because there is no measurement.
- **Copper k is clamped to RRR 50-500 and 4-300 K.** A stabiliser with RRR 30 gets the RRR 50 curve.
- **Densities of G-10, 316 and Kapton are assumed**, not from NIST.

## 0.0.1
- Scaffold only. No solver is available yet.
