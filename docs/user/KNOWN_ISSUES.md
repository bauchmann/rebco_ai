# Known issues

Per version. Each entry says what goes wrong, how to recognise it, the workaround, and the version that
fixed it. Issues of the old code that the new code still has are carried over here when the module is
ported (see `../dev/MIGRATION_MAP.md`); the parent repo's `CLAUDE.md` lists them.

## 0.3.0 (SST tape law)

- **The SST law is not usable in field above 55 K.** The paper has no data there; the estimate inherited from
  the old code continues a power law in (Tc − T) and has no irreversibility line. At 77.5 K it gives
  Ic(1 T perpendicular)/Ic(self field) = 0.93, and 0.34 at 5 T, where the two measured RRI tapes have 0.13-0.15
  and 0.006-0.007. `SSTFit` and `sst.kc_table` warn above 55 K. Use it there at self field only. A quench
  model that takes this law through 55-93 K in field gets a current-sharing temperature that is far too high.
- **Its zero-field lift at 77 K is 0.988, not 1** (linear interpolation between the 75 and 80 K table nodes),
  and between 92 K and Tc = 93 K the 92 K value is held before dropping to zero.
- **At 55 K below 1 T the field dependence is borrowed from the 40 K curve** (the paper's full-width data
  stop at 40 K), so it is weaker than at 40 K, the reverse of the real trend.
- **The SST law sits on the microbridge level, 15-20 % above the paper's own full-width tape at 4.2 K**
  (4-10 % at 80°, 16-24 % at 90°, 12-31 % at 0°; at 20 K 29-38 % at 80°). Scaling by Ic(77 K, s.f.) alone
  does not remove this; use `s_T` if the conductor was characterised at full width.
- **The SST law is symmetric in angle and has no n-value.** Use a constant n.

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
- **Hastelloy k is literature level** (0.1 T W/mK below 30 K). It only matters through a tape's thickness.
- **Copper k is clamped to RRR 50-500 and 4-300 K.** A stabiliser with RRR 30 gets the RRR 50 curve.
- **Densities of G-10, 316 and Kapton are assumed**, not from NIST.

## 0.0.1
- Scaffold only. No solver is available yet.
