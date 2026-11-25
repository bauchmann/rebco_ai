# Known issues

Per version. Each entry says what goes wrong, how to recognise it, the workaround, and the version that
fixed it. Issues of the old code that the new code still has are carried over here when the module is
ported (see `../dev/MIGRATION_MAP.md`); the parent repo's `CLAUDE.md` lists them.

## 0.1.0 (materials only; no solver yet)

- **The SuperOx fit stops at 85 K.** `SenatoreFit(T > 85)` raises. With `t_high="hold"` it reproduces the old
  code: Ic stays at its 85 K value and does not go to zero at Tc. Do not use that in a quench or thermal run
  without deciding how Ic should approach Tc.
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
