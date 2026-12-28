# Materials: critical-current laws and fits

Choosing, evaluating and fitting the critical current of a tape. How a law becomes a conductor: `CONDUCTORS.md`. The index of the pages is `USAGE.md`.

## Materials (available now)

**Before you fit a dataset or pick a shipped critical-current fit, ask the user: raw or self-field corrected?**
(DECISIONS D26.) Do not choose for them. A raw fit is the measured Ic against the APPLIED field. `Model2D`, and
`Model3D` with `self_field`, add the sheet currents' own field before they evaluate Kc, so a raw fit counts the
self field twice. On the shipped datasets that costs 5-8 % of Ic at zero field, and 3-12 % in the ab peak up to
8 T at 20-40 K (`docs/dev/KC_SELF_FIELD.md`). Shipped: `senatore.superox/ffj(T, self_field="raw" or "corrected")`
(raw is the default, for compatibility) and `pracht.superox/ffj(T, self_field=...)`; the fitters have no default.
How: "Raw or self-field corrected" below.

```python
import numpy as np
from rebco_ai.conductors import sheet
from rebco_ai.materials import critical_current as cc, senatore, thermal

# Ic and n of the SuperOx database tape at 20 K, scaled to a conductor with 250 A at 20 K, 5 T, B perpendicular
fit = senatore.SenatoreFit(T=20.0)
s_T, _, _ = senatore.calibrate_sT(fit, Ic_target=250.0, width=4e-3, B=5.0, theta_deg=0.0)
fit = senatore.SenatoreFit(T=20.0, s_T=s_T)
law = sheet.PowerLawFitN(fit)                     # Kc(B, theta) and n(B, theta) per element
kc = law.kc(np.array([0.5]), np.array([2.0]))     # Bt, Bn in tesla -> A/m

# or the HTS14 benchmark law
law = sheet.PowerLaw(cc.KcFleiter.hts14(T=20.0, layers=15), n=30)  # benchmark set: 20 K only

cu = thermal.Copper(RRR=58)
tape = thermal.Layup([(40e-6, cu), (60e-6, thermal.Hastelloy())])
tape.k(20.0, B=5.0), tape.k_perp(20.0), tape.cv(20.0), tape.h(20.0)

law.info()        # source, validity range and parameters, as the run report prints them
```

**One copper.** A tape and a strand that name no source stand on the same copper (since 0.122.31): thermal
conductivity from the closed form of NIST Monograph 177, which follows any RRR, and a resistivity whose
magnetoresistance goes to zero with the field (`cryo.DEFAULT`). Other sources by name:
`thermal.Copper(RRR, source="NIST")`, `Stabilised(..., source="CUDI")`, `Strand(..., sources=cryo.COPPER_ROXIE)`.
A coil read from a ROXIE file keeps the fits its cable database selects (ROXIE's NIST copper if it selects
none); the sheets' conductivity before 0.122.31 is `source=dict(k="NIST-RATIONAL")` (KNOWN_ISSUES 0.122.31 has
what moved).

Angles: the sheet laws take the field as components, `Bt` in the sheet plane and `Bn` along its normal (the
c-axis). `SenatoreFit.sigma_c` takes the angle from the tape normal; `SenatoreFit.ic` the signed angle with the
tape surface.

### Fitting a dataset

```python
from rebco_ai.materials import rri, fitting, senatore

data = rri.load("23536374")                      # needs: pip install 'rebco_ai[fit]'
fit = fitting.fit_ic(data, verbose=True, self_field="raw")      # about 30 s; self_field has NO default
nfit = fitting.fit_n(data, Tc=88.2, self_field="raw")
fitting.save(fit, "ic.json"); fitting.save(nfit, "n.json")
law = senatore.SenatoreFit(T=20.0, fit_file="ic.json", n_file="n.json")
```

The shipped fits are `senatore.superox(T)` and `senatore.ffj(T)`. Check `fit["rms"]` per temperature before
using a new fit, and compare it with measured points at the fields and angles that matter for the study.

### Raw or self-field corrected (ask the user)

Every fitter (`fit_ic`, `fit_n`, `fit_fleiter`, `fit_pracht`) takes `self_field=` and refuses to run without it
(DECISIONS D26). `"raw"` fits the measured Ic against the APPLIED field. A `SelfFieldCorrection` fits the local
sheet law: the measured bridge, modelled in our 2D solver with its own field, then reproduces the measurement.
Use the corrected law in models with the self field on (every `Model2D`; `Model3D` with `self_field`).

```python
from rebco_ai.materials import fitting, rri, senatore, pracht
from rebco_ai.materials.bridge import Bridge

senatore.ffj(20.0, self_field="corrected")          # shipped corrected fits (Ic and n); "raw" is the default
pracht.ffj(20.0, self_field="raw")                  # the Pracht form, fitted by us, raw or corrected
fit.info()["self_field"]                            # which kind, and for a corrected fit its bridge and round trip

corr = fitting.load_self_field_correction("23536374")        # the shipped correction factors of an RRI set
fitting.fit_fleiter(corr.raw, self_field=corr, dataset="23536374")   # any fitter on the corrected data

# your own dataset: model the measured sample (width in m), about 10-20 min in the background
corr = fitting.correct_self_field(data, Bridge(width=0.5e-3), dataset="mine", verbose=True)
fitting.save(corr.senatore, "ic_sf.json"); corr.to_json("my_correction.json")
fitting.save(fitting.fit_n(data, Tc=88.2, self_field=corr), "n_sf.json")
```

`sheet.self_field_check(law, self_field_on)` returns the mismatch message (a raw fit with the self field on, a
corrected one with it off) or None; `sheet.warn_self_field` issues it as a `SelfFieldMismatchWarning`. The
solvers do not call it yet. What the correction assumes, and why Kc at zero LOCAL field is the law's form and
not the data's: `docs/dev/KC_SELF_FIELD.md`.

## The Fleiter law, for codes that accept nothing else

```python
from rebco_ai.materials import critical_current as cc, fitting, rri

cc.KcFleiter.fujikura_2014(T=4.2)          # the original note's fit: Fujikura tape, 4.2-77 K, 0.5-17 T
cc.KcFleiter.hts14(T=20.0)                 # HTS14 benchmark set: a fit to 20 K data ONLY, warns at any other T

fit = fitting.fit_fleiter(rri.load("23536374"), dataset="23536374")   # or your own array: T, B, angle, Ic/w
fit["rms"], fit["rms_by_T"], fit["at_bound"]                           # look at these before using it
fitting.save(fit, "my_fleiter.json")
law = cc.KcFleiter.from_fit("my_fleiter.json", T=30.0)                 # warns outside the fitted T range
law.ic(B, angle_from_surface_deg)                                      # A/cm, same convention as SenatoreFit.ic
```

The law is symmetric in angle and has one irreversibility field per direction. On the two shipped datasets it
fits a single temperature to 4-7 % and all temperatures together to 17-18 % (the Senatore-type fit: 1-10 %).
`fit["p"]` holds the parameters in the note's notation, with alpha in A T/m^2 for the thickness `fit["delta"]`.
As published the law diverges towards zero field: without `Beps` it refuses fields below 0.5 T.

## Critical current at 4.2 K and above 8 T

The RRI datasets stop at 15 K (SuperOx) or 20 K (FFJ) and at 8 T, and the plain fits refuse outside that.

```python
fit = senatore.superox(4.2, extended=True)     # 4.2-85 K; up to 19 T for T <= 40 K, 8 T above
fit.ic(B, angle_from_surface_deg)              # as before
fit.info()["source"]["validity"]               # what is measured and what is borrowed, with the tested error
```

`extended=True` keeps the coefficients fitted to the RRI data and adds what that data cannot say from the
ratios Ic(B)/Ic(8 T) and Ic(4.2 K)/Ic(20 K) of another tape of the same family (Babouche et al. 2026). Hiding
parts of the RRI data and rebuilding them this way gives 5-7 % rms in temperature and 6-11 % in field
(`tests/reference/test_ic_constrained_fit.py`). It is a constrained estimate, not a measurement of this tape:
calibrate the level against your conductor with `calibrate_sT`, and prefer `superox` over `ffj` here.
To extend your own fit with your own ratio table: `fitting.constrain_with_ratios(fit, fitting.RatioData(table))`.
