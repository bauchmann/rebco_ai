# Usage

To be written as the first solver is ported. It will cover:

- installation (Mac, lxplus with the LCG view, a GPU node);
- the structure of a study: geometry → conductor and material laws → excitation → solver settings →
  run → report;
- running locally versus submitting to HTCondor;
- where results and reports go, and how to find an old run.

## Materials (available now)

```python
import numpy as np
from rebco_ai.materials import critical_current as cc, sheet, senatore, thermal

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

Angles: the sheet laws take the field as components, `Bt` in the sheet plane and `Bn` along its normal (the
c-axis). `SenatoreFit.sigma_c` takes the angle from the tape normal; `SenatoreFit.ic` the signed angle with the
tape surface.

### Fitting a dataset

```python
from rebco_ai.materials import rri, fitting, senatore

data = rri.load("23536374")                      # needs: pip install 'rebco_ai[fit]'
fit = fitting.fit_ic(data, verbose=True)         # about 30 s
nfit = fitting.fit_n(data, Tc=88.2)
fitting.save(fit, "ic.json"); fitting.save(nfit, "n.json")
law = senatore.SenatoreFit(T=20.0, fit_file="ic.json", n_file="n.json")
```

The shipped fits are `senatore.superox(T)` and `senatore.ffj(T)`. Check `fit["rms"]` per temperature before
using a new fit, and compare it with measured points at the fields and angles that matter for the study.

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
