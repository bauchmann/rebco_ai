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
law = sheet.PowerLaw(cc.KcFleiter(T=20.0, layers=15), n=30)

cu = thermal.Copper(RRR=58)
tape = thermal.Layup([(40e-6, cu), (60e-6, thermal.Hastelloy())])
tape.k(20.0, B=5.0), tape.k_perp(20.0), tape.cv(20.0), tape.h(20.0)

law.info()        # source, validity range and parameters, as the run report prints them
```

Angles: the sheet laws take the field as components, `Bt` in the sheet plane and `Bn` along its normal (the
c-axis). `SenatoreFit.sigma_c` takes the angle from the tape normal; `SenatoreFit.ic` the signed angle with the
tape surface.
