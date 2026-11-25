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

## Run reports

Every computation writes one HTML file that opens offline and contains what is needed to understand and rerun
it (`DOCUMENTATION_STANDARD.md`). A driver fills it like this; `examples/hot_spot_report.py` is a complete one.

```python
from rebco_ai.report import RunReport, load, extract_files

with RunReport("my_run", purpose="one sentence: what and why", path="runs/my_run.html") as rep:
    rep.add_inputs(dict(I_max=1000.0, ramp_rate=100.0))      # as USED, after defaults and unit conversion
    rep.attach_file("coil.geo")                               # embedded in the report; the driver script is automatic
    rep.add_geometry_2d({"tapes": segments}, params=geom)     # or add_mesh_3d(nodes, triangles)
    rep.add_material(fit, role="REBCO critical current")      # plots Ic(B), Ic(angle), n; prints source and range
    rep.add_material(thermal.Copper(100), role="stabiliser", T=(4, 300))
    rep.add_excitation(t, {"I (A)": current})
    rep.add_solver_settings(settings)
    for step in steps:
        ...
        rep.count(steps=1, newton=its)
        rep.checkpoint()                                      # now and then: a killed run then leaves a report
    rep.add_result("Loss", t, {"Q (J/m)": Q}, xlabel="t (s)")
    rep.add_scalar("loss per cycle", Q_cycle, "J/m")
    rep.add_data_file("runs/my_run.npz", where="/eos/.../my_run.npz")

record = load("runs/my_run.html")             # everything in the report, as a dict
extract_files("runs/my_run.html", "rerun/")   # the embedded input files and driver, checksums verified
```

Captured without being asked: date, user, host, OS, CPU, cores, memory, GPU, thread settings, BLAS; versions of
Python and the numerical packages; the git commit of `rebco_ai` and of the driver's own repository, with the
diff if either had uncommitted changes; wall and CPU time, peak memory; every warning raised. The file is
written also when the run fails. A section that received nothing is marked MISSING. Size: about 5 MB, of which
4.7 MB is the plotting library, so that the file needs no network.

## A 2D screening-current model

```python
import numpy as np
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials import senatore, sheet
from rebco_ai.report import RunReport

fit = senatore.superox(20.0, n_layers=1)
law = sheet.PowerLawFitN(fit)                       # Kc(B, angle) and n(B, angle) from the fit
tapes = [Sheet((x, -2e-3), (x, 2e-3), law, group=k, ne=60, grade=0.7, tag=f"tape {k}") for k, x in enumerate((0.0, 1e-4))]
model = Model2D(tapes, groups=[dict(circuit=0, weight=0.5)] * 2)          # two insulated tapes sharing the current
current = lambda t: np.array([min(t, 10.0) * 20.0])                     # A, per circuit

with RunReport("two_tapes", purpose="ramp to 200 A and hold", path="runs/two_tapes.html") as rep:
    out = model.run(current, t_end=60.0, breakpoints=[10.0], record=[10.0, 60.0], dI_max=2.0, dt_max=10.0, report=rep)
out[-1]["Qtr"], out[-1]["I"], model.moment(out[-1]["x"])
```

- A sheet is a straight line of elements; `group` says which tapes are joined at their ends (one group) or
  insulated (one group each); `weight` is the share of the circuit current a group carries.
- `record` and `breakpoints` are times the steps land on. Record corners, not a dense grid: every record time
  pins the step size. On a ramp `dI_max` sets the cost; on a plateau the step grows up to `dt_max`.
- `Q` is implicit Euler's own loss book, `Qtr` the trapezoid one. Quote `Qtr`. Quote a cycle loss from a
  settled cycle, never from the first.
- Symmetry: `images=Images.quarter_odd()` and the like. It forces some field harmonics to zero whatever the
  conductor does (`Model2D.harmonics` lists which).
- The ready-made benchmark: `rebco_ai.benchmarks.psi_stack.run(ne=100, circuit="INS")`.
- Linear solver: nothing to set. To cross-check a result, set `model.linear = "direct"` before `run` (a dense
  double-precision solve per Newton iteration, 3-5x slower); the two must agree to the Newton tolerance.
  `model.stats` counts the work; `direct_solves` and `poor_preconditioners` above a few percent of
  `linear_solves` mean the run passes through ill-conditioned states (currents far above Ic).
