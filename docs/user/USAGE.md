# Usage

## Using the package from another project

A study or a project of its own (a magnet, the cables: `gitlab.cern.ch/auchmann/rebco_cable`) does not live in
this repository (decisions D7, D24). It installs the package at a version it names, so that every result says which
code produced it:

```bash
pip install "rebco_ai @ git+https://gitlab.cern.ch/auchmann/rebco_ai.git@v0.122.26"
```

(The repository is public: no Kerberos ticket and no CERN account are needed to install it.) Where a study needs
the code as it is being changed, install a checkout instead, `pip install -e <path to the checkout>`;
the run report then records the commit. `python -c "import rebco_ai; print(rebco_ai.__version__)"` says what
is installed; read `KNOWN_ISSUES.md` for that version before trusting a result.

The structure of a study: geometry -> conductor and material laws -> excitation -> solver settings -> run -> run
report (`DOCUMENTATION_STANDARD.md`: a computation without its report is incomplete). The sections below are in
that order per kind of model. What is missing in the package (a formulation, a speed problem, a wrong result) is
reported to this repository's `docs/user/KNOWN_ISSUES.md` and fixed HERE, with a test, not worked around in the
project.

## Running on the cluster (HTCondor at CERN)

Jobs go through a drop box: a folder in YOUR OWN EOS space, which your laptop syncs through CERNBox (or which you
reach on lxplus directly); no login is needed to submit (`docs/dev/CLUSTER.md` has the design and its history).
Every user has their own box and runs the runner under their own CERN account: `python -m rebco_ai.cluster install
--box BOX` puts the runner into the box, you run it once by hand on lxplus (`bash BOX/setup/runner.sh`: the first
pass builds the jobs' Python environment) and add the line it documents to your `acrontab -e`, so that a pass on
lxplus picks jobs up every five minutes. There is no shared box and no default one. This needs a CERN account
with EOS, lxplus and HTCondor; without one, run locally.

```bash
python -m rebco_ai.cluster submit --box BOX --name my_run --cpus 8 --memory 16 --hours 8 --file run.py --file mesh.npz -- python run.py h=5
```

```bash
python -m rebco_ai.cluster status --box BOX
```

- The job runs the package AS IT IS IN THE SUBMITTING CHECKOUT (it is packed with the job), in an environment
  with pinned numpy, scipy and numba. Call `python`, never a console script. Files named with `--file` are in the
  job's working directory; what the job writes into the directory `$REBCO_OUT`, and its output, come back to
  `<box>/results/<job>/` every five minutes while it runs, and `EXIT` (the exit code) at the end.
- `--gpus 1` asks for a GPU and an environment with cupy. The model then needs `compress=dict(device="gpu")` to use
  it (3D sheets and volumes: the far-field products, 28 to 68 % of a run; `KNOWN_ISSUES.md`, 0.55.0). Without a
  GPU that option is an error, not a slow run. The queue for a GPU machine was four hours on the first day.
- Thread counts are set to `--cpus`. **A batch core is about 3.4 times slower than a core of the laptop** for this
  code (`docs/dev/PERFORMANCE.md`): size `--hours` accordingly.
- From Python: `rebco_ai.cluster.submit(box, ["python", "run.py"], name=..., cpus=..., files=[...])`.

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

## Run reports

Every computation writes one HTML file that opens offline and contains what is needed to understand and rerun
it (`DOCUMENTATION_STANDARD.md`). A driver fills it like this; `examples/hot_spot_report.py` is a complete one.

```python
from rebco_ai.post.report import RunReport, load, extract_files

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

### What a 2D report shows without being asked

Geometry to scale in one figure (conductor, iron with its mesh and boundary), and under the results a map of
|B| with field lines across conductor and iron at up to 12 of the recorded times, with a slider and a play
button; with iron a second map zoomed on the conductor. Heat runs show the temperature at the nodes the same
way. `model.report_options = dict(field_map=True, frames=12, field_map_bounds=None)` changes it;
`rebco_ai.em2d.fieldmap.FieldMap(model).evaluate(x)` gives the arrays behind the picture. The map coarsens its grid
below `n_max` = 150 per side only past `budget` kernel evaluations, by default 3e8 per numba thread (Cartesian) and
3e7 (axisymmetric): a few seconds whatever the thread count (until 0.83.0 a fixed 2e8 and 5e6).

## A 2D screening-current model

```python
import numpy as np
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels.log2d import Images
from rebco_ai.conductors import sheet
from rebco_ai.materials import senatore
from rebco_ai.post.report import RunReport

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
- **Time integration: `scheme="bdf2"`** is second order and the default since 0.38.0 (`run`, `run_circuit`,
  and `Model3D.run`); `"euler"` (implicit Euler, first order) is the scheme of every reference value and
  documented number up to 0.37.0: name it to reproduce one. With BDF2 the step after every breakpoint is
  a twentieth of the nominal one unless `dt_corner` says otherwise (`False`: none; `KNOWN_ISSUES.md`, 0.39.0):
  give only true corners as `breakpoints`. At equal steps BDF2 costs the
  same number of Newton iterations and its loss is closer by a factor of 4 to 20 (14 T block coil with yoke
  and Kc(B), ramp loss at steps of 20 s: -0.1 %, where implicit Euler's two books are -0.9 % and -3.0 %; it
  is closer at 20 s than implicit Euler at 5 s). With
  `"bdf2"`: quote `Qtr` (and `Enet`), never `Q`; `Dnum` is not defined; a thermal model receives the
  trapezoid of the powers; the first step, and the one after every breakpoint or event, is an Euler step.
- **Loss books.** `Q` is the rectangle book (dt x power at the end of the step), `Qtr` the trapezoid book.
  With implicit Euler neither is reliably the closer one (`KNOWN_ISSUES.md`, 0.15.0): where they differ the
  steps are too long for the loss, and their difference is its uncertainty. With `"bdf2"` the check is the
  energy balance, `Wsrctr - (W - W_start) - Qtr` (with a yoke `Wtot` for `W`): the supply's work less what is
  stored and lost. It is not zero, and it falls with the error of the loss.
- **A plateau needs short first steps.** The relaxation after a ramp ends is fastest at its start:
  `run(..., dt_corner=first step)` makes the step after every breakpoint that short, growing by
  `dt_plateau[1]` from there (`dt_plateau[0]` is the first step of the RUN only: without `dt_corner` a plateau
  continues with the ramp's step). With uniform steps the loss of the first second after a ramp was 20 %
  off in every scheme. Quote a cycle loss from a settled cycle, never from the first.
- **And steps that grow slowly, if the plateau's loss is what you quote.** With a power law the power at a
  step's end is n times as sensitive as the state. Measured on a cable's flat-top (the cable project, resolved
  model, 2026-12-10): with a growth of 1.3 the trapezoid book `Qtr` is 2 % low and the rectangle book 10 %
  low; with 1.1, 0.2 % and 4 %; with 1.05 both are within 2.5 % of each other. The balance
  `Wsrctr - (W - W_start)` lies between the two books and is the check. The striated sheet's counterpart is
  `StriatedSheet.relax(per_doubling=16)` (`KNOWN_ISSUES.md`, 0.112.1).
- **Tapes that face each other.** A measured tape is not mirror symmetric in the field angle. With every tape
  a sheet, give neighbours opposite `face` and a signed law:
  `law = PowerLaw(KcFromFit(senatore.superox(T), signed=True), n)`, `Sheet(p1, p2, law, group, face=+1)` and
  `face=-1` for the tape that faces it. Each sheet then sees the fit at its own signed angle. With one sheet
  standing for a pair, use the folded law with `senatore.superox(T, f2f=True)` instead. Laws without a tilt
  (Fleiter, Kim) ignore `face`.
- **With an applied field** (`model.Bext`) the supply's work `Wsrctr` is not the whole input: the field's work on
  the currents is the record's `Wext` (rectangle book only). The check of a settled cycle there is the
  magnetisation loop: the loss per cycle equals `-∮ m dB` with `model.moment(x)` at the record times.
- **Record keys:** `help(Model2D.run)` lists them. (`Enet` is a key of `run_circuit` only.)
- Symmetry: `images=Images.quarter_odd()` and the like. It forces some field harmonics to zero whatever the
  conductor does (`Model2D.harmonics` lists which).
- The ready-made benchmark: `rebco_ai.benchmarks.psi_stack.run(ne=100, circuit="INS")`.
- Linear solver: nothing to set. To cross-check a result, set `model.linear = "direct"` before `run` (a dense
  double-precision solve per Newton iteration, 3-5x slower); the two must agree to the Newton tolerance.
  `model.stats` counts the work; `direct_solves` and `poor_preconditioners` above a few percent of
  `linear_solves` mean the run passes through ill-conditioned states (currents far above Ic).

## The same model in axisymmetry (solenoids, pancakes)

```python
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels.log2d import Images

# x is read as the machine axis z, y as the radius r. A turn wound face-on is a sheet along z at its radius.
turns = [Sheet((0.2e-3, 0.02 + j * 0.15e-3), (4.2e-3, 0.02 + j * 0.15e-3), law, group=j, ne=50, grade=0.7) for j in range(20)]
model = Model2D(turns, groups=[dict(circuit=0, weight=1.0)] * 20, metric="axi", images=Images.half_even_x())
out = model.run(current, t_end=200.0, breakpoints=[100.0], record=[100.0, 200.0], dI_max=5.0, dt_max=50.0, report=rep)

x = out[-1]["x"]
model.bz_axis(x, [0.0, 0.01])                 # T on the axis: what a Hall probe in the bore reads
model.field_at(x, z, r)                       # (Bz, Br) anywhere, the axis included
model.psi_at(x, z, r)                         # r A_theta; its contours are the field lines
model.moment_z(x)                             # A m^2 of the whole magnet
```

`field_at` works in the Cartesian metric too (since 0.83.0): `model.field_at(x, px, py, t=None, iron_state=None)`
gives (Bx, By) in the air, with images, iron and, with `t`, the applied field. In both metrics it, `psi_at` and
the field maps are compiled direct sums over the elements spread over numba's threads (`NUMBA_NUM_THREADS`),
without a points x elements matrix; the cost is points x elements x images kernel evaluations, about 25 core-ns
each in the Cartesian metric and 100 to 250 in the axisymmetric one.

- **Units become totals.** A group voltage `u` is the turn voltage in V (not V/m), `M` is in H, and `Q`, `Qtr`,
  `W`, `Wsrc` are in J for the whole magnet (not J/m). Nothing has to be multiplied by a length.
- **Each turn is a closed ring.** Turns in series are one group each with `weight=1.0`, as above: they carry the
  same current and each returns its own voltage. One group for several turns means they are joined in parallel.
  A finite turn-to-turn contact resistance needs circuits with free currents: next section.
- **Symmetry: a mirror about z = 0 only.** `Images.half_even_x()` for a solenoid about its midplane (model the
  half at z > 0), `Images.half_odd_x()` for two coils in opposition. The axis is not a mirror plane. A sheet
  must not lie in the mirror plane or cross it. Records are for both halves; `u` is the full turn voltage.
- **Applied field:** `model.Bext = lambda t: (Bz, 0.0)` is a uniform axial field; a uniform radial field does not
  exist in axisymmetry and is refused. Anything else enters as a potential, `Model2D(..., aext=f)` with
  `f(t, z, r)` returning A_theta at the element centres, for instance of an outer coil:
  `MU0 * I(t) * ring.ring_a_theta(a, z_coil, r, z)` from `rebco_ai.kernels.ring`.
- **No harmonics.** `harmonics` and `moment` are Cartesian and raise here; the four functions above replace them.
- `metric=Axisymmetric(order=12, graded=False)` (from `rebco_ai.em2d`) integrates every pair of elements at
  the full Gauss order, as the research code did: six times slower to set up, same result to 1e-13.

## Circuits with free currents (contact resistance, discharges, decays)

`Model2D.run` prescribes every circuit current. When a current is a RESULT (a no-insulation winding charging
through its contacts, a coil discharging into a dump resistor, a shorted ring decaying), a circuit network
closes the terminals and `run_circuit` steps field and network together:

```python
from rebco_ai.circuits import TurnLadder, turn_contact_resistance

# every turn its own circuit, as in the model above but with one circuit per group
model = Model2D(turns, [dict(circuit=j, weight=1.0) for j in range(20)], metric="axi", images=Images.half_even_x())
R = turn_contact_resistance(rho_ct=1e-8, width=4e-3, perimeter=2 * np.pi * r_turns)     # Ohm per turn
net = TurnLadder(model.nc, turns=range(20), R=R, mult=2, I_T=lambda t: 300.0 * min(t / 10.0, 1.0))

def open_supply(state):                       # an event: the supply is replaced by a dump resistor
    net.extract(R_ee=2e-4)                    # optionally diode=DiodeString(m, I_s)
    return [300.0]                            # the terminal current, now an unknown, starts from the supply's value

out = model.run_circuit(net, t_end=60.0, breakpoints=[10.0], events={30.0: open_supply}, record=[10.0, 30.0],
                        dt0=1e-2, dt_max=1.0, report=rep)
model.trace["I"], model.trace["IT"], model.trace["U"]     # turn currents, terminal current and voltage per step
model.last["Enet"]                                        # J dissipated in contacts, dump resistor, diodes
```

- **Networks** (`rebco_ai.circuits`): `TurnLadder` (turn-level ladder of a metal- or no-insulation winding:
  each turn shunted by its contact, V_k = R_k (I_T - I_k); terminal driven by a supply or closed through a
  resistor and a diode string), `Diagonal` (independent rows alpha V + beta I + gamma = 0 per circuit: a short
  is `(1, 0, 0)`, a resistor `(1, R, 0)`). Your own network is a class with `free`, `nz` and
  `rows(t, dt, V, I, z, z_old)` returning the residual rows and their three Jacobians.
- **A finite contact resistance needs a turn length.** In the axisymmetric metric the perimeter is
  2 pi r. In the Cartesian metric the model is per unit length and has no equation a contact resistance
  could enter, unless the turn length is lumped: `groups=[dict(circuit=k, weight=1.0, ell=P_k), ...]` makes the
  circuit voltage `ell` times the voltage per length (with the return leg as a mirror image, `ell` is the
  length of the whole turn, both legs). `model.Llump` (H, circuits x circuits) adds a lumped inductance, for
  coil ends or leads.
- **Books are totals of the network**: the modelled circuits times `net.mult` (2 when the model is one of two
  identical pancakes in series). `Qtr` and `Enet` are trapezoid books, `Q` Euler's own; where the two differ
  the steps are too long for the loss. Switch a supply off through `events=`, not by a terminal current that
  jumps: the trapezoid books need the power after the switch.
- **Contact heat.** With `thermal=` (section "Quench in 2D") the Joule heat of the ladder's contacts,
  R_k (I_T - I_k)^2, warms the turns: by default each contact the turn it shunts (`contact_heat="turn"`;
  `"split"`: half into that turn and half into the next one of `turns`, which then must be in winding order,
  and whose two end turns then get a half and one and a half contacts; `None`: nowhere; an array of shares
  (turns x circuits) for anything else). `thermal.energy["network"]` is the heat that arrived (one copy of
  the circuits).
- **Contact resistance that follows the temperature.** Give `R` as a function of the contacts' temperatures:
  `R = turn_contact_resistance(lambda T: rho_metal(T) * d, width, perimeter)` for a contact that is a layer
  of metal of thickness d, then `TurnLadder(nc, turns, R, T0=20.0, ...)`. With `thermal=` each contact has
  the temperature of the turn it heats, at the new time level like the conductor's own laws; without, it
  stays at `T0`. No resistivity law for contacts is shipped: it is yours to supply.
- **`scheme="bdf2"`** as in `run`: second order, same cost per step. On a discharge switched by an event,
  steps growing by 1.3 from 5 ms: heat within 4.6 % of the released energy where implicit Euler's two books
  are -12.7 % and +17.3 %.
- **Steps**: `dt0` after every breakpoint or event, growing by `growth` (1.3) to `dt_max` (a number or a
  function of t); halved when Newton fails. `lte=dict(rtol=1e-3)` chooses them by the error instead, which is
  the better choice for a decay with several time constants.
- **Continue from a ramp**: `model.run(...)` then `model.run_circuit(net, t_end, t_start=..., state=model.last)`.
- One step at a time: `model.step_net(...)`, or `model.step_circ(...)` for `Diagonal` rows.
- Example with its report: `examples/ni_pancake_discharge_report.py`.

## Heat conduction in 2D (Cartesian and axisymmetric)

```python
from rebco_ai.materials import thermal
from rebco_ai.thermal import Block, HeatModel, Interface, Robin, axi_width, edge_edge, mesh

tape = thermal.Layup([(20e-6, thermal.Copper(50.0)), (50e-6, thermal.Hastelloy())])
pa, ea = mesh.line((0.0, 0.0200), (4e-3, 0.0200), 24)            # two turns seen edge-on: lines along z at their radius
pb, eb = mesh.line((0.0, 0.02015), (4e-3, 0.02015), 24)
p, eb = np.vstack([pa, pb]), eb + len(pa)
pairs = edge_edge(p, ea, eb, gap=0.2e-3)                         # the two lines face each other
kapton = Interface(pairs, layer=(80e-6, thermal.Kapton()), n_layer=4, width=axi_width(pairs, p))
model = HeatModel(p, [Block(ea, tape, weight=tape.t, axisym=True), Block(eb, tape, weight=tape.t, axisym=True)],
                  interfaces=[kapton], robin=[Robin(nodes, areas, h=2000.0, T_ext=20.0)])
F = model.blocks[0].load(P_e, model.N)                           # W per element -> nodal load
T = model.run(np.full(model.N, 20.0), t_end=0.5, dt0=1e-4, dT_max=1.0, F_of_t=lambda t0, t1: F, report=rep)
model.energy                                                     # stored, source, robin, dirichlet, residual (J)
```

- **Blocks and weights.** A block is a set of lines, triangles (or tetrahedra) with one material law and a
  weight that makes the element measure a volume. 2D Cartesian: triangles `weight=depth` (1 gives W/m and J/m),
  a tape seen edge-on is a line block with `weight=thickness * depth`. Axisymmetric (`axisym=True`, coordinates
  (z, r)): triangles 1, lines the thickness; the circumference is applied for you and results are totals.
  Blocks that share nodes share temperatures. `axis=` gives a direction per element along which `law.k_perp`
  applies (the through-thickness direction of a `Layup`).
- **Insulation between non-matching meshes** is an `Interface` built from `edge_edge` pairs: `h=` a conductance
  per area (a number or a function of T, for instance `thermal.contact_conductance_wf(rho_ct)` from a measured
  contact resistivity), or `layer=(thickness, law)`. `width` is the depth of a Cartesian model and
  `axi_width(pairs, p)` in axisymmetry. `n_layer > 1` resolves the layer through its thickness; do that when
  its diffusion time t^2 cv / k is not short against what you look at (KNOWN_ISSUES 0.11.0 has numbers).
  Choose the `gap` of `edge_edge` above the layer thickness and below the distance to the next-nearest edge.
- **Boundary conditions**: adiabatic by default; `Robin(nodes, areas, h, T_ext)` with `mesh.edge_areas(p, edges,
  axisym=...)` for the areas; held nodes through `fixed=` and `T_fixed_of_t=`.
- **Sources**: `F_of_t(t0, t1)` returns the nodal load in W averaged over the step; `qfun(T)` a
  temperature-dependent one with its derivative. `Block.load` shares an element's power out to its nodes with
  the same shares as the heat capacity; do not split it equally yourself in axisymmetry.
- **Steps**: redone at half length when a node moves more than `dT_max`, growing otherwise; or
  `lte=dict(rtol, atol)`. One step: `model.step(T, dt, F=...)`.
- **Energy** is booked from the enthalpy: `stored = source - robin + dirichlet + residual` holds to rounding,
  and `residual` (what Newton left) should be negligible.
- Not yet: coupling to `Model2D` in one time loop (a quench). The pieces exist on both sides: `Model2D.T` takes
  a temperature per element, and the loss per element goes into `Block.load`.
- Example with its report: `examples/pancake_heat_pulse_report.py`. `mesh.line` with the `ne` and `grade` of an
  `em2d.Sheet` gives the same elements as the electromagnetic model.

## A coil as a source: the field of prescribed currents, with or without iron (2D, 0.97.0)

For a field map, harmonics or field derivatives of a magnet whose currents are given (no screening currents, no
time stepping), build the model as a source only: no conductor law, no inductance matrix.

```python
from rebco_ai.em2d import Model2D, Sheet

sheets = [Sheet((z0, r), (z1, r), None, group=0, ne=200) for r in radii]            # the winding as current sheets
model = Model2D(sheets, [dict(circuit=0, weight=1.0)], metric="axi", iron=iron, source_only=True)
x = model.uniform_state([I])                    # uniform current density; the group's current shared by its sheets
st = model.iron_state(x)                         # the iron's nonlinear solve, once
Bz, Br = model.field_at(x, z, r, iron_state=st)  # points in the air
d = model.field_derivatives(x, z_axis, 0 * z_axis, order=8, iron_state=st)
```

The numbers are those of the full model. `run` and `step` raise on it. What the set-up still costs is the iron's
(KNOWN_ISSUES 0.97.0). Several yoke pieces: `IronMesh.merge` (0.92.0); pieces that TOUCH are one body and need `merge(..., weld=True)` (0.115.3; without it they are refused, and before that they gave a wrong field silently).

## Iron (nonlinear, both metrics)

```python
from rebco_ai.em2d.iron import Iron, IronMesh, axi_torus_mesh, disc_mesh
from rebco_ai.materials.bh import BHCurve

bh = BHCurve.from_file("my_steel.txt", pack=0.985, source="supplier data sheet ...")   # two columns: B (T), H (A/m)
bh = BHCurve(B, H, pack=0.985, source="supplier data sheet ...")   # the same from arrays (pack= since 0.94.0)
mesh = IronMesh(p, tri, iface, dir_nodes)                           # or IronMesh.from_gmsh(...), or a structured mesh
model = Model2D(sheets, groups, images=Images.quarter_odd(), iron=Iron(mesh, bh), aperture=dict(...))
out = model.run(current, t_end, ...)                                 # unchanged
out[-1]["C"]                         # harmonics now include the iron's field
out[-1]["Wtot"]                      # magnetic energy including the iron (J/m; J in axisymmetry)
st = model.iron_state(out[-1]["x"])  # the iron's state for any recorded x: it has no memory
np.sqrt(st["b2"])                    # |B| per iron triangle; model.iron.B_points(st, px, py): its field in the air
```

A magnet with a sector symmetry (a quadrupole: `Images.sector(4)`, a sextupole: `Images.sector(6)`) with its yoke
as one sector:

```python
from rebco_ai.em2d.iron import IronMesh, sector_mesh
mesh = IronMesh(p, tri, iface, cut=(nodes_on_one_cut_face, nodes_on_the_other))    # from any mesher; the faces need not match
mesh = sector_mesh(R_in, R, np.pi / 2, nr=8, nt=12)                                # or a structured sector of a ring
model = Model2D(sheets, groups, images=Images.sector(4), iron=Iron(mesh, bh), aperture=dict(...))
```

With `Images.sector(4, mirror=+1)` the model is half a sector and its straight faces are mirror lines: hold the
nodes of the one on which the potential is odd (`dir_nodes`), no `cut` (`KNOWN_ISSUES.md`, 0.52.0).

- **What is meshed.** Only the iron (triangles). The air is not: the iron couples to the sheets through boundary
  elements on its surface. `interface_edges` are the edges of the iron's boundary that face air, `held_nodes` the
  nodes where the potential is zero by symmetry (on a mirror line across which the current changes sign). A
  mirror line across which the current keeps its sign needs nothing: no interface edges, no held nodes.
- **Axisymmetric:** `Iron(mesh, bh, metric="axi")` with the mesh in (z, r). Nodes on the axis are held (psi = 0
  there); `axi_ball_mesh` does it for you. `bz_axis`, `field_at` and `psi_at` include the iron.
- **Meshes without a mesh generator:** `disc_mesh` (CARTESIAN: a disc or a ring in the x-y plane), `axi_torus_mesh`
  (AXISYMMETRIC: a ring of rectangular section, entirely at r > 0), `axi_ball_mesh` (axisymmetric: a ball on the
  axis); several pieces: `IronMesh.merge` (touching pieces of different material: `weld=True`, the same nodes along the shared face). Anything else: build it with gmsh and call `IronMesh.from_gmsh(surface_tag,
  interface_curve_tags, held_curve_tags)`, or pass arrays: `IronMesh(p, tri, iface, dir_nodes)` with the nodes `p`
  (N, 2), in the axisymmetric metric as (z, r); the triangles `tri` (Nt, 3); the boundary edges towards the air
  `iface` (Nb, 2) as node pairs in any orientation; the held nodes `dir_nodes`.
- **Iron that touches the axis** (a solid plate, a plug): there is no helper for it yet. In your own arrays the
  nodes on the axis are passed as `dir_nodes`, and the edges ON the axis are not interface edges; `axi_ball_mesh`
  is the worked case to copy from.
- **The B-H curve is yours.** None is shipped. `BHCurve(B, H, source=...)`, `BHCurve.from_file(...)`,
  `BHCurve.linear(mu_r)`. `pack` folds a lamination packing factor into the curve. Give the table up to the
  fields of the run: above its last point the curve is not on the slope of free space (KNOWN_ISSUES 0.115.0).
- **Iron in plates or rods, with the flux not along them** (0.115.0): the packing factor is right only ALONG
  the iron. Use a homogenised law, in `Iron` and in `Iron3D` alike:

  ```python
  from rebco_ai.materials.bh import AnisotropicBH, BHCurve, LaminatedBH
  solid = BHCurve(B, H, source="...")                                   # the SOLID iron: no pack=
  plates = LaminatedBH(solid, 0.78, normal=(0, 0, 1))                   # plates stacked along z, 78 % iron
  towers = AnisotropicBH.rods(solid, 0.5, axis={"from_point": (0, 0, 0)})   # rods that point at the origin
  iron = Iron3D(p, tet, {0: plates, 1: towers, 2: solid}, region=region)    # a law per region
  ```

  The axis or normal is a vector, a function `X (n, d) -> (n, d)`, or `{"from_point": x0}`, in the model's
  coordinates; in 2D it lies in the model plane, (x, y) or (z, r), so plates stacked along the axis of an
  axisymmetric model are `normal=(1, 0)`. Iron organised along the direction out of a 2D model's plane is
  isotropic in the plane: a plain `BHCurve` with `pack=`. What the laws leave out, and how far the isotropic
  packing factor is off across plates (62 %): KNOWN_ISSUES 0.115.0.
- **The applied field reaches the iron** (`Bext`, `aext`). With one, `field_at` needs the time `t`.
- **Many points** (0.116.0): `field_at`, `psi_at` and field maps cluster the points from 20 000 points and 2e7
  pairs up, to `model.post_tol` = 1e-8 of the largest value; `model.post_tol = None` forces the direct sum,
  `1e-6` is faster. A finer map than the default: `FieldMap(model, n_max=..., budget=1e15, budget_axi_iron=1e15)`.
- **No sheet may lie inside the iron**; the model refuses it.
- **Cost.** The iron is solved to convergence at every residual evaluation of the sheet solver. On the 14 T
  block-coil benchmark (4560 unknowns, 1200 iron nodes) that is included in the timings of `PERFORMANCE.md`.
- **A complete model with iron to start from:** `rebco_ai.benchmarks.hts14` (the 14 T block coil):
  `hts14.build(n_lines=3, ne=20)`, `hts14.geometric(model, 27485.0)` for the field of uniform turn currents,
  `hts14.first_ramp(report=rep)` for the screening-current ramp.
- Example with its report: `examples/pancake_in_iron_report.py`.

## Permanent magnets

```python
from rebco_ai.em2d.iron import Iron, IronMesh, PermanentMagnet

mesh = IronMesh(nodes, triangles, interface_edges, held_nodes, region=region_per_triangle)   # or from_gmsh([tag1, tag2, ...], ...)
iron = Iron(mesh, {0: bh_of_the_yoke,                                           # a BHCurve
                   1: PermanentMagnet((0.0, 1.2), mu_r=1.05, source="data sheet ..."),   # Br = (Bx, By) in T; (Bz, Br) in axisymmetry
                   2: PermanentMagnet(lambda x, y: ..., mu_r=1.05)})            # or a direction that varies over the piece
model = Model2D(sheets, groups, iron=iron)
st = model.iron_state(x)
iron.B_points(st, px, py)             # field in the air (magnets and iron; add the sheets' own field)
iron.B_iron(st), iron.H_iron(st)      # B and H per triangle; H = nu (B - Br) in a magnet
iron.magnet_working_point(st)         # per magnet region: B and mu0 H along the magnetisation (min, mean, max)
```

- **A magnet is a region of the iron mesh** with the law `PermanentMagnet`: the recoil line
  B = mu0 mu_r H + Br. Magnets, iron and both together are solved by the same finite elements and boundary
  elements; a mesh of magnets alone needs no iron. Regions are integers per triangle.
- **Check where the magnets work.** The law has no knee: a magnet driven below the knee of its demagnetisation
  curve loses magnetisation in reality and keeps it here. `magnet_working_point` gives mu0 H along the
  magnetisation; compare its lowest value with the knee field of your grade at your temperature. The run
  report prints it.
- **The magnets are static**: their field is there when a run starts, so a conductor without current starts
  without screening currents, as if cooled in the field, and its critical current sees the field from the
  first step. `Iron(..., magnet_scale=lambda t: ...)` ramps every remanence in time instead; that is a magnet
  of adjustable strength, not a magnet that is moved towards the conductor.
- **Energy**: `energy_total` and `Wtot` include the magnets' field energy. The energy of a current in a
  magnet's field is represented half on the sheets and half in the magnet's elements, so energy balances
  with a magnet close to the mesh's accuracy, not to the solver's (`KNOWN_ISSUES.md`, 0.18.0).
- No remanence data is shipped: Br and mu_r are yours, with their source.
- Example with its report: `examples/halbach_tape_report.py` (a tape in a 16-segment Halbach ring).

## 3D: thin sheets as triangulated surfaces (first stage)

```python
import numpy as np
from rebco_ai.em3d import Model3D, rect_mesh, annulus_mesh, SurfaceMesh
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.conductors.sheet import PowerLaw

mesh = rect_mesh(x_nodes, y_nodes, transform=bend)      # or annulus_mesh(r_in, r_out), or SurfaceMesh(nodes, triangles)
model = Model3D(mesh, PowerLaw(KcConst(2e4), n=25))     # the 2D sheet laws; {region: law} for several
out = model.run(lambda t: np.array([0, 0, 0.05 * t]), t_end, record=[...], dt_max=0.02, scheme="bdf2", report=rep)
out[-1]["T"], out[-1]["K"], out[-1]["m"], out[-1]["Qtr"]    # stream function at the nodes (A), |K| per triangle, moment (A m^2), loss (J)
model.hole_currents(out[-1]["x"])                            # net current around each hole (A)
```

- The unknown is a stream function T on the nodes; K = grad T x n. T is zero on the rim of every sheet and one
  unknown per hole (a ring carries a net current, driven by the flux through its hole).
- The applied field is uniform in space, any direction, any waveform. SI units throughout.
- `images=periodic_images(period, K, axis=1)` or `mirror_images("x", signs=[1.0])` (from
  `rebco_ai.linalg.hmat_point`); `rect_mesh(..., periodic=True)` is one period of an endless strip, whose
  second edge is a terminal: `model.run(None, t_end, currents=lambda t: np.array([I(t)]))`.
- A sector of a magnet: `images=sector_images(4)` (a quadrupole: four sectors, the current changing sign from one
  to the next; `sector_images(6)` a sextupole, `sector_images(2)` a dipole, `sector_images(3, antiperiodic=False)`
  three alike), about the z axis through the origin. The mesh is ONE sector; losses, energies and moments are
  that sector's. With a mirror plane inside the sector or a period along the axis:
  `combine_images(sector_images(4), mirror_images("z", signs=[-1.0]))`. Iron in the same sector:
  `Iron3D(..., images=)` with the same list (below). Drive it by `sources=` that have the
  symmetry as a whole (all the coils, with their signs): a uniform field has it only along the axis of a periodic
  sector or across the axis of a dipole, and `run` refuses any other.
- Meander-striated tapes (DTM): `conductors.tape_cables.meander_tape(width, length, centres, wf, amp, pitch, periodic=True)` and
  `meander_pair(..., gap=, parallel="all")` for two tapes face to face (`KNOWN_ISSUES.md`, 0.54.1).
- Cables as objects (0.122.21): `cable = Roebel(Tape(law, width=2e-3), N=5, contact=1e-10)`, likewise `Stack`, `T2`,
  `Helical`, `MeanderPair` (`conductors.tape_cables`); `m = cable.model(images=2)` is the `Model3D` with the cable's
  laws, its contacts between the tapes that touch (`contact=`: ohm m2, `None`: insulated) and its periodic images.
  With a contact the tapes are joined at the ends, so `currents=` has one entry. `cable.info()` goes into a report.
- Cables: `conductors.tape_cables.helical_tapes` (one layer) and `helical_layers(R, pitch, [3, 3, 4], nfil, wf, wg,
  dr=1e-4, parallel="all")` (several layers in one periodic cell, alternating helicity). Every tape is a strand
  with its own current: `currents=lambda t: np.array([...])`, one per strand. `parallel="all"` (or groups of
  tape numbers, or `mesh.joined(...)` on any endless mesh) joins strands at the cable's ends: one voltage per
  period, `currents=` then has one entry per group, and `model.strand_currents(x)` tells how they share it.
  Strands in contact (`contacts=`) must be joined. **A POSITIVE strand current runs towards +z, along
  `info["direction"]`**, in every cable of `conductors.tape_cables`, and towards +y on `rect_mesh(periodic=True)` or
  `(open_ends=True)` (since 0.119.0; up to 0.118.0 the other way: a run of before is the run of now with the
  current's sign turned, `KNOWN_ISSUES.md`, 0.119.0). Both hands alike since 0.118.0: before, joined layers of
  opposite hand carried NO net current.
- **Mesh across the width:** grade it towards the edges for a loss below full penetration,
  `xe = graded_nodes(w, w / 64, 1.4) - w / 2` (`rebco_ai.em3d.mesh`): 12 uniform cells across were 25 % low and 24
  cells 7 % low on a 4 mm tape at 21 mT, where 16 to 20 graded cells are within 1 to 3 %.
- **A flat sheet answers only to the normal component of a uniform field.** Steps are `dt_max` (no `dt_plateau`).
  On a plateau use `StriatedSheet.relax(B, t_end, dt0, per_doubling=8)`: steps that double more often than every
  8 steps book too much loss (+13 % at every 2; `KNOWN_ISSUES.md`, 0.112.1).
- With `groups=` the sheet holds each group's macro current uniform (`ss.within`, 0.114.2); results with
  `groups=` from 0.106.0 to 0.114.1 are 7 to 35 % low in loss. With transport current in a field that does not
  saturate the filaments the sheet's loss is not reliable in any variant (KNOWN_ISSUES 0.114.2), except with
  rows (next point).
- **Transport current at low field: rows** (0.117.0). `from rebco_ai.em3d.tapecell import TapeCell`, then
  `StriatedSheet(model, TapeCell(wf, wg, nfil), info["direction"], Kc, n=n, R_groove=...,
  rows=dict(across=info["across"], width=info["across_width"], station=info["station"]))` on a mesh with one
  column per filament (`helical_tapes(..., nfil=1, wf=W, wg=0.0, cf=nfil)`) or columns that divide every
  filament. The filaments of a station are solved together: within 1 % of the resolved tape where the single
  cells are 3 to 20 % off. Kc given, or the model's law with `Kc=None` (0.117.1); no `groups=`, no `index=`. The cells cost 2 to 5 times the single
  cells' (five to ten filaments); the default without `rows=` is unchanged (`KNOWN_ISSUES.md`, 0.117.0).
  On many layers install CHOLMOD (`rebco_ai[cholmod]`): the preconditioner needs it to stay positive definite on a
  plateau, and GMRES there still costs about twice what single cells cost (`KNOWN_ISSUES.md`, 0.119.1).
  Not for long STRAIGHT tapes stacked closer than about half a filament's period, with or without `rows=`: 2 to 60 %
  high, or no convergence. Two helical layers are within 2.5 %; three at a field near mu0 Kc are 5 % low, not explained. Tapes side by side: take the columns of `striated.rim_columns(wf, wg, nfil)` (as `columns=`),
  without them 3 % low (`KNOWN_ISSUES.md`, 0.117.2).
- On a compressed model the striated sheet takes the cells' normal field from an H-matrix operator
  (`em3d.normal_field.NormalField`, 0.114.0), built at the first step: `ss.normal_field = dict(tol=1e-5, leaf=32)`
  before the first step changes its options, `ss.normal_field = None` gives the field tree back. The build
  takes a minute on a 21-layer cable and is paid once (`ss.stats["normal_field_s"]`, `["normal_field_mb"]`).
  `ss.stats["seconds"]` gives a run's wall time by part (field, inductance, cells, kc, precond, factor; 0.114.1).
- **A striated sheet with transport current** (`StriatedSheet.step(..., I_new=)`, `run(currents=)`) starts each
  step from the old state's tangent answer to the new currents (0.113.0; before, steps failed with "no
  convergence" as the tapes filled). `ss.stats` counts Newton iterations, predictor solves and GMRES iterations;
  set `ss.trace = []` to record every Newton iteration (time, residual before and after, fraction of the
  correction taken) when a step is slow. Columns narrower than a filament need `groups=filament_groups(...)`:
  without them the sheet warns, and its loss is several times too high.
- **The far field of a triangle: six points, exact within two edges** (the default since 0.101.0, DECISIONS D42).
  Results of 3D sheet models computed up to 0.100.1 differ by up to about 1e-3 (a strip's loss in a field ramp:
  8.3e-4), because their operator was that far from the exact one. `Model3D(..., far_points=1)` is the old operator,
  for reproducing such a number; `near_factor=1.0` keeps a tenth of the old near pairs where memory is the limit.
- `Model3D(mesh, law, compress={})` for more than a few thousand triangles. The far field's tolerance is 1e-5
  since 0.69.0 (D37; `compress=dict(tol=1e-7)` for the operator of earlier versions: results differ by 2e-6 or less).
- **Long straight tapes: elements stretched along the tape.** The current changes along a straight tape only
  near its ends, so the mesh may have cells hundreds of times longer than wide in between:
  `ye = graded_nodes(length, width / 12, 1.6)` (cells of a twelfth of the width at the ends, growing by 1.6 per
  cell), `rect_mesh(xe, ye)` per tape, `join_meshes([...])` (`graded_nodes` and `join_meshes` are in
  `rebco_ai.em3d.mesh`), and
  `Model3D(mesh, law, pair_rule="extruded", compress=dict(needle_far=10))`. The extruded rule integrates pairs of
  such needles exactly along their length (the general rules are 6 % off at aspect 100); `needle_far` lets the far
  field take a needle as 10 points along its length, so that only needles that overlap are near. 24 tapes of 14 m
  with 12 elements across are 24 192 triangles: set-up 5 min, operator 0.8 GB, a field ramp in 10 steps 54 s
  (`KNOWN_ISSUES.md`, 0.55.1 and 0.55.2; the set-up's memory peaks at 6 GB there). A field-dependent Kc on needles: the field
  evaluation takes the same needle far field (0.57.0; `field=dict(needle_far=0)` for the old one), 46 s and 0.6 GB more on
  that mesh, the ramp with a Kim law 288 s.
- **Kc(B) on many close layers (a cable): `field=dict(far_points=6, near_factor=1.0)`** (0.66.0). The field
  evaluation stores every pair of triangles closer than `near_factor` longest edges, 4 by default, which on tapes
  50 um apart is thousands of pairs per triangle. With 6 far points per triangle the exact part can end at one
  edge: a tenth of the pairs and of the memory at the same accuracy, an evaluation twice as slow. Add
  `needle_far=10` where there are needle triangles (grooves). Measured errors and limits: KNOWN_ISSUES 0.66.0.
  The same for the inductance since 0.73.0: `compress=dict(far_points=6)` with `Model3D(near_factor=1.0)`
  (`near_factor=2.0` for an operator 400 times closer to the exact one than the default's; KNOWN_ISSUES 0.73.0).
- `model.newton = "pd"` before a run: the hybrid primal-dual Newton, for heavy steps (elements far above Kc)
  and transport current; the default "primal" is as fast or faster elsewhere (`KNOWN_ISSUES.md`, 0.24.0).
  Since 0.55.3 the primal iteration hands a step to it by itself where a bare power-law element starts the
  step above three times its Kc (a Kc lowered under the state: a defect switched on, a Kc set between steps;
  `model.stats["pd_starts"]` counts them, `model.pd_overshoot = None` switches it off). Its knobs, for a study
  of the iteration and not for a run: `pd_threshold` (1.1), `pd_overshoot` (3), `pd_cap` (2), `pd_full` (10),
  `pd_eta` (1e-4); `KNOWN_ISSUES.md`, 0.55.3.
- A law whose Kc depends on B sees the applied field plus the field of the sheet currents (`self_field`, on
  by default for such laws), at the new state of every step (`model.kc_in_newton`, `model.kc_newton_tol = 1e-4`;
  tighten the tolerance where an energy balance is the check; `model.stats["kc_fallbacks"]` counts the steps
  on which that iteration did not converge and Kc was held at the extrapolated state: shorten the steps if they
  are not few). For a fit with a tilted ab peak
  (`KcFromFit(fit, signed=True)`) give `Model3D(tape_direction=info["direction"])`. `model.field_at(x, X)` is the sheet currents' field at points off the sheets;
  records carry `Bself` at the triangles. Accuracy and cost: `KNOWN_ISSUES.md`, 0.26.0.
- A source field that is not uniform: `Model3D(mesh, law, sources=[circular_loop(0.1, center=(0, 0, 0.05))])`
  (from `rebco_ai.kernels.segments`; also `racetrack_rect`, or `Coil(S0, S1, I)` from your own segments) and
  `model.run(None, t_end, source_currents=lambda t: np.array([I(t)]))`. Sources are prescribed currents and
  are not mirrored by `images` (`KNOWN_ISSUES.md`, 0.28.0).
- Resistive contacts between sheets: give every sheet (or face) its own mesh region and pass
  `contacts=[(region_k, region_l, rho_c)]` with rho_c in ohm m^2; the meshes of the two need not match.
  Records then carry the electric potential and the current through each contact (`KNOWN_ISSUES.md`, 0.27.0).
- Contacts on curved faces: `contacts=[dict(regions=(k, l), rho=rho_c, gap=1.5 * layer)]`, with `gap` the
  largest distance along the normal that still counts as facing. A winding against its next wrap:
  `dict(regions=(k, k), rho=rho_c, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)`. A sheet on a curved
  face of the volume conductor: `regions=(k, "volume")` with `gap` (`KNOWN_ISSUES.md`, 0.36.0).
- A strip fed from end to end: `rect_mesh(xe, ye, open_ends=True)` and `model.run(None, t_end, currents=lambda t: np.array([I(t)]))`;
  `record["V"]` is the voltage between the ends. Cheaper than two electrodes (no psi, no V); electrodes are
  for joints, contacts and volumes.
- A terminal that touches a winding over a whole turn through a contact layer:
  `electrodes=[dict(name="in", sheet_triangles=mask_or_indices, rho=1.12e-9), ...]`.
- Spiral racetracks: `coils.windings.racetrack_winding(r_in, straight, pitch, turns, height, n_arc, n_straight, n_z)`,
  as the spiral pancake below with two straights per turn; `info` also has the length along the tape and the
  stretch of the turn per triangle. `benchmarks.racetrack_quench` is a case built on it (charge, heater, quench).
- Going on on another mesh (finer where the hot spots are): build the new model and its heat model, then
  `y = em3d.adapt.state_transfer(model, x, new_model, chart, new_chart)`,
  `em3d.adapt.heat_transfer(thermal, new_thermal, {region: (chart_heat, new_chart_heat)})` and
  `new_model.run(..., t_start=t, x0=y, thermal=new_thermal)`. The charts are (nodes, 2) coordinates in which
  both meshes are flat and lie on each other, the SAME function of position on both.
  `benchmarks.racetrack_quench.refine_at_hot_spots` is the worked case (`KNOWN_ISSUES.md`, 0.110.0).
- **A mesh that follows a front** (0.112.0): `em3d.adapt.run_following(build, t_end, run, k=4, refine=2.0,
  coarsen=1.0, margin=8e-3)`. `build(windows)` is yours: from a list of stretches `(u0, u1, k)` along the tape
  it returns the model, its heat model, their charts and the stations (rows of elements across the tape); `run`
  holds the arguments of `Model3D.run`. The run goes in segments: where the temperature BENDS by more than
  `refine` (in units of `scale`, default 1 K) over a cell of the base mesh, the cells are cut into k, `margin`
  ahead; where it has fallen below `coarsen` they are joined again; the state and the heat are carried at
  every switch. `benchmarks.travelling_front.stage_builder` is the worked case and the template for `build`.
  `Model3D.run(stop=, dt_start=)` are the two hooks underneath. `KNOWN_ISSUES.md`, 0.112.0.
- **Quadrilateral cells instead of triangles** (0.111.0): `em3d.rect_mesh(..., cells="quad")`, and the same
  argument in `spiral_winding`, `racetrack_winding` and `benchmarks.racetrack_quench.build`. The unknowns are
  those of the triangle mesh on the same nodes; everything else (contacts, heat, field, compressed operators,
  `em3d.adapt`) is used as before. Triangles are the default and the better choice wherever the saturated current
  turns across the cells; read `KNOWN_ISSUES.md`, 0.111.0, before choosing.
- Spiral pancakes: `mesh, info = coils.windings.spiral_winding(r_in, pitch, turns, height, n_az, n_z)`, the
  turn-to-turn contact `contacts=[dict(regions=(0, 0), rho=, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)]`.
  In a wound stack set `near_factor=2` (and `field=dict(near_factor=2)`), `compress=dict(pc_factor=0.5)` and
  `model.krylov_compressed["ordering"] = "symmetric"`: `benchmarks.pancake3d.build` is the worked case
  (`KNOWN_ISSUES.md`, 0.40.0).
- Circuits in 3D: `model.run(None, t_end, network=Diagonal({0: (1.0, R_ext, -V0)}, model.nc))` closes circuit 0
  with a voltage source V0 behind R_ext (`from rebco_ai.circuits import Diagonal`; a dump resistor is
  `(1.0, R, 0.0)`, a short `(1.0, 0.0, 0.0)`). The circuits are the terminals, then the electrodes that carry
  a current, then the source coils (`model.circuit_names`); a coil needs its own inductance,
  `Model3D(..., sources=[coil], lumped_inductance=inductance_matrix([coil], gmr))`. To switch during a run,
  run two parts: `network_state=dict(I=...)` and `x0=` continue from the first (`KNOWN_ISSUES.md`, 0.42.0).
- Error-driven steps in 3D: `model.run(B, t_end, breakpoints=[...], lte=1e-3)` (or a dict with `rtol`, `atol`
  per block, `dt_restart`), as in 2D. Worth it where the time scales change during the run, not on a ramp at
  constant rate (`KNOWN_ISSUES.md`, 0.43.0).
- Heat and quench in 3D: the section on quench below.
- Iron, laws with a signed field angle and circuits are there (the sections below and `KNOWN_ISSUES.md`); what is
  missing is listed per version in `KNOWN_ISSUES.md`.
- **Stepping the model yourself.** `run` is the usual way, but a study may need its own loop (another order of
  the updates, a comparison with another code's scheme). These are part of the interface and are kept stable:
  `model.N` (unknowns), `model.nt` (terminals), `model.stats` (counters), `model.update_kc(B, T=None, x=None,
  source_currents=None)` (the critical current in a given field and state), `model.step(x_old, B_old, B_new, dt,
  I_new=None, ...)` (one implicit step: returns the new state and an info with `newton`, `ok`, `s`, `E`),
  `model.K(x)`, `model.energy(x)`, `model.strand_currents(x)`, `model.field_at(...)`,
  `model.self_field_at_centroids(x)`, `model.report_setup(report)`, and since 0.61.0 `model.g(x)`, `model.law(g)`,
  `model.Mv(x)`, `model.b_all`, `model.moment(x)`, `model.moment_periodic(x, axis)`, `model.kc_on(...)`,
  `model.law_on(...)` ("Reduced-order models" below). Names that begin with an underscore are not.
  **`step` does not repeat a step that failed: check `info["ok"]`.** `run` then halves the step (and, with Kc
  inside the Newton iteration, first redoes it with Kc held); a loop of your own has to do the like: a shorter
  step, or the same step again with `model.newton = "pd"`. **Neither is enough for the first step after a field
  reversal at high field** (KNOWN_ISSUES, "`Model3D.step` over a field reversal"): take that interval with
  `model.run(B, t1, t_start=t0, x0=x, scheme="euler", dt_max=t1 - t0, record=[t1])`. (A loop that sets `model.kc` itself between steps
  can leave elements far above their new Kc at the start of a step. No shorter step helps there; since 0.55.3
  `step` takes such a step with the primal-dual iteration by itself.) `update_kc(..., self_field=B)` (0.54.4) takes the
  sheet currents' field where you have it already.
  A change to any of the listed ones is announced in `KNOWN_ISSUES.md` under the version that makes it.

## Reduced-order models of a `Model3D` (0.61.0)

For a model written as x = W q, with the columns of W full states (snapshots' principal directions, a transport
pattern, a unit terminal current), `rebco_ai.em3d.reduced.Projection` makes the small matrices once, and the law
is evaluated on any subset of the triangles:

```python
from rebco_ai.em3d.reduced import Projection

P = Projection(model, W, periodic_axis=2)      # W: (model.N + model.nt, r), or (model.N, r)
P.L, P.b, P.m                                  # (r, r) inductance; (r, 3) flux of a uniform field; (r, 3) moment
el, w = sampled_elements, their_weights        # a hyper-reduction's choice; all triangles: None, None
Bs = P.field(q, el)                            # the reduced state's own field at those centroids
kc = model.kc_on(el, B_applied, self_field=Bs) # Kc there; the model is not changed
E, a, b, e = model.law_on(el, P.g(q, el), kc)  # the law there, with its tangent dE/dg = a I + b e e^T
F, J = P.forces(E, el, w, tangent=(a, b, e))   # W^T F and its Jacobian with respect to q
r = P.L @ (q - q_old) / dt + F + P.b @ (B_new - B_old) / dt     # the reduced equations of an implicit step
```

`P.state(q)` is the full state; the energy is `0.5 * q @ P.L @ q`, the moment `q @ P.m`. A compressed model
projects its inductance by r products and never forms it. These names and array layouts are part of the
interface. The states of a run for the snapshots are the records' `"x"` (unknowns, then terminal currents:
`model.N`, `model.nt`). Limits: KNOWN_ISSUES 0.61.0.

## Coupling time constants: the small-signal frequency response

```python
from rebco_ai.em3d.ac import frequency_response, debye_fit

out = frequency_response(model, np.logspace(2.5, 5.5, 13), B=[0.15e-3, 0.0, 0.0])   # model: a Model3D
Qp, tau = debye_fit([o["f"] for o in out], [o["Q"] for o in out])                    # loss per cycle at the peak, tau
```
Power-law regions are taken as (nearly) perfect conductors, ohmic regions, contacts and a volume as they are.
`benchmarks.scsc` and `docs/dev/profile_3d/scsc.py` use it for a striated cable.

## Eddy currents in a volume conductor

```python
from rebco_ai.em3d.volume import TetMesh, VolumeModel, box_tets
from rebco_ai.kernels.segments import circular_loop

p, t = box_tets(xe, ye, ze, keep=lambda c: ...)            # or nodes and tetrahedra from a mesher
mesh = TetMesh(p, t, rho, holes=[((x, y, z), (0, 0, 1))])  # one hole: a point on its axis and the axis
model = VolumeModel(mesh, sources=[circular_loop(0.1, center=(0, 0, 0.05))], compress=dict(tol=1e-6))
x = model.frequency(50.0, source_currents=[100.0], report=rep)   # complex amplitudes, e^{+i omega t}
P, B = model.power(x), model.field_at(x, points, source_currents=[100.0])
```
In time: `records = model.run(t_end, source_currents=lambda t: np.array([I(t)]), record=[...], rtol=1e-4)`
(variable-step BDF2; give the corners of I(t) as `breakpoints`).
A quantity is `X.real` when the source is at its maximum and `-X.imag` a quarter period later. `compress=None`
holds L as a dense matrix (a few thousand unknowns). What it cannot do yet: `KNOWN_ISSUES.md`, 0.31.0.
`docs/dev/profile_3d/team7.py` runs the TEAM 7 benchmark.

Sheets and a volume conductor together, coupled through the inductance (eddy currents in a copper part next
to a tape; no current passes between the two):

```python
model = Model3D(sheet_mesh, law, volume=TetMesh(p, t, rho), compress=dict(tol=1e-7))
records = model.run(B, t_end, record=[...])        # r["Qtr"] in the sheets, r["Qvtr"] in the volume, r["Jvol"]
```

A tape soldered on a copper block, current fed into the tape and taken out of the block:

```python
model = Model3D(tape_mesh, law, volume=TetMesh(p, t, rho),
                contacts=[(0, "volume", rho_c)],                       # tape region 0 on the block's nearest face
                electrodes=[dict(name="lead", sheet_nodes=lambda p: p[:, 1] < y0),
                            dict(name="ground", volume_nodes=lambda p: p[:, 1] > y1, ground=True)])
records = model.run(None, t_end, electrode_currents=lambda t: np.array([I(t)]), record=[...])
r = records[-1]      # r["electrode_potential"]["lead"], r["contact_net_current"], r["Jvol"], r["Q"], r["Qc"], r["Qv"]
```
Electrodes are ideal (one potential) and current-driven; what is not there yet: `KNOWN_ISSUES.md`, 0.34.0.

## The field and its derivatives to order 8 at points

For field maps, harmonics, tracking codes: B and every spatial derivative of B up to a chosen order at any points,
from everything `field_at` sums (sheet currents with the model's images, a volume conductor, the iron's reaction,
coils, a uniform field). The derivatives are exact ones of the kernels, not differences
(`em3d.derivatives`; DECISIONS D33).

```python
r = model.field_derivatives(x, X, order=8, tol=1e-8, B=B0, source_currents=[I], iron_state=rec["iron"], method="tree")
r.B                      # (n, 3) tesla
r.derivative(2, 0, 1)    # d^3 B / dx^2 dz, (n, 3), T / m^3
r.gradient()             # (n, 3, 3): [p, a, j] = dB_a / dx_j
r.tensor(4)              # (n, 3, 3, 3, 3, 3): the full 4th-derivative tensor (symmetric in the last four)
r.cartesian(), r.indices # every derivative, (n, 3, 165), and the exponents (i, j, k) of each column
r.coef                   # (n, 3, 81): per component the coefficients of the expansion about the point
r.taylor(h)              # the expansion evaluated at x + h
r.valid, r.dmin, r.near  # which orders were given per point; distance to the nearest element (m, and in its sizes)
r.error_bound            # (n, order + 1): the bound of each order's relative error (at most tol where it was reached)
r.cancellation()         # (n, order + 1): how much the elements' contributions cancel in each order
r.residuals()            # div B, curl B and the Laplacian of the returned tensors, per order: round-off
r.report(rep)            # into a run report, with the warning if points were refused
```
`VolumeModel.field_derivatives(x, X, ...)` is the same for a volume conductor alone (complex x gives complex
results); `em3d.derivatives.iron_field_derivatives(iron, state, X, ...)` for the iron's reaction alone; for any
other combination build a `Sources` (`sheet_sources`, `volume_sources`, `iron_sources`, `coil_sources`, `+`) and
call `em3d.derivatives.field_derivatives`.

- **`coef`** holds, per degree n, the 2 n + 1 independent numbers of the n-th derivative tensor (Laplace's equation
  ties the (n + 1)(n + 2) / 2 Cartesian ones together): entries n^2 to (n + 1)^2 - 1, basis `kernels.solid.real_basis`.
  `kernels.solid.cartesian` and `from_cartesian` convert either way.
- **`tol`** is relative to the largest derivative of each order at each point (`relative_to="value"`, the
  default): a first pass finds how much the elements' contributions cancel in every order, a second tightens the
  work where needed. `r.error_bound` (n, order + 1) is the bound reached; `r.info["tolerance_not_reached"]` counts,
  per order, the points where it is above `tol`: an order that vanishes there (odd orders at a centre of symmetry)
  or cancels beyond 1e-13 / tol. `relative_to="sum"` is one pass with `tol` relative to the sum of the
  contributions in absolute value: half the cost, and for a high order near a fine mesh a much weaker statement
  (`r.cancellation()` says by how much, per point and order).
- **A whole conductor is not guarded** (DECISIONS D41): `Sources.add_bands(..., guard=False)` (likewise
  `add_triangles`, `add_tets`) for an element that IS the conductor, e.g. a turn of tape with its prescribed current,
  and in `Model2D` any sheet of one element. Its edges are physical: no order is refused for being near it, only a
  point on it. `r.info["unguarded_elements"]` counts them; `r.near` is the distance in sizes of the nearest
  GUARDED element (inf if there is none).
- **Too near a source: refused, per order.** A point on a sheet, on a segment or inside the conductor has no
  derivatives and is NaN in every order. A point near an element has the derivatives of the DISCRETE current, which
  is constant per triangle and jumps at every mesh edge; the smooth current it stands for has no such jumps. So by
  default **order k is given only from k element sizes** (the longest edge) away from every triangle and
  tetrahedron, and NaN closer, with all higher orders. At that distance order k is within about 1 % of the smooth
  source's on a test sphere; the table is in `KNOWN_ISSUES.md`. `r.valid[:, k]` is the mask, `r.near` the distance
  in element sizes, and a warning (also in the run report) counts the refused points.
  `guard=0` returns the discrete source's own derivatives everywhere off the elements; `guard=g` asks for g k sizes;
  `guard=[...]` gives a distance per order. B itself (order 0) is given at any distance, and is exact there: closer
  to the iron than its elements are large it is more accurate than `Iron3D.field_at`.
- **To trust an 8th derivative near a coil, refine the mesh and compare.** The distance in element sizes is not
  the whole story: at a fixed number of sizes the error grows as the mesh is refined (KNOWN_ISSUES).
- Coils of segments are taken as they are, at any distance. A source that is a table (`FieldTable3D`) has no
  derivatives: an error unless its current is zero. Points inside the iron are not detected (only its surface is
  known here): do not ask for them.
- **Many points, many elements: `method="tree"`.** The default, `method="direct"`, takes every element at every
  point (about 4 microseconds per pair on one core at order 8). The tree takes far elements together as multipoles
  of the cells of a tree, with the same exact treatment of the near ones and the same tolerance statement, and its
  cost per point hardly grows with the number of elements: use it from a few thousand elements. Numbers in
  `PERFORMANCE.md`. `tree=dict(p=16, leaf=16)` are its settings (degree of the multipoles, elements per leaf); they
  change the cost, not the result. The tree is built at every call (it holds the densities): ask for all points of
  a state in one call.
- `far=` takes a far field of your own for point sources (an MLFMM); see the function's text and DECISIONS D33.

### In 2D

```python
r = model.field_derivatives(x, px, py, order=8)      # Model2D, either metric; guard=, t=, iron_state= as in 3D
```
**Cartesian:** exact closed forms, no tolerance (DECISIONS D35). The result is a `FieldDerivatives2D`:

```python
r.coef                   # (n, 9) complex: (B_y + i B_x)(z + dz) = sum_k coef[:, k] dz^k, z = x + i y
r.B                      # (n, 2): Bx, By
r.derivative(2, 1)       # d^3 (Bx, By) / dx^2 dy
r.multipoles(R_ref)      # B_n + i A_n about each point at R_ref, n = 1 ... 9: the convention of model.harmonics
r.taylor(dz), r.valid, r.dmin, r.near, r.cancellation(), r.error_bound
```
The Taylor coefficients ARE the multipoles about the point (about the aperture's centre they are
`model.harmonics`), so a field map with derivatives is a map of local multipoles. Mirror and sector images and
the iron's reaction are included; a uniform `Bext` enters order 0 when `t` is given; an applied potential `aext`
has no derivatives here and is an error.

**Axisymmetric:** the points are (z, r) and the result is the 3D `FieldDerivatives` at (r, 0, z): components 0 and
2 are B_r and B_z, `r.derivative(i, 0, k)` is d^(i+k) / dr^i dz^k, and the y derivatives carry what the 1/r terms
would. `tol`, `relative_to`, `guard` as in 3D. Points on the axis are ordinary points.

A solenoid in space (tilted, off-centre, together with 3D sources): its sheets as bands about any axis,

```python
from rebco_ai.em3d.derivatives import axisymmetric_sources, field_derivatives
src = axisymmetric_sources(model2d, x, iron_state=st, origin=(0, 0, 0.5), axis=(0.015, 0, 1))   # + other Sources
r = field_derivatives(src, X, order=8, tol=1e-8)        # X (n, 3) anywhere in the air
```
or directly `Sources().add_bands(zr1, zr2, K=..., origin=, axis=)` for a winding given as segments (z, r) of the
meridian plane with a sheet current density.

The model itself at points anywhere in space, and any result in another frame:

```python
r = model2d.field_derivatives_3d(x, X, order=8)          # X (n, 3); the model's axis is z through the origin
r = model2d.field_derivatives_3d(x, X, order=8, origin=(0, 0, 0.5), axis=(0.015, 0, 1), t=t)   # another axis; Bext along it
th = 0.015                                               # a frame turned by th about y: a beam at a crossing angle
Q = [[np.cos(th), 0, -np.sin(th)], [0, 1, 0], [np.sin(th), 0, np.cos(th)]]   # rows: the new axes in the old frame
b = r.rotated(Q)                                         # components AND derivative axes along the rows of Q
b.B, b.derivative(2, 0, 1), b.tensor(3), b.cartesian()   # all in the new frame; b.x = Q x
```
`rotated` works on every 3D `FieldDerivatives` (3D models too), with one Q for all points or one per point
((n, 3, 3)). It is exact: a rotation mixes the 2 k + 1 numbers of order k among themselves, nothing is truncated,
and the refusals travel with the points. 10 000 points at order 8: 0.02 s with one Q, 0.5 s with one per point.
`field_derivatives_3d` evaluates at the points themselves and turns nothing; it costs what the same number of
points in the meridian plane costs.

- **Near a band's surface only the low orders can be had** (KNOWN_ISSUES): from one band length away every order
  is reached; closer, with the guard off, the high orders are reported as not reached. B itself is exact at any
  distance.
- **Many points are cheap, on the axis and off it** (0.103.0, DECISIONS D39 and D45). Up to about 0.7 of the way
  from the axis to the nearest winding, all bands of an axis are one series about a centre on the axis that
  nearby points share. Further out the points are taken in clusters of the meridian plane: one expansion of all
  bands about a cluster's centre, shifted to each point. A cluster needs 6 points within about a third of the
  centre's distance from the nearest band, so a line or a grid of points is taken and a lone point near a winding
  is not: that one goes band by band, about 0.1 ms per band and point at order 8 on one core. With 4572 bands
  (a winding with iron) at order 8: 2000 points on a line through the bore in 7 s, 2000 scattered points in 42 s,
  where band by band took 380 s. `info` counts what each route took (`points_by_axis_expansion`,
  `points_by_cluster_expansion`). The switch is automatic; `cluster_expansion=False` leaves out the clusters,
  `axis_expansion=False` both (every band by itself: the reference).
- Threads: numba's (`NUMBA_NUM_THREADS`).

## Large models: compressed operators

```python
model = Model2D(sheets, groups, images=..., iron=..., compress=dict(tol=1e-7))       # everything else unchanged
out = model.run(current, t_end, ...)                                               # or run_circuit, with thermal=
model.M.info()            # storage, ranks, setup time; model.stats["gmres"], ["sparse_factorisations"], ["gmres_failures"]
```

- **When.** The dense path holds three N x N matrices in double precision and one in single: 0.3 GB at 3000
  unknowns, 6.5 GB at 15 000 (16.7 GB at the peak of the setup), 58 GB at 45 000. Use `compress=` above
  roughly 10 000 unknowns: below, dense is faster (twice at 4560); at 15 200 compressed is faster and takes
  2.5 GB; the 14 T block coil's converged mesh (45 600) runs in 7.3 GB (`PERFORMANCE.md`).
- **What it does.** The inductance matrix and the self-field operators are held as H-matrices (near
  interactions stored, far ones as low-rank blocks to the tolerance `tol`), and every Newton system is solved
  by GMRES with a sparse preconditioner. The model, its laws, images, iron, circuits and books are the same.
- **Options:** `tol` (1e-7), `leaf` (64: largest cluster that is not split), `eta` (1.5: clusters further apart
  than their size / eta are "far"), `kmax` (96: largest rank tried), `threads` (default since 0.82.0: numba's threads capped by the physical
  performance cores, `linalg.threads.default_threads()`; 1 before), `far_dtype` ("float64"). A larger `leaf` or a
  smaller `eta` stores more near field: more memory, fewer GMRES iterations.
- **Accuracy.** `tol` is the tolerance of the blocks, not of the result. Measured on the 14 T block coil
  against the dense path: loss 2e-6, b3 1e-7 relative at `tol=1e-7`. Tighten `tol` to check.
- **Threads** are on by default since 0.82.0 (KNOWN_ISSUES 0.82.0): the product of an H-matrix with more than
  `linalg.hmat.PAR_MIN_ENTRIES` (2e6) stored entries times columns runs in `default_threads()` threads, a smaller
  one serially, which is what keeps a 2-vCPU container safe (KNOWN_ISSUES 0.14.0). `threads=1` gives the old
  behaviour. On a machine of your own, `threads=4` made the run 1.9 times faster at 15 200 unknowns.
- **`far_dtype="float32"`** stores the low-rank factors in single precision (summed in double): 34 % less memory
  for the operator, the product off by about 3e-8 of its largest entry. With the 2D default `tol=1e-7` that is not
  well inside the tolerance, so the 2D default stays "float64" (DECISIONS D40).
- **Not available:** `linear = "direct"` and `shielded_state` (both need the dense matrix).
- **What to watch:** `stats["gmres"] / stats["linear_solves"]` (iterations per Newton system: 14 on the block
  coil at 4560 unknowns, 39 at 15 200, 91 at 45 600) and `stats["gmres_failures"]`, which must be zero; a failure also
  warns. The run report records all of it.
- **The preconditioner: `pc="hlu"` from 10 000 unknowns by default, `pc="near"` below** (DECISIONS D31; either
  can be asked for: `compress=dict(tol=1e-7, pc="near")`). With "near" the Newton
  systems are preconditioned with the near field of M, and the iterations per system grow with the mesh (the
  numbers above are its). With `pc="hlu"` the whole operator is factorised hierarchically (`linalg.hodlr`, DECISIONS
  D29) and they do not: 3 to 8 per system on the same three meshes, the run 4 times faster at 15 200 unknowns
  and 19 times at 45 600, in less memory (`PERFORMANCE.md`, "The hierarchical factorisation"). The result
  is the same: it is a preconditioner, and GMRES still stops on the true residual. Below 10 000 unknowns the
  one-off compression costs more than it saves (1.6 s against 0.7 s at 4560), hence the threshold.
  `pc_tol` (1e-3) is its one accuracy knob: tighter means fewer iterations and a larger factorisation (1e-4
  at 45 600 unknowns: 100 iterations for 179, 151 MB for 91 MB, the same run time);
  `pc_leaf` (128) is the size of the dense blocks at the bottom. Its one-off compression is compiled (Cartesian metric;
  the axisymmetric one goes through Python) and runs in `threads` threads; the first model of a process pays
  about 5 s of compilation. `model._hodlr.info()` gives ranks, memory and
  set-up time after the first step; `stats["hlu_factor_s"]` the time spent factorising. Works with both
  metrics, images, circuits and iron. In 3D the option exists (`Model3D(compress=dict(pc="hlu"))`, sheets and
  contacts, not with `volume=`) and lowers the iterations too, but it pays in time only where the sparse LU
  of the near field is expensive (a stack of tapes that fills a volume: 1.5 times faster) and costs a factor
  of two on a wound coil with contacts: read KNOWN_ISSUES before using it there. For a winding, `model.pc_coords = turn_coordinate_per_node`
  (set before the first step) makes its cuts follow the tape: cheaper factors, a slower one-off compression;
  measured, it pays only on long runs (KNOWN_ISSUES).
- **The far field by Project-Rat's MLFMM (3D sheets, a prototype since 0.63.0, DECISIONS D34):**
  `Model3D(compress=dict(far="mlfmm", far_options=dict(num_exp=6, prec="fp32", device="gpu")))` replaces the
  H-matrix product of the far field and nothing else. It needs a RAT build (`far_options["rat"]` or `REBCO_RAT`;
  on lxplus `docs/dev/profile_3d/with_rat.py` sets it up) and is meant for a GPU above about 3e4 points. The
  default stays `far="hmat"`. Limits: KNOWN_ISSUES 0.63.0.
  Since 0.72.0 the volume conductor takes it too: `VolumeModel(mesh, sources, compress=dict(far="mlfmm",
  far_options=dict(num_exp=8, large_ilist=1, prec="fp32", device="gpu")))`, and `Model3D(volume=...)` with the same
  `compress=`. `frequency()` then asks GMRES for 1e-6, not 1e-8, by default: below a few 1e-7 it stalls on RAT's
  products (KNOWN_ISSUES 0.72.0). On TEAM 7 with 9e4 unknowns the time domain ran 5 times faster than with the
  H-matrix on the same GPU node, in a seventh of the operator memory; the frequency domain about 8 times, measured
  on another node (`PERFORMANCE.md`).
- **The far field's low-rank factors are stored in float32 since 0.82.0** (DECISIONS D40), wherever the H-matrix
  tolerance is 1e-5 or looser (sheets, the volume conductor, both by default): summed in float64, the product
  moves by about 3e-8 of its largest entry against an ACA error of 1e-5, and the operator takes a third less memory.
  It is still one fixed linear operator, so GMRES converges on it as before (unlike RAT's fp32 arithmetic).
  `compress=dict(far_dtype="float64")` restores double; a tolerance below 1e-5 gets double without asking.
  Threads: `compress=dict(threads=n)`, default numba's threads capped by the physical performance cores.

## A cos-theta coil cross-section

The generator places cable envelopes; what is inside is a choice (2 layers for a Rutherford cable, N for a stack of
tapes). The numbers below are invented.

```python
import numpy as np
from rebco_ai.coils import CableEnvelope, cos_theta_block, sheets_of
from rebco_ai.em2d.model import Model2D
from rebco_ai.kernels.log2d import Images

cable = CableEnvelope(15e-3, 1.7e-3, 2.1e-3, ins_width=0.15e-3, ins_thick=0.12e-3)
turns = cos_theta_block(cable, 9, radius=28e-3, phi=0.005, alpha=0.0)
turns += cos_theta_block(cable, 5, radius=28e-3, phi=np.radians(48.0), alpha=np.radians(50.0))
sheets, groups = sheets_of(turns, n_layers=2)
m = Model2D(sheets, groups, images=Images.sector(2, mirror=1),
            aperture=dict(x0=0.0, y0=0.0, R_ref=17e-3, npts=64), source_only=True)
C = m.harmonics(m.uniform_state(11e3))
print("B1 (T), b3 (units):", C[0].real, 1e4 * C[2].real / C[0].real)
```

`Images.sector(2, mirror=1)` completes the first quadrant to a dipole, `sector(4, mirror=1)` the first eighth to a
quadrupole. Positive current in the first quadrant gives a NEGATIVE B1. For a yoke pass `iron=` as for any model.
The blocks are not checked against each other for overlap.

## A coil from a ROXIE file

`pip install "rebco_ai[roxie] @ ..."`. The cable database is given explicitly: the path written in the .data file is
another machine's.

```python
from rebco_ai.io.roxie import read_coil

coil = read_coil("magnet.data", "roxie.cadata", jc_data="raw")
print(coil.not_read)                      # what the file asks for and this does not do: iron, quench, ...
C = coil.harmonics(R_ref=17e-3)
m = coil.margins(self_field="none")
print(m["B"].max(), 100 * m["load_line"].max(), m["dT"].min())
```

**Ask whether the critical-current data were corrected for the strand's self field, and say it** (`jc_data`,
`correction`; DECISIONS D62). Raw data go with `self_field="none"`, which is also ROXIE's default. Corrected data need the
self field put back by the same rule: "strand" (at the strand's radius), a radius in m, or "cell" (ROXIE with LSELF=T).
A pair that does not match warns. The load line is straight: with saturating iron it is not.

### Its yoke, from the .iron file

Needs gmsh too (extra `mesh`; also in `dev`). Files included with `include()` are looked for beside the file that names them.

```python
magnet = coil.with_iron("magnet.iron", "roxie.bhdata", h=5e-3, per_element=4)
C = magnet.harmonics(R_ref=17e-3, x0=97e-3)        # about the centre of one aperture
m = magnet.margins(self_field="none")              # the load line is straight through this working point
magnet.scale_current(0.1).harmonics(R_ref=17e-3, x0=97e-3)
```

- **Giving up a symmetry line:** `coil.with_iron(..., unfold="y")` (or `"x"`, `"xy"`) mirrors the yoke across that line and
  makes the turns on both sides the model's own. For what the symmetry forbids: the two poles of a dipole as two
  windings of a network (a CLIQ unit from pole to pole), given to `dynamics` as `sections`. The static field is unchanged;
  the cost is that of twice the turns and iron per line.
- **Mesh:** `per_element` edges per element where the file has `Lmesh` (ROXIE's are quadratic, these linear: 2 at least),
  at most `h` elsewhere. Halve both and compare. An LHC dipole at 6.8 kA: b2 moved by 0.3 units and b3 by 0.02 from h = 10 to 5 mm.
- **An arc whose two points lie on a diameter** can be either half circle, and in ROXIE the choice hangs on rounding. Say it:
  `half_circles="in"` (a notch cut into the area that uses the line), `"out"`, or per line `{"ln4a": "in"}`, and with the area
  where two share the line, `{"ln4a": ("in", "arinsert")}`. The default does what ROXIE does, and warns or raises. In the file
  a third keypoint instead of the radius settles it for both programs.
- `read_iron(path).outline("aryoke", h)` gives an area's polygon, to plot before meshing.
- Where a strand is beyond the critical surface the temperature margin is negative; ROXIE writes zero.

### To look at it

```python
from rebco_ai.post.roxie_view import write_viewer

write_viewer(magnet, "magnet.html")                # or the coil alone: write_viewer(coil, "coil.html")
```

One file that opens in any browser, without a network. Menus choose what yoke and coil show, the overlay (field
arrows, peak field) and the view: the quadrant or half that is modelled, cut at its symmetry lines, or the full magnet; wheel or pinch zooms, dragging moves, a
double click shows everything again, and the pointer reads values. The field of the linear triangles is averaged onto
the nodes of each material for the plot: right at a sharp corner of the yoke the largest |B| is lower than ROXIE's (2.1 against 2.4 T in
an LHC dipole) and depends on the mesh, as the corner's field itself does.

## A source field from a table

The field of a magnet computed or measured elsewhere, on a regular grid, as the source of a model
(`KNOWN_ISSUES.md`, 0.57.0, says what a table can and cannot hold; DECISIONS D28).

```python
from rebco_ai.kernels.tables import FieldTable2D, FieldTable3D

# 3D: x, y, z the grid's axes (m); B (nx, ny, nz, 3) in tesla per unit of the scale
table = FieldTable3D(x, y, z, B=B)                         # or A=..., or both; origin=(...) for the gauge
model = Model3D(mesh, law, sources=[table])
out = model.run(None, t_end, dt_max=..., source_currents=lambda t: np.array([ramp(t)]))   # the scale against time

# 2D: u, v = x, y (Cartesian) or z, r (metric="axi"); B (nu, nv, 2) = (Bx, By) or (Bz, Br)
table = FieldTable2D(u, v, B=B, scale=ramp)                # scale: a function of t
model = Model2D(sheets, groups, aext=table)
```

- The grid must cover everything that asks for the field: every sheet, and the iron's surface if there is iron.
  A point outside is an error, not an extrapolation.
- The table's flux density is part of the field in Kc(B), with the sheets' own.
- Several fields with different time courses: several tables (3D: several sources, one scale each).
- From B alone the vector potential is fixed up to a gradient. For a tape between terminals whose circuit does
  not close in the model, or a 2D conductor with its return elsewhere, give `A` as well.

## Iron and permanent magnets in 3D

```python
from rebco_ai.em3d import Model3D
from rebco_ai.em3d.iron import Iron3D, halbach_remanence
from rebco_ai.em3d.volume import annulus_tets, box_tets, delaunay_ball
from rebco_ai.materials.bh import BHCurve

p, tet = box_tets(xe, ye, ze)                       # or any tetrahedral mesh (nodes in metres, (m, 4) indices)
fe = Iron3D(p, tet, BHCurve(B, H, pack=0.985))      # several separate bodies in one mesh are fine

model = Model3D(mesh, law, sources=coils, iron=fe)  # sheets, holes, terminals, source coils
out = model.run(B_of_t, t_end, dt_max=..., report=rep)
out[-1]["iron"]                                     # the iron's state; out[-1]["B_iron"]: its field at the triangles
model.field_at(x, X, B=B, iron_state=out[-1]["iron"])   # field at points in the air, iron included
fe.B_iron(out[-1]["iron"])                          # B per tetrahedron (T)

# without a model: the iron in a given source field H_s (A/m) at fe.cen, the centroids of its boundary triangles
st = fe.solve(Hs)                                   # st.converged, st.it
fe.field_at(st, X)                                  # the iron's reaction B (T) at points in the air

# permanent magnets: a remanence per tetrahedron (zero where the element is iron)
p, tet = annulus_tets(ri, ro, length, n_az=48, n_rad=2, n_z=24)
fe = Iron3D(p, tet, BHCurve.linear(1.0), Br=halbach_remanence(p[tet].mean(axis=1), 1.2, nseg=16), mu_r_magnet=1.05)
st = fe.solve(np.zeros((fe.nt, 3)))
```

- **A large iron: `Iron3D(p, tet, bh, bem="hmat")`** (0.60.0) holds the boundary elements compressed and solves
  iteratively; from about 10 000 boundary triangles it is faster and takes a fraction of the memory (a yoke of
  17 712 triangles: 2.8 GB for 11.6). Options `bem_tol` (1e-6: the two paths agree to about 1e-7), `bem_leaf`,
  `pc_tol`. With `images=` as below. The default, `bem="dense"`, is unchanged; limits in KNOWN_ISSUES 0.60.0.
- **Symmetry: mesh the part of the iron in the model's fundamental domain** and give `Iron3D` the model's own
  images (`Model3D` insists that they are the same list):
  ```python
  from rebco_ai.linalg.hmat_point import combine_images, mirror_images, sector_images
  images = combine_images(sector_images(4), mirror_images("z", signs=[-1.0]))   # a quadrupole, odd in z
  fe = Iron3D(p, tet, bh, images=images)          # an eighth of the yoke
  model = Model3D(mesh, law, images=images, sources=all_the_coils, iron=fe)
  fe.ties                                         # what was tied: per pair of cut faces, nodes and triangles
  ```
  Faces of the mesh in a mirror plane and on the two cuts of a sector must be FLAT and lie exactly in those
  planes; they are recognised and are not surface. The two cut faces of a sector need not have the same mesh
  (they are tied in the mean, the coarser one the master), but they must be the same face turned: an error says
  so if their areas differ. A piece of iron that does not reach the sector's edge needs nothing. Results (field
  operators, `field_at`, the vector potential) are of the whole arrangement; `fe.B_iron` is the sector's.
  (`KNOWN_ISSUES.md`, 0.53.0 and 0.56.0; `docs/dev/SECTOR_SYMMETRY.md`.)
- **What you mesh:** the iron and the magnets only, as tetrahedra. The air is not meshed. gmsh meshes work
  (pass nodes and tetrahedra); `box_tets`, `delaunay_ball` and `annulus_tets` need no mesher.
- **`fe.field_at` and `record["B_iron"]` are the iron's REACTION** (what it adds to the field of the currents
  and the applied field); `model.field_at(..., iron_state=)` is the total.
- **Cost:** the boundary elements are dense. Count the boundary triangles (`fe.nt`): 5000 set up in under a
  second, 10 000 in 6.5 s, and it grows with the cube. In a coupled run every time step takes a few passes
  (sheets, then iron), each a full solve of the sheets.
- **Limits** (KNOWN_ISSUES 0.44.0): not together with contacts, electrodes or a volume conductor; no yoke
  that closes round a net current; field points in the air only; holes' edges not closer to the iron than a
  tetrahedron size.

## Quench: the conductor's temperature coupled to the currents

```python
from rebco_ai.quench.sheets2d import Adiabatic, Conduction
from rebco_ai.materials.critical_current import KcLinearT, KcOfT
from rebco_ai.conductors.sheet import Stabilised

law = Stabilised(KcLinearT(kc_at_T0, T0=20.0, Tc=80.0), n=30.0, t_cu=20e-6, RRR=50.0, T0=20.0)   # REBCO || its copper
model = Model2D([Sheet(p1, p2, law, group=j, ne=12) ...], groups, metric="axi")

th = Adiabatic(model, tape_layup, thickness=tape_layup.t, T0=20.0, cells="sheet", T_stop=250.0)   # fast, conservative
#    Conduction(model, heat_model, {sheet index: its Block}, T0=20.0, T_stop=250.0)               # with heat conduction
out = model.run(current, t_end, thermal=th, report=rep)        # or model.run_circuit(net, t_end, thermal=th, ...)
out[-1]["T"]            # K per element; model.trace["Tmax"]; model.stopped if T_stop was reached
```

- **Two variants, one interface.** `Adiabatic`: no heat leaves a cell (an element, a sheet or a parallel group,
  your choice); exact in energy; the conservative estimate of the hot spot. `Conduction`: a
  `thermal.HeatModel` in which each sheet is a line block with the sheet's own elements (`thermal.mesh.line`
  with the same end points, `ne` and `grade`), plus whatever insulation, interfaces and cooling you give it.
  The example `examples/quench_pancake_report.py` runs both from the same start: adiabatically the hot turn
  reaches 250 K in 48 ms; with conduction to its neighbours it recovers.
- **Laws that follow the temperature:** `sheet.Stabilised` (power law in parallel with copper of rho(T, B));
  `sheet.OhmicT` (a normal sheet); `critical_current.KcLinearT` (Ic linear from T0 to Tc: a textbook
  approximation, labelled as one) and `KcOfT({T: kc_model})` (interpolation between models at several
  temperatures, the way to carry measured data).
- **How it is coupled:** every step solves currents and temperatures at the same new time by a fixed point
  (at most 4 passes, converged to 0.05 K); a step that moves a temperature by more than twice `dT_max` is
  redone shorter. The loss book `Q` of a step is exactly the heat put into the thermal model.
- **With a circuit (`run_circuit`)** the heat source also holds the Joule heat that the network deposits in
  the conductor: the turn-to-turn contacts of a `TurnLadder` (previous section). Then
  `energy["source"] + energy["unheated"]` = sheet loss of one copy + `energy["network"]`.
  `examples/ni_pancake_discharge_report.py`: a no-insulation double pancake dumped from 300 A, its turns
  ending at about 28 K from 20 K.
- **Discharges need short steps for the temperature.** The heat of a step is dt x (power at its end). On a
  decay this misses what implicit Euler dissipates numerically: 13 % of the released energy with the default
  step growth of `run_circuit` on a no-insulation discharge, under 3 % with `growth=1.05`, 1 to 2 % with
  `lte=`. Compare `Dnum` with the change of `W` (`KNOWN_ISSUES.md`, 0.15.0). `Dnum` is not heat that could
  simply be added: with a supply connected it is mostly the error of the supply's work book.
- **`T_stop`** ends the run at the hot-spot limit. Without it a runaway is followed to temperatures at which
  no material law means anything.
- **In 3D** (`KNOWN_ISSUES.md`, 0.37.0) the heat model lives on the meshes of the current model:

  ```python
  from rebco_ai.quench.sheets3d import Conduction
  from rebco_ai.materials import thermal as HM
  from rebco_ai.materials.copper import rho_cu

  model = Model3D(tape_mesh, Stabilised(...), volume=block, contacts=[dict(regions=(0, "volume"), rho=5e-12, gap=1e-4)], electrodes=[...])
  th = Conduction.on_model(model, {0: (HM.Layup([(40e-6, HM.Copper(100.0)), (50e-6, HM.Hastelloy())]), 90e-6)},   # region: (law, thickness)
                           volume=HM.Copper(100.0), rho_volume=lambda T: rho_cu(T, 100.0),      # the block heats, and its rho follows
                           contacts={0: dict(h=1e5)},                                           # the electric contact 0 as a thermal one
                           T0=4.2, fixed=cold_nodes, T_fixed=4.2, T_stop=200.0)
  out = model.run(None, t_end, electrode_currents=I_of_t, thermal=th, report=rep)
  out[-1]["temperature"], out[-1]["temperature_volume"]      # K per triangle, per tetrahedron; th.energy is the heat book
  ```

  Heat nodes are the sheets' nodes, then the volume's (`fixed=`, `F_extra=` and your own `interfaces=` use that
  numbering). Thin layers between surfaces: `thermal.face_face(p, tA, tB, gap)` (also a spiral against its next
  wrap), `thermal.edge_face` for the edges of a shell on a surface; both go to `thermal.Interface`.
  `docs/dev/profile_3d/quench_block.py` is a complete case: a tape soldered on a copper block, quenched by a heater.
- **What 2D cannot do:** a cross-section has no direction along the conductor. Every turn is at one state along
  its whole length, so there is no normal-zone propagation along the tape and no quench that starts at a point.
