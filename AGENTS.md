# rebco_ai for agents: start here

You are an LLM agent (any vendor) asked to compute something with `rebco_ai`, or to change it. This page is the
map. It is checked by a test (`tests/unit/test_docs_examples.py`): the two examples below run as written.

- **Using the package** (a study, a magnet, a cable, a quick number): this page, then `docs/user/`.
- **Changing the package** (a solver, a fit, a test): `CLAUDE.md` has the developer rules; `docs/dev/` the roadmap
  and the decisions. Everything on this page still applies.

## What it is, and what it is not

`rebco_ai` (0.122.59) computes screening currents, coupling currents, AC loss, field quality and heat transport in
REBCO tapes, cables and magnets. Tapes are thin sheets (a stream function on a line in 2D, on a triangulated
surface in 3D); the air is never meshed. Python, with compiled kernels (numba). SI units throughout.

- It is a numerical tool, not a collection of magnet models. A study lives in its own folder or repository and
  installs the package at a named version. Do not put application code into this repository, and do not patch the
  package in place: report what is missing (see the end of this page).
- Cable-specific modelling (cable definitions, homogenisation) is a separate project that uses this one.
- GPL-3.0-or-later, Copyright CERN. Python 3.11 or newer; Linux x86_64 and macOS ARM are tested.

## Install

The repository is public; no CERN account, no Kerberos and no VPN are needed.

```bash
pip install "rebco_ai @ git+https://gitlab.cern.ch/auchmann/rebco_ai.git@v0.122.59"
```

The same code, with the same tags, is mirrored at https://github.com/bauchmann/rebco_ai for use outside CERN:

```bash
pip install "rebco_ai @ git+https://github.com/bauchmann/rebco_ai.git@v0.122.59"
```

The mirror is one-way: nothing is committed there and no pipeline runs there. Issues and merge requests go to
gitlab.cern.ch/auchmann/rebco_ai.

To read the documentation and run the examples, clone it instead:

```bash
git clone https://gitlab.cern.ch/auchmann/rebco_ai.git
```

```bash
cd rebco_ai && python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

Check what is installed with `python -c "import rebco_ai; print(rebco_ai.__version__)"`. The first call of
each solver compiles its kernels (some seconds, cached afterwards).

| | without CERN access | with CERN access |
|---|---|---|
| install, examples, unit tests (`pytest`, about 10 min) | yes | yes |
| shipped critical-current fits and material data | yes | yes |
| reference tests (`pytest tests/reference -m reference`) | most skip: their data is on CERN storage | yes |
| cluster jobs (`python -m rebco_ai.cluster`) | no: HTCondor at CERN through a folder on EOS | yes, under your own account with your own job box: `docs/user/USAGE.md` |
| GPU | any CUDA device with `cupy` | the cluster's, `--gpus 1` |

## A 2D run: AC loss of a tape (`examples/quickstart_2d.py`, about a second)

```python
import numpy as np

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.post.report import RunReport

MU0 = 4e-7 * np.pi
w, Ic, n = 4e-3, 400.0, 30.0  # tape width (m), critical current (A), power-law exponent
Ba, f = 0.05, 50.0  # field amplitude (T) and frequency (Hz)

law = PowerLaw(KcConst(Ic / w), n)  # sheet law: critical sheet current density Kc (A/m) and n
tape = Sheet((-w / 2, 0.0), (w / 2, 0.0), law, group=0, ne=80, grade=0.7)  # a line from p1 to p2, 80 elements
model = Model2D([tape], groups=[dict(circuit=0, weight=1.0)])
model.Bext = lambda t: (0.0, Ba * np.sin(2 * np.pi * f * t))  # uniform applied field (Bx, By) in T

T = 1.0 / f
no_current = lambda t: np.array([0.0])  # the transport current per circuit (A): none here
with RunReport("quickstart_2d", purpose="AC loss of one tape, 50 mT at 50 Hz", path="runs/quickstart_2d.html") as rep:
    # two cycles on a uniform grid of 200 steps per cycle; the first cycle starts from a virgin tape, so the loss
    # per cycle is the SECOND cycle's: the difference of the trapezoid book Qtr (J/m) between t = T and t = 2 T
    out = model.run(no_current, t_end=2 * T, record=[T, 2 * T], dt_max=T / 200, dt_plateau=(T / 200, 1.0), dt_corner=False, report=rep)
    Q = out[-1]["Qtr"] - out[-2]["Qtr"]
    rep.add_scalar("loss per cycle", Q, "J/m")

# Brandt and Indenbom's strip in the critical state (n -> infinity), for comparison
Bc = MU0 * Ic / w / np.pi
x = Ba / Bc
Q_brandt = 4 * MU0 * (w / 2) ** 2 * (Ic / w) * (Ba / MU0) * (2 / x * np.log(np.cosh(x)) - np.tanh(x))
print(f"loss per cycle {Q:.4e} J/m (power {Q * f:.3f} W/m); Brandt's critical-state strip {Q_brandt:.4e} J/m")
```

It prints 1.3516e-02 J/m beside Brandt's 1.3512e-02. What the example does not say in its comments:

- **The power law is `E = Ec (|K|/Kc)^n` with `Ec = 1e-4 V/m`** (1 µV/cm) unless `PowerLaw(..., Ec=)` says otherwise;
  "Ic" means the current at that criterion.
- **The close match with Brandt is particular to this case.** Brandt's formula is the critical state (n -> infinity).
  A power law with n = 25 to 30 at 10 to 50 Hz gives up to about 10 % MORE loss, depending on the amplitude; the
  solver tends to Brandt as n grows. Do not use Brandt as a tight check of a finite-n result.
- **A uniform time grid** is `dt_max=T / 200, dt_plateau=(T / 200, 1.0), dt_corner=False`: the right choice for a
  periodic excitation. A sine has no corners: no `breakpoints`. For ramps and plateaus instead: `breakpoints=` at the
  corners, `dI_max=` (A per step) on the ramps, and the default short step after each corner.
- **A transport current** is the first argument of `run`: `lambda t: np.array([I(t)])`, one entry per circuit. It can
  be applied together with `model.Bext`. For AC keep the uniform grid and leave `dI_max` out.
- **`Bext` returns `(Bx, By)`**; a sheet along x is perpendicular to By. `model.moment(x)` returns `(mx, my)` per
  metre; the loss per cycle in a field along y is also the loop integral `-∮ my dBy`, an independent check.
- **A measured conductor** instead of a constant Kc: `sheet.PowerLawFitN(senatore.superox(20.0, self_field=...))`,
  after asking (rule 1 below).
- **Mesh:** 80 elements with `grade=0.7` (finer towards the edges) is enough for a loss in a field. A transport
  current far below Ic penetrates little: refine (`ne=320`) and check.

**What a record holds** (`out` is a list of dicts, one per record time; books count from the start of the run):

| Key | 2D (`Model2D.run`) | 3D (`Model3D.run`) |
|---|---|---|
| `t`, `x` | time (s); the state vector, the argument of `moment`, `field_at`, `harmonics` | the same |
| `Qtr` | loss, trapezoid book: **the loss to quote** (J/m; J in axisymmetry) | the same (J); `Qctr` contacts, `Qvtr` volume |
| `Q` | loss, rectangle book: only with `scheme="euler"` | the same; `Qc`, `Qv` |
| `W` | magnetic energy of the currents (`Wtot` with iron) | the same |
| `Wsrctr`, `Wsrc` | work of the current supply, trapezoid and rectangle books | the same |
| `Wext` | work of the applied field on the currents (rectangle book) | `Wexttr`, `Wext` |
| `I` | circuit currents (A) | `m` moment (A m^2), `K` per triangle (A/m), `T` stream function, `B` applied |
| `Qel`, `u` | loss per element (rectangle book); the groups' voltages | |
| `C` | harmonics, with `aperture=` | |

## A 3D run: a tape piece in a field ramp (`examples/quickstart_3d.py`, about a second)

```python
import numpy as np

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.em3d.mesh import graded_nodes
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.post.report import RunReport

w, length, Kc, n = 4e-3, 12e-3, 1e5, 30.0  # width and length (m), critical sheet current density (A/m), exponent
Bp, t_ramp = 0.05, 1.0  # peak field (T) and ramp time (s)

# nodes across the width, graded towards the two edges where the current fronts are (cells from w / 64, growing by
# 1.4 per cell), and uniform along the length. A uniform mesh across loses up to 25 % of a partial-penetration loss.
xe = graded_nodes(w, w / 64, 1.4) - w / 2
mesh = rect_mesh(xe, np.linspace(-length / 2, length / 2, 37))
model = Model3D(mesh, PowerLaw(KcConst(Kc), n))  # the same sheet laws as in 2D
field = lambda t: np.array([0.0, 0.0, Bp * (1.0 - abs(t / t_ramp - 1.0))])  # uniform applied field (Bx, By, Bz) in T

with RunReport("quickstart_3d", purpose="a tape piece in a field ramped up and down", path="runs/quickstart_3d.html") as rep:
    # breakpoints are the corners of the excitation; record times are where a record is returned; steps are dt_max
    out = model.run(field, t_end=2 * t_ramp, breakpoints=[t_ramp], record=[t_ramp, 2 * t_ramp], dt_max=t_ramp / 20, report=rep)
    peak, end = out[-2], out[-1]
    rep.add_scalar("loss of the cycle", end["Qtr"], "J")

print(f"loss {end['Qtr']:.4e} J; moment at the peak {peak['m'][2]:.4e} A m^2; largest |K| at the peak {peak['K'].max():.3e} A/m (Kc {Kc:.0e})")
```

What the example does not say in its comments:

- **Steps are `dt_max`** (there is no `dt_plateau` in 3D), with a short step after each breakpoint. For a periodic
  field: no breakpoints, `dt_max=T / 200`, two cycles, the loss from the second.
- **A flat sheet answers only to the field component normal to it.** A field tilted by 45 degrees about the tape's
  long axis acts as its normal component, 0.71 of the amplitude.
- **Grade the mesh across the width** as the example does. A piece of tape gives about 10 % less loss than a 2D
  strip of the same length, because the current turns round at its ends: that is the 3D answer, not an error.

## I want X: read Y, call Z

The usage documentation is one page per task in `docs/user/` (index: `docs/user/USAGE.md`); the table names the page
and the heading in it. `docs/user/CAPABILITIES.md`
says whether something exists at all, with the test behind each entry.

| I want | Page: section | Entry point |
|---|---|---|
| loss, magnetisation of tapes or a stack in 2D | `MODELS_2D.md`: A 2D screening-current model | `em2d.Model2D`, `Sheet`; records `Qtr`, `model.moment(x)` |
| a solenoid or pancake | `MODELS_2D.md`: The same model in axisymmetry | `Model2D(metric="axi")` |
| field quality (harmonics b_n) of a magnet cross-section | `MODELS_2D.md`: A 2D screening-current model; `SOURCES_AND_IRON.md`: Iron | `Model2D(aperture=dict(...))`, record `"C"`, `model.harmonics(x)` |
| a yoke, permanent magnets (2D) | `SOURCES_AND_IRON.md`: Iron; `SOURCES_AND_IRON.md`: Permanent magnets | `em2d.iron.Iron`, `IronMesh`, `materials.bh.BHCurve`; a driver: `examples/pancake_in_iron_report.py` |
| the field of a coil with prescribed currents, with iron | `SOURCES_AND_IRON.md`: A coil as a source | `Model2D(source_only=True)`, `uniform_state`, `field_at` |
| the field and its derivatives at points | `FIELD_AT_POINTS.md`: The field and its derivatives to order 8 | `field_at`, `field_derivatives` (many points of an axisymmetric model are taken in clusters: fast on lines and grids); an axisymmetric model at 3D points: `field_derivatives_3d`; another frame: `.rotated(Q)` |
| a discharge, a no-insulation winding, a circuit | `MODELS_2D.md`: Circuits with free currents | `Model2D.run_circuit`, `circuits` |
| a finite tape, a plate, a coil end in 3D | `MODELS_3D.md`: 3D: thin sheets | `em3d.Model3D`, `rect_mesh`, `SurfaceMesh` |
| to describe a tape, a strand, a Rutherford cable or a cable of tapes to a model | `docs/user/CONDUCTORS.md` (its own page) | `conductors.tape.Tape`, `strand.Strand`, `strand_cables.Rutherford`, `tape_cables.Roebel` ... |
| to describe a coil to a model: a cross-section of tapes, a no-insulation coil, a 3D winding | `docs/user/COILS.md` (its own page) | `coils.CrossSection`, `coils.Winding`, `Pancake`, `Racetrack` |
| several coils on separate supplies or in a network, with their yoke | `COILS.md`: A magnet | `coils.Magnet` |
| the end of a cos-theta coil as ROXIE builds it, the corners of every cable; a turn as a 3D path | `COILS.md`: The end of a cos-theta coil | `coils.cos_theta_block_end`, `cos_theta_end`, `CosThetaTurn` |
| a quench in a coil's cross-section, the turns exchanging heat | `COILS.md`: The heat model of a coil in 2D | `CrossSection.heat`, `Magnet.heat` |
| a cable (stack, Roebel, CORC-like, striated) | `MODELS_3D.md`: 3D: thin sheets (cables); `CONDUCTORS.md` | `conductors.tape_cables`: `Stack`, `Roebel`, `T2`, `Helical`, `MeanderPair`, or the generators |
| coupling time constants | `MODELS_3D.md`: Coupling time constants | `em3d.ac` |
| eddy currents in bulk metal | `MODELS_3D.md`: Eddy currents in a volume conductor | `em3d.volume.VolumeModel` |
| a yoke or magnets in 3D | `SOURCES_AND_IRON.md`: Iron and permanent magnets in 3D | `em3d.iron.Iron3D` |
| iron in plates or rods with flux not along them (a laminated or slotted yoke, a calorimeter) | `SOURCES_AND_IRON.md`: Iron; `SOURCES_AND_IRON.md`: Iron and permanent magnets in 3D | `materials.bh.LaminatedBH`, `AnisotropicBH.rods`, as the law of `Iron` or `Iron3D`; KNOWN_ISSUES 0.115.0 |
| heat conduction, quench, hot spot | `MODELS_2D.md`: Heat conduction in 2D; `QUENCH.md`: Quench | `thermal`, `quench.sheets2d`, `quench.sheets3d` |
| a cos-theta coil's field and harmonics, Nb-Ti or Nb3Sn Jc | `SOURCES_AND_IRON.md`: A cos-theta coil cross-section | `coils`, `materials.lts` |
| a magnet that exists as a ROXIE input file | `SOURCES_AND_IRON.md`: A coil from a ROXIE file | `io.roxie.read_coil`, `Coil.with_iron` |
| a critical-current law for a tape | `MATERIALS.md`: Materials; `MATERIALS.md`: Raw or self-field corrected | `materials.senatore`, `pracht`, `critical_current`, `sheet` |
| to fit my own Ic(B, angle, T) data | `MATERIALS.md`: Fitting a dataset | `materials.fitting` |
| a model with more than about 10 000 unknowns | `LARGE_MODELS.md`: Large models: compressed operators | `compress=dict(...)` |
| a confirmed case to start from | (the modules' docstrings) | `rebco_ai.benchmarks`: `psi_stack`, `hts14`, `pancake3d`, `scsc`, `team7` |
| a complete driver to copy | | `examples/*_report.py` |

The docstrings are the reference for what this page leaves out: `help(Model2D)`, `help(Model2D.run)`,
`help(Sheet)`, `help(Model3D.run)`. Arguments are described in the CLASS docstring where `__init__` has none.

## Rules you cannot afford to miss

1. **Ask the user: raw or self-field-corrected critical-current fit?** Never choose silently. A raw fit is Ic
   against the applied field; the solvers add the tape's own field before evaluating Kc, so a raw fit counts the
   self field twice at low field (3 to 12 % of Ic). Corrected fits: `senatore.superox(T, self_field="corrected")`.
   The fitters refuse to run without `self_field=`. A constant Kc, as in the examples above, needs no such choice.
2. **Fits warn outside their range and hold their edge value** (`MaterialRangeWarning`): above the highest
   measured field, below the lowest temperature. Read the warning; do not silence it to get a number.
3. **Quote the loss from the right book.** With the default second-order scheme (`scheme="bdf2"`) the loss is
   `Qtr`, never `Q`. 2D per-unit-length models give J/m; axisymmetric and 3D give J. With symmetry
   images the totals are the modelled part's (`n_copies` in 2D says how many).
4. **A cycle loss is taken from a settled cycle, not from the first.** The first traverse starts from a virgin
   conductor: after a ramp it can cost several times a settled cycle, and for a sine starting at zero it costs
   less (about 0.75 of it). Run two cycles and take the second; a third confirms it. The same for a measured
   current record: prepend pre-cycles.
5. **Record times are breakpoints for the step size.** Record the corners of the excitation, not a dense grid;
   give only true corners as `breakpoints`.
6. **Every computation writes its run report** (`RunReport`, one self-contained HTML file with inputs, laws,
   versions and results; `docs/user/DOCUMENTATION_STANDARD.md`). Pass `report=rep` to `run`: the model then adds
   its geometry, laws, solver settings, excitation and first results itself; you add your own inputs
   (`rep.add_inputs`) and the numbers you quote (`rep.add_scalar`). One report per run. "9. Data files" stays
   MISSING when a run saves no separate data file: that is accepted for a small run. A number without its report
   is not a result.
7. **Read `docs/user/KNOWN_ISSUES.md` for the installed version before trusting a result**, at least the
   entries of the solver you use. It is long and newest first: search it for the class or option name.
8. **Symmetry images force some harmonics to zero whatever the conductor does** (`Model2D.harmonics` lists
   which). A comparison of those terms with a measurement is not a comparison.
9. **Long runs do not block.** Run them in the background or on a cluster; pass `on_record=` so a killed run
   leaves what it had.

## Defaults that matter

| Setting | Default | When to change it |
|---|---|---|
| time integration | `scheme="bdf2"` (second order) | `"euler"` only to reproduce a number documented before 0.38.0 |
| dense or compressed operators | dense | `compress={}` above roughly 10 000 unknowns (2D) or a few thousand triangles (3D) |
| compressed tolerance | 1e-7 in 2D, 1e-5 for 3D sheets | tighten to check a result; it is the blocks' tolerance, not the result's |
| far field of a 3D triangle | 6 points, exact within 2 edges (since 0.101.0) | `Model3D(far_points=1)` to reproduce a 3D number computed up to 0.100.1 (they differ by up to about 1e-3); `near_factor=1.0` where memory is the limit |
| preconditioner of compressed 2D models | `pc="hlu"` from 10 000 unknowns, `"near"` below | watch `model.stats["gmres_failures"]`: it must be zero |
| device | CPU | `compress=dict(device="gpu")` in 3D with cupy and a CUDA device; without one it is an error, not a slow run |
| threads | numba's, capped at the physical cores | set `NUMBA_NUM_THREADS` to the cores you were given on a shared machine or a container |
| 2D linear solver | iterative | `model.linear = "direct"` to cross-check a dense model |

## Experimental, and not there

- `em3d.striated` (a striated tape as an anisotropic sheet without meshing its filaments) is experimental:
  a class beside `Model3D`, no run report, weak for a transport current without an applied field. Mesh the
  filaments (`conductors.tape_cables`) for a result to quote.
- Planned, not available: homogenised cable models, conductor statistics, SuperPower fits. `CAPABILITIES.md`
  marks each.

## When something is missing, slow or wrong

Do not work around it in your study and do not edit the installed package. Write down the smallest case that
shows it (inputs, what you expected, what you got, the version) and give it to the person you work for, to be
raised as an issue on the repository. Changes land there with a test and are released as a tag (`vX.Y.Z`).

## More

- `docs/user/README.md`: index of the user documentation.
- `llms.txt`: the same links in the short form some tools read.
- `README.md`: scope, layout, licence.
- `CLAUDE.md`, `docs/dev/`: for work on the package itself.
