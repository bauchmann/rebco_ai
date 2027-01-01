# Usage

## Using the package from another project

A study or a project of its own (a magnet, the cables: `gitlab.cern.ch/auchmann/rebco_cable`) does not live in
this repository (decisions D7, D24). It installs the package at a version it names, so that every result says which
code produced it:

```bash
pip install "rebco_ai @ git+https://gitlab.cern.ch/auchmann/rebco_ai.git@v0.122.63"
```

(The repository is public: no Kerberos ticket and no CERN account are needed to install it.) Where a study needs
the code as it is being changed, install a checkout instead, `pip install -e <path to the checkout>`;
the run report then records the commit. `python -c "import rebco_ai; print(rebco_ai.__version__)"` says what
is installed; read `KNOWN_ISSUES.md` for that version before trusting a result.

The structure of a study: geometry -> conductor and material laws -> excitation -> solver settings -> run -> run
report (`DOCUMENTATION_STANDARD.md`: a computation without its report is incomplete). The pages listed below are in
that order per kind of model. What is missing in the package (a formulation, a speed problem, a wrong result) is
reported to this repository's `docs/user/KNOWN_ISSUES.md` and fixed HERE, with a test, not worked around in the
project.

## The pages, by task

This page was one long page until 0.122.28. Its sections are now pages of their own, with their headings
unchanged, so a reference to "`USAGE.md`, section ..." is found through this table.

| Page | For | Sections |
|---|---|---|
| [`MATERIALS.md`](MATERIALS.md) | Materials: critical-current laws and fits | Materials (available now); The Fleiter law, for codes that accept nothing else; Critical current at 4.2 K and above 8 T |
| [`MODELS_2D.md`](MODELS_2D.md) | Models of a cross-section (2D and axisymmetric) | A 2D screening-current model; The same model in axisymmetry (solenoids, pancakes); Circuits with free currents (contact resistance, discharges, decays); Heat conduction in 2D (Cartesian and axisymmetric) |
| [`SOURCES_AND_IRON.md`](SOURCES_AND_IRON.md) | Source fields, coils, iron and permanent magnets | A coil as a source: the field of prescribed currents, with or without iron (2D, 0.97.0); Iron (nonlinear, both metrics); Permanent magnets; A cos-theta coil cross-section; A coil from a ROXIE file; A source field from a table; Iron and permanent magnets in 3D |
| [`MODELS_3D.md`](MODELS_3D.md) | Models in 3D: thin sheets, cables, volume conductors | 3D: thin sheets as triangulated surfaces (first stage); Reduced-order models of a `Model3D` (0.61.0); Coupling time constants: the small-signal frequency response; Eddy currents in a volume conductor |
| [`FIELD_AT_POINTS.md`](FIELD_AT_POINTS.md) | The field and its derivatives at points | The field and its derivatives to order 8 at points |
| [`LARGE_MODELS.md`](LARGE_MODELS.md) | Large models: compressed operators | Large models: compressed operators |
| [`QUENCH.md`](QUENCH.md) | Quench: temperature coupled to the currents | Quench: the conductor's temperature coupled to the currents |
| [`CONDUCTORS.md`](CONDUCTORS.md) | Describing a tape, a strand or a cable to a model | one section per conductor type |
| [`COILS.md`](COILS.md) | Describing a coil to a model, in 2D and in 3D | A coil of tapes in the plane; A no-insulation coil in r-z; The heat model of a coil in 2D; A winding in 3D; The same coil in 2D and in 3D; A magnet: several coils, their yoke and their circuit; A coil of round strands; What is not built |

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

