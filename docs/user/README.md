# Using rebco_ai — start here

This folder is written for people and for LLM agents that use the code to run studies. **If you have not read
`AGENTS.md` at the root of the repository, read it first:** it has the install, two examples that run as written,
the map from task to section, and the rules that cannot be missed. This page is the index of the folder.

A Claude Code session in another folder can load both by adding these lines to that folder's `CLAUDE.md`, with the
path of its own checkout of this repository:

```
@<path to the rebco_ai checkout>/AGENTS.md
@<path to the rebco_ai checkout>/docs/user/README.md
```

| File | Read it when |
|---|---|
| `CAPABILITIES.md` | Deciding whether the code can do a study, and with which model |
| `../../AGENTS.md` | First. The entry point |
| `USAGE.md` | Installing the package, the cluster at CERN, run reports, and the index of the pages by task |
| `MATERIALS.md` | Choosing or fitting a critical-current law (and the question raw or self-field corrected) |
| `MODELS_2D.md` | A cross-section or an axisymmetric winding: loss, magnetisation, harmonics, circuits, heat |
| `MODELS_3D.md` | Finite tapes, cables, coil ends as sheets; coupling time constants; bulk metal |
| `SOURCES_AND_IRON.md` | Prescribed currents, a coil from a ROXIE file, a field table, iron and magnets in 2D and 3D |
| `FIELD_AT_POINTS.md` | The field of a solved model and its derivatives at points |
| `LARGE_MODELS.md` | More than about 10 000 unknowns: compressed operators |
| `QUENCH.md` | Temperature coupled to the currents, hot spot, heaters |
| `CONDUCTORS.md` | Describing a tape, a strand or a cable to a model: one section per conductor type, each with an example |
| `COILS.md` | Describing a coil to a model: a cross-section, a no-insulation coil, a 3D winding, each with an example |
| `../../examples/` | You want a driver that runs as it is: `quickstart_2d.py`, `quickstart_3d.py`, and complete studies with reports |
| `KNOWN_ISSUES.md` | Always, before trusting a result. Tied to the installed version. |
| `DOCUMENTATION_STANDARD.md` | Always. Every computation must produce the run report it describes. |

Check the installed version with `python -c "import rebco_ai; print(rebco_ai.__version__)"` and read
the known issues for that version.

**Status (0.122.54, 2026-12-26):** the 2D solvers (Cartesian and axisymmetric, with iron, circuits, heat, compressed
operators) and the 3D solvers (thin sheets, cables, contacts, volume conductors, iron, quench) are tested and faster
than the research code they came from; `CAPABILITIES.md` is the list, with the test behind every entry.

**If you are a session working in ANOTHER repository** (a magnet study, the cable project `rebco_cable`): this
package is your tool, not your workspace. Install it at a named version (`USAGE.md`, first section), read
`KNOWN_ISSUES.md` for that version, write a run report for every computation, and send heavy runs to the cluster
through the job box (`USAGE.md`, "Running on the cluster"). Do not copy code out of the package or patch it in place: a
missing capability or a wrong result is changed in the package's own repository, with a test, by a session
working there (its `CLAUDE.md` has the rules), and your project then moves to the new version.
