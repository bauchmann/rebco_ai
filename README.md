# rebco_ai

Fast, tested solvers for screening currents, coupling currents, AC loss and heat transport in REBCO
tapes, cables and magnets.

> **Status (0.122.40):** 2D (Cartesian, axisymmetric) and 3D solvers with iron, circuits, heat and quench, tested
> against the research code they were ported from and against published benchmarks. `docs/user/CAPABILITIES.md`
> lists what there is, with the test behind each entry; `docs/dev/ROADMAP.md` what is being built.

**Using it (people and LLM agents): read [`AGENTS.md`](AGENTS.md).** It has the install, two examples that run as
written, a map from task to documentation page, and the rules a user cannot afford to miss. Applications (magnets,
cables) live in their own repositories and install this package at a named version.

```bash
pip install "rebco_ai @ git+https://gitlab.cern.ch/auchmann/rebco_ai.git@v0.122.40"
```

Mirror for use outside CERN, same code and tags: https://github.com/bauchmann/rebco_ai
(`pip install "rebco_ai @ git+https://github.com/bauchmann/rebco_ai.git@v0.122.40"`). It is one-way: no pipeline runs
there and nothing is committed there; issues and merge requests go to gitlab.cern.ch/auchmann/rebco_ai.

The repository is public: no CERN account is needed to install it, run the examples and the unit tests. The
reference tests' data and the cluster flow need CERN access (`AGENTS.md` has the table).

## Scope

- **Electromagnetics:** thin-sheet (stream function) formulation of the tapes in 2D (Cartesian and axisymmetric)
  and 3D; the air is not meshed. Field-dependent critical current with the tapes' own field. Circuits with free
  currents (no-insulation windings, discharges). Mortar contacts between layers for coupling currents. Nonlinear
  iron and permanent magnets by finite elements coupled to boundary elements, 2D and 3D. Eddy currents in volume
  conductors. Field, harmonics and field derivatives at points.
- **Thermal:** 2D and 3D heat conduction with thin insulation layers; quench with the temperature fed back
  into the conductor laws.
- **Cables:** generators for stacks, Roebel, T², meander-striated tapes, and striated helical tapes on a round
  or oblong core (CORC- and SCSC-like), in one periodic cell.
- **Materials:** critical-current fits from public datasets (raw and self-field corrected), a fitter for new
  data, copper, Hastelloy, steel, G-10, Kapton, B-H curves.
- **Large models:** compressed operators (H-matrices) with iterative solvers; the far field on a GPU.
- **Run reports:** every computation writes one self-contained interactive HTML file with all inputs,
  the material laws used, runtime, memory, code versions and first plots.
- **Planned:** homogenised cable models, conductor statistics.

## Layout

| Path | Content |
|---|---|
| `src/rebco_ai/` | Package |
| `tests/unit/`, `tests/reference/` | Fast tests; reference simulations with confirmed results |
| `AGENTS.md`, `llms.txt` | Entry point for LLM agents using or changing the code |
| `docs/user/` | For users of the code |
| `examples/` | Drivers that run as they are: two quick starts and complete studies with reports |
| `docs/dev/` | Roadmap, decisions, test and performance policy |
| `ci/` | Pipeline helper scripts |

## Install (development)

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

## Licence

Copyright (C) 2026 CERN.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation, either version 3 of the License,
or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see `LICENSE` for the
full text. Third-party code is listed in `THIRD_PARTY.md`.

## Provenance

Code and analysis are written with Claude (Anthropic) in Claude Code sessions, directed by Bernhard
Auchmann. Results are checked against reference cases, not assumed. Claude is not an author; cite
the people.
