# rebco_ai

Fast, tested solvers for screening currents, coupling currents, AC loss and heat transport in REBCO
tapes, cables and magnets.

> **Status (0.54.0):** the 2D and 3D solvers are ported from the research code in github.com/bauchmann/rebco_ai
> (`striation/`, `sc2d/`), tested and measured against it. `docs/user/CAPABILITIES.md` lists what there is,
> `docs/dev/ROADMAP.md` what is being built. Applications (magnets, cables) live in their own repositories and
> use this package: `docs/user/README.md`.

## Scope

- **Electromagnetics:** T-V-ψ thin-sheet formulation of the tapes, in 2D (Cartesian and axisymmetric)
  and 3D. Mortar coupling between layers for coupling currents through contacts. BEM-FEM for non-linear
  iron and permanent magnets. T-ψ for bulk eddy currents.
- **Thermal:** 2D and 3D heat conduction, with contact elements that carry several transverse nodes
  for heat transport through full or partial insulation.
- **Cables:** generator for stacks, Roebel, T², DTM, SCSC and oblong SCSC.
- **Materials:** critical-current fits (Fleiter, Senatore; RRI and other data sources), heat capacity,
  thermal conductivity, electrical resistivity.
- **Homogenisation** (planned): screening-current loss and field-quality distortion of cables,
  especially SCSC and oblong SCSC, in 2D and 3D.
- **Run reports:** every computation writes one self-contained interactive HTML file with all inputs,
  the material laws used, runtime, memory, code versions and first plots.

## Layout

| Path | Content |
|---|---|
| `src/rebco_ai/` | Package |
| `tests/unit/`, `tests/reference/` | Fast tests; reference simulations with confirmed results |
| `docs/user/` | For users of the code (and for Claude sessions using it) |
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
