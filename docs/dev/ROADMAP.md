# Roadmap

Phases are ordered; items inside a phase can run in parallel sessions when they touch different files.
Status markers: `[ ]` open, `[~]` in progress, `[x]` done.

## Phase 0 — Scaffold
- [x] Repository, CLAUDE.md, docs skeleton, CI with unit and reference tiers
- [x] Licence: GPL-3.0-or-later, Copyright CERN (D6)
- [ ] EOS reference-data area and CI account (D4); first reference bundle uploaded
- [ ] Migration map: every old module → new home, or "not ported" with a reason (`MIGRATION_MAP.md`)

## Phase 1 — Foundations
- [ ] Run-report library (D3): provenance capture (inputs, versions, git state, runtime, peak memory),
      HTML writer with embedded interactive plots
- [ ] Materials: Ic fits (Fleiter with the low-field fix, Senatore, RRI data), cp, k, ρ — each with
      its data source and validity range recorded in the report
- [ ] Profiling study on the 2D reference cases: where does the time go in the old code; which kernels
      go to C++/CUDA, and what can Rat supply (H-matrix/MLFMM, Biot-Savart)

## Phase 2 — 2D core (D5)
- [ ] T-V-ψ thin-sheet, Cartesian and axisymmetric
- [ ] Reference: small 5-turn coils; 14 T block-coil cross-section (`../block_benchmark`)
- [ ] BEM-FEM non-linear iron and permanent magnets
- [ ] Mortar coupling between layers
- [ ] 2D thermal with multi-node insulation contacts

## Phase 3 — 3D core
- [ ] T-V-ψ 3D, mortar contacts, iron
- [ ] Reference: FiQuS benchmark (`../fiqus_benchmark`)
- [ ] 3D thermal; T-ψ bulk eddy currents (check what the old code actually implements first)
- [ ] GPU paths for the matvec and near field

## Phase 4 — Cables and homogenisation
- [ ] Cable generator: stack, Roebel, T², DTM, SCSC, oblong SCSC
- [ ] Homogenised models for screening-current loss and field-quality distortion, 2D and 3D,
      validated against the resolved models; SCSC and oblong SCSC are the hard cases
