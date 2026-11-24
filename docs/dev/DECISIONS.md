# Decisions

Each entry: what was decided, by whom, when, and why. Do not delete superseded entries; mark them.

## D1 — Repository (2026-11-24, B. Auchmann)
The refactored code is its own repository, gitlab.cern.ch/auchmann/rebco_ai, checked out at
`~/Documents/rebco_ai/code`, inside the old research repository (github.com/bauchmann/rebco_ai), which
ignores `code/`. Development happens on the Mac. lxplus/HTCondor is for production runs and GPU work.
The old code stays where it is, read-only, as the reference.

## D2 — Language architecture (2026-11-24, B. Auchmann)
Python API, drivers and run reports; performance kernels in C++ with CUDA, bound with nanobind
(build: scikit-build-core + CMake), reusing Project-Rat code where it fits (MIT). Until the first
kernel lands the package is pure Python (numba allowed) so CI stays simple.
Consequences: the Mac has no CUDA (Apple GPU), so every kernel needs a CPU path that is tested on every
push. CUDA paths are tested with `-m gpu` on a machine that has one (lxplus GPU nodes / HTCondor).

## D3 — Run reports (2026-11-24, B. Auchmann)
Every computation writes one self-contained, offline HTML file: inputs, material laws, Ic fit,
thermal and electrical properties, runtime, memory, code versions and first interactive plots.
Spec: `docs/user/DOCUMENTATION_STANDARD.md`.

## D4 — Reference data in CI (2026-11-24, B. Auchmann)
Private reference data stays on EOS. CI reads it with a Kerberos login from masked CI variables
(`ci/fetch_reference_data.sh`). Open: which account (a service account is preferable to a personal one).

## D5 — Order of work (2026-11-24, B. Auchmann)
After the scaffold: the 2D (sc2d) core first, Cartesian and axisymmetric, with the 5-turn coils and the
14 T block-coil cross-section as reference tests. See `ROADMAP.md`.

## D6 — Licence (2026-11-24, B. Auchmann)
Open source; the licence itself is not chosen yet. Rat is MIT, which allows any choice. Copying from
GPL code (if CERNGetDP or FiQuS are GPL) would force GPL; until decided, none is copied.
