# Third-party code and data

Every file copied or adapted from another project is listed here, with its licence and origin.

## Code

| File in this repo | Origin | Licence |
|---|---|---|
| `src/rebco_ai/benchmarks/pancake3d.py`: `SUPERPOWER`, `jc_superpower` | the SuperPower Jc(T, B, theta) fit that FiQuS Pancake3D uses (material 'HTSSuperPower'): function CFUN_HTS_JcFit_SUPERPOWER_v1 of the STEAM material library (gitlab.cern.ch/steam/steam-material-library), parameters and functional form, transcribed for the research code on 2026-10-27 | no licence on the library. Published here by decision of the repository's owner (DECISIONS D17: "just publish the SuperPower fit parameters together with the FiQuS benchmark, but don't make it available otherwise"): with the benchmark that needs it, not as a conductor law |

## Data

| Path | Origin | Licence |
|---|---|---|
| `src/rebco_ai/materials/data/rri/13708690/` | Wimbush, Strickland, Pantoja (2021), Robinson Research Institute, doi:10.6084/m9.figshare.13708690.v1 | CC BY 4.0, unmodified |
| `src/rebco_ai/materials/data/rri/23536374/` | Pantoja, Wimbush, Strickland (2023), Robinson Research Institute, doi:10.6084/m9.figshare.23536374.v4 | CC BY 4.0, unmodified |
| `src/rebco_ai/materials/data/fits/` | our fits to datasets 13708690 and 23536374 | derived from CC BY 4.0 data; attribution in `data/README.md` |
| `src/rebco_ai/materials/data/babouche2026/ffj3155_fig1.json` | Babouche, Zurmuehle, Okada, Tsuchiya, Awaji, Senatore, Supercond. Sci. Technol. 39 085021 (2026), doi:10.1088/1361-6668/ae940e, fig. 1 (tape FFJ/SuperOx #3155) | CC BY 4.0; values READ OFF the published figure by us (a change that CC BY requires to be stated), 1-2 % |
| `src/rebco_ai/materials/data/babouche2026/sst_yp506_fig1.json`, `sst_yp506_tables.json`, `sst_yp506_mem_fig8.json` | same paper, figs. 1 and 8 (tape SST YP-506) and tables 1-3 | CC BY 4.0; figure values read off by us (1-3 %), table values typed from the paper |
| `src/rebco_ai/materials/data/fits/*_extended_ic.json` | our fits to the RRI datasets, extended with ratios of the table above | derived from CC BY 4.0 data |
| `src/rebco_ai/benchmarks/data/hts14/bh.txt` | ROXIE's B-H table BHiron2 (CERN) with the lamination filling factor 0.985 applied, as the 14 T block-coil benchmark defines its yoke | redistributed with the agreement of the benchmark's author, who confirmed that the table may be published (DECISIONS D13, D43) |
| `src/rebco_ai/benchmarks/data/hts14/yoke_*.npz` | our meshes of the benchmark's yoke (gmsh, from the key points in `benchmarks/hts14.py`) | ours |

Details: `src/rebco_ai/materials/data/README.md`.

## Reference VALUES from other codes (results, no code)

Numbers computed with another code and used as what a test compares with. No source of these codes is in this
repository.

| Where | Code | What |
|---|---|---|
| `src/rebco_ai/benchmarks/pancake3d.py`: `FIQUS_RAMP`, `FIQUS_DEFECT` | FiQuS (GPL-3.0), master 2026.10.1, run by us | voltages and currents of the Pancake3D benchmark; `tests/unit/test_benchmark_pancake3d.py` |
| `tests/reference/test_psi_stack.py`, `tests/reference/test_hts14.py`, `src/rebco_ai/benchmarks/hts14.py` | CERNGetDP (GPL-2.0-or-later), run by us on the two benchmarks | losses, field and stored energy |
| `src/rebco_ai/benchmarks/team7.py` | the TEAM 7 problem description (compumag.org) | the measured fields of the benchmark |

**Open (D43):** the SuperPower fit parameters in the first table come from the STEAM material library, which has no
licence. They are published with the FiQuS benchmark by the owner's decision D17. Before the repository is
mirrored outside CERN the owner asks the STEAM team; until that is answered the entry stands as it is.

## The extruded pair rule for needle elements (`src/rebco_ai/kernels/needles.py`)

The method (slicing along a common edge direction, the closed form along it, the split points and gradings, the
Gauss orders from the Bernstein ellipse through the integrand's complex singularities, the choice of the parallel
edges, the grouping of translated pairs) and the reference values in `tests/unit/test_kernels_needles.py` are those
of the htsbem code, taken from its authors' written description "Needle elements: Galerkin 1/R integrals over
long, thin triangles" (2026-11-06, htsbem commit 666d327), which was written so that the method can be
re-implemented without the code. No htsbem source file is in this repository; the compiled implementation here
follows the description's formulas and its reference implementation's logic. The authors state that the method is
checked numerically, not proven, and ask that it be described so and that htsbem be credited where it is used.

## CHOLMOD through cholespy (`src/rebco_ai/linalg/factor.py`, optional, D40)

Linked, not copied: an optional dependency (`pip install rebco_ai[cholmod]`). cholespy (Baptiste Nicolet, EPFL) is
BSD-3-Clause; the wheel bundles SuiteSparse's CHOLMOD, whose Core and Cholesky modules are LGPL-2.1-or-later, and
METIS (Apache-2.0). All compatible with GPL-3.0-or-later. Without it the code uses SuperLU, as before.

## roxie-api (`src/rebco_ai/roxie`, optional, D61)

Linked, not copied: an optional dependency (`pip install rebco_ai[roxie]`), CERN's MIT-licensed parser of ROXIE's file
formats. ROXIE itself is CERN's and licensed separately. One part of it is in this repository, adapted: `src/rebco_ai/coils/cos_theta.py` is ROXIE's coil-end routine
`coil_` (file `plancton.c`, Copyright CERN) written again in Python, and `tests/unit/data/roxie_coil_end_reference.json` holds that routine's results
for invented blocks (DECISIONS D81: on the owner's instruction, and published under this repository's licence with the owner's agreement of 2026-12-30). The values in
`tests/unit/test_coils_cross_section.py`, `tests/unit/test_roxie_iron.py` and `tests/unit/data/roxie/*_roxie.txt` are results of ROXIE 26.1 run by
us on invented magnets.

## Project-Rat's strip frame, Bezier connection and cloverleaf (`src/rebco_ai/coils/strip.py`, `joined.py`)

Adapted, written again in Python and modified, from rat-models (gitlab.com/Project-Rat/rat-models, snapshot of master
2026-10-08; Copyright 2022 - 2026 Jeroen van Nugteren, MIT licence): `strip_frame` from the analytic branch of
`src/darboux.cpp`, `bezier_between` from `PathBezier::create_control_points` in `src/pathbezier.cpp`, `cloverleaf` from
`PathClover::create_frame` in `src/pathclover.cpp` (the sequence of pieces, the control points, the default strengths).
The two files say so at their head and say what was changed. `perpendicular_radius` in `src/rebco_ai/coils/cct.py`
follows the construction of Rat's `DriveRCCT` and of the paper it implements; it is written from the paper's equations. The elliptic-bore relations in the same file are from L. Brouwer, "Producing
circular field harmonics inside elliptic magnet apertures with superconducting canted-cosine-theta coils", Phys. Rev.
Accel. Beams 27, 022402 (2024), DOI 10.1103/PhysRevAccelBeams.27.022402, CC BY 4.0: formulas, no code. The MIT licence's notice:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice
> and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS
> PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
> HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
> ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Linked, not copied

| What | Version, source | Licence | How |
|---|---|---|---|
| Project-Rat rat-common and rat-mlfmm | 3.003.2, snapshots of gitlab.com/Project-Rat master (2026-10-08), built by `docs/dev/profile_3d/rat_build.sh` | MIT | linked by the optional extension `ext/rat` (`_rebco_rat_fp32`, `_rebco_rat_fp64`) and by the benchmark driver `docs/dev/profile_3d/rat_bench.cpp`; no RAT source file is in this repository. RAT's notices ship with the build (`prefix/share/licenses`, from the next archive on) |
| nanobind | 2.9.2, PyPI, at build time only | BSD-3-Clause | the extension's binding layer, compiled into it (`NB_STATIC`) |

## Project-Rat's MLFMM (`src/rebco_ai/linalg/mlfmm.py`, `ext/rat/rat_ext.cpp`, `docs/dev/profile_3d/rat_bench.cpp`)

Nothing of Project-Rat (gitlab.com/Project-Rat, MIT) is copied into this repository. `rat_ext.cpp` and
`rat_bench.cpp` are our own code against RAT's public API, which link rat-common and rat-mlfmm when they are built
(`ext/rat/build.sh`, `docs/dev/profile_3d/rat_build.sh`); `linalg.mlfmm` calls the extension in process, or talks
to `rat_bench` as a separate process when the extension is not there (DECISIONS D34).
