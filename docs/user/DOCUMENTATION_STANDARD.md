# Documentation standard for computations

**Every computation produces one run report:** a single self-contained HTML file that opens offline in
any browser. Nothing it shows may depend on files outside it. A result without its report is not a
result.

## What the report contains

1. **Identity**: run name, purpose (one sentence from the person or session that started it), date,
   who started it, where it ran (host, OS, CPU/GPU model, thread counts).
2. **Code**: `rebco_ai` version, git commit and whether the tree was dirty (with the diff attached if
   it was), versions of Python, numpy, scipy, numba, and of any external code (GetDP, FiQuS, Rat).
3. **Geometry**: interactive view of the mesh/geometry, the parameters that generated it, element
   counts and size statistics. **In 2D always to scale, with everything that was computed in ONE figure**:
   conductor, iron (its mesh, its boundary, its held nodes), heat-conduction blocks.
4. **Conductor and materials**, each with its source and validity range:
   - critical-current fit (which fit, its parameters, plotted Ic(B, θ, T) over the range used);
   - n-value, and how it was chosen;
   - heat capacity, thermal conductivity and electrical resistivity of every material, plotted over
     the temperature range used;
   - contact and insulation properties.
5. **Excitation and boundary conditions**: current, field and temperature against time, plotted.
6. **Solver settings**: formulation, time-stepping, tolerances, compression settings, preconditioner.
7. **Computation**: wall time, CPU time, peak memory, number of steps / Newton / Krylov iterations,
   warnings raised during the run.
8. **Results, first look**: the main outputs plotted interactively (loss against time, magnetisation,
   field harmonics, current distribution at chosen times, temperatures). **In 2D always a picture of what
   was computed, to scale**: |B| with field lines across conductor and iron, or the temperature field, at
   the recorded times with a slider to move through them (D14). A reader must be able to see at a glance
   whether the computation is the one that was meant.
9. **Data files**: name and checksum of every output file the report summarises, and where it is stored.

## Rules

- The report is written by the code, not by hand. Studies do not assemble their own.
- Inputs are recorded as they were USED (after defaults and unit conversion), not as typed.
- A run that fails or is killed still writes a partial report with what it had.
- Reports are archived next to the results (EOS for cluster runs).

## How it is done

`rebco_ai.post.report.RunReport` (see `USAGE.md`). In addition to the nine sections it writes **How to reproduce**:
the commands to get the code at the recorded commit, the embedded input files and driver script (downloadable
from the page), the command line, and all inputs as used. The whole record is also embedded as JSON
(`rebco_ai.post.report.load`), so a report can be read by a program as well as by a person.
