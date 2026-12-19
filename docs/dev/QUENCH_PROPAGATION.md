# Quench step 2: propagation along the magnet, with a generic h-p scheme

2026-12-19. The design, written before it is built (D46). Step 1 (`LTS_QUENCH.md`) is a cross-section: every
cable has one temperature along the magnet. Step 2 lets the temperature vary along the magnet, so that a quench
can start in a short piece of one turn, grow, be detected, and meet the heaters' quench and the quench-back of
the rest. The owner's condition (2026-12-19): the adaptivity is to be "a proper generic algorithm, not trying
to guess what is a quench front"; h-p, unless h alone is shown to be better.

## 1. The model

- **Fields**: the strand model of the cross-section as it is. The field is two-dimensional, each winding has one
  current, magnetisation and coupling currents are those of the cross-section. A quenched piece changes the
  winding's resistance and nothing else in the field model.
- **Heat**: T(x, y, z, t). In the cross-section the discretisation of step 1 stays: the cables' nodes, the nodes
  through the insulation, the heater strips. Each node becomes a LINE along z with a temperature T_i(z, t):

      T(x, y, z) = sum_i phi_i(x, y) T_i(z)

  with the cross-section's capacity lumped per line as in step 1, conduction along z in the cables (copper,
  k(T, B, RRR) times its area; the insulation's is left out), and the cross-section's conductances acting
  between lines at the same z.
- **The winding is one conductor**: at the magnet's ends each cable continues into the next one of the
  electrical order (`RoxieCoil.electrical_order`), through a head of stated length with the cable's own
  properties. A quench runs round the head into the neighbouring half-turn as well as through the insulation.
- **Resistance and heat**: per cable the integral over z of E(I, T(z), B) and of E I; the coupling losses of
  the cross-section go to every z alike.
- **The start**: a piece of one cable above its current-sharing temperature (length and temperature given), or
  a heat pulse on a piece. The minimum propagating zone is found by the run, not assumed.
- **What it is not**: no variation of the field along z (no coil heads in the field), no helium, no heat along
  the insulation or the heater strips, heaters uniform along z (the LHC strips' copper-plated pattern is not
  resolved). Stated as limits.

## 2. The space: every line has its own h-p mesh

Each line i has its own partition of [0, L] and its own degree per element. That is a conforming space (the
cross-section's functions times any 1D space per node), it needs no hanging-node constraint because the
adaptivity is in one dimension, and it puts unknowns only where a line needs them: a magnet with one quenching
turn has a few hundred unknowns on that turn's lines and two per line elsewhere. One mesh shared by all lines
(a tensor product) would carry every front of every cable on all 4000 lines.

- Basis per element: the two vertex functions and the integrated Legendre (Lobatto) functions of degree 2 to p.
  Hierarchical, so raising the degree adds a function and changes none.
- Terms on one line (capacity, conduction along z, sources): Gauss quadrature per element, enough points for
  the nonlinear laws (the enthalpy is integrated, not lumped).
- Terms between lines (the cross-section's elements: a triangle of a cable, a layer of insulation, a link):
  quadrature on the union of the breakpoints of the element's lines. In 1D the union is a sorted merge.
- Enthalpy form. The step's equation is tested with the constant, which is in every space, so the heat is
  conserved to the Newton tolerance on any mesh and across any change of mesh. Nothing is projected and no
  transfer is booked: the old solution is a function that is evaluated where the new mesh integrates it
  (Rothe's method: time first, then a space per step).

## 3. The algorithm, as built (`thermal.lines`)

After a step's Newton iteration has converged on the present space, every element gets a **local reference
solution**: the equation solved on that element alone, cut in two and with the degree raised by one, its end
values kept. Residual and Jacobian come from one assembly on that finer space; the solve is a small dense one per
element. What the reference adds to the solution is the error estimate, in kelvin.

1. **Refine** where the estimate exceeds the tolerance. How, is decided by projecting the reference on every
   candidate (H1 seminorm, end values kept, which in 1D is a sum of squares of Lobatto coefficients): the degree
   raised by one, or the element cut with any pair of degrees for the halves that adds at least one unknown.
   The largest drop of the projection error per added unknown wins. This is Demkowicz's automatic h-p scheme in
   its one-dimensional form, with an element-wise reference in place of a global fine solve.
2. **Coarsen** where a function carries less than a tenth of the tolerance: the top Lobatto function is dropped,
   two siblings that their parent represents to that accuracy are merged. A step that only coarsens keeps its
   solution; the next step starts on the smaller space (no pass is spent on it, and no heat is moved by a
   projection).
3. **Repeat** the step on the new space until no estimate is over the tolerance.

No quantity of the physics enters: no front, no current-sharing temperature, no bend of a profile.

Four things were found by running it, and are part of the method now:

- **The first rule chosen was wrong.** Comparing "next Lobatto function" with "cut at equal degree" by their
  drop of the step's energy per unknown raised the degree to 7 at a kink before it cut: the comparison is
  short-sighted where the convergence in p is algebraic. The projection competition, which offers cuts with
  LOWER degrees at equal cost, cuts there.
- **The estimate must not be the error of one step.** With the step's own operator (capacity over dt) the
  reference measures what one step's increment lacks, and that falls with the step. A feature that grows slowly
  was then never refined for, however wrong the solution had become; when a long step finally showed it, the
  correction looked like a time error and the step control stalled. The operator of the local problem now has
  the capacity over the solution's own time scale in the element, tau = |T - T_ref| / |dT/dt|: what the finer
  functions would hold had they been there while the solution became what it is.
- **Space and time tolerances cannot be equal.** The time step's error is a divided difference of solutions on
  different meshes and sees their differences: with equal tolerances half the steps were rejected (545 of
  1067 on a test). The space tolerance is `space` = 0.2 of the step's.
- **Coupled lines refine one after the other.** A line that is refined makes its neighbours in the
  cross-section non-uniform, which shows in the next pass. Two options cut the passes: `eager` (a pass that
  refines takes along every element over that fraction of the tolerance) and `leap` (several cuts at once
  where the estimate is far over the tolerance). The quench model uses 0.4 and 2; the defaults are off.

With `z_uniform` (nothing in laws and source depends on z itself) lines that are uniform and coupled to uniform
lines only are left out of the estimate: in a magnet with one quenching turn that is all but some fifty of
three thousand.

**h alone or h-p?** `p_max = 1` is the h-only scheme of the same code. On the bistable front (exact speed and
profile) at a tolerance of 1e-4: h-p 47 unknowns, h alone 343, the same error (the time step's). On the LHC
dipole's quench front the scheme uses degrees up to 4 with elements of 1 to 2 mm at the fronts.

## 4. Tests that land with it

- A smooth manufactured solution: the error falls exponentially with the unknowns (p is chosen).
- A solution with a kink: h is chosen at the kink, p away from it.
- The bistable equation u_t = u_zz + u (1 - u)(u - a): a travelling front with the exact speed
  (1 - 2a) / sqrt(2) and an exact profile. Speed and profile to the tolerance; the fine elements travel with
  the front and the mesh behind it coarsens; h-only against h-p at equal error.
- Heat conserved to the Newton tolerance through refinement and coarsening, with a steep c_v(T).
- Two coupled lines with different meshes against one fine tensor mesh.
- The cross-section model: a quench model that is uniform along z reproduces step 1.

## 5. The case asked for (owner, 2026-12-19)

LHC dipole at nominal current. A quench starts in a high-field turn over a minimum propagating zone; it grows
to the detection threshold of 100 mV, which must hold for 20 ms; then the heaters on the outer layer fire; they
quench the outer layer; the current's fall drives coupling losses that quench the rest (quench-back); the run
goes to 1 % of the current. Reported: the energy balance of the whole.

## 6. As built (`em2d.strand_quench_z.QuenchAlong`)

- Every node of the cross-section's heat model is a line (`thermal.lines.from_heat_model`): 3072 for the LHC
  dipole's 320 half-turns with the insulation resolved in three layers.
- The half-turns are joined end to end in the electrical order through 1 mm of their own copper. Each line has
  the length `turn_length`: the heads are straight cable in the cross-section's field with the cross-section's
  neighbours.
- Field and heat are iterated per step as in step 1; the lines take their own steps inside (BDF2 with error
  control), with the windings' currents interpolated between the two field states. Where the second field
  solve changes nothing the lines are not stepped again.
- Persistent currents and interfilament time constants see each cable's MEAN temperature along z.
- The symmetry is gone: the strand model must hold every turn.
- A thermal runaway of a cable takes steps of 20 to 40 microseconds (1 K per 20 us at its start): the cost of a
  run is the number of line steps, about 25 per millisecond of quench while a front runs.

## 6b. Heater strips that heat in sections (owner, 2026-12-19: "important and SHOULD be modeled")

Source: Rodriguez-Mateos et al., "Quench heater experiments on the LHC main superconducting magnets", EPAC 2000:
the dipoles' strips are 25 um of steel, 15 mm wide, copper-plated over 400 mm of every 520 mm (120 mm heat);
70 W/cm2 at the start with a circuit time constant of 77 ms (the power's is half of it, the 38.5 ms of the
ROXIE input); 0.075 mm of polyimide and 0.025 mm of glue to the coil; heater delays measured at nominal current
25 ms (high field) and 35 ms (low field), simulated 28 ms; propagation 15 to 20 m/s.

- `heaters=[dict(..., pattern=(heated, period, start))]`: the strip's power is P0 where (z - start) mod period
  < heated and zero elsewhere.
- The strip's lines and those through its insulation conduct nothing along z, so their temperature JUMPS at a
  section's end. `LineMesh(brk=)`: a line may have two unknowns at a breakpoint. Without it a continuous space
  was refined without end at every section end (the first trial did not finish in ten minutes on five cables).
- **The estimate was blind to it at first.** The reference was solved element by element with the neighbouring
  lines held; the four lines of one cable, which its copper ties together, could then not move together, and the
  variation along a cable under a patterned strip was estimated a hundred times too small. The cables' lines
  kept one element each and the cable quenched at once and 6 ms late. The reference is now ONE sparse solve for
  the added functions of all estimated lines.
- Invented coil, five cables, two sections per metre, 9 kA: the cables under the sections are resistive at
  about 10 ms and the normal zones then grow along the cables. With 20 fronts the model has 8900 unknowns and
  takes 125 s for 4 ms.
- **Not yet run on the LHC dipole.** 64 covered half-turns with 29 sections each are some 3700 fronts at once:
  about 1.6 million unknowns for some 10 ms, against 20 000 with uniform strips. In the present Python assembly
  that is days. It needs compiled assembly, or a model that uses the pattern's period, before it is run.

## 6c. Speed (2026-12-19, after the owner chose "compile the assembly")

The profile of the phase with many fronts said otherwise than the plan: 42 % in the sparse factorisation (redone
at every Newton iteration), 18 % in the element sums, 10 % in sorting matrix entries. Compiling the sums alone
gives 1.2. What was done, on the invented coil with a patterned strip (20 fronts, 1 ms of quench): 29.1 s -> 11.2 s.

- One factorisation per solve; later Newton iterations by GMRES with it (a new one where GMRES fails).
- The matrix pattern once per space.
- `redo` = 3: a step whose estimate is within three space tolerances stands, and the next step starts on the
  refined space. Passes per step 3.6 -> 1.7.
- Coarsening only where the reference calls the element over-resolved (it had been undone by the next passes).
- Newton gives up after 12 iterations.
- numba for the two element matrix sums.

**What `redo` costs.** Normal length (m) at 8.5 / 9 / 9.5 / 10 ms on that case:

| tolerance (atol, rtol) | redo | | | | | wall |
|---|---|---|---|---|---|---|
| 0.05 K, 2 % | 1 | 0.338 | 0.753 | 1.034 | 1.285 | 92 s |
| 0.05 K, 2 % | 3 | 0.306 | 0.722 | 1.012 | 1.261 | 46 s |
| 0.2 K, 5 % | 1 | 0.243 | 0.621 | 0.989 | 1.252 | 26 s |
| 0.2 K, 5 % | 3 | 0.000 | 0.332 | 0.782 | 1.098 | 10 s |

The onset of the quench under a heater is what moves: 0.03 ms late with the default tolerance and redo 3,
0.15 ms with the loose tolerance, 0.5 ms (6 %) with both loose. The default tolerance with redo 3 is the better
buy; the loose tolerance should not be combined with it where a heater delay is what is asked.

**An independent review for speed** (an agent with the code and no conclusions of mine, at the owner's
suggestion) found four more things, prototyped two, and they are in: 11.2 s -> 5.2 s on the same millisecond,
with the same normal length to six digits.

- The whole run of the lines was repeated inside an outer step whenever the second field solve differed by more
  than `tol` (1e-5), which changed the cables by 1e-4 K: 48 % of the time on the profiled step. `Lines.replay`
  redoes the first run's steps on its spaces without the estimate, Newton started from its solutions (a ninth of
  the cost); a full run again only where a replayed step's time error is too large.
- The factorisation with minimum degree on A + A^T and the pivots kept on the diagonal: a third of COLAMD's fill
  and time here (I had tried the ordering without the symmetric mode, which is ten times SLOWER, and dropped it).
  A residual check falls back to the default.
- The estimator sorted a matrix pattern it used once; its matrix is built from the raw entries now.
- The old solutions' enthalpy was evaluated at every Newton iteration.

Its measurements for what comes next:
- At the present sizes (8 to 10 thousand unknowns, 470 thousand matrix entries per assembly) a GPU does not
  pay. At the 1.6 million unknowns of the LHC dipole with patterned strips it would, for the laws and element
  sums, but only together with a solver that needs no global factorisation.
- Such a solver: GMRES with one block per cable (its four lines together, every other line alone) takes 10
  iterations on a sampled Jacobian; a block per line 54; point Jacobi 191. Measured on one matrix, not built.
- Single precision (the Mac Pro's GPUs): sound as the preconditioner only. A float32 factorisation under a
  double residual converges in 4 GMRES iterations; but 8 % of the quadrature points have an enthalpy change
  below float32's resolution, so state, enthalpy, residual and the convergence test must stay double.
- What remains on the CPU: factorisation 22 %, material laws about 25 % (tables would remove most).

## 6d. The estimate again, and a solver without a whole factorisation (2026-12-19, afternoon)

**The estimate was wrong a third time** (owner, on 1000 elements on a line of the LHC run with uniform strips:
"that's just wrong"). The lines were insulation lines between outer-layer cables at rest, 650 elements each at
the shortest length; of 92 000 unknowns, 28 000 elements were on such lines and 11 000 on cables. The reference
kept the present unknowns and freed only the added functions. An insulation line conducts nothing along z and
follows its cables, so a cable's error of 0.03 K appeared on it as a sawtooth of that size between its kept
vertices at ANY mesh size. The reference is now solved for all unknowns of the estimated lines, and the estimate
is its distance from its own projection on the present space.

**Blocks** (`Lines(blocks=)`, the quench model: one block per cable, cables whose ends are joined together).
Newton's systems and the estimator's by GMRES with the blocks factorised and the couplings between blocks
iterated; the whole matrix only where that does not converge. About 13 iterations per solve on the benchmark;
the same results to all printed digits; 11.0 s -> 8.4 s there, and the factorisation is no longer in the
profile's first lines (assembly and material laws are: 55 %). Two things on the way:
- Line after line inside a block the factorisation was four times SLOWER than that of the whole matrix (fill
  across the block's width); the blocks' own minimum-degree order removes it.
- Joined half-turns in separate blocks: one solve in three fell back to the whole matrix. A joint is as strong
  as the copper it joins; linked lines are one block now.
This is the form both GPU routes need (independent banded blocks, matrix products, element sums): the cluster's
in double precision for the whole step, the Mac Pro's in single precision for the blocks' solves only, with
state, enthalpy, residual and convergence test in double (section 6c).

**The estimate, a fourth time: thermal runaway.** In the LHC run a heartbeat inside the steps showed estimates
of up to 160 tolerances that refinement could not reduce, every step using all its passes, from the moment the
heaters' cables ran away. The reference has the capacity over the solution's time scale, not the step's; where
the source grows with the temperature faster than that capacity takes up, the operator has no equilibrium to
describe and turns indefinite. A source's destabilising slope is now left out of the reference's operator (the
residual keeps it). On the patterned-strip benchmark, normal length (m) at 8.5 / 9 / 9.5 / 10 ms, with the
block solver:

| tolerance (atol, rtol) | redo | | | | | wall, before -> now |
|---|---|---|---|---|---|---|
| 0.05 K, 2 % | 1 | 0.336 | 0.754 | 1.035 | 1.286 | 92 -> 41 s |
| 0.05 K, 2 % | 3 | 0.333 | 0.751 | 1.034 | 1.293 | 46 -> 15 s |
| 0.2 K, 5 % | 1 | 0.259 | 0.650 | 1.034 | 1.321 | 26 -> 8 s |
| 0.2 K, 5 % | 3 | 0.012 | 0.408 | 0.924 | 1.205 | 10 -> 7 s |

The reference row is unchanged to three digits; the default tolerance with redo 3 is now within 1 % of it at a
sixth of this morning's cost. The benchmark millisecond: 29.1 s at the start of the day, 3.5 s now.

## 6e. What here runs beside something the toolkit already has, and why

Owner's rule, 2026-12-19 (relayed by the coordinating session): do not add a parallel algorithm where an
existing one can be extended; where a new one is needed, say why the existing ones do not serve and when the
new one is to be used. A later reorganisation into one code for LTS and HTS is intended; it is not started here.
`thermal.lines` was written before the rule. What it has of its own:

| In `thermal.lines` | In the toolkit | Why not that one, and what should happen |
|---|---|---|
| GMRES | `linalg.gmres.fgmres` | **No reason: replaced.** I had used scipy's, which is left-preconditioned and stops on the preconditioned residual, the trap `fgmres` was written against; `fgmres` also takes an inexact or single-precision preconditioner and an array library, which the GPU routes need. Same results, 3.5 s -> 3.1 s on the benchmark. |
| Sparse LU (`_factor_solve`: minimum degree on A + A^T, pivots on the diagonal, checked) | `linalg.factor.factorize` (dense LAPACK, CHOLMOD or the caller's SuperLU) | The line matrices are very sparse and not symmetric, so neither the dense nor the CHOLMOD route applies; the ordering is what counts. It should become an option of `factorize`, not stay a function here. |
| Blocks as preconditioner (`Lines(blocks=)`) | `thermal.fem.HeatModel.step`: the symmetric part factorised whole | New, and wanted more widely: for any insulated winding (owner, same day). To be offered to `HeatModel` with the blocks given per node, in place of a second preconditioner there. Not for windings without insulation between conductors; to be measured there. |
| Newton with a source and its slope | `HeatModel.step` (Newton-Krylov, sub-steps where the implicit balance folds in `StrandQuench._heat`) | `HeatModel` is nodal on one fixed mesh with a lumped capacity; here the space changes within a step and the capacity is integrated. The iteration is the same in kind. A fold is handled by the step control here, by explicit sub-steps there: one of the two should go. |
| BDF2 with a third divided difference as error estimate, at the new space's vertices | `linalg.stepctl.LTEController` (Euler and BDF2, state vectors of fixed length) | The states live on different spaces from step to step, so the controller's stored history cannot be differenced as it is. It should take a function that evaluates an old state where the new one lives; then this one goes. |
| The error estimate and the h-p choice | `em3d.adapt` (windows along a tape from the bend of a temperature) | Different by the owner's direction: no property of the solution may enter. `em3d.adapt`'s transfer between meshes is not needed here (Rothe). Which of the two a 3D sheet model should use is open. |
| `QuenchAlong` | `StrandQuench` | A subclass: it reuses the cross-section's heat model, laws, heaters, detection and stepping, and replaces the heat step. |

## 7. Open, and the owner's

- The coil heads: taken as a length of cable with the straight part's field. A lower field there slows the
  quench round the head; the 2D field model has nothing better to offer.
- The tolerance's default (0.1 K + 1 % is the first guess, to be fixed on the tests).
