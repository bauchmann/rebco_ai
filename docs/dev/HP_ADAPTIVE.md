# An h-p adaptive scheme on sheets: meshes that follow a front, and order where it pays

2026-12-10. The design, written before it is built (D46). It follows the owner's direction recorded as D54:
the decoupled heat mesh (0.108.0) and `em3d.adapt` (0.110.0) are to become properly developed and tested
features; a fast front needs a mesh that follows it; higher order is to enter as part of an h-p scheme, "so
nothing that does not need refinement is refined, higher orders are used where they pay off, and same for mesh
refinement". Conductors with fast, sharp fronts (LTS: tens of m/s, millimetres to centimetres wide) are in
scope: nothing in the machinery may assume a REBCO hot spot.

## 1. What exists, and what it lacks

- `racetrack_winding(refine=[(u0, u1, k)])`: cells cut into k along the tape inside windows, the count across
  constant, so the cut lines run across the whole tape and the mesh conforms without hanging nodes.
- `em3d.adapt`: `nodal_projection` (L2, in a chart both meshes share), `state_transfer`, `heat_transfer` with
  the heat booked, `hot_windows`. Used ONCE per run, by a function of one benchmark
  (`racetrack_quench.refine_at_hot_spots`).
- A heat mesh of its own (`Conduction(heat_mesh=)`, D50).
- Lacking: a loop (refine again, coarsen behind); an indicator that is not a temperature in kelvin; a book of
  the magnetic energy lost or gained at a switch; evidence that switches do not accumulate an error; any
  element order above one; a case with a front that travels.

## 2. Stage A: the mesh follows the front (h, along the tape)

**The loop.** A run is a sequence of segments. A segment runs on one pair of meshes (currents, heat) until the
end or until the *monitor* asks for a new mesh; then the windows are recomputed, both meshes rebuilt, the state
carried, and the run goes on (`run(x0=, t_start=)`). The generic driver knows nothing about windings:

    adapt.run_following(build, t_end, run, k=, value=, scale=, kind=, refine=, coarsen=, margin=, guard=, ...)

- `build(windows) -> Stage`: the user's (or a benchmark's) function from a list of windows (u0, u1, k) along the
  tape coordinate u to the model, its heat model, the charts of both, and the coordinate u of every element.
  This is the only place where geometry enters. `racetrack_quench` supplies one; the two-sheet tape another.
- The indicator: a number per station along the tape, the same on every mesh. As first written here it was the
  jump of the temperature between neighbouring stations over a scale. Two things were wrong with that, found
  on the first runs. A jump between stations falls when the mesh is refined, so what was refined would be
  coarsened for being fine: derivatives are taken instead, per BASE cell. And the slope marks everything behind
  a front, where the temperature keeps rising towards the place the quench started: the windows only grew.
  What first-order elements cannot represent is the BEND, h_base^2 |f''|; a front has it, a steady slope has
  not. Taken between fine stations the second difference multiplies the temperatures' scatter by the square of
  the cut, and the windows flickered; taken between the means of the base cells it is quiet. So: the bend over
  a base cell, between base cells, over a scale (a number or per station: the margin to current sharing for a
  superconductor; 1 K is the plain case). `adapt.change_per_cell`; the slope is kept as `kind="slope"`. The
  quantity watched is the temperature by default and anything per element on request (the current density).
- **Refine** where the indicator exceeds `refine`, widened by `margin` on both sides. **Coarsen** where it is
  below `coarsen` (< refine: hysteresis) and the stretch is outside every margin. Windows are merged and snapped
  to the base cells, so that meshes of different segments differ by whole base cells only.
- **The monitor** stops a segment when a station above `refine` comes within `guard` of the end of its fine
  window (the front is about to leave it), or when a fine stretch larger than a stated fraction of the fine
  elements has fallen below `coarsen`. `guard` < `margin`; the distance margin - guard is what the front may
  travel between two switches. With a front at v the cadence is (margin - guard) / v: 30 mm and 20 m/s give a
  switch every millisecond, about 20 to 30 time steps if the front is to cross an element per step. A switch
  must therefore cost no more than a few steps. Measured today: set-up 5 s against 3 s per step at 7000
  triangles (dense). That is acceptable; cheaper (keeping the pair integrals of the elements that did not
  change) is noted in section 6 and not built first.
- **Why windows and not element-wise marking.** The owner's rule, constant count across and adaptivity along,
  makes every refinement a set of whole rows of cells; a row is cut or not. That is a 1D marking problem, has no
  hanging nodes, and is what a front along a tape needs. In a winding the rows of all turns at one azimuth are
  marked together where the user's `build` says so (a hot spot through the winding) or separately (a front
  running along the tape turn after turn); the driver does not care.

**The transfer, repeated.** Each switch is the projection of 0.110.0. Two things are added.
- *The magnetic energy is booked.* W before and after the switch go to the model's book as
  `energy["transfer"]`, as the heat's difference already does, so that the balance of a run with switches
  closes with the transfers named.
- *Coarsening.* The same projection, fine to coarse. It is conservative for the heat (enthalpy) and it removes
  what the coarse mesh cannot hold; that part of the magnetic energy is booked, not hidden.
- Nested meshes would make refinement exact. They are not available with well-shaped elements and a constant
  count across: bisecting only the edges along the tape nests, but turns each cell into two fans of slivers
  that span the whole old cell, which resolves nothing between the two lines of nodes. So the transfer stays a
  projection, exact for what is linear on a cell and in error by the cell's twist mode. The requirement is
  therefore put on the result: **switching must not accumulate**. Tested as such (section 5).
- The step controller's history is carried where the meshes allow (the step size; not the predictor), so that
  a switch does not restart the run with a short step. In 0.110.0 it does.

## 3. Stage B: order per element, heat first (p)

**The space.** Hierarchical: the vertex functions of today (P1) plus one quadratic function per EDGE that has
been enriched (the product of the edge's two vertex functions). An element is second order when its three
edges are enriched; an edge between a second-order and a first-order element is simply not enriched or
enriched, and the space conforms either way: no constraint rows, no hanging unknowns. The order is thus a flag
per edge, which also allows enrichment along the tape only or across only. Unknowns: vertices plus flagged
edges.

**Heat (`quench.Conduction` on sheets, then `thermal` in 2D).** Sparse, and the smooth field of the problem:
this is where p is expected to pay and where it is cheap to build. What changes:
- The capacity can no longer be lumped at the nodes (the quadratic functions have no nodal mass of their own),
  so the enthalpy is integrated by a quadrature that is exact for the products met (6 points per triangle),
  inside the Newton iteration that the heat step already has. The energy stays exact for any step: the book is
  the integral of h(T) by the same quadrature.
- The quadratic temperature can overshoot at a sharp front, below the bath or above the peak. That is the
  known price of order at a discontinuity and the reason why p is not used there: the indicator of section 4
  sends a front to h.
- The transfer W to the current mesh (D50) is the mean over a current triangle of the heat functions; it takes
  the edge functions as it takes the vertex functions. The law keeps seeing one temperature per current
  triangle (D50's stated limit, unchanged here).

**Currents (the stream function).** The same hierarchical edge functions give a sheet current density that is
linear on a triangle. What that needs: pair integrals of linear densities (far: the existing point rules;
near: the closed-form potentials of linearly varying sources on a triangle, which are in the literature and
would be written here), the law at three points per triangle in place of one, and the compressed operators
and the field evaluation taught the new functions. That is the largest piece of the programme, and where it
pays is not obvious: the current density is smooth in the normal zone and in ohmic sheets, and has kinks in
the critical state, where the quadrilateral study (D53) already showed a richer cell losing to plain
triangles. **So it is measured before it is built**, as the quadrilaterals were: a stand-in with brute-force
integrals on the plate and the strip, both laws, P1 against P1 + edge functions at equal unknowns. The
potentials psi and V of a contact model are smooth and sparse and are enriched with the heat's machinery if
the stand-in for the currents says no.

## 4. Stage C: choosing h or p (the indicator decides, per station and per edge)

Two questions per place: is the error large, and is the field smooth there.
- **How large**: the jump of the gradient across the edges that run across the tape (for the heat: of the heat
  flux along the tape; for the currents: of the current density), scaled as in section 2. This is the
  indicator of stage A, per edge.
- **How smooth**: for a smooth function the jumps on consecutive edges along the tape are nearly equal (each
  is h times the second derivative); at a kink or a front one jump stands out. The ratio of a station's jump
  to the mean of its neighbours' is the smoothness measure: near 1, enrich (p); large, cut (h).
- **And back**: an enriched edge whose quadratic coefficient is below a tolerance relative to the linear part
  loses its enrichment; a fine stretch below `coarsen` is coarsened. So nothing stays refined or enriched that
  does not need it.
- The thresholds are parameters with defaults fixed by the test cases of section 5, not constants of the
  method.

## 5. Tests and cases that land with each stage

- **A (unit)**: a state carried through n refine-coarsen cycles on a small coil: the magnetic energy and the
  heat drift by no more than n times one switch's stated error and the books close with the transfers named;
  the monitor's triggers on synthetic indicators; windows snapped to base cells; a run of several segments
  against the same run on the union of its fine meshes.
- **A (the case that needs it)**: a straight two-sheet tape whose stabiliser sits behind a resistive layer
  (QUENCH_YARDSTICK.md section 6: fronts at 1.5 to 30 m/s) with the interface resistance low enough that the
  front is a few millimetres wide, long enough that a uniform fine mesh is expensive. Compared: front speed
  and voltage against the uniform fine mesh, at what wall time. A second parameter set with an LTS-like
  margin and speed (no REBCO law in the machinery; the law is an argument) is run to show the cadence holds.
- **B (unit)**: a manufactured smooth solution on a strip converges at third order in the L2 norm with the
  edges enriched and at second without; mixed orders conform (a field continuous across a p1/p2 edge); the
  energy book closes to round-off with the enthalpy quadrature; with no edge enriched the results are today's
  to round-off.
- **C**: on the travelling front the scheme refines at the front and enriches behind it, and beats both the
  uniform fine P1 mesh and the h-only run of stage A at equal error, or the note says where it does not.

## 6. Not in the first build, noted

- Keeping the pair integrals of unchanged elements across a switch (the set-up of a switch is O(N^2) today),
  and rebuilding only the changed blocks of the compressed operator.
- Refinement across the tape (the owner's rule keeps the count constant; a striated or twisting current
  pattern might ask for it one day).
- Volume conductors (`em3d.volume`): the transfer is for sheets.
- Order above two.

## 7. What is the owner's to decide

Nothing blocks stage A or the heat part of stage B. One point is reported rather than decided here: if the
stand-in of section 3 shows that second-order CURRENTS do not pay at equal unknowns in the critical state, the
h-p scheme would enrich the heat and the potentials and leave the stream function at first order, refined by h
only. Building second-order currents regardless is then a choice between two routes for the tool, and goes to
the owner with the measured numbers, as D53 did.

## 8. Stage A as built (0.112.0)

- `em3d.adapt.change_per_cell`, `new_windows` (the monitor, a pure function of the stations' indicator and the
  present windows) and `run_following`; `Model3D.run(stop=, dt_start=)` and `last["dt"]` underneath, so that a
  segment ends where the monitor says and the next begins with the step the last one had.
- `benchmarks.travelling_front`: the case. One stabilised sheet at 20 K with a margin of 10 K (4.2 K was tried
  first and is not a case without cooling: the ramp's own loss warms a tape of bare copper by kelvins, its heat
  capacity is a hundredth of that at 20 K). 300 A of 400 A, heater in the middle: two fronts at 3.5 m/s, a few
  millimetres wide. The base mesh (4 mm) has them at 3.9 m/s.
- **Measured, 0.2 m of tape, cut into 4 where the temperature bends by more than 2 K per base cell:** front
  speed 3.477 m/s against 3.46 on the mesh cut everywhere and 3.89 on the base mesh; eight segments, in the end
  three windows (the two fronts and the bump the heater left) with coarse cells between and outside.
- **On 1 m of tape, cut into 8, to 400 K:** 52 s against 596 s on the mesh cut everywhere (2848 triangles at
  most against 8000), front speed 3.431 against 3.43 m/s, 400 K at 0.061997 s in both; the base mesh has
  3.82 m/s. 17 segments: a switch every 2 to 3 ms, 10 to 30 steps apart. The window at the heater grows as the
  zone heats towards 400 K (its temperature profile bends); the two at the fronts keep their width.
- **Switching does not accumulate** (`test_a_state_carried_back_and_forth_does_not_drift`): on a two-turn
  winding, four trips to a mesh cut into 3 and back change the magnetic energy by 6e-7, 1.1e-6, 1.5e-6, 1.9e-6
  on triangles (each trip less than the one before), and by 1e-13 on quadrilateral cells, which give the state
  back exactly. The heat's change is in the book to round-off. On a flat strip the meshes nest and the heat
  booked to the transfers is zero to round-off.
- The magnetic energy that a switch changes is returned (`energy["magnetic_transfer"]`, and per segment), not
  yet entered in the model's own book: the books of `Model3D.run` start at zero in every segment, and the
  segments' books are returned as they are.
- Not yet: a stage builder for the racetrack winding (its windows are shared by all turns; `refine_at_hot_spots`
  remains the one-switch form there); the relative scale from a law (the user gives it); keeping the pair
  integrals of unchanged elements across a switch.
