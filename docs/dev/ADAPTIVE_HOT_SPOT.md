# The adaptive step: refine where the hot spots are, once, and carry the state over

Item (4) of the solver programme in the form DECISIONS D51 arrived at. Written before it is built (D46).

## 1. What is asked

QUENCH_YARDSTICK.md section 8: a window that is fine along the tape at the hot spot, with a constant count
across, gives the uniform fine mesh's quench at a third of its cost. There the window was put by hand, where the
heater is. In a use the place is not known before the run. So: run on the coarse mesh until the hot spots show,
build the mesh that is fine there, carry the state over, and go on. No mesh that follows a front: no case so far
asks for one (D51).

## 2. The step

1. **Run coarse** until the indicator fires (section 3). The run stops through the stop that exists (`T_stop`
   of the thermal model, `Model3D.stopped`).
2. **Mark**: the stations along the tape whose triangles are over the indicator's level, widened by a margin,
   merged into windows. A window is a range of length along the tape; in a winding the same wedge is hot in
   every turn, and nothing in the marking assumes that: each turn gets the windows its own triangles ask for.
3. **Build** the refined current mesh and (if there is one) the refined heat mesh. The meshes come from the
   caller's builder, called with the windows: the package does not know how a use's geometry is made. For
   `racetrack_winding` the builder is `refine=`.
4. **Transfer** the state (section 4) and **continue** with `run(x0=, t_start=)`: the scheme restarts with an
   Euler step as after any breakpoint.

Once, or a few times: every transfer costs a set-up of the fine model (operators, factorisation), which is the
price of a few hundred steps.

## 3. The indicator

What is refined for is the temperature's variation over one current triangle, because the laws see one
temperature per triangle (DECOUPLED_MESHES.md section 3), and the hot spot's error is the mean over a triangle
that is wider than the spot. The indicator is therefore the jump of the triangle temperature between
neighbours ALONG the tape, against the margin to the current-sharing temperature:

    eta_e = |T_e - T_neighbour along the tape| / (T_cs - T_0)

and the level is a number of order 0.1 to 0.3, to be set on the yardstick: early enough that the coarse run's
error up to the switch is small beside the tolerance, late enough that the spots are all there. A plain
temperature level (T over T_0 + a few kelvin) is the fallback where the mesh has no "along".

## 4. The transfer

Between two meshes of the same surface with a shared chart (as `mesh_transfer`), with the overlap integrals of
`mortar.overlap_matrices`: B_ij = int N'_i N_j (new with old), M' the new mass matrix.

- **Stream function, potentials.** The nodal values on the old mesh are Q x (and Ppsi x, PV x). The new unknowns
  are the L2 fit: minimise |Q' x' - (old field)|^2 in the surface's L2 norm, i.e. Q'^T M' Q' x' = Q'^T B (Q x).
  For a new mesh that is a subdivision of the old one this reproduces the old current density exactly, so the
  magnetic energy, the transport current of every terminal and the field are unchanged to round-off. Terminal
  and hole values are single unknowns on both sides and are carried by the fit; the electrodes' potentials V
  are the same unknowns and are copied.
- **Temperature.** The heat model is in enthalpy form with a lumped capacity, so what must be kept is
  sum_i m_i h(T_i). The nodal enthalpy is projected, h' = M'^-1 B h, and inverted for T'. The rows of B and of
  M' sum to the nodal areas, hence sum m'_i h'_i = sum m_i h_i exactly, for any two meshes, nested or not;
  a projection of T itself would lose or create heat where c_v is steep (T^3 at 4 K).
  With several layers per node (stabiliser, substrate) the enthalpy projected is the shell's own (per area).
- **The books** (heat book, loss, works) are carried over as numbers; the run's records go on.

Not carried: the step controller's history (the first step is short anyway) and the previous step of BDF2 (an
Euler step, as after every breakpoint).

## 5. Interfaces

    quench.state_transfer(model, x, new_model, chart, new_chart)            -> x'
    Conduction.transfer_to(new_thermal, chart, new_chart)                     sets new_thermal.Tn, carries the books
    em3d.adapt.hot_windows(length_tri, T_tri, level, margin, ...)            -> [(l0, l1), ...]

and in the benchmark `racetrack_quench.run_adaptive(...)` as the worked example and the test of the whole.

## 6. Tests that land with it

- A state on a coarse strip carried to its subdivision: magnetic energy, terminal current, moment to round-off.
- Heat: the lumped enthalpy sum before and after, to round-off, nested and not nested.
- A run on the fine mesh from the start against a run that switches from a coarse mesh to the same fine mesh
  after the heater: the hot spot and the voltage agree to the tolerance of the fine mesh's own step control.
- On the yardstick: hot spot, terminal voltage and wall time against the window put by hand (622 s for 0.3 %).

## 7. As built (0.110.0), and where it differs from the above

- **Interfaces**: `em3d.adapt.nodal_projection`, `state_transfer(model, x, new_model, chart, new_chart)`,
  `heat_transfer(old, new, {region: (chart_old, chart_new)})`, `hot_windows(coord, value, level, margin, merge,
  period)`; `racetrack_winding(refine=[(u0, u1, k), ...])`; on the yardstick
  `racetrack_quench.refine_at_hot_spots(model, info, th, x, jump, margin, k, heat_k)`.
- **The fit** is the projection f = M'^-1 B g followed by a least-squares fit of the unknowns to f (the maps
  have gauges; the smallest solution is taken), not the normal equations of section 4. An electrode on
  triangles has a potential that is an unknown of its own: it is copied, by the electrode's name.
- **The indicator** as built is the plain one: the run stops when an element reaches a temperature (`T_stop`),
  and the stations whose temperature differs from the next station's by more than a jump in kelvin are marked.
  The relative form of section 3 (against the margin to current sharing) is not built.
- **The transfer is not exact on a winding cut along the tape**, for two reasons that section 4 did not see.
  The cells of `rect_mesh` are cut by a diagonal, and the diagonals of a cell cut into k do not lie on the old
  one: the old stream function is not a function of the new mesh. And on a curved stretch the new mesh is a
  polygon with more corners: its area, and with it the heat it holds at the same temperatures, is larger.
  The temperatures are carried (by the enthalpy per volume) and the difference in heat is booked,
  `energy["transfer"]`.
- **The chart must be the same on both meshes.** The polyline's own length is not (it grows with the count on
  the arcs): the yardstick's chart is the turn coordinate times the turn's length at the mean radius.

## 8. Superseded in scope (D54, 2026-12-10)

One switch, a kelvin level and a benchmark's own function were the simplest form. The owner asked for the
feature proper: repeated refinement and coarsening that follows a front, an indicator with a scale, the
magnetic energy booked at a switch, and order per element beside it. `HP_ADAPTIVE.md` is that design; what
is written above stays valid as the description of the transfer.
