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

## 3. The algorithm: local residual competition

After a step's Newton iteration has converged on the present space, the residual of the step's equation is
tested against functions that are NOT in the space. Every element of every line offers candidates:

- **p**: the next Lobatto function of the element (one unknown);
- **h**: the element cut in two with its degree kept (the hat at the midpoint and the children's bubbles in
  place of the parent's: p unknowns).

For a candidate set S the local problem J_SS c = r_S (the step's Jacobian restricted to S, the residual on S)
gives what the candidate would add. Two numbers follow: the temperature it adds (max |c|, in kelvin), and the
drop of the step's energy functional, r_S . c. The scheme

1. **refines** where a candidate adds more than the tolerance, tol = atol + rtol (T - T_bath): on each such
   element the candidate with the larger drop per added unknown is taken, h or p;
2. **coarsens** where what a function carries is below a fraction of the tolerance: the top Lobatto function
   of an element is dropped; two sibling elements whose union is represented to that accuracy by the parent
   are merged;
3. **repeats** the step on the new space until no candidate is above the tolerance (a few passes; the mesh of
   the last step is the start).

No quantity of the physics enters: no front, no current-sharing temperature, no bend of a profile. A kink in
the source gets h because cutting pays more there than a higher degree; the smooth precursor ahead of a front
and the hot zone behind it get p for the same reason. The tolerance is a temperature, the same kind of number
as the time integrator's, and the time step is controlled as before (BDF2 with its local error estimate).

**h alone or h-p?** In one dimension h-p costs nothing extra in the structure (no constraints between
neighbours), and the choice is made per element by the competition, so an h-only scheme is the special case
`p_max = 1` of the same code. Both are run on the test cases and the numbers reported; if p does not pay on a
quench front, `p_max` is the knob and the note will say so.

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

## 6. Open, and the owner's

- The coil heads: taken as a length of cable with the straight part's field. A lower field there slows the
  quench round the head; the 2D field model has nothing better to offer.
- The tolerance's default (0.1 K + 1 % is the first guess, to be fixed on the tests).
