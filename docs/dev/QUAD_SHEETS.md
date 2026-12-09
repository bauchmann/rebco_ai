# Quadrilateral sheet elements: what they can buy, and the order to find out

Item (3) of the solver programme (DECISIONS D46: "find a way to integrate quadrilaterals efficiently - I still
think that's better than triangles which would anyways also be flat"). Written before anything is built.

## 1. What the element is

The stream function T on a quadrilateral with four nodes, bilinear in the cell's coordinates (xi, eta); the
sheet current K = grad T x n. On a rectangle of a tape, xi along the tape and eta across:

    T = T_00 (1-xi)(1-eta) + T_10 xi (1-eta) + T_01 (1-xi) eta + T_11 xi eta

- K along the tape is dT/d eta: constant across the cell and LINEAR along it.
- K across the tape is dT/d xi: constant along and LINEAR across.

A triangle pair on the same four nodes has a current that is constant on each half, with a jump on the diagonal
that the physics does not have and whose direction is the mesh's choice. The bilinear cell has the same four
unknowns, no diagonal, and one more function (the twist xi eta).

## 2. What it cannot buy

**The number of unknowns is the same.** They sit on the nodes, and a quadrilateral mesh has the nodes of the
triangle mesh it replaces. The dense Newton matrix has the same size, and so has every factorisation. On the
yardstick (QUENCH_YARDSTICK.md sections 8 and 9) the run is set by the fine window, 12 000 unknowns, dense: if
that time is the factorisations, a quadrilateral with the same nodes changes nothing in it.

So a gain can only come from three places, and each is a number to be measured, not assumed:

1. **Accuracy per unknown**: the same answer on fewer nodes (the cost falls with the cube of the count where
   the factorisation rules, with the square where the matrix products do).
2. **Assembly and memory**: the pair matrix P is elements x elements. Half the elements is a quarter of the
   pairs, if a cell needs no more than a triangle does (it needs more: section 3).
3. **The laws**: one evaluation per element today. A cell whose current varies needs it at several points.

## 3. Integration, the owner's question

The Galerkin matrix needs int int K_e(r) . K_f(r') / |r - r'| over pairs of cells.

- **Far pairs** (almost all): a point rule on each cell. Today a far triangle is 1 or 6 points
  (`tri3d.FAR_RULES`); a cell with a linear current needs the 2 x 2 Gauss rule to be exact to the same order:
  four points for two triangles' two (or twelve). No loss, no gain.
- **Near pairs and the self term**: triangles have the closed form of the potential of a uniform density
  (`tri3d._tri_pot`), which is what makes the near field exact (CLAUDE.md of the parent: the centroid rule is
  70 to 93 % wrong at 0.3 mm). For a flat cell with a current that is linear in the cell's coordinates there
  are closed forms too (the potential of a linear density on a polygon: the same edge logarithms, one order
  higher), for a planar cell. A cell on a winding's arc is NOT planar only if it is twisted; a cell of
  `rect_mesh` mapped to a cylinder or a racetrack has four coplanar corners (two generators parallel to the
  axis), so the planar formulas hold. A general twisted cell would be split into two triangles for the near
  field only.
- So the efficient route is: **closed-form inner integral of constant and linear densities on a planar
  quadrilateral, Gauss outside**, as for triangles. The cheap first version, to measure section 2's three
  numbers before that work is done: the inner integral as the SUM over the cell's two triangles of the existing
  closed forms, with the linear density sampled per sub-triangle. That is exact for the constant part and
  second order for the linear part, costs what triangles cost, and is enough to see the accuracy per unknown.

## 4. The laws on a cell

E = rho(|K|, T, B) K at the 2 x 2 Gauss points, tested with grad N x n: four evaluations per cell against two
for the triangle pair. The Jacobian's structure (element blocks on the nodes) is unchanged. Temperature and
field per point, or per cell: per cell first (as today per triangle), per point when the thermal mesh is the
finer one (DECOUPLED_MESHES.md section 3).

## 5. Order of work

1. **Where the yardstick's time goes** (factorisation, matrix products, assembly, laws, heat), on the window
   mesh of section 8. If the factorisations rule, only accuracy per unknown counts, and the next question is
   the compressed path on a winding, not the element.
2. **Accuracy per unknown, cheaply**: triangles against a cheap quadrilateral at equal nodes. NOT on a long
   strip, as first written here: its current is uniform along the tape, and there the two elements are the
   same function. A square plate in a perpendicular field has currents that turn (section 6).
3. Only if 2 shows a gain at equal unknowns: the closed forms of section 3, the element in `SurfaceMesh`
   (contacts, electrodes, the mortar overlaps, the heat model's shells all know triangles today), the
   compressed path.

What would stop it: step 2 showing the same error at the same nodes. Then the diagonal's jump is not what
limits today's elements, and item (5), higher order in the thermal mesh, is the next thing instead.

## 6. Measured: a square plate, triangles against a stand-in for the bilinear cell (2026-12-09)

`docs/dev/profile_3d/quad_against_triangles.py`. A square plate of side 2 in a perpendicular field ramped to
H = Kc. The stand-in for the bilinear cell: four triangles per cell with the centre node tied to the mean of
the four corners, which is the P1 interpolant of the bilinear function on the cell, so the function space is
the bilinear one, the unknowns are those of the triangle mesh, and the existing exact pair integrals are used
(the current is sampled as constant on four pieces of the cell). Against `rect_mesh`'s two triangles per cell
with alternating diagonals. Error of the magnetic moment at the end of the ramp, n cells per side:

| n (unknowns) | superconductor (n = 25): triangles | stand-in | ohmic sheet: triangles | stand-in |
|---|---|---|---|---|
| 8 (49) | -0.37 % | -2.5 % | -4.1 % | -2.9 % |
| 16 (225) | -0.10 % | -0.61 % | -1.07 % | -0.74 % |
| 32 (961) | -0.017 % | -0.13 % | -0.27 % | -0.18 % |

(References: triangles at n = 64 for the superconductor, -1.31864; for the ohmic sheet the Richardson limit of
triangles at 16, 32, 64, -0.5585, second order. The loss behaves as the moment: ohmic -0.95 % against -0.74 %
at n = 16.)

- **Where the current is smooth (ohmic), the bilinear space is better by about 30 % of the error** at equal
  unknowns: the same error on about 15 % fewer nodes per direction.
- **In the critical state it is worse by a factor 6 to 8.** The current of a saturated plate turns sharply on
  the plate's diagonals; a current that is constant per triangle can jump there, a bilinear stream function
  cannot. A quench has both regimes in one mesh.
- Both converge at second order; neither changes the order.

So at equal unknowns there is no gain to build on: 30 % in the smooth regime does not pay for a second element
type in `SurfaceMesh`, the contacts, the mortar overlaps, the heat shells and the compressed path, and the
critical state loses. This is a stand-in, not the element itself: the true element integrates the linear
current exactly where the stand-in samples it on four pieces, a second-order difference that would not turn a
factor 6. By the rule of section 5 the work stops here, and since quadrilaterals were asked for by the owner,
that is the owner's call (DECISIONS D53).

## 7. Decided: built as an option (D53), and how (2026-12-09)

The owner: "I still want quadrilaterals as an option." Triangles stay the default. What is built, and why this
way:

- **The cell**: four nodes, the stream function (and psi and the electric potential, where the model has them)
  bilinear. For the integrals the cell is four flat triangles about its centre, the centre's value tied to the
  mean of the four corners: the cell's current is integrated as constant on each of the four pieces, with the
  exact pair integrals that triangles have (`kernels.tri3d`: closed-form inner integral, near field exact).
  Any four corners make a cell this way, planar or twisted (a tape on a helix).
- **Why not fewer pieces.** Tried: the bilinear gradient at the centroids of rect_mesh's two triangles per cell,
  which would cost exactly what triangles cost. On the square plate it converges at FIRST order in the critical
  state (-1.55 %, -0.94 %, -0.44 % at 8, 16, 32 cells per side, where four pieces give -2.5 %, -0.61 %, -0.13 %
  and triangles -0.37 %, -0.10 %, -0.017 %), and its loss is 2.4 % high at 8 cells on the ohmic plate: two
  sample points do not control the cell's twist mode.
- **Why not the closed forms of section 3 now.** They would serve planar parallelograms only, need nine moment
  integrals per pair of cells where four pieces need sixteen of the existing ones, and every consumer of the
  mesh (contacts and their mortar overlaps, heat shells, field evaluation, electrodes, the compressed
  operators) knows triangles. With four pieces all of them work unchanged. The cost that rules a run is the
  factorisation (PERFORMANCE.md, 2026-12-09), which depends on the unknowns, and those are the corners'.
- **Cost against triangles on the same nodes**: the same unknowns in the stream function, psi and V; four
  times the element pairs in the assembly and twice the elements for the laws and the field; the heat model
  gets the centres as nodes of its own (sparse).
- **Interfaces**: `rect_mesh(..., cells="quad")`, and with it the windings built on it (the cable meshes are not);
  `SurfaceMesh(nodes, tris, tied={centre: (a, b, c, d)})` underneath.
- **Validation that lands with it**: the square plate (worse than triangles in the critical state: documented in
  KNOWN_ISSUES), the ohmic plate (better), a long strip in the critical state against its closed form at equal
  unknowns (expected: the same as triangles, since the current is uniform along the tape), and the yardstick.

## 8. As built (0.111.0), and what the yardstick says

`tests/unit/test_em3d_quad.py` holds the validation: the unknown counts and the tie, the long strip, the square
plate with both laws (the numbers of section 7, pinned), a two-turn coil with contacts and heat against
triangles (energy, voltage, centre field to 0.07 %; heat book closed), the compressed operators (1e-7 of the
dense run) and the adaptive transfer of 0.110.0 on cells.

- **Long strip in the critical state, equal unknowns:** cells and triangles agree to 0.20 %, both within 2 % of
  the closed form at 16 across. No difference is to be had there: the current is uniform along the tape.
- **Racetrack quench yardstick, "held", equal unknowns** (converged 170.5 K, 2.17 V, -35.3 mT at 4.1 s; 252 K at
  4.2 s):

  | Mesh | unknowns | hottest at 4.1 s | at 4.2 s | V at 4.1 s | B_z at 4.1 s |
  |---|---|---|---|---|---|
  | 12 x 8 x 4 triangles | 6247 | 111 K | 190 K | 1.74 V | -49.6 mT |
  | 12 x 8 x 4 cells | 6247 | 155 K | 209 K | 2.34 V | -29.2 mT |
  | 24 x 16 x 4 triangles | 12 487 | 145 K | 228 K | 2.01 V | -41.4 mT |
  | 24 x 16 x 4 cells | 12 487 | 165 K | 225 K | 2.32 V | -29.7 mT |

  The hot spot at 4.1 s is closer by a refinement level; voltage and field are as far off as the triangles', with
  the other sign; at 4.2 s nothing is gained. The heat model has the centres as nodes of its own (4325 against
  2405 at 12), which is part of the hot spot's gain and has not been separated from the cells' own. Run time at
  12: 858 s against 668 s back to back (1.28). The run at 24 took 7487 s on a machine that other jobs were using;
  no triangle run was made beside it, so that number is not a comparison.
- **Conclusion.** The option does what was decided and costs little, but it is not the route to the converged
  quench: the window that is fine along the tape (section 8 of QUENCH_YARDSTICK.md) gives 169.7 K and 2.163 V
  for less time than cells at 12. Cells and that window combine (`racetrack_winding(refine=, cells="quad")`);
  that combination has not been run on the yardstick.
