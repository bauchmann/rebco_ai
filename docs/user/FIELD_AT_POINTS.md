# The field and its derivatives at points

Evaluating the field of a solved model, and its derivatives to order 8, at points off the conductor. The index of the pages is `USAGE.md`.

## The field and its derivatives to order 8 at points

For field maps, harmonics, tracking codes: B and every spatial derivative of B up to a chosen order at any points,
from everything `field_at` sums (sheet currents with the model's images, a volume conductor, the iron's reaction,
coils, a uniform field). The derivatives are exact ones of the kernels, not differences
(`em3d.derivatives`; DECISIONS D33).

```python
r = model.field_derivatives(x, X, order=8, tol=1e-8, B=B0, source_currents=[I], iron_state=rec["iron"], method="tree")
r.B                      # (n, 3) tesla
r.derivative(2, 0, 1)    # d^3 B / dx^2 dz, (n, 3), T / m^3
r.gradient()             # (n, 3, 3): [p, a, j] = dB_a / dx_j
r.tensor(4)              # (n, 3, 3, 3, 3, 3): the full 4th-derivative tensor (symmetric in the last four)
r.cartesian(), r.indices # every derivative, (n, 3, 165), and the exponents (i, j, k) of each column
r.coef                   # (n, 3, 81): per component the coefficients of the expansion about the point
r.taylor(h)              # the expansion evaluated at x + h
r.valid, r.dmin, r.near  # which orders were given per point; distance to the nearest element (m, and in its sizes)
r.error_bound            # (n, order + 1): the bound of each order's relative error (at most tol where it was reached)
r.cancellation()         # (n, order + 1): how much the elements' contributions cancel in each order
r.residuals()            # div B, curl B and the Laplacian of the returned tensors, per order: round-off
r.report(rep)            # into a run report, with the warning if points were refused
```
`VolumeModel.field_derivatives(x, X, ...)` is the same for a volume conductor alone (complex x gives complex
results); `em3d.derivatives.iron_field_derivatives(iron, state, X, ...)` for the iron's reaction alone; for any
other combination build a `Sources` (`sheet_sources`, `volume_sources`, `iron_sources`, `coil_sources`, `+`) and
call `em3d.derivatives.field_derivatives`.

- **`coef`** holds, per degree n, the 2 n + 1 independent numbers of the n-th derivative tensor (Laplace's equation
  ties the (n + 1)(n + 2) / 2 Cartesian ones together): entries n^2 to (n + 1)^2 - 1, basis `kernels.solid.real_basis`.
  `kernels.solid.cartesian` and `from_cartesian` convert either way.
- **`tol`** is relative to the largest derivative of each order at each point (`relative_to="value"`, the
  default): a first pass finds how much the elements' contributions cancel in every order, a second tightens the
  work where needed. `r.error_bound` (n, order + 1) is the bound reached; `r.info["tolerance_not_reached"]` counts,
  per order, the points where it is above `tol`: an order that vanishes there (odd orders at a centre of symmetry)
  or cancels beyond 1e-13 / tol. `relative_to="sum"` is one pass with `tol` relative to the sum of the
  contributions in absolute value: half the cost, and for a high order near a fine mesh a much weaker statement
  (`r.cancellation()` says by how much, per point and order).
- **A whole conductor is not guarded** (DECISIONS D41): `Sources.add_bands(..., guard=False)` (likewise
  `add_triangles`, `add_tets`) for an element that IS the conductor, e.g. a turn of tape with its prescribed current,
  and in `Model2D` any sheet of one element. Its edges are physical: no order is refused for being near it, only a
  point on it. `r.info["unguarded_elements"]` counts them; `r.near` is the distance in sizes of the nearest
  GUARDED element (inf if there is none).
- **Too near a source: refused, per order.** A point on a sheet, on a segment or inside the conductor has no
  derivatives and is NaN in every order. A point near an element has the derivatives of the DISCRETE current, which
  is constant per triangle and jumps at every mesh edge; the smooth current it stands for has no such jumps. So by
  default **order k is given only from k element sizes** (the longest edge) away from every triangle and
  tetrahedron, and NaN closer, with all higher orders. At that distance order k is within about 1 % of the smooth
  source's on a test sphere; the table is in `KNOWN_ISSUES.md`. `r.valid[:, k]` is the mask, `r.near` the distance
  in element sizes, and a warning (also in the run report) counts the refused points.
  `guard=0` returns the discrete source's own derivatives everywhere off the elements; `guard=g` asks for g k sizes;
  `guard=[...]` gives a distance per order. B itself (order 0) is given at any distance, and is exact there: closer
  to the iron than its elements are large it is more accurate than `Iron3D.field_at`.
- **To trust an 8th derivative near a coil, refine the mesh and compare.** The distance in element sizes is not
  the whole story: at a fixed number of sizes the error grows as the mesh is refined (KNOWN_ISSUES).
- **Only B of coils of segments? Take the closed form.** `kernels.segments.Coil(S0, S1, I).B(X)` is B per ampere
  at points, and nothing else; `field_derivatives(coil_sources(coil, current), X, order=0)` takes the same closed
  form by itself since 0.122.63 (`method="auto"`, the default; `info["method"]` says "closed") and adds the
  distance to the nearest segment and the refusal of a point on one. On 996 points and 14 510 segments, 4
  threads: 23 ms, where the tree takes 447 ms and the direct sum with its two passes 3.2 s. The tree is not
  faster at any size measured (to 30 000 points on 640 000 segments). For the field ON a strand drawn as
  segments, without the segment's own: `kernels.segments.field_on_segments(S0, S1, I)`, or for conductors on
  paths with margins `coils.WindingField` (COILS).
- **For segments above order 0 the direct sum stays the default**: measured on the same case the tree is faster
  at order 1 only (0.75 s against 2.1 s) and slower at orders 4 and 8 (4.5 against 4.0 s, 11.4 against 8.9 s).
  `relative_to="sum"` is 2.5 to 3 times cheaper at either and a weaker statement (above).
- **Sheets, iron, volume conductors: the tree is taken by itself** (`method="auto"`, since 0.122.64) from 500
  points on 2000 triangles and tetrahedra, at every order; below that the direct sum. Measured on a tube's
  surface of 61 440 triangles with 1000 points in its bore: order 0 2.5 s against 12.8 s, order 4 26 against
  91 s, order 8 84 against 284 s; with 5000 points at order 0 4.7 against 46.7 s. With 100 points the direct sum
  is 4 to 5 times faster (the tree's setup). `method="direct"` or `"tree"` decide it yourself.
- **The same mesh at many time steps: keep the tree.** `keep = em3d.derivatives.KeptTree()`, then
  `field_derivatives(..., method="tree", keep=keep)` at every step (the models' `field_derivatives` pass it on).
  The first call builds the tree and keeps each element's moments for a unit density; later calls on the same
  elements only sum them with the new densities. On 230 400 triangles and 1000 points: 9.6 s a step with a fresh
  tree, 1.5 s kept, 0.17 s if the densities did not change either; on 14 400: 0.71, 0.22, 0.12 s. The same
  numbers as a fresh tree. It holds 2.4 kB an element (909 MB for the 230 400), checks on every call that the
  elements are the same, and builds anew if they are not.
- Coils of segments are taken as they are, at any distance. A source that is a table (`FieldTable3D`) has no
  derivatives: an error unless its current is zero. Points inside the iron are not detected (only its surface is
  known here): do not ask for them.
- **Many points, many elements: `method="tree"`.** The default, `method="direct"`, takes every element at every
  point (about 4 microseconds per pair on one core at order 8). The tree takes far elements together as multipoles
  of the cells of a tree, with the same exact treatment of the near ones and the same tolerance statement, and its
  cost per point hardly grows with the number of elements: use it from a few thousand elements. Numbers in
  `PERFORMANCE.md`. `tree=dict(p=16, leaf=16)` are its settings (degree of the multipoles, elements per leaf); they
  change the cost, not the result. The tree is built at every call (it holds the densities): ask for all points of
  a state in one call.
- `far=` takes a far field of your own for point sources (an MLFMM); see the function's text and DECISIONS D33.

### In 2D

```python
r = model.field_derivatives(x, px, py, order=8)      # Model2D, either metric; guard=, t=, iron_state= as in 3D
```
**Cartesian:** exact closed forms, no tolerance (DECISIONS D35). The result is a `FieldDerivatives2D`:

```python
r.coef                   # (n, 9) complex: (B_y + i B_x)(z + dz) = sum_k coef[:, k] dz^k, z = x + i y
r.B                      # (n, 2): Bx, By
r.derivative(2, 1)       # d^3 (Bx, By) / dx^2 dy
r.multipoles(R_ref)      # B_n + i A_n about each point at R_ref, n = 1 ... 9: the convention of model.harmonics
r.taylor(dz), r.valid, r.dmin, r.near, r.cancellation(), r.error_bound
```
The Taylor coefficients ARE the multipoles about the point (about the aperture's centre they are
`model.harmonics`), so a field map with derivatives is a map of local multipoles. Mirror and sector images and
the iron's reaction are included; a uniform `Bext` enters order 0 when `t` is given; an applied potential `aext`
has no derivatives here and is an error.

**Axisymmetric:** the points are (z, r) and the result is the 3D `FieldDerivatives` at (r, 0, z): components 0 and
2 are B_r and B_z, `r.derivative(i, 0, k)` is d^(i+k) / dr^i dz^k, and the y derivatives carry what the 1/r terms
would. `tol`, `relative_to`, `guard` as in 3D. Points on the axis are ordinary points.

A solenoid in space (tilted, off-centre, together with 3D sources): its sheets as bands about any axis,

```python
from rebco_ai.em3d.derivatives import axisymmetric_sources, field_derivatives
src = axisymmetric_sources(model2d, x, iron_state=st, origin=(0, 0, 0.5), axis=(0.015, 0, 1))   # + other Sources
r = field_derivatives(src, X, order=8, tol=1e-8)        # X (n, 3) anywhere in the air
```
or directly `Sources().add_bands(zr1, zr2, K=..., origin=, axis=)` for a winding given as segments (z, r) of the
meridian plane with a sheet current density.

The model itself at points anywhere in space, and any result in another frame:

```python
r = model2d.field_derivatives_3d(x, X, order=8)          # X (n, 3); the model's axis is z through the origin
r = model2d.field_derivatives_3d(x, X, order=8, origin=(0, 0, 0.5), axis=(0.015, 0, 1), t=t)   # another axis; Bext along it
th = 0.015                                               # a frame turned by th about y: a beam at a crossing angle
Q = [[np.cos(th), 0, -np.sin(th)], [0, 1, 0], [np.sin(th), 0, np.cos(th)]]   # rows: the new axes in the old frame
b = r.rotated(Q)                                         # components AND derivative axes along the rows of Q
b.B, b.derivative(2, 0, 1), b.tensor(3), b.cartesian()   # all in the new frame; b.x = Q x
```
`rotated` works on every 3D `FieldDerivatives` (3D models too), with one Q for all points or one per point
((n, 3, 3)). It is exact: a rotation mixes the 2 k + 1 numbers of order k among themselves, nothing is truncated,
and the refusals travel with the points. 10 000 points at order 8: 0.02 s with one Q, 0.5 s with one per point.
`field_derivatives_3d` evaluates at the points themselves and turns nothing; it costs what the same number of
points in the meridian plane costs.

- **Near a band's surface only the low orders can be had** (KNOWN_ISSUES): from one band length away every order
  is reached; closer, with the guard off, the high orders are reported as not reached. B itself is exact at any
  distance.
- **Many points are cheap, on the axis and off it** (0.103.0, DECISIONS D39 and D45). Up to about 0.7 of the way
  from the axis to the nearest winding, all bands of an axis are one series about a centre on the axis that
  nearby points share. Further out the points are taken in clusters of the meridian plane: one expansion of all
  bands about a cluster's centre, shifted to each point. A cluster needs 6 points within about a third of the
  centre's distance from the nearest band, so a line or a grid of points is taken and a lone point near a winding
  is not: that one goes band by band, about 0.1 ms per band and point at order 8 on one core. With 4572 bands
  (a winding with iron) at order 8: 2000 points on a line through the bore in 7 s, 2000 scattered points in 42 s,
  where band by band took 380 s. `info` counts what each route took (`points_by_axis_expansion`,
  `points_by_cluster_expansion`). The switch is automatic; `cluster_expansion=False` leaves out the clusters,
  `axis_expansion=False` both (every band by itself: the reference).
- Threads: numba's (`NUMBA_NUM_THREADS`).
