# Clustered field post-processing (0.116.0; DECISIONS D56)

The owner: "why is the post-processing in 2D (and 3D??) not compressed by clustering source and field points?",
then "yes, I want clustered post-processing". This note is the formulation, what was built, what it costs, and
what is not built. Written with the build (D46).

## 1. Where the time was

Evaluating a state at n points from N sources was a direct sum in 2D, n x N kernel evaluations, in both
metrics (`kernels.pointsum2d`): compiled and in threads, with no matrix of that size, but quadratic. In 3D the
sheets (`SheetField.at_points`) and the volume conductor (`TetField`) already switched to a tree of the SOURCES
for many points; the iron's reaction at points did not (`Iron3D.field_at`: the dense operator in chunks).

Cost per pair, 4 threads, MacBook Pro M5 Pro: Cartesian segment 6e-9 s, axisymmetric band 4e-8 s (elliptic
integrals), axisymmetric iron edge (single and double layer, field and potential) 3e-7 s.

## 2. What can be gained, and by clustering which side

Two classical ways to stop the product n x N:

- **cluster the sources** (a multipole tree, or equivalent sources at the nodes of source boxes): a point sees
  far groups of sources as one. Cost about n x (levels x groups per level x terms): linear in the POINTS with
  a constant of some 1e4 kernel evaluations per point, so it pays when N is above that.
- **cluster the field points** (local expansions, or interpolation in boxes of points): the field of the
  sources far from a box is smooth inside it. Cost about N x (levels x boxes per level x nodes): linear in the
  SOURCES with a constant of some 1e4 node evaluations per source, so it pays when n is above that.

Doing both (FMM, dual trees) makes the cost linear in n + N with a constant of some 30 p^2 per item, and is
worth it only when both are large; when one side is the larger by far, clustering that side alone does the
same work with less machinery.

**Field maps are the second case**: 1e5 to 1e6 points, 1e2 to 1e5 sources. So the 2D build clusters the field
points. It does NOT merge sources; section 6 says what that leaves.

In 3D the existing trees are of the first kind; the build there is to use what exists for the one path that
did not (section 5).

## 3. The scheme in 2D (`kernels.cluster2d`)

**Boxes.** The points' bounding rectangle is halved recursively, in every direction that is not much shorter
than the other (so boxes tend to squares); a direction without extent (points on a line, the axis) is never
halved and carries one node. A box is not divided when it holds no more points than it would have nodes, or
when no source is near it any more.

**Lists.** Every source starts as "near" the root. For a child box of side h (the longer one), a source of its
parent's near list is FAR if its distance from the box is at least `sep` h (sep = 1; the distance is the
segment's distance from the box centre minus the half diagonal, which errs on the safe side), and stays near
otherwise. Far sources are evaluated at the box's p x p Chebyshev nodes (first kind). Near sources go on to the
box's children; at a leaf they are summed at the leaf's points directly.

**Combination.** A box's node values are its own far sources' plus its parent's interpolant at its nodes (the
parent's values times two small matrices, one per direction, barycentric form). A point's value is its leaf's
interpolant plus its near sources.

**Kernels.** All evaluations, at nodes and at points, are the pair kernels of the direct sums: the same closed
forms, Gauss rules, graded orders and near-field subtractions. Hence: the near field is the direct sum's to
rounding (a point next to a sheet or to the iron's surface loses nothing), and the far field differs by the
interpolation error only. One compiled parallel loop runs over all evaluation points (nodes and points), each
with its own list of sources, in a shuffled order because the nodes of large boxes have long lists.

**Four kinds of sources**: Cartesian segments with a density; the Cartesian iron's edges (single and double
layer); axisymmetric bands; the axisymmetric iron's edges (single layer as bands, double layer's far pairs
compiled, its near pairs through `ring.dl_linear_axi` in pieces). Images are sources of their own. Several
states at once are columns.

**Jumps.** The field of the sheets jumps across a sheet and the iron's representation holds in the air only.
Both are properties of the NEAR elements, which are summed directly; every far element's own field is smooth
in the box, whatever lies between.

**Axisymmetry.** The ring kernel as a function of the field point (z, r) is analytic away from the ring and
from its mirror image in the axis, which is never nearer than the ring itself for r >= 0; boxes never reach
r < 0 because the points do not.

## 4. Accuracy

A source at distance >= h from an interval of length h is outside the Bernstein ellipse of parameter
RHO = 3 + sqrt(8) = 5.83 of that interval, so Chebyshev interpolation of its field converges like RHO^-p in
each direction. The order is taken from 4 RHO^-p <= tol (`order_for`), tol relative to the largest value:

| tol | p (sheets) | measured, grid round a winding | measured, points on a line (worst case) |
|---|---|---|---|
| 1e-4 | 7 | 9e-7 | 1.3e-5 |
| 1e-6 | 9 | 2e-8 | 6e-7 |
| 1e-8 | 12 | 1.3e-10 | 2.6e-9 |

The iron's sums take one order more (their double layer is a dipole's field, one derivative more): 1.7e-10 of
the largest field at tol = 1e-8 on a barrel with end plates.

## 5. What was built

- `kernels.cluster2d`: `Boxes` and the four sums `cart_field`, `axi_field`, `iron_cart_field`,
  `iron_axi_field`, each the clustered twin of the function of the same purpose in `pointsum2d`.
- `Model2D.field_at`, `bz_axis`, `psi_at` and `FieldMap` use them from 20 000 points and 2e7 pairs up, at
  `model.post_tol` = 1e-8; below that, and with `post_tol = None`, the direct sum, which stays the reference.
- `em2d.fieldmap.locate`: the triangle that holds each grid point, through buckets (compiled, linear). The
  search over all pairs had become the larger part of a map: 25.6 s of 40 s on a project's case.
- `kernels.pointsum2d`: the pair kernels as functions of their own (`_axi_pair`, `_iron_axi_dl_pair`), shared
  by the direct and the clustered sums; the iron's potential by the kernel's symmetry (one ring field per
  Gauss point instead of four differenced kernels: 2.6 times faster and 4e-15 from the matrices).
- 3D: `Iron3D.field_at(method="auto")` goes through `IronFieldTree` above 2e7 pairs.

## 6. Measured (MacBook Pro M5 Pro, 4 threads; tol = 1e-8 unless said)

| case | direct | clustered | |
|---|---|---|---|
| Cartesian, 2000 segments, 250 000 points | 2.8 s | 0.75 s (0.41 s at 1e-6) | 3.8 times |
| Cartesian, 20 000 segments, 250 000 points | 30.1 s | 2.7 s (1.6 s at 1e-6) | 11 times |
| axisymmetric, 2000 bands, 250 000 points | 18.4 s | 2.1 s (1.2 s at 1e-6) | 8.7 times |
| axisymmetric, 20 000 bands, 250 000 points | 188 s | 16.2 s (9.2 s at 1e-6) | 12 times |
| axisymmetric iron, 596 edges, 42 096 points, field and potential | 7.5 s | 2.5 s (1.7 s at 1e-6) | 3.1 times |
| the same model: `field_at` + `psi_at` | 8.0 s | 3.2 s | |
| the same model: a field map of 45 000 points, with its set-up | 7.3 s | 2.1 s | (16.8 s a frame on 0.115.2) |
| triangle search of a map, 120 000 points, 13 110 triangles | 12.1 s | 0.002 s | identical result |
| 3D iron, 5414 boundary triangles, 30 000 points | 29.4 s | 0.2 s | 1.8e-7 apart (the tree's opening angle 0.05) |

Kernel evaluations, 250 000 points on 20 000 sources: 3.5e8 where the direct sum has 5e9.

## 7. What is not built

- **Sources are not merged.** The cost stays linear in their number, about 1.7e4 node evaluations per source
  at tol = 1e-8 on the cases above (it is independent of the number of points). So few points against very
  many sources gain nothing, and the gain is bounded by (number of points) / 1.7e4. A dual scheme would put
  equivalent sources at the nodes of source boxes; the double layers would need no new kernel for it (a
  dipole's equivalent sources follow from the gradient of the interpolation polynomials). Not built because
  the cases at hand have more points than sources. It is the next step if a case with 1e5 sources and 1e4
  points turns up as slow.
- **No stored operator for many frames.** Every frame is evaluated anew, all columns in one pass (a map's
  frames are columns, so the kernels are evaluated once for all of them).
- **The axisymmetric iron's double-layer FIELD still differences the ring field four times per Gauss point.**
  Its potential does not any more. An analytic second derivative of the ring kernel would take the cost of an
  iron edge from 3e-7 s to about 1e-7 s per pair; with clustering in place that is now a factor on the smaller
  part.
- **3D field points are not clustered**, and coils of segments are summed directly at every point.
- **`field_derivatives` in 2D** evaluates its sources one by one; it has its own tree in 3D (`method="tree"`).
