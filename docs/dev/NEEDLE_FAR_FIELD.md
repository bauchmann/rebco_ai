# A far field that knows the needle (design, 2026-11-28; list item B)

## The problem, measured

`Model3D(pair_rule="extruded")` integrates pairs of long, thin triangles exactly (0.49.0). The far field does not
know the needles: it replaces a triangle by a point at its centroid, which is right only beyond a few times the
triangle's LONGEST edge. So the near field's radius follows the longest edge, and on a stack of 12 tapes of 1.5 m
in rows up to 225 mm long (5760 triangles) 16.8 million pairs are "near", 2914 per triangle: half of all pairs.
The set-up is those pairs (40 s after the work of 0.53.0, 88 s before), and the operator is close to dense.
Nine in ten of those pairs are far in every sense but one: a needle is not a point.

## The idea

Replace the point by a few points along the needle. For two triangles i, j the far kernel becomes

    k(i, j) = sum_a sum_b w_ia w_jb / |x_ia - g x_jb|,        sum_a w_ia = 1,

with q points per needle on its median (from the midpoint of the shortest edge to the opposite corner), at the
nodes of the Gauss-Jacobi rule with weight (1 - s): a needle that is half a split rectangle carries its area
linearly along its length. An ordinary triangle keeps one point, its centroid, and the kernel is what it was.

How many points: two needles of half-length a whose axes are a distance d apart are integrated by a q-point rule
with an error of about rho^(-2 q), rho = z + sqrt(z^2 - 1), z = d / a. With the near criterion below (z >= 4/3,
rho = 2.2), q = 8 gives 3e-6 and q = 10 gives 1.4e-7 at the edge of the far field, and far less beyond.

## Which pairs stay near

A pair is near (exact integral, by the extruded rule) if
- the two triangles are closer than `near_factor` times the larger WIDTH (2 A / l_max), as ordinary triangles are
  near by their size; or
- the distance between the two axis segments is less than 3/8 of the longer needle's length (z < 4/3).
Needles side by side or one above the other in the same row are near; so are those of the next row, end to end;
a row further on they are far. On the stack above: about 600 pairs per triangle instead of 2914.

## What has to change

1. `linalg.hmat_point.PointHMatrix`: optional sub-points per point (`sub_ptr`, `sub_xyz`, `sub_w`). The kernel
   `_k` sums over them; the cluster boxes are those of the sub-points, so that the admissibility test sees the
   needles' extent. Without sub-points nothing changes, to the bit. The products, the symmetric storage and the
   batched (GPU) product work on the stored blocks and are not touched.
2. `kernels.needles`: `sub_points(P, T, q)`: the points and weights; one point for an ordinary triangle.
3. `em3d.operators.NearField`: with the needle far field, the near criterion above instead of the radius by the
   longest edge, and the "point value" of a near pair (which the compressed operator subtracts, because the
   H-matrix holds it) is the kernel above, not A_i A_j / d.
4. `em3d.compressed.CompressedInductance`: passes the sub-points to its H-matrices. The preconditioner's pattern
   can only hold pairs that are near; with fewer of them it is the near field itself.
5. Not touched: the dense path (it has every pair anyway); the field evaluation for Kc(B) (`field.SheetField`
   has its own near field by the longest edge: the same problem, a later step).

## Test

The compressed operator against the dense one on a stack of needle tapes (as `test_kernels_needles.py` does for
the present far field): 1e-6 with q = 10; the count of near pairs; a run against the dense run. And the existing
suite unchanged: without needles the kernel is the old one.
