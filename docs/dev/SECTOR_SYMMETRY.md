# Sector symmetry: periodic and antiperiodic conditions under a rotation

Requirement noted by the owner on 2026-11-28: "periodic and antiperiodic boundary conditions in 2D (for quadrupole,
sextupole, etc. symmetries) and in 3D (same symmetries, but also a longitudinal periodic symmetry)".

A cross-section has a sector symmetry when a rotation by 2 pi / n about the axis maps it onto itself, the current
keeping its sign (periodic) or changing it (antiperiodic). A 2m-pole magnet is antiperiodic with n = 2m: dipole 2,
quadrupole 4, sextupole 6. Only one sector is then modelled. A mirror plane inside the sector halves it again.

## State

| part | state |
|---|---|
| 2D sheets, Cartesian, dense and compressed | **done, 0.50.0**: `kernels.log2d.Images.sector(n, antiperiodic=True, mirror=None)`; a quadrupole and a sextupole on one sector against the full cross-section written out, loss, energy and harmonics to 1e-7 (`tests/unit/test_em2d_sector.py`) |
| 2D iron | **refused with a message. Proposal below, to be agreed** |
| 2D axisymmetric | not applicable: the rotation about the machine axis is the metric itself |
| 3D sheets | **done, 0.51.0**: `linalg.hmat_point.sector_images(n, antiperiodic)`, `combine_images` with a mirror or a period; dense and compressed, the field of the image currents; one sector against all sectors, 1e-10 dense and 1e-7 compressed (`tests/unit/test_em3d_sector.py`). Not: sheets that cross the cut, contacts across it, a volume conductor |
| 3D iron | not built: it has no images of any kind yet (mirrors come first) |
| 3D longitudinal period | exists since 0.22.0 (`periodic_images`), with strands joined across it since 0.45.0 |

## Why the sheets are easy

The sheets are an integral formulation: there is no boundary on which to put a condition. A symmetry enters as
images. The image of a source under the k-th rotation carries s^k times its current (s = -1 antiperiodic), and the
Galerkin matrix is the sum over the images of the kernel between an element and the turned copy of the other.
In 2D the current is a scalar (along z), so a rotated image is a turned segment with a sign: nothing else changes,
and the test is the full cross-section written out.

## 3D sheets: as built (0.51.0)

In 3D the current is a vector in the surface, and a rotation turns its components. The image m of a current K is
T_m K with T_m = s_m det(R_m) R_m (for mirrors and translations T is diagonal: the weights per component that were
there before). The energy of an image pair is K . (T_m K') G_m, G_m = 1 / |x - R_m x' - t_m|, so the pair of
components (c, d) has its own scalar kernel with the weights T_m[c, d]:

    M = mu0 / (4 pi) sum_cd Wc^T P^cd Wd,      P^dc = (P^cd)^T      (the images are a group).

For a rotation about z: P^xx = P^yy with s cos(phi), P^zz with s, and P^xy = -P^yx with -s sin(phi), an
antisymmetric matrix. What was changed:
- `operators.Images`: any orthogonal map; `T`, `cross` (the coupled pairs), the check that every map's inverse is
  there with the same sign (the symmetry of M rests on it), `field_mismatch(B)`;
- `operators.laplace_dense` / `inductance_dense`: the kernels of the pairs;
- `CompressedInductance`: a kernel per distinct set of weights of a pair, one H-matrix (not symmetric) serving
  (c, d) and, where the weights are opposite, (d, c) with a sign; its sparse near part made exactly antisymmetric;
  the preconditioner's near matrix with the same terms, symmetrised;
- `field.SheetField`: the image currents are T_m K (they were weighted per component);
- `linalg.hmat_point` needed nothing: its kernels, cluster boxes and the test for symmetric storage were written
  for general maps already;
- the model: a uniform applied field is refused unless s R B = B for every image; iron and a volume conductor are
  refused.
Not built: a sheet that crosses the cut between two sectors (its stream function would have to be tied across,
as a periodic seam is along a period), contacts across the cut, a volume conductor with rotated images.

## 2D iron: proposal (a formulation step: nothing is built until it is agreed)

The iron is P1 finite elements for the potential A in the iron, coupled to boundary elements on its surface for
the air. Mirrors are there: a mirror plane is either a natural boundary or a line of held nodes (A = 0), and the
boundary elements carry the mirror images. A sector needs two things.

**1. The cut faces.** The iron of one sector is cut along the two radial lines at the sector's edges (a yoke that
goes all the way round). The potential on the two faces is tied: A(R x) = s A(x), with R the rotation by 2 pi / n.
Proposal: the mesh carries matching nodes on the two faces (as the surface meshes carry periodic seams in 3D: a
list of node pairs), and the node on the second face is eliminated: its unknown IS s times its partner's. The
assembled matrix stays symmetric, and for s = -1 it is the standard antiperiodic condition of rotating-machine
finite elements. A mesh generator for a sector with matching faces is needed (the structured `disc_mesh` has
them by construction).

**2. The boundary elements.** The iron's surface is its inner and outer contour inside the sector; the cut faces
are NOT boundary (the iron continues there). The single and double layer kernels take the rotated images of the
boundary segments with the sign s^k, as the sheets' kernel does. The double layer's free term (the solid angle)
is unchanged, because the images complete the contour to a closed one.

**3. Iron pieces that do not cross the cut** (a pole piece inside one sector) need only point 2.

**What I am not sure of and would test first:** whether the corner where a cut face meets the boundary contour
needs anything special in the collocation (in the mirror case such a corner is a held node or a natural one; here
it is an interior point of the completed contour, so I expect nothing, but the existing code's corner handling was
written for mirrors). The test would be a full yoke written out against its sector, linear and saturated, with a
quadrupole coil.

**Questions for the owner:**
- Is tying the faces by eliminating nodes (matching meshes required) acceptable, or must the two faces be allowed
  non-matching meshes (a mortar condition, as between the sheets in 3D)? Matching is far simpler and is what a
  structured or a mirrored-then-cut mesh gives.
- Are there cases where the iron has the sector symmetry and the conductors do not (or the reverse)? The proposal
  assumes one symmetry for both.

## 3D iron

Has no images at all (0.44.0). Order of work: mirrors first (they are what a dipole needs), then the sector, with
the same two ingredients as in 2D: tied degrees of freedom on the cut faces of the tetrahedral mesh, and rotated
images in the boundary-element kernels. The scalar potential makes the tying simpler than in 2D: psi(R x) = s psi(x)
on matching face nodes.
