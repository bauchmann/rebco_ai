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
| 3D sheets | **not built. Plan below; no formulation question** |
| 3D iron | not built: it has no images of any kind yet (mirrors come first) |
| 3D longitudinal period | exists since 0.22.0 (`periodic_images`), with strands joined across it since 0.45.0 |

## Why the sheets are easy

The sheets are an integral formulation: there is no boundary on which to put a condition. A symmetry enters as
images. The image of a source under the k-th rotation carries s^k times its current (s = -1 antiperiodic), and the
Galerkin matrix is the sum over the images of the kernel between an element and the turned copy of the other.
In 2D the current is a scalar (along z), so a rotated image is a turned segment with a sign: nothing else changes,
and the test is the full cross-section written out.

## 3D sheets: the plan

In 3D the current is a vector in the surface, and a rotation turns its components. For a rotation by phi_m about
z with sign s_m, the energy of the image pair is

    s_m [ cos(phi_m) (Kx Kx' + Ky Ky') + sin(phi_m) (Ky Kx' - Kx Ky') + Kz Kz' ] G_m,      G_m = 1 / |x - R_m x'|.

So where the code has one scalar operator per Cartesian component (the images weighted by the diagonal of their
map, `operators.Images.W`), a sector needs three scalar operators, with the image weights s cos(phi), s sin(phi)
and s, and the product

    M = Wx^T Pc Wx + Wy^T Pc Wy + Wy^T Ps Wx - Wx^T Ps Wy + Wz^T Pz Wz.

What has to change, all of it mechanical:
- `operators.Images`: accept maps that are a rotation about one axis (now: diagonal maps only);
- `linalg.hmat_point`: bounding boxes of turned clusters (the admissibility test), the symmetric storage's check
  that the image set holds every inverse (it does: the rotations form a group);
- `operators.inductance_dense`, `CompressedInductance.apply_currents` and `near_matrix`, `MixedDense` /
  `MixedCompressed`: the cross terms between x and y;
- `field.SheetField`: the field of the image currents is the turned field;
- the model: a uniform applied field is not symmetric under the rotation unless it is along the axis, so with a
  sector the excitation must be coils that have the symmetry themselves (or the axial field); moments likewise.
Test as in 2D: one sector with images against the n sectors written out, a quadrupole coil end.
Estimated at a day's work with its tests. Not started.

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
