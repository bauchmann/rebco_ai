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
| 2D iron | **done, 0.52.0** (D23): rotated images in the boundary elements, the two cut faces tied weakly so that their nodes need not match (`em2d.iron.cut_face_tie`, `IronMesh(cut=...)`); one sector against the whole ring 1e-9, static and in a run (`tests/unit/test_em2d_iron_sector.py`) |
| 2D axisymmetric | not applicable: the rotation about the machine axis is the metric itself |
| 3D sheets | **done, 0.51.0**: `linalg.hmat_point.sector_images(n, antiperiodic)`, `combine_images` with a mirror or a period; dense and compressed, the field of the image currents; one sector against all sectors, 1e-10 dense and 1e-7 compressed (`tests/unit/test_em3d_sector.py`). Not: sheets that cross the cut, contacts across it, a volume conductor |
| 3D iron | **mirrors done, 0.53.0**: `Iron3D(images=mirror_images(...))`; a half, a quarter and an eighth of a brick against the whole, 1e-12; with sheets 1e-6 (`tests/unit/test_em3d_iron_mirror.py`). **A sector done, 0.56.0** (D25): `Iron3D(images=sector_images(...))`, alone or with mirrors; the two cut faces found and tied weakly, their meshes need not match; a ring and a cylinder as one sector against the whole 1e-12, with sheets 1e-7 (`tests/unit/test_em3d_iron_sector.py`). Not: a volume conductor, a period along the axis tied |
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

## 2D iron: as built (0.52.0; decided in D23)

The owner's answers to the two questions of the proposal: "the two faces of the mesh better do not need to have the
same mesh. iron and conductors always shall have the same symmetry."

The iron is P1 finite elements for the potential A in the iron, coupled to boundary elements on its surface for
the air. A sector needs two things.

**1. The boundary elements.** The iron's surface is what of it lies inside the sector; the cut faces are NOT
boundary (the iron continues there). The single and double layer take the images of the boundary segments as they
took mirror images: the image of a segment under y -> M y with sign s carries the image of its normal, M n, and
s times its density. `Iron` now reads the model's images as linear maps (`Images.maps`), mirrors and rotations
alike; the free term of the collocation is unchanged, because the images complete the contour to a closed one.
A piece of iron that does not reach the sector's edge needs nothing else.

**2. The cut faces** of iron that goes all the way round. The potential on the second face is the image of the
first: A(M x) = s A(x) for the rotation M with sign s that takes the first face onto the second (found among the
model's images). With different nodes on the two faces that cannot hold point by point. It is asked for in the
mean against the second face's own shape functions (a mortar condition):

    int_face N_i^b ( A^b - s A^a o M^-1 ) dt = 0        for every node i of the second face,

so the second face's nodal values are the L2 projection of the first face's trace, A^b = s P A^a with
P = Mbb^-1 Mba, the two mass matrices integrated exactly on the merged partition of the two sets of nodes
(parametrised by arc length along the first face; a node of the second face is put on it by its foot on the
first face's polyline, and refused if it is more than 5 % of an edge length off). The second face's values are
not unknowns: all nodal values are T a for the unknowns a, with T the identity on free nodes and s P on the
second face, and the equations are T^T (...). The normal flux needs no condition: it is the natural one of the
weak form, as across any interior line. With the same nodes on both faces P is the identity and this is the
standard (anti)periodic condition of rotating-machine finite elements. Held nodes of the first face drop out
of P's columns (their value is zero); a node on both faces of an antiperiodic sector (the apex on the axis) has
A = -A and must be held.

**3. Half a sector with a mirror** has no cut face at all: its two straight faces are mirror lines, on one of
which the potential is odd (held nodes) and on the other even (nothing to do); which is which follows from the
mirror's sign. Only point 1 is needed.

**What was tested** (`tests/unit/test_em2d_iron_sector.py`): quadrupole, sextupole and a three-fold periodic
sector of a ring yoke against the ring written out, linear and at 3 T: potential, field in the bore, reaction on
the conductor, linearisation, 1e-12; half a sector with either mirror sign; faces graded differently: the error
against a fine mesh is that of matching faces at every refinement (7.6e-2, 1.9e-2, 3.2e-3: second order); a run
of tapes with Kc(B) in a saturating yoke: loss, energy and state 1e-13 dense, the compressed path the same; only
the harmonics 2 and 6 of a quadrupole are there.
**The corner worry of the proposal** (whether the point where a cut face meets the iron's surface needs special
care in the collocation) did not materialise: the collocation points are edge midpoints, and the completed
contour is smooth there.
**Refused:** iron that reaches the edge of a sector without a mirror and names no cut faces (it would silently
get an even mirror's condition); faces that are not images of each other under one of the model's rotations.
**Not built / not checked:** the axisymmetric metric (no sector there); a uniform applied field `Bext` is not
checked for the sector's symmetry in 2D (in 3D it is).

## 3D iron: mirrors as built (0.53.0); a sector not

The iron in 3D is finite elements for the total scalar potential psi (H = -grad psi) with boundary elements for
the reduced potential phi of the air. Currents with the symmetry T(g x) = s T(x) have a field with
H(g x) = s R H(x) (the image of a current K is s det(R) R K, and a field is a pseudovector, which brings a second
det(R)). So **the scalar potentials have the parity of the stream function**: psi(g x) = s psi(x), and phi, its
normal derivative q and the source's surface potential u with it. For a mirror plane:

    s = -1   the field crosses the plane at right angles    psi = 0 on the plane: its nodes are held
    s = +1   no flux crosses the plane                       d psi / dn = 0: the natural condition, nothing to do

What was changed in `em3d.iron.Iron3D(images=...)`:
- the faces of the mesh that lie in a mirror plane are not boundary (the iron goes on behind them); nodes that are
  their own image under an odd map are held at zero, in the finite elements and in the reduced boundary system;
- the boundary elements take the images of the surface, each triangle with the image of its normal and the sign
  s, in the single and the double layer; the free term is the row sum over the images WITHOUT their signs,
  because that is the closed surface;
- u, which is free by a constant on every closed surface, is pinned to zero where a surface meets an odd plane;
- the field, the potential and the vector potential (of the magnetisation, M(g x) = s R M(x)) in the air sum
  over the images; the flux linked with a source coil (reciprocity) takes the coil's field at the image
  centroids, turned back;
- `Model3D` demands that the iron was set up with the model's own images (D23: one symmetry for both).
Tested: a brick in a uniform source field as a half (odd and even), a quarter and an eighth against the whole,
linear and at 6 T: reaction field, potential, vector potential 1e-12, psi up to the constant that the whole body
leaves free; two strips over a block, one strip and half the block against both: loss, state, field 1e-6.

**A sector (rotated images) is refused in 3D.** It needs what 2D has since 0.52.0, on surfaces instead of lines:
the potential on the second cut face as the L2 projection of the first's (two triangulations of the same surface,
their product integrated on the intersection of the triangles), and rotated images in the boundary elements
(which the kernels take as they are). The mirror planes of a magnet's half sector need none of that, and are
there.

## 3D iron in a sector: PROPOSAL (2026-11-28, not built; to be agreed before any code)

The house rule is to halt before this formulation. What follows is what would be built, and the three choices
that are the owner's.

**The condition.** For a rotation g by 2 pi / n about the axis with the sign s (s = -1 for an n-pole's sector),
psi(g x) = s psi(x), as for a mirror (above). The sector's iron has two cut faces, a and b = g a. So on b:

    psi^b = s P psi^a,      P = Mbb^-1 Mba,     Mbb = int_b N^b N^b,   Mba = int_b N^b (N^a o g^-1)

the L2 projection of the turned trace of face a onto the trial functions of face b. It is the 2D tie
(`em2d.iron.cut_face_tie`) with surfaces for lines; psi is a scalar, so no component is turned (in 2D A_z was
one too). The nodes of b are eliminated with T = [I; s P] as in 2D, the faces a and b are not boundary, and the
flux through them needs no equation: it is the natural condition of the reduced system.

**The boundary elements** take rotated images already in 2D; in 3D the single and double layer need the image
triangle with its turned normal and the sign s, which is what the mirror version passes: nothing new in the
kernels. The free term is the row sum over the unsigned images (the closed surface), as for mirrors. The field
operators and the dipole vector potential turn M with s R, also as for mirrors.

**The new piece** is Mba: the product of two piecewise linear functions on two DIFFERENT triangulations of the
same plane face (D23: the two faces need not have the same mesh). It is integrated on the intersection of
every overlapping pair of triangles (convex polygons of up to six corners, cut into triangles, three-point
rule: exact for the product of two linear functions). `em3d.mortar` already cuts the triangles of two facing
sheets against each other for the contacts: its clipping is to be reused, not rewritten.

**The axis.** Nodes on the rotation axis are their own image. For s = -1 and even n they are held at zero (psi
is odd under the half turn that g^(n/2) is); for s = +1 they are free and in both faces at once: they stay
masters. In 2D this was the origin, a single node; in 3D it is a line of nodes and needs the same care on each.

**Choices for the owner.**
1. Scope: rotation about a fixed axis only (z, as `sector_images`), combined with mirrors through
   `combine_images` (a half sector of a magnet: the usual case). Not: helical or screw symmetry.
2. Which face is master: proposed the face with the COARSER trace (the projection then loses nothing the
   master can hold); the 2D code takes the first. An argument, or a mesh-dependent rule?
3. Acceptance: (a) a ring of iron in an n-pole source field, one sector against the whole ring, linear and
   saturated, with matching and with non-matching face meshes: reaction field and potential to 1e-10 and 1e-3;
   (b) one sector of sheets with the sector's iron against the whole, loss to 1e-6, as for the mirrors.
   Is a magnet's yoke with its real cut (ROCCO or another) wanted as a reference case in this repository, or only in
   the magnet's project (D7)?

**Cost.** Two days: the face-to-face product (half a day, with tests of its own: the mass of the face, a linear
function carried over exactly), the tie and the reduction in `Iron3D` (half a day), the tests (a day). Nothing
in the sheets' code changes.


## 3D iron in a sector: as built (0.56.0; agreed in D25)

The owner on the proposal above: scope and master rule agreed; no magnet's yoke in this repository.
What was built is the proposal. `Iron3D(p, tet, bh, images=sector_images(n, antiperiodic))`, alone or joined
with mirrors by `combine_images`; `Model3D` takes such an iron with the same images (it refused before).

**The cut faces are found, not named.** A face of the mesh that no second tetrahedron shares, with the outward
normal n, is on a cut if its centroid's image under a map g of the images lies in another such face with the
normal -R n: there the iron goes on into its own image. The faces found with g and with its inverse are the pair
a, b = g a. (A half turn, n = 2, is its own inverse and takes the two halves of ONE plane onto each other; the
halves are told apart by the side of the axis.) Translations are left alone: a period along the axis is not tied.
In 2D the user names the cut (`IronMesh(cut=)`); here there is nothing to name, and a face that only looks like a
cut (flat, radial, but with air behind it) has no partner and stays surface.

**The tie** is `em3d.iron.cut_face_tie`: psi^b = s P psi^a, P = Mbb^-1 Mba, with Mba integrated on the
intersection of every overlapping pair of triangles of the two meshes (the clipping of `em3d.mortar`, three-point
rule on the fan of each intersection: exact). The master is the face with fewer nodes; where b has fewer, the tie
is written with g^-1. The areas of the two faces and of their overlap must agree to 1e-6, or the faces are not
images of each other and it is an error. With the same triangles on both, P is a permutation to 1e-14 and is
rounded to one.

**Nodes with a condition of their own.** Held nodes (an odd mirror plane; the axis of an antiperiodic sector,
which every rotation maps onto itself with s = -1) are zero on either face: they drop out of P's columns and are
not projected. Nodes on the axis of a PERIODIC sector are in both faces and are their own image: they stay
unknowns, and enter the projection of the slave face's other nodes as data,
psi_free = Mbb[free, free]^-1 (s Mba[free, :] psi^a - Mbb[free, shared] psi_shared).

**The reduction.** All nodal values are T a (identity on free nodes, s P on the slave face's, nothing on held
ones); residual and tangent are T^T r and T^T K T. The boundary elements see psi on Gamma = Tb d, with d the
unknowns that are solved densely: the free nodes of Gamma and, since a slave node on the rim of its face is on
Gamma too, the master face's nodes (P is a full matrix: every slave node depends on all of them). Without images
T is the identity and the solve is the one of 0.53.0, operation for operation.

**Two things the proposal did not spell out. Both were decided here, and accepted by the owner on 2026-11-29 (D30):**
1. *The source's surface potential u on the rim.* The proposal says u has the parity of psi and stops there. u
   lives on Gamma only, so on the slave face it is known on the rim, a closed line, and cannot be projected with
   P (which needs the master's values inside the face). It is carried over by LINEAR INTERPOLATION along the
   master's rim, a node of the slave rim taking its value from the nearest master rim edge (refused if that is
   more than 5 % of the edge's length away): u_b = s Pi u_a, eliminated in the least-squares fit of u as the
   slave nodes are in the finite elements. Why not a mortar on the rim as well: u is not an unknown of the iron
   but the source's own trace, fitted by least squares to H_s at the triangles' centroids; interpolation
   reproduces a linear u exactly, which is what the patch test needs, and it is second order like the fit.
   With the same nodes on both rims it is the identity.
2. *Which constant of u is free.* u is free by a constant on every closed surface of the WHOLE body. In one
   sector that is not "one per connected piece of Gamma": an antiperiodic tie between two rims of one piece
   forces the constant to zero, a periodic one leaves it, and two pieces tied to each other share one. It is
   found by walking the surface with the ties' signs: a piece that the walk closes with the opposite sign has no
   free constant, any other is pinned at one node.

**Tested** (`tests/unit/test_em3d_iron_sector.py`, generic bodies as D25 asks):
- one sector against the whole body, linear and at 6 to 30 T: half a ring in a dipole field (n = 2), a quarter in
  a quadrupole's, a sixth in a sextupole's, a third periodic; a quarter and a third of a solid CYLINDER (the axis
  held, the axis in both faces); an eighth of a ring (a quarter with an odd mirror in z). Reaction field,
  potential, vector potential: 1e-13 to 2e-10 (asserted 1e-9);
- `cut_face_tie` on two different triangulations of a face askew in space: the mass of the face, unit row sums,
  a linear function carried over to 1e-12, the identity for equal meshes;
- cut faces with different meshes: nodes moved on one face (inside it and along its rim), a node more on either
  face. The master is the coarser face in each. A patch test: iron of mu_r = 1 in an axial field leaves a
  reaction of 5e-13 of mu0 H, and psi is -H z to 1e-11 (a pointwise tie of moved nodes would not do that). Against
  the sector with equal faces in steel at 2 T: 2.2e-3 with nodes moved by a tenth of the face, 4.7e-4 on a mesh
  twice as fine (second order: the two are different discretisations of one problem);
- a sector of sheets with its iron against the whole: three strips over a ring in an axial field (periodic),
  loss 4e-9, state 9e-9, the iron's field at the strips 1e-7; four strips over a ring driven by four loops with
  alternating currents (the quadrupole), loss and state 1e-6 asserted. The ring changes the loss by 18 %.

**Not built / not checked:** a period along the axis is not tied (iron that spans a period is, as before, cut
off at its ends); a volume conductor with rotated images; contacts or sheets across the cut; helical symmetry
(D25); a body with more than one pair of cut faces per node (refused).
