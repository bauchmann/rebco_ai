# The 3D iron's boundary elements compressed, and its solve iterative (agreed 2026-11-29, D32; built as `Iron3D(bem="hmat")`)

ROADMAP item 4b. Asked by the owner on 2026-11-29: "I am sure large BEMFEM cases need iterative solve. We should
do that today." Sections 1 to 8 are the formulation as written and agreed before any code; where it departs from
the item's wording it says so and why (sections 3 and 8). **Section 10 is what was built, and the two places where
the build had to differ from the formulation, both found by measurement.** Section 9 answers the owner's question
about an MLFMM.

## 1. What is dense today, and what it costs

`em3d.iron.Iron3D` (module text) solves, per Newton iteration on mu, with `a` the unknowns of psi after the
ties and held nodes (all nodal values are `T a`) and `q` one value per boundary triangle:

    [ K^      -C ] [da]   [-rF]       K^ = T^T K T       FEM tangent, exact (dmu term in), sparse, symmetric
    [ B        S ] [dq] = [-rB]       C  = mu0 T^T E Mb  E: boundary nodes into all nodes; Mb (nb, nt); sparse
                                      B  = Bpsi Tb       Bpsi = c_e P - Dn (nt, nb); Tb = (T)_Gamma, sparse
                                      S  (nt, nt)        single layer at the centroids, exact integrals

with Dn the double layer (7-point rule) and c_e = 1 + (row sum of the double layer over the CLOSED surface, the
images without their signs). The dense objects, all geometry-only except the last:

| object | size | made | cost |
|---|---|---|---|
| S | nt^2 | `_single`, every entry `_tri_pot` | the storage |
| Dn, Bpsi | nt nb | `_double` | the storage |
| LU of S | nt^2 | once | (2/3) nt^3 |
| S^-1 Bpsi (`_SiB`, `_SiBT`) | nt nb | once | nt^2 nb |
| W = mu0 MbT S^-1 Bpsi Tb | nd^2 | once | nb nt nd |
| Kdd + W, its LU | nd^2 | **every Newton iteration** | (2/3) nd^3 |

With nt ~ 2 nb (a closed triangulated surface) that is about 9 nb^2 doubles held at once, 72 nb^2 bytes: 7 GB at
nb = 1e4 boundary nodes, 29 GB at 2e4. The set-up is cubic in nt and the Newton iteration cubic in nb. The
yoke of `profile_3d/time_iron.py` at h = 10 mm (9760 triangles) already spends 6.5 s in set-up and 1.45 s per
linear solve; at h = 5 mm (about 4e4 triangles) it does not fit a laptop at all.

## 2. The compressed operators

Two H-matrices, both geometry-only, built once in `Iron3D.__init__` when `bem="hmat"`:

* **S_H**, rows the centroids (nt), columns the triangles (nt). Cluster tree on the centroids for both; the
  column clusters' boxes are those of the triangles' VERTICES, not the centroids, so that admissibility sees the
  elements' extent (as `hmat_point`'s `sub`).
* **D_H**, rows the centroids (nt), columns the boundary NODES (nb), the P1 assembly done inside the entry:
  D[i, k] = sum over the triangles j of node k of the 7-point integral of dG/dn_y N_k over j. Column cluster
  points are the nodes, their boxes those of the nodes' patches (the triangles round each node).

Images enter as `hmat_point` takes them: every entry is the sum over the images (R, t, s) of s times the
kernel with the source triangle (or patch) mapped by x -> R x + t and its normal by R; a block is admissible
only if it is far from EVERY image of the other cluster (`_box_images`). One matrix holds all images. The cut
faces of a sector are not boundary and never enter either matrix: the tie is in T alone (section 5).

**The free term.** c_e needs the row sum of the double layer with the images UNSIGNED. Where all images have
s = +1 it is D_H applied to ones. Where some have s = -1 it is a second, unsigned double layer, built block by
block, applied to ones and discarded as it goes (nothing stored; set-up time doubled, only for odd images).
Computed this way, c_e is consistent with the compressed D_H to the compression's accuracy, which is the point
of taking it as a row sum at all.

**The kernels, and a noise floor.** The entries are the dense path's own: S by `_tri_pot`, D by the same 7-point
rule, so that the compressed operators approximate the dense ones entry for entry and the dense-against-
compressed test measures ACA alone. One change, for S only: the exact formula has a floor that grows with
distance. Measured today against the 7-point rule on a 10 mm triangle (scratch, to become a unit test):

| distance / triangle size | 2 | 10 | 30 | 100 | 300 | 1000 | 3000 |
|---|---|---|---|---|---|---|---|
| \|exact - 7-point\| / value | 1.2e-9 | 4.3e-12 | 1.1e-13 | 7.7e-13 | 3.3e-11 | 5.8e-12 | 2.3e-9 |

Below 30 sizes the difference is the 7-point rule's error; beyond, it is the exact formula's cancellation (the
7-point rule is then right to 1e-13). At the tolerances below this is harmless, but it is exactly the
`seg_seg_axi` trap (a floor that ACA chases to kmax), so the compressed S uses the exact formula where the
distance is under 10 triangle sizes and the 7-point rule beyond. That changes entries by at most 4e-12
relative against the dense path.

**Tolerance.** `bem_tol` = 1e-6 by default (relative, per block, Frobenius, as `hmat`), fp64 storage. Why not
looser: the iron's answer is a flux, and every digit of S and Dn reaches it; 1e-6 is two orders below the
1e-4 to which the iron's field is ever quoted, and the dense-against-compressed test then has room to see a
real error. To be measured on the yoke at 1e-4, 1e-6, 1e-8 (section 7) and fixed by that.

## 3. The linear solve: GMRES on (a, q), block-triangular preconditioner

**Departure from the item's wording.** The item says "GMRES on the boundary unknowns". Today's Schur complement
on the boundary contains S^-1, which a compressed S does not give (a HODLR inverse is an approximation, and
an operator with S^-1 applied inexactly is a different operator). Two ways out: an inner iteration for every
S^-1 inside every outer product (nested GMRES), or keep q as an unknown of the one GMRES. The second is proposed:
every product is then exact to the compression's accuracy, and there is no inner loop. The interior nodes join
the GMRES too, which removes today's sparse LU of the interior and one sparse solve per product; the price is
Krylov vectors of length nv + nt instead of nd + nt (at 2e5 nodes and restart 100, 200 MB; the restart is
sized by a memory budget, as `sc2d`'s `gmres_bytes`).

The system is A x = b with A = [[K^, -C], [B, S_H]]. Right-preconditioned by

    P = [ K^ + R   -C  ]        P^-1 [f; g]:   dq = S~^-1 g                  (HODLR solve)
        [   0      S~  ]                       da = (K^ + R)^-1 (f + C dq)   (sparse LU)

* **S~** is a HODLR factorisation (`linalg.hodlr`, as the 3D sheets' `pc="hlu"`) of the single layer. `Hodlr` is
  for symmetric matrices (it symmetrises the leaves and takes the upper block as the transpose of the lower), and
  S is not: S_ij ~ G(c_i, c_j) A_j. So S~ = HODLR(sym(S A^-1)) A with A = diag(area), whose far part IS symmetric;
  the near part's asymmetry is the preconditioner's error, not the operator's. Entries from the same kernel as
  S_H. Tolerance 1e-3 (Hodlr's default). Built and factorised once: geometry only.
* **R** is a Robin term in place of the exterior Dirichlet-to-Neumann map C S^-1 B, which the exact block
  factorisation would need and which is dense. Per body b (the components `Iron3D` already finds for u),
  R_b = (mu0 / l_b) M_Gamma,b, the P1 mass matrix of the body's surface, sparse. l_b is CALIBRATED once, at
  set-up, so that R is exact on the body's constant:

      1_b^T R 1_b = 1_b^T C S^-1 B 1_b          (one GMRES on S_H, preconditioned by S~, per body)

  with the equal-area sphere's radius sqrt(A_b / 4 pi) as the guess, and the fallback if the calibration is not
  positive (possible with odd images, where held nodes make K^ invertible anyway).
* K^ + R is refactorised every Newton iteration (mu changes), as today's interior LU is.

**Why this converges, and in how many iterations.** For a block-triangular preconditioner whose (2, 2) block is
exact, the spectrum of A P^-1 is {1} together with that of (K^ + R)^-1 (K^ + C S^-1 B) (substitute; it is two
lines). That quotient compares mu (interior Steklov-Poincare operator) + mu0 (exterior one) against mu (interior)
+ an L2 term matched on constants. The two Steklov-Poincare operators are spectrally equivalent on Gamma, so the
quotient is bounded independently of the mesh. On a sphere, by spherical harmonic l (interior l/a, exterior
(l+1)/a, R = mu0/a after calibration):

    lambda_l = (mu l + mu0 (l + 1)) / (mu l + mu0)     in [1, 2) for every mu >= mu0 and every l

so for iron (mu_r 1e3: all within 1e-3 of 1) a handful of iterations, and for a magnet (mu_r 1.05, the Halbach
test) a spectrum in [1, 1.5], about a dozen to 1e-10. Not claimed for a yoke with corners: the bound is mesh-
independent there too, but its constant is not known, and it is MEASURED (section 7). If it grows with the mesh
the next step is a better R (the near-field part of C S~^-1 B), not a different method.

S~'s own error (1e-3) perturbs the (2, 2) block and costs a few iterations; it never reaches the answer.

**Why not the near field of S as the preconditioner.** It is the obvious cheap choice, and the 2D lesson
(`CLAUDE.md`, "M_near is indefinite") is that a truncated single layer is indefinite and a poor preconditioner;
HODLR keeps the whole operator at low accuracy instead.

## 4. The inexact solve inside the Newton on mu

The tangent stays exact (the dmu term in K, as now); only the linear solve becomes inexact.

* **Scaling** (as written; **wrong, see section 10**). The GMRES runs on the rows scaled as Newton's own residual is: the FEM rows by 1 / nrmF, the BEM
  rows by 1 / nrmB (`solve`'s `resid`). Its 2-norm is then Newton's norm (up to the max in `resid`), and a
  tolerance means the same thing in both. This is also the trap of `CLAUDE.md` ("pass a nonzero atol, scaled to
  the problem"): rhs is in different units in the two blocks, and a bare constant would not travel.
* **Forcing term.** At Newton iteration k with residual res_k: GMRES's relative tolerance eta_k = min(0.1, res_k),
  and an absolute one of 0.1 tol (dimensionless, in the scaled norm), whichever is met first. eta_k proportional
  to res_k keeps Newton's quadratic convergence (the linearisation error and the inexactness are then both
  O(res_k^2)); asking for better than a tenth of the outer target is wasted. The backtracking on the residual
  stays as it is.
* **The true residual is judged.** After GMRES returns, the scaled residual of A x = b is computed with the
  operators (one product) and compared with the tolerance; it is what decides, not GMRES's own estimate
  (today's `_linear_solve` learnt this: 1.1e-11 against 1e-11 sent a third of the solves to the dense fallback).
* **info is never discarded.** A miss counts in `stats["gmres_fail"]` and warns once per solve with the true
  scaled residual. If that residual is still below 0.5 (the step is a descent direction for the backtracking) the
  step is taken; if not, the solve raises with the iteration counts. No silent dense fallback on this path: the
  point of the option is the case where dense does not fit.
* **The converged answer is the compressed problem's.** The Newton residual is evaluated with S_H and D_H, so
  Newton converges to 1e-9 in its own norm regardless of `bem_tol`; `bem_tol` sets the distance to the dense
  path's answer, which is what the reference tests compare.

## 5. Mirror images and the sector's cut faces

* **Images**: in the two H-matrices only (section 2), with the sign; the free term unsigned. Held nodes (an odd
  mirror plane, an antiperiodic axis) are not unknowns, through T, exactly as now.
* **The sector's tie** enters through T only: K^ = T^T K T, B = Bpsi Tb, C = T^T E Mb, all sparse products in
  the matvec. Tb is kept sparse on this path (`_Tb` is `.toarray()` today). Nothing of the tie reaches the
  H-matrices: the cut faces are not boundary.
* u (the source's surface potential) is untouched: its least-squares system is sparse already.

## 6. The coupling evaluations (item 3, if the day allows; formulation brief, to be detailed before coding)

* **iron -> sheets, `field_operator`**: a rectangular H-matrix, rows the sheets' centroids, columns the iron's
  nodes (double layer, analytic gradient) and triangles (single layer: the analytic gradient of the 7-point rule
  in the far field; the central difference of the exact potential only in the near blocks, as now). Six
  component operators or one with 3-vector rows. fp32 storage at 1e-5 (Kc(B) accuracy, as the dense map is
  fp32 today). The 8 GB refusal then applies to the compressed storage.
* **sheets -> iron, `Model3D.iron_source`** (`SheetField.at_points`, a direct sum over 7 points per triangle): a
  rectangular H-matrix of the same Biot-Savart contract with targets on Gamma, its near part the exact one that
  `at_points` already has. Geometry-only, so built once.

Both are field evaluations, so they could later go to a tree or to RAT's MLFMM (`MLFMM_FARFIELD.md` 6a); the
H-matrix first because it is in the package and its accuracy is controlled by the same tolerance.

## 7. Tests and the measurement

Unit (fast, small meshes):
* S_H and D_H against `_single` / `_double` (with images: a mirror pair and a 4-sector) to `bem_tol`, by
  products with random vectors; the free term against the dense one.
* the far-field gate of `_tri_pot` (the table of section 2 as a test).
* the preconditioned GMRES count on the sphere at mu_r 1.05, 10, 1e3 and two mesh sizes: bounded, not growing.
* a GMRES miss is counted and warned, and a bad one raises (monkeypatched iteration limit).

Reference (`@pytest.mark.reference`):
* the permeable and the saturating sphere, and the Halbach cylinder, against their closed forms with
  `bem="hmat"` to the same tolerances as the dense tests;
* dense against compressed on the yoke, on the brick with a mirror, and on a sector against the whole body
  (`test_em3d_iron_sector.py`'s cases): psi, q and B in the bore to a few times `bem_tol`.

Performance (`PERFORMANCE.md` row): the yoke of `profile_3d/time_iron.py` at h = 15, 10, 7.5 and 5 mm, dense and
compressed: set-up, memory, Newton iterations, GMRES per Newton, time per linear solve, B in the bore against
each other. The crossover is expected below 1e4 triangles; at 5 mm dense is not expected to fit.

## 8. To decide

1. **GMRES on (a, q) with q kept as an unknown** (section 3), rather than "on the boundary unknowns" with an
   inner S^-1 per product. The interior nodes are in the GMRES too.
2. **The preconditioner**: block-triangular, HODLR of the single layer in the (2, 2) block, sparse LU of
   K^ + R with R a Robin term calibrated on each body's constant in the (1, 1) block.
3. **The forcing term** eta_k = min(0.1, res_k), absolute floor 0.1 tol, in Newton's scaled norm; a miss
   counted, warned, and raised if the residual is not halved.
4. **Tolerances**: `bem_tol` = 1e-6 (to be confirmed by the yoke measurement), HODLR 1e-3; the exact single-
   layer formula within 10 triangle sizes and the 7-point rule beyond.
5. **Interface**: `Iron3D(..., bem="dense" | "hmat", bem_tol=1e-6)`, dense the default until the reference tests
   agree; `info()` reports storage, ranks, GMRES counts.
6. The coupling evaluations (section 6) after 1 to 5 are built and measured, as a second step.

**Agreed by the owner on 2026-11-29 ("yes build it"): DECISIONS D32.**

## 9. Will an MLFMM beat the H-matrix here at some size? (the owner's question, 2026-11-29)

For the PRODUCTS, yes, and the design keeps the door open. For the iron as a whole, the binding limit at large
sizes is the preconditioner, which an MLFMM does not replace.

* **The products S q and Dn phi.** These are exactly the kind of operation RAT's MLFMM beat the H-matrix on
  (`PERFORMANCE.md`, "Project-Rat's MLFMM against the H-matrix"): on a GPU at every size from 1e4 to 1e6; on a
  CPU the H-matrix's product stays faster up to 3e5 but its memory does not (9.6 GB at 1e5 points and 1e-6,
  refused at 3e5). The iron's boundary is a surface, so its blocks have lower ranks than the ball of that
  benchmark, and the crossover in memory moves up, perhaps to a few 1e5 triangles; on a GPU it is already there
  at 1e4 for product time. So the two products go behind one interface (`apply_S`, `apply_D`, which an MLFMM
  can provide), and nothing else in the solve depends on them being H-matrices.
* **What an MLFMM does not give: the preconditioner.** The HODLR of the single layer is built from the kernel's
  ENTRIES (`Hodlr` takes a `block(I, J)` callable), not from the H-matrix, so it survives a switch of the
  products unchanged. But a closed surface cut in two meets about sqrt(N) unknowns at the cut, so its ranks grow
  like sqrt(N), and HODLR's memory like N^1.5 and its factorisation like N^2 (the `hodlr` module text: the
  weakly admissible format pays for its BLAS-3 arithmetic this way). That, not the product, is what sets the
  largest iron this path can hold. Where it binds is measured on the yoke (section 7: ranks by level against N).
  The remedies past it are a strongly admissible H-LU, or a preconditioner on a coarser boundary mesh; not an
  MLFMM.
* **The coupling evaluations (section 6)** are products only, with targets distinct from the sources: the
  MLFMM's case without reservation, decided on memory and per-pass time as `MLFMM_FARFIELD.md` 6a says.

So: H-matrix products now, an MLFMM product as a later switch where the H-matrix's memory or the GPU's speed asks
for it, the HODLR preconditioner in either case, and its own growth measured as the real limit.

## 10. As built (2026-11-29), and what had to change

`Iron3D(..., bem="hmat", bem_tol=1e-6, bem_leaf=64, pc_tol=1e-3, gmres_bytes=2e8)`; `em3d/iron_bem.py` holds the
compressed operators (`BEMHMatrix`). The dense path is the default and is unchanged (its code moved into
`_dense_bem`; its 44 tests pass as before). Tests: `tests/unit/test_em3d_iron_hmat.py`.

**1. The ACA needed a guard against unvisited rows.** On a yoke (flat faces) the compressed double layer was wrong
by 8e-3 at h = 10 mm and 1.7e-3 at h = 15 mm, the same at tolerances 1e-4, 1e-6 and 1e-8, while every test on a
sphere and on small bricks agreed to a third of the tolerance. The double layer vanishes between coplanar
triangles, on whole sub-blocks, and ACA with partial pivoting met its stopping test with rows it had never visited
still unresolved. The symptom in a solve was a field in the bore 1e-3 off the dense path's, independent of the
tolerance, which is how it was found. Fixed as `linalg.hodlr` guards its own cross approximation: before a block
is accepted, 16 unused rows spread over it are evaluated in full, and one whose residual exceeds four times its
share of the tolerance becomes the next pivot. After: 1.0e-7 on the 15 mm yoke, 2.2e-7 on the 10 mm one. The
regression test is that yoke (`test_the_double_layer_of_a_body_with_flat_faces`). **`linalg.hmat.aca` and
`hmat_point._aca` have the same stopping test without the guard**; their kernels (1/r, field components) have no
coplanar zeros, which is presumably why nothing has shown, but it is not proven: a follow-up.

**2. GMRES cannot run in Newton's scaling.** Section 4 had GMRES on rows scaled as Newton's residual is. Where the
source field vanishes (a magnet alone: the Halbach cylinder) Newton's scale for the BEM rows is its floor, 1e-30,
at the zero start, and that row scaling is a similarity transform of the preconditioned operator with a condition
of 1e30: GMRES made no progress in 600 iterations. The dense path never noticed, because it solves directly. Now
GMRES runs on rows balanced by the operator itself (the FEM rows over nF, the BEM rows times kappa / nF with
kappa = |C 1| / |S 1|, geometry only), and its answer is JUDGED in Newton's norm, the BEM scale taken at the
candidate state as `solve`'s residual takes it, against max(eta_k res_k, 0.1 tol); a miss continues from the
iterate with a tighter tolerance, three times at most, and only then counts as a miss (warned; taken if it halves
Newton's residual, an error otherwise).

**What held as formulated.** The block-triangular preconditioner: 4 GMRES iterations per linear solve on the
sphere at mu_r 1.05, 10 and 1000, the same at 992 and 2236 triangles; on the yoke 2 to 3 per solve. The Robin
calibration: 0.999 of the sphere's 1 / a on the sphere, 0.856 of the equal-area sphere's on the yoke. The
inexact Newton: the same Newton count as dense on the nonlinear cases (within two), one or two more on a linear
case (the forcing term asks for 0.1 at the first iteration, where the dense path solves exactly). The far-field
gate of the single layer.

Measured cost against the dense path: `PERFORMANCE.md`, "The 3D iron compressed".
