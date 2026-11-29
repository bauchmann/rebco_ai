# A far field by Project-Rat's MLFMM: the formulation, for agreement (draft, 2026-11-29)

**Status: a draft. Nothing is built.** It follows the benchmark in `PERFORMANCE.md` ("Project-Rat's MLFMM against
the H-matrix", 0.58.1). That benchmark recommended an MLFMM far field on the GPU above about 3e4 points. This file
sets out what the MLFMM must compute, what stays as it is, and the decisions the owner has to make (section 7).

## 1. A correction to the 0.58.1 recommendation

The recommendation said that the MLFMM "does not give the near-field blocks the preconditioner needs", so they
"must be assembled separately", and called that the formulation step to agree. **That was wrong.** It was written
from the benchmark alone, without reading the operators. Every far field in the package already has the form

    P q = A  H (A q)  +  C q

    H  the point kernel over ALL pairs (sum over the images; the identity image leaves out i = j)
    C  sparse: for the pairs within near_factor sizes, the exact integral MINUS the point value that H holds,
       plus the exact self terms

The sheet inductance (`em3d.compressed.CompressedInductance`), the volume operator (`em3d.volume`, `L`), the mixed
sheet-and-volume operator (`em3d.mixed`) and the field for Kc(B) (`em3d.field.SheetField`: tree plus `g`, the exact
minus the point field) all have it. **None of the preconditioners reads the H-matrix:**
- `near_matrix` is built from the near pairs kept at setup (`pairs`, `pc_store`), with the shifted kernel;
- `Lnear` (volume) is built from the near values;
- `pc="hlu"` (3D) compresses M from its entries (`compressed.entry_blocks`), which evaluates the point kernel and
  `C` directly from the geometry.

So the near field and the preconditioners carry over unchanged. **The MLFMM replaces `H.apply` and nothing else.**
What has to be agreed is not a new near field. It is:
- that the MLFMM computes exactly the point kernel that `C` was made against (section 3);
- what accuracy the solver needs from it, and what the solver's tolerances must then be (section 4).

## 2. What changes, and what does not

| Part | With the H-matrix | With the MLFMM |
|---|---|---|
| far field of the point kernel | `PointHMatrix.apply` (ACA blocks, on CPU or GPU) | RAT `Mlfmm.calculate` (on the GPU; CPU possible) |
| near correction `C`, self terms | sparse, from `operators.NearField` | unchanged |
| preconditioner (`near_matrix`, `Lnear`, `hlu`) | from the near pairs / from entries | unchanged |
| Kc(B) field: far part | `SheetField` tree (CPU only) | candidate, measured separately (section 6) |
| Kc(B) field: near part `g` | exact triangle field minus point | unchanged |
| set-up | ACA of every far block: 1.6 s at 1e4, 2 to 3 min at 3e5 | RAT's tree: 0.1 to 1 s up to 1e6 |
| memory | the blocks: 13 to 23 GB at 3e5 for 1e-3 | expansions: under 2.5 GB up to 1e6 |

## 3. The contract: exactly the point kernel `C` was made against

`C` holds exact minus point for every near pair. If the far field computes a slightly different point kernel, the
difference does not cancel. It stays in the near field as an error of the size of the near pairs' point values,
which no tolerance controls. The MLFMM must therefore reproduce `hmat_point._k` term by term:

    H_ij q_j = sum_m sum_{a in i} sum_{b in j}  w_m W_a W_b q_j / |x_a - (R_m x_b + t_m)|      (m = idm, i = j left out)

**F1. Images as copies of the sources.** RAT has no images. Each image m enters as a copy of the sources at
`R_m x_b + t_m`, carrying `w_m q`, with the targets left where they are.
- **What the copies cover:** translations (periodic), mirrors with signed weights, and the sector's cross kernels
  (`images.T[:, c, d]`: still a scalar weight per image and per kernel).
- **No rotation of the current:** the kernel is scalar. The components of q go to RAT's three current components
  as independent channels, and RAT is never asked to rotate a vector.
- **Cost:** n_img x N sources. The H-matrix stores a symmetric image set once, so a model with many images (a
  periodic cable with ±K translations) pays more with the MLFMM than the benchmark, which had none.
- **To measure:** SCSC with its periodic images.

**F2. The self term and RAT's 1 µm mask.**
- RAT drops source-target pairs closer than 1 µm. That removes exactly the coincident i = j of the identity image,
  as the H-matrix does.
- Coordinates go to RAT scaled by s, with the result multiplied by s (the kernel is homogeneous of degree -1).
  s is chosen so that no pair the H-matrix keeps falls inside the mask. Setup checks this against the smallest
  image-source-to-target distance and refuses otherwise.
- A point on a mirror plane with an even weight would be at zero distance from its own image. `_k` would put inf
  there, so a model that runs today cannot have one. That is not new, but the check covers it.
- The benchmark confirmed that RAT's point kernel has no softening at the spacings in question: its direct sum
  agreed with ours to 1e-15.

**F3. Needles (`sub`, `needle_far = q`).** A needle is q weighted sub-points on both the source and the target
side:
- **Sources:** the sub-points, carrying the weights W_b.
- **Targets:** the sub-points, whose results are summed with the weights W_a.
- **Its own pairs:** `_k` leaves out all of them (a != b included). RAT keeps the a != b ones. That is a known
  diagonal: -sum_{a != b} W_a W_b / |x_a - x_b| per needle, added to the diagonal of `C` at setup. It costs q^2
  per needle.

**F4. Channels and batching.** `apply` takes (N, k):
- **Batching:** RAT takes three components per call, so it needs ceil(k / 3) calls. Ordinary sheets have k <= 3.
  The volume operator's block products (k columns times 3 components) need several calls.
- **Units:** charges `A q` (areas or volumes) go in as I dR, and the output is RAT's A divided by mu0 / 4 pi.
  This is what `rat_bench.cpp` already does.

**F5. The test that holds it together.** A unit test compares the MLFMM operator against `PointHMatrix` (tol
1e-9) on random points with each image kind and with needles, and checks agreement to the MLFMM's own accuracy.
A disagreement beyond that accuracy means the contract is broken. Comparing against the dense operator alone
would hide it.

## 4. Accuracy: the decision that matters

The MLFMM's error is a relative error eps_op of the far part of every product. Today:
- the sheet models default to tol 1e-7, which reaches e_max about 1.7e-7 (benchmark);
- the volume model defaults to 1e-5, measured adequate on TEAM 7 (`volume.py`: power to 2.5e-6, field to 4e-6).

What RAT reaches (benchmark, num_exp up to 12):
- fp32 bottoms out at 2 to 3e-6;
- fp64 also gave 2.1e-6 at 12. Below that is unmeasured; it needs higher orders and the fp64 device build.

**The solver's tolerances assume a near-exact operator, and that is the trap.**
- Krylov forcing has `eta_min = 1e-7`, and the Newton tolerance of a step is 1e-8.
- With eps_op = 3e-6, GMRES is asked for a relative residual below the noise of its own products. It cannot get
  there at any iteration count (`CLAUDE.md`: "Pass a nonzero atol"; and the noise floor of a far-field split).
- The cost would show up as GMRES failures and extra Newton iterations, not as a wrong number.

The proposal, whichever accuracy is chosen:
1. **The far-field operator states its accuracy** (`accuracy`: the measured e_max of its configuration, from a
   table like the benchmark's, or measured on a sample at setup against a direct sum: 1000 targets cost 2 s at
   1e5).
2. **The model sets** `eta_min = max(eta_min, 10 eps_op)`, and puts eps_op times the scale of the far-field
   terms into the rounding floor of the residual (`_residual_at_rounding`). With the H-matrix at 1e-7 this changes
   nothing. Arguably it should be done there too: tol 1e-7 already gives 1.7e-7 against an `eta_min` of 1e-7.
3. **Measure first what eps_op the 3D sheet solver needs**, with the code as it is: the sphere and the SCSC cable
   with the H-matrix at tol 1e-5 and 1e-6 against 1e-7, on loss, field and Newton/GMRES counts.
   - If 1e-5 is enough (as on TEAM 7), RAT's fp32 build at p = 6 to 10 does it: the cheapest point of the table.
   - If 1e-7 is needed, the fp64 build has to be measured at p = 14 to 20 before anything is built.

## 5. Interface

- **The operator:** `linalg.mlfmm.MlfmmPointOperator(points, images, sub=None, accuracy=..., device="gpu")`, with
  `apply(Q)` and `info()` as in `PointHMatrix`. RAT's tree is built once per model; each product is
  `set_currents` plus `calculate`. That is the whole of the benchmark's per-product cost, transfers included.
- **The switch:** `compress=dict(far="hmat" | "mlfmm" | "auto")`, with `auto` meaning MLFMM when
  `device == "gpu"` and N >= `far_threshold`.
  - The threshold defaults to 3e4 from the benchmark. It is to be checked on whole runs, not only on products.
  - On the CPU, the default stays the H-matrix.
- **The binding:** a small C++ extension (nanobind or pybind11) that links RAT as built by `RAT_BUILD.md`.
  - RAT is MIT; linking is allowed, and nothing is copied, so `THIRD_PARTY.md` lists the dependency only.
  - It is an optional dependency of the GPU environment (`env-gpu.sh`). The CPU environment and CI are unchanged.
  - Tests skip without it, and a nightly GPU job runs them.
- **Run report:** it says which far field ran, its configuration and its stated accuracy.

## 6. The field for Kc(B): a separate question, with its own measurement

The far part of `SheetField.at_centroids` is a different competitor, so the 3e4 threshold does not carry over:
- **What it is today:** a tree code, monopole plus first moment, at `theta = 0.1`, on the CPU only.
- **No stored operator:** its setup is a sort, and its memory is O(N). RAT's two big advantages over the H-matrix,
  setup and memory, do not apply.
- **Different kernel:** the Biot-Savart B, `C_j x (x - y_j) / |x - y_j|^3`, which RAT computes natively from the
  same point-current sources (field request H or B, van Lanen kernel off; to be confirmed in the field-mode benchmark).
- **Different accuracy target:** Kc(B) needs the field to about 1e-3 to 1e-4. That is RAT's cheapest regime (fp32,
  p about 5, 9 to 41 ms from 1e4 to 1e6 in the benchmark). The solver's noise-floor concern of section 4 does not
  arise, because the field enters the conductor law, not the Krylov product.
- **No GPU path today.** It runs at every Newton iteration and was 14 to 18 % of a wound-coil run and 45 to 72 % on
  stacked tapes with Kc(B) (`PERFORMANCE.md`). The gain may start well below 3e4, and RAT on the CPU might beat the
  tree as well. Neither is known.
- **The contract is the same as F1 to F3.** The tree's own exclusion (`pself`: an ordinary triangle's own point
  out, a needle's own points in) matches what RAT does with the mask, so `g` stays as it is.

**Proposed measurement, before any code:** the benchmark's field mode.
- `rat_bench.cpp` with field request B and targets distinct from sources, against `SheetField`'s tree.
- Run on the stacked sheets and a pancake winding, N 1e4 to 1e6, at 1e-3 and 1e-4 of the far part, with the tree
  at `theta` 0.4 / 0.2 / 0.1.
- It decides whether, and from which N, the field goes to RAT, separately on the GPU and on the CPU.
- Cost: an hour of work and one batch of GPU jobs.

## 6a. The iron's boundary elements: three operators, three different answers

Yes, the iron needs the same kind of switch, but not one switch. The 3D iron (`em3d.iron.Iron3D`, FEM inside, BEM
for the air) has three operators of the same kind, and each is in a different position:

| operator | today | what an MLFMM changes | the switch |
|---|---|---|---|
| **the BEM block** (single and double layer on Gamma, `_single`, `_double`) | dense, LU-factorised once and eliminated; each Newton iteration on mu then solves a dense system on the boundary nodes | an FMM gives products, not a factorisation: the iron's solve would become iterative (GMRES on the boundary, a preconditioner to be found), which is a **formulation change**, not a switch | **not the MLFMM first**: the package's own H-matrix with the BEM kernels plus `linalg.hodlr` keeps a factorisation and removes the N^2 storage. MLFMM only if the boundary outgrows that |
| **iron -> sheets** (`field_operator`: B at the sheets' centroids from psi, u, q on Gamma) | dense map, 3 n_sheets (nb + nt) entries in fp32, stored once; refused above `max_bytes` = 8 GB (the research code's `IRON_OP_BYTES` cliff, `CLAUDE.md`) | products only, fixed geometry, Kc(B)-type accuracy: exactly the MLFMM's case. RAT has surface charges and surface potentials (`mgnsurfacecharges`, `mgnsurfacepotentials`), which by their names are single and double layers (not yet read or tested: to be confirmed before relying on it) | yes: `far="dense" / "mlfmm"`. **The criterion is memory, not N**: at 1e5 sheet triangles and 2e4 boundary triangles the dense map is 24 GB and is refused today, whatever the speed |
| **sheets -> iron** (`iron_source`: the sheets' field on Gamma, `SheetField.at_points`) | a DIRECT sum, 7 quadrature points of every triangle at every boundary point, plus the exact near part; per coupling pass | the same Biot-Savart sum as the Kc(B) field, with targets distinct from sources: what `field_vs_tree.py` measures | yes, with the same contract as section 6 (near part unchanged). At 1e5 triangles and 1e4 boundary points the direct sum is 7e9 pairs per pass: a tree or an MLFMM wins at any size worth discussing |

The near parts stay as for the sheets: the exact (or high-order) integrals for the sheet points close to Gamma, the
point/quadrature value subtracted. The double layer needs the same contract as F1 to F3 with dipole sources in
place of charges, and its own test against `field_operator` on a small case.

**2D does not get a switch.** RAT's MLFMM is three-dimensional; the 2D kernels (log, and the axisymmetric ring
kernels of `kernels.ring`) have no counterpart there. The 2D H-matrix (`em2d.compressed`, `pc="hlu"`) stays the
only compressed path, and nothing in this file applies to it.

## 7. To decide

1. Agree the contract of section 3 (images as source copies, the scaled mask, the needle diagonal), and that the
   near field and preconditioners stay unchanged.
2. The accuracy route of section 4: first measure the eps_op the sheet solver needs, with the H-matrix as it is.
   Then fp32 (if 1e-5 suffices) or a further fp64 measurement (if 1e-7 is needed). Make `eta_min` and the residual
   floor follow the operator's stated accuracy, for the H-matrix too.
3. The binding: a C++ extension linking RAT, optional, GPU environment only.
4. The field for Kc(B): run the field-mode benchmark of section 6 before deciding. The 3e4 threshold is not assumed
   for it.
5. The iron (section 6a): the BEM block by the package's own H-matrix and HODLR (keeps the direct solve), not by
   the MLFMM; the two coupling evaluations (iron -> sheets, sheets -> iron) by a switch decided on memory and
   per-pass time, after the field-mode benchmark has shown how RAT does on targets distinct from sources.
