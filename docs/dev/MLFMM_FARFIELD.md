# A far field by Project-Rat's MLFMM: the formulation, for agreement (draft, 2026-11-29)

**Status: a draft. Nothing is built.** This is the proposal that DECISIONS D30 asks for. The owner agreed to a GPU far
field by linking RAT, the first step being "a written proposal for the near-field blocks the preconditioner needs".
Section 1 shows that this premise does not hold: the blocks exist already. The proposal is therefore about what
does need deciding. It follows the benchmark in `PERFORMANCE.md` ("Project-Rat's MLFMM against the H-matrix",
0.58.1). That benchmark recommended an MLFMM far field on the GPU above about 3e4 points. This file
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
- **Built (0.78.0)**, with the diagonal held by the operator rather than added to `C`, so that `C` stays the same
  for both far fields. F2's scale counts the pairs within an element. The subtraction leaves RAT's rounding of those
  pairs, amplified where they outweigh the rest of the element's potential; for needles and far points they do not.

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

**Measured 2026-11-29: the sheet solver does not need 1e-7. 1e-4 gives the same answer.** The H-matrix tolerance
was swept on two sheet models with the code as it is (`scsc.py ac B=0.05 tol=...`, 4 cores;
`pancake3d.py n_az=30 n_z=4 t_end=60 tol=...`, 8 cores; jobs `epsop_*`):

| tol (e_max about) | SCSC loss per cycle, J/m | SCSC Newton / GMRES | Pancake3D: largest change against tol 1e-7 over the run (V, Bz0, W, T) | Pancake3D Newton / GMRES, operator |
|---|---|---|---|---|
| 1e-7 (1.7e-7) | 1.3765e-3 | 654 / 4538 | reference | 190 / 1737, 737 MB |
| 1e-6 (1.5e-6) | 1.3765e-3 | 654 / 4539 | 2.2e-5, 1.0e-6, 1.0e-6, 3.3e-7 | 183 / 1756, 679 MB |
| 1e-5 (1.5e-5) | 1.3765e-3 | 654 / 4547 | 2.2e-6, 3.3e-7, 9.7e-8, 3.9e-9 | 190 / 1758, 624 MB |
| 1e-4 (2.2e-4) | 1.3765e-3 | 654 / 4563 | 2.7e-6, 1.3e-6, 1.8e-6, 2.5e-8 | 191 / 1918, 573 MB |

What the table shows:
- **The changes do not fall with the tolerance.** At 1e-6 they are larger than at 1e-5, so they are the inexact
  Newton's own stopping, not the far field. Against the discretisation error, the Pancake3D comparison with FiQuS
  at this mesh is 0.7 to 2.6 % (same runs, unchanged to every printed digit), and these changes are four orders
  below it.
- **No GMRES failed in any run**, the 1e-4 one included, and Newton and GMRES counts hardly move. The SCSC run was
  1.7 times faster at 1e-4 than at 1e-7 (409 against 683 s, different nodes).

**Retraction of the warning first written here.** This section said that with eps_op = 3e-6, GMRES would be asked
for a residual "below the noise of its own products". That confused two kinds of error:
- **Truncation is not noise.** An FMM's or ACA's truncation error is a fixed, linear change of the operator.
  GMRES then converges on that slightly different operator, to any tolerance, as the 1e-4 runs did with
  `eta_min` 1e-7. It changes the answer, and the table measures by how much: by nothing visible.
- **Rounding is noise.** What GMRES cannot get below is rounding: the products of an fp32 GPU code are not exactly
  linear, at about 1e-7 of the largest terms, times the cancellation in the sum. That floor sits at the size of
  `eta_min`, so with RAT's fp32 build the forcing floor still matters.

The proposal, with that:
1. **Accuracy: eps_op about 1e-4 is enough for the sheet solver**, as 1e-5 was for the volume solver on TEAM 7.
   That is RAT's fp32 build at num_exp 5 to 6, the cheapest corner of the benchmark (9 to 41 ms from 1e4 to 1e6
   points on the GPU). No fp64 build and no higher orders are needed. The H-matrix itself could also default
   looser than 1e-7: 22 % less operator memory at 1e-4 on Pancake3D. That is a separate change, to be made with
   its own reference test.
2. **The forcing floor follows rounding, not truncation:** `eta_min = max(eta_min, c u)`, with u the unit roundoff
   of the far field's arithmetic (fp32: 6e-8) and c about 10 to 100, to be set by one GMRES test on RAT's fp32
   products. For the fp64 H-matrix nothing changes.
3. **The operator states its accuracy anyway**, the measured e_max of its configuration, for the run report.
   One more check is wanted before building: the same sweep on a model with Kc(B) and iron, where the far field
   also feeds the field of the conductor law.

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

## 5a. The second preconditioner, `pc="hlu"` (D29), with an MLFMM far field

`pc="hlu"` factorises all of `M / dt + J`, not only its near field (`em3d.model._hlu_factor`, `linalg.hodlr`).
It gets M from `compressed.entry_blocks(cop, Dx, N)`, which returns any block M[I][:, J] **evaluated from the
geometry**:
- the point kernel comes from `hmat_point._k` directly, with the images and needle sub-points (`cop.sub`);
- `C` comes from `cop.group` / `cop.cross`;
- it never calls `H.apply` and never reads an ACA block.

So `hlu` does not depend on which far field computes the Krylov products. Three conditions keep it so:
1. **The operator object keeps the layout `entry_blocks` reads.** `group` holds (C, far, components), `cross`
   holds (C, far, pairs, weights), plus `sub` and `images`. The MLFMM version replaces the far object in those
   tuples and nothing else. The test of F5 also checks `entry_blocks` against the MLFMM's products on a small case.
2. **The two must agree on the kernel.** `hlu` factorises the point kernel of `_k`, and GMRES applies the MLFMM's.
   Their difference is eps_op (section 4), which sits far below `pc_tol` (1e-3, the HODLR's own compression). So a
   preconditioner of that quality cannot tell the two apart. This is the same situation as today with the
   H-matrix at tol 1e-7.
3. **The memory argument moves to the preconditioner.** The MLFMM removes the far-field operator's storage (13 to
   23 GB at 3e5, refused at 1e6). `hlu` then holds the whole of M again, compressed to `pc_tol` 1e-3.
   - Its storage is O(N log N) with small ranks at that tolerance, but not measured at 1e5 to 1e6.
   - **At the sizes where the MLFMM is the only far field that fits, `hlu` may not fit either**, and the near-field
     preconditioner (`near_matrix`, sparse, O(N)) is then the one that goes with it.
   - To measure: the HODLR's `megabytes()` on the benchmark's sheets at 1e5 and 3e5. One job each, no new code.

## 5b. What is linked, and how it is built

**What is linked.** rat-common and rat-mlfmm (Project-Rat, MIT), version 3.003.2. The build uses CMake 3.30, gcc
13, CUDA 12.5, Boost 1.91, Armadillo 15.6, jsoncpp 1.9.6 and TCLAP 1.2.5, exactly as in `RAT_BUILD.md`. Nothing
else of RAT is used: not rat-math, not rat-models.

**The binding.** A separate, optional extension package in the repository, `ext/rat/` (a working name), not part of
the `rebco_ai` wheel:
- **Code:** one C++ file against RAT's public API (`CurrentSources`, `MgnTargets`, `Mlfmm`: what `rat_bench.cpp`
  uses), exposed with nanobind and built with scikit-build-core.
- **Interface:** set-up from the points and the image copies, then `apply(Q) -> Y`, in float64 at the boundary.
- **Imports:** `rebco_ai.linalg.mlfmm` imports it lazily. Without it, `far="mlfmm"` raises an error that says
  how to build it, and `far="auto"` falls back to the H-matrix with a warning in the run report.
- **Dependencies:** the main package keeps no compiled dependency and no new runtime requirement.

**On lxplus.** The GPU environment (`cluster/requirements-gpu.txt`, `env-gpu.sh`, built on demand) gains one step:
- **Archive:** unpack the RAT archive built by `rat_build.sh` (on EOS, as today).
- **Extension:** build the extension against it with the same LCG view (`env_rat.sh`), on the GPU node or once per
  archive on a CPU node.
- **Libraries:** the extension finds RAT's libraries through `LD_LIBRARY_PATH` from `env_rat.sh`, never through
  an absolute RUNPATH. That failure cost the first archive (`RAT_BUILD.md`).
- **Upgrades:** a new RAT version is a new archive and a rebuild of the extension; old archives stay on EOS for
  reproducing old runs. The run report records the archive.

**In CI.** The shared runners have no GPU, so CI tests the contract on the CPU:
- **Image:** a CI job (`rat-ext`, on merge requests and nightly, like `reference`) builds rat-common and rat-mlfmm
  with `RAT_MLFMM_CUDA=OFF`. Estimated from the lxplus build (rat-common 34 s, rat-mlfmm 165 s WITH CUDA): a few minutes without
  CUDA, plus Armadillo. The result is cached as an image or a job artifact, keyed on the RAT version.
- **Tests:** the job builds the extension and runs the F5 tests, MLFMM against `PointHMatrix` with every image kind
  and with needles. The CPU path computes the same sum as the GPU path, so this tests the contract. It does not
  test speed or the GPU kernels.
- **Unit job:** the ordinary `unit` job is unchanged; the tests `pytest.importorskip` the extension.
- **GPU tests:** a nightly lxplus GPU job through the job box runs them on the device.

**Licence (for `THIRD_PARTY.md`).** RAT is MIT; this repository is GPL-3.0-or-later. Linking MIT code into a GPL
work is allowed, and nothing is copied.
- **What to list:** `THIRD_PARTY.md` gets a section "Linked, not copied" with: Project-Rat rat-common and
  rat-mlfmm, version, source (gitlab.com/Project-Rat), MIT, "linked by the optional extension `ext/rat`; no RAT
  source file is in this repository".
- **Notices:** RAT's copyright and licence notice ship with the built extension, as MIT requires for
  redistributed binaries (the archive's `prefix/share` or a `LICENSE-RAT` next to the extension).
- **Snapshots:** the RAT tarballs used for the build stay in the parent folder (`../striation/rat-*`) and on EOS,
  not in this repository.
- **Benchmark driver:** `rat_bench.cpp` (`docs/dev/profile_3d/`) is our code, against RAT's public API, and is
  marked so in its header.

**Built (2026-11-30, D34 point 4): `ext/rat`.** What was built differs from the plan above here:
- **Where it is built.** Not once per archive on a CPU node: in the job that uses it, by `ext/rat/build.sh` called
  from `with_rat.py --ext` (about a minute for both precisions; it needs the job's own Python headers, which the
  build node of the archive does not have). Recipe: `RAT_BUILD.md`, "The extension".
- **Interface.** `Far(T, R, t, w, gpu, num_exp, ...)` takes the points and the images, not the copies: the copies
  and their currents are made in C++, so nothing of size n_img x M is ever in Python. `apply(q, out)` reads q
  (M x 3) and writes out (M x 3) in place.
- **Fallback.** `far="mlfmm"` without the extension does not raise: `MlfmmPointOperator(backend="auto")` uses
  the pipe, which stays (and is what the `fake_rat.py` contract tests exercise everywhere). `backend="ext"` raises
  with the build instructions.
- Not done: the CPU-only RAT build in a CI job (`rat-ext`); `far="auto"` (D34 point 3) is still not built.

Measured on GPU nodes (`PERFORMANCE.md`, "RAT in process"): the product 1.6 to 3.2 times faster (1e5 to 1e6
points, 1 and 7 images, fp32), the two backends equal to 2e-16 without images and 5e-8 with them; SCSC 181 s
against 198 s through the pipe on the same node, the same loss.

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

## 6b. The field for Kc(B), measured (2026-11-29)

`profile_3d/field_vs_tree.py`, jobs `fvt_*`: the far part of `SheetField.at_centroids` (the Biot-Savart sum of the
point currents at the centroids, targets the sources themselves) by SheetField's own tree (leaf 24, theta 0.4 /
0.2 / 0.1 / 0.05) against RAT's MLFMM (field B, num_exp 2 to 8, both interaction lists). Both run on the same node,
8 threads. RAT's direct sum agrees with ours to 5.4e-10 at every size; that is exactly RAT's measured mu0
(CODATA) against our 4 pi 1e-7. The table gives ms per evaluation, the cheapest configuration reaching e_max:

| geometry | N | node | <= 1e-3: tree / RAT CPU / RAT GPU | <= 2e-4: tree / RAT CPU / RAT GPU |
|---|---|---|---|---|
| stacked tapes | 1.0e4 | Xeon 4216 + T4 | 40 / 53 / (T4 not in the build) | 40 / 78 / - |
| stacked tapes | 1.0e4 | Xeon 8468 + H100 | 21 / - / **4.9** | 21 / - / **9.0** |
| stacked tapes | 3.2e4 | Xeon 8468 + H100 | 155 / 61 / **5.3** | 287 / 73 / **8.6** |
| stacked tapes | 1.0e5 | Xeon 4216 + T4 | 2016 / 582 / - | 4258 / 1112 / - |
| stacked tapes | 2.9e5 | Xeon 8468 + H100 | 7039 / 534 / **9.1** | 16004 / 835 / **10.9** |
| stacked tapes | 1.0e6 | Xeon 8468 + H100 | 43914 / 2196 / **40** | 127610 / 3827 / **54** |
| pancake | 1.0e4 | Xeon 4216 + T4 | 27 / 20 / - | 63 / 32 / - |
| pancake | 3.0e4 | Xeon 4216 + T4 | 403 / 157 / - | 841 / 218 / - |
| pancake | 1.0e5 | Xeon 4216 + T4 | 2746 / 935 / - | 6762 / 1390 / - |
| pancake | 3.0e5 | Xeon 8468 + H100 | 8788 / 662 / **12.0** | 22890 / 1061 / **15.1** |
| pancake | 1.0e6 | Xeon 8468 + H100 | 7341 / 1415 / **34** | 46595 / 2327 / **43** |

The T4 nodes' GPU columns are missing because that build had no code for compute capability 7.5 (`RAT_BUILD.md`;
fixed since). The 1e4 stacked tapes were rerun on an H100 node instead (job `fvt_sheets_1e4_gpu`): there the GPU
has a floor of about 5 ms per evaluation whatever num_exp, so at 1e4 it gains only a factor of 2 to 4 over the
tree.

What it says:
- **This is a far bigger gain than for the inductance.** The tree is not a fast competitor at the accuracy Kc(B)
  needs: at theta 0.1 (about 2e-4) its cost grows faster than N log N, from 40 ms at 1e4 to 7 to 9 s at 3e5 and 44 to 47 s at 1e6.
- **On the CPU alone, RAT is 2.5 to 33 times faster than the tree from about 3e4 points** (from 1e4 on the pancake),
  and equal or slower only at 1e4 on the stacked tapes.
- **On a GPU, RAT is 30 to 2400 times faster than the tree from 3e4 points:** 5 to 15 ms from 3e4 to 3e5 points
  and 34 to 54 ms at 1e6, where the tree takes 7 to 128 s per evaluation; at 1e4 a factor of 2 to 4, against the GPU's floor of about 5 ms. The field evaluation was 14 to 18 % of a wound-coil run and 45 to 72 % of a stacked-tape run with Kc(B)
  (`PERFORMANCE.md`), so this is the single largest acceleration this study has found.
- **So the field evaluation has its own threshold, and it is low:**
  - RAT on the CPU above about 3e4 points (1e4 on windings);
  - RAT on the GPU wherever there is one;
  - the tree below that.

  The accuracy target is set by Kc(B), not by the solver. fp32 at num_exp 5 to 7 meets it, and the noise-floor
  question of section 4 does not arise.
- **The tree itself may have been the weak point**, not because trees are slow: SheetField's is a monopole plus
  first-moment tree evaluated per target. A proper FMM on our side would close some of the gap. That is a
  separate question; the measurement stands as it is for the code as it is.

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

## 7. For the owner to agree

**Not a point to agree: "the near-field blocks assembled separately".** D30 named this as the first step. It is
already the case in every operator of the package (section 1), and no preconditioner reads the H-matrix. Nothing
has to be built for it. What remains are the six points below; each is a yes / no / change.

1. **The contract (section 3).** The MLFMM must compute exactly the point kernel that the near correction C was
   made against:
   - images as copies of the sources, with their weights;
   - coordinates scaled so that RAT's 1 um mask drops only a point's own pair;
   - a point at zero distance from another image refused;
   - needle sub-points: their own pairs as a diagonal correction. Built in 0.78.0 (it was refused before).
2. **Accuracy (section 4, measured).** e_max about 1e-4 is enough for the sheet solver: SCSC and Pancake3D give
   the same results at tol 1e-4 as at 1e-7. That means RAT's fp32 build at num_exp 5 to 6, with the Krylov forcing
   floor tied to fp32 rounding, not to the truncation.
3. **Where it is used (benchmark, `PERFORMANCE.md`).**
   - `compress=dict(far="mlfmm")` on the GPU above about 3e4 points, selected by `far="auto"`.
   - The H-matrix stays the CPU path and stays the default.
   - Sheets first. The volume and mixed operators later, with the same contract.
4. **The binding and build (section 5b).**
   - An optional extension package linking RAT (MIT, linked, not copied).
   - Built against `rat_build.sh`'s archive in the lxplus GPU environment.
   - A CPU-only RAT build in a CI job for the contract tests.
   - Listed in `THIRD_PARTY.md` under "linked, not copied".
   - The prototype on the branch uses a persistent RAT process over a pipe instead (no compiled extension). It is
     to be replaced by the extension if the owner agrees. **Built 2026-11-30** (`ext/rat`, end of section 5b); the
     pipe stays as the fallback where the extension is not built.
5. **`pc="hlu"` beside it (section 5a).** Unchanged. But its memory at 1e5 to 1e6 is to be measured before an
   MLFMM far field is offered with it: where only the MLFMM fits, the near-field preconditioner may be the one
   that goes with it.
6. **The field evaluations (sections 6 and 6a).**
   - The Kc(B) field and the sheets <-> iron coupling get the same switch only where the field-mode benchmark
     shows a gain. That benchmark is running; the 3e4 threshold is not assumed.
   - The iron's BEM block is NOT moved to the MLFMM. It went to the package's H-matrix with GMRES and a HODLR
     preconditioner (ROADMAP 4b, branch `claude/iron-bem-compressed`).
   - Field derivatives are a separate session's work.

**Status of the prototype** (branch `claude/mlfmm-nearfield-draft`, `linalg.mlfmm`, an option only): tests in
`tests/unit/test_linalg_mlfmm.py` (five image kinds, the mask, the sheet operator against `far="hmat"`).

**First whole run with RAT as the far field (2026-11-29, job `mlfmm_scsc_gpu`, an H100 NVL node, 4 cores):** the
SCSC cable's AC loss at 50 mT (`with_rat.py ... scsc.py ac B=0.05 far=mlfmm nexp=6 device=gpu`).

| SCSC, 14 112 triangles, 3 periodic images | far field | set-up | run | Newton / GMRES (failed) | loss J/m per cycle |
|---|---|---|---|---|---|
| RAT MLFMM, fp32, num_exp 6, GPU | RAT, the tree once, a product over a pipe | 11.6 s (110 MB: the near part) | **217 s** | 654 / 4517 (0) | 1.3765e-3 |
| H-matrix tol 1e-7 on a GPU (0.55.0, `PERFORMANCE.md`) | cupy | 23.0 s | 426 s | 654 / 4538 (0) | 1.3765e-3 |
| H-matrix tol 1e-7, CPU | compiled | 19.9 s | 617 to 683 s | 654 / 4538 (0) | 1.3765e-3 |

The same loss to every printed digit, the same Newton count, and no GMRES failure, with the prototype's first run.
It ran on another node type than the H-matrix GPU run (an H100 NVL against an A100), so the factor of 2 is node
and code together. Each image is a copy of the sources, so RAT sums 7 x 14 112 sources here. The product crosses a
pipe in float64 twice. Neither cost has been taken out yet.

**Pancake3D with RAT as the far field (job `mlfmm_pancake_gpu`, H100 NVL, fp32, num_exp 6):** the FiQuS comparison
table (V, Bz0, W and both temperatures at 10, 25, 50 and 60 s) is the same as with the H-matrix at tol 1e-7 to every
printed digit, except Bz0 at 25 s (-329.86 against -329.85 mT). Sheet loss 0.01551 against 0.01552 J, everything
else in the energy book identical. 187 Newton / 1916 GMRES (0 failed) against 190 / 1737: 10 % more GMRES. Operator
345 MB (the near part alone) against 737 MB. Run 494 s against 611 s, but the reference ran on a CPU node, so that
is no speed comparison; at 19 200 triangles the far field is not what this case spends its time on.

**The contract tests on the GPU found a bug, now fixed (2026-11-29).** F2 says the coordinates go to RAT
multiplied by s; the code divided them by s (and the result by s too). Where no pair is closer than RAT's mask after
the division, the two are the same operator, because the kernel is homogeneous of degree -1. That is why the image
tests, SCSC and Pancake3D were unaffected. Where pairs are closer than 1 um, dividing pushes them deeper into the
mask: the test with points 0.3 um apart gave e_max 1.09, every near pair dropped. A second test, the sheet operator
against `far="hmat"`, missed its 1e-5 by 25 % (1.25e-5). That is accuracy, not the contract: RAT's small
interaction list stops at about 1e-5 at num_exp 8, so the test now asks for the large one. Rerun on GPU and CPU:
jobs `mlfmm_tests_gpu` and `mlfmm_tests_cpu` (20261129_141153).

**The volume and mixed operators with RAT as the far field (0.72.0, D34 point 3).** `compressed.far_operator` builds
either far field, and `VolumeInductance` and `MixedCompressed` take `far=` and `far_options=` as
`CompressedInductance` does. Tests: the volume operator (no images) and the mixed one (a strip above a volume, with
periodic images) against `far="hmat"`, below 1e-5 with num_exp 8 and the large list; 10 of 10 on a GPU node (job
`mlfmm_tests_vol_gpu`). On TEAM 7 h4 (89 886 unknowns) the solution agrees with the H-matrix at 1e-8 to 1e-7 in
fp32 and fp64 alike, the time domain is 5 times faster on the same node, and the operator takes 284 MB against
2139 MB (`PERFORMANCE.md`). **The frequency domain's GMRES stalled at 3-5e-7 when asked for 1e-8**, which an
H-matrix at 1e-5 reaches without trouble. **Its cause is not established.** Truncation is a fixed linear change
of the operator, and GMRES converges on any fixed linear operator, so this is not the truncation (section 4). Nor
is it fp32 rounding: the fp64 build stalls at exactly the same iteration counts. What remains is a product that is
not exactly the same linear map from call to call: non-deterministic summation order on the GPU, or a step in RAT
that depends on the data (a threshold relative to the largest source, for example). To find out, apply the operator
twice to the same vector and to a sum of two vectors on a GPU node. The default is meanwhile 1e-6 with RAT; there it
takes 30 and 51 iterations and the solution is unchanged.
