# Large models: compressed operators

What to switch on above about 10 000 unknowns, in 2D and 3D, and what it costs. The index of the pages is `USAGE.md`.

## Large models: compressed operators

```python
model = Model2D(sheets, groups, images=..., iron=..., compress=dict(tol=1e-7))       # everything else unchanged
out = model.run(current, t_end, ...)                                               # or run_circuit, with thermal=
model.M.info()            # storage, ranks, setup time; model.stats["gmres"], ["sparse_factorisations"], ["gmres_failures"]
```

- **When.** The dense path holds three N x N matrices in double precision and one in single: 0.3 GB at 3000
  unknowns, 6.5 GB at 15 000 (16.7 GB at the peak of the setup), 58 GB at 45 000. Use `compress=` above
  roughly 10 000 unknowns: below, dense is faster (twice at 4560); at 15 200 compressed is faster and takes
  2.5 GB; the 14 T block coil's converged mesh (45 600) runs in 7.3 GB (`PERFORMANCE.md`).
- **What it does.** The inductance matrix and the self-field operators are held as H-matrices (near
  interactions stored, far ones as low-rank blocks to the tolerance `tol`), and every Newton system is solved
  by GMRES with a sparse preconditioner. The model, its laws, images, iron, circuits and books are the same.
- **Options:** `tol` (1e-7), `leaf` (64: largest cluster that is not split), `eta` (1.5: clusters further apart
  than their size / eta are "far"), `kmax` (96: largest rank tried), `threads` (default since 0.82.0: numba's threads capped by the physical
  performance cores, `linalg.threads.default_threads()`; 1 before), `far_dtype` ("float64"). A larger `leaf` or a
  smaller `eta` stores more near field: more memory, fewer GMRES iterations.
- **Accuracy.** `tol` is the tolerance of the blocks, not of the result. Measured on the 14 T block coil
  against the dense path: loss 2e-6, b3 1e-7 relative at `tol=1e-7`. Tighten `tol` to check.
- **Threads** are on by default since 0.82.0 (KNOWN_ISSUES 0.82.0): the product of an H-matrix with more than
  `linalg.hmat.PAR_MIN_ENTRIES` (2e6) stored entries times columns runs in `default_threads()` threads, a smaller
  one serially, which is what keeps a 2-vCPU container safe (KNOWN_ISSUES 0.14.0). `threads=1` gives the old
  behaviour. On a machine of your own, `threads=4` made the run 1.9 times faster at 15 200 unknowns.
- **`far_dtype="float32"`** stores the low-rank factors in single precision (summed in double): 34 % less memory
  for the operator, the product off by about 3e-8 of its largest entry. With the 2D default `tol=1e-7` that is not
  well inside the tolerance, so the 2D default stays "float64" (DECISIONS D40).
- **Not available:** `linear = "direct"` and `shielded_state` (both need the dense matrix).
- **What to watch:** `stats["gmres"] / stats["linear_solves"]` (iterations per Newton system: 14 on the block
  coil at 4560 unknowns, 39 at 15 200, 91 at 45 600) and `stats["gmres_failures"]`, which must be zero; a failure also
  warns. The run report records all of it.
- **The preconditioner: `pc="hlu"` from 10 000 unknowns by default, `pc="near"` below** (DECISIONS D31; either
  can be asked for: `compress=dict(tol=1e-7, pc="near")`). With "near" the Newton
  systems are preconditioned with the near field of M, and the iterations per system grow with the mesh (the
  numbers above are its). With `pc="hlu"` the whole operator is factorised hierarchically (`linalg.hodlr`, DECISIONS
  D29) and they do not: 3 to 8 per system on the same three meshes, the run 4 times faster at 15 200 unknowns
  and 19 times at 45 600, in less memory (`PERFORMANCE.md`, "The hierarchical factorisation"). The result
  is the same: it is a preconditioner, and GMRES still stops on the true residual. Below 10 000 unknowns the
  one-off compression costs more than it saves (1.6 s against 0.7 s at 4560), hence the threshold.
  `pc_tol` (1e-3) is its one accuracy knob: tighter means fewer iterations and a larger factorisation (1e-4
  at 45 600 unknowns: 100 iterations for 179, 151 MB for 91 MB, the same run time);
  `pc_leaf` (128) is the size of the dense blocks at the bottom. Its one-off compression is compiled (Cartesian metric;
  the axisymmetric one goes through Python) and runs in `threads` threads; the first model of a process pays
  about 5 s of compilation. `model._hodlr.info()` gives ranks, memory and
  set-up time after the first step; `stats["hlu_factor_s"]` the time spent factorising. Works with both
  metrics, images, circuits and iron. In 3D the option exists (`Model3D(compress=dict(pc="hlu"))`, sheets and
  contacts, not with `volume=`) and lowers the iterations too, but it pays in time only where the sparse LU
  of the near field is expensive (a stack of tapes that fills a volume: 1.5 times faster) and costs a factor
  of two on a wound coil with contacts: read KNOWN_ISSUES before using it there. For a winding, `model.pc_coords = turn_coordinate_per_node`
  (set before the first step) makes its cuts follow the tape: cheaper factors, a slower one-off compression;
  measured, it pays only on long runs (KNOWN_ISSUES).
- **The far field by Project-Rat's MLFMM (3D sheets, a prototype since 0.63.0, DECISIONS D34):**
  `Model3D(compress=dict(far="mlfmm", far_options=dict(num_exp=6, prec="fp32", device="gpu")))` replaces the
  H-matrix product of the far field and nothing else. It needs a RAT build (`far_options["rat"]` or `REBCO_RAT`;
  on lxplus `docs/dev/profile_3d/with_rat.py` sets it up) and is meant for a GPU above about 3e4 points. The
  default stays `far="hmat"`. Limits: KNOWN_ISSUES 0.63.0.
  Since 0.72.0 the volume conductor takes it too: `VolumeModel(mesh, sources, compress=dict(far="mlfmm",
  far_options=dict(num_exp=8, large_ilist=1, prec="fp32", device="gpu")))`, and `Model3D(volume=...)` with the same
  `compress=`. `frequency()` then asks GMRES for 1e-6, not 1e-8, by default: below a few 1e-7 it stalls on RAT's
  products (KNOWN_ISSUES 0.72.0). On TEAM 7 with 9e4 unknowns the time domain ran 5 times faster than with the
  H-matrix on the same GPU node, in a seventh of the operator memory; the frequency domain about 8 times, measured
  on another node (`PERFORMANCE.md`).
- **The far field's low-rank factors are stored in float32 since 0.82.0** (DECISIONS D40), wherever the H-matrix
  tolerance is 1e-5 or looser (sheets, the volume conductor, both by default): summed in float64, the product
  moves by about 3e-8 of its largest entry against an ACA error of 1e-5, and the operator takes a third less memory.
  It is still one fixed linear operator, so GMRES converges on it as before (unlike RAT's fp32 arithmetic).
  `compress=dict(far_dtype="float64")` restores double; a tolerance below 1e-5 gets double without asking.
  Threads: `compress=dict(threads=n)`, default numba's threads capped by the physical performance cores.
