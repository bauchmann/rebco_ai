# Building Project-Rat's MLFMM with CUDA on lxplus

The obstacle to a RAT GPU benchmark until 2026-11-29 was the build (`../../../docs/PROFILE_3D.md` section 7:
"RAT must be built on lxplus (CMake, Armadillo, CUDA)"; the October build was CPU-only, on a laptop, against
Ubuntu's Armadillo). This is the recipe that worked on 2026-11-29 (the build first time, the archive at the second attempt): **7 minutes on an ordinary
8-core batch node, no GPU needed to build.** Script: `profile_3d/rat_build.sh`; its log is the record below.

## The idea

- **nvcc needs the toolkit, not a GPU.** The CUDA code is compiled for named architectures on a CPU batch node,
  whose queue is minutes where a GPU machine's was 15 minutes to 4 hours. The GPU jobs unpack the archive.
- **Everything but three small libraries comes from an LCG view on CVMFS**: compiler, CMake, CUDA, Boost. No
  vcpkg: RAT's own superbuild (rat-all) builds ~40 ports with it, Boost among them.
- **RAT's sources are the snapshots** in `../striation/rat-common-master.tar.gz` and `rat-mlfmm-master.tar.gz`
  (Project-Rat master; both CMake projects say version 3.003.2), shipped in the job's payload. Only rat-common
  and rat-mlfmm are needed for the MLFMM: rat-mlfmm links `Rat::Common` and nothing else. rat-math is not needed.
- The result is one archive, 16 MB, kept on EOS in the job's results:
  `/eos/user/r/rebcoai/rebco_ai_jobs/results/20261129_054406_rat_build_5b65a9/rat_build.tgz`. **Not** the first
  build's archive (`20261129_025703_rat_build_5262fe`), which does not run anywhere but its build node; see below.
  `rat_vs_hmat.py rat=auto` takes the newest such archive whose job ended with exit 0.

## The recipe as it ran

| Item | Version, source |
|---|---|
| Node | lxplus batch, RHEL 9.9, 8 cores (`b9p14p6243`), no GPU |
| LCG view | `/cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt` (the newest `*cuda*` view with `bin/nvcc`; LCG_104 to LCG_110a have one) |
| Compiler | gcc 13.1.0 (host compiler for nvcc as well) |
| CMake | 3.30.6 (RAT needs 3.24) |
| CUDA | 12.5.40, from the view |
| Boost | 1.91.0, from the view (CONFIG package; RAT needs 1.78 with filesystem, iostreams, thread, chrono) |
| Armadillo | 15.6.0 (the version rat-all pins), `https://sourceforge.net/projects/arma/files/armadillo-15.6.0.tar.xz/download`, CMake install into the prefix. RAT needs 15.2 or later as a CONFIG package: an older system or LCG Armadillo does not do |
| TCLAP | 1.2.5, headers only, `github.com/mirror/tclap` tag `v1.2.5` |
| jsoncpp | 1.9.6, `github.com/open-source-parsers/jsoncpp` (not in the view), shared |
| BLAS / LAPACK | the node's own: Armadillo found `/usr/lib64/libopenblaso.so` and `liblapack.so`, rat-common linked `/usr/lib64/libflexiblas.so`. See "Known weak points" |
| SuperLU | off (`RAT_COMMON_SUPERLU=OFF`); the MLFMM does not use it |

Steps (each one a line of `rat_build.sh`):

1. `source $VIEW/setup.sh` (with `PYTHONHOME` and `PYTHONPATH` unset first; the view's Python is not used).
2. Armadillo: `cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$P -DBUILD_SMOKE_TEST=OFF -DALLOW_FLEXIBLAS_LINUX=OFF`, build, install.
3. TCLAP headers copied to `$P/include`; jsoncpp built with `-DJSONCPP_WITH_TESTS=OFF -DBUILD_SHARED_LIBS=ON`.
4. The two RAT trees unpacked side by side as `src/rat-common` and `src/rat-mlfmm`, with **an empty directory
   `src/ports/armadillo`**: rat-mlfmm's CMakeLists refuses to configure unless rat-all's vcpkg overlay ports sit
   at `../ports`. They are not used here; the empty directory satisfies the guard.
5. **The CUDA architectures are patched**, in `rat-mlfmm/cmake/RatCompileOptions.cmake`: RAT hard-sets
   `RAT_CUDA_ARCHITECTURES_PORTABLE` to eight targets (`75-real` ... `120-virtual`, a full device compile each)
   and offers no cache variable to change it; `sed` replaces it by `75-real;80-real;89-real;90-real;90-virtual`
   (A100, L40S, H100, and PTX for newer). `RAT_NATIVE_ARCH=ON` would ask the GPU at configure time, which a
   CPU node does not have.
6. rat-common: `-DCMAKE_BUILD_TYPE=Release -DRAT_COMMON_BUILD_TESTING=OFF -DRAT_COMMON_BUILD_EXAMPLES=OFF
   -DRAT_COMMON_SUPERLU=OFF -DTCLAP_INCLUDE_DIR=$P/include -DCMAKE_PREFIX_PATH="$P;$CMAKE_PREFIX_PATH"`.
   Double precision on the host is RAT's default (`RAT_COMMON_DOUBLE_PRECISION=ON`). 34 s.
7. rat-mlfmm, twice, into `$P/fp32` and `$P/fp64`: `-DRAT_MLFMM_CUDA=ON -DRAT_MLFMM_CUDA_DOUBLE_PRECISION=OFF|ON
   -DRAT_MLFMM_BUILD_TESTING=OFF -DRAT_MLFMM_BUILD_EXAMPLES=OFF -DCMAKE_CUDA_COMPILER=$(command -v nvcc)
   -DCMAKE_CUDA_HOST_COMPILER=$(command -v g++)`. 167 s and 162 s. Fast math stays on (RAT's default since
   2026-06, `RAT_MLFMM_CUDA_FAST_MATH`): the fp32 build is RAT as shipped.
8. The benchmark's driver `rat_bench.cpp` built against each (`find_package(RatCommon)`,
   `find_package(RatMLFMM)`, link `Rat::MLFMM Rat::Common`), installed as `bin/rat_bench_fp32|fp64`.
9. `env_rat.sh` (sources the same view, sets `LD_LIBRARY_PATH` to the prefix) and `run_rat.sh fp32|fp64 ARGS`
   written into the prefix. A job runs RAT through `run_rat.sh` in a subprocess, so that the view never meets
   the job's own Python environment (the view's numpy 1.26 would shadow the pinned numpy 2).
10. Smoke test on the build node: 3000 random points in a ball, the MLFMM at 7 expansions on the CPU against
    RAT's own direct sum: 9.5e-5 in both builds (the host side is the same code in both).

## Known weak points

- **The lxplus GPU pool has Tesla T4 cards (compute capability 7.5)**, not only A100, L40S and H100. The builds of
  2026-11-29 up to `20261129_101712` were for 80/89/90 only, and a job that landed on a T4 (`fvt_sheets_1e4`, node
  with "GPU 0: Tesla T4") failed on the GPU with `no kernel image is available for execution on the device`; its
  CPU half ran. 75-real is in the list since. (A T4's fp64 rate is 1/32 of fp32: fp32 only there.)

- **The first archive worked only where it was built** (2026-11-29, `20261129_025703`). RAT installs its
  libraries into `lib64/rat`; the wrappers put `lib/rat` on `LD_LIBRARY_PATH`. The build node's smoke test passed
  regardless, because `rat_bench`, copied from its build tree, carried that tree's absolute RUNPATH
  (`/pool/condor/.../prefix/fp32/lib64/rat`). Unpacked in a job, every RAT call exited 127 with
  `libratmlfmm.so.3.003: cannot open shared object file`, and the first sixteen benchmark jobs have H-matrix
  halves only. Fixed in the second build: the wrappers name `lib64/rat`, and `rat_bench` is linked with
  `-DCMAKE_SKIP_BUILD_RPATH=ON`, so the smoke test goes through the same paths a job does. **A smoke test on the
  build node proves nothing about the archive unless the binary has no absolute RUNPATH.**

- **BLAS is the node's, not the view's.** CMake's FindBLAS found the system's FlexiBLAS and OpenBLAS in
  `/usr/lib64` before the view's OpenBLAS. It runs on the GPU nodes as long as they carry the same EL9 packages. To pin it, pass `-DBLA_VENDOR=OpenBLAS` and the view's path; the MLFMM
  itself makes no BLAS calls that matter for its speed.
- **Network on the build node** is used for three tarballs (sourceforge, GitHub). It was there (HTTP 200).
- **The snapshots are of 2026-10-08.** A newer RAT may change the CMake options; the CHANGELOG renames them
  (`ENABLE_CUDA` became `RAT_MLFMM_CUDA` at 3.x).
- The fp64 device build is meaningful only on cards with fp64 throughput (A100, H100); on an L40S or a consumer
  card it runs at 1/64 of fp32.

## The extension: RAT in process (`ext/rat`, D34 point 4, 2026-11-30)

`linalg.mlfmm` first talked to RAT through a pipe to `rat_bench`'s serve mode: per product n_img x M x 3 float64
in and M x 3 out, the image copies stacked in Python. The extension `ext/rat/rat_ext.cpp` (nanobind) holds RAT's
tree in the Python process instead; per product q (M x 3) goes in and M x 3 comes out, read and written in
place, and the n_img copies of the sources and their weighted currents are made in C++. Our code against RAT's
public API, as `rat_bench.cpp`: nothing of RAT is copied.

**It is not part of the wheel, and there is no Mac build.** It is compiled on lxplus, against an archive of
`rat_build.sh`, for the Python that runs the jobs, by `ext/rat/build.sh PREFIX` (about a minute for both
precisions). `with_rat.py ARCHIVE --ext EXT_DIR CMD` does all of it in the job that uses it:

1. unpacks the archive (as before; `REBCO_RAT` still points at `run_rat.sh`, so the pipe stays available);
2. unless the archive already carries `prefix/python/_rebco_rat_*.so`, runs `build.sh` with `PYTHON` = the job's
   interpreter. `build.sh` installs nanobind 2.9.2 into the job's environment with pip if it is missing (the
   `rat` extra of `pyproject.toml` names it), then for fp32 and fp64: sources `env_rat.sh` in a subshell (gcc 13,
   CMake 3.30 from the LCG view), unsets the view's PYTHONPATH, and configures `ext/rat/CMakeLists.txt` with
   `-DRAT_EXT_PREC=fpXX -DPython_EXECUTABLE=$PYTHON -Dnanobind_DIR=$(python -m nanobind --cmake_dir)
   -DCMAKE_PREFIX_PATH="$P/fpXX;$P;$CMAKE_PREFIX_PATH" -DTCLAP_INCLUDE_DIR=$P/include`. The modules
   `_rebco_rat_fp32` and `_rebco_rat_fp64` go to `prefix/python/`;
3. runs `ext/rat/ldpath.sh PREFIX`: the libraries the modules resolve under the view's LD_LIBRARY_PATH (gcc 13's
   libstdc++, Boost, Armadillo, jsoncpp, rat-common, CUDA's runtime), as symbolic links in `prefix/python/libs`;
4. puts that one directory on LD_LIBRARY_PATH and `prefix/python` on PYTHONPATH, and only then starts CMD (the
   loader reads LD_LIBRARY_PATH when a process starts, not later).

**Why not source the view as `run_rat.sh` does.** The extension lives in the job's Python, and the view's whole
environment would shadow it (its PYTHONPATH, its numpy 1.26). Only the libraries the extension needs go on the
path. The view's libstdc++ (gcc 13) then serves the whole process, which it can: it is newer than the system's.

**Two precisions, one at a time.** RAT's fp32 and fp64 device builds both install `libratmlfmm.so.3.003`, and the
loader keeps the first library of a soname it has loaded. Each module therefore carries `DT_RPATH`
`$ORIGIN/../fpXX/lib64/rat` (relative: the lesson of the first archive; RPATH, not RUNPATH, so that
LD_LIBRARY_PATH cannot hand it the other precision's), and `linalg.mlfmm.extension(prec)` refuses the second
precision in a process that has loaded the first; that operator then uses the pipe.

**What it changes, and what not.** The same RAT, the same tree, the same arithmetic per source (w_m q_j becomes a
direction and a current exactly as `rat_bench` does it): the two backends agree to the device's rounding. RAT
still builds its tree over n_img x M sources; images as operators inside RAT do not exist.

**Licence.** `rat_build.sh` copies RAT's MIT notices into `prefix/share/licenses` from the next archive on, and
`build.sh` puts them beside the modules. The archive of 2026-11-29 has none.
