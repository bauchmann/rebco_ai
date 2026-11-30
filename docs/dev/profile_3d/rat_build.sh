#!/bin/bash
# Build Project-Rat's rat-common and rat-mlfmm with CUDA on an lxplus batch node, and the benchmark driver
# rat_bench.cpp against them; pack the result for later jobs. The recipe is in ../RAT_BUILD.md.
#
#   bash rat_build.sh                (in the job's payload directory, beside rat-common-master.tar.gz,
#                                     rat-mlfmm-master.tar.gz and rat_bench.cpp)
#
# CUDA code is compiled without a GPU (nvcc needs only the toolkit), so this runs on an ordinary batch node;
# the GPU jobs unpack the archive. Two builds of rat-mlfmm: fp32 on the device (RAT's default, with fast math)
# and fp64 on the device (RAT_MLFMM_CUDA_DOUBLE_PRECISION). The host side is double in both.
# As a cluster job:
#   python -m rebco_ai.cluster submit --box BOX --name rat_build --cpus 8 --memory 16 --hours 3
#     --file rat_build.sh --file rat_bench.cpp --file rat-common-master.tar.gz --file rat-mlfmm-master.tar.gz
#     -- bash rat_build.sh
# Output: $REBCO_OUT/rat_build.tgz (prefix with lib/, include/, bin/rat_bench_fp32|fp64, env_rat.sh, RAT's MIT
# notices in share/licenses) and $REBCO_OUT/recipe.txt. The in-process extension (ext/rat) is built against the
# unpacked archive by ext/rat/build.sh, in the job that uses it (with_rat.py --ext): it needs the job's Python.
set -e -o pipefail
HERE=$PWD
OUT=${REBCO_OUT:-$HERE/out}
mkdir -p "$OUT"
NP=${OMP_NUM_THREADS:-$(nproc)}
W=$(mktemp -d "${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}/ratbuild.XXXXXX")
P=$W/prefix
mkdir -p "$P" "$W/src" "$W/dl"
REC=$OUT/recipe.txt
say() { echo "[rat_build $(date +%H:%M:%S)] $*" | tee -a "$REC"; }

say "host $(hostname), $(cat /etc/redhat-release 2>/dev/null), $(nproc) cores seen, $NP used"
nvidia-smi -L 2>/dev/null | tee -a "$REC" || say "no GPU on this node (not needed to build)"

say "LCG views with CUDA on CVMFS:"
ls -d /cvmfs/sft.cern.ch/lcg/views/LCG_*cuda*/x86_64-el9-gcc*-opt 2>/dev/null | sort -V | tail -12 | tee -a "$REC" || true
VIEW=${RAT_VIEW:-}
if [ -z "$VIEW" ]; then
    for v in $(ls -d /cvmfs/sft.cern.ch/lcg/views/LCG_*cuda*/x86_64-el9-gcc*-opt 2>/dev/null | sort -V -r); do
        if [ -x "$v/bin/nvcc" ] && [ -f "$v/setup.sh" ]; then VIEW=$v; break; fi
    done
fi
CUDA_EXTRA=""
if [ -z "$VIEW" ]; then
    say "no LCG view carries nvcc: a plain view and a CUDA release beside it"
    VIEW=$(ls -d /cvmfs/sft.cern.ch/lcg/views/LCG_10[0-9]/x86_64-el9-gcc1[1-3]-opt 2>/dev/null | sort -V | tail -1)
    CUDA_EXTRA=$(ls -d /cvmfs/sft.cern.ch/lcg/releases/cuda/12*/x86_64-el9-gcc*-opt 2>/dev/null | sort -V | tail -1)
    [ -n "$CUDA_EXTRA" ] || CUDA_EXTRA=$(ls -d /usr/local/cuda 2>/dev/null)
fi
[ -n "$VIEW" ] || { say "no usable LCG view found"; exit 3; }
say "view $VIEW ${CUDA_EXTRA:+, CUDA from $CUDA_EXTRA}"
unset PYTHONHOME PYTHONPATH
set +e
source "$VIEW/setup.sh"
set -e
if [ -n "$CUDA_EXTRA" ]; then export PATH="$CUDA_EXTRA/bin:$PATH" LD_LIBRARY_PATH="$CUDA_EXTRA/lib64:$LD_LIBRARY_PATH" CUDAToolkit_ROOT="$CUDA_EXTRA"; fi
command -v nvcc > /dev/null || { say "no nvcc"; exit 3; }
say "gcc $(gcc -dumpfullversion), $(cmake --version | head -1), $(nvcc --version | tail -2 | head -1)"
say "Boost: $(ls -d "$VIEW"/lib/cmake/Boost-* 2>/dev/null | head -1)"
say "jsoncpp: $(ls "$VIEW"/lib/libjsoncpp.so* 2>/dev/null | head -1)"
say "BLAS/LAPACK: $(ls "$VIEW"/lib/libopenblas*.so* "$VIEW"/lib/liblapack.so* "$VIEW"/lib/libblas.so* 2>/dev/null | tr '\n' ' ')"
say "network: $(curl -s -o /dev/null -w '%{http_code}' -I https://github.com || echo none)"

ARMA=15.6.0
cd "$W/dl"
say "Armadillo $ARMA from sourceforge"
curl -sSfL -o arma.tar.xz "https://sourceforge.net/projects/arma/files/armadillo-$ARMA.tar.xz/download"
tar xJf arma.tar.xz
cmake -S armadillo-$ARMA -B arma-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P" -DBUILD_SMOKE_TEST=OFF \
    -DALLOW_FLEXIBLAS_LINUX=OFF > arma-cmake.log 2>&1 || { tail -40 arma-cmake.log; exit 4; }
grep -i "blas\|lapack" arma-cmake.log | head -8 | tee -a "$REC"
cmake --build arma-build -j "$NP" > arma-build.log 2>&1 && cmake --install arma-build > /dev/null || { tail -40 arma-build.log; exit 4; }

say "TCLAP 1.2.5 (headers) from github"
curl -sSfL -o tclap.tgz https://github.com/mirror/tclap/archive/refs/tags/v1.2.5.tar.gz
tar xzf tclap.tgz && mkdir -p "$P/include" && cp -R tclap-1.2.5/include/tclap "$P/include/"

if ! ls "$VIEW"/lib/libjsoncpp.so* > /dev/null 2>&1; then
    say "jsoncpp 1.9.6 from github (not in the view)"
    curl -sSfL -o jsoncpp.tgz https://github.com/open-source-parsers/jsoncpp/archive/refs/tags/1.9.6.tar.gz
    tar xzf jsoncpp.tgz
    cmake -S jsoncpp-1.9.6 -B jsoncpp-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P" -DJSONCPP_WITH_TESTS=OFF \
        -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=OFF -DBUILD_OBJECT_LIBS=OFF > jsoncpp.log 2>&1
    cmake --build jsoncpp-build -j "$NP" >> jsoncpp.log 2>&1 && cmake --install jsoncpp-build > /dev/null
fi

say "RAT sources from the payload (snapshots of gitlab.com/Project-Rat, master)"
cd "$W/src"
mkdir -p ports/armadillo
for r in rat-common rat-mlfmm; do
    tar xzf "$HERE/$r-master.tar.gz"
    d=$(ls -d $r-master* | head -1); [ -d "$d/$r-master" ] && d=$d/$r-master
    mv "$d" "$r" 2>/dev/null || true
    say "$r $(grep -m1 -o 'VERSION [0-9.]*' $r/CMakeLists.txt)"
    mkdir -p "$P/share/licenses/$r" && cp "$r/LICENSE" "$P/share/licenses/$r/LICENSE"
done
sed -i 's/"75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual"/"75-real;80-real;89-real;90-real;90-virtual"/' rat-mlfmm/cmake/RatCompileOptions.cmake
grep -A1 "RAT_CUDA_ARCHITECTURES_PORTABLE$" rat-mlfmm/cmake/RatCompileOptions.cmake | tail -1 | tee -a "$REC"

CPP="$P;$CMAKE_PREFIX_PATH"
say "rat-common"
cmake -S rat-common -B b-common -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P" -DCMAKE_PREFIX_PATH="$CPP" \
    -DRAT_COMMON_BUILD_TESTING=OFF -DRAT_COMMON_BUILD_EXAMPLES=OFF -DRAT_COMMON_SUPERLU=OFF \
    -DTCLAP_INCLUDE_DIR="$P/include" > common-cmake.log 2>&1 || { tail -60 common-cmake.log; exit 5; }
grep -i "blas\|armadillo\|boost\|json\|tclap\|precision" common-cmake.log | head -12 | tee -a "$REC"
cmake --build b-common -j "$NP" > common-build.log 2>&1 || { grep -m20 -B2 -A8 "error" common-build.log; exit 5; }
cmake --install b-common > /dev/null

for prec in fp32 fp64; do
    dbl=OFF; [ $prec = fp64 ] && dbl=ON
    say "rat-mlfmm, CUDA, device $prec"
    cmake -S rat-mlfmm -B b-mlfmm-$prec -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P/$prec" -DCMAKE_PREFIX_PATH="$CPP" \
        -DRAT_MLFMM_CUDA=ON -DRAT_MLFMM_CUDA_DOUBLE_PRECISION=$dbl -DRAT_MLFMM_BUILD_TESTING=OFF -DRAT_MLFMM_BUILD_EXAMPLES=OFF \
        -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++)" > mlfmm-$prec-cmake.log 2>&1 \
        || { tail -60 mlfmm-$prec-cmake.log; exit 6; }
    grep -i "cuda\|precision" mlfmm-$prec-cmake.log | head -8 | tee -a "$REC"
    t0=$(date +%s)
    cmake --build b-mlfmm-$prec -j "$NP" > mlfmm-$prec-build.log 2>&1 || { grep -m20 -B2 -A8 "error" mlfmm-$prec-build.log; exit 6; }
    cmake --install b-mlfmm-$prec > /dev/null
    say "built in $(( $(date +%s) - t0 )) s"

    mkdir -p "$W/bench-$prec"
    cp "$HERE/rat_bench.cpp" "$W/bench-$prec/"
    cat > "$W/bench-$prec/CMakeLists.txt" << 'EOF'
cmake_minimum_required(VERSION 3.24)
project(rat_bench LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 14)
find_package(RatCommon REQUIRED)
find_package(RatMLFMM REQUIRED)
add_executable(rat_bench rat_bench.cpp)
target_link_libraries(rat_bench Rat::MLFMM Rat::Common)
EOF
    cmake -S "$W/bench-$prec" -B "$W/bench-$prec/b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_BUILD_RPATH=ON -DCMAKE_PREFIX_PATH="$P/$prec;$CPP" > bench-$prec.log 2>&1 \
        || { tail -40 bench-$prec.log; exit 7; }
    cmake --build "$W/bench-$prec/b" >> bench-$prec.log 2>&1 || { grep -m20 -B2 -A8 "error" bench-$prec.log; exit 7; }
    mkdir -p "$P/bin" && cp "$W/bench-$prec/b/rat_bench" "$P/bin/rat_bench_$prec"
done

cat > "$P/env_rat.sh" << EOF
# sourced (in a subshell) before rat_bench runs: the LCG view the build used, and this prefix
RAT_PREFIX=\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)
unset PYTHONHOME PYTHONPATH
source $VIEW/setup.sh > /dev/null 2>&1
${CUDA_EXTRA:+export LD_LIBRARY_PATH="$CUDA_EXTRA/lib64:\$LD_LIBRARY_PATH"}
export LD_LIBRARY_PATH="\$RAT_PREFIX/lib:\$RAT_PREFIX/lib64:\$RAT_PREFIX/lib64/rat:\$LD_LIBRARY_PATH"
EOF
cat > "$P/run_rat.sh" << 'EOF'
#!/bin/bash
# run_rat.sh fp32|fp64 ARGS...: rat_bench with the right libraries
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
prec=$1; shift
source "$H/env_rat.sh"
export LD_LIBRARY_PATH="$H/$prec/lib64/rat:$H/$prec/lib/rat:$LD_LIBRARY_PATH"
exec "$H/bin/rat_bench_$prec" "$@"
EOF
chmod +x "$P/run_rat.sh"

say "smoke test on the CPU: 3000 points, MLFMM against RAT's own direct sum"
cd "$W"
python3 - << 'EOF'
import struct, random
random.seed(1)
n = 3000
pts = []
while len(pts) < n:
    p = [random.uniform(-0.1, 0.1) for _ in range(3)]
    if sum(c * c for c in p) < 0.01:
        pts.append(p)
q = [[random.gauss(0, 1) for _ in range(3)] for _ in range(n)]
with open("smoke.bin", "wb") as f:
    f.write(struct.pack("q", n))
    for p in pts: f.write(struct.pack("3d", *p))
    for p in q: f.write(struct.pack("3d", *p))
EOF
for prec in fp32 fp64; do
    "$P/run_rat.sh" $prec smoke.bin smoke_direct_$prec.bin direct | tee -a "$REC"
    RAT_NUM_THREADS=$NP "$P/run_rat.sh" $prec smoke.bin smoke_cpu_$prec.bin cpu 7 64 3 | tee -a "$REC"
done
python3 - << 'EOF' | tee -a "$REC"
import struct
def rd(f):
    b = open(f, "rb").read(); return struct.unpack("%dd" % (len(b) // 8), b)
for prec in ("fp32", "fp64"):
    d, c = rd("smoke_direct_%s.bin" % prec), rd("smoke_cpu_%s.bin" % prec)
    print(prec, "MLFMM (cpu, num_exp 7) against direct: max |diff| / max |direct| = %.2e" % (max(abs(a - b) for a, b in zip(d, c)) / max(abs(a) for a in d)))
EOF

say "packing"
tar czf "$OUT/rat_build.tgz" -C "$W" prefix
say "archive $(du -h "$OUT/rat_build.tgz" | cut -f1); done"
rm -rf "$W"
