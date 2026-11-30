#!/bin/bash
# Build the in-process binding of Project-Rat's MLFMM (rat_ext.cpp) into an unpacked RAT archive, both device
# precisions, for the Python that runs the jobs (docs/dev/RAT_BUILD.md, "The extension"):
#
#   PYTHON=/path/to/the/jobs/python bash ext/rat/build.sh PREFIX      (PREFIX: the archive's prefix/ directory)
#
# Output: PREFIX/python/_rebco_rat_fp32*.so and _rebco_rat_fp64*.so, which find RAT's library of their precision
# at $ORIGIN/../fpXX/lib64/rat. The compiler and CMake are the LCG view's that RAT was built with (env_rat.sh); the
# Python headers and nanobind are the job's own (nanobind is installed into it with pip if it is missing). About a
# minute. Linux with the archive only: there is no Mac build.
set -e -o pipefail
P=$(cd "$1" && pwd)
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PYTHON:-$(command -v python3)}
NB_VERSION=2.9.2
"$PY" -c "import nanobind" 2> /dev/null || "$PY" -m pip install -q "nanobind==$NB_VERSION"
NB=$("$PY" -m nanobind --cmake_dir)
W=$(mktemp -d "${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}/ratext.XXXXXX")
mkdir -p "$P/python"
OLD=$(sed -n 's|^set(ARMADILLO_INCLUDE_DIRS "\(.*\)/include")$|\1|p' "$P/share/Armadillo/CMake/ArmadilloConfig.cmake")
if [ -n "$OLD" ] && [ "$OLD" != "$P" ]; then
    echo "[rat_ext] Armadillo's CMake config names the build node's prefix $OLD: rewritten to $P"
    sed -i "s|$OLD|$P|g" "$P"/share/Armadillo/CMake/*.cmake "$P"/lib64/pkgconfig/*.pc
fi
echo "[rat_ext] python $("$PY" -c 'import sys; print(sys.version.split()[0])'), nanobind $("$PY" -c 'import nanobind; print(nanobind.__version__)'), prefix $P"
for prec in ${RAT_EXT_PRECS:-fp32 fp64}; do
    t0=$(date +%s)
    (
        set +e
        source "$P/env_rat.sh" > /dev/null 2>&1
        set -e
        unset PYTHONHOME PYTHONPATH
        cmake -S "$SRC" -B "$W/$prec" -DCMAKE_BUILD_TYPE=Release -DRAT_EXT_PREC="$prec" -DPython_EXECUTABLE="$PY" -Dnanobind_DIR="$NB" \
            -DCMAKE_PREFIX_PATH="$P/$prec;$P;$CMAKE_PREFIX_PATH" -DTCLAP_INCLUDE_DIR="$P/include" > "$W/$prec-cmake.log" 2>&1 \
            || { tail -60 "$W/$prec-cmake.log"; exit 5; }
        cmake --build "$W/$prec" -j "${OMP_NUM_THREADS:-4}" > "$W/$prec-build.log" 2>&1 \
            || { grep -m20 -B2 -A12 "error" "$W/$prec-build.log"; exit 6; }
        echo "[rat_ext] $prec: gcc $(gcc -dumpfullversion), $(cmake --version | head -1), $(( $(date +%s) - t0 )) s"
    )
    cp "$W/$prec"/_rebco_rat_"$prec"*.so "$P/python/"
    readelf -d "$P/python"/_rebco_rat_"$prec"*.so | grep -i "rpath\|runpath" || true
done
if [ -d "$P/share/licenses" ]; then cp -R "$P/share/licenses" "$P/python/licenses"; fi
rm -rf "$W"
