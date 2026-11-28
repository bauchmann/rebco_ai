#!/bin/bash
# Build the Python environment of the cluster jobs (docs/dev/CLUSTER.md) and the box's env.sh that activates it.
#
#   ci/build_cluster_env.sh BOX [PYTHON]
#
# BOX: the job box on EOS (e.g. /eos/user/r/rebcoai/rebco_ai_jobs). The environment goes to BOX/env/<stamp> and
# BOX/env.sh is rewritten to activate it, so jobs that are already running keep the one they started with.
# PYTHON: the interpreter the venv is made from, 3.11 or later. It must exist under the same path on every worker
# node, which is why the default is one from CVMFS and not the login node's own.
# Run it on lxplus as the account that owns the box. NOT RUN YET: written without access to lxplus (2026-11-28).
set -euo pipefail
BOX=${1:?usage: build_cluster_env.sh BOX [PYTHON]}
PY=${2:-/cvmfs/sft.cern.ch/lcg/releases/Python/3.11.9-2924c/x86_64-el9-gcc13-opt/bin/python3}
HERE=$(cd "$(dirname "$0")" && pwd)
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), sys.version' || { echo "PYTHON must be 3.11 or later: $PY"; exit 1; }
ENV="$BOX/env/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BOX/env"
"$PY" -m venv "$ENV"
"$ENV/bin/python" -m pip install --quiet --upgrade pip
"$ENV/bin/python" -m pip install --quiet -r "$HERE/cluster-requirements.txt"
"$ENV/bin/python" - <<'PYEOF'
import numba, numpy, scipy, sys
print("python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "numba", numba.__version__)
PYEOF
cp "$HERE/cluster-requirements.txt" "$ENV/requirements.txt"
cat > "$BOX/env.sh.inflight" <<ENVEOF
# written by ci/build_cluster_env.sh on $(date +%Y-%m-%dT%H:%M:%S); sourced by every job (cluster/worker.sh)
unset PYTHONHOME
source "$ENV/bin/activate"
export NUMBA_CACHE_DIR=\${_CONDOR_SCRATCH_DIR:-\${TMPDIR:-/tmp}}/numba_cache
ENVEOF
mv -f "$BOX/env.sh.inflight" "$BOX/env.sh"
echo "environment $ENV is active for new jobs (older ones under $BOX/env/ may be removed once no job uses them)"
