#!/bin/bash
# One pass of the job runner, for a scheduled job on lxplus. It lives in the box (<box>/setup/runner.sh, put
# there by `python -m rebco_ai.cluster install`) and needs nothing else installed:
#
#   acrontab line:   */5 * * * * lxplus.cern.ch bash /eos/.../rebco_ai_jobs/setup/runner.sh >> $HOME/rebco_ai_jobs.log 2>&1
#
# What a pass does:
#   1. the environment: a venv with the versions pinned in setup/requirements.txt, in ENV_ROOT/<hash of that
#      file>. If it is not there it is built (minutes, once per change of the file), and <box>/env.sh, which
#      every job sources, is pointed at it. Change the pinned versions and the next pass builds the new one;
#      jobs that are running keep theirs.
#   2. `python -m rebco_ai.cluster run` with the code in setup/code: claims the jobs that are READY, submits
#      them, closes those that have ended.
# Settings: setup/config.sh (ENV_ROOT, WORK, PYTHON, EXECUTOR, ENV_ACTIVATE, KEEP_DAYS), written once with its defaults
# explained and never overwritten.
set -u
SETUP=$(cd "$(dirname "$0")" && pwd)
BOX=$(dirname "$SETUP")
ENV_ROOT="$(dirname "$BOX")/$(basename "$BOX")_env"   # beside the box, NOT in it: a venv is thousands of files, and the box is synced
WORK="$HOME/rebco_ai_jobs_work"                       # submit files and the batch system's logs (AFS at CERN)
PYTHON=""                                             # the interpreter the venv is made from; empty: the first found below
EXECUTOR=condor
ENV_ACTIVATE=""                                       # an existing environment's activate script: nothing is built then
KEEP_DAYS=30                                          # finished jobs lose their directory in claimed/ after this many days (0: never); results stay
[ -f "$SETUP/config.sh" ] && source "$SETUP/config.sh"
# What a pass says goes to the caller (the acron job's log) AND into <box>/runner.log, so that the laptop sees a
# failure without a login; a pass with nothing to do says nothing. setup/LAST_PASS is rewritten every half hour:
# while it is fresh, the scheduled job is alive.
pass() {
    mkdir -p "$WORK" || { echo "[runner] cannot create $WORK"; exit 1; }

    # one pass at a time (acron starts on whichever login node it likes): a directory is made by one caller only
    LOCK="$WORK/runner.lock.d"
    if ! mkdir "$LOCK" 2>/dev/null; then
        if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +90 2>/dev/null)" ]; then
            echo "[runner] $(date) removing a lock older than 90 minutes"; rmdir "$LOCK" 2>/dev/null; mkdir "$LOCK" 2>/dev/null || exit 0
        else
            exit 0
        fi
    fi
    trap 'rmdir "$LOCK" 2>/dev/null' EXIT

    if [ -z "$ENV_ACTIVATE" ]; then
        want=$( (command -v sha256sum >/dev/null && sha256sum "$SETUP/requirements.txt" || shasum -a 256 "$SETUP/requirements.txt") | cut -c1-16)
        ENV="$ENV_ROOT/$want"
        if [ ! -f "$ENV/OK" ]; then
            if [ -z "$PYTHON" ]; then   # 3.11 or later, under a path that every worker node has: CVMFS first
                for c in /cvmfs/sft.cern.ch/lcg/releases/Python/3.1[1-9]*/x86_64-el9-gcc1*-opt/bin/python3 "$(command -v python3.13)" "$(command -v python3.12)" "$(command -v python3.11)"; do
                    [ -x "$c" ] && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null && { PYTHON=$c; break; }
                done
            fi
            [ -n "$PYTHON" ] || { echo "[runner] $(date) no Python 3.11 or later found: set PYTHON in $SETUP/config.sh"; exit 1; }
            echo "[runner] $(date) building the environment $ENV from $PYTHON"
            rm -rf "$ENV" && mkdir -p "$ENV_ROOT" && "$PYTHON" -m venv "$ENV" \
                && "$ENV/bin/python" -m pip install --quiet --upgrade pip \
                && "$ENV/bin/python" -m pip install --quiet -r "$SETUP/requirements.txt" \
                && "$ENV/bin/python" -c 'import numba, numpy, scipy, sys; print("[runner] python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "numba", numba.__version__)' \
                && cp "$SETUP/requirements.txt" "$ENV/requirements.txt" && touch "$ENV/OK" \
                || { echo "[runner] $(date) the environment could not be built; jobs stay in the queue"; exit 1; }
        fi
        ENV_ACTIVATE="$ENV/bin/activate"
    fi
    # what every job sources (cluster/worker.sh): rewritten only when it changes, through a temporary name
    new="# written by setup/runner.sh; sourced by every job
    unset PYTHONHOME
    source \"$ENV_ACTIVATE\"
    export NUMBA_CACHE_DIR=\${_CONDOR_SCRATCH_DIR:-\${TMPDIR:-/tmp}}/numba_cache"
    if [ "$(cat "$BOX/env.sh" 2>/dev/null)" != "$new" ]; then
        printf '%s\n' "$new" > "$BOX/env.sh.inflight" && mv -f "$BOX/env.sh.inflight" "$BOX/env.sh"
        echo "[runner] $(date) jobs now use $ENV_ACTIVATE"
    fi
    source "$ENV_ACTIVATE"
    PYTHONPATH="$SETUP/code" python -m rebco_ai.cluster run --box "$BOX" --work "$WORK" --executor "$EXECUTOR" --keep-days "$KEEP_DAYS"
}
out=$(pass 2>&1)
rc=$?
if [ -n "$out" ]; then
    printf '%s\n' "$out"
    printf '%s\n' "$out" >> "$BOX/runner.log"
    if [ "$(wc -l < "$BOX/runner.log")" -gt 1000 ]; then tail -n 500 "$BOX/runner.log" > "$BOX/runner.log.inflight" && mv -f "$BOX/runner.log.inflight" "$BOX/runner.log"; fi
fi
if [ ! -f "$SETUP/LAST_PASS" ] || [ -n "$(find "$SETUP/LAST_PASS" -mmin +30 2>/dev/null)" ]; then
    echo "$(date '+%Y-%m-%dT%H:%M:%S') $(hostname) $USER exit $rc" > "$SETUP/LAST_PASS.inflight" && mv -f "$SETUP/LAST_PASS.inflight" "$SETUP/LAST_PASS"
fi
exit $rc
