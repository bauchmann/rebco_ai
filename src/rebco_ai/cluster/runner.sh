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

    ensure_env() {   # ensure_env NAME REQUIREMENTS...: prints the activate script of the environment built from them
        local name=$1; shift
        if [ -n "$ENV_ACTIVATE" ]; then echo "$ENV_ACTIVATE"; return 0; fi
        local want ENV
        want=$(cat "$@" | (command -v sha256sum >/dev/null && sha256sum || shasum -a 256) | cut -c1-16)
        ENV="$ENV_ROOT/$want"
        if [ ! -f "$ENV/OK" ]; then
            if [ -z "$PYTHON" ]; then   # 3.11 or later, under a path that every worker node has: CVMFS first
                for c in /cvmfs/sft.cern.ch/lcg/releases/Python/3.1[1-9]*/x86_64-el9-gcc1*-opt/bin/python3 "$(command -v python3.13)" "$(command -v python3.12)" "$(command -v python3.11)"; do
                    [ -x "$c" ] && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null && { PYTHON=$c; break; }
                done
            fi
            [ -n "$PYTHON" ] || { echo "[runner] $(date) no Python 3.11 or later found: set PYTHON in $SETUP/config.sh" >&2; return 1; }
            echo "[runner] $(date) building the $name environment $ENV from $PYTHON" >&2
            echo "[runner] $(date) $(hostname): building the $name environment (some minutes) ..." >> "$BOX/runner.log"   # at once: the pass's own messages come at its end
            rm -rf "$ENV" && mkdir -p "$ENV_ROOT" && "$PYTHON" -m venv "$ENV" \
                && "$ENV/bin/python" -m pip install --quiet --upgrade pip >&2 \
                && "$ENV/bin/python" -m pip install --quiet -r "${@: -1}" >&2 \
                && "$ENV/bin/python" -c 'import numba, numpy, scipy, sys; print("[runner] python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "numba", numba.__version__)' >&2 \
                && { "$ENV/bin/python" -m pip list 2>/dev/null | grep -i "^cupy" | sed 's/^/[runner] /' >&2; cat "$@" > "$ENV/requirements.txt"; touch "$ENV/OK"; } \
                || { echo "[runner] $(date) the $name environment could not be built" >&2; return 1; }
        fi
        echo "$ENV/bin/activate"
    }
    point() {   # point FILE ACTIVATE: what a job sources (cluster/worker.sh); rewritten only when it changes
        local new="# written by setup/runner.sh; sourced by the jobs
unset PYTHONHOME
source \"$2\"
export NUMBA_CACHE_DIR=\${_CONDOR_SCRATCH_DIR:-\${TMPDIR:-/tmp}}/numba_cache"
        if [ "$(cat "$1" 2>/dev/null)" != "$new" ]; then
            printf '%s\n' "$new" > "$1.inflight" && mv -f "$1.inflight" "$1"
            echo "[runner] $(date) $(basename "$1") now points at $2"
        fi
    }
    ACT=$(ensure_env "jobs'" "$SETUP/requirements.txt") || { echo "[runner] jobs stay in the queue"; exit 1; }
    point "$BOX/env.sh" "$ACT"
    # jobs that ask for a GPU get an environment with cupy as well, built when the first of them is waiting
    if grep -lqs '"gpus": [1-9]' "$BOX"/queue/*/job.json; then
        if GACT=$(ensure_env "GPU jobs'" "$SETUP/requirements.txt" "$SETUP/requirements-gpu.txt"); then
            point "$BOX/env-gpu.sh" "$GACT"
        else
            echo "[runner] jobs that ask for a GPU would run without cupy: they stay in the queue until this is repaired"
            mkdir -p "$BOX/held" && for j in $(grep -ls '"gpus": [1-9]' "$BOX"/queue/*/job.json); do mv "$(dirname "$j")" "$BOX/held/" 2>/dev/null; done
        fi
    fi
    ENV_ACTIVATE=$ACT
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
    echo "$(date '+%Y-%m-%dT%H:%M:%S') $(hostname) ${USER:-$(id -un)} exit $rc" > "$SETUP/LAST_PASS.inflight" && mv -f "$SETUP/LAST_PASS.inflight" "$SETUP/LAST_PASS"
fi
exit $rc
