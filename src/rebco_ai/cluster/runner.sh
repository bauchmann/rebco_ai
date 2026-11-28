#!/bin/bash
# One pass of the job runner, for a scheduled job on lxplus. It lives in the box (<box>/setup/runner.sh, put
# there by `python -m rebco_ai.cluster install`) and needs nothing else installed:
#
#   acrontab line:   */5 * * * * lxplus.cern.ch bash /eos/.../rebco_ai_jobs/setup/runner.sh >> $HOME/rebco_ai_jobs.log 2>&1
#
# What a pass does:
#   1. the environment: a venv with the versions pinned in setup/requirements.txt, kept as ONE archive in the box,
#      <box>/env/jobs-<hash of that file>.tgz. If it is not there it is built in local scratch (minutes, once per
#      change of the file) and packed, and <box>/env.sh, which every job sources, is pointed at it: a job unpacks
#      the archive into its own scratch. Change the pinned versions and the next pass builds the new archive.
#      Why an archive: a venv is thousands of files, and the box (and the owner's EOS home) is synced to a
#      laptop; and a worker that imports numpy, scipy and numba file by file over EOS is slow. A venv made from
#      a Python on CVMFS can be moved: its bin/python is a link to that Python, which every worker has.
#   2. `python -m rebco_ai.cluster run` with the code in setup/code (it needs the standard library only): claims
#      the jobs that are READY, submits them, closes those that have ended.
# Settings: setup/config.sh (WORK, PYTHON, EXECUTOR, ENV_ACTIVATE, KEEP_DAYS), written once with its defaults
# explained and never overwritten.
set -u
SETUP=$(cd "$(dirname "$0")" && pwd)
BOX=$(dirname "$SETUP")
WORK="$HOME/rebco_ai_jobs_work"                       # submit files and the batch system's logs (AFS at CERN)
PYTHON=""                                             # the interpreter the venv is made from; empty: the newest found below
EXECUTOR=condor
ENV_ACTIVATE=""                                       # an existing environment's activate script: nothing is built then
KEEP_DAYS=30                                          # finished jobs lose their directory in claimed/ after this many days (0: never); results stay
[ -f "$SETUP/config.sh" ] && source "$SETUP/config.sh"
# What a pass says goes to the caller (the acron job's log) AND into <box>/runner.log, so that the laptop sees a
# failure without a login; a pass with nothing to do says nothing. setup/LAST_PASS is rewritten every half hour:
# while it is fresh, the scheduled job is alive.
# mkdir -p for a path in the box. The box is a folder SHARED with the account that runs this: that account may not
# even look at the folder above it (/eos/user/r/rebcoai), and "mkdir -p" walks down from the top and stops there
# ("cannot create directory '/eos/user/r/rebcoai': Permission denied", the second run on lxplus). This one walks up
# from the path and stops at the first directory that exists.
mkdirs() { [ -d "$1" ] || { mkdirs "$(dirname "$1")" && mkdir "$1"; }; }
# Started by hand (on a terminal) a pass is never silent: it says what it saw, also when there was nothing to do.
# These lines go to the terminal only, not into the logs (a scheduled pass every five minutes would fill them).
TTY=0; [ -t 2 ] && TTY=1
note() { [ "$TTY" = 1 ] && echo "[runner] $*" >&3; return 0; }
pass() {
    mkdir -p "$WORK" || { echo "[runner] cannot create $WORK"; exit 1; }

    # one pass at a time (acron starts on whichever login node it likes): a directory is made by one caller only
    LOCK="$WORK/runner.lock.d"
    if ! mkdir "$LOCK" 2>/dev/null; then
        if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +90 2>/dev/null)" ]; then
            echo "[runner] $(date) removing a lock older than 90 minutes"; rmdir "$LOCK" 2>/dev/null; mkdir "$LOCK" 2>/dev/null || exit 0
        else
            note "another pass holds the lock ($(ls -ld "$LOCK" 2>&1)): nothing done. If no pass is running, remove it: rmdir $LOCK"
            exit 0
        fi
    fi
    trap 'rmdir "$LOCK" 2>/dev/null' EXIT

    # Pythons, newest first, under a path that every worker node has (CVMFS), then what the login node has. The
    # pinned versions say which they need ("# python>=3.12" in setup/requirements.txt): the first run took
    # 3.11.9, the first in the alphabet, and the pinned numpy has no build for it.
    pythons() {
        if [ -n "$PYTHON" ]; then echo "$PYTHON"; return; fi
        ls -d /cvmfs/sft.cern.ch/lcg/releases/Python/3.*/x86_64-el9-gcc1*-opt/bin/python3 2>/dev/null | sort -V -r
        for v in 3.15 3.14 3.13 3.12 3.11; do command -v "python$v" 2>/dev/null; done
    }
    at_least() {   # at_least PYTHON MAJOR.MINOR
        [ -x "$1" ] && "$1" -c "import sys; sys.exit(sys.version_info[:2] < tuple(int(v) for v in '$2'.split('.')))" 2>/dev/null
    }
    ensure_env() {   # ensure_env SLUG NAME REQUIREMENTS...: prints the archive of the environment built from them
        local slug=$1 name=$2; shift 2
        local want ARCH need tmp c ok=""
        want=$(cat "$@" | (command -v sha256sum >/dev/null && sha256sum || shasum -a 256) | cut -c1-16)
        ARCH="$BOX/env/$slug-$want.tgz"
        if [ ! -f "$ARCH" ]; then
            need=$(cat "$@" | sed -n 's/^# *python>=\([0-9.]*\).*/\1/p' | head -1); need=${need:-3.11}
            tmp=$(mktemp -d "${TMPDIR:-/tmp}/rebco_env_build.XXXXXX") || { echo "[runner] no scratch directory for the build" >&2; return 1; }
            echo "[runner] $(date) $(hostname): building the $name environment (some minutes) ..." >> "$BOX/runner.log"   # at once: the pass's own messages come at its end
            for c in $(pythons); do
                at_least "$c" "$need" || continue
                echo "[runner] $(date) building the $name environment in $tmp from $c" >&2
                rm -rf "$tmp/venv"
                "$c" -m venv "$tmp/venv" \
                    && "$tmp/venv/bin/python" -m pip install --quiet --no-cache-dir --upgrade pip >&2 \
                    && "$tmp/venv/bin/python" -m pip install --quiet --no-cache-dir -r "${@: -1}" >&2 \
                    && "$tmp/venv/bin/python" -c 'import numba, numpy, scipy, sys; print("[runner] python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "numba", numba.__version__)' >&2 \
                    && { ok=$c; break; }
                echo "[runner] $(date) not with $c; trying the next Python" >&2
            done
            if [ -z "$ok" ]; then
                rm -rf "$tmp"
                echo "[runner] $(date) the $name environment could not be built (it needs Python $need or later: set PYTHON in $SETUP/config.sh)" >&2
                return 1
            fi
            "$tmp/venv/bin/python" -m pip list 2>/dev/null | grep -i "^cupy" | sed 's/^/[runner] /' >&2
            cat "$@" > "$tmp/venv/requirements.txt"; echo "$ok" > "$tmp/venv/BUILT_FROM"
            mkdirs "$BOX/env" && tar -czf "$tmp/env.tgz" -C "$tmp/venv" . && cp "$tmp/env.tgz" "$ARCH.inflight" && mv -f "$ARCH.inflight" "$ARCH" \
                || { rm -rf "$tmp" "$ARCH.inflight"; echo "[runner] $(date) the $name environment could not be written to $ARCH" >&2; return 1; }
            echo "[runner] $(date) $(basename "$ARCH"): $(du -m "$tmp/env.tgz" | cut -f1) MB" >&2
            rm -rf "$tmp"
            for old in "$BOX/env/$slug"-*.tgz; do [ "$old" != "$ARCH" ] && rm -f "$old"; done
        fi
        echo "$ARCH"
    }
    point() {   # point FILE ARCHIVE_OR_ACTIVATE: what a job sources (cluster/worker.sh); rewritten only when it changes
        local new
        if [ "${2%.tgz}" != "$2" ]; then   # an archive: unpacked into the job's own scratch (the worker's $SCRATCH), gone with it
            new="# written by setup/runner.sh; sourced by the jobs
unset PYTHONHOME
REBCO_ENV=\"\${SCRATCH:-\${_CONDOR_SCRATCH_DIR:-\${TMPDIR:-/tmp}}}/env\"
mkdir -p \"\$REBCO_ENV\" && tar -xzf \"$2\" -C \"\$REBCO_ENV\" && [ -x \"\$REBCO_ENV/bin/python\" ] || { echo \"[env] $2 could not be unpacked into \$REBCO_ENV\" >&2; return 1; }
export VIRTUAL_ENV=\"\$REBCO_ENV\" PATH=\"\$REBCO_ENV/bin:\$PATH\"
export NUMBA_CACHE_DIR=\${_CONDOR_SCRATCH_DIR:-\${TMPDIR:-/tmp}}/numba_cache"
        else
            new="# written by setup/runner.sh; sourced by the jobs
unset PYTHONHOME
source \"$2\"
export NUMBA_CACHE_DIR=\${_CONDOR_SCRATCH_DIR:-\${TMPDIR:-/tmp}}/numba_cache"
        fi
        if [ "$(cat "$1" 2>/dev/null)" != "$new" ]; then
            printf '%s\n' "$new" > "$1.inflight" && mv -f "$1.inflight" "$1"
            echo "[runner] $(date) $(basename "$1") now points at $2"
        fi
    }
    if [ -n "$ENV_ACTIVATE" ]; then
        ACT=$ENV_ACTIVATE
    else
        ACT=$(ensure_env jobs "jobs'" "$SETUP/requirements.txt") || { echo "[runner] jobs stay in the queue"; exit 1; }
    fi
    point "$BOX/env.sh" "$ACT"
    # jobs that ask for a GPU get an environment with cupy as well, built when the first of them is waiting
    if [ -z "$ENV_ACTIVATE" ] && grep -lqs '"gpus": [1-9]' "$BOX"/queue/*/job.json; then
        if GACT=$(ensure_env gpu "GPU jobs'" "$SETUP/requirements.txt" "$SETUP/requirements-gpu.txt"); then
            point "$BOX/env-gpu.sh" "$GACT"
        else
            echo "[runner] jobs that ask for a GPU would run without cupy: they stay in the queue until this is repaired"
            mkdirs "$BOX/held" && for j in $(grep -ls '"gpus": [1-9]' "$BOX"/queue/*/job.json); do mv "$(dirname "$j")" "$BOX/held/" 2>/dev/null; done
        fi
    fi
    # the pass itself needs the standard library only
    if [ -n "$ENV_ACTIVATE" ]; then
        source "$ENV_ACTIVATE"; RUNPY=python
    else
        RUNPY=""
        for c in $(pythons); do at_least "$c" 3.11 && { RUNPY=$c; break; }; done
        [ -n "$RUNPY" ] || { echo "[runner] $(date) no Python 3.11 or later found for the pass: set PYTHON in $SETUP/config.sh"; exit 1; }
    fi
    note "before the pass: $(ls -d "$BOX"/queue/*/ 2>/dev/null | wc -l | tr -d ' ') job directories in queue/; marked READY: $(ls "$BOX"/queue/*/READY 2>/dev/null | wc -l | tr -d ' ') asked by name, $(ls "$BOX"/queue/*/ 2>/dev/null | grep -c '^READY$') by listing; $(ls "$BOX/claimed" 2>/dev/null | wc -l | tr -d ' ') in claimed/"
    [ "$TTY" = 1 ] && for q in "$BOX"/queue/*/; do [ -d "$q" ] && ls -la "$q" >&3 2>&1; done
    PYTHONPATH="$SETUP/code" "$RUNPY" -m rebco_ai.cluster run --box "$BOX" --work "$WORK" --executor "$EXECUTOR" --keep-days "$KEEP_DAYS"
    local rc=$?
    note "pass done with $RUNPY (exit $rc); the jobs now:"
    [ "$TTY" = 1 ] && PYTHONPATH="$SETUP/code" "$RUNPY" -m rebco_ai.cluster status --box "$BOX" >&3 2>&1
    return $rc
}
out=$(pass 3>&2 2>&1)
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
