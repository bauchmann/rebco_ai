#!/bin/bash
# The job itself: worker.sh JOBDIR RESULTS CPUS
# Unpacks the code beside the payload in a scratch directory, runs the job's command there with the thread
# counts set from CPUS, and sends the log and what the job writes into $REBCO_OUT to RESULTS: every PUSH_S
# seconds while it runs, and at the end, where EXIT (the exit code) is written last.
# Files go to RESULTS under a temporary name and are renamed, so that a half-written one is never seen (by a
# reader, or by the CERNbox client that syncs the box). On /eos the copy is xrdcp where there is one.
set -u
JOBDIR=$1; RESULTS=$2; CPUS=$3
SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/rebco_job.XXXXXX")
cp -R "$JOBDIR/payload" "$SCRATCH/payload"
mkdir -p "$SCRATCH/code" "$SCRATCH/out" && tar xzf "$JOBDIR/code.tgz" -C "$SCRATCH/code"
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS NUMBA_NUM_THREADS; do export $v="$CPUS"; done
# REBCO_JOB_BOX: the box this job came from (RESULTS is <box>/results/<job>), for a job that reads another job's results
export PYTHONPATH="$SCRATCH/code${PYTHONPATH:+:$PYTHONPATH}" REBCO_OUT="$SCRATCH/out" PYTHONUNBUFFERED=1 REBCO_JOB_BOX="$(dirname "$(dirname "$RESULTS")")"
# the box's environment: the one with cupy for a job that asked for a GPU, if the runner has built it
ENVSH="$JOBDIR/../../env.sh"
grep -qs '"gpus": [1-9]' "$JOBDIR/job.json" && [ -f "$JOBDIR/../../env-gpu.sh" ] && ENVSH="$JOBDIR/../../env-gpu.sh"
ENV_FAILED=""
if [ -f "$ENVSH" ]; then source "$ENVSH" || ENV_FAILED=1; fi

# mkdir -p that walks up from the path and not down from the top: the results are in a folder shared with the
# account that runs the job, which may not look at the folder above the shared one ("mkdir -p" stops there).
mkdirs() { [ -d "$1" ] || { mkdirs "$(dirname "$1")" && mkdir "$1"; }; }
put() {  # put FILE RELATIVE_NAME
    local dst="$RESULTS/$2"
    mkdirs "$(dirname "$dst")" 2>/dev/null
    if [[ "$RESULTS" == /eos/* ]] && command -v xrdcp >/dev/null 2>&1; then
        local host=${EOS_MGM_HOST:-eosuser.cern.ch}
        xrdcp -f -s "$1" "root://$host/$dst.inflight" 2>/dev/null && xrdfs "$host" mv "$dst.inflight" "$dst" 2>/dev/null && return 0
    fi
    cp "$1" "$dst.inflight" 2>/dev/null && mv -f "$dst.inflight" "$dst"
}
push() {  # everything in out/ that has changed since it was last sent, and the log
    put "$SCRATCH/log.txt" log.txt
    ( cd "$SCRATCH/out" && find . -type f ) | while read -r f; do
        f=${f#./}
        key="$f:$(wc -c < "$SCRATCH/out/$f" | tr -d ' '):$(date -r "$SCRATCH/out/$f" +%s 2>/dev/null)"
        grep -qxF "$key" "$SCRATCH/.sent" 2>/dev/null && continue
        put "$SCRATCH/out/$f" "$f" && echo "$key" >> "$SCRATCH/.sent"
    done
}

cd "$SCRATCH/payload"
CMD=$(python3 -c 'import json, shlex, sys; j = json.load(open(sys.argv[1])); print(" ".join("export %s=%s;" % (k, shlex.quote(str(v))) for k, v in j["env"].items()), " ".join(shlex.quote(c) for c in j["command"]))' "$JOBDIR/job.json")
# HTCondor hides the GPUs from a job that asked for none by pointing CUDA_VISIBLE_DEVICES at a device that is not there (10000)
GPU=${CUDA_VISIBLE_DEVICES:-none}; [ "$GPU" = 10000 ] && GPU=none
echo "[worker] $(date) host=$(hostname) cpus=$CPUS job=$(basename "$JOBDIR") environment=$(basename "$ENVSH") gpu=$GPU" > "$SCRATCH/log.txt"
echo "[worker] $CMD" >> "$SCRATCH/log.txt"
( while true; do sleep "${PUSH_S:-300}"; push; done ) &
PUSHER=$!
if [ -n "$ENV_FAILED" ]; then   # never with whatever Python the node happens to have
    echo "[worker] the environment ($ENVSH) could not be set up: the command was not run" >> "$SCRATCH/log.txt"; rc=97
else
    bash -c "$CMD" >> "$SCRATCH/log.txt" 2>&1
    rc=$?
fi
kill "$PUSHER" 2>/dev/null; wait "$PUSHER" 2>/dev/null
echo "[worker] $(date) exit code $rc" >> "$SCRATCH/log.txt"
push
echo "$rc" > "$SCRATCH/EXIT" && put "$SCRATCH/EXIT" EXIT
rm -rf "$SCRATCH"
exit $rc
