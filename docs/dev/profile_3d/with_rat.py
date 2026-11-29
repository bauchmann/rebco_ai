"""Run a command with Project-Rat's build unpacked and REBCO_RAT set, for ``compress=dict(far="mlfmm")``.

    python with_rat.py ARCHIVE|auto python scsc.py ac B=0.05 far=mlfmm

ARCHIVE: a ``rat_build.tgz`` (``rat_build.sh``); auto: the newest of the job box's results whose job ended with 0.
"""

import glob
import os
import sys
import tarfile
import tempfile


def exit0(d):
    try:
        with open(d + "/EXIT") as f:
            return f.read().strip() == "0"
    except OSError:
        return False


tgz = sys.argv[1]
if tgz == "auto":
    res = "/eos/user/r/rebcoai/rebco_ai_jobs/results"
    ok = [d for d in sorted(glob.glob(res + "/*_rat_build_*")) if os.path.exists(d + "/rat_build.tgz") and exit0(d)]
    tgz = ok[-1] + "/rat_build.tgz"
work = tempfile.mkdtemp(prefix="rat_", dir=os.environ.get("TMPDIR"))
with tarfile.open(tgz) as tf:
    tf.extractall(work)  # our own build archive, made by rat_build.sh
os.environ["REBCO_RAT"] = os.path.join(work, "prefix", "run_rat.sh")
print(f"with_rat: {tgz} -> {os.environ['REBCO_RAT']}", flush=True)
os.execvp(sys.argv[2], sys.argv[2:])
