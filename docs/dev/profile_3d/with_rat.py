"""Run a command with Project-Rat's build unpacked and REBCO_RAT set, for ``compress=dict(far="mlfmm")``.

    python with_rat.py ARCHIVE|auto [--ext EXT_DIR] python scsc.py ac B=0.05 far=mlfmm

ARCHIVE: a ``rat_build.tgz`` (``rat_build.sh``); auto: the newest of the job box's results whose job ended with 0.
--ext EXT_DIR: also the in-process binding (``ext/rat``, D34 point 4): built into the unpacked archive by
``EXT_DIR/build.sh`` for this Python unless the archive carries it, its libraries put on LD_LIBRARY_PATH (by
``EXT_DIR/ldpath.sh``; it must be set before the command's process starts) and its directory on PYTHONPATH.
``linalg.mlfmm`` then uses it, and the pipe to ``run_rat.sh`` remains available with ``backend="pipe"``.
"""

import glob
import os
import subprocess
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
cmd = sys.argv[2:]
ext = None
if cmd[:1] == ["--ext"]:
    ext, cmd = os.path.abspath(cmd[1]), cmd[2:]
if tgz == "auto":
    res = os.environ["REBCO_JOB_BOX"] + "/results"  # set by the worker: the box the job came from
    ok = [d for d in sorted(glob.glob(res + "/*_rat_build_*")) if os.path.exists(d + "/rat_build.tgz") and exit0(d)]
    tgz = ok[-1] + "/rat_build.tgz"
work = tempfile.mkdtemp(prefix="rat_", dir=os.environ.get("TMPDIR"))
with tarfile.open(tgz) as tf:
    tf.extractall(work)  # our own build archive, made by rat_build.sh
prefix = os.path.join(work, "prefix")
os.environ["REBCO_RAT"] = os.path.join(prefix, "run_rat.sh")
print(f"with_rat: {tgz} -> {os.environ['REBCO_RAT']}", flush=True)
if ext:
    if not glob.glob(os.path.join(prefix, "python", "_rebco_rat_*.so")):
        subprocess.run(["bash", os.path.join(ext, "build.sh"), prefix], env={**os.environ, "PYTHON": sys.executable}, check=True)
    libs = subprocess.run(["bash", os.path.join(ext, "ldpath.sh"), prefix], capture_output=True, text=True, check=True)
    if libs.stderr:
        print(libs.stderr, end="", file=sys.stderr, flush=True)
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in (libs.stdout.strip(), os.environ.get("LD_LIBRARY_PATH")) if p)
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (os.path.join(prefix, "python"), os.environ.get("PYTHONPATH")) if p)
    print(f"with_rat: extension {sorted(os.path.basename(f) for f in glob.glob(os.path.join(prefix, 'python', '_rebco_rat_*.so')))}, "
          f"{len(os.listdir(libs.stdout.strip()))} libraries in {libs.stdout.strip()}", flush=True)  # fmt: skip
os.execvp(cmd[0], cmd)
