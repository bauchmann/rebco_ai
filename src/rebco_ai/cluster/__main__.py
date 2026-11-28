"""python -m rebco_ai.cluster submit | run | status   (see the package text)."""

import argparse
import sys

from .box import Condor, Local, install, run, status, submit


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rebco_ai.cluster", description="Jobs through a drop box on EOS (DECISIONS D8).")
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("submit", help="put a job into the box")
    s.add_argument("--box", required=True)
    s.add_argument("--name", default="job")
    s.add_argument("--cpus", type=int, default=8)
    s.add_argument("--memory", type=float, default=16.0, help="GB")
    s.add_argument("--hours", type=float, default=8.0)
    s.add_argument("--gpus", type=int, default=0)
    s.add_argument("--file", action="append", default=[], help="a file or directory for the payload (repeatable)")
    s.add_argument("command", nargs=argparse.REMAINDER, help="-- the command, run in the payload directory")
    r = sub.add_parser("run", help="one pass of the runner (call it from a scheduled job)")
    r.add_argument("--box", required=True)
    r.add_argument("--work", required=True, help="a directory for submit files and the batch system's logs (on AFS at CERN)")
    r.add_argument("--executor", choices=("condor", "local"), default="condor")
    r.add_argument("--keep-days", type=float, default=30.0, help="finished jobs lose their directory in claimed/ after this many days (0: never); results are kept")
    t = sub.add_parser("status", help="list the jobs of the box")
    t.add_argument("--box", required=True)
    i = sub.add_parser("install", help="put the runner, the pinned versions and the runner's code into the box's setup folder")
    i.add_argument("--box", required=True)
    a = ap.parse_args(argv)
    if a.what == "submit":
        cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
        print(submit(a.box, cmd, name=a.name, cpus=a.cpus, memory_gb=a.memory, hours=a.hours, files=a.file, gpus=a.gpus))
    elif a.what == "install":
        print("written" if install(a.box, force=True) else "nothing to do")
    elif a.what == "run":
        run(a.box, a.work, Condor() if a.executor == "condor" else Local(wait=False), keep_days=a.keep_days)
    else:
        for j in status(a.box):
            state = j["state"] + (f" ({j['batch']})" if j.get("batch") else "")  # submitted (idle): waiting for a machine; (running)
            print(f"{j['id']:48s} {state:20s} {j.get('exit') or '':>4} {j['code']:16s} " + (j.get("error") or (j.get("log_tail") or [""])[-1])[:80])
    return 0


if __name__ == "__main__":
    sys.exit(main())
