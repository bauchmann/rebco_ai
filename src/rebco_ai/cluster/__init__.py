"""Jobs through a drop box (DECISIONS D8): a directory on EOS that the Mac reaches through CERNbox and lxplus
through /eos. No ssh, no second factor, and the machine that submits may be switched off.

    <box>/queue/<id>/     job.json, code.tgz, payload/, READY      written by ``submit`` (READY last)
    <box>/claimed/<id>/   the same, moved there by the runner, + status.json, the submit file
    <box>/results/<id>/   log.txt and whatever the job writes into its ``out`` directory, pushed while it
                          runs; EXIT (the exit code) when it has ended
    <box>/setup/          runner.sh (what the scheduled job calls), requirements.txt (the pinned versions the
                          runner builds the jobs' environment from, beside the box), the runner's code

``submit`` packs the package as it is in this checkout (so the job runs the code that submitted it), the
command and its files. ``run`` is what a scheduled job on lxplus calls every few minutes: it claims what is
READY, hands it to an executor (HTCondor there, a local process in the tests and on a workstation), and
closes jobs whose EXIT has appeared. ``status`` reads the directories. The worker script sets the thread
counts from the job's cores (numba's included: its default cost 3 to 6 times on the research code's cluster
runs), streams the log and the outputs back every few minutes (a job killed by a queue limit has then left
what it had), and writes through a temporary name so that a half-written file is never seen.

    python -m rebco_ai.cluster submit --box BOX --name NAME [--cpus 8] [--memory 16] [--hours 8] [--file F ...] -- python script.py args
    python -m rebco_ai.cluster run --box BOX --work WORKDIR [--executor condor|local]
    python -m rebco_ai.cluster status --box BOX
    python -m rebco_ai.cluster install --box BOX          (submit does it too)

A job's command runs in its payload directory with PYTHONPATH on the packed code; what it writes into
``$REBCO_OUT`` comes back. See ``docs/dev/CLUSTER.md`` for the set-up on lxplus, which needs the owner's login.
"""

from .box import Condor, Local, install, run, status, submit

__all__ = ["Condor", "Local", "install", "run", "status", "submit"]
