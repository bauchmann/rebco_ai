# Cluster jobs through a drop box (DECISIONS D8)

**State, 2026-11-28: a proposal with a working implementation, tested on one machine. Not deployed.** D8 says
the design is to be agreed; nothing here has touched lxplus, HTCondor or EOS. What needs the owner's login is
listed at the end.

## What it replaces

The research code reaches the cluster through `striation/lxplus_bridge.py`, a process on the Mac that holds an
ssh master to lxplus, packs batches, submits them and polls `condor_q`. Its failures are in the parent
`CLAUDE.md`: a second-factor prompt kills the ssh master, a subprocess that inherits stdin blocks for ever, the
bridge must be restarted to see its own code, the AFS home fills. Results already come back over EOS, not ssh.
The drop box makes EOS the only channel in both directions.

## The box

A directory on EOS, which the Mac reaches as a CERNbox folder and lxplus as `/eos/user/...`:

```
<box>/queue/<id>/      job.json, code.tgz, worker.sh, payload/, READY     written by `submit`, READY last
<box>/claimed/<id>/    the same directory, moved here by the runner; + status.json
<box>/results/<id>/    log.txt, what the job wrote into $REBCO_OUT, EXIT (the exit code, written last)
<box>/env.sh           optional: sourced by every job (activate a venv, load a view)
```

- **Submit** (`python -m rebco_ai.cluster submit --box BOX --name NAME --cpus 8 --memory 16 --hours 8
  --file run.py --file mesh.npz -- python run.py h=5`, or `cluster.submit(...)`): packs the package as it is in
  the submitting checkout, so the job runs the code that submitted it (`job.json` records `git describe`), the
  command and its files. The directory counts as a job only once `READY` is in it, so a half-synced one is
  never picked up.
- **Run** (`python -m rebco_ai.cluster run --box BOX --work WORK`): one pass. It claims every job that is
  READY by renaming its directory (one caller wins, so two runners do no harm), writes the HTCondor submit
  file into `WORK` and submits; and it closes claimed jobs whose `EXIT` has appeared. A job that has left the
  queue without an `EXIT` is marked `lost` after half an hour. A submission that fails is a failed job with
  the batch system's message, not a job that vanishes.
- **The worker** (`cluster/worker.sh`, copied into every job): unpacks code and payload into scratch, sets
  `OMP_`, `OPENBLAS_`, `MKL_` and `NUMBA_NUM_THREADS` to the job's cores (numba's default cost 3 to 6 times on
  the research code's runs), runs the command with its output in `log.txt`, and every 5 minutes sends the log
  and the changed files of `$REBCO_OUT` to the results, each under a temporary name and then renamed. A job
  killed by a queue limit has left what it had written.
- **Status** (`python -m rebco_ai.cluster status --box BOX`): reads the directories. No ssh, no `condor_q`
  from the Mac; a job's state is `queued`, `submitted`, `done`, `failed` or `lost`, with the last log line.

HTCondor is asked for `request_cpus`, `request_memory`, `+MaxRuntime` and the `JobFlavour` that covers the
hours. Nothing is transferred by HTCondor: the job reads its directory and writes its results on EOS itself.

## What is tested, and what is not

`tests/unit/test_cluster.py`, with the local executor (the worker as a process on the same machine): a job goes
through the box, its exit code decides its state, the thread counts are its cores, the package it imports is
the packed one, nothing half-written is left; the command line; the submit file as text; a stand-in for
`condor_submit` and `condor_q` for the cluster number, a job that stays in the queue, one that is lost, and a
failed submission.

**Not tested, because it needs the cluster:** `condor_submit` itself and its acceptance of the submit file
(`should_transfer_files = NO` with everything on EOS; whether `executable = /bin/bash` with the script on EOS is
accepted or the script must sit on AFS); `xrdcp` and `xrdfs mv` from a worker node; renaming a directory on
EOS's FUSE mount (the claim) and how CERNbox shows a directory that has moved; the delay of the sync in both
directions; quotas.

## Open design questions for the owner

1. **Where the box is.** DECIDED 2026-11-28 (B. Auchmann): a folder `rebco_ai_jobs` on the service account
   `rebcoai`, shared read/write with the owner's personal account and synced to the laptop from there (in the
   CERNBox client: Add Folder Sync Connection, and the folder's EOS path typed in, not browsed to). The
   reference data stays where it is, on the personal account and read-only for `rebcoai`: the account that
   writes the authoritative content owns it. To be confirmed on the first run: that `rebcoai` can submit to
   HTCondor and hold an acrontab, and that the laptop's client syncs the shared folder.
2. **The Python environment on the workers.** DECIDED 2026-11-28 (B. Auchmann, on the question "isn't tight
   control better?"): a venv owned by `rebcoai` in the box, built by `ci/build_cluster_env.sh` from the pinned
   versions in `ci/cluster-requirements.txt`, which are those the unit suite passes with. NOT an LCG view: the
   view the old flow used (LCG_107) has numpy 1.26, and this package already needs numpy 2 (`np.trapezoid`);
   the lower bound in `pyproject.toml` said 1.26 and was never tested, corrected to 2.0. The first proposal
   here recommended the view from its version list without checking the package against it. Unverified until
   the first run: the base interpreter's path on CVMFS (the script's default is a guess at the release's
   directory name) and that it is there on every worker.
3. **The scheduler.** `acrontab -e` on lxplus with a line such as
   `*/5 * * * * lxplus.cern.ch /eos/.../venv/bin/python -m rebco_ai.cluster run --box /eos/.../box --work /afs/cern.ch/work/a/auchmann/rebco_jobs >> /afs/.../runner.log 2>&1`
   (the runner needs a `rebco_ai` to import: a checkout or the venv). acron jobs get their own Kerberos and
   AFS tokens. Every 5 minutes is a guess.
4. **Cleaning up.** Nothing deletes or archives `claimed/` and `results/`; the AFS work directory collects one
   submit file and three logs per job. The old bridge had to archive batches when the AFS home filled.
5. **Reference data and the nightly tier** are a different channel (the CI's account, D4) and stay so.

## What needs the owner's login

Creating the box and `env.sh` on EOS; one manual `python -m rebco_ai.cluster run ...` on lxplus with a
two-minute job, to see what HTCondor and EOS say to the points under "not tested"; then the acrontab line.
Until then the old bridge keeps serving the research code, as the roadmap says.
