# Cluster jobs through a drop box (DECISIONS D8)

**State, 2026-11-28, evening: deployed; the first job has gone through** (section "What needs the owner's login":
the day's runs and what each found). The scheduled pass and GPU jobs are still to be seen working.

## Who runs what (DECISIONS D43, 2026-12-01)

**Every user submits under their own CERN account**, with a job box in their own EOS space and the runner in
their own acrontab: `python -m rebco_ai.cluster install --box <a folder in your EOS space>`, the runner once by
hand, then the acrontab line it prints. Nothing in the package names a box: `--box` (or `box=`) is always given,
and a job learns its own box as `$REBCO_JOB_BOX`. The service account `rebcoai` exists for the pipeline's read
access to the reference data only (D4); it is not a shared submission account, and it cannot log in to lxplus.
The sections below are the record of how the first box was set up, on a folder of that service account shared
with the owner; that arrangement is not the model for other users.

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
<box>/env/             the jobs' Python environment, one archive per set of pinned versions (built by the runner)
<box>/env.sh           sourced by every job: unpacks the archive into the job's scratch (written by the runner)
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
   **Outcome, the same day:** the laptop syncs the shared folder. `rebcoai` cannot log in to lxplus: in the
   resources portal (https://resources-portal.web.cern.ch/) it can subscribe to AFS and to acron, while LXPLUS
   is shown as not available (it "requires AFS subscription to allow SSH access", and the AFS subscription
   was still pending when this was written: to be looked at again). So for now **the runner runs under the
   owner's personal account**: its acrontab, its
   HTCondor quota, its AFS for the work directory. The box stays on `rebcoai`.
2. **The Python environment on the workers.** DECIDED 2026-11-28 (B. Auchmann, on the question "isn't tight
   control better?"): a venv with pinned versions, those the unit suite passes with
   (`src/rebco_ai/cluster/requirements.txt`, copied into the box as `setup/requirements.txt`). NOT an LCG view:
   the view the old flow used (LCG_107) has numpy 1.26, and this package already needs numpy 2 (`np.trapezoid`);
   the lower bound in `pyproject.toml` said 1.26 and was never tested, corrected to 2.0. The first proposal
   here recommended the view from its version list without checking the package against it.
   **Where the environment is, changed the same day after the first run on lxplus.** As first built, the
   runner made the venv as a directory beside the box (`<box>_env/<hash>`), and, the runner being the personal
   account's, in that account's EOS home. Two things were wrong with it. The EOS home is the laptop's synced
   `~/Documents`, so the venv's thousands of files started arriving on the laptop (3243 files after the pip
   upgrade alone); and the personal account has no AFS work area to put it in instead. And building on EOS is
   slow: three minutes to the first error. Now the runner builds the venv in local scratch on the login node,
   packs it, and keeps **one archive in the box**, `env/jobs-<hash of the pinned list>.tgz` (113 MB); `env.sh`,
   which every job sources, unpacks it into the job's own scratch (4 s) and puts its `bin` first in the path. A
   venv made from a Python on CVMFS can be moved, because its `bin/python` is a link to that Python, which every
   worker has; its console scripts cannot (their first line names the build directory), so a job calls
   `python -m ...`, never a script of the environment. Nothing outside the box is needed any more, and a worker
   reads one file from EOS instead of importing numpy, scipy and numba file by file over it. The runner's own
   pass needs the standard library only and runs with the CVMFS Python directly.
   **Which Python.** The first run took 3.11.9, the first in the alphabet under
   `/cvmfs/sft.cern.ch/lcg/releases/Python/`, and failed: the pinned numpy has no build for it. The pinned list
   now says what it needs (`# python>=3.12`, its first line), and the runner tries the Pythons newest first and
   goes on to the next if one cannot install the list. `PYTHON` in `setup/config.sh` overrides. pip runs with
   `--no-cache-dir` (its cache would be in the AFS home, which has filled twice).
   Tested on the development machine with the local executor and a real build (80 s); with a stand-in archive
   in the unit suite. Unverified until the next run on lxplus: which Pythons CVMFS holds, and that the archive's
   Python starts on a worker.
3. **The scheduler.** DECIDED 2026-11-28 (B. Auchmann): every 5 minutes. In `acrontab -e` of the account that
   owns the box:
   `*/5 * * * * lxplus.cern.ch bash <box>/setup/runner.sh >> $HOME/rebco_ai_jobs.log 2>&1`
   The runner, its settings and its code are in the box (`python -m rebco_ai.cluster install`, which every
   `submit` repeats when the submitting checkout has other versions), so nothing is installed on lxplus. The
   acrontab is the personal account's (see 1). One
   pass at a time: a lock directory in the work directory, removed after 90 minutes if a pass died.
4. **Cleaning up.** DECIDED 2026-11-28 (B. Auchmann: "let's delete, maybe after 30 days"): 30 days after a job
   has ended the runner removes its directory in `claimed/` (the code tarball and the payload, about 3 MB) and
   its submit file and logs in the work directory. A line in `<box>/history.csv` remains. **Results are never
   deleted**: they are the owner's to keep or remove. `KEEP_DAYS` in `setup/config.sh` (0: never). After that
   `status` no longer lists the job.
5. **Reference data and the nightly tier** are a different channel (the CI's account, D4) and stay so.

## What needs the owner's login

The box exists (`<box>`, synced to the laptop) and holds its `setup/` since
2026-11-28. Left to do on lxplus, as the owner (not as `rebcoai`, which cannot log in there):

1. `bash <box>/setup/runner.sh` once by hand. The first pass builds the environment
   (minutes) and says which Python it took; it fails loudly if it finds none or cannot install.
   **The runs of 2026-11-28, by the owner, and what each one found:**
   - 10:29: failed after three minutes on the Python it chose (3.11.9) and had started a venv in the synced EOS
     home (above). `acrontab -l` was empty: the entry made earlier in the day had not been kept (the acron
     subscription was still being activated), so it has to be made again.
   - 14:37: Python 3.13.11 from CVMFS (gcc16 build), the environment built in 34 s in `/tmp/<user>`. Then
     `mkdir -p <box>/env` failed: "cannot create directory '/eos/user/x/owner': Permission denied". The box is
     a folder SHARED with the account that runs the runner, which may not look at the folder above it, and
     `mkdir -p` walks down from the top. The scripts now create directories walking up from the path.
   - 14:41: the archive (144 MB) and `env.sh` written into the box, the first job claimed (the rename on EOS
     works). `condor_submit` refused: "store_cred of Kerberos credential failed - The credmon did not process
     credentials within the timeout period", which the research code's notes know as transient. The box made it
     a failed job at once; now a failed submission goes back to the queue and is tried by the next passes, twelve
     times before the job fails.
   - ~14:55 and ~15:01: two passes that printed nothing. The second test job was not on EOS: the laptop's sync
     client had skipped three of its files while they were written and came back to them only when they were
     touched, 13 minutes later, and then uploaded READY before the code. Even after the upload lxplus did not
     see READY for some minutes. Since then a job is built beside the box and moved in whole, READY lists its
     files with their sizes, the runner finds jobs by listing their directory and takes only complete ones, and
     a pass started on a terminal says what it saw.
   - 15:10, after a fresh `kinit`: `condor_submit` accepted (cluster 17109201). **The job ran on a batch node at
     15:19 and its results were in the box, and on the laptop, a minute later**: Python 3.13.11 from the archive,
     the pinned numpy, scipy and numba, 2 threads as asked, the packed code, exit 0; the loss of its test problem
     equal to the Mac's in all seven printed digits (x86_64 against ARM).
   **Verified on lxplus, 2026-11-28:** the Python on CVMFS, the build in local scratch, the archive in the shared
   folder, the claim by renaming on EOS, HTCondor's acceptance of the submit file (`should_transfer_files = NO`,
   `executable = /bin/bash` with the script on EOS), the archive's Python on a worker node, the worker's copies
   back. **Not yet:** the scheduled pass (the acrontab entry), a GPU job and its environment, a job that runs
   for hours (the pushes every five minutes), the closing of a job by a later pass.
   **What cost the day:** nothing in the design; five things in its contact with the real system, none of which
   a test on one machine could show (which Python is first on CVMFS; a synced home; a shared folder whose parent
   cannot be listed; a sync client's order and delays; the credential monitor, which wanted a fresh `kinit`).
2. Submit a two-minute job from the laptop, wait for the sync, run the runner again: this is the test of what is
   listed under "not tested" (HTCondor's answer to the submit file, the claim by renaming on EOS, the worker's
   copies back).
3. The acrontab line above.

Until then the old bridge keeps serving the research code, as the roadmap says.
