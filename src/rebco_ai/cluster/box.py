"""The drop box: ``submit``, ``run``, ``status`` and the executors. See the package text."""

import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

WORKER = Path(__file__).with_name("worker.sh")
RUNNER = Path(__file__).with_name("runner.sh")
REQUIREMENTS = Path(__file__).with_name("requirements.txt")
REQUIREMENTS_GPU = Path(__file__).with_name("requirements-gpu.txt")
PACKAGE = Path(__file__).resolve().parents[1]  # .../src/rebco_ai


def _write_atomic(path, text):
    tmp = path.with_name(path.name + ".inflight")
    tmp.write_text(text)
    os.replace(tmp, path)


def _packed_state():
    """The version and the git state of this checkout, for the copy that a job runs."""
    from .. import __version__
    from ..post.report import git_state

    g = git_state(PACKAGE, diff_limit=100_000) or {}
    return dict(version=__version__, packed=time.strftime("%Y-%m-%dT%H:%M:%S"), **{k: g.get(k) for k in ("root", "commit", "branch", "remote", "commit_date", "dirty", "status", "diff") if k in g})


def _code_version():
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=PACKAGE, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL, check=False)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


CONFIG = """# Settings of the runner (setup/runner.sh). Written once; edit it, it is not overwritten.
# Every line is commented out: these are the defaults.
#
# WORK=$HOME/rebco_ai_jobs_work                    # submit files and the batch system's logs (on AFS)
# PYTHON=/cvmfs/.../bin/python3                    # the interpreter the venv is made from (the same path on every worker); default: the newest on CVMFS
# EXECUTOR=condor                                  # or local: jobs run as processes on the machine that runs the runner
# ENV_ACTIVATE=/path/to/venv/bin/activate          # use this environment and build none
# KEEP_DAYS=30                                    # finished jobs lose their directory in claimed/ after this many days (0: never); results stay
"""

README = """# rebco_ai job box

Jobs for HTCondor go through this folder (rebco_ai, docs/dev/CLUSTER.md). It is synced: do not put large things here
(the one large thing in it is the environment's archive, env/: about 150 MB).

    queue/     jobs waiting to be picked up        (written by `python -m rebco_ai.cluster submit --box <this folder> ...`)
    claimed/   jobs the runner has taken, with their state
    results/   per job: log.txt, its outputs, EXIT (the exit code) when it has ended
    setup/     the runner, the pinned versions of the environment, the runner's own code; refreshed by every submit
    history.csv  one line per job whose directory in claimed/ was removed (30 days after it ended); results stay
    runner.log   what the runner's passes said (a pass with nothing to do says nothing); setup/LAST_PASS: its last sign of life
    env/       the Python environment of the jobs, one archive per set of pinned versions: built by the runner
    env.sh     what every job sources (it unpacks the archive into the job's scratch): written by the runner

On lxplus, as an account that can write here and submit to HTCondor, once:   bash <this folder>/setup/runner.sh
(the first pass builds the Python environment: some minutes), then in `acrontab -e`:

    */5 * * * * lxplus.cern.ch bash <this folder>/setup/runner.sh >> $HOME/rebco_ai_jobs.log 2>&1

The environment is rebuilt by the runner whenever setup/requirements.txt changes. Settings: setup/config.sh.
"""


def _stamp():
    import hashlib

    h = hashlib.sha256()
    for f in [RUNNER, REQUIREMENTS, REQUIREMENTS_GPU, WORKER, *sorted(Path(__file__).parent.glob("*.py")), PACKAGE / "__init__.py"]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def install(box, force=False):
    """Put into ``<box>/setup`` what the runner on the cluster needs: ``runner.sh``, the pinned versions of the
    environment (``requirements.txt``; the runner builds the environment from them and rebuilds it when they
    change), and the runner's own code (this subpackage). ``config.sh`` and ``README.md`` are written if they
    are not there and left alone otherwise. Returns True if anything was written. ``submit`` calls this, so a
    box always holds the runner and the versions of the checkout that last submitted to it."""
    box = Path(box)
    setup = box / "setup"
    stamp = _stamp()
    if not force and (setup / "STAMP").exists() and (setup / "STAMP").read_text().strip() == stamp:
        return False
    code = setup / "code" / "rebco_ai" / "cluster"
    code.mkdir(parents=True, exist_ok=True)
    for src, dst in [(RUNNER, setup / "runner.sh"), (REQUIREMENTS, setup / "requirements.txt"), (REQUIREMENTS_GPU, setup / "requirements-gpu.txt"), (REQUIREMENTS_GPU, code / "requirements-gpu.txt"), (PACKAGE / "__init__.py", code.parent / "__init__.py"),
                     *[(f, code / f.name) for f in sorted(Path(__file__).parent.glob("*.py"))], (WORKER, code / "worker.sh"), (RUNNER, code / "runner.sh"),
                     (REQUIREMENTS, code / "requirements.txt")]:  # fmt: skip
        tmp = dst.with_name(dst.name + ".inflight")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    if not (setup / "config.sh").exists():
        _write_atomic(setup / "config.sh", CONFIG)
    if not (box / "README.md").exists():
        _write_atomic(box / "README.md", README)
    _write_atomic(setup / "STAMP", stamp + "\n")
    return True


def submit(box, command, name="job", cpus=8, memory_gb=16.0, hours=8.0, files=(), env=None, gpus=0):
    """Put a job into the box. command: a list (or a string, split as a shell would): what the worker runs in the
    payload directory, e.g. ["python", "run.py", "h=5"]. files: paths copied into the payload directory (the
    script, meshes, data; a directory is copied whole). env: {name: value} for the job.
    cpus, memory_gb, hours: what the job asks the batch system for; the thread counts follow cpus.
    gpus: GPUs asked for; such a job runs in the environment that has cupy as well (``requirements-gpu.txt``).
    Returns the job's id. The directory is put together beside the box and moved into the queue in one piece, and
    READY lists its files with their sizes: the runner takes a job only when all of them are there. (Written in
    place, a sync client between the laptop and EOS skipped the files that were still changing and uploaded READY
    before the code: 2026-11-28.)"""
    box = Path(box)
    command = shlex.split(command) if isinstance(command, str) else [str(c) for c in command]
    if not command:
        raise ValueError("submit: an empty command")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", name):
        raise ValueError("submit: name of letters, digits, '_', '.', '-' (at most 60)")
    install(box)  # the runner and the pinned versions of this checkout, if the box has others
    jid = f"{time.strftime('%Y%m%d_%H%M%S')}_{name}_{secrets.token_hex(3)}"
    (box / "queue").mkdir(parents=True, exist_ok=True)
    final = box / "queue" / jid
    # built outside the box (beside it: the same file system, so that the move is one rename), or in place where
    # the folder above the box cannot be written
    try:
        stage = box.parent / f".{box.name}_staging"
        stage.mkdir(exist_ok=True)
        d = stage / jid
        (d / "payload").mkdir(parents=True)
    except OSError:
        d = final
        (d / "payload").mkdir(parents=True)
    for f in files:
        f = Path(f)
        if f.is_dir():
            shutil.copytree(f, d / "payload" / f.name)
        else:
            shutil.copy2(f, d / "payload" / f.name)
    with tarfile.open(d / "code.tgz", "w:gz") as tar:  # the package as it is here
        tar.add(PACKAGE, arcname="rebco_ai", filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") or ti.name.endswith("_packed.json") else ti)
        # ... and what it is: the packed copy has neither installed metadata nor git, and a run report must name
        # the version and the commit (the documentation standard). The package and its reports read this file.
        import io

        blob = json.dumps(_packed_state(), indent=1).encode()
        ti = tarfile.TarInfo("rebco_ai/_packed.json")
        ti.size, ti.mtime = len(blob), int(time.time())
        tar.addfile(ti, io.BytesIO(blob))
    shutil.copy2(WORKER, d / "worker.sh")
    job = dict(id=jid, name=name, command=command, cpus=int(cpus), memory_gb=float(memory_gb), hours=float(hours), gpus=int(gpus), env=dict(env or {}),
               code=_code_version(), submitted=time.strftime("%Y-%m-%dT%H:%M:%S"), host=os.uname().nodename)  # fmt: skip
    (d / "job.json").write_text(json.dumps(job, indent=1))
    manifest = {str(f.relative_to(d)): f.stat().st_size for f in sorted(d.rglob("*")) if f.is_file()}
    ready = json.dumps(dict(id=jid, files=manifest), indent=1) + "\n"
    if d is final:
        _write_atomic(d / "READY", ready)
    else:
        (d / "READY").write_text(ready)
        os.rename(d, final)
    return jid


def _complete(jobdir):
    """Whether every file that READY lists is there with its size (a READY of an earlier version, a line of text,
    lists none: the job is taken as it is)."""
    try:
        files = json.loads((jobdir / "READY").read_text())["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return (jobdir / "job.json").exists()
    try:
        return all((jobdir / name).stat().st_size == size for name, size in files.items())
    except OSError:
        return False


class Local:
    """Runs the worker as a process on this machine. wait=True (tests, a workstation used as the cluster): ``run``
    returns when the job has ended."""

    def __init__(self, wait=True):
        self.wait = wait

    def start(self, job, jobdir, results, work):
        with open(work / f"{job['id']}.out", "w") as log:
            p = subprocess.Popen(["/bin/bash", str(jobdir / "worker.sh"), str(jobdir), str(results), str(job["cpus"])], cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)  # fmt: skip
        if self.wait:
            p.wait()
        return dict(pid=p.pid)

    def alive(self, handle):
        try:
            os.kill(int(handle["pid"]), 0)
        except (OSError, KeyError, ValueError):
            return False
        return True


class Condor:
    """HTCondor at CERN. The submit file and condor's own logs are written to ``work`` (a directory on AFS: the
    schedd does not take them on EOS); the job directory and the results stay on EOS, which the worker reads
    and writes itself. flavour: the JobFlavour whose limit covers the job's hours is chosen."""

    FLAVOURS = (("espresso", 1 / 3), ("microcentury", 1.0), ("longlunch", 2.0), ("workday", 8.0), ("tomorrow", 24.0), ("testmatch", 72.0), ("nextweek", 168.0))

    def __init__(self, submit="condor_submit", queue="condor_q", extra=(), rm="condor_rm"):
        self.submit, self.queue, self.extra, self.rm = submit, queue, list(extra), rm

    def submit_file(self, job, jobdir, results, work):
        flavour = next((n for n, h in self.FLAVOURS if job["hours"] <= h), "nextweek")
        lines = [
            "universe = vanilla",
            "executable = /bin/bash",
            f"arguments = {jobdir / 'worker.sh'} {jobdir} {results} {job['cpus']}",
            f"output = {work / (job['id'] + '.out')}",
            f"error = {work / (job['id'] + '.err')}",
            f"log = {work / (job['id'] + '.log')}",
            f"request_cpus = {job['cpus']}",
            f"request_memory = {int(job['memory_gb'] * 1024)}",
            *([f"request_gpus = {int(job['gpus'])}"] if job.get("gpus") else []),
            f'+JobFlavour = "{flavour}"',
            f"+MaxRuntime = {int(job['hours'] * 3600)}",
            f"batch_name = {job['name']}",
            "should_transfer_files = NO",
            "getenv = False",
            *self.extra,
            "queue",
        ]
        return "\n".join(lines) + "\n"

    def start(self, job, jobdir, results, work):
        sub = work / f"{job['id']}.sub"
        sub.write_text(self.submit_file(job, jobdir, results, work))
        out = subprocess.run([self.submit, str(sub)], cwd=work, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL, check=False)
        m = re.search(r"submitted to cluster (\d+)", out.stdout)
        if out.returncode != 0 or not m:
            raise RuntimeError(f"condor_submit failed ({out.returncode}): {out.stdout.strip()} {out.stderr.strip()}")
        return dict(cluster=int(m.group(1)))

    STATES = (("1", "idle"), ("2", "running"), ("3", "removed"), ("4", "completed"), ("5", "held"), ("6", "transferring"), ("7", "suspended"))

    def state(self, handle):
        """(what the batch system says of the job, a reason): "idle" (waiting for a machine), "running", "held"
        (stopped by the batch system, with its reason: it stays in the queue for ever, and is not running),
        "gone" (no longer in the queue), or "unknown" when the queue cannot be asked (a schedd that does not
        answer must not fail a running job: the EXIT file, not this, says that a job has ended)."""
        try:
            out = subprocess.run([self.queue, str(handle["cluster"]), "-af", "JobStatus", "HoldReason"], capture_output=True, text=True, timeout=120,
                                 stdin=subprocess.DEVNULL, check=False)  # fmt: skip
        except (OSError, subprocess.SubprocessError, KeyError):
            return "unknown", ""
        if out.returncode != 0:
            return "unknown", ""
        line = out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else ""
        if not line:
            return "gone", ""
        code, _, why = line.partition(" ")
        name = dict(self.STATES).get(code, "running")  # anything else in the queue: taken as there
        return name, (why.strip() if name == "held" and why.strip() != "undefined" else "")

    def alive(self, handle):
        return self.state(handle)[0] != "gone"

    def remove(self, handle):
        """Take a job out of the queue (a held one would stay there)."""
        try:
            subprocess.run([self.rm, str(handle["cluster"])], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False)
        except (OSError, subprocess.SubprocessError, KeyError):
            pass


def _status_of(d):
    f = d / "status.json"
    return json.loads(f.read_text()) if f.exists() else {}


def run(box, work, executor=None, grace=1800.0, log=print, keep_days=30.0, submit_attempts=12):
    """One pass of the runner: claim the jobs that are READY and start them; close the claimed ones whose EXIT
    has appeared in their results; mark as lost those that the executor no longer knows and that have written
    no EXIT ``grace`` seconds after they were last seen. Returns {id: state} for what it touched.
    Safe to call from several places at once: a job is claimed by renaming its directory, which one caller wins.
    keep_days: a job that ended longer ago loses its directory in ``claimed`` (the code tarball, the payload) and
    its files in ``work``; a line in ``<box>/history.csv`` remains, and its results are never touched. None or 0:
    nothing is deleted.
    submit_attempts: a job whose submission fails goes back to the queue and is tried again by the next passes,
    this many times in all (12 passes of five minutes: an hour) before it is a failed job with the batch
    system's message. HTCondor at CERN refuses submissions now and then for minutes ("store_cred of Kerberos
    credential failed - The credmon did not process credentials within the timeout period": the first job ever
    sent through the box met it)."""
    box, work = Path(box), Path(work)
    executor = Local() if executor is None else executor
    for sub in ("queue", "claimed", "results"):
        (box / sub).mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    touched = {}
    for src in sorted(d for d in (box / "queue").iterdir() if d.is_dir()):
        # By listing the directory, not by asking for queue/<id>/READY by name: on lxplus the EOS mount went on
        # answering "no such file" for a READY that a sync client had uploaded after the first look (2026-11-28).
        try:
            names = os.listdir(src)
        except OSError:
            continue
        if "READY" not in names or not _complete(src):
            continue  # still arriving (a sync client does not keep the order in which the files were written)
        jid = src.name
        dst = box / "claimed" / jid
        try:
            os.rename(src, dst)
        except OSError:
            continue  # another runner has it
        job = json.loads((dst / "job.json").read_text())
        results = box / "results" / jid
        results.mkdir(parents=True, exist_ok=True)
        try:
            handle = executor.start(job, dst, results, work)
            st = dict(state="submitted", handle=handle, claimed=time.time(), seen=time.time(), executor=type(executor).__name__)
        except Exception as e:  # noqa: BLE001  (whatever the batch system says: the job is marked, not lost)
            tries = int((dst / "submit_attempts").read_text()) + 1 if (dst / "submit_attempts").exists() else 1
            if tries < submit_attempts:
                _write_atomic(dst / "submit_attempts", f"{tries}\n")
                try:
                    os.rename(dst, src)  # back to the queue, READY as it was
                    touched[jid] = "queued"
                    if tries == 1:  # once, not every five minutes
                        log(f"{jid}: not submitted ({e}); it stays in the queue and is tried again, {submit_attempts} times in all")
                    continue
                except OSError:
                    pass
            st = dict(state="failed", error=str(e), claimed=time.time(), submit_attempts=tries)
            _write_atomic(results / "EXIT", "submit failed\n")
        _write_atomic(dst / "status.json", json.dumps(st, indent=1))
        touched[jid] = st["state"]
        log(f"{jid}: {st['state']}" + (f" ({st.get('error')})" if st["state"] == "failed" else f" {st.get('handle')}"))
    for d in sorted((box / "claimed").iterdir()):
        st = _status_of(d)
        if st.get("state") != "submitted":
            continue
        ex = box / "results" / d.name / "EXIT"
        if ex.exists():
            code = ex.read_text().strip()
            st.update(state="done" if code == "0" else "failed", exit=code, ended=time.time())
        else:
            handle = st.get("handle", {})
            batch, why = executor.state(handle) if hasattr(executor, "state") else (("running" if executor.alive(handle) else "gone"), "")
            if batch == "held":
                # The batch system has stopped the job (too much memory, a file it could not reach): it would sit
                # in the queue for ever and look "submitted". It is failed with the batch system's reason.
                st.update(state="failed", error=f"held by the batch system: {why or 'no reason given'}", ended=time.time(), batch=batch)
                executor.remove(handle)
            elif batch != "gone":
                st["seen"] = time.time()
                if st.get("batch") == batch and batch != "unknown":
                    continue  # nothing new to write (the box is synced: no file is rewritten for nothing)
                st["batch"] = batch if batch != "unknown" else st.get("batch", "unknown")
            elif time.time() - st.get("seen", st.get("claimed", 0.0)) > grace:
                st.update(state="lost", ended=time.time())
            else:
                continue
        _write_atomic(d / "status.json", json.dumps(st, indent=1))
        if st["state"] != "submitted":
            touched[d.name] = st["state"]
            log(f"{d.name}: {st['state']}" + (f" (exit {st.get('exit')})" if "exit" in st else "") + (f" ({st['error']})" if st.get("error") else ""))
    if keep_days:
        hist = box / "history.csv"
        for d in sorted((box / "claimed").iterdir()):
            st = _status_of(d)
            if st.get("state") not in ("done", "failed", "lost") or time.time() - float(st.get("ended", st.get("claimed", time.time()))) < keep_days * 86400.0:
                continue
            job = json.loads((d / "job.json").read_text())
            if not hist.exists():
                hist.write_text("id,state,exit,submitted,ended,code,cpus,hours\n")
            with open(hist, "a") as fh:  # what is left of the job outside its results
                ended = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(float(st.get("ended", st.get("claimed", 0.0)))))
                fh.write(f"{d.name},{st['state']},{st.get('exit', '')},{job.get('submitted', '')},{ended},{job.get('code', '')},{job.get('cpus', '')},{job.get('hours', '')}\n")
            shutil.rmtree(d, ignore_errors=True)
            for f in work.glob(f"{d.name}.*"):
                f.unlink(missing_ok=True)
            touched[d.name] = "removed"
            log(f"{d.name}: its job directory removed after {keep_days:g} days (results kept)")
    return touched


def status(box):
    """Every job of the box: [dict(id, state, name, submitted, code, exit, log_tail)], oldest first. States:
    queued, submitted (claimed and handed to the batch system; running or waiting there), done, failed, lost."""
    box = Path(box)
    out = []
    for d in sorted((box / "queue").glob("*")) if (box / "queue").exists() else []:
        names = os.listdir(d) if d.is_dir() else []
        if "READY" in names and "job.json" in names:
            try:
                out.append(dict(json.loads((d / "job.json").read_text()), state="queued"))
            except (OSError, ValueError):
                out.append(dict(id=d.name, name=d.name, state="queued", code="?", submitted="?"))
        elif d.is_dir():
            out.append(dict(id=d.name, name=d.name, state="arriving", code="?", submitted="?"))
    for d in sorted((box / "claimed").glob("*")) if (box / "claimed").exists() else []:
        job = json.loads((d / "job.json").read_text())
        st = _status_of(d)
        logf = box / "results" / d.name / "log.txt"
        tail = logf.read_text(errors="replace").splitlines()[-3:] if logf.exists() else []
        ex = box / "results" / d.name / "EXIT"
        state = st.get("state", "claimed")
        if state == "submitted" and ex.exists():  # ended, and the runner has not passed yet
            state = "done" if ex.read_text().strip() == "0" else "failed"
        out.append(dict(job, state=state, exit=st.get("exit", ex.read_text().strip() if ex.exists() else None), log_tail=tail,
                        batch=st.get("batch") if state == "submitted" else None, error=st.get("error")))
    return sorted(out, key=lambda j: j["id"])
