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
PACKAGE = Path(__file__).resolve().parents[1]  # .../src/rebco_ai


def _write_atomic(path, text):
    tmp = path.with_name(path.name + ".inflight")
    tmp.write_text(text)
    os.replace(tmp, path)


def _code_version():
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=PACKAGE, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL, check=False)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def submit(box, command, name="job", cpus=8, memory_gb=16.0, hours=8.0, files=(), env=None):
    """Put a job into the box. command: a list (or a string, split as a shell would): what the worker runs in the
    payload directory, e.g. ["python", "run.py", "h=5"]. files: paths copied into the payload directory (the
    script, meshes, data; a directory is copied whole). env: {name: value} for the job.
    cpus, memory_gb, hours: what the job asks the batch system for; the thread counts follow cpus.
    Returns the job's id. The directory appears in the queue complete or not at all (READY is written last)."""
    box = Path(box)
    command = shlex.split(command) if isinstance(command, str) else [str(c) for c in command]
    if not command:
        raise ValueError("submit: an empty command")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", name):
        raise ValueError("submit: name of letters, digits, '_', '.', '-' (at most 60)")
    jid = f"{time.strftime('%Y%m%d_%H%M%S')}_{name}_{secrets.token_hex(3)}"
    d = box / "queue" / jid
    (d / "payload").mkdir(parents=True)
    for f in files:
        f = Path(f)
        if f.is_dir():
            shutil.copytree(f, d / "payload" / f.name)
        else:
            shutil.copy2(f, d / "payload" / f.name)
    with tarfile.open(d / "code.tgz", "w:gz") as tar:  # the package as it is here
        tar.add(PACKAGE, arcname="rebco_ai", filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti)
    shutil.copy2(WORKER, d / "worker.sh")
    job = dict(id=jid, name=name, command=command, cpus=int(cpus), memory_gb=float(memory_gb), hours=float(hours), env=dict(env or {}),
               code=_code_version(), submitted=time.strftime("%Y-%m-%dT%H:%M:%S"), host=os.uname().nodename)  # fmt: skip
    _write_atomic(d / "job.json", json.dumps(job, indent=1))
    _write_atomic(d / "READY", jid + "\n")
    return jid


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

    def __init__(self, submit="condor_submit", queue="condor_q", extra=()):
        self.submit, self.queue, self.extra = submit, queue, list(extra)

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

    def alive(self, handle):
        """True while the cluster is in the queue; True also when the queue cannot be asked (the EXIT file, not
        this, says that a job has ended: a schedd that does not answer must not fail a running job)."""
        try:
            out = subprocess.run([self.queue, str(handle["cluster"]), "-af", "JobStatus"], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False)
        except (OSError, subprocess.SubprocessError, KeyError):
            return True
        return out.returncode != 0 or bool(out.stdout.strip())


def _status_of(d):
    f = d / "status.json"
    return json.loads(f.read_text()) if f.exists() else {}


def run(box, work, executor=None, grace=1800.0, log=print):
    """One pass of the runner: claim the jobs that are READY and start them; close the claimed ones whose EXIT
    has appeared in their results; mark as lost those that the executor no longer knows and that have written
    no EXIT ``grace`` seconds after they were last seen. Returns {id: state} for what it touched.
    Safe to call from several places at once: a job is claimed by renaming its directory, which one caller wins."""
    box, work = Path(box), Path(work)
    executor = Local() if executor is None else executor
    for sub in ("queue", "claimed", "results"):
        (box / sub).mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    touched = {}
    for ready in sorted((box / "queue").glob("*/READY")):
        src = ready.parent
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
            st = dict(state="failed", error=str(e), claimed=time.time())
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
        elif executor.alive(st.get("handle", {})):
            st["seen"] = time.time()
        elif time.time() - st.get("seen", st.get("claimed", 0.0)) > grace:
            st.update(state="lost", ended=time.time())
        else:
            continue
        _write_atomic(d / "status.json", json.dumps(st, indent=1))
        if st["state"] != "submitted":
            touched[d.name] = st["state"]
            log(f"{d.name}: {st['state']}" + (f" (exit {st.get('exit')})" if "exit" in st else ""))
    return touched


def status(box):
    """Every job of the box: [dict(id, state, name, submitted, code, exit, log_tail)], oldest first. States:
    queued, submitted (claimed and handed to the batch system; running or waiting there), done, failed, lost."""
    box = Path(box)
    out = []
    for d in sorted((box / "queue").glob("*")) if (box / "queue").exists() else []:
        if (d / "READY").exists():
            out.append(dict(json.loads((d / "job.json").read_text()), state="queued"))
    for d in sorted((box / "claimed").glob("*")) if (box / "claimed").exists() else []:
        job = json.loads((d / "job.json").read_text())
        st = _status_of(d)
        logf = box / "results" / d.name / "log.txt"
        tail = logf.read_text(errors="replace").splitlines()[-3:] if logf.exists() else []
        ex = box / "results" / d.name / "EXIT"
        state = st.get("state", "claimed")
        if state == "submitted" and ex.exists():  # ended, and the runner has not passed yet
            state = "done" if ex.read_text().strip() == "0" else "failed"
        out.append(dict(job, state=state, exit=st.get("exit", ex.read_text().strip() if ex.exists() else None), log_tail=tail))
    return sorted(out, key=lambda j: j["id"])
