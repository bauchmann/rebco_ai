"""The drop box for cluster jobs (``rebco_ai.cluster``, DECISIONS D8), end to end with the local executor: a
job is packed with the code that submitted it, claimed once, run with the thread counts of its cores, its log
and outputs come back, and its exit code decides its state. HTCondor itself is not reachable from a test: its
submit file is checked as text and ``condor_submit`` is stood in for by a script that answers as it does."""

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from rebco_ai import cluster
from rebco_ai.cluster.__main__ import main

SCRIPT = """
import os, sys, pathlib
import rebco_ai
out = pathlib.Path(os.environ["REBCO_OUT"])
(out / "sub").mkdir()
(out / "sub" / "result.txt").write_text(f"{os.environ['NUMBA_NUM_THREADS']} {os.environ['OMP_NUM_THREADS']} {os.environ.get('MY_SETTING')} {pathlib.Path(rebco_ai.__file__).parent.parent.name}")
from rebco_ai.post.report import RunReport
with RunReport("in_a_job", purpose="what a job's report says of the code", path=out / "report.html") as rep:
    pass
code = rep.rec["code"]
(out / "code.txt").write_text(f"{rebco_ai.__version__}|{code['versions']['rebco_ai']}|{(code['rebco_ai_git'] or {}).get('commit')}")
print("data says", pathlib.Path("data.txt").read_text().strip(), "argument", sys.argv[1])
sys.exit(int(sys.argv[1]))
"""


@pytest.fixture
def job_files(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "run.py").write_text(SCRIPT)
    (tmp_path / "src" / "data.txt").write_text("forty-two\n")
    return [tmp_path / "src" / "run.py", tmp_path / "src" / "data.txt"]


def test_a_job_goes_through_the_box(tmp_path, job_files):
    box, work = tmp_path / "box", tmp_path / "work"
    jid = cluster.submit(box, [sys.executable, "run.py", "0"], name="ok", cpus=3, files=job_files, env=dict(MY_SETTING="x y"))
    bad = cluster.submit(box, f"{sys.executable} run.py 7", name="bad", cpus=1, files=job_files)
    half = box / "queue" / "20000101_000000_half_abcdef"  # a directory still being written (no READY): not a job yet
    (half / "payload").mkdir(parents=True)
    assert [j["state"] for j in cluster.status(box)] == ["arriving", "queued", "queued"]  # status shows what is on its way; the runner leaves it
    job = json.loads((box / "queue" / jid / "job.json").read_text())
    assert job["command"][1:] == ["run.py", "0"] and job["cpus"] == 3 and job["code"] and (box / "queue" / jid / "code.tgz").stat().st_size > 10_000
    seen = []
    touched = cluster.run(box, work, cluster.Local(wait=True), log=seen.append)
    assert touched == {jid: "done", bad: "failed"} and half.exists() and not (box / "queue" / jid).exists()
    res = box / "results" / jid
    assert (res / "EXIT").read_text().strip() == "0"
    # the thread counts are the job's cores (numba's too), the job's own variable is there, and the package the
    # job imported is the packed one, not the one installed where the worker runs
    assert (res / "sub" / "result.txt").read_text() == "3 3 x y code"
    log = (res / "log.txt").read_text()
    assert "data says forty-two argument 0" in log and "exit code 0" in log and "cpus=3" in log
    # ... and the job knows which code it is: the packed copy has no installed metadata and no git, so the version
    # and the commit of the submitting checkout travel with it, and the job's run report names both (until 0.54.1 a
    # report made on the cluster said 'rebco_ai: "not installed"' and no commit: the cable project's finding)
    import rebco_ai
    from rebco_ai.post.report import git_state

    ver, shown, commit = (res / "code.txt").read_text().split("|")
    here = git_state(Path(rebco_ai.__file__).parent)
    assert ver == rebco_ai.__version__ != "0+unknown" and shown.startswith(ver) and "packed for a cluster job" in shown
    assert commit == (here["commit"] if here else "None")
    assert (box / "results" / bad / "EXIT").read_text().strip() == "7" and "exit code 7" in (box / "results" / bad / "log.txt").read_text()
    st = {j["id"]: j for j in cluster.status(box)}
    assert (st[jid]["state"], st[jid]["exit"], st[bad]["state"], st[bad]["exit"]) == ("done", "0", "failed", "7") and "exit code 0" in st[jid]["log_tail"][-1]
    assert not list((box / "results" / jid).rglob("*.inflight"))
    # a second pass has nothing to do, and a claimed job is not claimed again
    assert cluster.run(box, work, cluster.Local(wait=True), log=seen.append) == {}
    with pytest.raises(ValueError, match="name of letters"):
        cluster.submit(box, ["true"], name="no spaces please")
    with pytest.raises(ValueError, match="empty command"):
        cluster.submit(box, [])


def test_a_job_is_taken_only_when_it_has_arrived_whole(tmp_path, job_files):
    """The box is synced between a laptop and EOS by a client that keeps neither the order of the files nor
    their completeness: on 2026-11-28 it uploaded READY three seconds before the code, and skipped files that
    were still being written. So the job directory is built beside the box and moved in by one rename, READY
    lists every file with its size, and the runner leaves a job alone until all of them are there."""
    box = tmp_path / "box"
    jid = cluster.submit(box, [sys.executable, "run.py", "0"], name="whole", files=job_files)
    d = box / "queue" / jid
    listed = json.loads((d / "READY").read_text())["files"]
    assert set(listed) == {"job.json", "code.tgz", "worker.sh", "payload/run.py", "payload/data.txt"} and listed["code.tgz"] == (d / "code.tgz").stat().st_size
    assert not list((tmp_path / ".box_staging").iterdir())  # moved, nothing left where it was built
    code = (d / "code.tgz").read_bytes()
    (d / "code.tgz").unlink()  # not arrived yet
    assert cluster.run(box, tmp_path / "work", log=lambda s: None) == {} and cluster.status(box)[0]["state"] == "queued"
    (d / "code.tgz").write_bytes(code[:1000])  # arriving
    assert cluster.run(box, tmp_path / "work", log=lambda s: None) == {}
    (d / "code.tgz").write_bytes(code)
    assert cluster.run(box, tmp_path / "work", log=lambda s: None) == {jid: "done"}
    # a READY of an earlier version (a line of text) is taken as it is
    j2 = cluster.submit(box, [sys.executable, "run.py", "0"], name="older", files=job_files)
    (box / "queue" / j2 / "READY").write_text(j2 + "\n")
    assert cluster.run(box, tmp_path / "work", log=lambda s: None) == {j2: "done"}


def test_command_line(tmp_path, job_files, capsys):
    box = tmp_path / "box"
    assert main(["submit", "--box", str(box), "--name", "cli", "--cpus", "2", "--file", str(job_files[0]), "--file", str(job_files[1]), "--", sys.executable, "run.py", "0"]) == 0
    jid = capsys.readouterr().out.strip()
    assert (box / "queue" / jid / "READY").exists()
    cluster.run(box, tmp_path / "work", cluster.Local(wait=True), log=lambda s: None)
    assert main(["status", "--box", str(box)]) == 0
    line = capsys.readouterr().out
    assert jid in line and "done" in line


def test_condor_submit_file_and_a_lost_job(tmp_path, job_files):
    """What HTCondor is asked for, and what the runner does with its answers: the cluster number is kept, a job
    that is in the queue stays "submitted", one that has left the queue without writing EXIT is "lost" after the
    grace time, and a failed submission is a failed job with the reason, not a job that vanishes."""
    box, work = tmp_path / "box", tmp_path / "work"
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "condor_submit").write_text("#!/bin/bash\necho 'Submitting job(s).'\necho '1 job(s) submitted to cluster 4242.'\n")
    (fake / "condor_q").write_text("#!/bin/bash\nd=$(dirname \"$0\")\n[ -f \"$d/held\" ] && { echo '5 memory usage exceeded request_memory'; exit 0; }\n[ -f \"$d/gone\" ] || echo '2 undefined'\n")
    (fake / "condor_rm").write_text("#!/bin/bash\ntouch \"$(dirname \"$0\")/removed_$1\"\n")
    (fake / "broken").write_text("#!/bin/bash\necho 'ERROR: no schedd' >&2\nexit 1\n")
    for f in fake.iterdir():
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    condor = cluster.Condor(submit=str(fake / "condor_submit"), queue=str(fake / "condor_q"), rm=str(fake / "condor_rm"))
    jid = cluster.submit(box, ["python3", "run.py", "0"], name="big", cpus=16, memory_gb=48, hours=20, files=job_files)
    assert cluster.run(box, work, condor, log=lambda s: None) == {jid: "submitted"}
    sub = (work / f"{jid}.sub").read_text()
    for line in ("request_cpus = 16", "request_memory = 49152", '+JobFlavour = "tomorrow"', "+MaxRuntime = 72000", f"arguments = {box / 'claimed' / jid / 'worker.sh'} {box / 'claimed' / jid} {box / 'results' / jid} 16"):
        assert line in sub
    st = json.loads((box / "claimed" / jid / "status.json").read_text())
    assert st["handle"] == {"cluster": 4242} and st["state"] == "submitted"
    assert cluster.run(box, work, condor, log=lambda s: None) == {} and cluster.status(box)[0]["state"] == "submitted"
    assert cluster.status(box)[0]["batch"] == "running"  # what the batch system says of it: idle, running
    (fake / "gone").write_text("")  # the queue no longer has it, and no EXIT was written
    assert cluster.run(box, work, condor, grace=3600.0, log=lambda s: None) == {}
    assert cluster.run(box, work, condor, grace=0.0, log=lambda s: None) == {jid: "lost"}
    # A job that the batch system holds (too much memory, a file it could not reach) stays in its queue for ever
    # and would look "submitted": it is failed with the batch system's reason and taken out of the queue. (The
    # first long job through the box, 2026-11-28, sat there for 90 minutes with nothing to tell it from a slow one.)
    jh = cluster.submit(box, ["true"], name="hungry")
    assert cluster.run(box, work, condor, log=lambda s: None)[jh] == "submitted"
    (fake / "gone").unlink()
    (fake / "held").write_text("")
    said_h = []
    assert cluster.run(box, work, condor, log=said_h.append)[jh] == "failed"
    sth = next(j for j in cluster.status(box) if j["id"] == jh)
    assert sth["state"] == "failed" and "memory usage exceeded" in sth["error"] and "held by the batch system" in said_h[-1]
    assert (fake / "removed_4242").exists()
    (fake / "held").unlink()
    (fake / "gone").write_text("")
    # A submission that fails: the job goes back to the queue and the next passes try again (HTCondor at CERN
    # refuses for minutes at a time: "store_cred ... The credmon did not process credentials", the first job
    # ever sent through the box); said once, not at every pass. After the last attempt it is a failed job with
    # the batch system's words.
    j2 = cluster.submit(box, ["true"], name="nosched")
    broken, said = cluster.Condor(submit=str(fake / "broken")), []
    assert cluster.run(box, work, broken, log=said.append, submit_attempts=3) == {j2: "queued"}
    assert (box / "queue" / j2 / "READY").exists() and cluster.status(box)[-1]["state"] == "queued" and "no schedd" in said[0] and len(said) == 1
    assert cluster.run(box, work, broken, log=said.append, submit_attempts=3) == {j2: "queued"} and len(said) == 1
    assert cluster.run(box, work, broken, log=said.append, submit_attempts=3) == {j2: "failed"}
    st2 = json.loads((box / "claimed" / j2 / "status.json").read_text())
    assert "no schedd" in st2["error"] and st2["submit_attempts"] == 3 and (box / "results" / j2 / "EXIT").read_text() == "submit failed\n"
    # and one that succeeds at the second attempt
    j3 = cluster.submit(box, ["true"], name="later")
    assert cluster.run(box, work, broken, log=lambda s: None) == {j3: "queued"}
    assert cluster.run(box, work, condor, log=lambda s: None)[j3] == "submitted"
    assert next(n for n, h in cluster.Condor.FLAVOURS if h >= 0.2) == "espresso" and os.access(box / "claimed" / jid / "worker.sh", os.R_OK)


def test_box_carries_its_runner_and_the_pinned_versions(tmp_path, job_files):
    """``install`` (and every ``submit``) puts the runner, the pinned versions of the environment and the
    runner's own code into the box, so that the cluster side needs nothing installed and follows the checkout
    that submits. The settings file is the user's: written once and left alone."""
    box = tmp_path / "box"
    assert cluster.install(box) and not cluster.install(box)  # the second time there is nothing to write
    setup = box / "setup"
    for f in ("runner.sh", "requirements.txt", "config.sh", "STAMP", "code/rebco_ai/__init__.py", "code/rebco_ai/cluster/box.py", "code/rebco_ai/cluster/worker.sh"):
        assert (setup / f).exists(), f
    req = (setup / "requirements.txt").read_text()
    assert all(f"{p}==" in req for p in ("numpy", "scipy", "numba", "plotly", "psutil")) and (box / "README.md").exists()
    (setup / "config.sh").write_text("EXECUTOR=local\n")
    (setup / "requirements.txt").write_text("changed by hand\n")
    (setup / "STAMP").write_text("old\n")
    cluster.submit(box, ["true"], name="refresh", files=job_files)
    assert (setup / "requirements.txt").read_text() == req and (setup / "config.sh").read_text() == "EXECUTOR=local\n"
    assert not list(setup.rglob("*.inflight"))


def test_runner_script_runs_a_pass(tmp_path, job_files):
    """``setup/runner.sh`` as the scheduled job calls it, with an environment that exists already (this test's own)
    and the local executor: it writes the box's ``env.sh``, runs the pass with the code in the box, and a second
    call closes the job. (Building the environment from the pinned versions needs the network and minutes: on
    the cluster, never in a test.)"""
    import subprocess
    import time
    from pathlib import Path

    activate = Path(sys.prefix) / "bin" / "activate"
    if not activate.exists():
        pytest.skip("the tests do not run in a virtual environment")
    box = tmp_path / "box"
    jid = cluster.submit(box, [sys.executable, "run.py", "0"], name="viarunner", cpus=2, files=job_files)
    (box / "setup" / "config.sh").write_text(f'ENV_ACTIVATE="{activate}"\nEXECUTOR=local\nWORK="{tmp_path / "work"}"\n')
    env = {k: v for k, v in os.environ.items() if k != "USER"}   # a container's root has none: the runner must not need it (it did, 0.49.0)
    call = lambda: subprocess.run(["/bin/bash", str(box / "setup" / "runner.sh")], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False, env=env)
    out = call()
    assert out.returncode == 0, out.stdout + out.stderr
    assert f"{jid}: submitted" in out.stdout and str(activate) in (box / "env.sh").read_text() and "NUMBA_CACHE_DIR" in (box / "env.sh").read_text()
    for _ in range(300):
        if (box / "results" / jid / "EXIT").exists():
            break
        time.sleep(0.1)
    assert (box / "results" / jid / "EXIT").read_text().strip() == "0"
    out = call()
    assert f"{jid}: done" in out.stdout and cluster.status(box)[0]["state"] == "done"
    assert not (tmp_path / "work" / "runner.lock.d").exists()  # the lock is released
    # what the passes said is in the box too, for whoever has no login where the runner runs, with a sign of life
    assert f"{jid}: submitted" in (box / "runner.log").read_text() and f"{jid}: done" in (box / "runner.log").read_text()
    assert "exit 0" in (box / "setup" / "LAST_PASS").read_text()


def test_runner_points_the_jobs_at_the_environment_archive(tmp_path):
    """The environment is one archive in the box, ``env/jobs-<hash of the pinned versions>.tgz``, which the job
    unpacks into its own scratch (a venv of thousands of files is neither synced to a laptop nor imported file by
    file over EOS). Here the archive is a stand-in, a ``bin/python`` that starts this test's interpreter and leaves
    a mark: the runner must find it under the name it would have built, write ``env.sh``, and the job must run the
    archive's Python and nothing else. An archive that cannot be unpacked fails the job without running it."""
    import hashlib
    import subprocess
    import tarfile
    import time

    src = tmp_path / "src"
    src.mkdir()
    (src / "run.py").write_text("import os, shutil\nopen(os.path.join(os.environ['REBCO_OUT'], 'which.txt'), 'w').write(shutil.which('python') + ' ' + os.environ.get('FROM_ARCHIVE', 'no'))\n")
    box = tmp_path / "box"
    jid = cluster.submit(box, ["python", "run.py"], name="archive", files=[src / "run.py"])
    (box / "setup" / "config.sh").write_text(f'EXECUTOR=local\nWORK="{tmp_path / "work"}"\nPYTHON="{sys.executable}"\n')
    stand_in = tmp_path / "venv" / "bin"
    stand_in.mkdir(parents=True)
    (stand_in / "python").write_text(f'#!/bin/bash\nFROM_ARCHIVE=yes exec "{sys.executable}" "$@"\n')
    (stand_in / "python").chmod(0o755)
    want = hashlib.sha256((box / "setup" / "requirements.txt").read_bytes()).hexdigest()[:16]
    (box / "env").mkdir()
    with tarfile.open(box / "env" / f"jobs-{want}.tgz", "w:gz") as tar:
        tar.add(tmp_path / "venv", arcname=".")
    call = lambda: subprocess.run(["/bin/bash", str(box / "setup" / "runner.sh")], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False)

    def wait(j):
        for _ in range(300):
            if (box / "results" / j / "EXIT").exists():
                return (box / "results" / j / "EXIT").read_text().strip()
            time.sleep(0.1)
        return None

    out = call()
    assert out.returncode == 0 and f"{jid}: submitted" in out.stdout, out.stdout + out.stderr
    assert f"jobs-{want}.tgz" in (box / "env.sh").read_text()
    assert wait(jid) == "0", (box / "results" / jid / "log.txt").read_text()
    which, mark = (box / "results" / jid / "which.txt").read_text().split()
    assert which.endswith("/env/bin/python") and "rebco_job." in which and mark == "yes"  # the archive's, in the job's scratch
    # a broken archive: the command is not run with whatever Python the machine has
    (box / "env" / f"jobs-{want}.tgz").write_bytes(b"not an archive")
    bad = cluster.submit(box, ["python", "run.py"], name="broken", files=[src / "run.py"])
    assert f"{bad}: submitted" in call().stdout
    assert wait(bad) == "97" and "the command was not run" in (box / "results" / bad / "log.txt").read_text()
    assert not (box / "results" / bad / "which.txt").exists()


def test_finished_jobs_are_cleared_after_their_time(tmp_path, job_files):
    """30 days after a job has ended (decided 2026-11-28) the runner removes its directory in ``claimed`` and its
    files in the work directory. A line in ``history.csv`` remains and the results are not touched; a job that
    ended yesterday, and with keep_days = 0 any job, stays."""
    import time

    box, work = tmp_path / "box", tmp_path / "work"
    old = cluster.submit(box, [sys.executable, "run.py", "0"], name="old", files=job_files)
    new = cluster.submit(box, [sys.executable, "run.py", "7"], name="new", files=job_files)
    cluster.run(box, work, cluster.Local(wait=True), log=lambda s: None)
    for jid, days in ((old, 31.0), (new, 1.0)):
        f = box / "claimed" / jid / "status.json"
        st = json.loads(f.read_text())
        st["ended"] = time.time() - days * 86400.0
        f.write_text(json.dumps(st))
    assert cluster.run(box, work, cluster.Local(wait=True), log=lambda s: None, keep_days=0) == {}
    assert (work / f"{old}.out").exists()
    assert cluster.run(box, work, cluster.Local(wait=True), log=lambda s: None) == {old: "removed"}
    assert not (box / "claimed" / old).exists() and (box / "claimed" / new).exists() and not list(work.glob(f"{old}.*"))
    assert (box / "results" / old / "EXIT").read_text().strip() == "0" and (box / "results" / old / "sub" / "result.txt").exists()
    lines = (box / "history.csv").read_text().splitlines()
    assert lines[0].startswith("id,state,exit") and len(lines) == 2 and lines[1].startswith(f"{old},done,0,")
    assert [j["id"] for j in cluster.status(box)] == [new]


def test_jobs_that_ask_for_a_gpu(tmp_path, job_files):
    """``submit(gpus=1)``: HTCondor is asked for the GPU, and the job runs in the box's GPU environment
    (``env-gpu.sh``, the one with cupy) when the runner has made it, in the ordinary one otherwise."""
    box, work = tmp_path / "box", tmp_path / "work"
    for sub in ("queue",):
        (box / sub).mkdir(parents=True)
    (box / "env.sh").write_text("export MY_SETTING=plain\n")
    (box / "env-gpu.sh").write_text("export MY_SETTING=with_cupy\n")
    gpu = cluster.submit(box, [sys.executable, "run.py", "0"], name="gpu", cpus=1, gpus=1, files=job_files)
    cpu = cluster.submit(box, [sys.executable, "run.py", "0"], name="cpu", cpus=1, files=job_files)
    assert json.loads((box / "queue" / gpu / "job.json").read_text())["gpus"] == 1 and (box / "setup" / "requirements-gpu.txt").exists()
    job = json.loads((box / "queue" / gpu / "job.json").read_text())
    sub = cluster.Condor().submit_file(job, box / "claimed" / gpu, box / "results" / gpu, work)
    assert "request_gpus = 1" in sub
    assert "request_gpus" not in cluster.Condor().submit_file(json.loads((box / "queue" / cpu / "job.json").read_text()), box, box, work)
    cluster.run(box, work, cluster.Local(wait=True), log=lambda s: None)
    assert (box / "results" / gpu / "sub" / "result.txt").read_text().split()[2] == "with_cupy"
    assert (box / "results" / cpu / "sub" / "result.txt").read_text().split()[2] == "plain"
    assert "environment=env-gpu.sh" in (box / "results" / gpu / "log.txt").read_text()
