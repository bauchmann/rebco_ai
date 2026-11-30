"""How many threads a compiled product or compression uses by default.

``default_threads()`` is numba's thread count, capped by the number of PHYSICAL performance cores this process
may run on. ``os.cpu_count()`` counts logical cores: hyperthreads on x86 share one core's load/store units, and
the H-matrix product is limited by them, so a second thread per core buys nothing and adds a slab to reduce.
Efficiency cores (Apple's "Efficiency" performance level) are left out: a thread there finishes its share last
and the whole product waits for it. What is counted:

    macOS    the physical cores of every ``hw.perflevelN`` not named "Efficiency" (an M5 Max: 6 "Super" + 12
             "Performance" = 18; an M1 Pro: 8 of 10); ``hw.physicalcpu`` if there are no levels
    Linux    distinct (package, core) pairs among the CPUs of ``sched_getaffinity`` (the sysfs topology), then
             the cgroup CPU quota (``cpu.max``): an HTCondor slot or a container sees all of the host's cores
             but may use only its share
    else     ``os.cpu_count()``

and never more than ``numba.get_num_threads()``, so ``NUMBA_NUM_THREADS`` (which the cluster worker sets from
the job's CPUs) and ``numba.set_num_threads`` still decide.

Threads pay only above a size: dispatching a ``prange`` costs microseconds on a machine of one's own and 20-35 ms
on a 2-vCPU cloud container, where a threaded product of a small matrix was 3-6 times SLOWER than a serial one
(the research code's trap). The products therefore run serially below ``hmat.PAR_MIN_ENTRIES`` stored entries
times columns, whatever the thread count.
"""

import functools
import os
import subprocess
import sys

import numba as nb


def _sysctl(name):
    try:
        out = subprocess.run(["sysctl", "-n", name], check=False, capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    s = out.stdout.strip()
    return s if out.returncode == 0 and s else None


def _darwin_cores():
    nlev = _sysctl("hw.nperflevels")
    if nlev and nlev.isdigit() and int(nlev) > 0:
        n = 0
        for lev in range(int(nlev)):
            name = (_sysctl(f"hw.perflevel{lev}.name") or "").lower()
            cnt = _sysctl(f"hw.perflevel{lev}.physicalcpu")
            if name != "efficiency" and cnt and cnt.isdigit():
                n += int(cnt)
        if n > 0:
            return n
    cnt = _sysctl("hw.physicalcpu")
    return int(cnt) if cnt and cnt.isdigit() else None


def _linux_cores():
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = list(range(os.cpu_count() or 1))
    cores = set()
    for c in cpus:
        base = f"/sys/devices/system/cpu/cpu{c}/topology/"
        try:
            with open(base + "physical_package_id") as f:
                pkg = f.read().strip()
            with open(base + "core_id") as f:
                core = f.read().strip()
        except OSError:
            cores.add(("cpu", c))  # no topology: count the logical CPU
            continue
        cores.add((pkg, core))
    n = len(cores) if cores else len(cpus)
    try:  # cgroup v2 quota; "max 100000" when there is none
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return n


@functools.lru_cache(maxsize=1)
def physical_cores():
    """Physical performance cores this process may use (see the module text); ``os.cpu_count()`` if unknown."""
    n = None
    try:
        if sys.platform == "darwin":
            n = _darwin_cores()
        elif sys.platform.startswith("linux"):
            n = _linux_cores()
    except (OSError, ValueError, subprocess.SubprocessError):  # a probe of the machine must never stop a run
        n = None
    return max(1, int(n or os.cpu_count() or 1))


def default_threads():
    """numba's thread count, capped by the physical performance cores. At least 1."""
    return max(1, min(nb.get_num_threads(), physical_cores()))


def resolve(threads):
    """``threads`` as given (at least 1), or ``default_threads()`` for None."""
    return default_threads() if threads is None else max(1, int(threads))
