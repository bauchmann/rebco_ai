"""Project-Rat's MLFMM against this package's H-matrix (``PointHMatrix``): the field of N point currents at the same
N points, sum_{j != i} Q_j / |x_i - x_j| with Q (N, 3), on the CPU and on the GPU of one node, swept over each
code's accuracy setting, the accuracy measured against direct summation on a sample of targets.

    python rat_vs_hmat.py geom=sphere|sheets n=100000 rat=/eos/.../rat_build.tgz [cpus=8] [mem=32]
                          [tols=1e-2,1e-3,1e-4,1e-5,1e-6,1e-7] [nexp=2,3,4,5,6,7,8,10,12] [reps=5] [sample=1000]

geom: ``sphere`` -- a ball of radius 0.1 m filled with a jittered cubic lattice (spacing h, jitter +-0.2 h, so no
two points are closer than 0.6 h: RAT's point kernel drops pairs closer than 1e-6 m); ``sheets`` -- the centroids
of the triangles of 20 flat tapes 4 mm wide and 40 mm long stacked 0.3 mm apart (``em3d.cables.stack_cable``, the
generator of ``time_stack.py``), refined with nz = 10 nu.

Our side: ``PointHMatrix(X, tol)`` (leaf 64, eta 1.5), the compiled product on ``cpus`` threads, then
``to_device("gpu")`` and the product through cupy (the vector to the device and back at each product, as in a
run). RAT's side (``rat_bench.cpp``, built by ``rat_build.sh``): MLFMM on the CPU (``RAT_NUM_THREADS = cpus``),
and on the GPU in the two builds, fp32 on the device (RAT's default, fast math) and fp64. Each configuration runs
in its own process, so that its peak memory is its own; the GPU's memory is the device's used memory polled with
nvidia-smi while it runs (it includes the CUDA context, about 0.5 GB).

Errors: e_max = max_i |Y_i - R_i| / max_i |R_i| over the sample (vector norms; RAT's own tolerance is this),
e_rms = |Y - R|_2 / |R|_2. Output: one JSON line per configuration in $REBCO_OUT/rat_vs_hmat_<geom>_<n>.jsonl.
As a cluster job (the build's archive on EOS):
    python -m rebco_ai.cluster submit --box BOX --name rvh_sphere_1e5 --gpus 1 --cpus 8 --memory 32 --hours 4
        --file rat_vs_hmat.py -- python rat_vs_hmat.py geom=sphere n=100000 rat=/eos/.../rat_build.tgz
Results: ../PERFORMANCE.md ("Project-Rat's MLFMM against the H-matrix").
"""

import json
import os
import resource
import subprocess
import sys
import tarfile
import threading
import time

import numba as nb
import numpy as np

opt = dict(a.split("=", 1) for a in sys.argv[1:])
OUT = os.environ.get("REBCO_OUT", ".")
CPUS = int(opt.get("cpus", os.environ.get("NUMBA_NUM_THREADS", "8")))


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 if sys.platform.startswith("linux") else r / 1e6


def read_bin(path):
    with open(path, "rb") as f:
        n = int(np.frombuffer(f.read(8), np.int64)[0])
        X = np.frombuffer(f.read(24 * n), np.float64).reshape(n, 3).copy()
        Q = np.frombuffer(f.read(24 * n), np.float64).reshape(n, 3).copy()
    return X, Q


# ------------------------------------------------------------------ a child process: our H-matrix at one tolerance
if opt.get("child") == "hmat":
    from rebco_ai.linalg.hmat_point import PointHMatrix

    X, Q = read_bin(opt["in"])
    reps, res = int(opt.get("reps", 5)), {}
    t0 = time.perf_counter()
    H = PointHMatrix(X, tol=float(opt["tol"]), threads=CPUS)
    res["setup_s"] = time.perf_counter() - t0
    inf = H.info()
    res.update(op_mb=inf["megabytes"], low_rank_blocks=inf["low_rank_blocks"], stored_blocks=inf["stored_blocks"], mean_rank=inf["mean_rank"])
    Y = H.apply(Q)
    t0 = time.perf_counter()
    for _ in range(reps):
        Y = H.apply(Q)
    res["cpu_product_s"] = (time.perf_counter() - t0) / reps
    np.save(opt["out"] + "_cpu.npy", Y)
    res["cpu_peak_rss_mb"] = peak_mb()
    if opt.get("gpu", "1") == "1":
        try:
            import cupy

            t0 = time.perf_counter()
            H.to_device("gpu")
            cupy.cuda.Stream.null.synchronize()
            res["gpu_setup_s"] = time.perf_counter() - t0
            Y = H.apply(Q)  # compiles the device's kernels
            t0 = time.perf_counter()
            for _ in range(reps):
                Y = H.apply(Q)
            res["gpu_product_s"] = (time.perf_counter() - t0) / reps
            res["gpu_pool_mb"] = cupy.get_default_memory_pool().total_bytes() / 1e6
            res["device"] = H.device_name
            np.save(opt["out"] + "_gpu.npy", Y)
        except Exception as e:  # noqa: BLE001  (out of device memory, no device: recorded, not fatal)
            res["gpu_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    res["peak_rss_mb"] = peak_mb()
    print("RESULT " + json.dumps(res), flush=True)
    sys.exit(0)


# ------------------------------------------------------------------ the parent
@nb.njit(parallel=True, cache=True)
def direct(X, Q, idx):
    out = np.zeros((len(idx), 3))
    for a in nb.prange(len(idx)):
        i = idx[a]
        s0 = s1 = s2 = 0.0
        for j in range(len(X)):
            if j == i:
                continue
            d = 1.0 / np.sqrt((X[i, 0] - X[j, 0]) ** 2 + (X[i, 1] - X[j, 1]) ** 2 + (X[i, 2] - X[j, 2]) ** 2)
            s0 += Q[j, 0] * d
            s1 += Q[j, 1] * d
            s2 += Q[j, 2] * d
        out[a, 0], out[a, 1], out[a, 2] = s0, s1, s2
    return out


def geometry(kind, n, rng):
    if kind == "sphere":
        R = 0.1
        h = (4.0 / 3.0 * np.pi * R**3 / n) ** (1.0 / 3.0)
        m = int(np.ceil(R / h)) + 1
        g = np.arange(-m, m + 1) * h
        P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        P = P + rng.uniform(-0.2 * h, 0.2 * h, P.shape)
        P = P[np.linalg.norm(P, axis=1) < R]
        P = P[np.argsort(np.linalg.norm(P, axis=1))[:n]]  # the n innermost: a ball of n points
        return P[rng.permutation(len(P))], dict(h=h, radius=float(np.linalg.norm(P, axis=1).max()))
    if kind == "sheets":
        from rebco_ai.em3d.cables import stack_cable

        tapes, w, d, L = 20, 4e-3, 3e-4, 40e-3
        nu = max(2, round(np.sqrt(n / (tapes * 2 * 10))))
        mesh, _ = stack_cable(tapes, w, d, L, nz=10 * nu, nu=nu)
        P = np.ascontiguousarray(mesh.cent)
        return P[rng.permutation(len(P))], dict(tapes=tapes, w=w, d=d, L=L, nu=nu, nz=10 * nu, h=w / nu)
    raise ValueError(kind)


class GpuPoll:
    """The device's used memory, polled with nvidia-smi while a child runs: the peak, in MB."""

    def __init__(self):
        self.peak, self.base, self._stop = 0.0, self.read(), False

    @staticmethod
    def read():
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True, timeout=10, check=False)
            return float(r.stdout.split()[0])
        except Exception:  # noqa: BLE001  (no nvidia-smi: no number)
            return float("nan")

    def __enter__(self):
        def loop():
            while not self._stop:
                v = self.read()
                if not np.isnan(v):
                    self.peak = max(self.peak, v)
                time.sleep(0.5)

        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self._t.join(timeout=15)


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            return next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), "?")
    except OSError:
        return "?"


def _exit0(d):
    try:
        return open(d + "/EXIT").read().strip() == "0"
    except OSError:
        return False


def errors(Y, ref, idx):
    D = np.linalg.norm(Y[idx] - ref, axis=1)
    return float(D.max() / np.linalg.norm(ref, axis=1).max()), float(np.linalg.norm(Y[idx] - ref) / np.linalg.norm(ref))


def main():
    geom, n = opt.get("geom", "sphere"), int(float(opt.get("n", 1e5)))
    reps, ns = int(opt.get("reps", 5)), int(opt.get("sample", 1000))
    mem_gb = float(opt.get("mem", 32))
    tols = [float(t) for t in opt.get("tols", "1e-2,1e-3,1e-4,1e-5,1e-6,1e-7").split(",")]
    nexp = [int(k) for k in opt.get("nexp", "2,3,4,5,6,7,8,10,12").split(",")]
    which = opt.get("which", "hmat,rat_cpu,rat_gpu_fp32,rat_gpu_fp64").split(",")
    budget = float(opt.get("budget", 1800))  # s: a configuration slower than this ends its sweep
    rng = np.random.default_rng(0)
    out = os.path.join(OUT, f"rat_vs_hmat_{geom}_{n}.jsonl")
    work = os.environ.get("_CONDOR_SCRATCH_DIR", os.environ.get("TMPDIR", "/tmp"))
    work = os.path.join(work, f"rvh_{os.getpid()}")
    os.makedirs(work, exist_ok=True)

    def emit(rec):
        rec.update(geom=geom, n=N)
        print(json.dumps(rec), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")

    t0 = time.perf_counter()
    X, ginfo = geometry(geom, n, rng)
    N = len(X)
    Q = rng.normal(size=(N, 3))
    t_geo = time.perf_counter() - t0
    inp = os.path.join(work, "in.bin")
    with open(inp, "wb") as f:
        f.write(np.int64(N).tobytes())
        f.write(np.ascontiguousarray(X).tobytes())
        f.write(np.ascontiguousarray(Q).tobytes())
    from scipy.spatial import cKDTree

    dmin = float(cKDTree(X).query(X, k=2)[0][:, 1].min())
    idx = np.sort(rng.choice(N, size=min(ns, N), replace=False)).astype(np.int64)
    t0 = time.perf_counter()
    ref = direct(X, Q, idx)
    t_ref = time.perf_counter() - t0
    import shutil

    gpu_name = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout.strip() if shutil.which("nvidia-smi") else "none"
    emit(dict(kind="info", geometry=ginfo, dmin=dmin, sample=len(idx), geometry_s=t_geo, direct_sample_s=t_ref, cpus=CPUS, host=os.uname().nodename, gpu=gpu_name,
              cpu_model=cpu_model()))  # fmt: skip

    def unpack_rat():
        """RAT's build, unpacked here. rat=PATH, or rat=auto: the newest archive of a rat_build job of the box that
        ended with exit 0, waited for up to rat_wait seconds (the GPU jobs are queued while the build runs)."""
        tgz, deadline = opt.get("rat", "auto"), time.time() + float(opt.get("rat_wait", 0))
        if tgz == "auto":
            import glob

            res = opt.get("box", "/eos/user/r/rebcoai/rebco_ai_jobs") + "/results"
            while True:
                ok = [d for d in sorted(glob.glob(res + "/*_rat_build_*")) if os.path.exists(d + "/rat_build.tgz") and _exit0(d)]
                if ok or time.time() > deadline:
                    break
                time.sleep(60)
            if not ok:
                return None, "no finished rat_build job in " + res
            tgz = ok[-1] + "/rat_build.tgz"
        with tarfile.open(tgz) as tf:
            tf.extractall(work)  # our own build archive, made by rat_build.sh
        return os.path.join(work, "prefix", "run_rat.sh"), tgz

    def run(cmd, env=None, timeout=None):
        with GpuPoll() as gp:
            t0 = time.perf_counter()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, check=False)
                txt, rc = p.stdout + p.stderr, p.returncode
            except subprocess.TimeoutExpired as e:
                txt, rc = f"timeout after {timeout} s: {e}", -9
            wall = time.perf_counter() - t0
        return txt, rc, wall, gp.peak - gp.base if gp.peak else float("nan")

    # a cheap first child compiles the kernels into numba's cache, so that no set-up below pays for it
    if "hmat" in which:
        small = os.path.join(work, "small.bin")
        with open(small, "wb") as f:
            f.write(np.int64(2000).tobytes())
            f.write(np.ascontiguousarray(X[:2000]).tobytes())
            f.write(np.ascontiguousarray(Q[:2000]).tobytes())
        run([sys.executable, __file__, "child=hmat", f"in={small}", "tol=1e-4", f"out={work}/warm", "reps=1", f"cpus={CPUS}"])

    if "hmat" in which:
        est_next = 0.0
        for tol in tols:
            if est_next * 2.2 > 0.85 * mem_gb * 1e3:
                emit(dict(code="hmat", tol=tol, skipped=f"estimated operator {est_next:.0f} MB, more than this job's memory allows"))
                break
            txt, rc, wall, gmb = run([sys.executable, __file__, "child=hmat", f"in={inp}", f"tol={tol}", f"out={work}/h", f"reps={reps}", f"cpus={CPUS}", f"gpu={opt.get('gpu', '1')}"], timeout=4 * budget)
            line = [ln for ln in txt.splitlines() if ln.startswith("RESULT ")]
            if rc != 0 or not line:
                emit(dict(code="hmat", tol=tol, error=f"exit {rc}: {txt[-800:]}"))
                break
            r = json.loads(line[0][7:])
            ec = errors(np.load(f"{work}/h_cpu.npy"), ref, idx)
            emit(dict(code="hmat", device="cpu", tol=tol, setup_s=r["setup_s"], product_s=r["cpu_product_s"], op_mb=r["op_mb"], peak_rss_mb=r["cpu_peak_rss_mb"],
                      err_max=ec[0], err_rms=ec[1], mean_rank=r["mean_rank"], blocks=[r["low_rank_blocks"], r["stored_blocks"]]))  # fmt: skip
            if "gpu_product_s" in r:
                eg = errors(np.load(f"{work}/h_gpu.npy"), ref, idx)
                emit(dict(code="hmat", device="gpu", tol=tol, setup_s=r["setup_s"] + r["gpu_setup_s"], device_setup_s=r["gpu_setup_s"], product_s=r["gpu_product_s"],
                          op_mb=r["op_mb"], gpu_pool_mb=r["gpu_pool_mb"], gpu_used_mb=gmb, peak_rss_mb=r["peak_rss_mb"], err_max=eg[0], err_rms=eg[1], gpu_name=r.get("device")))  # fmt: skip
            elif "gpu_error" in r:
                emit(dict(code="hmat", device="gpu", tol=tol, error=r["gpu_error"]))
            est_next = 1.4 * r["op_mb"]
            if ec[0] < 3e-8 or r["setup_s"] > budget:
                break

    rat = None
    if any(w.startswith("rat") for w in which):
        try:
            rat, src = unpack_rat()
        except Exception as e:  # noqa: BLE001  (a broken archive: recorded)
            rat, src = None, f"{type(e).__name__}: {e}"
        emit(dict(kind="rat_build", archive=src, usable=rat is not None))
    # RAT's own direct sum on the sample's sizes it can afford: the two codes compute the same thing
    if rat and N <= 100_000:
        txt, rc, wall, _ = run([rat, "fp64", inp, f"{work}/rdir.bin", "direct"], env=dict(os.environ, RAT_NUM_THREADS=str(CPUS)), timeout=budget)
        if rc == 0:
            Yd = np.fromfile(f"{work}/rdir.bin").reshape(N, 3)
            emit(dict(kind="rat_direct_check", err_max_vs_ours=errors(Yd, ref, idx)[0], wall_s=wall))
        else:
            emit(dict(kind="rat_direct_check", error=txt[-500:]))

    ilists = [int(v) for v in opt.get("ilist", "0,1").split(",")]  # RAT's small and large interaction list
    for w, li in [(w, li) for w in (which if rat else []) for li in ilists]:
        if not w.startswith("rat"):
            continue
        dev, prec = ("cpu", "fp64") if w == "rat_cpu" else ("gpu", w.rsplit("_", 1)[1])
        hist = []
        for k in nexp:
            env = dict(os.environ, RAT_NUM_THREADS=str(CPUS))
            txt, rc, wall, gmb = run([rat, prec, inp, f"{work}/r.bin", dev, str(k), "64", str(reps), str(li)], env=env, timeout=4 * budget)
            js = [ln for ln in txt.splitlines() if ln.startswith("{")]
            if rc != 0 or not js or "error" in js[-1]:
                emit(dict(code="rat", device=dev, build=prec, num_exp=k, large_ilist=li, error=f"exit {rc}: {txt[-800:]}"))
                break
            r = json.loads(js[-1])
            e = errors(np.fromfile(f"{work}/r.bin").reshape(N, 3), ref, idx)
            emit(dict(code="rat", device=dev, build=prec, num_exp=k, large_ilist=li, num_refine=64, setup_s=r["setup_s"], first_product_s=r["first_s"],
                      product_s=r["product_s"], peak_rss_mb=r["peak_rss_mb"], gpu_used_mb=gmb if dev == "gpu" else None, err_max=e[0], err_rms=e[1]))  # fmt: skip
            hist.append(e[0])
            if e[0] < 3e-8 or r["setup_s"] + r["product_s"] > budget:
                break
            if len(hist) >= 3 and hist[-1] > 0.7 * min(hist[:-1]):  # the error has stopped falling: a floor
                break
    emit(dict(kind="done", wall_s=time.perf_counter() - T0))


T0 = time.perf_counter()
if __name__ == "__main__":
    main()
