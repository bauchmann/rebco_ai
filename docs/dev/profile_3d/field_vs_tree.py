"""The field for Kc(B): SheetField's tree code against Project-Rat's MLFMM, same point sources, same node.

    python field_vs_tree.py geom=sheets|pancake n=100000 rat=PATH|auto [cpus=8] [thetas=0.4,0.2,0.1,0.05]
                            [nexp=2,3,4,5,6,7,8] [reps=5] [sample=1000] [which=tree,rat_cpu,rat_gpu_fp32]

What is compared is the far part of ``em3d.field.SheetField.at_centroids``: the Biot-Savart sum of point currents
C_j at the centroids, B_i = sum_{j != i} C_j x (x_i - x_j) / |x_i - x_j|^3, the targets the sources themselves. The
near part (the exact triangle field minus the point, ``g``) is a sparse product and the same with either far part
(docs/dev/MLFMM_FARFIELD.md section 6), so it is left out of both.

  tree   SheetField's own kernels (``_build_tree``, ``_geometry``: set-up; ``_moments`` + ``_tree_eval``: one
         evaluation, as ``at_centroids`` does them), leaf 24, at each opening angle of ``thetas``
  RAT    ``rat_bench`` FIELD B through ``run_rat.sh`` (the build of ``rat_build.sh``), num_exp swept, both
         interaction lists, on the CPU (fp64) and the GPU (fp32)

Errors e_max = max_i |Y_i - R_i| / max_i |R_i| against a direct sum on ``sample`` targets, as in rat_vs_hmat.py.
geom: ``sheets`` -- the centroids of rat_vs_hmat.py's 20 stacked tapes; ``pancake`` -- the centroids of the FiQuS
Pancake3D double pancake (``benchmarks.pancake3d.GEOMETRY``, 40 turns, n_z 4), n_az chosen for n. Currents C:
tangential random vectors times the triangle area (what ``_sources`` hands the tree), so that a tape's current
lies in its plane. Output: $REBCO_OUT/field_vs_tree_<geom>_<n>.jsonl, one JSON line per configuration.
"""

import json
import os
import subprocess
import sys
import tarfile
import time

import numba as nb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rat_vs_hmat import GpuPoll, _exit0, cpu_model, errors

opt = dict(a.split("=", 1) for a in sys.argv[1:])
OUT = os.environ.get("REBCO_OUT", ".")
CPUS = int(opt.get("cpus", os.environ.get("NUMBA_NUM_THREADS", "8")))


def geometry(kind, n, rng):
    """Centroids, areas and unit normals of the triangles of a mesh of about n triangles."""
    if kind == "sheets":
        from rebco_ai.em3d.cables import stack_cable

        nu = max(2, round(np.sqrt(n / (20 * 2 * 10))))
        mesh, _ = stack_cable(20, 4e-3, 3e-4, 40e-3, nz=10 * nu, nu=nu)
        info = dict(tapes=20, nu=nu, nz=10 * nu)
    elif kind == "pancake":
        from rebco_ai.benchmarks.pancake3d import GEOMETRY as G
        from rebco_ai.em3d.mesh import join_meshes
        from rebco_ai.em3d.windings import spiral_winding

        turns, n_z = 40, 4
        n_az = max(8, round(n / (G["pancakes"] * 2 * turns * n_z)))
        pitch = G["t_tape"] + G["t_contact"]
        parts = [spiral_winding(G["r_in"], pitch, turns, G["height"], n_az, n_z, z0=k * (G["height"] + G["gap"]), ccw=(k % 2 == 0))[0] for k in range(G["pancakes"])]
        mesh = join_meshes(parts, regions="part")
        info = dict(turns=turns, n_z=n_z, n_az=n_az, pitch=pitch)
    else:
        raise ValueError(kind)
    v = [mesh.p[mesh.t[:, k]] for k in range(3)]
    nrm = np.cross(v[1] - v[0], v[2] - v[0])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    return np.ascontiguousarray(mesh.cent), np.asarray(mesh.area, float), nrm, info


@nb.njit(parallel=True, cache=True)
def direct_B(X, C, idx):
    out = np.zeros((len(idx), 3))
    for a in nb.prange(len(idx)):
        i = idx[a]
        for j in range(X.shape[0]):
            if j == i:
                continue
            rx, ry, rz = X[i, 0] - X[j, 0], X[i, 1] - X[j, 1], X[i, 2] - X[j, 2]
            r2 = rx * rx + ry * ry + rz * rz
            ir3 = 1.0 / (r2 * np.sqrt(r2))
            out[a, 0] += (C[j, 1] * rz - C[j, 2] * ry) * ir3
            out[a, 1] += (C[j, 2] * rx - C[j, 0] * rz) * ir3
            out[a, 2] += (C[j, 0] * ry - C[j, 1] * rx) * ir3
    return out


def main():
    from rebco_ai.em3d import field as F

    geom, n = opt.get("geom", "sheets"), int(float(opt.get("n", 1e5)))
    reps, ns = int(opt.get("reps", 5)), int(opt.get("sample", 1000))
    thetas = [float(t) for t in opt.get("thetas", "0.4,0.2,0.1,0.05").split(",")]
    nexp = [int(k) for k in opt.get("nexp", "2,3,4,5,6,7,8").split(",")]
    which = opt.get("which", "tree,rat_cpu,rat_gpu_fp32").split(",")
    out = os.path.join(OUT, f"field_vs_tree_{geom}_{n}.jsonl")
    fo = open(out, "w")  # noqa: SIM115  (written through the run)

    def emit(rec):
        rec.update(geom=geom, n=N)
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
        print(json.dumps(rec), flush=True)

    rng = np.random.default_rng(1)
    X, area, nrm, ginfo = geometry(geom, n, rng)
    N = len(X)
    K = rng.standard_normal((N, 3))
    K -= np.sum(K * nrm, axis=1)[:, None] * nrm  # tangential, as a sheet current is
    C = np.ascontiguousarray(area[:, None] * K)
    idx = np.sort(rng.choice(N, min(ns, N), replace=False)).astype(np.int64)
    direct_B(X[:10], C[:10], np.arange(2, dtype=np.int64))
    t0 = time.perf_counter()
    ref = direct_B(X, C, idx)
    t_ref = time.perf_counter() - t0
    d = np.diff(np.sort(X[:, 0]))
    gpu_name = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout.strip() if os.path.exists("/usr/bin/nvidia-smi") else "none"
    emit(dict(kind="info", geometry=ginfo, sample=len(idx), direct_sample_s=t_ref, cpus=CPUS, host=os.uname().nodename, cpu_model=cpu_model(), gpu=gpu_name, min_dx=float(d[d > 0].min())))

    # ---- the tree, as SheetField uses it
    if "tree" in which:
        tsrc = np.arange(N)
        for th in thetas:
            t0 = time.perf_counter()
            perm, st, en, kids = F._build_tree(X, 24)
            Yp = np.ascontiguousarray(X[perm])
            pself = tsrc[perm]
            cen, rad = np.zeros((len(st), 3)), np.zeros(len(st))
            F._geometry(Yp, st, en, cen, rad)
            J0, J1 = np.zeros((len(st), 3)), np.zeros((len(st), 3, 3))
            t_setup = time.perf_counter() - t0
            Cp = np.ascontiguousarray(C[perm])
            F._moments(Yp, Cp, st, en, cen, J0, J1)
            B = F._tree_eval(X, tsrc, Yp, Cp, pself, st, en, kids, cen, rad, J0, J1, th)  # first call: compiled code from the cache, threads started
            t0 = time.perf_counter()
            for _ in range(reps):
                Cp = np.ascontiguousarray(C[perm])
                F._moments(Yp, Cp, st, en, cen, J0, J1)
                B = F._tree_eval(X, tsrc, Yp, Cp, pself, st, en, kids, cen, rad, J0, J1, th)
            t_ev = (time.perf_counter() - t0) / reps
            e = errors(B, ref, idx)
            emit(dict(code="tree", device="cpu", theta=th, setup_s=t_setup, product_s=t_ev, err_max=e[0], err_rms=e[1], nodes=len(st)))

    # ---- RAT
    if not any(w.startswith("rat") for w in which):
        return
    tgz = opt.get("rat", "auto")
    if tgz == "auto":
        import glob

        ok = [d_ for d_ in sorted(glob.glob(opt.get("box", "/eos/user/r/rebcoai/rebco_ai_jobs") + "/results/*_rat_build_*")) if os.path.exists(d_ + "/rat_build.tgz") and _exit0(d_)]
        tgz = ok[-1] + "/rat_build.tgz"
    work = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"fvt_{os.getpid()}")
    os.makedirs(work, exist_ok=True)
    with tarfile.open(tgz) as tf:
        tf.extractall(work)  # our own build archive, made by rat_build.sh
    rat = os.path.join(work, "prefix", "run_rat.sh")
    emit(dict(kind="rat_build", archive=tgz))
    inp = os.path.join(work, "in.bin")
    with open(inp, "wb") as f:
        f.write(np.int64(N).tobytes())
        f.write(np.ascontiguousarray(X).tobytes())
        f.write(C.tobytes())
    env = dict(os.environ, RAT_NUM_THREADS=str(CPUS))
    if N <= 300_000:
        p = subprocess.run([rat, "fp64", inp, f"{work}/d.bin", "direct", "0", "0", "0", "-1", "0", "B"], capture_output=True, text=True, env=env, check=False)
        if p.returncode == 0:
            Yd = np.fromfile(f"{work}/d.bin").reshape(N, 3)
            r = np.sum(Yd[idx] * ref) / np.sum(ref * ref)  # the factor between the two, if the units differ
            emit(dict(kind="rat_direct_check", err_max_vs_ours=errors(Yd, ref, idx)[0], factor=float(r)))
        else:
            emit(dict(kind="rat_direct_check", error=(p.stdout + p.stderr)[-500:]))
    for w in which:
        if not w.startswith("rat"):
            continue
        dev, prec = ("cpu", "fp64") if w == "rat_cpu" else ("gpu", w.rsplit("_", 1)[1])
        for li in (0, 1):
            for k in nexp:
                with GpuPoll() as gp:
                    p = subprocess.run([rat, prec, inp, f"{work}/r.bin", dev, str(k), "64", str(reps), str(li), "0", "B"], capture_output=True, text=True, env=env, check=False)
                js = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
                if p.returncode != 0 or not js or "error" in js[-1]:
                    emit(dict(code="rat", device=dev, build=prec, num_exp=k, large_ilist=li, error=(p.stdout + p.stderr)[-600:]))
                    break
                r = json.loads(js[-1])
                e = errors(np.fromfile(f"{work}/r.bin").reshape(N, 3), ref, idx)
                emit(dict(code="rat", device=dev, build=prec, num_exp=k, large_ilist=li, setup_s=r["setup_s"], first_product_s=r["first_s"], product_s=r["product_s"],
                          peak_rss_mb=r["peak_rss_mb"], gpu_used_mb=(gp.peak - gp.base) if (dev == "gpu" and gp.peak) else None, err_max=e[0], err_rms=e[1]))  # fmt: skip
                if e[0] < 1e-6:
                    break
    fo.close()


if __name__ == "__main__":
    main()
