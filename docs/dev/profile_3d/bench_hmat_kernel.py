"""The H-matrix product kernel before and after the 2026-11-30 restructuring, in one process, and the float32
factors (D40). PERFORMANCE.md "H-matrix product kernel".

    python bench_hmat_kernel.py [N=10000,100000] [reps=7] [threads=1,4,8]

Geometry as the runtime audit's ``bench_kernel.py``: N points on 20 tapes 0.3 mm apart, 4 mm wide, tol 1e-5 (the
sheets' far field, D37). For each N, column count nd (1, 3) and thread count: the kernel as it was (``_old_*``, a
verbatim copy of ``linalg/hmat.py`` at 31dcda3), the new kernel on float64 factors, and on the same factors
rounded to float32. Wall time is the median of ``reps`` products after one warm-up. Errors: the new kernel against
the old (float64, max-abs relative to the largest entry); float32 against float64 (same); and both against the
exact kernel 1/r on 300 rows (the ACA error that float32 must stay well inside).

Writes ``bench_hmat_kernel.json`` into $REBCO_OUT (or the working directory).
"""

import json
import os
import platform
import sys
import time

import numba as nb
import numpy as np

from rebco_ai.linalg import hmat
from rebco_ai.linalg.hmat_point import PointHMatrix
from rebco_ai.linalg.threads import default_threads, physical_cores


# ------------------------------------------------------------------ the kernel as it was (hmat.py at 31dcda3)
@nb.njit(cache=True, fastmath=True)
def _old_blocks(Y, Xin, nd, b0, b1, step, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax):
    tmp = np.empty(max(kmax, 1) * nd)
    for b in range(b0, b1, step):
        rs, re, cs, ce, k, uo, vo = lr_rs[b], lr_re[b], lr_cs[b], lr_ce[b], lr_k[b], lr_uo[b], lr_vo[b]
        m = re - rs
        nn = ce - cs
        for q in range(k * nd):
            tmp[q] = 0.0
        for j in range(nn):
            for q in range(k):
                v = Vf[vo + j * k + q]
                for d in range(nd):
                    tmp[q * nd + d] += v * Xin[cs + j, d]
        for i in range(m):
            for q in range(k):
                u = Uf[uo + i * k + q]
                for d in range(nd):
                    Y[rs + i, d] += u * tmp[q * nd + d]
        if lr_tr[b]:
            for q in range(k * nd):
                tmp[q] = 0.0
            for i in range(m):
                for q in range(k):
                    u = Uf[uo + i * k + q]
                    for d in range(nd):
                        tmp[q * nd + d] += u * Xin[rs + i, d]
            for j in range(nn):
                for q in range(k):
                    v = Vf[vo + j * k + q]
                    for d in range(nd):
                        Y[cs + j, d] += v * tmp[q * nd + d]


@nb.njit(cache=True, fastmath=True)
def _old_dense(Y, Xin, nd, b0, b1, step, dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df):
    for b in range(b0, b1, step):
        rs, re, cs, ce, do = dn_rs[b], dn_re[b], dn_cs[b], dn_ce[b], dn_do[b]
        m = re - rs
        nn = ce - cs
        for i in range(m):
            for j in range(nn):
                kv = Df[do + i * nn + j]
                for d in range(nd):
                    Y[rs + i, d] += kv * Xin[cs + j, d]
        if dn_tr[b]:
            for i in range(m):
                for j in range(nn):
                    kv = Df[do + i * nn + j]
                    for d in range(nd):
                        Y[cs + j, d] += kv * Xin[rs + i, d]


@nb.njit(cache=True, fastmath=True)
def _old_matvec_serial(N, Xin, nd, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax,
                       dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df):  # fmt: skip
    Y = np.zeros((N, nd))
    _old_blocks(Y, Xin, nd, 0, len(lr_rs), 1, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax)
    _old_dense(Y, Xin, nd, 0, len(dn_rs), 1, dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df)
    return Y


@nb.njit(parallel=True, cache=True, fastmath=True)
def _old_matvec_threads(N, Xin, nd, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax,
                        dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df, nchunk):  # fmt: skip
    Yp = np.zeros((nchunk, N, nd))
    for c in nb.prange(nchunk):
        _old_blocks(Yp[c], Xin, nd, c, len(lr_rs), nchunk, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax)
        _old_dense(Yp[c], Xin, nd, c, len(dn_rs), nchunk, dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df)
    out = np.zeros((N, nd))
    for c in range(nchunk):
        out += Yp[c]
    return out


# ------------------------------------------------------------------
def points(N, rng):
    nt = 20
    per = N // nt
    L = per / 40 * 0.1e-3 * 4
    return np.column_stack([rng.uniform(0, 4e-3, N), np.repeat(np.arange(nt) * 0.3e-3, per)[:N], rng.uniform(0, L, N)])


def timed(f, reps):
    f()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main():
    opt = dict(a.split("=", 1) for a in sys.argv[1:])
    Ns = [int(float(x)) for x in opt.get("N", "10000,100000").split(",")]
    reps = int(opt.get("reps", 7))
    ths = [int(x) for x in opt.get("threads", "1,4,8").split(",")]
    out = dict(machine=platform.machine(), processor=platform.processor(), python=platform.python_version(), numba=nb.__version__,
               numba_threads=nb.get_num_threads(), physical_cores=physical_cores(), default_threads=default_threads(), rows=[])  # fmt: skip
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    rng = np.random.default_rng(0)
    for N in Ns:
        X = points(N, rng)
        t0 = time.perf_counter()
        H = PointHMatrix(X, tol=1e-5, far_dtype="float64")
        t_set = time.perf_counter() - t0
        Uf32, Vf32 = H.Uf.astype(np.float32), H.Vf.astype(np.float32)
        info = dict(N=N, setup_s=round(t_set, 2), factor_entries=H.storage, dense_entries=H.dense_entries, MB64=H.nbytes / 1e6,
                    MB32=(Uf32.nbytes + Vf32.nbytes + H.Df.nbytes) / 1e6, low_rank_blocks=H.nlr, stored_blocks=H.ndn, mean_rank=float(H.ranks.mean()))  # fmt: skip
        print(json.dumps(info), flush=True)
        rows = rng.choice(N, 300, replace=False)
        for nd in (1, 3):
            Q = rng.standard_normal((N, nd))
            Qp = np.ascontiguousarray(Q[H.perm])
            a64 = (N, Qp, nd, *H.lr, H.lr_tr, H.Uf, H.Vf, H.kmax, *H.dn, H.dn_tr, H.Df)
            a32 = (N, Qp, nd, *H.lr, H.lr_tr, Uf32, Vf32, H.kmax, *H.dn, H.dn_tr, H.Df)
            ref = _old_matvec_serial(*a64)
            scale = np.abs(ref).max()
            # the exact kernel on 300 rows (zero on the diagonal, as the stored near blocks)
            exact = np.empty((len(rows), nd))
            for q, i in enumerate(rows):
                d = np.linalg.norm(X - X[i], axis=1)
                d[i] = np.inf
                exact[q] = (1.0 / d) @ Q
            y64 = H.apply(Q)[rows]
            Hy32 = hmat._matvec_serial(*a32)[H.iperm][rows]
            acc = dict(err_hmat64_vs_exact=float(np.abs(y64 - exact).max() / np.abs(exact).max()),
                       err_hmat32_vs_exact=float(np.abs(Hy32 - exact).max() / np.abs(exact).max()),
                       rel2_hmat64_vs_exact=float(np.linalg.norm(y64 - exact) / np.linalg.norm(exact)),
                       rel2_hmat32_vs_exact=float(np.linalg.norm(Hy32 - exact) / np.linalg.norm(exact)))  # fmt: skip
            for th in ths:
                nb.set_num_threads(min(th, nb.config.NUMBA_NUM_THREADS))
                if th == 1:
                    f_old, f_new, f_32 = (lambda a=a64: _old_matvec_serial(*a)), (lambda a=a64: hmat._matvec_serial(*a)), (lambda a=a32: hmat._matvec_serial(*a))
                else:
                    f_old = lambda th=th, a=a64: _old_matvec_threads(*a, th)
                    f_new = lambda th=th, a=a64: hmat._matvec_threads(*a, th)
                    f_32 = lambda th=th, a=a32: hmat._matvec_threads(*a, th)
                y_new, y_32 = f_new(), f_32()
                r = dict(N=N, nd=nd, threads=th, old_ms=1e3 * timed(f_old, reps), new_ms=1e3 * timed(f_new, reps), new32_ms=1e3 * timed(f_32, reps),
                         err_new_vs_old=float(np.abs(y_new - ref).max() / scale), err_32_vs_64=float(np.abs(y_32 - y_new).max() / scale),
                         rel2_32_vs_64=float(np.linalg.norm(y_32 - y_new) / np.linalg.norm(y_new)), **acc)  # fmt: skip
                r["speedup"] = r["old_ms"] / r["new_ms"]
                r["speedup32"] = r["old_ms"] / r["new32_ms"]
                gb = (H.nbytes) / 1e9
                r["GBps_new"] = gb / (r["new_ms"] / 1e3)
                out["rows"].append(r)
                print(json.dumps(r), flush=True)
        out.setdefault("operators", []).append(info)
        del H
    nb.set_num_threads(nb.config.NUMBA_NUM_THREADS)
    dest = os.path.join(os.environ.get("REBCO_OUT", "."), "bench_hmat_kernel.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", dest)


if __name__ == "__main__":
    main()
