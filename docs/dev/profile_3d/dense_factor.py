"""Dense LAPACK against SuperLU for the near-field factorisations (``linalg.factor``).

    python dense_factor.py sweep [n=1000,2000,4000,8000] [fill=0.005,0.01,0.02,0.05,0.1,0.2,0.4]
    python dense_factor.py capture <driver.py> [driver arguments ...]

sweep: synthetic near fields (points in a flat box, coupled within a radius chosen for the density, values 1/(r + h)
plus a dominant diagonal: SPD), timed with SuperLU as ``Model3D`` calls it (MMD_AT_PLUS_A, partial pivoting), with
the symmetric no-pivoting variant (``volume._spd_factor``), and dense LU and Cholesky. The crossover in nnz / n^2 is
``linalg.factor.DENSE_FRACTION``.
capture: runs a driver and times the first ``K=3`` matrices that ``factorize`` receives in ``em3d.model`` and
``em3d.volume`` both ways (the caller's own sparse route and the dense one), with a solve each and their agreement.
The run itself proceeds with whatever ``REBCO_AI_DENSE_FACTOR`` selects. Results: ../PERFORMANCE.md.
"""

import os
import runpy
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from rebco_ai.linalg import factor as F


def tm(f, rep=1):
    best = np.inf
    for _ in range(rep):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    return best, out


def synthetic(n, fill, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 3)) * np.array([1.0, 1.0, 0.05])  # a flat region, as a tape stack
    vol = 0.05
    r = (fill * vol * 3.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    for _ in range(30):  # the radius that gives the density
        D = cKDTree(X).sparse_distance_matrix(cKDTree(X), r, output_type="coo_matrix")
        got = (D.nnz + n) / float(n * n)
        if abs(got / fill - 1.0) < 0.05:
            break
        r *= (fill / got) ** (1.0 / 3.0)
    A = sp.coo_matrix((1.0 / (D.data + 0.01 * r), (D.row, D.col)), shape=(n, n)).tocsr()
    A = A + sp.diags(np.asarray(abs(A).sum(axis=1)).ravel() + 1.0)
    return A.tocsc()


def sweep(ns, fills):
    print(f"threads: {os.environ.get('OPENBLAS_NUM_THREADS', '?')} (OpenBLAS), {os.cpu_count()} cpus")
    print(f"{'n':>6} {'nnz/n2':>7} {'fill(LU)':>8} {'splu':>8} {'splu sym':>8} {'dense LU':>8} {'chol+inv':>8} {'solve sp':>8} {'solve LU':>8} {'solv inv':>8}  splu/(chol+inv)")
    for n in ns:
        for fl in fills:
            one(n, fl)


def one(n, fl):
    A = synthetic(n, fl)
    ts, lu = tm(lambda: spla.splu(A, permc_spec="MMD_AT_PLUS_A"))
    sc = 1.0 / np.sqrt(A.diagonal())
    As = (sp.diags(sc) @ A @ sp.diags(sc)).tocsc()
    tsy, _ = tm(lambda: spla.splu(As, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)))
    tl, dl = tm(lambda: F.DenseFactor(A), 2)
    tc, dc = tm(lambda: F.DenseFactor(A, spd=True), 2)
    ti, _ = tm(dc._invert)
    tc += ti  # the factor as a preconditioner uses it: inverted
    b = np.ones(n)
    tss, _ = tm(lambda: lu.solve(b), 5)
    tsl, _ = tm(lambda: dl.solve(b), 5)
    dc.solve(b)
    tsi, _ = tm(lambda: dc.solve(b), 5)
    print(f"{n:6d} {A.nnz / n / n:7.3f} {(lu.L.nnz + lu.U.nnz) / n / n:8.3f} {ts:8.3f} {tsy:8.3f} {tl:8.3f} {tc:8.3f} {tss * 1e3:7.2f}m {tsl * 1e3:7.2f}m {tsi * 1e3:7.2f}m   {ts / tc:6.2f}",
          flush=True)  # fmt: skip


def capture(argv, K=3):
    import rebco_ai.em3d.model as m3
    import rebco_ai.em3d.volume as v3

    rec = []

    def wrap(orig):
        def factorize(A, sparse=None, spd=False):
            n = A.shape[0]
            if len(rec) < K and 8.0 * n * n > 4e9:  # too large to be densified here: its density only
                rec.append(dict(n=n, dens=A.nnz / n / n, big=True))
            elif len(rec) < K:
                b = np.random.default_rng(1).standard_normal(n)
                t_sp, fs = tm(sparse if sparse is not None else (lambda: spla.splu(sp.csc_matrix(A))))
                t_lu, fl = tm(lambda: F.DenseFactor(A))
                t_ch, fc = tm(lambda: F.DenseFactor(A, spd=spd and F._symmetric(A)))
                xs, xl, xc = fs.solve(b), fl.solve(b), fc.solve(b)
                s_sp, _ = tm(lambda: fs.solve(b), 5)
                s_lu, _ = tm(lambda: fl.solve(b), 3)
                t_inv, _ = tm(fc._invert)
                s_inv, _ = tm(lambda: fc.solve(b), 5)
                dinv = np.linalg.norm(fc.solve(b) - xc) / np.linalg.norm(xc)
                fw, nz = F.factor_work(fs) if hasattr(fs, "L") else (np.nan, np.nan)
                rec.append(dict(n=n, dens=A.nnz / n / n, fill=nz / n / n, sp=t_sp, lu=t_lu, ch=t_ch, kind=fc.kind, s_sp=s_sp, s_lu=s_lu, inv=t_inv, s_inv=s_inv, dinv=dinv,
                                work=fw, dlu=np.linalg.norm(xl - xs) / np.linalg.norm(xl), dch=np.linalg.norm(xc - xl) / np.linalg.norm(xl)))  # fmt: skip
            return orig(A, sparse, spd)

        return factorize

    m3.factorize = wrap(m3.factorize)
    v3.factorize = wrap(v3.factorize)
    sys.argv = argv
    t = time.perf_counter()
    runpy.run_path(argv[0], run_name="__main__")
    print(f"run (REBCO_AI_DENSE_FACTOR={os.environ.get('REBCO_AI_DENSE_FACTOR', 'auto')}) {time.perf_counter() - t:.1f} s including the {len(rec)} timed captures")
    for r in rec:
        if r.get("big"):
            print(f"n={r['n']} nnz/n^2={r['dens']:.2e}: too large for the dense route")
            continue
        print(f"n={r['n']} nnz/n^2={r['dens']:.3f}, SuperLU fill {r['fill']:.3f} of n^2, its counted work {r['work'] / r['n'] ** 3 * 3:.3f} n^3/3: "
              f"sparse {r['sp']:.3f} s, dense LU {r['lu']:.3f} s, dense {r['kind']} {r['ch']:.3f} s + inverse {r['inv']:.3f} s; solve sparse {r['s_sp'] * 1e3:.2f} ms, "
              f"dense LU {r['s_lu'] * 1e3:.2f} ms, with the inverse {r['s_inv'] * 1e3:.2f} ms; |x_LU - x_sparse|/|x| {r['dlu']:.1e}, |x_{r['kind']} - x_LU|/|x| {r['dch']:.1e}, "
              f"inverse against factor {r['dinv']:.1e}")  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] == "sweep":
        opt = dict(a.split("=", 1) for a in sys.argv[2:])
        sweep([int(x) for x in opt.get("n", "1000,2000,4000,8000").split(",")], [float(x) for x in opt.get("fill", "0.005,0.01,0.02,0.05,0.1,0.2,0.4").split(",")])
    else:
        capture(sys.argv[2:])
