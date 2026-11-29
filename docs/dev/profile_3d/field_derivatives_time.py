"""Timings of ``em3d.derivatives``: the direct sum against the multipole tree (PERFORMANCE.md, "The field's
derivatives at points").

    NUMBA_NUM_THREADS=6 python field_derivatives_time.py [n=71] [points=1000] [orders=0,4,8] [tol=1e-6] [direct=1] [p=16] [leaf=16] [relative_to=value]

A sphere of 20 n^2 flat triangles with the surface current of a uniform magnetisation (n = 71: 100 820 triangles),
points at random between 1.1 and 3 radii from its centre. Each method is called once on two points first, so that
compilation is not timed. The tree is compared with the direct sum where that was run.
"""

import sys
import time
import warnings

import numba
import numpy as np
from field_derivatives_convergence import icosphere

from rebco_ai.em3d import derivatives as dv

warnings.simplefilter("ignore")
opt = dict(n=71, points=1000, orders="0,4,8", tol=1e-6, direct=1, p=16, leaf=16, relative_to="value")
for a in sys.argv[1:]:
    k, v = a.split("=")
    opt[k] = type(opt[k])(v)
pts, f = icosphere(opt["n"])
v = pts[f]
nrm = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
nrm /= np.linalg.norm(nrm, axis=1)[:, None]
src = dv.Sources().add_triangles(v, np.cross([0, 0, 1.0], nrm))
h = np.linalg.norm(v - np.roll(v, 1, axis=1), axis=2).max(axis=1).mean()
rng = np.random.default_rng(0)
X = rng.normal(size=(opt["points"], 3))
X *= (rng.uniform(1.1, 3.0, size=len(X)) / np.linalg.norm(X, axis=1))[:, None]
print(f"{len(f)} triangles (h = {h:.4f} R), {len(X)} points, tol {opt['tol']:g}, {numba.get_num_threads()} threads")
tree = dict(p=opt["p"], leaf=opt["leaf"])
for order in [int(o) for o in opt["orders"].split(",")]:
    kw = dict(order=order, tol=opt["tol"], guard=0.0, relative_to=opt["relative_to"])
    dv.field_derivatives(src, X[:2], method="tree", tree=dict(p=opt["p"], leaf=4096), **kw)
    t0 = time.time()
    rt = dv.field_derivatives(src, X, method="tree", tree=tree, **kw)
    tt = time.time() - t0
    i = rt.info
    line = (f"order {order}: tree {tt:7.2f} s (set-up {i['tree']['setup_s']:.2f}, {1e3 * i['tree']['evaluation_s'] / len(X):.3f} ms per point, {i['tree']['megabytes']:.0f} MB, "
            f"{i['tree']['cells_per_point']:.0f} cells and {i['tree']['elements_per_point']:.0f} elements per point evaluation, {i['point_evaluations'] / len(X):.2f} evaluations per point)")
    if opt["direct"]:
        dv.field_derivatives(src, X[:2], **kw)
        t0 = time.time()
        rd = dv.field_derivatives(src, X, **kw)
        td = time.time() - t0
        err = [np.max(np.abs(rt.coef[:, :, k * k : (k + 1) ** 2] - rd.coef[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2)) / np.abs(rd.coef[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2))) for k in range(order + 1)]
        ok = rd.near >= order
        errg = np.max(np.abs(rt.coef[ok][:, :, order * order :] - rd.coef[ok][:, :, order * order :]).max(axis=(1, 2)) / np.abs(rd.coef[ok][:, :, order * order :]).max(axis=(1, 2)))
        nt = [int((rt.valid[:, k] & ~(rt.error_bound[:, k] <= opt["tol"])).sum()) for k in range(order + 1)]
        line += (f"; direct {td:7.2f} s ({1e3 * td / len(X):.2f} ms per point, {1e6 * td * numba.get_num_threads() / rd.info['point_evaluations'] / len(f):.2f} core-us per pair); tolerance not reached {sum(nt)}; "
                 f"tree against direct: order 0 {err[0]:.1e}, order {order} {err[-1]:.1e} ({errg:.1e} over the {int(ok.sum())} points the default guard gives)")
    print(line, flush=True)
