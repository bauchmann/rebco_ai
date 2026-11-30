"""Time the compressed path (``Model2D(compress=...)``) on the 14 T block-coil benchmark, first part of its
first ramp at 20.6 A/s in steps of 10 s, nonlinear yoke, Kc(B).

    python time_compress.py [lines=3] [ne=20] [T=100] [tol=1e-7] [leaf=64] [eta=1.5] [threads=default] [dense=1] [picard=1] [sheet_modes=0]
                            [pc=hlu] [pc_tol=1e-3] [pc_leaf=128] [engine=compiled|python]
    python time_compress.py old=/path/to/research/repo [lines=3] [ne=20] [T=100] [tol=1e-7]

dense=1: this code's dense path, where it fits (the reference for the result).
picard=1: Kc(B) lagged (three fixed-point passes per step) instead of in the Newton Jacobian: the only mode the
research code's compressed path has, so the like-for-like comparison.
sheet_modes=0: the near-field preconditioner alone.
pc=hlu: the hierarchical factorisation of the whole of M as preconditioner (``linalg.hodlr``); without it the
near-field LU at every size (not the model's default, which is "hlu" from 10 000 unknowns).
engine=python: the H-matrices of M, Bxo, Byo as before 0.XX.0 (one per image term, Python ACA on numpy kernels);
compiled (default): one per operator holding all images, compiled entries and ACA (``em2d.hmat2d``).
old=: the research code (sc2d), compressed, same mesh, yoke mesh from its own gmsh call (h 4 mm / 16 mm).
Results: docs/dev/PERFORMANCE.md.
"""

import resource
import sys
import time

import numpy as np

opt = dict(a.split("=", 1) for a in sys.argv[1:])
old = opt.get("old")
nl, ne, T = int(opt.get("lines", 3)), int(opt.get("ne", 20)), float(opt.get("T", 100.0))
comp = None if opt.get("dense") else dict(tol=float(opt.get("tol", 1e-7)), leaf=int(opt.get("leaf", 64)), **({"eta": float(opt["eta"])} if "eta" in opt else {}))
t0 = time.perf_counter()
if old:
    sys.path.insert(0, old)
    import functools

    from sc2d import model as old_model
    from sc2d.models import hts14

    hts14.Model2D = functools.partial(old_model.Model2D, compress=comp)
    m = hts14.build(n_lines=nl, ne=ne, grade=0.78, circuit="parallel", h_hole=4e-3, h_outer=16e-3)
else:
    from rebco_ai.benchmarks import hts14

    if comp is not None:
        if "threads" in opt:  # otherwise the default, ``linalg.threads.default_threads()`` (since 0.XX.0; 1 before)
            comp["threads"] = int(opt["threads"])
        # "near" unless asked: the rows of PERFORMANCE.md without pc= are the near-field LU at every size (the model's
        # own default is "hlu" from 10 000 unknowns since D31)
        if "engine" in opt:
            comp["engine"] = opt["engine"]
        comp.update(pc=opt.get("pc", "near"), **{k: (float if k == "pc_tol" else int)(opt[k]) for k in ("pc_tol", "pc_leaf") if k in opt})
    m = hts14.build(n_lines=nl, ne=ne, compress=comp)
    if opt.get("picard"):
        m.jc_newton = False
    if "sheet_modes" in opt:
        m.krylov_compressed["sheet_modes"] = bool(int(opt["sheet_modes"]))
t_setup = time.perf_counter() - t0
rss_setup = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9 / (1 if sys.platform == "darwin" else 1e-3)
t0 = time.perf_counter()
out = m.run(lambda t: np.array([20.6 * t]), T, record=[T], dt_max=10.0, dt_plateau=(10.0, 1.0), kappa_iters=3, scheme="euler")
t_run = time.perf_counter() - t0
Cn = out[-1]["C"]
print(f"{'old' if old else 'new'} {opt}: N {m.N}, setup {t_setup:.1f} s, run {t_run:.1f} s, steps {m.nsteps}, rejected {m.nrej}, "
      f"peak memory after set-up {rss_setup:.2f} GB, at the end {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9 / (1 if sys.platform == 'darwin' else 1e-3):.2f} GB")
print(f"    Q {out[-1]['Q']!r} J/m, Qtr {out[-1]['Qtr']!r}, B1 {Cn[0].real!r} T, b3 {1e4 * Cn[2].real / Cn[0].real!r}")
if old:
    print(f"    GMRES {getattr(m, 'n_gmres', 0)}, failures {getattr(m, 'n_gmres_fail', 0)}, sparse LU {getattr(m, 'n_factor', 0)}")
else:
    print("   ", {k: v for k, v in m.stats.items() if v})
    if comp is not None:
        print("   ", m.M.info(), "sheet modes", m._sheet_modes())
        if hasattr(m.Bxo, "info"):
            print("    Bxo", m.Bxo.info(), "Byo", m.Byo.info())
        if m._hodlr is not None:
            print("   ", m._hodlr.info())
