"""Time the compressed 3D model on a flat strip in a perpendicular field ramp, against the research code's
compressed solver (``striation/surfT_img.py``: ``Problem`` + ``run_waveform``) on the same mesh and steps.

    python time_strip.py [nx=32] [ny=192] [steps=20] [old=/path/to/research/repo] [threads=8] [tol=1e-7] [newton=primal|pd] [wave=ramp|ac]

Strip of half-width 1 and length 12 in the research code's units (Kc = 1, Ec = mu0); field ramped at 2 Kc per
unit time in steps of 0.01 (wave=ramp), or one period of a sine of amplitude 0.8 Kc in ``steps`` steps (wave=ac).
Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np

opt = dict(a.split("=", 1) for a in sys.argv[1:])
nx, ny, steps = int(opt.get("nx", 32)), int(opt.get("ny", 192)), int(opt.get("steps", 20))
xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, nx + 1))
ye = np.linspace(-6.0, 6.0, ny + 1)
ac = opt.get("wave", "ramp") == "ac"
t_end = 1.0 if ac else 0.01 * steps
h = (lambda t: 0.8 * np.sin(2 * np.pi * t)) if ac else (lambda t: 2.0 * t)
if opt.get("old"):
    sys.path.insert(0, opt["old"] + "/striation")
    import surfT
    import surfT_img

    t0 = time.perf_counter()
    mesh = surfT.rect_mesh(xe, ye, np.ones(nx, int), 1.0, n_value=25)
    prob = surfT_img.Problem(mesh, [(np.eye(3), np.zeros(3), 1.0)], fixed=[(mesh.bnodes, -1)])
    t1 = time.perf_counter()
    T, hist, st = surfT_img.run_waveform(prob, np.linspace(0.0, t_end, steps + 1), h, (0.0, 0.0, 1.0), newton=opt.get("newton", "primal"))
    t2 = time.perf_counter()
    print(f"old: {len(mesh.t)} triangles, {len(prob.free)} unknowns, setup {t1 - t0:.1f} s, run {t2 - t1:.1f} s, {st}")
    print(f"     dissipated {hist[-1][1]['energy']!r}, max |T| {np.abs(T).max()!r}, matvecs {prob.FM.nmat}")
else:
    from rebco_ai.em3d import MU0, Model3D, rect_mesh
    from rebco_ai.materials.critical_current import KcConst
    from rebco_ai.materials.sheet import PowerLaw

    t0 = time.perf_counter()
    comp = dict(tol=float(opt.get("tol", 1e-7)))
    if "threads" in opt:
        comp["threads"] = int(opt["threads"])
    m = Model3D(rect_mesh(xe, ye), PowerLaw(KcConst(1.0), n=25.0, Ec=MU0), self_term=4, compress=comp)
    m.newton = opt.get("newton", "primal")
    if "always" in opt:
        m.krylov_compressed["always"] = True
    for k in ("floor", "eta_min", "refresh", "drift", "m"):
        if k in opt:
            m.krylov_compressed[k] = type(m.krylov_compressed[k])(float(opt[k]))
    t1 = time.perf_counter()
    out = m.run(lambda t: np.array([0.0, 0.0, MU0 * h(t)]), t_end, record=[t_end], dt_max=t_end / steps, scheme="euler")[-1]
    t2 = time.perf_counter()
    print(f"new: {m.mesh.Ne} triangles, {m.N} unknowns, setup {t1 - t0:.1f} s, run {t2 - t1:.1f} s, {m.stats}, matvecs {m.cop.n_matvec}, {m.cop.megabytes():.0f} MB")
    print(f"     dissipated (in units of mu0) {out['Q'] / MU0!r}, max |T| {np.abs(out['T']).max()!r}")
