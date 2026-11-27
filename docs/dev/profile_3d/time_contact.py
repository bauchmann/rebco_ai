"""Time the 3D model with contacts (copper strip under two superconducting filaments, non-matching meshes, field
ramp of 10 steps) against the research code's ``surfT_contact.MultiSheet`` + ``ramp_multi`` on the same meshes.

    python time_contact.py [n=4] [old=/path/to/research/repo]

n scales the mesh: copper 8n x 12n cells, each filament 4n x 16n. Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np

opt = dict(a.split("=", 1) for a in sys.argv[1:])
n = int(opt.get("n", 4))
GAP, RHO_CU, RC = 0.05, 2.0, 0.05
xe_cu, ye_cu = np.linspace(-1.0, 1.0, 8 * n + 1), np.linspace(-2.0, 2.0, 12 * n + 1)
xe_f, ye_f = [np.linspace(-1.0, -0.1, 4 * n + 1), np.linspace(0.1, 1.0, 4 * n + 1)], np.linspace(-2.0, 2.0, 16 * n + 1)
lift = lambda p: p + np.array([0.0, 0.0, GAP])
if opt.get("old"):
    sys.path.insert(0, opt["old"] + "/striation")
    import surfT
    import surfT_contact

    t0 = time.perf_counter()
    cu = surfT.rect_mesh(xe_cu, ye_cu, np.zeros(8 * n, int), RHO_CU, n_value=25)
    fil = [surfT.rect_mesh(xe, ye_f, np.ones(4 * n, int), RHO_CU, n_value=25, transform=lift) for xe in xe_f]
    ms = surfT_contact.MultiSheet([cu, *fil], contacts=[(0, 1, RC), (0, 2, RC)])
    t1 = time.perf_counter()
    uf, hist, st = surfT_contact.ramp_multi(ms, Hdot=1.0, h=(0, 0, 1), Hmax=0.4, dH=0.04)
    t2 = time.perf_counter()
    Tn, _, Vn = ms.split(uf)
    print(f"old: {len(ms.U.t)} triangles, unknowns T {ms.nT} psi {ms.npsi} V {ms.nV}, setup {t1 - t0:.1f} s, run {t2 - t1:.1f} s, {st}")
    print(f"     max |T| {np.abs(Tn).max()!r}, max V - min V {np.ptp(Vn)!r}")
else:
    from rebco_ai.em3d import MU0, Model3D, SurfaceMesh, rect_mesh
    from rebco_ai.materials.critical_current import KcConst
    from rebco_ai.materials.sheet import Ohmic, PowerLaw

    t0 = time.perf_counter()
    parts = [rect_mesh(xe_cu, ye_cu), *[rect_mesh(xe, ye_f, transform=lift) for xe in xe_f]]
    off = np.cumsum([0] + [m.N for m in parts])
    mesh = SurfaceMesh(np.vstack([m.p for m in parts]), np.vstack([m.t + o for m, o in zip(parts, off, strict=False)]),
                       region=np.concatenate([np.full(m.Ne, k) for k, m in enumerate(parts)]))  # fmt: skip
    sc = PowerLaw(KcConst(1.0), n=25.0, Ec=MU0)
    m = Model3D(mesh, {0: Ohmic(MU0 * RHO_CU), 1: sc, 2: sc}, contacts=[(0, 1, MU0 * RC), (0, 2, MU0 * RC)], self_term=4,
                compress=dict(tol=float(opt.get("tol", 1e-7))))  # fmt: skip
    if "ordering" in opt:
        m.krylov_compressed["ordering"] = opt["ordering"]
    t1 = time.perf_counter()
    r = m.run(lambda t: np.array([0.0, 0.0, MU0 * t]), 0.4, record=[0.4], dt_max=0.04, scheme="euler")[-1]
    t2 = time.perf_counter()
    print(f"new: {mesh.Ne} triangles, unknowns T {m.nT} psi {m.npsi} V {m.nV}, setup {t1 - t0:.1f} s, run {t2 - t1:.1f} s, {m.stats}, rejected {m.nrej}")
    print(f"     max |T| {np.abs(r['T']).max()!r}, max V - min V {np.ptp(r['potential']) / MU0!r}")
