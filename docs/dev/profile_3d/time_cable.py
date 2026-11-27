"""Time the endless helical cable of striated tapes (``em3d.cables`` + ``Model3D(compress=...)``) in a transverse
AC field against the research code on the same mesh and steps. Generic dimensions, the research code's units.

    python time_cable.py [nfil=10] [cf=4] [ns=48] [steps=40] [Hm=0.6] [old=/path/to/research/repo]
                         [layers=3] [conn=open] [I0=0]

steps: per period; 1.25 periods are run. layers: tapes per layer, e.g. 3,3 for two layers of opposite helicity
0.1 apart. conn=parallel: the tapes joined at the cable's ends, sharing the transport current I0 sin(2 pi t)
(the research code's ``surfT_pc.StrandProblem`` + ``run_strands``; without it ``surfT_img.Problem`` +
``run_waveform`` on one layer). Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np

opt = dict(a.split("=", 1) for a in sys.argv[1:])
nfil, cf, ns, steps, Hm = int(opt.get("nfil", 10)), int(opt.get("cf", 4)), int(opt.get("ns", 48)), int(opt.get("steps", 40)), float(opt.get("Hm", 0.6))
geo = dict(R=1.5, p=10.0, ntape=3, nfil=nfil, wf=0.19, wg=0.02, cf=cf, cg=1, ns=ns)
RHO_G, NV, K = 5.0, 15.0, 3
t_end = 1.25
counts, conn, I0 = [int(v) for v in opt.get("layers", "3").split(",")], opt.get("conn", "open"), float(opt.get("I0", 0.0))
strands = conn == "parallel" or len(counts) > 1
if opt.get("old") and strands:
    sys.path.insert(0, opt["old"] + "/striation")
    import corcN
    import surfT_pc
    from surfT import SurfaceMesh
    from surfT_img import periodic_images

    t0 = time.perf_counter()
    W = nfil * geo["wf"] + (nfil - 1) * geo["wg"]
    P, T, sc, strand, master, e1, e2 = [], [], [], [], [], [], []
    noff = toff = 0
    for i, nt in enumerate(counts):
        mesh, mst, strd, a1, a2, inf = corcN.corc_layer_mesh(geo["R"] + 0.1 * i, geo["p"], nt, w=W, cf=cf, ns=ns, helicity=1 if i % 2 == 0 else -1, phase=0.37 * i,
                                                             n_value=NV, rho_g=RHO_G, nfil=nfil, wg=geo["wg"], mono=False)  # fmt: skip
        for lst, v in ((P, mesh.p), (T, mesh.t + noff), (sc, mesh.sc), (strand, strd + toff), (master, mst + noff), (e1, a1), (e2, a2)):
            lst.append(v)
        noff += len(mesh.p)
        toff += nt
    mesh = SurfaceMesh(np.vstack(P), np.vstack(T), np.concatenate(sc), RHO_G, NV)
    prob = surfT_pc.StrandProblem(mesh, np.concatenate(master), np.concatenate(strand), np.concatenate(e1), np.concatenate(e2), periodic_images(geo["p"], K), connection=conn)
    t1 = time.perf_counter()
    X, V, hist, st = surfT_pc.run_strands(prob, np.linspace(0.0, t_end, int(round(steps * t_end)) + 1), lambda t: Hm * np.sin(2 * np.pi * t), (1, 0, 0),
                                          I_fun=lambda t: I0 * np.sin(2 * np.pi * t), newton=opt.get("newton", "pd"))  # fmt: skip
    t2 = time.perf_counter()
    print(f"old: {len(mesh.t)} triangles, {prob.nu} unknowns, {conn}, setup {t1 - t0:.1f} s, run {t2 - t1:.1f} s, {st}")
    print(f"     dissipated {hist[-1][1]['energy']!r}, tape currents {prob.strand_currents(X)}")
elif opt.get("old"):
    sys.path.insert(0, opt["old"] + "/striation")
    import cable_mesh
    import surfT_img

    t0 = time.perf_counter()
    mesh, Q, fixed, info = cable_mesh.scsc_cable(rho_g=RHO_G, n_value=NV, **geo)
    prob = surfT_img.Problem(mesh, surfT_img.periodic_images(info["period"], K), Q=Q, fixed=fixed)
    t1 = time.perf_counter()
    T, hist, st = surfT_img.run_waveform(prob, np.linspace(0.0, t_end, int(round(steps * t_end)) + 1), lambda t: Hm * np.sin(2 * np.pi * t), (1, 0, 0))
    t2 = time.perf_counter()
    print(f"old: {len(mesh.t)} triangles, {len(prob.free)} unknowns, setup {t1 - t0:.1f} s, run {t2 - t1:.1f} s, {st}")
    print(f"     dissipated {hist[-1][1]['energy']!r}, max |T| {np.abs(T).max()!r}")
else:
    from rebco_ai.em3d import MU0, Model3D
    from rebco_ai.em3d.cables import helical_layers
    from rebco_ai.linalg.hmat_point import periodic_images
    from rebco_ai.materials.critical_current import KcConst
    from rebco_ai.materials.sheet import Ohmic, PowerLaw

    t0 = time.perf_counter()
    mesh, info = helical_layers(geo["R"], geo["p"], counts, nfil, geo["wf"], geo["wg"], dr=0.1, cf=cf, cg=1, ns=ns, parallel="all" if conn == "parallel" else None)
    laws = {0: PowerLaw(KcConst(1.0), n=NV, Ec=MU0), 1: Ohmic(MU0 * RHO_G)}
    m = Model3D(mesh, laws, images=periodic_images(info["period"], K, axis=2), self_term=4, compress=dict(tol=float(opt.get("tol", 1e-7))))
    m.newton = opt.get("newton", "primal")
    t1 = time.perf_counter()
    r = m.run(lambda t: np.array([MU0 * Hm * np.sin(2 * np.pi * t), 0.0, 0.0]), t_end, record=[t_end], dt_max=1.0 / steps, scheme="euler",
              currents=(lambda t: np.array([I0 * np.sin(2 * np.pi * t)])) if conn == "parallel" else None)[-1]  # fmt: skip
    t2 = time.perf_counter()
    print(f"new: {mesh.Ne} triangles, {m.N} unknowns, setup {t1 - t0:.1f} s, run {t2 - t1:.1f} s, {m.stats}, rejected {m.nrej}, {m.cop.megabytes():.0f} MB")
    print(f"     dissipated (trapezoid, units of mu0) {r['Qtr'] / MU0!r}, max |T| {np.abs(r['T']).max()!r}, tape currents {m.strand_currents(r['x'])}")
