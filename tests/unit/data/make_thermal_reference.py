"""Regenerate thermal_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private, striation/heatfem.py,
heat_iface.py, heatmat.py): 2D heat conduction, Cartesian and axisymmetric, with every ingredient at once.

    python make_thermal_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-26 (macOS arm64, numpy 2.5 with Accelerate, scipy 1.18).

The case: two rectangular blocks on non-matching meshes side by side, joined across 150 um of Kapton (an
edge-to-edge interface, as a law and resolved by 3 sub-layers); block A copper with a tape (line elements)
along one side sharing its nodes; block B an anisotropic layup (copper and stainless steel); a temperature-dependent link between two
nodes; convective cooling with h(T) on B's far side; A's lower edge held at a temperature that rises; a heat
load in part of A. Meshes are stored in the file, so the test does not depend on rebuilding them identically.

The axisymmetric cases use the old code's ``axi_width``, which is WRONG: it divides each pair's int r by the
total overlap length instead of the pair's own, so every footprint is too small by (pair length / total
length), 16 times here. The widths it returned are stored and the new test passes them in explicitly; that
checks the solver with per-pair widths, not the widths. The right ones are tested on their own.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1] + "/striation")
import heat_iface as HI
import heatfem as HF
import heatmat as HM

L = lambda a: np.asarray(a, float).tolist()
Li = lambda a: np.asarray(a, int).tolist()
ref = {}


def rect(x0, x1, y0, y1, nx, ny, off=0):
    x, y = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    p = np.column_stack([X.ravel(), Y.ravel()])
    idx = lambda i, j: i * (ny + 1) + j + off
    tri = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tri += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    ed = dict(x0=[[idx(0, j), idx(0, j + 1)] for j in range(ny)], x1=[[idx(nx, j), idx(nx, j + 1)] for j in range(ny)],
              y0=[[idx(i, 0), idx(i + 1, 0)] for i in range(nx)], y1=[[idx(i, ny), idx(i + 1, ny)] for i in range(nx)])
    return p, np.array(tri), {k: np.array(v) for k, v in ed.items()}


def case(axisym, n_layer, r0):
    """coordinates (x, y), or (z, r) with r0 added to the second"""
    pA, tA, eA = rect(0.0, 4e-3, r0, r0 + 10e-3, 6, 10)
    pB, tB, eB = rect(4.15e-3, 8.15e-3, r0 + 2e-3, r0 + 14e-3, 5, 13, off=len(pA))
    p = np.vstack([pA, pB])
    cu, steel, kap = HM.Copper(100.0), HM.SS316(), HM.Kapton()
    lay = HM.Layup([(20e-6, cu), (50e-6, steel)])        # not Hastelloy: its k was replaced in the new code (0.4.0)
    tape = eA["x0"]                                               # a tape along A's left side, sharing its nodes
    blocks = [HF.Block(tA, cu, axisym=axisym, name="A"),
              HF.Block(tB, lay, axis=np.tile([1.0, 0.0, 0.0], (len(tB), 1)), axisym=axisym, name="B"),
              HF.Block(tape, cu, weight=50e-6, axisym=axisym, name="tape")]
    pr = HI.edge_edge(np.column_stack([p, np.zeros(len(p))]), eA["x1"], eB["x0"], gap=0.5e-3)
    width = HI.axi_width(pr, p) if axisym else 1.0
    f = HI.Interface(pr, layer=(150e-6, kap), width=width, n_layer=n_layer, R_extra=lambda T: 1e-5 / np.maximum(T, 1.0))
    i_link, j_link = np.array([3]), np.array([len(pA) + 40])
    links = HF.Links(i_link, j_link, lambda Tm: 2e-3 * Tm)
    # cooled side of B: lumped areas, exact shares in axisymmetry (2 pi L (2 r_i + r_j) / 6)
    ed = eB["x1"]
    Le = np.linalg.norm(p[ed[:, 1]] - p[ed[:, 0]], axis=1)
    if axisym:
        r = p[ed, 1]
        a = 2 * np.pi * Le[:, None] * (r + r.sum(axis=1)[:, None]) / 6.0
    else:
        a = np.repeat(0.5 * Le[:, None], 2, axis=1)
    rn, inv = np.unique(ed, return_inverse=True)
    area = np.bincount(inv.ravel(), weights=a.ravel(), minlength=len(rn))
    robin = HF.Robin(rn, area, lambda T: 300.0 * T / 4.2, 4.2)
    m = HF.HeatModel(p, blocks, links=[links], robin=[robin], interfaces=[f])
    fixed = np.unique(eA["y0"])
    bA = m.blocks[0]
    cen = p[tA].mean(axis=1)
    Pe = np.where((cen[:, 1] > r0 + 6e-3) & (cen[:, 0] < 2e-3), 4e6, 0.0) * bA.vol       # W/m^3 in a corner of A
    F = bA.load(Pe, m.N)
    T = np.full(m.N, 4.2)
    steps, t, dt = [], 0.0, 2e-4
    for k in range(12):
        t += dt
        T, info = m.step(T, dt, F=F, fixed=fixed, T_fixed=np.full(len(fixed), 4.2 + 300.0 * t))
        steps.append(dict(t=t, dt=dt, T=L(T), book={kk: float(v) for kk, v in info["book"].items()}, newton=int(info["newton"])))
        dt *= 1.5
    Tu = np.full(m.N, 17.0)
    return dict(p=L(p), tA=Li(tA), tB=Li(tB), tape=Li(tape), eA_x1=Li(eA["x1"]), eB_x0=Li(eB["x0"]), eB_x1=Li(ed), fixed=Li(fixed),
                link=[int(i_link[0]), int(j_link[0])], robin_nodes=Li(rn), robin_area=L(area), F=L(F), steps=steps,
                energy={kk: float(v) for kk, v in m.energy.items()}, N=int(m.N), N_given=int(m.N_given), volume=float(m.volume()),
                iface_measure=float(pr["measure"]), iface_area=float(np.sum(f.area)), width=L(np.broadcast_to(width, (len(pr["na"]),))),
                K_uniform_17K=L(m.K(Tu).toarray()[:5, :8]), C_17K=L(m.C(Tu)), H_17K=L(m.H(Tu)))


for name, axisym, n_layer, r0 in (("cart", False, 1, 0.0), ("cart_layer3", False, 3, 0.0), ("axi", True, 1, 0.03), ("axi_layer3", True, 3, 0.03)):
    ref[name] = case(axisym, n_layer, r0)

Path(__file__).with_name("thermal_reference.json").write_text(json.dumps(ref))
print({k: (v["N"], round(max(v["steps"][-1]["T"]), 4), round(min(v["steps"][-1]["T"]), 4), [s["newton"] for s in v["steps"]]) for k, v in ref.items()})
print({k: v["energy"] for k, v in ref.items()})
