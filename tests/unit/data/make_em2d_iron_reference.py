"""Regenerate em2d_iron_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private, sc2d/iron.py and
Model2D with iron=): FEM-BEM iron in both metrics, static solves and time-dependent runs.

    python make_em2d_iron_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-26 (macOS arm64, numpy 2.5 with Accelerate, scipy 1.18).
Meshes are structured and built here (the old code's disc mesh needs gmsh); they are stored in the file.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from sc2d.iron import BHCurve, Iron, IronAxisymmetric, IronMesh, axi_ball_mesh, axi_torus_mesh
from sc2d.kernels import Images
from sc2d.materials import KcKim, Ohmic, PowerLaw
from sc2d.model import Model2D, Sheet

L = lambda a: np.asarray(a, float).tolist()
Li = lambda a: np.asarray(a, int).tolist()
ref = {}
BH_B = np.array([0.0, 0.2, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0, 2.2])
BH_H = np.array([0.0, 100.0, 260.0, 600.0, 1400.0, 3000.0, 1.2e4, 6e4, 2.0e5])
ref["BH"] = dict(B=L(BH_B), H=L(BH_H))


def polar(R_in, R, nr, nt, th0=0.0, th1=2 * np.pi, x0=0.0, y0=0.0):
    """ring (closed) or sector mesh; returns p, tri, inner edges, outer edges, the two radial sides' nodes"""
    closed = abs(th1 - th0 - 2 * np.pi) < 1e-12
    th = th0 + (th1 - th0) * np.arange(nt + (0 if closed else 1)) / nt
    rho = np.linspace(R_in, R, nr + 1)
    per = len(th)
    p = np.array([(x0 + rr * np.cos(t), y0 + rr * np.sin(t)) for rr in rho for t in th])
    nid = lambda i, j: i * per + (j % per if closed else j)
    tri = []
    for i in range(nr):
        for j in range(nt):
            tri += [[nid(i, j), nid(i + 1, j), nid(i, j + 1)], [nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]]
    inner = [[nid(0, j), nid(0, j + 1)] for j in range(nt)]
    outer = [[nid(nr, j), nid(nr, j + 1)] for j in range(nt)]
    sides = [] if closed else [nid(i, 0) for i in range(nr + 1)] + [nid(i, nt) for i in range(nr + 1)]
    return p, np.array(tri), np.array(inner), np.array(outer), np.array(sides, int)


def mesh_dict(m):
    return dict(p=L(m.p), tri=Li(m.tri), iface=Li(m.iface), dir_nodes=Li(m.dir_nodes))


def state(st):
    return dict(A=L(st["A"]), q=L(st["q"]), b2=L(st["b2"]), its=int(st["its"]))


def pack(out, m, keys=("t", "x", "u", "I", "Q", "W", "Wsrc", "Dnum", "Wext", "Qtr")):
    return dict(records=[{k: L(r[k]) if not np.isscalar(r[k]) else float(r[k]) for k in keys} for r in out],
                nsteps=int(m.nsteps), nrej=int(m.nrej), N=int(m.N), Ne=int(m.Ne))


PTS = np.array([[0.0, 0.08], [0.0, -0.12], [0.07, 0.03], [-0.09, 0.0], [0.12, 0.05]])

# ---------------------------------------------------------------- 1. Cartesian: operators and a static solve
# an iron ring (no symmetry) and a 4 mm copper strip carrying 1 kA beside it
p, tri, inner, outer, _ = polar(0.03, 0.05, 4, 32)
mesh = IronMesh(p, tri, np.vstack([inner, outer]), [])
for name, bh in (("lin", BHCurve.linear(1000.0)), ("nl", BHCurve(BH_B, BH_H))):
    fe = Iron(mesh, bh)
    m = Model2D([Sheet((0.08, -2e-3), (0.08, 2e-3), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], iron=fe)
    I = 1000.0 if name == "lin" else 1.0e5      # 1.7 T in the ring
    x = m.Uinc @ np.array([I])
    st = fe.solve(m.Dx @ x)
    bx, by = fe.B_points(st, PTS[:, 0], PTS[:, 1])
    bsx, bsy = fe.B_sheets(st)
    U, W = fe.linearization(st)
    d = dict(mesh=mesh_dict(mesh), I=I, state=state(st), Bx=L(bx), By=L(by), Bsx=L(bsx), Bsy=L(bsy), Ar=L(fe.Ar_sheets(st)),
             A_pts=L(fe.A_points(st, PTS[:, 0], PTS[:, 1])), U=L(U), energy_total=float(m.energy_total(x, st)),
             energy_corr=float(fe.iron_energy_correction(st)))
    if name == "lin":
        d.update(V=L(fe.V[:6, :12]), KA=L(fe.KA[:6, :12]), S=L(fe.S[:6]), Rq=L(fe.Rq[:, :8]), RA=L(fe.RA[:, :8]),
                 x_shielded=L(m.shielded_state(np.array([100.0]))))
    ref["cart_ring_" + name] = d

# ---------------------------------------------------------------- 2. Cartesian run: quarter yoke, held nodes
# A odd under both mirrors; a thin iron shell, r = 34 to 37 mm, with A = 0 on both axes; three 10 mm sheets
# joined in parallel, their far corner 1.1 mm inside the shell's inner radius (each a two-tape line, Kim law
# with B0 = 0.5 T so that the conductor stays below its critical current in the field the iron concentrates);
# 12 kA takes the shell to 1.9 T
p, tri, inner, outer, sides = polar(0.034, 0.037, 4, 12, 0.0, 0.5 * np.pi)
assert np.hypot(0.0306, 0.012) < 0.034
mesh = IronMesh(p, tri, np.vstack([inner, outer]), sides)
law = PowerLaw(KcKim(B0=0.5, layers=2.0), n=25.0)
def quarter_model():
    sheets = [Sheet((0.030 + 0.3e-3 * j, 0.002), (0.030 + 0.3e-3 * j, 0.012), law, group=0, ne=12, grade=0.6) for j in range(3)]
    return Model2D(sheets, [dict(circuit=0, weight=1.0)], images=Images.quarter_odd(), iron=Iron(mesh, BHCurve(BH_B, BH_H)),
                   aperture=dict(x0=0.0, y0=0.0, R_ref=0.015, npts=64))
m = quarter_model()
cur = lambda t: np.array([min(t, 10.0) * 1200.0])
out = m.run(cur, 20.0, breakpoints=[10.0], record=[5.0, 10.0, 20.0], dt_max=5.0, dI_max=600.0, dt_plateau=(0.5, 1.5))
d = pack(out, m)
d.update(mesh=mesh_dict(mesh), C=[[L(r["C"].real), L(r["C"].imag)] for r in out], iron=state(m.iron.state),
         energy_total=float(m.energy_total(out[-1]["x"], m.iron.state)), b_max=float(np.sqrt(m.iron.state["b2"].max())))
ref["cart_quarter_run"] = d
m = quarter_model()
m.jc_newton = False
out = m.run(cur, 10.0, record=[10.0], dt_max=5.0, dI_max=600.0, dt_plateau=(0.5, 1.5))
ref["cart_quarter_picard"] = pack(out, m)

# ---------------------------------------------------------------- 3. axisymmetric: operators and static solves
PZ, PR = np.array([0.0, 0.05, 0.0, 0.3, -0.2]), np.array([0.0, 0.0, 0.1, 0.05, 0.4])
barrel = axi_torus_mesh(0.20, 0.30, -0.12, 0.12, nr=4, nz=8)
fe = Iron(barrel, BHCurve.linear(1000.0), metric=IronAxisymmetric(order=16))
m = Model2D([Sheet((-0.08, 0.08), (0.08, 0.08), Ohmic(1e-12), group=0, ne=10)], [dict(circuit=0, weight=1.0)], metric="axi", iron=fe)
x = m.Uinc @ np.array([2000.0])
st = fe.solve(m.Dx @ x)
bz, br = fe.B_points(st, PZ[1:], PR[1:] + 1e-3)            # off the axis: the old on-axis branch is not reproduced
bsz, bsr = fe.B_sheets(st)
U, W = fe.linearization(st)
ref["axi_barrel_lin"] = dict(mesh=mesh_dict(barrel), state=state(st), Bz=L(bz), Br=L(br), Bsz=L(bsz), Bsr=L(bsr), Ar=L(fe.Ar_sheets(st)),
                             V=L(fe.V[:6, :12]), KA=L(fe.KA[:6, :12]), S=L(fe.S[:6]), U=L(U), psi_pts=L(fe.A_points(st, PZ[1:], PR[1:] + 1e-3)),
                             energy_total=float(m.energy_total(x, st)))
ball = axi_ball_mesh(0.05, 6, 12)
for name, bh, B0 in (("lin", BHCurve.linear(200.0), 0.35), ("nl", BHCurve(BH_B, BH_H), 1.0)):
    fe = Iron(ball, bh, metric=IronAxisymmetric(order=16))
    m = Model2D([Sheet((-0.02, 0.10), (0.02, 0.10), Ohmic(1e-12), group=0, ne=6)], [dict(circuit=0, weight=1.0)], metric="axi", iron=fe)
    m.Bext = lambda t: (B0, 0.0)
    st = m._iron_solve(np.zeros(m.Ne), 0.0)
    bz, br = fe.B_sheets(st)
    ref["axi_ball_" + name] = dict(mesh=mesh_dict(ball), B0=B0, state=state(st), Bsz=L(bz), Bsr=L(br),
                                   energy_corr=float(fe.iron_energy_correction(st)))

# ---------------------------------------------------------------- 4. axisymmetric run: pancake in a barrel yoke
def barrel_model():
    law = PowerLaw(KcKim(B0=0.5, layers=2.0), n=25.0)
    sheets = [Sheet((-2e-3, 0.08 + j * 0.15e-3), (2e-3, 0.08 + j * 0.15e-3), law, group=j, ne=12, grade=0.5) for j in range(4)]
    fe = Iron(axi_torus_mesh(0.081, 0.0822, -0.003, 0.003, nr=3, nz=8), BHCurve(BH_B, BH_H), metric=IronAxisymmetric(order=16))
    return Model2D(sheets, [dict(circuit=0, weight=1.0) for _ in range(4)], metric="axi", iron=fe)
m = barrel_model()
cur = lambda t: np.array([min(t, 10.0) * 80.0])               # 800 A: 1.5 T in the 1.2 mm ring around the pancake
out = m.run(cur, 30.0, breakpoints=[10.0], record=[5.0, 10.0, 30.0], dt_max=10.0, dI_max=40.0, dt_plateau=(0.5, 1.5))
d = pack(out, m)
st = m.iron.state
bz, br = m.iron.B_points(st, PZ[1:], PR[1:] + 1e-3)
d.update(mesh=mesh_dict(m.iron.mesh), iron=state(st), Bz_iron=L(bz), Br_iron=L(br), energy_total=float(m.energy_total(out[-1]["x"], st)),
         b_max=float(np.sqrt(st["b2"].max())))
ref["axi_barrel_run"] = d

Path(__file__).with_name("em2d_iron_reference.json").write_text(json.dumps(ref))
print({k: (v.get("nsteps"), v.get("b_max"), v.get("state", {}).get("its")) for k, v in ref.items() if k != "BH"})
