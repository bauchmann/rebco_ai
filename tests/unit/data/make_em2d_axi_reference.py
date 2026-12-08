"""Regenerate em2d_axi_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private, sc2d): the ring kernels
(without the double layer, which is ported with the iron) and the axisymmetric branch of Model2D.

    python make_em2d_axi_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-25 (macOS arm64, numpy 2.5 with Accelerate, scipy 1.18).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from sc2d import kernels as K
from sc2d import kernels_axi as KA
from sc2d.materials import KcConst, KcKim, PowerLaw
from sc2d.model import MU0, Model2D, Sheet

L = lambda a: np.asarray(a, float).tolist()
rng = np.random.default_rng(20261126)
ref = {}

# ---------------------------------------------------------------- kernels
# bands of 1-6 mm at radii of 5-60 mm, at every relative position that has its own branch
E = np.zeros((14, 4))
E[0] = [0, 0.030, 4e-3, 0.030]                # axial band (a tape wound face-on)
E[1] = [1e-3, 0.0301, 3e-3, 0.0301]           # parallel, 0.1 mm away, overlapping
E[2] = [4e-3, 0.030, 6e-3, 0.030]             # collinear, touching E[0]
E[3] = [2e-3, 0.029, 2e-3, 0.031]             # crossing E[0]
E[4] = [4e-3, 0.030, 4e-3, 0.032]             # sharing an end point with E[0], perpendicular
E[5] = [0, 0.030, 4e-3, 0.030]                # identical to E[0]
E[6] = [0.0, 0.010, 0.0, 0.014]               # radial band (a pancake face)
E[7] = [5e-3, 0.012, 8e-3, 0.016]             # conical
E[8] = [0.20, 0.005, 0.204, 0.005]            # far away, near the axis
E[9] = [-0.05, 0.060, -0.046, 0.0605]
for i in range(10, 14):
    z, r = rng.uniform(-0.03, 0.03), rng.uniform(0.008, 0.05)
    th = rng.uniform(0, 2 * np.pi)
    E[i] = [z, r, z + 3e-3 * np.cos(th), r + 3e-3 * np.sin(th)]
pts = np.column_stack([rng.uniform(-0.04, 0.04, 25), rng.uniform(0.002, 0.06, 25)])
pts[0] = [2e-3, 0.030]                        # on E[0]
pts[1] = [2e-3, 0.030 + 1e-9]
pts[2] = [0.0, 0.030]                         # at an end point
pts[3] = [0.01, 0.0]                          # on the axis
pts[4] = [0.0, 0.012]                         # on E[6]
pts[5] = [0.2, 1e-6]                          # almost on the axis
ref["E"], ref["pts"] = L(E), L(pts)
ref["P"] = L(KA.potential_matrix_axi(E))
ref["P_order8"] = L(KA.potential_matrix_axi(E, order=8))
sh = np.array([0.06, 0, 0.06, 0])
ref["P_half_even"] = L(KA.potential_matrix_axi(E + sh, images=K.Images.half_even_x()))
ref["P_half_odd"] = L(KA.potential_matrix_axi(E + sh, images=K.Images.half_odd_x()))
bz, br = KA.field_matrix_axi(pts[:, 0], pts[:, 1], E)
ref["Bz"], ref["Br"] = L(bz), L(br)
bz, br = KA.field_matrix_axi(pts[:, 0] + 0.06, pts[:, 1], E + sh, images=K.Images.half_even_x())
ref["Bz_half_even"], ref["Br_half_even"] = L(bz), L(br)
ref["psi"] = L(KA.psi_points_axi(pts[:, 0], pts[:, 1], E))
ref["m_ring"] = L(KA.m_ring(E[:, None, 1], E[None, :, 3], E[:, None, 0] - E[None, :, 2]))


# ---------------------------------------------------------------- model runs
def pack(out, m, keys=("t", "x", "u", "I", "Q", "W", "Wsrc", "Dnum", "Wext", "Qtr")):
    return dict(records=[{k: L(r[k]) if not np.isscalar(r[k]) else float(r[k]) for k in keys} for r in out],
                nsteps=int(m.nsteps), nrej=int(m.nrej), N=int(m.N), Ne=int(m.Ne))


PZ, PR = np.array([0.0, 0.01, 0.05, 0.0, 0.02, 0.3]), np.array([0.0, 0.0, 0.0, 0.02, 0.04, 0.1])


def post(m, x, t=None):
    bz, br = m.field_at(x, PZ, PR, t=t)
    return dict(Bz=L(bz), Br=L(br), psi=L(m.psi_at(x, PZ, PR)), moment_z=float(m.moment_z(x)))


# 1. one annulus (a single-turn pancake face), constant Kc, transport current
R0, aw = 0.25, 2e-3
law = PowerLaw(KcConst(6e5), n=30.0)
m = Model2D([Sheet((0.0, R0 - aw), (0.0, R0 + aw), law, group=0, ne=40, grade=0.6)], [dict(circuit=0, weight=1.0)], metric="axi")
cur = lambda t: np.array([1200.0 * np.sin(2 * np.pi * t / 4.0)])
out = m.run(cur, 5.0, record=[1.0, 2.0, 5.0], dt_max=0.02, dt_plateau=(0.02, 1.0))
ref["annulus_transport"] = pack(out, m)
ref["annulus_transport"]["post"] = [post(m, np.array(r["x"])) for r in out]
ref["annulus_M"] = L(m.M[:5, :5])
ref["annulus_energy_shielded"] = float(m.energy(m.shielded_state(np.array([100.0]))))
ref["annulus_L_uniform"] = L(m.inductance_uniform())

# 2. a band wound face-on (width along z) in a uniform axial field ramp, no transport: magnetisation
law = PowerLaw(KcConst(1e5), n=40.0)
m = Model2D([Sheet((-2e-3, 0.03), (2e-3, 0.0302), law, group=0, ne=40, grade=0.6)], [dict(circuit=0, weight=0.0)], metric="axi")
m.Bext = lambda t: (0.05 * t, 0.0)
out = m.run(lambda t: np.array([0.0]), 2.4, record=[0.6, 1.2, 2.4], dt_max=0.02, dt_plateau=(0.02, 1.0))
ref["cone_field"] = pack(out, m)
ref["cone_field"]["post"] = [post(m, np.array(r["x"]), r["t"]) for r in out]

# 3. half of a small double pancake: 4 turns wound face-on at z > 0, mirrored about z = 0, Kim law (Kc(B) in the
#    Newton Jacobian, which needs the ring field operators), insulated (series) and joined (parallel), and the
#    fixed-point variant
def pancake(circuit):
    law = PowerLaw(KcKim(), n=25.0)
    nt = 4
    sheets = [Sheet((0.2e-3, 0.02 + j * 0.15e-3), (4.2e-3, 0.02 + j * 0.15e-3), law, group=j if circuit == "INS" else 0, ne=14, grade=0.5)
              for j in range(nt)]
    groups = [dict(circuit=0, weight=1.0) for _ in range(nt)] if circuit == "INS" else [dict(circuit=0, weight=float(nt))]
    return Model2D(sheets, groups, images=K.Images.half_even_x(), metric="axi")


ramp = lambda t: np.array([min(t, 10.0) * 60.0])
for name, circuit, newton in (("pancake_ins", "INS", True), ("pancake_ni", "NI", True), ("pancake_ins_picard", "INS", False)):
    m = pancake(circuit)
    m.jc_newton = newton
    out = m.run(ramp, 60.0, breakpoints=[10.0], record=[5.0, 10.0, 60.0], dt_max=20.0, dI_max=15.0, dt_plateau=(0.5, 1.5))
    ref[name] = pack(out, m)
    ref[name]["post"] = [post(m, np.array(r["x"])) for r in out]

# 4. a non-uniform applied field through aext: the band of case 2 in the field of a coaxial ring carrying a ramped current
law = PowerLaw(KcConst(1e5), n=40.0)
aext = lambda t, z, r: MU0 * 4e4 * t * KA.ring_a_theta(0.05, 0.01, r, z)
m = Model2D([Sheet((-2e-3, 0.03), (2e-3, 0.0302), law, group=0, ne=40, grade=0.6)], [dict(circuit=0, weight=0.0)], metric="axi", aext=aext)
out = m.run(lambda t: np.array([0.0]), 2.4, record=[0.6, 1.2, 2.4], dt_max=0.02, dt_plateau=(0.02, 1.0))
ref["cone_aext"] = pack(out, m)
ref["cone_aext"]["post"] = [post(m, np.array(r["x"]), r["t"]) for r in out]

Path(__file__).with_name("em2d_axi_reference.json").write_text(json.dumps(ref))
print({k: (v["nsteps"], v["nrej"]) for k, v in ref.items() if isinstance(v, dict) and "nsteps" in v})
