"""Regenerate em2d_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private, sc2d).

    python make_em2d_reference.py /path/to/old/rebco_ai

Kernels on a fixed set of segments and points, and small Model2D runs. Generated at old-code commit 291f50c on
2026-11-25 (macOS arm64, numpy 2.5 with Accelerate, scipy 1.18).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from sc2d import kernels as K
from sc2d.materials import KcConst, KcKim, PowerLaw
from sc2d.model import Model2D, Sheet
from sc2d.models import psi_stack

L = lambda a: np.asarray(a, float).tolist()
rng = np.random.default_rng(20261125)
ref = {}

# ---------------------------------------------------------------- kernels
E = rng.uniform(-1, 1, (14, 4)) * 1e-2
E[0] = [0, 0, 4e-3, 0]
E[1] = [1e-3, 1e-4, 3e-3, 1e-4]          # parallel, close, overlapping
E[2] = [4e-3, 0, 6e-3, 0]                # collinear, touching E[0]
E[3] = [2e-3, -1e-3, 2e-3, 1e-3]         # crossing E[0]
E[4] = [4e-3, 0, 4e-3, 2e-3]             # sharing an end point with E[0], perpendicular
E[5] = [0, 0, 4e-3, 0]                   # identical to E[0]
E[6] = [5e-3, 5e-3, 5e-3 + 3e-3, 5e-3 + 3e-3 + 1e-12]  # nearly parallel to nothing in particular
pts = rng.uniform(-1.5, 1.5, (25, 2)) * 1e-2
pts[0] = [2e-3, 0.0]                     # on E[0]
pts[1] = [2e-3, 1e-9]
pts[2] = [0.0, 0.0]                      # at an end point
ref["E"], ref["pts"] = L(E), L(pts)
ref["P"] = L(K.potential_matrix(E))
ref["P_quarter"] = L(K.potential_matrix(E + np.array([2e-2, 2e-2, 2e-2, 2e-2]), images=K.Images.quarter_odd()))
ref["P_half_even"] = L(K.potential_matrix(E + np.array([2e-2, 0, 2e-2, 0]), images=K.Images.half_even_x()))
bx, by = K.field_matrix(pts[:, 0], pts[:, 1], E)
ref["Bx"], ref["By"] = L(bx), L(by)
bx, by = K.field_matrix(pts[:, 0] + 2e-2, pts[:, 1], E + np.array([2e-2, 0, 2e-2, 0]), images=K.Images.half_odd_x())
ref["Bx_half_odd"], ref["By_half_odd"] = L(bx), L(by)
ref["A"] = L(K.potential_points(pts[:, 0], pts[:, 1], E))
n = np.column_stack([-(E[:, 3] - E[:, 1]), E[:, 2] - E[:, 0]]) / np.hypot(E[:, 2] - E[:, 0], E[:, 3] - E[:, 1])[:, None]
(D1, D2), ((D1x, D1y), (D2x, D2y)) = K.dl_linear(pts[:, 0, None], pts[:, 1, None], E[None, :, 0], E[None, :, 1], E[None, :, 2], E[None, :, 3], n[None, :, 0], n[None, :, 1])
ref["dl"] = [L(v) for v in (D1, D2, D1x, D1y, D2x, D2y)]
(Q1, Q2), ((Q1x, Q1y), (Q2x, Q2y)) = K.sl_linear(pts[:, 0, None], pts[:, 1, None], E[None, :, 0], E[None, :, 1], E[None, :, 2], E[None, :, 3])
ref["sl"] = [L(v) for v in (Q1, Q2, Q1x, Q1y, Q2x, Q2y)]


# ---------------------------------------------------------------- model runs
def pack(out, m, keys=("t", "x", "u", "I", "Q", "W", "Wsrc", "Dnum", "Wext", "Qtr")):
    return dict(records=[{k: L(r[k]) if not np.isscalar(r[k]) else float(r[k]) for k in keys} for r in out],
                nsteps=int(m.nsteps), nrej=int(m.nrej), N=int(m.N), Ne=int(m.Ne))


# 1. one strip, constant Kc, transport current (Newton, no field dependence)
law = PowerLaw(KcConst(6e5), n=30.0)
m = Model2D([Sheet((-2e-3, 0), (2e-3, 0), law, group=0, ne=40, grade=0.6)], [dict(circuit=0, weight=1.0)])
cur = lambda t: np.array([1200.0 * np.sin(2 * np.pi * t / 4.0)])
ref["strip_transport"] = pack(m.run(cur, 5.0, record=[1.0, 2.0, 5.0], dt_max=0.02, dt_plateau=(0.02, 1.0)), m)
ref["strip_M"] = L(m.M[:5, :5])
ref["strip_energy_shielded"] = float(m.energy(m.shielded_state(np.array([100.0]))))
ref["strip_L_uniform"] = L(m.inductance_uniform())

# 2. one strip in an applied field ramp, no transport (magnetisation)
law = PowerLaw(KcConst(1e5), n=40.0)
m = Model2D([Sheet((-2e-3, 0), (2e-3, 0), law, group=0, ne=40, grade=0.6)], [dict(circuit=0, weight=0.0)])
m.Bext = lambda t: (0.0, 0.05 * t)
out = m.run(lambda t: np.array([0.0]), 2.4, record=[0.6, 1.2, 2.4], dt_max=0.02, dt_plateau=(0.02, 1.0))
ref["strip_field"] = pack(out, m)
ref["strip_field"]["moment"] = [L(m.moment(np.array(r["x"]))) for r in out]

# 3. PSI stack, small: Kim law (field-dependent Kc in the Newton Jacobian), INS and NI, and the Picard variant
for name, kw in (("psi_ins", dict(circuit="INS")), ("psi_ni", dict(circuit="NI"))):
    m, p = psi_stack.build(ne=16, **kw)
    cur = lambda t, p=p: np.array([p["Ipk"] * np.sin(2 * np.pi * t / p["Tp"])])
    ref[name] = pack(m.run(cur, 500.0, record=[100.0, 400.0, 500.0], dt_max=2.0, dt_plateau=(2.0, 1.0)), m)
m, p = psi_stack.build(ne=16)
m.jc_newton = False
ref["psi_ins_picard"] = pack(m.run(cur, 500.0, record=[100.0, 400.0, 500.0], dt_max=2.0, dt_plateau=(2.0, 1.0)), m)

# 4. stepping: ramp with dI_max, plateau growth, breakpoints, a rotated sheet, an aperture, quarter symmetry
law = PowerLaw(KcKim(), n=25.0)
sheets = [Sheet((10e-3, 2e-3), (10e-3 + 3e-3, 2e-3 + 2.5e-3), law, group=0, ne=14, grade=0.5),
          Sheet((12e-3, 6e-3), (16e-3, 6e-3), law, group=1, ne=14, grade=0.5)]
m = Model2D(sheets, [dict(circuit=0, weight=1.0), dict(circuit=0, weight=-0.5)], images=K.Images.quarter_odd(),
            aperture=dict(x0=0.0, y0=0.0, R_ref=5e-3, npts=64))
ramp = lambda t: np.array([min(t, 10.0) * 40.0])
out = m.run(ramp, 60.0, breakpoints=[10.0], record=[5.0, 10.0, 60.0], dt_max=20.0, dI_max=10.0, dt_plateau=(0.5, 1.5))
ref["ramp_hold"] = pack(out, m)
ref["ramp_hold"]["C_re"] = [L(np.real(r["C"])) for r in out]
ref["ramp_hold"]["C_im"] = [L(np.imag(r["C"])) for r in out]

# 5. error-driven steps
m, p = psi_stack.build(ne=12)
cur = lambda t, p=p: np.array([p["Ipk"] * np.sin(2 * np.pi * t / p["Tp"])])
ref["psi_lte"] = pack(m.run(cur, 400.0, record=[100.0, 400.0], dt_max=20.0, lte=dict(rtol=1e-3)), m)

Path(__file__).with_name("em2d_reference.json").write_text(json.dumps(ref))
print({k: (v["nsteps"], v["nrej"]) for k, v in ref.items() if isinstance(v, dict) and "nsteps" in v})
