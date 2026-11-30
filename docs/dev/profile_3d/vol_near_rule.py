"""The near field of the volume inductance (``em3d.volume``): time and accuracy of the graded rule against the
uniform one (the rule of every pair before 0.89.0), on a structured box or a given mesh.

    python vol_near_rule.py n=20                       a box of n^3 cells, 6 n^3 tetrahedra (n = 20: 48 000)
    python vol_near_rule.py mesh=ec3d_team7_h4.npz     an unstructured mesh (p, t)
    ref=1                                              also against a reference operator: the uniform rule with
                                                       216 points (nq = 6), and the far field at tol 1e-8: which of
                                                       the two rules is nearer the integrals, and how far the far
                                                       field's own tolerance (1e-5) moves the product
    table=1                                            also the error per class of pair against a reference rule
                                                       (sample of 3e5 pairs; the table in em3d/volume.py)

Prints the time of the pair integrals the old way (each pair in both orders, ``tet3d.pair_integrals``), with
``pair_values`` uniform and graded, the set-up of ``VolumeInductance`` with each rule, and the change of the
operator's product L x between the two rules, for a random x and for the eddy currents of a uniform field ramp
in the resistive limit (R x = -b). Results: ../PERFORMANCE.md.
"""

import itertools
import sys
import time

import numpy as np
import scipy.sparse.linalg as spla

from rebco_ai.em3d import volume as V
from rebco_ai.kernels import tet3d

opt = dict(a.split("=", 1) for a in sys.argv[1:])
if "mesh" in opt:
    d = np.load(opt["mesh"])
    p, t = d["p"], d["t"]
else:
    n = int(opt.get("n", 20))
    e = np.linspace(0.0, 0.1, n + 1)
    p, t = V.box_tets(e, e, e)
mesh = V.TetMesh(p, t, 1e-7, auto_topology=False)
nf = float(opt.get("near_factor", 1.5))
I, J = V.near_pairs(mesh, nf)
print(f"{mesh.Nt} tetrahedra, {mesh.ndof} unknowns, {len(I)} near pairs ({2 * len(I) / mesh.Nt:.0f} per tetrahedron), near_factor {nf}", flush=True)
shared, q = tet3d.pair_geometry(mesh.p, mesh.t, mesh.cent, I, J)
print("  pairs sharing 0/1/2/3 vertices: " + " / ".join(f"{np.mean(shared == k):.3f}" for k in range(4))
      + f"; of those apart, q < 1: {np.mean(q[shared == 0] < 1):.3f}, 1..1.5: {np.mean((q[shared == 0] >= 1) & (q[shared == 0] < 1.5)):.3f}")  # fmt: skip

B3, w3 = tet3d.tet_rule(3)
small = slice(0, 1000)
tet3d.pair_integrals(mesh.p, mesh.t, mesh.vol, I[small], J[small], B3, w3)
V.pair_values(mesh, I[small], J[small])
T = {}
t0 = time.perf_counter()
old = 0.5 * (tet3d.pair_integrals(mesh.p, mesh.t, mesh.vol, I, J, B3, w3) + tet3d.pair_integrals(mesh.p, mesh.t, mesh.vol, J, I, B3, w3))
T["pairs, old: both orders"] = time.perf_counter() - t0
t0 = time.perf_counter()
uni = V.pair_values(mesh, I, J, rule="uniform")
T["pairs, uniform, once"] = time.perf_counter() - t0
t0 = time.perf_counter()
gra = V.pair_values(mesh, I, J, rule="graded")
T["pairs, graded"] = time.perf_counter() - t0
for k, v in T.items():
    print(f"  {k:28s} {v:8.2f} s", flush=True)
print(f"  uniform against old: largest relative difference {np.max(np.abs(uni / old - 1)):.1e} (rounding: the same rule)")
print(f"  graded against old:  largest relative difference {np.max(np.abs(gra / old - 1)):.1e}, rms {np.sqrt(np.mean((gra / old - 1) ** 2)):.1e}")

ops = {}
for rule in ("uniform", "graded"):
    t0 = time.perf_counter()
    ops[rule] = V.VolumeInductance(mesh, near_factor=nf, near_rule=rule)
    print(f"  VolumeInductance, {rule:8s} {time.perf_counter() - t0:8.2f} s (H-matrix {ops[rule].H.t_setup:.2f} s)", flush=True)
if opt.get("ref"):
    t0 = time.perf_counter()
    ops["reference"] = V.VolumeInductance(mesh, near_factor=nf, near_rule="uniform", nq=6, tol=1e-8)
    ops["far 1e-5"] = V.VolumeInductance(mesh, near_factor=nf, near_rule="uniform", nq=6)
    print(f"  reference operators {time.perf_counter() - t0:.1f} s", flush=True)
x_rand = np.random.default_rng(0).standard_normal(mesh.ndof)
R = mesh.R()
b = mesh.rhs_uniform(np.array([0.3, -0.2, 1.0]))
x_eddy, info = spla.cg(R, -b, rtol=1e-10, maxiter=20000)
for name, x in (("random x", x_rand), ("eddy currents of a field ramp", x_eddy)):
    yu, yg = ops["uniform"].apply(x), ops["graded"].apply(x)
    print(f"  L x, {name}: |graded - uniform| / |uniform| = {np.linalg.norm(yg - yu) / np.linalg.norm(yu):.1e}, "
          f"largest entry {np.abs(yg - yu).max() / np.abs(yu).max():.1e}, x^T L x {float(x @ yg) / float(x @ yu) - 1:+.1e}")  # fmt: skip
    if "reference" in ops:
        yr = ops["reference"].apply(x)
        e = lambda y, yr=yr: np.linalg.norm(y - yr) / np.linalg.norm(yr)
        print(f"     against the reference: uniform {e(yu):.1e}, graded {e(yg):.1e}; the far field at tol 1e-5 alone {e(ops['far 1e-5'].apply(x)):.1e}")
x = x_rand
t0 = time.perf_counter()
for _ in range(5):
    ops["graded"].apply(x)
print(f"  one L product {(time.perf_counter() - t0) / 5:.3f} s")

if opt.get("table"):
    rng = np.random.default_rng(1)
    s = rng.choice(len(I), min(len(I), 300_000), replace=False)
    Is, Js, sh, qs = I[s], J[s], shared[s], q[s]
    rules = [tet3d.tet_rule(1), tet3d.tet_rule(2), tet3d.tet_rule_14(), tet3d.tet_rule(3), tet3d.tet_rule(4), tet3d.tet_rule(6)]
    Bs = np.vstack([r[0] for r in rules])
    ws = np.concatenate([r[1] for r in rules])
    ptr = np.cumsum([0] + [len(r[1]) for r in rules]).astype(np.int64)
    run = lambda code: tet3d.pair_integrals_graded(mesh.p, mesh.t, mesh.vol, Is, Js, np.full(len(Is), code, np.int64), Bs, ws, ptr)
    ref = run(-6)  # exact inner potential, 216 outer points, both ways
    cur = old[s]
    cand = {"GG1": 0, "GG8": 1, "GG14": 2, "GG27": 3, "GG64": 4, "X27 (old)": None}
    err = {k: np.abs((run(c) if c is not None else cur) / ref - 1) for k, c in cand.items()}
    dev = {k: np.abs((run(c) if c is not None else cur) / cur - 1) for k, c in cand.items()}
    print("\nlargest relative error per class against the exact-inner rule of 216 points (in brackets: against the old values)")
    print(f"  {'class':16s} {'share':>6s} " + " ".join(f"{k:>18s}" for k in cand))
    classes = [(f"shared {k}", sh == k) for k in (3, 2, 1)]
    edges = [-9.0, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 9.0]
    classes += [(f"q {a:.2f}..{b_:.2f}", (sh == 0) & (qs >= a) & (qs < b_)) for a, b_ in itertools.pairwise(edges)]
    for lab, m in classes:
        if m.any():
            print(f"  {lab:16s} {m.mean():6.3f} " + " ".join(f"{err[k][m].max():8.1e} ({dev[k][m].max():7.1e})" for k in cand))
