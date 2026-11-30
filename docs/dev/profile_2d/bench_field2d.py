"""R11 benchmark: 2D fields at points, the old numpy matrices against the compiled direct sums (kernels.pointsum2d),
at 1 and at all threads, in one process; and the 2D derivative paths (thread scaling, share outside compiled code).
python bench_field2d.py  ->  log lines and bench_field2d.json"""

import cProfile
import json
import pstats
import sys
import time

import numba as nb
import numpy as np

from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.derivatives import segments_field
from rebco_ai.em2d.fieldmap import FieldMap
from rebco_ai.em2d.iron import Iron, disc_mesh
from rebco_ai.kernels import log2d, pointsum2d, ring
from rebco_ai.materials.bh import BHCurve
from rebco_ai.materials.sheet import Ohmic

MU0 = 4e-7 * np.pi
TMAX = nb.config.NUMBA_NUM_THREADS
THREADS = sorted({1, TMAX})
S = 0.05 if "small" in sys.argv else 1.0  # a smoke test of the script
sz = lambda k: max(int(k * S), 4)
out = dict(threads_available=TMAX, rows=[])


def log(*a):
    print(*a, flush=True)


def tm(f, rep=2):
    best, r = np.inf, None
    for _ in range(rep):
        t = time.perf_counter()
        r = f()
        best = min(best, time.perf_counter() - t)
    return best, r


def row(case, what, threads, sec, pairs, err=None):
    d = dict(case=case, what=what, threads=threads, s=round(sec, 4), ns_per_pair=round(sec / pairs * 1e9, 3), err=err)
    out["rows"].append(d)
    log(f"{case:34s} {what:28s} threads={threads:2d}  {sec:9.3f} s  {d['ns_per_pair']:8.2f} ns/pair" + ("" if err is None else f"  max rel diff {err:.1e}"))


def segs(rng, ne, r0=0.01, r1=0.05):
    x0, y0 = rng.uniform(-0.05, 0.05, ne), rng.uniform(r0, r1, ne)
    th, L = rng.uniform(0, np.pi, ne), rng.uniform(1e-4, 1e-3, ne)
    return np.column_stack([x0, y0, x0 + L * np.cos(th), y0 + L * np.sin(th)])


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


rng = np.random.default_rng(0)
pointsum2d.cart_field([0.0], [0.0], segs(rng, 3), np.ones(3), potential=True)  # compile outside the clocks
pointsum2d.axi_field([0.0], [0.01], segs(rng, 3), np.ones(3), psi=True)

# ---- Cartesian, the audit's case: 5000 points x 20 000 segments (1.6 GB of matrices in the old path)
F = segs(rng, sz(20000))
K = rng.standard_normal(len(F))
n = sz(5000)
px, py = rng.uniform(-0.06, 0.06, n), rng.uniform(0.0, 0.06, n)
pairs = n * len(F)
t_old, (ox, oy) = tm(lambda: [m @ K for m in log2d.field_matrix(px, py, F)], rep=1)
row("cart 5000 x 20000", "old B (numpy matrices)", 1, t_old, pairs)
t_olda, oA = tm(lambda: log2d.potential_points(px, py, F) @ K, rep=1)
row("cart 5000 x 20000", "old A (numpy matrix)", 1, t_olda, pairs)
for th in THREADS:
    nb.set_num_threads(th)
    t, (bx, by, _) = tm(lambda: pointsum2d.cart_field(px, py, F, K))
    row("cart 5000 x 20000", "new B", th, t, pairs, max(rel(bx, ox), rel(by, oy)))
    t, (bx, by, A) = tm(lambda: pointsum2d.cart_field(px, py, F, K, potential=True))
    row("cart 5000 x 20000", "new B + A", th, t, pairs, rel(A, oA))

# ---- Cartesian with 4 images (quarter_odd), 12 states at once (a report's field map)
im = log2d.Images.quarter_odd()
F2 = np.abs(segs(rng, sz(5000)))
K2 = rng.standard_normal((len(F2), 12))
n2 = sz(4000)
px2, py2 = rng.uniform(0.0, 0.06, n2), rng.uniform(0.0, 0.06, n2)
pairs2 = n2 * len(F2) * len(im)
t_old, (ox, oy) = tm(lambda: [m @ K2 for m in log2d.field_matrix(px2, py2, F2, images=im)], rep=1)
t_olda, oA = tm(lambda: log2d.potential_points(px2, py2, F2, images=im) @ K2, rep=1)
row("cart 4000 x 5000 x 4 img, 12 states", "old B + A", 1, t_old + t_olda, pairs2)
for th in THREADS:
    nb.set_num_threads(th)
    t, (bx, by, A) = tm(lambda: pointsum2d.cart_field(px2, py2, F2, K2, images=im, potential=True))
    row("cart 4000 x 5000 x 4 img, 12 states", "new B + A", th, t, pairs2, max(rel(bx, ox), rel(by, oy), rel(A, oA)))

# ---- axisymmetric: 2000 points x 5000 bands, mirror about z = 0
im = log2d.Images.half_even_x()
F3 = segs(rng, sz(5000), r0=0.02, r1=0.1)
F3[:, [0, 2]] = np.abs(F3[:, [0, 2]])
K3 = rng.standard_normal(len(F3))
n3 = sz(2000)
pz, pr = rng.uniform(0.0, 0.12, n3), rng.uniform(0.0, 0.12, n3)
pairs3 = n3 * len(F3) * 2
t_old, (oz, orr) = tm(lambda: [m @ K3 for m in ring.field_matrix_axi(pz, pr, F3, images=im)], rep=1)
row("axi 2000 x 5000 x 2 img", "old B (numpy, graded)", 1, t_old, pairs3)
t_oldp, op = tm(lambda: ring.psi_points_axi(pz, pr, F3, images=im) @ K3, rep=1)
row("axi 2000 x 5000 x 2 img", "old psi (numpy)", 1, t_oldp, pairs3)
for th in THREADS:
    nb.set_num_threads(th)
    t, (bz, br, _) = tm(lambda: pointsum2d.axi_field(pz, pr, F3, K3, images=im))
    row("axi 2000 x 5000 x 2 img", "new B", th, t, pairs3, max(rel(bz, oz), rel(br, orr)))
    t, (bz, br, ps) = tm(lambda: pointsum2d.axi_field(pz, pr, F3, K3, images=im, psi=True))
    row("axi 2000 x 5000 x 2 img", "new B + psi", th, t, pairs3, rel(ps, op))

# ---- a whole field map: Cartesian quarter, iron yoke, 150 x 150 grid, 12 frames (the run report's)
nb.set_num_threads(TMAX)
images = log2d.Images.quarter_odd()
sheets = [Sheet((0.02 + 0.0004 * k, 0.001), (0.02 + 0.0004 * k, 0.03), Ohmic(1e-9), group=0, ne=100) for k in range(30)]
m = Model2D(sheets, [dict(circuit=0, weight=1.0)], images=images, iron=Iron(disc_mesh(0.09, nr=4, nt=192, R_in=0.06), BHCurve.linear(500.0), images=images), field_ops=False)
states = [(0.0, m.Uinc @ np.full(30, I)) for I in np.linspace(10.0, 120.0, 12)]
irons = [m.iron_state(x, t) for t, x in states]
for th in THREADS:
    nb.set_num_threads(th)
    t0 = time.perf_counter()
    fm = FieldMap(m, bounds=(0.0, 0.1, 0.0, 0.1), n_max=150 if S == 1.0 else 30, budget=1e12)
    frames = fm.evaluate_frames(states, irons)
    row(f"FieldMap {fm.nx}x{fm.ny}, Ne {m.Ne} x 4 img, iron {m.iron.Nb} edges, 12 frames", "new", th, time.perf_counter() - t0, fm.nx * fm.ny * m.Ne * 4)


def old_map(fm):
    """The map as 0.78 computed it: matrices in chunks of 4e6 entries, the iron's reaction as matrices."""
    px, py = fm.px, fm.py
    Kc = np.column_stack([m.Dx @ x for _, x in states])
    bx, by, A = np.empty((len(px), 12)), np.empty((len(px), 12)), np.empty((len(px), 12))
    ch = max(1, int(4e6 // m.Ne))
    for i0 in range(0, len(px), ch):
        sl = slice(i0, i0 + ch)
        kx, ky = log2d.field_matrix(px[sl], py[sl], m.E, images=m.images)
        bx[sl], by[sl] = MU0 * (kx @ Kc), MU0 * (ky @ Kc)
        A[sl] = MU0 * (log2d.potential_points(px[sl], py[sl], m.E, images=m.images) @ Kc)
    (Gqx, Gqy), (GAx, GAy) = m.iron._rep_matrices_grad(px[fm.air], py[fm.air])
    R = m.iron._rep_values(px[fm.air], py[fm.air])
    for k, st in enumerate(irons):
        Ag = st["A"][m.iron.gnodes]
        bx[fm.air, k] += Gqx @ st["q"] + GAx @ Ag
        by[fm.air, k] += Gqy @ st["q"] + GAy @ Ag
        A[fm.air, k] += R[0] @ st["q"] + R[1] @ Ag
    return bx, by, A


t0 = time.perf_counter()
obx, oby, oA = old_map(fm)
t_old = time.perf_counter() - t0
air = fm.air
err = max(rel(np.array([f["Bx"].ravel()[air] for f in frames]).T, obx[air]), rel(np.array([f["A"].ravel()[air] for f in frames]).T, oA[air]))
row(f"FieldMap {fm.nx}x{fm.ny}, Ne {m.Ne} x 4 img, iron {m.iron.Nb} edges, 12 frames", "old (matrices, as 0.78)", 1, t_old, fm.nx * fm.ny * m.Ne * 4, err)

# ---- toward 1e5 x 1e5: new B at 1e4 points x 1e5 segments (extrapolate x10)
nb.set_num_threads(TMAX)
F5 = segs(rng, sz(100000))
K5 = rng.standard_normal(len(F5))
p5x, p5y = rng.uniform(-0.06, 0.06, sz(10000)), rng.uniform(0.0, 0.06, sz(10000))
t, _ = tm(lambda: pointsum2d.cart_field(p5x, p5y, F5, K5), rep=1)
row("cart 1e4 x 1e5", "new B", TMAX, t, len(p5x) * len(F5))

# ---- 2D derivatives: thread scaling of the Cartesian closed forms, and the axisymmetric path's Python share
Z = px[:sz(2000)] + 1j * py[:sz(2000)]
A_, B_ = F[:, 0] + 1j * F[:, 1], F[:, 2] + 1j * F[:, 3]
segments_field(Z[:2], A_[:3], B_[:3], np.ones(3), 8)
for order in (0, 8):
    for th in THREADS:
        nb.set_num_threads(th)
        t, _ = tm(lambda o=order: segments_field(Z, A_, B_, K + 0j, o))
        row(f"cart derivatives {len(Z)} x {len(F)}", f"segments_field order {order}", th, t, len(Z) * len(F))
bands = [Sheet((0.0, 0.05 + 0.0005 * k), (0.1, 0.05 + 0.0005 * k), Ohmic(1e-12), group=0, ne=100) for k in range(10)]
ma = Model2D(bands, [dict(circuit=0, weight=1.0)], metric="axi", images=log2d.Images.half_even_x())
xa = ma.Uinc @ np.full(10, 100.0)
qz, qr = rng.uniform(0.0, 0.2, sz(2000)), rng.uniform(0.0, 0.04, sz(2000))
ma.field_derivatives(xa, qz[:2], qr[:2], order=4)
for th in THREADS:
    nb.set_num_threads(th)
    t, _ = tm(lambda: ma.field_derivatives(xa, qz, qr, order=4), rep=1)
    row(f"axi derivatives {len(qz)} x {ma.Ne} x 2 img", "field_derivatives order 4", th, t, len(qz) * ma.Ne * 2)
nb.set_num_threads(TMAX)
pr_ = cProfile.Profile()
pr_.enable()
ma.field_derivatives(xa, qz, qr, order=4)
pr_.disable()
st = pstats.Stats(pr_)
tot = sum(v[2] for v in st.stats.values())
top = sorted(((v[2], f"{k[0].split('/')[-1]}:{k[2]}") for k, v in st.stats.items()), reverse=True)[:8]
log("axi derivatives, own time by function (s):", [(f, round(s, 3)) for s, f in top], "total", round(tot, 3))
out["axi_derivative_profile"] = [(f, s) for s, f in top]

with open("bench_field2d.json", "w") as fh:
    json.dump(out, fh, indent=1)
log("done", sys.version.split()[0], "numba", nb.__version__)
