"""Time the 2D heat solver: a copper cross-section with a heated corner and a cooled side, fixed steps.

    python time_thermal.py N [axi=1]                     this code
    python time_thermal.py N [axi=1] old=/path/to/repo   the research code (striation/heatfem.py), same case

N x N cells of two triangles on a 10 mm square (at r = 30-40 mm when axi=1), copper RRR 100 from 4.2 K, 5e7 W/m^3
in one corner for 40 steps of 0.5 ms, convective cooling on the opposite side.
Results: docs/dev/PERFORMANCE.md.
"""

import sys
import time

import numpy as np

n = int(sys.argv[1])
opt = dict(a.split("=", 1) for a in sys.argv[2:])
old, axi = opt.get("old"), opt.get("axi", "0") == "1"
if old:
    sys.path.insert(0, old + "/striation")
    import heatfem as HF
    import heatmat as HM

    Block, HeatModel, Robin = HF.Block, HF.HeatModel, HF.Robin
else:
    from rebco_ai.materials import thermal as HM
    from rebco_ai.thermal import Block, HeatModel, Robin

r0 = 0.03 if axi else 0.0
x, y = np.linspace(0.0, 0.01, n + 1), np.linspace(r0, r0 + 0.01, n + 1)
X, Y = np.meshgrid(x, y, indexing="ij")
p = np.column_stack([X.ravel(), Y.ravel()])
idx = lambda i, j: i * (n + 1) + j
tri = np.array([t for i in range(n) for j in range(n) for t in ([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)], [idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)])])
side = np.array([idx(n, j) for j in range(n + 1)])
area = np.full(n + 1, 0.01 / n) * (2 * np.pi * p[side, 1] if axi else 1.0)
area[[0, -1]] *= 0.5
t0 = time.perf_counter()
b = Block(tri, HM.Copper(100.0), axisym=axi)
m = HeatModel(p, [b], robin=[Robin(side, area, 500.0, 4.2)])
cen = p[tri].mean(axis=1)
F = b.load(np.where((cen[:, 0] < 2e-3) & (cen[:, 1] < r0 + 2e-3), 5e7, 0.0) * b.vol, m.N)
t_setup = time.perf_counter() - t0
T = np.full(m.N, 4.2)
newton = 0
t0 = time.perf_counter()
for _ in range(40):
    T, info = m.step(T, 5e-4, F=F)
    newton += info["newton"]
t_run = time.perf_counter() - t0
print(f"{'old' if old else 'new'} N {n}{' axi' if axi else ''}: {m.N} nodes, setup {t_setup:.2f} s, run {t_run:.2f} s, Newton {newton}, "
      f"Tmax {T.max()!r} K, stored {m.energy['stored']!r}, source {m.energy['source']!r}")
if not old:
    print("   ", m.stats)
