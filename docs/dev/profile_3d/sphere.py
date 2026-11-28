"""The sphere case of the RAT-EC verification (D. Mayr et al., "RAT-EC: Introducing a New Open-Source 3D
Volume-Integral Eddy-Current Module", submitted 2026; its public validation repository) with the volume model:
a ball of 20 mm radius, resistivity 1.77e-8 Ohm m, in a uniform field whose rate steps to 2 T/s at t = 0, followed
to 40 ms with rtol 1e-4. Measured as that repository's table does:

    eps_P    |P(40 ms) - P_exact(40 ms)| / P_exact(40 ms)
    eps_tau  the slowest time constant, fitted to P(t), against mu0 sigma a^2 / pi^2

with  P_exact(t) = P_inf (90 / pi^4) sum_n (1 - exp(-t n^2 / tau))^2 / n^4,  P_inf = 2 pi sigma a^5 Bdot^2 / 15.

    python sphere.py mesh=/path/to/ec3d_sphere_h2.npz [tol=1e-5] [dense=1] [device=gpu]

The npz meshes (p, t) are the research code's (gmsh, ``sc2d/data/ec3d_sphere_h*.npz`` in the parent repository).
Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

from rebco_ai.em3d.volume import MU0, TetMesh, VolumeModel

opt = dict(a.split("=", 1) for a in sys.argv[1:])
a, rho, Bd, t_end = 0.02, 1.77e-8, 2.0, 0.04
sig = 1.0 / rho
P_inf, tau = 2 * np.pi / 15 * sig * a**5 * Bd**2, MU0 * sig * a**2 / np.pi**2
n = np.arange(1, 201)[:, None]
shape = lambda t, tau1: (90 / np.pi**4) * np.sum((1.0 - np.exp(-np.atleast_1d(t)[None, :] * n**2 / tau1)) ** 2 / n**4, axis=0)

t0 = time.perf_counter()
d = np.load(opt["mesh"])
mesh = TetMesh(d["p"], d["t"], rho)
comp = {k: (float(opt[k]) if k == "tol" else opt[k]) for k in ("tol", "device") if k in opt}  # device=gpu: the far field on a GPU
model = VolumeModel(mesh, compress=None if opt.get("dense") else comp)
t1 = time.perf_counter()
size = "" if opt.get("dense") else f", {model.op.megabytes():.0f} MB"
print(f"{mesh.Nt} tetrahedra, {mesh.ndof} unknowns, volume {mesh.vol.sum() / (4 / 3 * np.pi * a**3) - 1:+.2%}, set-up {t1 - t0:.1f} s{size}", flush=True)
rec = model.run(t_end, B=lambda t: np.array([Bd * t, 0.0, 0.0]), rtol=float(opt.get("rtol", 1e-4)), record_all=True)
t2 = time.perf_counter()
t, P = np.array([r["t"] for r in rec]), np.array([r["P"] for r in rec])


def misfit(tau1):
    s = shape(t, tau1)
    return float(np.sum((P - (s @ P) / (s @ s) * s) ** 2))


fit = minimize_scalar(misfit, bounds=(0.2 * tau, 5.0 * tau), method="bounded", options=dict(xatol=1e-9 * tau)).x
print(f"run {t2 - t1:.1f} s, {model.stats['steps']} steps ({model.stats['rejected']} rejected), {model.stats.get('gmres', 0)} GMRES, {model.stats['factorisations']} factorisations")
print(f"eps_P at 40 ms {abs(P[-1] / (P_inf * shape(t_end, tau)[0]) - 1):.3%}, eps_tau {abs(fit / tau - 1):.3%}")
if opt.get("dense"):  # the two numbers without a time integration: the steady state of the ramp and the slowest mode
    t3 = time.perf_counter()
    steady, mode = model.power(model.steady_ramp(dBdt=[Bd, 0.0, 0.0])), model.modes(1)[0][0]
    print(f"steady power {steady / P_inf - 1:+.3%}, slowest mode {mode / tau - 1:+.3%} ({time.perf_counter() - t3:.1f} s)")
