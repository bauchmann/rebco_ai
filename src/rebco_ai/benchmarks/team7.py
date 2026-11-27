"""TEAM workshop problem 7, "Asymmetrical conductor with a hole": the geometry, the source coil and the measured
values, for the volume eddy-current solver (not in the package yet: ROADMAP, Phase 3, stage 6).

An aluminium plate 294 x 294 x 19 mm (0 <= x, y <= 294, 0 <= z <= 19 mm) of conductivity 3.526e7 S/m with a
hole of 108 x 108 mm at 18 <= x, y <= 126 mm, under a coil of 2742 ampere-turns with a sinusoidal current at
50 or 200 Hz. The coil: a rounded square of outer size 200 x 200 mm (94 <= x <= 294, 0 <= y <= 200 mm), outer
corner radius 50 mm, inner 25 mm (radial build 25 mm), 100 mm high, 30 mm above the plate (49 <= z <= 149 mm).

Source of everything here: the problem description of the Compumag Society's TEAM workshop, "Problem 7,
Asymmetrical Conductor with a Hole", https://www.compumag.org/wp/wp-content/uploads/2018/06/problem7.pdf (a
scan; fig. 1 for the geometry, its last two pages for the measured tables), read on 2026-11-27. The measurements
are usually cited as K. Fujiwara and T. Nakata, "Results for benchmark problem 7 (asymmetrical conductor with a
hole)", COMPEL 9 (1990) 137.

The tables were typed from the scan and checked against two other transcriptions:
  * the NGSolve TEAM-problems page (ngsolve.github.io/TEAM-problems/TEAM-7/team7.html), which has the 50 Hz
    values: equal, except three digits where that page differs from the scan (line A1-B1, quadrature: 2.48
    there for 2.84 at x = 18 mm and 2.26 for 2.36 at x = 288 mm; line A4-B4, quadrature: 0.664 for 0.644 at
    x = 18 mm);
  * the research code's table (``striation/team7.py``, taken from a software vendor's verification manual):
    equal, except its in-phase row of line A1-B1 at 50 Hz, which holds the 200 Hz values. The research code's
    error on that line at 50 Hz (5.7 %, not falling with the mesh) was measured against that wrong row.
The current densities at 200 Hz have no second transcription.

Phase convention of the tables: the value at omega t = 0 (in phase with the coil current) and at omega t = 90
degrees. Values as in the tables: Bz in gauss, Jy in 1e6 A/m^2; ``bz(...)`` and ``jy(...)`` return SI.
"""

import numpy as np

from ..kernels.segments import racetrack_rect

SIGMA = 3.526e7  # S/m
AMPERE_TURNS = 2742.0
FREQUENCIES = (50.0, 200.0)
PLATE = dict(x=(0.0, 0.294), y=(0.0, 0.294), z=(0.0, 0.019))
HOLE = dict(x=(0.018, 0.126), y=(0.018, 0.126))
COIL = dict(center=(0.194, 0.100), Lx=0.200, Ly=0.200, r_out=0.050, width=0.025, z0=0.049, height=0.100)
SOURCE = "TEAM workshop problem 7, Compumag Society, https://www.compumag.org/wp/wp-content/uploads/2018/06/problem7.pdf"

X_B = np.arange(0.0, 289.0, 18.0) * 1e-3  # 17 points
X_J = np.array([0.0, 18.0, 126.0, 144.0, 162.0, 180.0, 198.0, 216.0, 234.0, 252.0, 270.0, 288.0]) * 1e-3
LINES = {  # y, z in m
    "A1-B1": (0.072, 0.034), "A2-B2": (0.144, 0.034),  # Bz, 15 mm above the plate
    "A3-B3": (0.072, 0.019), "A4-B4": (0.072, 0.000),  # Jy on the top and the bottom face
}  # fmt: skip

# (line, frequency): (at omega t = 0, at omega t = 90 degrees), gauss
_BZ = {
    ("A1-B1", 50): ([-4.90, -17.88, -22.13, -20.19, -15.67, 0.36, 43.64, 78.11, 71.55, 60.44, 53.91, 52.62, 53.81, 56.91, 59.24, 52.78, 27.61],
                    [-1.16, 2.84, 4.15, 4.00, 3.07, 2.31, 1.89, 4.97, 12.61, 14.15, 13.04, 12.40, 12.05, 12.27, 12.66, 9.96, 2.36]),
    ("A1-B1", 200): ([-3.63, -18.46, -23.62, -21.59, -16.09, 0.23, 44.35, 75.53, 63.42, 53.20, 48.66, 47.31, 48.31, 51.26, 53.61, 46.11, 24.96],
                     [-1.38, 1.20, 2.15, 1.63, 1.10, 0.27, -2.28, -1.40, 4.17, 3.94, 4.86, 4.09, 3.69, 4.60, 3.48, 4.10, 0.98]),
    ("A2-B2", 50): ([-1.83, -8.50, -13.60, -15.21, -14.48, -5.62, 28.77, 60.34, 61.84, 56.64, 53.40, 52.36, 53.93, 56.82, 59.48, 52.08, 26.56],
                    [-1.63, -0.60, -0.43, 0.11, 1.26, 3.40, 6.53, 10.25, 11.83, 11.83, 11.01, 10.58, 10.80, 10.54, 10.62, 9.03, 1.79]),
    ("A2-B2", 200): ([-0.86, -7.00, -11.58, -13.36, -13.77, -6.74, 24.63, 53.19, 54.89, 50.72, 48.03, 47.13, 48.25, 51.35, 53.35, 45.37, 24.01],
                     [-1.35, -0.71, -0.81, -0.67, 0.15, 1.39, 2.67, 3.00, 4.01, 3.80, 4.00, 3.02, 2.20, 2.78, 1.58, 1.37, 0.93]),
}  # fmt: skip
# (line, frequency): (at omega t = 0, at omega t = 90 degrees), 1e6 A/m^2
_JY = {
    ("A3-B3", 50): ([0.249, 0.685, -0.015, -0.103, -0.061, -0.004, 0.051, 0.095, 0.135, 0.104, -0.321, -0.687],
                    [-0.629, -0.873, -0.593, -0.249, -0.101, -0.001, 0.087, 0.182, 0.322, 0.555, 0.822, 0.855]),
    ("A3-B3", 200): ([0.427, 0.794, 1.401, -0.035, 0.005, -0.011, 0.007, 0.027, 0.042, 0.043, 0.050, -0.321],
                     [-0.623, -0.755, -1.304, -0.229, -0.041, -0.014, -0.002, -0.000, 0.008, 0.033, 0.116, 0.893]),
    ("A4-B4", 50): ([0.461, 0.621, 1.573, 0.556, 0.237, 0.097, -0.034, -0.157, -0.305, -0.478, -0.660, -1.217],
                    [-0.662, -0.644, -1.027, -0.757, -0.364, -0.149, 0.015, 0.154, 0.311, 0.508, 0.747, 1.034]),
    ("A4-B4", 200): ([1.057, 1.597, 4.163, 1.143, 0.672, 0.307, -0.050, -0.370, -0.749, -1.205, -1.575, -2.583],
                     [-0.915, -1.036, -2.328, -1.193, -0.613, -0.259, 0.061, 0.334, 0.674, 1.064, 1.404, 2.331]),
}  # fmt: skip


def bz(line, f):
    """Measured Bz (tesla) on line "A1-B1" or "A2-B2" at f = 50 or 200 Hz: x (17,), value at omega t = 0, value
    at omega t = 90 degrees."""
    a, b = _BZ[(line, int(f))]
    return X_B.copy(), 1e-4 * np.array(a), 1e-4 * np.array(b)


def jy(line, f):
    """Measured Jy (A/m^2) on line "A3-B3" (top face) or "A4-B4" (bottom face): x (12,), value at omega t = 0,
    value at omega t = 90 degrees."""
    a, b = _JY[(line, int(f))]
    return X_J.copy(), 1e6 * np.array(a), 1e6 * np.array(b)


def points(line):
    """The measurement points of a line, (n, 3) in metres."""
    y, z = LINES[line]
    x = X_B if line in ("A1-B1", "A2-B2") else X_J
    return np.column_stack([x, np.full(len(x), y), np.full(len(x), z)])


def coil(nw=4, nh=10):
    """The source coil per ampere of the 2742 ampere-turns' current scale: ``coil().B(X)`` is the field for
    1 A in each of 2742 turns, i.e. give the model the current amplitude 1.0 for the benchmark's excitation."""
    return racetrack_rect(turns=AMPERE_TURNS, nw=nw, nh=nh, name="TEAM 7 coil", **COIL)
