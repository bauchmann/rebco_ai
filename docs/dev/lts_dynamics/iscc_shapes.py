"""The proposed interstrand model (LTS_DYNAMICS.md, section 4) against Wilson's 1/120 and the network time constants of A.P.
Verweij as quoted in E. Ravaioli's thesis (eqs. 4.37, 4.38, 4.41, 4.42). A feasibility check, not the implementation.
Run: python docs/dev/lts_dynamics/iscc_shapes.py"""

import numpy as np, scipy.linalg as sl
from numpy.polynomial import legendre as Le

MU0 = 4e-7 * np.pi
g, wg = np.polynomial.legendre.leggauss(24)


def leg(n, x):
    return Le.legval(x, np.eye(n + 1)[n])


def dleg(n, x):
    return Le.legval(x, Le.legder(np.eye(n + 1)[n]))


def ln_pair(m, w, dy):
    """int int phi_a(u) phi_b(u') ln(dist) over two lines of width w, dy apart (u, u' in -1..1, times w/2 each)"""
    a = w / 2
    if dy > 0.6 * w:
        D = 0.5 * np.log((a * (g[:, None] - g[None, :])) ** 2 + dy**2)
        F = np.array([leg(n, g) * wg for n in range(1, m + 1)])
        return a * a * F @ D @ F.T
    # graded: substitute, composite Gauss refined towards u'=u
    out = np.zeros((m, m))
    X, WX = np.polynomial.legendre.leggauss(40)
    for x, wx in zip(X, WX):
        fa = np.array([leg(n, x) for n in range(1, m + 1)])
        inner = np.zeros(m)
        for lo, hi in ((-1, x), (x, 1)):
            L = hi - lo
            s = 1.0
            for k in range(30):
                s2 = s / 2 if k < 29 else 0.0
                p = lambda t: (x - t * L) if hi == x else (x + t * L)
                t = 0.5 * (s + s2) + 0.5 * (s - s2) * g
                W = 0.5 * (s - s2) * wg * L
                y = p(t)
                inner += np.array([leg(n, y) for n in range(1, m + 1)]) @ (
                    W * 0.5 * np.log((a * (x - y)) ** 2 + dy**2)
                )
                s = s2
        out += wx * np.outer(fa, inner)
    return a * a * out


def cable(m, N, Lp, Rc, w, h, Nc=1, pitch=None):
    """R and L (per metre) of Nc stacked cables, m shapes each, unknown i(u) (A per strand); flux side tested with K=N/w i"""
    k = Lp * (N - 1) / (Rc * w * w)
    a = w / 2
    S = np.array(
        [[np.sum(wg * dleg(p, g) * dleg(q, g)) / a for q in range(1, m + 1)] for p in range(1, m + 1)]
    )
    R = np.kron(np.eye(Nc), S * (N / w) / k)
    pitch = pitch or h
    y = np.array([c * pitch + s * h / 4 for c in range(Nc) for s in (-1, 1)])
    cache = {}

    def P(d):
        d = round(d, 12)
        if d not in cache:
            cache[d] = -MU0 / (2 * np.pi) * ln_pair(m, w, d)
        return cache[d]

    L = np.zeros((Nc * m, Nc * m))
    for p in range(2 * Nc):
        for q in range(2 * Nc):
            i, j = p // 2, q // 2
            L[i * m : i * m + m, j * m : j * m + m] += 0.25 * (N / w) ** 2 * P(abs(y[p] - y[q]))
    b = np.tile(
        [np.sum(wg * leg(n, g) * a * g) * a * (N / w) for n in range(1, m + 1)], Nc
    )  # int K phi u du : flux of a uniform unit field
    return R, L, b


Lp, Rc = 0.1, 100e-6
print(
    "steady M over Wilson's 1/120 formula, shapes 1..5:",
    [
        round(
            float(
                (lambda R, L, b: b @ np.linalg.solve(R, b) / (Lp * N * (N - 1) * w * w / (120 * Rc)))(
                    *cable(m, (N := 28), Lp, Rc, (w := 15.1e-3), 1.9e-3)
                )
            ),
            5,
        )
        for m in (1, 2, 3, 5)
    ],
)
print(" N | single: LEDET  Verweij  shapes(1,3,7) | stack of 15: LEDET mu0 beta  Verweij  shapes(3) [ms]")
for N in (8, 16, 24, 28, 36, 40):
    al = N / 4
    h = 2e-3
    w = al * h
    beta = Lp / (120 * Rc) * N * (N - 1) * al
    t1 = MU0 / np.pi * (np.log(al) + 1.5) * beta / al
    t2 = 1.65e-8 * Lp * (N * N - 4 * N) / Rc
    cst = 1.0 + 0.15 * (N - 8) / 32
    tm = [
        sl.eigh(cable(m, N, Lp, Rc, w, h)[1], cable(m, N, Lp, Rc, w, h)[0], eigvals_only=True)[-1]
        for m in (1, 3, 7)
    ]
    R, L, b = cable(3, N, Lp, Rc, w, h, 15)
    ts = sl.eigh(L, R, eigvals_only=True)[-1]
    print(
        f"{N:3d} | {1e3 * t1:7.3f} {1e3 * t2:7.3f}  "
        + " ".join(f"{1e3 * x:7.3f}" for x in tm)
        + f" | {1e3 * MU0 * beta:7.2f} {1e3 * al * 15 / (al + cst * 14) * t2:7.2f} {1e3 * ts:7.2f}"
    )
