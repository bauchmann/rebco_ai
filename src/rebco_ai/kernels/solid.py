"""Solid harmonics for the local expansion of a harmonic function about a point, and what follows from the
coefficients exactly: every Cartesian derivative at the point, the gradient, the curl, a primitive.

    regular     Y_n^m(r) = r^n P_n^m(cos theta) e^(i m phi) / (n + m)!
    irregular   T_n^m(r) = (n - m)! P_n^m(cos theta) e^(i m phi) / r^(n + 1)

(P_n^m without the Condon-Shortley phase; the normalisation of W. Dehnen, J. Comput. Phys. 179 (2002) 27 and
Comput. Astrophys. Cosmol. 1 (2014) 1, in which every relation below has coefficients +-1 or 1/2.) For m < 0,
Y_n^-m = (-1)^m conj(Y_n^m), and the same for T.

    1 / |x - y| = sum_n sum_m conj(Y_n^m(y)) T_n^m(x),   |y| < |x|

so a charge q at y has, about a point x0 away from it, the LOCAL EXPANSION

    q / |x0 + h - y| = sum_n sum_m conj(Y_n^m(h)) L_n^m,      L_n^m = q T_n^m(y - x0).

Coefficients are stored for m >= 0 only (complex, index n (n + 1) / 2 + m; ``ncx(P)`` of them to degree P), the
others follow from L_n^-m = (-1)^m conj(L_n^m) for a real function. The degree-n part of the expansion IS the
n-th derivative tensor of the function at x0: 2 n + 1 numbers in place of the (n + 1) (n + 2) / 2 different
Cartesian derivatives of that order, which Laplace's equation ties together.

    dz L, dx L, dy L        the coefficients of a derivative: degree n of the result from degree n + 1
    primitive(gx, gy, gz)   the coefficients (degree >= 1) of the function whose gradient has the given ones
    cartesian(L, P)         all d^a / dx^a at x0, |a| <= P, from the coefficients (``multi_indices``)
    from_cartesian(D, P)    the reverse, exact for derivatives of a harmonic function
    rotate_real(c, Q)       the real coefficients of the same function in a rotated frame
    real / complex forms    ``to_real`` gives (P + 1)^2 real numbers c with f(x0 + h) = sum_k c_k b_k(h),
                            ``real_basis`` evaluates the b_k

The derivative relations are (with d+ = dx + i dy, d- = dx - i dy)

    [dz L]_n^m = L_(n+1)^m,     [d+ L]_n^m = L_(n+1)^(m+1),     [d- L]_n^m = -L_(n+1)^(m-1),

checked in ``tests/unit/test_kernels_solid.py`` against the polynomials themselves.
"""

from functools import cache
from math import factorial

import numba as nb
import numpy as np

__all__ = ["cartesian", "curl", "dx", "dy", "dz", "from_cartesian", "from_real", "grad", "irregular", "multi_indices", "ncx", "primitive", "real_basis",
           "regular", "rotate_real", "to_real"]  # fmt: skip


def ncx(P):
    """The number of stored (m >= 0) coefficients to degree P."""
    return (P + 1) * (P + 2) // 2


@nb.njit(cache=True, fastmath=False, inline="always")
def _irregular(x, y, z, P, out):
    """out[n (n + 1) / 2 + m] = T_n^m(x, y, z) for 0 <= m <= n <= P."""
    ir2 = 1.0 / (x * x + y * y + z * z)
    out[0] = np.sqrt(ir2)
    xy = complex(x, y) * ir2
    zr = z * ir2
    for n in range(1, P + 1):
        b = n * (n + 1) // 2
        a = b - n  # degree n - 1
        out[b + n] = (2 * n - 1) * xy * out[a + n - 1]
        out[b + n - 1] = (2 * n - 1) * zr * out[a + n - 1]
        a2 = a - n + 1  # degree n - 2
        for m in range(n - 1):
            out[b + m] = (2 * n - 1) * zr * out[a + m] - ((n - 1) * (n - 1) - m * m) * ir2 * out[a2 + m]


@nb.njit(cache=True, fastmath=False, inline="always")
def _regular(x, y, z, P, out):
    """out[n (n + 1) / 2 + m] = Y_n^m(x, y, z) for 0 <= m <= n <= P."""
    r2 = x * x + y * y + z * z
    out[0] = 1.0
    xy = complex(x, y)
    for n in range(1, P + 1):
        b = n * (n + 1) // 2
        a = b - n
        out[b + n] = xy * out[a + n - 1] / (2 * n)
        out[b + n - 1] = z * out[a + n - 1]
        a2 = a - n + 1
        for m in range(n - 1):
            out[b + m] = ((2 * n - 1) * z * out[a + m] - r2 * out[a2 + m]) / (n * n - m * m)


@nb.njit(cache=True)
def _many(X, P, reg):
    out = np.zeros((len(X), (P + 1) * (P + 2) // 2), np.complex128)
    for i in range(len(X)):
        if reg:
            _regular(X[i, 0], X[i, 1], X[i, 2], P, out[i])
        else:
            _irregular(X[i, 0], X[i, 1], X[i, 2], P, out[i])
    return out


def irregular(X, P):
    """T_n^m at the points X (k, 3) (or one point): (k, ncx(P)) complex."""
    X = np.asarray(X, float)
    return _many(np.ascontiguousarray(X.reshape(-1, 3)), P, False).reshape((*X.shape[:-1], ncx(P)))


def regular(X, P):
    """Y_n^m at the points X (k, 3) (or one point): (k, ncx(P)) complex."""
    X = np.asarray(X, float)
    return _many(np.ascontiguousarray(X.reshape(-1, 3)), P, True).reshape((*X.shape[:-1], ncx(P)))


# ------------------------------------------------------------------ derivatives and primitives of coefficients
@cache
def _index(P):
    """n and m of every stored coefficient to degree P, and where (n + 1, m - 1), (n + 1, m), (n + 1, m + 1) are."""
    n = np.concatenate([np.full(k + 1, k) for k in range(P + 1)])
    m = np.concatenate([np.arange(k + 1) for k in range(P + 1)])
    up = (n + 1) * (n + 2) // 2 + m
    return n, m, up


def dz(L):
    """Coefficients (to degree P - 1) of df/dz from those of f (..., ncx(P))."""
    P = _degree(L)
    _, _, up = _index(P - 1)
    return L[..., up]


def _dpm(L):
    """Coefficients of (dx + i dy) f and of (dx - i dy) f, for a real f."""
    P = _degree(L)
    _, m, up = _index(P - 1)
    plus = L[..., up + 1]
    lo = L[..., np.maximum(up - 1, 0)]
    # m = 0: L_(n+1)^-1 = -conj(L_(n+1)^1)
    minus = -np.where(m == 0, -np.conj(L[..., up + 1]), lo)
    return plus, minus


def dx(L):
    """Coefficients of df/dx."""
    p, q = _dpm(L)
    return 0.5 * (p + q)


def dy(L):
    """Coefficients of df/dy."""
    p, q = _dpm(L)
    return -0.5j * (p - q)


def grad(L):
    """(3, ..., ncx(P - 1)): the coefficients of the three components of grad f."""
    p, q = _dpm(L)
    return np.stack([0.5 * (p + q), -0.5j * (p - q), dz(L)])


def curl(A):
    """(3, ..., ncx(P - 1)): the coefficients of curl A from those of the components A (3, ..., ncx(P))."""
    g = [grad(A[c]) for c in range(3)]  # g[c][d] = d_d A_c
    return np.stack([g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]])


def primitive(G, f0=0.0):
    """The coefficients (..., ncx(P + 1)) of the function with gradient coefficients G (3, ..., ncx(P)) and the
    value f0 at the point. G must be a gradient (curl-free): only gz and, for the m = n terms, gx + i gy are read."""
    P = _degree(G[0])
    out = np.zeros((*G[0].shape[:-1], ncx(P + 1)), np.complex128)
    out[..., 0] = f0
    up = _index(P)[2]
    out[..., up] = G[2]
    top = np.arange(P + 1)
    k = top * (top + 1) // 2 + top  # (n, n)
    out[..., (top + 1) * (top + 2) // 2 + top + 1] = G[0][..., k] + 1j * G[1][..., k]
    return out


def _degree(L):
    k = L.shape[-1]
    P = round((float(np.sqrt(8 * k + 1)) - 3) / 2)
    if ncx(P) != k:
        raise ValueError(f"{k} is not the number of coefficients of a degree")
    return P


# ------------------------------------------------------------------------- the same on one array, compiled
@nb.njit(cache=True, inline="always")
def _grad1(L, P, gx, gy, gz):
    """gx, gy, gz (to degree P - 1) from L (to degree P): one coefficient array each."""
    for n in range(P):
        b = n * (n + 1) // 2
        u = (n + 1) * (n + 2) // 2
        for m in range(n + 1):
            p = L[u + m + 1]
            q = np.conj(L[u + 1]) if m == 0 else -L[u + m - 1]
            gx[b + m] = 0.5 * (p + q)
            gy[b + m] = -0.5j * (p - q)
            gz[b + m] = L[u + m]


@nb.njit(cache=True, inline="always")
def _primitive1(gx, gy, gz, P, out):
    """out (degrees 1 to P + 1; out[0] is not touched) from the gradient's coefficients to degree P."""
    for n in range(P + 1):
        b = n * (n + 1) // 2
        u = (n + 1) * (n + 2) // 2
        for m in range(n + 1):
            out[u + m] = gz[b + m]
        out[u + n + 1] = gx[b + n] + 1j * gy[b + n]


# ----------------------------------------------------------------------------------- real form, Cartesian form
def to_real(L):
    """(..., (P + 1)^2) real c with f(x0 + h) = sum_k c_k b_k(h), b = ``real_basis``: per degree n the 2 n + 1
    numbers [L_n^0, Re L_n^1, Im L_n^1, ..., Re L_n^n, Im L_n^n] at n^2 ... (n + 1)^2 - 1."""
    P = _degree(L)
    out = np.zeros((*L.shape[:-1], (P + 1) ** 2))
    for n in range(P + 1):
        b = n * (n + 1) // 2
        out[..., n * n] = L[..., b].real
        out[..., n * n + 1 : (n + 1) ** 2 : 2] = L[..., b + 1 : b + n + 1].real
        out[..., n * n + 2 : (n + 1) ** 2 : 2] = L[..., b + 1 : b + n + 1].imag
    return out


def from_real(c):
    """The complex coefficients (m >= 0) from the real form."""
    P = round(float(np.sqrt(c.shape[-1]))) - 1
    out = np.zeros((*c.shape[:-1], ncx(P)), np.complex128)
    for n in range(P + 1):
        b = n * (n + 1) // 2
        out[..., b] = c[..., n * n]
        out[..., b + 1 : b + n + 1] = c[..., n * n + 1 : (n + 1) ** 2 : 2] + 1j * c[..., n * n + 2 : (n + 1) ** 2 : 2]
    return out


def real_basis(h, P):
    """b_k(h) (..., (P + 1)^2) at the offsets h (..., 3): per degree [Y_n^0, 2 Re Y_n^1, 2 Im Y_n^1, ...]."""
    Y = regular(h, P)
    out = to_real(Y)
    for n in range(1, P + 1):
        out[..., n * n + 1 : (n + 1) ** 2] *= 2.0
    return out


@cache
def _rotation_samples(P):
    """Directions on the unit sphere and, per degree n, the matrix that takes the values of a harmonic polynomial
    of degree n at them to its 2 n + 1 real coefficients (least squares on 4 P + 6 points; the columns of the
    basis differ by factorials, so they are scaled before the inverse is taken)."""
    S = 4 * P + 6
    k = np.arange(S) + 0.5
    ct, ph = 1.0 - 2.0 * k / S, np.pi * (1.0 + 5.0**0.5) * k
    st = np.sqrt(1.0 - ct * ct)
    H = np.column_stack([st * np.cos(ph), st * np.sin(ph), ct])
    b = real_basis(H, P)
    inv = []
    for n in range(P + 1):
        bn = b[:, n * n : (n + 1) ** 2]
        sc = np.linalg.norm(bn, axis=0)
        inv.append(np.linalg.pinv(bn / sc) / sc[:, None])
    return H, tuple(inv)


def rotate_real(c, Q, chunk=2048):
    """The real coefficients (n, ..., (P + 1)^2) of the same functions in the frame whose axes are the rows of Q
    ((3, 3) orthonormal, or (n, 3, 3): one per point): c' with f(x0 + h) = sum_k c'_k b_k(Q h), so that the
    Cartesian derivatives that follow from c' are those along the new axes. A rotation maps the harmonic
    polynomials of a degree onto themselves, so each degree's 2 n + 1 numbers are transformed by themselves and
    nothing is truncated: the matrix of a degree is found from the basis at rotated directions (round-off, about
    1e-14 at degree 8; ``tests/unit/test_kernels_solid.py``). Real or complex c."""
    c = np.asarray(c)
    P = round(float(np.sqrt(c.shape[-1]))) - 1
    Q = np.asarray(Q, float)
    if Q.shape[-2:] != (3, 3) or Q.ndim not in (2, 3) or (Q.ndim == 3 and len(Q) != len(c)):
        raise ValueError(f"Q must be (3, 3) or ({len(c)}, 3, 3), not {Q.shape}")
    if np.abs(Q @ np.swapaxes(Q, -1, -2) - np.eye(3)).max() > 1e-10:
        raise ValueError("Q is not orthonormal (its rows are the new axes in the old frame)")
    H, inv = _rotation_samples(P)
    out = np.empty_like(c)
    if Q.ndim == 2:  # f'(h') = f(Q^T h'): the old basis at the directions Q^T h_s, fitted by the new one
        b = real_basis(H @ Q, P)
        for n in range(P + 1):
            sl = slice(n * n, (n + 1) ** 2)
            out[..., sl] = c[..., sl] @ (b[:, sl].T @ inv[n].T)
        return out
    for i in range(0, len(c), chunk):
        b = real_basis(np.einsum("sj,nji->nsi", H, Q[i : i + chunk]), P)
        ci = c[i : i + chunk].reshape(len(b), -1, c.shape[-1])
        for n in range(P + 1):
            sl = slice(n * n, (n + 1) ** 2)
            R = np.einsum("nsk,js->nkj", b[:, :, sl], inv[n])
            out[i : i + chunk, ..., sl] = np.einsum("nak,nkj->naj", ci[:, :, sl], R).reshape(c[i : i + chunk, ..., sl].shape)
    return out


@cache
def multi_indices(P):
    """The exponents (a, b, c) of d^(a+b+c) / dx^a dy^b dz^c for a + b + c <= P, ordered by total order and
    then with x first: (N, 3) integers, N = (P + 1) (P + 2) (P + 3) / 6. Order k starts at k (k + 1) (k + 2) / 6."""
    out = [(a, k - a - c, c) for k in range(P + 1) for a in range(k, -1, -1) for c in range(k - a + 1)]
    out = np.array(out, np.int64)
    out.setflags(write=False)
    return out


@cache
def _cart_blocks(P):
    """Per degree n: the matrix M (N_n, 2 n + 1) with d^alpha f(x0) = M c_n (c_n the real coefficients of that
    degree) and its pseudo-inverse. From the polynomials b_k themselves, built by the recurrence on arrays of
    monomial coefficients: d^alpha of a homogeneous polynomial at 0 is alpha! times the coefficient of h^alpha."""
    Yp = _regular_polynomials(P)
    al = multi_indices(P)
    fac = np.array([factorial(a) * factorial(b) * factorial(c) for a, b, c in al], float)
    blocks = []
    for n in range(P + 1):
        rows = np.nonzero(al.sum(axis=1) == n)[0]
        M = np.zeros((len(rows), 2 * n + 1))
        b = n * (n + 1) // 2
        for r, i in enumerate(rows):
            a_, b_, c_ = al[i]
            M[r, 0] = fac[i] * Yp[b][a_, b_, c_].real
            for m in range(1, n + 1):
                M[r, 2 * m - 1] = 2.0 * fac[i] * Yp[b + m][a_, b_, c_].real
                M[r, 2 * m] = 2.0 * fac[i] * Yp[b + m][a_, b_, c_].imag
        blocks.append((rows, M, np.linalg.pinv(M)))
    return blocks


def _regular_polynomials(P):
    """Y_n^m as arrays of monomial coefficients [a, b, c] of x^a y^b z^c, by the recurrence of ``_regular``."""
    s = P + 1

    def mul(p, a, b, c, f=1.0):
        q = np.zeros_like(p)
        q[a:, b:, c:] = p[: s - a, : s - b, : s - c]
        return f * q

    out = [None] * ncx(P)
    one = np.zeros((s, s, s), np.complex128)
    one[0, 0, 0] = 1.0
    out[0] = one
    for n in range(1, P + 1):
        b = n * (n + 1) // 2
        a = b - n
        out[b + n] = (mul(out[a + n - 1], 1, 0, 0) + mul(out[a + n - 1], 0, 1, 0, 1j)) / (2 * n)
        out[b + n - 1] = mul(out[a + n - 1], 0, 0, 1)
        a2 = a - n + 1
        for m in range(n - 1):
            p2 = out[a2 + m]
            r2p = mul(p2, 2, 0, 0) + mul(p2, 0, 2, 0) + mul(p2, 0, 0, 2)
            out[b + m] = ((2 * n - 1) * mul(out[a + m], 0, 0, 1) - r2p) / (n * n - m * m)
    return out


def cartesian(L, P=None):
    """All Cartesian derivatives at the point from the coefficients L (..., ncx(P)) of a real function:
    (..., N) in the order of ``multi_indices(P)``."""
    Pl = _degree(L)
    P = Pl if P is None else P
    c = to_real(L)
    out = np.zeros((*L.shape[:-1], len(multi_indices(P))))
    for n, (rows, M, _) in enumerate(_cart_blocks(P)):
        out[..., rows] = c[..., n * n : (n + 1) ** 2] @ M.T
    return out


def from_cartesian(D, P):
    """The coefficients (..., ncx(P)) from the Cartesian derivatives D (..., N) in the order of
    ``multi_indices(P)``: the least-squares solution per order, exact when D are the derivatives of a harmonic
    function (and then the residual ``cartesian(from_cartesian(D)) - D`` is round-off: a check of D)."""
    c = np.zeros((*D.shape[:-1], (P + 1) ** 2))
    for n, (rows, _, Mi) in enumerate(_cart_blocks(P)):
        c[..., n * n : (n + 1) ** 2] = D[..., rows] @ Mi.T
    return from_real(c)
