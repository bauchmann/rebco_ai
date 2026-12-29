"""One compiled ACA for every compiled kernel (REORGANISATION package 4, dup. 14).

Adaptive cross approximation with partial pivoting of one block, K[rs:re, cs:ce] ~ U V^T. The loop was written
three times, once beside each compiled kernel (the point kernel of ``linalg.hmat_point``, the 2D kernels of
``em2d.hmat2d``, the boundary-element kernels of ``em3d.iron_bem``), because a compiled loop needs its kernel at
compile time. numba takes a compiled function as an ARGUMENT and compiles the loop once per kernel, with the
kernel inlined: the same machine code as the loop written out (measured: the same time to the digit), so the
loop is here once and a kernel is

    @nb.njit(nogil=True)
    def entry(args, i, j):      # the entry (i, j) of the operator; args: a tuple of whatever the kernel needs
        ...

The price: numba does not keep such a loop in its cache on disk (the key holds the kernel function, which is a
new object in every process), so each kernel's loop is compiled when a process first uses it (3.3 s for the point
kernel, 1.8 s in 2D, 4.8 s for the boundary elements on an M5; the kernels themselves stay cached).

**The guards against dead rows are an argument, because the three loops differed in nothing else and the
difference is a result** (which blocks are compressed and to what rank):

``STOP``   a row on which the residual vanishes ends the block as not compressible; the caller stores it
           exactly. The point kernel's: 1/r never vanishes, and such a row there means two images cancel.
``PROBE``  a dead row is no failure and no proof that the block is finished: the next pivot row is looked for
           on eight columns of the residual spread over the block (shifted at every probe); only if those
           vanish on every unused row is the residual taken as zero. The 2D kernels' (a field component of
           collinear elements vanishes on whole rows) and ``linalg.hmat.aca``'s.
``CHECK``  the strongest: a dead row sends the iteration to the unused row with the largest residual, every
           one looked at in full; and when the stopping test is met, 16 unused rows spread over the block are
           checked in full first, and a row whose residual exceeds four times its share of the tolerance is the
           next pivot. The boundary-element kernels': on the double layer of a body with flat faces the kernel
           vanishes on whole sub-blocks, and partial pivoting met its test with rows it had never visited still
           unresolved (8e-3 of the operator on a yoke, at any tolerance; found 2026-11-29).

Every operator keeps the guard it had, so nothing changes with this module. ``REBCO_AI_ACA_GUARD`` (stop, probe
or check) overrides the guard of every operator built while it is set: the switch for the measurement that
decides whether one guard serves all (CHECK costs 16 rows per block and can only raise a rank).
"""

import os

import numba as nb
import numpy as np

STOP, PROBE, CHECK = 0, 1, 2
_NAMES = dict(stop=STOP, probe=PROBE, check=CHECK)


def guard_for(own):
    """The guard an operator uses: its own, unless ``REBCO_AI_ACA_GUARD`` names one for all."""
    name = os.environ.get("REBCO_AI_ACA_GUARD", "").strip().lower()
    if not name:
        return own
    if name not in _NAMES:
        raise ValueError(f"REBCO_AI_ACA_GUARD is stop, probe or check, not {name!r}")
    return _NAMES[name]


@nb.njit(nogil=True)
def _worst_row(entry, args, rs, cs, m, n, used, U, V, k, nsample, shift):
    """The squared norm of the residual row and its index, worst over ``nsample`` unused rows spread evenly over
    the block (all of them if nsample >= the unused count); (0, -1) if none is unused."""
    free = np.nonzero(~used)[0]
    nf = len(free)
    if nf == 0:
        return 0.0, -1
    ns = min(nf, nsample)
    best, ib = -1.0, -1
    for a in range(ns):
        ii = free[(a * nf // ns + shift) % nf]
        r2 = 0.0
        for j in range(n):
            s = entry(args, rs + ii, cs + j)
            for q in range(k):
                s -= U[ii, q] * V[j, q]
            r2 += s * s
        if r2 > best:
            best, ib = r2, ii
    return best, ib


@nb.njit(nogil=True)
def _probe_row(entry, args, rs, cs, m, n, used, U, V, k, nprobe):
    """The largest residual on up to eight probe columns and its row, over the unused rows; (0, -1) if none is
    unused."""
    nfree = 0
    for ii in range(m):
        if not used[ii]:
            nfree += 1
    if nfree == 0:
        return 0.0, -1
    npc = min(n, 8)
    pcs = np.empty(npc, np.int64)
    for c in range(npc):
        pcs[c] = (np.int64(np.linspace(0.0, n - 1.0, npc)[c]) + nprobe) % n
    best = -1.0
    bi = -1
    for ii in range(m):
        if used[ii]:
            continue
        a = 0.0
        for c in range(npc):
            s = entry(args, rs + ii, cs + pcs[c])
            for q in range(k):
                s -= U[ii, q] * V[pcs[c], q]
            a = max(a, abs(s))
        if a > best:
            best = a
            bi = ii
    return best, bi


@nb.njit(nogil=True)
def aca_into(entry, args, rs, re, cs, ce, tol, kmax, U, V, guard):
    """ACA of the block rows rs:re, columns cs:ce of the operator ``entry(args, i, j)`` into the slots U (m, >= kmax)
    and V (n, >= kmax); only the first k columns are written. Returns k (>= 0) where the block is done, and
    -(k + 1) where it is not: ``kmax`` crosses did not meet ``tol``, or, with ``STOP``, a dead row was met."""
    m = re - rs
    n = ce - cs
    used = np.zeros(m, np.bool_)
    row = np.empty(n)
    k = 0
    norm2 = 0.0
    i = 0
    nprobe = 0
    while k < kmax:
        used[i] = True
        for j in range(n):
            s = entry(args, rs + i, cs + j)
            for q in range(k):
                s -= U[i, q] * V[j, q]
            row[j] = s
        jm = 0
        am = 0.0
        for j in range(n):
            if abs(row[j]) > am:
                am = abs(row[j])
                jm = j
        if am < 1e-300:  # a dead row
            if guard == STOP:
                return -(k + 1)
            if guard == PROBE:
                best, ib = _probe_row(entry, args, rs, cs, m, n, used, U, V, k, nprobe)
                nprobe += 1
            else:
                best, ib = _worst_row(entry, args, rs, cs, m, n, used, U, V, k, m, 0)
            if ib < 0 or best < 1e-300:
                return k
            i = ib
            continue
        piv = row[jm]
        for j in range(n):
            V[j, k] = row[j] / piv
        for ii in range(m):
            s = entry(args, rs + ii, cs + jm)
            for q in range(k):
                s -= U[ii, q] * V[jm, q]
            U[ii, k] = s
        nu2 = 0.0
        nv2 = 0.0
        for ii in range(m):
            nu2 += U[ii, k] * U[ii, k]
        for j in range(n):
            nv2 += V[j, k] * V[j, k]
        cr = 0.0
        for q in range(k):
            a = 0.0
            b = 0.0
            for ii in range(m):
                a += U[ii, k] * U[ii, q]
            for j in range(n):
                b += V[j, k] * V[j, q]
            cr += a * b
        norm2 += nu2 * nv2 + 2.0 * cr
        k += 1
        met = np.sqrt(nu2 * nv2) <= tol * np.sqrt(abs(norm2))
        if met and guard != CHECK:
            return k
        am = -1.0
        nxt = -1
        for ii in range(m):
            if not used[ii] and abs(U[ii, k - 1]) > am:
                am = abs(U[ii, k - 1])
                nxt = ii
        if nxt < 0:
            return k
        if met:  # CHECK: the stopping test sees only the crosses taken
            best, ib = _worst_row(entry, args, rs, cs, m, n, used, U, V, k, 16, nprobe)
            nprobe += 1
            if ib < 0 or best <= 16.0 * tol * tol * abs(norm2) / m:
                return k
            nxt = ib
        i = nxt
    return -(k + 1)


@nb.njit(nogil=True)
def aca_lane(entry, args, rs_a, re_a, cs_a, ce_a, km_a, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, guard, p):
    """The blocks of lane p (``linalg.hmat.compress_blocks``), each into its slots; its rank into kout, -1 where
    the block is not done (the caller stores it exactly)."""
    for a in range(lane_ptr[p], lane_ptr[p + 1]):
        b = lane_idx[a]
        m, n, km = re_a[b] - rs_a[b], ce_a[b] - cs_a[b], km_a[b]
        U = Uw[wu[b] : wu[b] + m * km].reshape((m, km))
        V = Vw[wv[b] : wv[b] + n * km].reshape((n, km))
        k = aca_into(entry, args, rs_a[b], re_a[b], cs_a[b], ce_a[b], tol, km, U, V, guard)
        kout[b] = k if k >= 0 else -1


@nb.njit(parallel=True)
def aca_par(entry, args, rs_a, re_a, cs_a, ce_a, km_a, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, guard):
    for p in nb.prange(len(lane_ptr) - 1):
        aca_lane(entry, args, rs_a, re_a, cs_a, ce_a, km_a, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, guard, p)
