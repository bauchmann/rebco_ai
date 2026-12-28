"""One factorisation for the near-field preconditioners: dense LAPACK where the matrix is dense enough, SuperLU otherwise.

The near field of an integral operator is sparse in name only: on an 8-tape stack (3047 unknowns) it holds 716
entries per row, 23 % of n^2, and SuperLU fills it to 57 %. SuperLU then does dense work with sparse bookkeeping, on
one thread: 0.78 s per factorisation where LAPACK's blocked, threaded LU of the same matrix as a dense array takes
0.089 s and Cholesky 0.041 s (``docs/dev/PERFORMANCE.md``, "Dense factorisation of the near field").

``factorize(A, sparse=..., spd=...)`` takes the dense route when A has at least ``DENSE_FRACTION`` of n^2 entries and
its n^2 values fit in ``DENSE_BYTES``; otherwise it calls ``sparse()`` (the caller's own SuperLU, with its ordering
and scaling, unchanged) or plain ``splu``. Both are exact factorisations, so a preconditioner built either way is
the same operator to rounding.

Where the dense route is not taken and the caller says the matrix is symmetric positive definite and asks for it
(``cholmod=True``), CHOLMOD's supernodal Cholesky (through the optional package ``cholespy``, DECISIONS D40) replaces
SuperLU: on a 3D Laplacian of 216 000 unknowns 52 s against 225 s for the factorisation and 82 ms against 3.7 s
per solve, the same solution to 4e-14 (Mac). It is used only when the matrix is checked symmetric and CHOLMOD finds
it positive definite; otherwise, or without ``cholespy``, the caller's sparse factorisation as before.
``REBCO_AI_CHOLMOD`` = ``auto`` (default) or ``off``.

``REBCO_AI_DENSE_FACTOR`` = ``auto`` (default), ``off`` (always the sparse route: the old behaviour, for comparisons)
or ``on`` (dense wherever it fits in memory).

The sparse factorisations themselves are here too since 0.122.2, so that the package calls SuperLU in one place
(docs/dev/REORGANISATION.md, package 1; ALGORITHMS.md section 10): ``splu`` (the general one), ``splu_symmetric`` (a
symmetric pattern with a strong diagonal: ordered by minimum degree on A + A^T, the pivots kept on the diagonal,
optionally scaled to a unit diagonal), ``PermutedLU`` (an ordering the caller knows from the shape of its matrix) and
``factor_solve`` (the symmetric one, checked on a solve, the general one where it fails). Each was written out in
the module that needed it first; the texts of the functions say where and what was measured there.
"""

import os
import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ["BLAS3_WEIGHT", "DENSE_BYTES", "DENSE_FRACTION", "DENSE_SMALL", "INVERT_AFTER", "CholmodFactor", "DenseFactor", "EquilibratedLU", "PermutedLU", "ScaledLU", "factor_solve", "factor_work", "factorize",
           "have_cholmod", "splu", "splu_symmetric", "use_dense"]  # fmt: skip

#: Least nnz / n^2 for the dense route. Measured on 8 cores (``docs/dev/profile_3d/dense_factor.py sweep``, job
#: 20261130_005248_dense-lu-sweep_7b5012): with about a hundred solves per factorisation, as a preconditioner has, the
#: dense route (factorisation, inverse, products) breaks even with SuperLU at 5-10 % for n = 1000-4000 and at 2-5 %
#: for n = 8000; at 20 % it is 2-5x faster, at 40 % 4-15x.
DENSE_FRACTION = 0.05
#: Largest n^2 * itemsize of the dense array (the factor overwrites it): 1 GB, i.e. n <= 11 180 in float64.
DENSE_BYTES = 1.0e9
#: Up to this n the dense route is taken whatever the density (a millisecond either way).
DENSE_SMALL = 200
#: The weight of a BLAS-3 multiply-add in ``factor_work`` against one of a sparse factorisation or of a product with the
#: compressed operator: blocked, threaded and in cache, it runs at many times their rate. Measured on the 8-tape stack
#: (8 cores): 7e10 multiply-adds per second for the dense Cholesky and its inverse, 2.2e9 for SuperLU, i.e. 32x; 1/16
#: is the conservative half of that. Counted, not timed, so that a run does not depend on the machine's load.
BLAS3_WEIGHT = 1.0 / 16.0
#: After this many solves with one factor its explicit inverse is formed (``DenseFactor._invert``): a preconditioner
#: is applied once per Krylov iteration, tens to hundreds of times, a direct solve once or twice.
INVERT_AFTER = 4


def _mode():
    return os.environ.get("REBCO_AI_DENSE_FACTOR", "auto").strip().lower()


def use_dense(n, nnz, itemsize=8):
    """Whether an n x n matrix with nnz entries is factorised dense. Below ``DENSE_FRACTION`` SuperLU's fill stays
    low enough that its serial sparse factorisation beats a threaded dense one; above it the dense one wins by a
    factor that grows with the density (``PERFORMANCE.md``)."""
    mode = _mode()
    if mode in ("off", "0", "sparse", "superlu"):
        return False
    if float(n) * n * itemsize > DENSE_BYTES:
        return False
    if mode in ("on", "1", "dense"):
        return True
    return n <= DENSE_SMALL or nnz >= DENSE_FRACTION * float(n) * n


class DenseFactor:
    """LU (partial pivoting) or Cholesky of a matrix held as a dense array; ``solve(b)`` as SuperLU's.
    ``kind``: "cholesky" or "lu". ``factor_work`` and ``nnz``: as ``factor_work`` counts them for a sparse factor."""

    def __init__(self, A, spd=False):
        dense = lambda: A.toarray(order="F") if sp.issparse(A) else np.array(A, order="F")
        a = dense()
        n = a.shape[0]
        self.n, self.kind, self.solves, self._inv = n, "lu", 0, None
        if spd:
            try:
                self._f = sla.cho_factor(a, lower=False, overwrite_a=True, check_finite=False)
                self.kind = "cholesky"
            except np.linalg.LinAlgError:  # not positive definite after all: LU (of A again: the attempt overwrote it)
                a = dense()
        if self.kind == "lu":
            self._f = sla.lu_factor(a, overwrite_a=True, check_finite=False)
        # counted as if the inverse is formed (``solve``): factorisation + inversion, at ``BLAS3_WEIGHT``; a solve is then
        # n^2 multiply-adds, reported as factors with n^2 / 2 entries (a solve is counted as 2 nnz(L + U), as SuperLU's)
        self.factor_work = BLAS3_WEIGHT * (n**3 / 2.0 if self.kind == "cholesky" else n**3)
        self.nnz = n * n / 2.0
        self.nbytes = self._f[0].nbytes

    def _invert(self):
        """The explicit inverse, in place of the factor. A solve is then one product with a dense matrix, which BLAS
        runs on all threads at memory bandwidth, where the two triangular solves of LAPACK run on one: 0.7 ms against
        4.5 ms at n = 3047, for an inversion that costs about one more factorisation."""
        c = self._f[0]
        if self.kind == "cholesky":
            potri = sla.get_lapack_funcs("potri", (c,))
            inv, info = potri(c, lower=0, overwrite_c=1)
            for i0 in range(0, self.n, 512):  # the upper triangle to the lower, by blocks of rows
                i1 = min(i0 + 512, self.n)
                inv[i0:i1, :i0] = inv[:i0, i0:i1].T
                d = inv[i0:i1, i0:i1]
                d[:] = np.triu(d) + np.triu(d, 1).T
        else:
            getri, getri_lwork = sla.get_lapack_funcs(("getri", "getri_lwork"), (c,))
            lwork, _ = getri_lwork(self.n)
            inv, info = getri(c, self._f[1], lwork=int(lwork.real), overwrite_lu=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"DenseFactor: inversion failed (info {info})")
        self._inv, self._f = inv, None

    def solve(self, b):
        b = np.asarray(b)
        dt = (self._f[0] if self._inv is None else self._inv).dtype
        if np.iscomplexobj(b) and not np.issubdtype(dt, np.complexfloating):
            return self.solve(b.real) + 1j * self.solve(b.imag)
        self.solves += 1
        if self._inv is None and self.solves > INVERT_AFTER:
            self._invert()
        if self._inv is not None:
            return self._inv @ b
        if self.kind == "cholesky":
            return sla.cho_solve(self._f, b, check_finite=False)
        return sla.lu_solve(self._f, b, check_finite=False)


def have_cholmod():
    """Whether CHOLMOD can be used: ``cholespy`` importable and ``REBCO_AI_CHOLMOD`` not ``off``."""
    if os.environ.get("REBCO_AI_CHOLMOD", "auto").strip().lower() in ("off", "0", "no"):
        return False
    try:
        import cholespy  # noqa: F401
    except ImportError:
        return False
    return True


class CholmodFactor:
    """CHOLMOD's Cholesky factorisation of a real sparse symmetric positive definite matrix; ``solve(b)`` as SuperLU's,
    for b real or complex, (n,) or (n, k). Raises ValueError if the matrix is not positive definite (CHOLMOD finds
    a pivot that is not positive)."""

    kind = "cholmod"

    def __init__(self, A):
        from cholespy import CholeskySolverD, MatrixType

        A = sp.csc_matrix(A, dtype=np.float64)
        if A.nnz >= 2**31:
            raise ValueError("CholmodFactor: more than 2^31 entries (cholespy takes 32-bit indices)")
        A.sort_indices()
        self.n = A.shape[0]
        self._c = CholeskySolverD(self.n, A.indptr.astype(np.int32), A.indices.astype(np.int32), np.ascontiguousarray(A.data), MatrixType.CSC)

    def solve(self, b):
        b = np.asarray(b)
        if np.iscomplexobj(b):
            return self.solve(b.real) + 1j * self.solve(b.imag)
        if b.ndim == 2:
            return np.column_stack([self.solve(b[:, k]) for k in range(b.shape[1])]) if b.shape[1] else np.zeros_like(b, dtype=float)
        x = np.zeros(self.n)
        self._c.solve(np.ascontiguousarray(b, dtype=np.float64), x)
        return x


def splu(A, permc_spec=None):
    """SuperLU of a sparse matrix: the general factorisation, COLAMD with partial pivoting unless another column
    ordering is named (``permc_spec``, SuperLU's names). The one place where the package calls it."""
    A = A if sp.issparse(A) and A.format == "csc" else sp.csc_matrix(A)
    return spla.splu(A) if permc_spec is None else spla.splu(A, permc_spec=permc_spec)


class ScaledLU:
    """A factorisation of S A S with a diagonal S, used as one of A. ``L`` and ``U`` are the factors of the scaled
    matrix, for ``factor_work``."""

    def __init__(self, lu, scale):
        self.lu, self.scale, self.L, self.U = lu, scale, lu.L, lu.U

    def solve(self, v):
        return self.scale * self.lu.solve(self.scale * v)


def splu_symmetric(A, scale=True, pivot=0.0):
    """SuperLU for a matrix with a symmetric pattern and a strong diagonal: ordered by minimum degree on A + A^T
    (``MMD_AT_PLUS_A``), in SuperLU's symmetric mode, a pivot leaving the diagonal only where it is below ``pivot``
    times the column's largest entry.

    scale: first scaled to a unit diagonal, S A S with S = |diag|^-1/2 (returns a ``ScaledLU``). With that and
    pivot = 0 a symmetric positive definite or quasi-definite matrix has an LDL^T in any symmetric ordering, and a
    fill-reducing one is far sparser than COLAMD where the near field of an element spans many others: 20 turns of
    a wound coil 11 s against minutes (``Model3D``, whose matrix is positive on T and psi and negative on V); a
    ball of 18 239 tetrahedra 1.35 s and 30 million entries against 3.4 s and 39 million (``VolumeModel``,
    PERFORMANCE 2026-11-28). pivot = 0.01 without scaling is the heat model's along lines: a third of COLAMD's fill.

    Raises RuntimeError on a zero pivot (SuperLU's): the caller then takes ``splu``. Nothing here checks that the
    matrix is what it is said to be; ``factor_solve`` checks a solve."""
    A = A if sp.issparse(A) and A.format == "csc" else sp.csc_matrix(A)
    opts = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=pivot, options=dict(SymmetricMode=True))
    if not scale:
        return spla.splu(A, **opts)
    sc = 1.0 / np.sqrt(np.maximum(np.abs(A.diagonal()), 1e-300))
    return ScaledLU(spla.splu((sp.diags(sc) @ A @ sp.diags(sc)).tocsc(), **opts), sc)


def factor_solve(A, b, rtol=1e-8, pivot=0.01):
    """(factorisation, A^-1 b): ``splu_symmetric`` without scaling, accepted only if its solve is finite and leaves
    max |A x - b| <= rtol max |b|; otherwise, or on a zero pivot, the general ``splu``. For matrices that are
    usually of the symmetric kind and sometimes not (the heat model's step along lines, where this rule is from)."""
    try:
        lu = splu_symmetric(A, scale=False, pivot=pivot)
        x = lu.solve(b)
        if np.all(np.isfinite(x)) and np.abs(A @ x - b).max() <= rtol * max(np.abs(b).max(), 1e-300):
            return lu, x
    except RuntimeError:
        pass
    lu = splu(A)
    return lu, lu.solve(b)


class PermutedLU:
    """SuperLU of A[p][:, p] in the order given, with no column ordering of its own; ``solve`` as SuperLU's, in the
    caller's numbering. For a matrix whose shape the caller knows: the 2D iron's Jacobian with its dense boundary
    block ordered last took 0.2 s this way against 1.2 s with SuperLU's own ordering, which spent its time on the
    fill that block makes (a yoke of 12 000 triangles with 422 boundary elements)."""

    def __init__(self, A, perm):
        self.p = np.asarray(perm)
        self.lu = spla.splu(sp.csr_matrix(A)[self.p][:, self.p].tocsc(), permc_spec="NATURAL")

    def solve(self, b):
        x = np.empty_like(b, dtype=float)
        x[self.p] = self.lu.solve(np.asarray(b, float)[self.p])
        return x


class EquilibratedLU:
    """Dense LU of a small block whose rows and columns are in different units, after ``sweeps`` rounds of scaling
    every row and column by the root of its largest entry. For the dense Schur complements of the 2D model's
    compressed preconditioners (the group rows and the circuit border: volts, amperes and whatever the network
    has; two copies of this until 0.122.8). LAPACK's warning of ill-conditioning is not raised here: the block is
    part of a preconditioner, and GMRES's true residual is what judges it. A block of no rows solves to nothing."""

    def __init__(self, S, sweeps=4):
        n = S.shape[0]
        r, c = np.ones(n), np.ones(n)
        for _ in range(sweeps):
            r /= np.sqrt(np.max(np.abs(r[:, None] * S * c[None, :]), axis=1, initial=0.0).clip(1e-300))
            c /= np.sqrt(np.max(np.abs(r[:, None] * S * c[None, :]), axis=0, initial=0.0).clip(1e-300))
        self.r, self.c = r, c
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sla.LinAlgWarning)
            self.lu = sla.lu_factor(r[:, None] * S * c[None, :], check_finite=False) if n else None

    def solve(self, b):
        return self.c * sla.lu_solve(self.lu, self.r * b, check_finite=False) if self.lu is not None else b.copy()


def _symmetric(A, rtol=1e-12):
    """Hermitian (symmetric if real): what Cholesky needs. A complex symmetric matrix is not, and would be factorised
    as the Hermitian matrix of its upper triangle."""
    if sp.issparse(A):
        d = abs(A - A.conj().T)
        return d.nnz == 0 or float(d.max()) <= rtol * float(abs(A).max())
    return bool(np.max(np.abs(A - A.conj().T)) <= rtol * np.max(np.abs(A)))


def factorize(A, sparse=None, spd=False, cholmod=False):
    """A factorisation of the square matrix A with ``solve(b)``.

    sparse: a function returning the caller's sparse factorisation (anything with ``solve``), called when the dense
    route is not taken; default ``splu(A)``. spd: True if A is symmetric positive definite: the dense route then
    uses Cholesky, after checking symmetry (Cholesky reads one triangle only), and LU if A is not symmetric or a
    pivot is not positive. cholmod: on the sparse route, CHOLMOD for a real A that is spd and checked symmetric
    (``CholmodFactor``), the caller's sparse factorisation if CHOLMOD is not installed or finds A not positive
    definite. A is not modified."""
    n = A.shape[0]
    nnz = A.nnz if sp.issparse(A) else int(np.count_nonzero(A))
    if use_dense(n, nnz, np.dtype(A.dtype).itemsize):
        return DenseFactor(A, spd=bool(spd) and _symmetric(A))
    if cholmod and spd and not np.iscomplexobj(A) and sp.issparse(A) and have_cholmod() and _symmetric(A):
        try:
            return CholmodFactor(A)
        except ValueError:  # not positive definite after all, or too large for 32-bit indices
            pass
    if sparse is not None:
        return sparse()
    return splu(A)


def factor_work(f):
    """(multiply-adds of the factorisation, entries of the factors) of a ``factorize`` result: counted, not timed, so
    that a cost model built on them does not depend on the load of the machine. For SuperLU (or anything with
    sparse ``L`` and ``U``): the sum over the pivots of (column of L) x (row of U), and nnz(L) + nnz(U)."""
    if isinstance(f, DenseFactor):
        return f.factor_work, f.nnz
    if isinstance(f, CholmodFactor):
        raise TypeError("factor_work: CHOLMOD does not expose its factor; a caller with a cost model must not ask for cholmod")
    L, U = f.L, f.U
    return float(np.diff(L.indptr) @ np.bincount(U.indices, minlength=L.shape[0])), L.nnz + U.nnz
