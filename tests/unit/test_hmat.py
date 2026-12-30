"""``linalg.hmat``: the H-matrix of a caller-supplied kernel, against the dense matrices it replaces.

The references are this repository's own dense builders (``kernels.log2d.potential_matrix``,
``kernels.ring.potential_matrix_axi``), which are tested against closed forms and the research code elsewhere.
What is tested here is the compression: that the partition covers every entry once, that the stored near field
is the exact kernel, that the low-rank blocks meet the tolerance asked for, and that the storage scales as the
memory estimates assume. Ported from the research code's tests/test_hmat.py (KernelHMatrix half).

Tolerances: the ACA stops when a block's last update is below ``tol`` of the block's norm, which bounds the
block's error by a small multiple of ``tol`` times its norm. At ``tol`` = 1e-7 the whole matrix is asserted to
1e-6 in the Frobenius norm and entry by entry to 1e-5 of the largest entry (measured: 2e-8 and 3e-9). Stored
entries are the kernel's own: 1e-14.
"""

import numpy as np
import pytest

from rebco_ai.kernels import log2d, ring
from rebco_ai.linalg.hmat import KernelHMatrix, aca, block_partition, cluster_tree


def tape_stack(ne=16, nt=60, w=2e-3, gap=2e-4):
    return np.array([[-0.5 * w + i * w / ne, j * gap, -0.5 * w + (i + 1) * w / ne, j * gap] for j in range(nt) for i in range(ne)])


def winding(npan, nt=19, ne=8, pitch=109e-6, w=12e-3, zp=12.5e-3, z0=1.256, r0=0.1118, r1=0.1680, nf=380):
    """Pancakes of a long thin solenoid in the meridional plane (z, r): turns of 12 mm tape at a pitch of
    0.109 mm, pancakes 12.5 mm apart. A band much longer than wide: the geometry in which a cluster tree is
    effectively one-dimensional. (The research code's test mesh, a winding of 380 such pancakes.)"""
    out = []
    for j in range(npan):
        rin = r0 + j / (nf - 1) * (r1 - r0) - 0.5 * nt * pitch
        ze = z0 + j * zp + np.linspace(0.0, w, ne + 1)
        out += [(ze[i], rin + k * pitch, ze[i + 1], rin + k * pitch) for k in range(nt) for i in range(ne)]
    return np.array(out)


def centres(E):
    return np.column_stack([0.5 * (E[:, 0] + E[:, 2]), 0.5 * (E[:, 1] + E[:, 3])])


def kern_cart(E, F=None):
    F = E if F is None else F
    return lambda I, J: log2d.potential_matrix(E[I], F[J])


def kern_axi(E, order=12, F=None):
    F = E if F is None else F
    return lambda I, J: ring.potential_matrix_axi(E[I], F[J], order=order)


@pytest.fixture(scope="module")
def w8():
    """The 8-pancake winding (1216 elements), its dense ring-kernel matrix and both storage flavours of its
    H-matrix, with a cheaper kernel for the ACA samples than for the stored near field (Gauss order 4 against
    12: at the admissibility distance the order-4 entries are exact to far below the tolerance)."""
    E = winding(8)
    X = centres(E)
    kw = dict(kernel_near=kern_axi(E, 12), leaf=64, tol=1e-7)
    return dict(E=E, P=ring.potential_matrix_axi(E, order=12), plain=KernelHMatrix(X, kern_axi(E, 4), sym=False, **kw),
                sym=KernelHMatrix(X, kern_axi(E, 4), sym=True, **kw))  # fmt: skip


def test_cluster_tree_and_partition_are_consistent():
    """The tree is a permutation and the partition covers every entry exactly once: the invariant that makes
    the product a product. And the partition of a set with itself is symmetric, which sym=True needs."""
    rng = np.random.default_rng(1)
    X = rng.random((1200, 3)) * np.array([100.0, 1.0, 1.0])  # elongated: a compact blob has no far blocks
    perm, st, en, lo, hi, kids = cluster_tree(X, leaf=64)
    assert np.array_equal(np.sort(perm), np.arange(len(X)))
    assert all(en[i] - st[i] <= 64 for i in range(len(st)) if kids[i][0] < 0)
    lr, dn = block_partition(lo, hi, kids, eta=1.5)
    cover = np.zeros((len(X), len(X)), np.int64)
    for s, t in lr + dn:
        cover[st[s] : en[s], st[t] : en[t]] += 1
    assert np.all(cover == 1)
    assert len(lr) > 50
    assert set(lr) == {(t, s) for s, t in lr} and set(dn) == {(t, s) for s, t in dn}
    assert not any(s == t for s, t in lr)  # a cluster is never far from itself


def test_partition_between_two_point_sets_covers_every_entry_once():
    """An image term: rows on the points, columns on their mirror images, each with its own tree."""
    rng = np.random.default_rng(2)
    X = rng.random((700, 2)) * np.array([50.0, 1.0]) + np.array([0.01, 0.0])  # reaching the mirror plane: some near blocks
    Y = X * np.array([-1.0, 1.0])
    _, st, en, lo, hi, kids = cluster_tree(X, leaf=32)
    _, st2, en2, lo2, hi2, kids2 = cluster_tree(Y, leaf=32)
    lr, dn = block_partition(lo, hi, kids, 1.5, lo2, hi2, kids2)
    cover = np.zeros((700, 700), np.int64)
    for s, t in lr + dn:
        cover[st[s] : en[s], st2[t] : en2[t]] += 1
    assert np.all(cover == 1) and len(lr) > 5 and len(dn) > 0  # mirrored sets are mostly far: few, large blocks


def test_aca_on_blocks_of_known_rank():
    """An exactly rank-3 block is found with rank 3 or 4 and reproduced to rounding; a zero block has rank 0;
    a block with dead rows (rows of zeros, which the pivot search runs into) is not a failure; a full-rank
    block stopped by kmax says so."""
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((40, 3)), rng.standard_normal((50, 3))
    K = A @ B.T
    rows, cols = np.arange(40), np.arange(50)
    U, V, ok = aca(lambda I, J: K[np.ix_(I, J)], rows, cols, 1e-12, 30)
    assert ok and U.shape[1] in (3, 4)
    assert np.abs(U @ V.T - K).max() < 1e-11 * np.abs(K).max()
    U, V, ok = aca(lambda I, J: np.zeros((len(I), len(J))), rows, cols, 1e-12, 30)
    assert ok and U.shape[1] == 0
    # dead rows first (the research code gave up after six and returned a zero block), and a block that lives
    # in one corner only, which neither the first row nor the first column sees
    Kd = K.copy()
    Kd[:12] = 0.0
    Kc = np.zeros_like(K)
    Kc[25:, 30:] = K[25:, 30:]
    for Kx in (Kd, Kc):
        U, V, ok = aca(lambda I, J, Kx=Kx: Kx[np.ix_(I, J)], rows, cols, 1e-12, 30)
        assert ok and 3 <= U.shape[1] <= 5
        assert np.abs(U @ V.T - Kx).max() < 1e-11 * np.abs(K).max()
    F = rng.standard_normal((40, 50))
    U, V, ok = aca(lambda I, J: F[np.ix_(I, J)], rows, cols, 1e-12, 10)
    assert not ok and U.shape[1] == 10


@pytest.mark.parametrize("sym", [False, True])
def test_cartesian_kernel_against_the_dense_matrix(sym):
    E = tape_stack()
    h = KernelHMatrix(centres(E), kern_cart(E), leaf=64, tol=1e-7, sym=sym)
    P = log2d.potential_matrix(E)
    assert h.nlr > 5 and h.n_unconverged == 0
    assert np.abs(h.to_dense() - P).max() < 1e-5 * np.abs(P).max()
    assert np.linalg.norm(h.to_dense() - P) < 1e-6 * np.linalg.norm(P)


@pytest.mark.parametrize("sym", [False, True])
def test_near_blocks_in_single_precision(sym):
    """``near_dtype="float32"`` (0.114.1): the stored blocks at half the memory, summed in float64. Against the
    same operator in float64: the product differs by the rounding of the entries (6e-8 each; asked 1e-6 of the
    largest row of the product), and the stored blocks take half the bytes."""
    E = tape_stack()
    h64 = KernelHMatrix(centres(E), kern_cart(E), leaf=64, tol=1e-7, sym=sym)
    h32 = KernelHMatrix(centres(E), kern_cart(E), leaf=64, tol=1e-7, sym=sym, near_dtype="float32")
    assert h32.Df.dtype == np.float32 and h32.Df.nbytes * 2 == h64.Df.nbytes and h32.dense_entries == h64.dense_entries
    q = np.random.default_rng(3).standard_normal(h64.Nc)
    assert 0.0 < np.abs(h32.apply(q) - h64.apply(q)).max() < 1e-6 * np.abs(h64.apply(q)).max()
    with pytest.raises(ValueError, match="near_dtype"):
        KernelHMatrix(centres(E), kern_cart(E), leaf=64, tol=1e-7, near_dtype="float16")


@pytest.mark.parametrize("flavour", ["plain", "sym"])
def test_ring_kernel_against_the_dense_matrix(w8, flavour):
    h, P = w8[flavour], w8["P"]
    assert h.nlr > 50 and h.n_unconverged == 0
    assert np.abs(h.to_dense() - P).max() < 1e-5 * np.abs(P).max()
    assert np.linalg.norm(h.to_dense() - P) < 1e-6 * np.linalg.norm(P)


def test_columns_on_a_second_point_set():
    """Sources at mirrored positions, as an image term has them: the product against the dense block, for a
    mirror plane close to the conductor (the image is a near interaction) and far from it."""
    for z0 in (0.004, 1.256):
        E = winding(6, z0=z0)
        F = ring._mirror_z(E, -1.0)
        h = KernelHMatrix(centres(E), kern_axi(E, 12, F), Y=centres(F), leaf=64, tol=1e-8)
        P = ring.potential_matrix_axi(E, F, order=12)
        q = np.random.default_rng(3).standard_normal(len(E))
        assert h.nlr >= 1  # far from the plane the whole image is ONE far block
        assert np.linalg.norm(h.apply(q) - P @ q) < 1e-7 * np.linalg.norm(P @ q)


def test_symmetric_storage_halves_and_symmetrises(w8):
    """sym=True stores one of each (s, t) / (t, s) pair: the low-rank storage halves and the operator is
    symmetric to rounding, which the unsymmetrised one is only to the ACA tolerance. The transpose must be
    applied only where a pair is stored once (the research code's first version applied it to every
    off-diagonal block, an error of 0.87 relative that only the comparison of BOTH flavours with the dense
    matrix shows)."""
    a, b = w8["plain"], w8["sym"]
    assert b.storage < 0.55 * a.storage
    assert 0.5 < b.dense_entries / a.dense_entries < 0.85  # diagonal near blocks are stored whole
    Da, Db = a.to_dense(), b.to_dense()
    scale = np.abs(Da).max()
    assert np.abs(Da - Db).max() < 1e-5 * scale
    assert np.abs(Db - Db.T).max() < 1e-12 * scale
    assert np.abs(Da - Da.T).max() > 1e-10 * scale


def test_the_near_part_is_the_exact_kernel_on_its_pattern(w8):
    """What a preconditioner is factorised from: every stored entry is the kernel itself, not an
    approximation, the matrix is symmetric, and both storage flavours give the same one."""
    C, P = w8["sym"].near_csr().toarray(), w8["P"]
    m = C != 0.0
    assert 0 < m.sum() < 0.5 * m.size
    assert np.abs(C[m] - P[m]).max() < 1e-14 * np.abs(P).max()
    assert np.abs(C - C.T).max() < 1e-14 * np.abs(P).max()
    assert np.abs(C - w8["plain"].near_csr().toarray()).max() < 1e-14 * np.abs(P).max()


def test_the_diagonal_is_an_ordinary_entry(w8):
    """For a Galerkin potential matrix the self term is the largest entry of its row."""
    d = np.diag(w8["sym"].to_dense())
    ref = np.diag(w8["P"])
    assert np.all(d > 0)
    assert np.abs(d / ref - 1.0).max() < 1e-12


def test_ranks_stay_flat_and_blocks_grow_linearly(w8):
    """The assumption under every memory estimate: on a long thin winding the ranks do not grow with N and
    the number of blocks grows linearly. (Research code: mean rank 8.6 to 8.9 from N = 608 to 12160.)"""
    rk, nblk, ns = [], [], []
    for npan in (2, 4, 8):
        E = winding(npan)
        h = w8["sym"] if npan == 8 else KernelHMatrix(centres(E), kern_axi(E, 4), kernel_near=kern_axi(E, 12), leaf=64, tol=1e-7, sym=True)
        rk.append(h.ranks.mean())
        nblk.append(h.nlr + h.ndn)
        ns.append(h.N)
    assert max(rk) < 1.5 * min(rk)
    growth = [(b2 / b1) / (n2 / n1) for b1, b2, n1, n2 in zip(nblk, nblk[1:], ns, ns[1:])]
    assert all(0.7 < g < 1.4 for g in growth)


def test_product_of_several_columns_and_in_threads():
    """A product of an (N, k) array equals k products, and the threaded product equals the serial one (it is
    the same arithmetic in another order: 1e-13)."""
    E = tape_stack(nt=40)
    X = centres(E)
    h1 = KernelHMatrix(X, kern_cart(E), leaf=32, tol=1e-8, sym=True)
    h3 = KernelHMatrix(X, kern_cart(E), leaf=32, tol=1e-8, sym=True, threads=3)
    Q = np.random.default_rng(4).standard_normal((len(E), 3))
    Y = h1.apply(Q)
    assert Y.shape == Q.shape
    for k in range(3):
        assert np.abs(Y[:, k] - h1.apply(Q[:, k])).max() < 1e-13 * np.abs(Y).max()
    assert np.abs(h3.apply(Q) - Y).max() < 1e-13 * np.abs(Y).max()


def test_a_block_that_does_not_compress_and_does_not_fit_raises():
    """A kernel with noise in its far field has full-rank admissible blocks, and ACA stops at kmax without
    having met the tolerance. Such a block is stored exactly where there is room (and the operator stays
    right: the research code kept the rank-kmax factors, wrong here by ten times the entries), and with no
    room the constructor raises instead of allocating or approximating."""
    X = np.column_stack([np.linspace(0.0, 100.0, 600), np.zeros(600)])
    noise = np.random.default_rng(5).standard_normal((600, 600))
    kern = lambda I, J: noise[np.ix_(I, J)]
    h = KernelHMatrix(X, kern, leaf=32, tol=1e-9, kmax=40, dense_max=10**6)
    assert h.n_unconverged > 0
    assert np.abs(h.to_dense() - noise).max() < 1e-12
    with pytest.raises(RuntimeError, match="did not compress"):
        KernelHMatrix(X, kern, leaf=32, tol=1e-9, kmax=40, dense_max=100)


def test_a_block_on_which_the_kernel_vanishes_is_not_stored():
    """The field component along a line of collinear elements is exactly zero: such blocks cost nothing, and
    the rest of the operator is unaffected."""
    X = np.column_stack([np.linspace(0.0, 100.0, 600), np.zeros(600)])
    K = 1.0 / (1.0 + np.abs(X[:, None, 0] - X[None, :, 0]))
    K[:300, 300:] = 0.0
    h = KernelHMatrix(X, lambda I, J: K[np.ix_(I, J)], leaf=32, tol=1e-10)
    assert h.n_zero > 0
    assert np.abs(h.to_dense() - K).max() < 1e-9


def _python_block_partition(lo, hi, kids, eta=1.5, lo2=None, hi2=None, kids2=None):
    """``block_partition`` as it was until 0.122.45 (a Python loop of its own), for the one compiled partition to be
    checked against. The distance of two boxes is the square root of the sum of squares taken in order, as the
    compiled loop takes it, and NOT ``np.linalg.norm`` as the old loop had it: numpy's norm rounds its sum
    differently from one CPU to another (it failed on one of GitLab's x86 runners and passed on another and on the
    Mac, 0.122.46), and on a regular grid the last bit decides whether a pair is admissible. Either decision is a
    valid partition; the test is of the logic, which must not depend on the machine."""
    two = lo2 is not None
    lo_t, hi_t, kids_t = (lo2, hi2, kids2) if two else (lo, hi, kids)
    diam_s = np.linalg.norm(hi - lo, axis=1)
    diam_t = np.linalg.norm(hi_t - lo_t, axis=1)
    lr, dn = [], []
    stack = [(0, 0)]
    while stack:
        s, t = stack.pop()
        g2 = 0.0
        for g in np.maximum(0.0, np.maximum(lo[s] - hi_t[t], lo_t[t] - hi[s])):
            g2 += float(g) * float(g)
        dist = float(np.sqrt(g2))
        if dist > 0 and min(diam_s[s], diam_t[t]) <= eta * dist:
            lr.append((s, t))
            continue
        ls, rs_ = kids[s]
        lt, rt = kids_t[t]
        if ls < 0 and lt < 0:
            dn.append((s, t))
        elif ls < 0:
            stack += [(s, lt), (s, rt)]
        elif lt < 0:
            stack += [(ls, t), (rs_, t)]
        else:
            stack += [(ls, lt), (ls, rt), (rs_, lt), (rs_, rt)]
    return lr, dn


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("grid", [False, True])
def test_the_one_partition_is_the_python_loop_it_replaced(d, grid):
    """``linalg.hmat.partition`` behind ``block_partition``: the same pairs in the same order as the Python loop, on
    one tree and between two, in 2D and 3D, on random points and on a regular grid, where a box's diameter EQUALS
    eta times a distance and the last bit of the distance decides (so the reference takes the distance by the same
    arithmetic as the compiled loop: see ``_python_block_partition``)."""
    rng = np.random.default_rng(11 + d)
    if grid:
        ax = [np.arange(n) * 1e-3 for n in ((48, 32) if d == 2 else (16, 12, 8))]
        X = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, d)
    else:
        X = rng.uniform(0.0, 1.0, (1500, d)) * np.array([1.0, 0.4, 0.1][:d])
    Y = X * np.array([1.0, -1.0, 1.0][:d]) + np.array([0.0, -2e-3, 0.0][:d])  # a mirror image just below
    _, _, _, lo, hi, kids = cluster_tree(X, 16)
    _, _, _, lo2, hi2, kids2 = cluster_tree(Y, 24)
    for eta in (1.5, 1.0, 2.0):
        lr, dn = block_partition(lo, hi, kids, eta)
        lr0, dn0 = _python_block_partition(lo, hi, kids, eta)
        assert len(lr) > 50 and lr == lr0 and dn == dn0
        lr, dn = block_partition(lo, hi, kids, eta, lo2, hi2, kids2)
        lr0, dn0 = _python_block_partition(lo, hi, kids, eta, lo2, hi2, kids2)
        assert len(lr) > 50 and lr == lr0 and dn == dn0
