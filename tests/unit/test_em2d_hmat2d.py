"""``em2d.hmat2d``: the 2D kernels as compiled entry functions, and the H-matrix that holds all image terms in one.

The entries are checked against the numpy kernels the dense path uses (``log2d``, ``ring``), which are themselves
checked against quadrature and closed forms (test_kernels_log2d.py, test_kernels_ring.py). Tolerances: the
Cartesian entries are the same closed forms term by term (1e-14 of the largest entry); the ring kernel's complete
elliptic integrals come from the arithmetic-geometric mean here and from scipy there, so entries agree to rounding
of the LARGEST entry (1e-13), not of each: a small entry formed by cancellation (B_r beside a band) moves by more,
relative to itself. The H-matrices are checked against the dense operators to their ACA tolerance.
"""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet, hmat2d
from rebco_ai.kernels import log2d, ring
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials.critical_current import KcConst


def _segments(rng, n, r0=0.02):
    """Random short segments, a run of collinear ones (exactly parallel pairs, touching ends), and some near the
    axis (y read as the radius in axisymmetry)."""
    c = rng.uniform([0.0, r0], [0.05, r0 + 0.05], (n, 2))
    a = rng.uniform(0.0, np.pi, n)
    L = rng.uniform(1e-4, 3e-3, n)
    E = np.column_stack([c[:, 0] - 0.5 * L * np.cos(a), c[:, 1] - 0.5 * L * np.sin(a), c[:, 0] + 0.5 * L * np.cos(a), c[:, 1] + 0.5 * L * np.sin(a)])
    k = np.arange(12) * 1e-3
    E[:12] = np.column_stack([k, np.full(12, r0), k + 1e-3, np.full(12, r0)])
    E[12:18] = np.column_stack([np.full(6, 0.01), 1e-4 + np.arange(6) * 2e-4, np.full(6, 0.0105), 2e-4 + np.arange(6) * 2e-4])
    return E


@pytest.fixture(scope="module")
def segs():
    return _segments(np.random.default_rng(3), 120)


def test_the_potential_entries_are_the_dense_paths(segs):
    E = segs
    idx = np.arange(len(E))
    for kind, prm, ref in ((hmat2d.P_CART, (0, 12, True, 2.0), log2d.potential_matrix(E, E)),
                           (hmat2d.P_AXI, (0, 12, True, 2.0), ring.potential_matrix_axi(E, E)),
                           (hmat2d.P_AXI, (0, 12, False, 2.0), ring.potential_matrix_axi(E, E, graded=False)),
                           (hmat2d.P_AXI, (0, 6, True, 2.0), ring.potential_matrix_axi(E, E, order=6))):  # fmt: skip
        got = hmat2d.block(kind, E, E[None], np.ones(1), idx, idx, prm)
        # the closed form of the dense path carries (d/L)^2 eps on the distant entries, which graded Gauss does not
        tol = 1e-12 if kind == hmat2d.P_CART else 1e-13
        assert np.abs(got - ref).max() < tol * np.abs(ref).max()


def test_the_field_entries_are_the_dense_paths(segs):
    E = segs
    idx = np.arange(len(E))
    px, py = 0.5 * (E[:, 0] + E[:, 2]), 0.5 * (E[:, 1] + E[:, 3])
    R = np.column_stack([px, py, px, py])
    for kind, graded, ref in ((hmat2d.B_CART, True, log2d.field_matrix(px, py, E)),
                              (hmat2d.B_AXI, True, ring.field_matrix_axi(px, py, E, order=8)),
                              (hmat2d.B_AXI, False, ring.field_matrix_axi(px, py, E, order=8, graded=False))):  # fmt: skip
        scale = max(np.abs(ref[0]).max(), np.abs(ref[1]).max())
        for comp in (0, 1):
            got = hmat2d.block(kind, R, E[None], np.ones(1), idx, idx, (comp, 8, graded, 2.0))
            assert np.abs(got - ref[comp]).max() < 1e-13 * scale


def test_distant_log_entries_have_no_noise_floor():
    """The closed form of int int ln|x - y| over two segments is a difference of terms (d/L)^2 larger than the
    entry: 3e-10 relative at 1000 lengths. Summed over odd images, which cancel, that floor reached the ACA
    tolerance (a 64 x 64 block went to rank 37 at tol 1e-10, against 9). The compiled entry integrates distant
    pairs by graded Gauss: checked against a 25-point rule, and the closed form shown to be worse there."""
    L = 1.5e-4
    e = np.array([0.01, 0.01, 0.01 + L, 0.01 + 0.3 * L])
    worst_closed = worst = 0.0
    for q in (2.5, 4.0, 20.0, 300.0, 1000.0):
        f = e + np.array([q * 1.3 * L, 0.7 * q * L, q * 1.3 * L - 0.2 * L, 0.7 * q * L + 0.9 * L])
        ref = hmat2d._gauss_log_pair(*e, *f, 25)
        worst = max(worst, abs(hmat2d.p_cart_pair(*e, *f, True, 2.0) / ref - 1.0))
        worst_closed = max(worst_closed, abs(log2d.seg_seg_pair(*e, *f) / ref - 1.0))
    assert worst < 2e-15 and worst_closed > 1e-11


def test_the_elliptic_integrals():
    from scipy.special import ellipe, ellipkm1

    for p in (0.0 + 1e-300, 1e-16, 1e-9, 1e-3, 0.1, 0.5, 0.8, 1.0):
        K, E = hmat2d.ellip_ke(p)
        assert K == pytest.approx(ellipkm1(p), rel=2e-15)
        assert E == pytest.approx(ellipe(1.0 - p), rel=1e-14)


def _model(metric, images, compress, ne=32, npan=8):
    law = PowerLaw(KcConst(2e5), n=25.0)
    if metric == "axi":
        sh = [Sheet((0.002 + k * 4e-3, 0.11 + k * 2e-4), (0.002 + k * 4e-3 + 3e-3, 0.11 + k * 2e-4), law, group=k, ne=ne) for k in range(npan)]
    else:
        sh = [Sheet((3e-3 + k * 3e-3, 4e-3 + k * 1e-3), (5e-3 + k * 3e-3, 6e-3 + k * 1e-3), law, group=k, ne=ne) for k in range(npan)]
    return Model2D(sh, [dict(circuit=0, weight=1.0)] * npan, metric=metric, images=images, compress=compress)


@pytest.mark.parametrize("metric,images", [("cart", Images.quarter_odd()), ("cart", Images.sector(6, mirror=1.0)), ("cart", Images.sector(4, antiperiodic=False)),
                                           ("axi", Images.half_even_x()), ("axi", Images.half_odd_x())])  # fmt: skip
def test_one_matrix_of_all_images_is_the_dense_operator(metric, images):
    """Mirrors and rotations, every image near the conductor (the sheets sit 2-5 mm from the planes): the
    admissibility must hold against each image, or a near image is compressed as if it were far."""
    d = _model(metric, images, None)
    c = _model(metric, images, dict(tol=1e-10, leaf=8))
    assert len(c.M.terms) == 1 and c.M.info()["images"] == len(images.maps) and c.M.terms[0][1].nlr > 0
    X = np.random.default_rng(0).normal(size=(d.N, 2))
    assert np.abs(c.M @ X - d.M @ X).max() < 1e-8 * np.abs(d.M @ X).max()
    K = np.random.default_rng(1).normal(size=d.Ne)
    scale = max(np.abs(d.Bxo @ K).max(), np.abs(d.Byo @ K).max())
    assert np.abs(c.Bxo @ K - d.Bxo @ K).max() < 1e-8 * scale
    assert np.abs(c.Byo @ K - d.Byo @ K).max() < 1e-8 * scale
    # the near part of M is M itself on every entry it holds, images included (a pair near under ANY image)
    nz = c.M.near.toarray() != 0.0
    assert np.abs(c.M.near.toarray()[nz] - d.M[nz]).max() < 1e-9 * np.abs(d.M).max()  # M is a difference of P entries: rounding of P
    assert np.allclose(c.M.near.diagonal(), np.diag(d.M), rtol=1e-12)


def test_a_symmetric_image_set_is_stored_halved():
    hm = _model("cart", Images.quarter_odd(), dict(tol=1e-8, leaf=16)).M.terms[0][1]
    assert hm.sym and hm.lr_tr.any()
    assert not _model("cart", Images.quarter_odd(), dict(tol=1e-8, leaf=16, sym=False)).M.terms[0][1].sym


def test_rows_that_vanish_are_not_a_zero_block():
    """B_x of horizontal segments vanishes on their own line: a block whose first rows are such points is not
    zero when other rows see a vertical sheet. The compiled ACA probes columns of the residual, as ``hmat.aca``."""
    k = np.arange(40) * 1e-3
    hor = np.column_stack([k, np.zeros(40), k + 1e-3, np.zeros(40)])
    ver = np.column_stack([np.full(40, 0.2), 0.01 + k, np.full(40, 0.2), 0.011 + k])
    E = np.vstack([hor, ver])
    px, py = 0.5 * (E[:, 0] + E[:, 2]), 0.5 * (E[:, 1] + E[:, 3])
    X = np.column_stack([px, py])
    R = np.column_stack([px, py, px, py])
    ref = log2d.field_matrix(px, py, E)[0]
    for threads in (1, 4):
        hm = hmat2d.HMatrix2D(hmat2d.B_CART, X, R, E[None], np.ones(1), [np.eye(2)], comp=0, leaf=8, tol=1e-10, threads=threads)
        assert np.abs(hm.to_dense() - ref).max() < 1e-8 * np.abs(ref).max()


def test_threads_do_not_change_the_matrix():
    E = _segments(np.random.default_rng(5), 400)
    X = np.column_stack([0.5 * (E[:, 0] + E[:, 2]), 0.5 * (E[:, 1] + E[:, 3])])
    a = hmat2d.HMatrix2D(hmat2d.P_AXI, X, E, E[None], np.ones(1), [np.eye(2)], leaf=16, tol=1e-8, threads=1, sym=True)
    b = hmat2d.HMatrix2D(hmat2d.P_AXI, X, E, E[None], np.ones(1), [np.eye(2)], leaf=16, tol=1e-8, threads=4, sym=True)
    assert a.nlr > 0 and np.array_equal(a.Uf, b.Uf) and np.array_equal(a.Df, b.Df)
