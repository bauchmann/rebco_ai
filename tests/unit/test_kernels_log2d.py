"""2D log-kernel integrals: against the old code (tests/unit/data/em2d_reference.json, old-code commit 291f50c)
and, independently of it, against numerical quadrature and analytic values.

Tolerance against the old code: the same closed forms in the same order, so rtol 1e-10 (five orders above the
differences between maths libraries); atol covers entries that are zero by symmetry.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import dblquad, quad

from rebco_ai.kernels import log2d as k

REF = json.loads((Path(__file__).parent / "data" / "em2d_reference.json").read_text())
E, PTS = np.array(REF["E"]), np.array(REF["pts"])
close = lambda a, b, atol=0.0: np.testing.assert_allclose(a, b, rtol=1e-10, atol=atol)
rng = np.random.default_rng(1)


def G(x, y, a, b):
    return -np.log(np.hypot(x - a, y - b)) / (2 * np.pi)


def test_matrices_match_the_old_code():
    close(k.potential_matrix(E), REF["P"], atol=1e-18)
    sh = np.array([2e-2, 2e-2, 2e-2, 2e-2])
    close(k.potential_matrix(E + sh, images=k.Images.quarter_odd()), REF["P_quarter"], atol=1e-18)
    shx = np.array([2e-2, 0, 2e-2, 0])
    close(k.potential_matrix(E + shx, images=k.Images.half_even_x()), REF["P_half_even"], atol=1e-18)
    bx, by = k.field_matrix(PTS[:, 0], PTS[:, 1], E)
    close(bx, REF["Bx"], atol=1e-14)
    close(by, REF["By"], atol=1e-14)
    bx, by = k.field_matrix(PTS[:, 0] + 2e-2, PTS[:, 1], E + shx, images=k.Images.half_odd_x())
    close(bx, REF["Bx_half_odd"], atol=1e-14)
    close(by, REF["By_half_odd"], atol=1e-14)
    close(k.potential_points(PTS[:, 0], PTS[:, 1], E), REF["A"], atol=1e-18)


def test_linear_layer_kernels_match_the_old_code():
    n = np.column_stack([-(E[:, 3] - E[:, 1]), E[:, 2] - E[:, 0]]) / np.hypot(E[:, 2] - E[:, 0], E[:, 3] - E[:, 1])[:, None]
    a = (PTS[:, 0, None], PTS[:, 1, None], E[None, :, 0], E[None, :, 1], E[None, :, 2], E[None, :, 3])
    (D1, D2), ((D1x, D1y), (D2x, D2y)) = k.dl_linear(*a, n[None, :, 0], n[None, :, 1])
    for got, ref in zip((D1, D2, D1x, D1y, D2x, D2y), REF["dl"]):
        close(got, ref, atol=1e-9)
    (Q1, Q2), ((Q1x, Q1y), (Q2x, Q2y)) = k.sl_linear(*a)
    for got, ref in zip((Q1, Q2, Q1x, Q1y, Q2x, Q2y), REF["sl"]):
        close(got, ref, atol=1e-14)


def test_potential_and_field_against_quadrature():
    for _ in range(12):
        x1, y1, x2, y2 = rng.uniform(-1, 1, 4)
        px, py = rng.uniform(-2, 2, 2)
        L = np.hypot(x2 - x1, y2 - y1)
        ref = quad(lambda s: G(px, py, x1 + s * (x2 - x1), y1 + s * (y2 - y1)), 0, 1, limit=200)[0] * L
        assert k.seg_potential(px, py, x1, y1, x2, y2) == pytest.approx(ref, rel=1e-9, abs=1e-12)
        h = 1e-6  # B = curl A
        dAdx = (k.seg_potential(px + h, py, x1, y1, x2, y2) - k.seg_potential(px - h, py, x1, y1, x2, y2)) / (2 * h)
        dAdy = (k.seg_potential(px, py + h, x1, y1, x2, y2) - k.seg_potential(px, py - h, x1, y1, x2, y2)) / (2 * h)
        bx, by = k.seg_field(px, py, x1, y1, x2, y2)
        assert bx == pytest.approx(dAdy, rel=1e-6, abs=1e-9) and by == pytest.approx(-dAdx, rel=1e-6, abs=1e-9)


def test_field_on_the_sheet_is_the_average_of_both_sides():
    x1, y1, x2, y2 = 0.0, 0.0, 1.0, 0.5
    px, py = x1 + 0.3 * (x2 - x1), y1 + 0.3 * (y2 - y1)
    n = np.array([-(y2 - y1), x2 - x1]) / np.hypot(x2 - x1, y2 - y1)
    e = 1e-7
    bp = np.array(k.seg_field(px + e * n[0], py + e * n[1], x1, y1, x2, y2))
    bm = np.array(k.seg_field(px - e * n[0], py - e * n[1], x1, y1, x2, y2))
    assert np.allclose(np.array(k.seg_field(px, py, x1, y1, x2, y2)), 0.5 * (bp + bm), atol=1e-6)
    assert np.linalg.norm(bp - bm) == pytest.approx(1.0, rel=1e-5)  # the jump is mu0 K


def test_line_current_far_field():
    ell = 1e-4  # a tiny segment is a line current ell K at its centre: B = mu0 I / (2 pi r)
    bx, by = k.seg_field(0.3, 0.4, -ell / 2, 0.0, ell / 2, 0.0)
    assert np.hypot(bx, by) == pytest.approx(ell / (2 * np.pi * 0.5), rel=1e-6)
    assert bx == pytest.approx(-ell / (2 * np.pi) * 0.4 / 0.25, rel=1e-6)


CASES = {
    "parallel": ((0.0, 0.0, 1.0, 0.0), (0.3, 0.2, 1.7, 0.2)),
    "antiparallel": ((0.0, 0.0, 0.6, 0.6), (1.0, 0.5, 0.2, -0.3)),
    "skew_far": ((0.0, 0.0, 1.0, 0.2), (2.0, 1.0, 2.5, 2.0)),
    "skew_near": ((0.0, 0.0, 1.0, 0.0), (0.5, 0.1, 0.9, 0.8)),
    "near_parallel": ((0.8255938, 0.38480688, 0.23413473, 0.72866079), (0.19638055, 0.72300005, 0.67184812, 0.43886127)),
    "L_junction": ((0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 1.0, 1.0)),
    "end_on_extended_line": ((0.0, 0.0, 1.0, 0.0), (1.5, 0.0, 2.5, 0.3)),
    "small_and_far": ((0.0, 0.0, 1e-3, 0.0), (0.4, 0.3, 0.4005, 0.3011)),
}


def _dq(e, f):
    Le, Lf = np.hypot(e[2] - e[0], e[3] - e[1]), np.hypot(f[2] - f[0], f[3] - f[1])
    return dblquad(lambda t, s: G(e[0] + s * (e[2] - e[0]), e[1] + s * (e[3] - e[1]), f[0] + t * (f[2] - f[0]), f[1] + t * (f[3] - f[1])),
                   0, 1, 0, 1, epsabs=1e-14, epsrel=1e-12)[0] * Le * Lf  # fmt: skip


@pytest.mark.parametrize("case", CASES)
def test_galerkin_integral_against_double_quadrature(case):
    e, f = CASES[case]
    ref = _dq(e, f)
    assert k.seg_seg(*e, *f) == pytest.approx(ref, rel=1e-7, abs=1e-15)
    assert k.seg_seg(*f, *e) == pytest.approx(ref, rel=1e-7, abs=1e-15)  # symmetric


def test_galerkin_self_term_and_crossing():
    assert k.seg_seg(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0) == pytest.approx(3.0 / (4.0 * np.pi), rel=1e-12)  # analytic
    ea, eb, fa, fb = (0, 0, 0.5, 0), (0.5, 0, 1, 0), (0.5, -0.5, 0.5, 0), (0.5, 0, 0.5, 0.5)
    ref = _dq(ea, fa) + _dq(ea, fb) + _dq(eb, fa) + _dq(eb, fb)  # split both at the crossing
    assert k.seg_seg(0, 0, 1, 0, 0.5, -0.5, 0.5, 0.5) == pytest.approx(ref, rel=1e-10)


def test_image_sum_is_symmetric():
    Eq = rng.uniform(0.1, 1, (30, 4))
    P = k.potential_matrix(Eq, images=k.Images.quarter_odd())
    assert np.allclose(P, P.T, rtol=1e-10, atol=1e-13)


def test_linear_single_layer_shares_sum_to_the_potential():
    r = np.random.default_rng(3)
    for _ in range(6):
        x1, y1, x2, y2 = r.normal(size=4)
        px, py = r.normal(size=2)
        (Q1, Q2), _ = k.sl_linear(px, py, x1, y1, x2, y2)
        s = (np.arange(200001) + 0.5) / 200001
        g = -np.log(np.hypot(px - x1 - s * (x2 - x1), py - y1 - s * (y2 - y1))) / (2 * np.pi)
        L = np.hypot(x2 - x1, y2 - y1)
        assert abs(Q1 / ((g * (1 - s)).mean() * L) - 1) < 1e-9 and abs(Q2 / ((g * s).mean() * L) - 1) < 1e-9
        assert abs((Q1 + Q2) / k.seg_potential(px, py, x1, y1, x2, y2) - 1) < 1e-13


def test_the_compiled_pair_integral_is_the_array_one():
    """``seg_seg_pair`` (one pair, compiled, for loops that ask for entries one at a time) against ``seg_seg``: the
    same closed forms term by term, so equal to rounding (measured: equal to the last bit on this machine; 1e-12
    leaves room for another compiler's order of operations). Skew, parallel, touching and identical segments."""
    r = np.random.default_rng(5)
    for trial in range(400):
        e, f = r.normal(size=4), r.normal(size=4)
        if trial % 4 == 0:
            f[2:] = f[:2] + (e[2:] - e[:2]) * r.normal()  # parallel
        if trial % 8 == 0:
            f[:2] = e[2:]  # touching
        if trial % 16 == 0:
            f = e.copy()  # the same segment
        ref = float(k.seg_seg(*e, *f))
        assert k.seg_seg_pair(*e, *f) == pytest.approx(ref, rel=1e-12, abs=1e-14)
