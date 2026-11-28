"""Sector symmetry in 2D (``kernels.log2d.Images.sector``): one sector of 2 pi / n of a cross-section that repeats
under a rotation, with the same current (periodic) or the opposite one (antiperiodic: a 2m-pole magnet, n = 2m).

The reference is the full cross-section written out: every conductor and its n - 1 rotated copies as sheets of
their own, carrying the signed current. Kernels to rounding; a quadrupole and a sextupole through a current ramp
(loss, energy, harmonics); the harmonics a sector lets through; what is refused (iron, axisymmetry)."""

import numpy as np
import pytest

from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels import log2d
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials.critical_current import KcConst, KcKim
from rebco_ai.materials.sheet import PowerLaw


def rot(pts, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.asarray(pts) @ np.array([[c, s], [-s, c]])


def segments(n=7):
    """A slanted strip in the first half sector, as (N, 4) end points."""
    a, b = np.array([0.020, 0.004]), np.array([0.026, 0.011])
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    p = a + t * (b - a)
    return np.hstack([p[:-1], p[1:]])


@pytest.mark.parametrize("n,anti,mirror", [(4, True, None), (6, True, None), (3, False, None), (2, True, None), (4, True, 1.0), (6, True, -1.0)])
def test_kernels_of_a_sector_are_the_full_cross_section_summed(n, anti, mirror):
    """P, the field and the potential of the sector with its images are the sums over the written-out copies, each
    with its sign: 1e-13."""
    F = segments()
    img = Images.sector(n, antiperiodic=anti, mirror=mirror)
    assert len(img) == n * (2 if mirror is not None else 1) and not img.mirrors_only
    copies = []
    for k in range(n):
        sg = (-1.0) ** k if anti else 1.0
        ang = 2 * np.pi * k / n
        for my, sm in ((1.0, 1.0),) if mirror is None else ((1.0, 1.0), (-1.0, mirror)):
            G = F * np.array([1.0, my, 1.0, my])
            copies.append((np.hstack([rot(G[:, :2], ang), rot(G[:, 2:], ang)]), sg * sm))
    P = sum(s * log2d.potential_matrix(F, C) for C, s in copies)
    scale = np.abs(log2d.potential_matrix(F, copies[0][0])).max()  # the copies cancel in part: the size of one of them
    np.testing.assert_allclose(log2d.potential_matrix(F, images=img), P, rtol=0, atol=1e-12 * scale)
    px, py = np.array([0.001, 0.004, -0.003, 0.03]), np.array([0.002, -0.001, 0.0045, 0.02])
    Bx = sum(s * log2d.field_matrix(px, py, C)[0] for C, s in copies)
    By = sum(s * log2d.field_matrix(px, py, C)[1] for C, s in copies)
    bx, by = log2d.field_matrix(px, py, F, images=img)
    np.testing.assert_allclose(bx, Bx, rtol=0, atol=1e-11 * np.abs(log2d.field_matrix(px, py, copies[0][0])[0]).max())
    np.testing.assert_allclose(by, By, rtol=0, atol=1e-11 * np.abs(log2d.field_matrix(px, py, copies[0][0])[1]).max())
    A = sum(s * log2d.potential_points(px, py, C) for C, s in copies)
    np.testing.assert_allclose(log2d.potential_points(px, py, F, images=img), A, rtol=0, atol=1e-11 * np.abs(log2d.potential_points(px, py, copies[0][0])).max())
    with pytest.raises(NotImplementedError, match="mirror images only"):
        list(img)
    with pytest.raises(ValueError, match="even for an antiperiodic"):
        Images.sector(3)


@pytest.mark.parametrize("n,mirror", [(4, None), (6, None), (4, 1.0)])
def test_multipole_magnet_on_one_sector_against_the_full_cross_section(n, mirror):
    """A quadrupole (n = 4) and a sextupole (n = 6) of tapes with Kc(B), ramped to 0.7 Ic and held: the model of one
    sector (of half a sector with ``mirror``) against all n (2 n) tapes written out. Loss and energy of the full
    cross-section, the current distribution and the harmonics: 1e-8 (two Newton solves of the same equations). Of
    the harmonics only the orders n / 2, 3 n / 2, ... are there; the others are zero to rounding, as they must be
    whatever the conductor does."""
    law = lambda: PowerLaw(KcKim(Jc0=1.25e10, B0=0.05), n=25.0)
    p1, p2 = np.array([0.020, 0.004]), np.array([0.026, 0.011])
    ap = dict(x0=0.0, y0=0.0, R_ref=0.01, npts=96)
    Ic = 2.5e4 * float(np.linalg.norm(p2 - p1))
    cur = lambda t: np.array([0.7 * Ic * min(t, 1.0)])
    kw = dict(breakpoints=[1.0], record=[1.0, 1.3], dt_max=0.1, scheme="euler")
    sec = Model2D([Sheet(p1, p2, law(), group=0, ne=12, grade=0.5)], [dict(circuit=0, weight=1.0)], images=Images.sector(n, mirror=mirror), aperture=ap)
    assert sec.n_copies == n * (2 if mirror is not None else 1)
    sheets, groups = [], []
    for k in range(n):
        for my, sm in ((1.0, 1.0),) if mirror is None else ((1.0, 1.0), (-1.0, mirror)):
            q1, q2 = rot(p1 * [1.0, my], 2 * np.pi * k / n), rot(p2 * [1.0, my], 2 * np.pi * k / n)
            sheets.append(Sheet(q1, q2, law(), group=len(groups), ne=12, grade=0.5))
            groups.append(dict(circuit=0, weight=(-1.0) ** k * sm))
    full = Model2D(sheets, groups, aperture=ap)
    rs, rf = sec.run(cur, 1.3, **kw), full.run(cur, 1.3, **kw)
    for a, b in zip(rs, rf, strict=True):
        assert a["Q"] == pytest.approx(b["Q"], rel=1e-7) and a["W"] == pytest.approx(b["W"], rel=1e-8)
        np.testing.assert_allclose(a["x"][: sec.n_int], b["x"][: sec.n_int], rtol=0, atol=1e-7 * np.abs(a["x"]).max())  # the first written-out tape is the sector's
        Cs, Cf = a["C"], b["C"]
        np.testing.assert_allclose(Cs, Cf, rtol=0, atol=1e-8 * np.abs(Cf).max())
        main = n // 2
        allowed = [k for k in range(len(Cs)) if (k + 1) % main == 0 and ((k + 1) // main) % 2 == 1]
        others = [k for k in range(len(Cs)) if k not in allowed]
        assert np.abs(Cs[main - 1]) > 1e3 * np.abs(Cs[others]).max()
    assert sec.moment(rs[-1]["x"]) == pytest.approx(full.moment(rf[-1]["x"]), abs=1e-9 * Ic)  # a multipole has no dipole moment
    # the compressed path takes the rotated images as it takes mirrors: one H-matrix per image, on the turned elements
    comp = Model2D([Sheet(p1, p2, law(), group=0, ne=12, grade=0.5)], [dict(circuit=0, weight=1.0)], images=Images.sector(n, mirror=mirror), aperture=ap,
                   compress=dict(tol=1e-9))  # fmt: skip
    rc = comp.run(cur, 1.3, **kw)[-1]
    assert rc["Q"] == pytest.approx(rs[-1]["Q"], rel=1e-7) and rc["W"] == pytest.approx(rs[-1]["W"], rel=1e-8)


def test_sector_symmetry_where_it_is_not_built():
    """Refused with a reason: the iron (its cut faces would have to be tied with the sector's sign: a formulation
    step that is not agreed) and the axisymmetric metric (a rotation about the machine axis is the metric)."""
    from rebco_ai.em2d.iron import Iron, disc_mesh
    from rebco_ai.materials.bh import BHCurve

    sh = lambda: Sheet((0.020, 0.004), (0.026, 0.011), PowerLaw(KcConst(2e4), n=25.0), group=0, ne=6)
    with pytest.raises(NotImplementedError, match="mirror images only"):
        Model2D([sh()], [dict(circuit=0, weight=1.0)], images=Images.sector(4), metric="axi")
    with pytest.raises(NotImplementedError, match="sector symmetry"):
        Model2D([sh()], [dict(circuit=0, weight=1.0)], images=Images.sector(4), iron=Iron(disc_mesh(0.004, 3, 12, x0=0.05, y0=0.05), BHCurve.linear(100.0)))
