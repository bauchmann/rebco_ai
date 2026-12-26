"""Signed field angles for tapes that are not mirror symmetric (``em2d.Sheet(face=...)`` with
``sheet.KcFromFit(fit, signed=True)``).

A measured tape has its ab peak tilted against the tape plane, so its critical current at +45 degrees and at
-45 degrees differs (12 % for the SuperOx fit at 15 K and 1 T). In a stack of tapes that face each other the
neighbours are mirror images: in the same field one sees +theta and the other -theta. A law that folds the
angle gives both the same Kc; with a fit made with ``f2f=True`` it gives both the mean, which is right for the
PAIR in a common field and wrong for each tape.

The tests: the law against the fit's own signed evaluation (the one the research code's 3D cable solvers
used); the model handing each sheet the angle its orientation implies; the Kc(B) term of the Newton Jacobian
with the sign in it, against finite differences.
"""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import KcFromFit, PowerLaw, PowerLawFitN
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.materials import senatore
from rebco_ai.materials.critical_current import KcFleiter

FIT = senatore.superox(15.0)
S = 1.0 / np.sqrt(2.0)


def test_the_law_at_plus_and_minus_the_angle():
    kc = KcFromFit(FIT, signed=True)
    Bt, Bn = np.array([S, S, 0.3, 1.0, 0.0]), np.array([S, -S, 0.1, 0.0, 1.0])
    plus, minus = kc(Bt, Bn), kc(Bt, -Bn)
    assert abs(plus[0] / minus[0] - 1.0) > 0.05  # 1 T at +-45 degrees: 12 %
    np.testing.assert_allclose(plus[3:], minus[3:], rtol=1e-12)  # in the plane and along the normal there is no sign
    np.testing.assert_allclose(kc(-Bt, -Bn), plus, rtol=1e-12)  # turning the field by 180 degrees changes nothing
    np.testing.assert_allclose(kc(-Bt, Bn), minus, rtol=1e-12)
    # the fit's own signed evaluation for single tapes in 3D: REBCO-side normal y, width x
    Bv = np.column_stack([Bt, Bn, np.zeros(5)])
    ref = FIT.sigma_c_signed(Bv, np.tile([0.0, 1.0, 0.0], (5, 1)), np.tile([1.0, 0.0, 0.0], (5, 1)))
    np.testing.assert_allclose(plus, ref, rtol=1e-12)
    np.testing.assert_allclose(plus, 100.0 * FIT.ic(np.hypot(Bt, Bn), np.degrees(np.arctan2(Bn, Bt))), rtol=1e-12)  # A/cm -> A/m
    # the folded law with a face-to-face fit is the mean of the two orientations
    pair = KcFromFit(senatore.superox(15.0, f2f=True))
    np.testing.assert_allclose(pair(Bt, Bn), 0.5 * (plus + minus), rtol=1e-12)
    # ... and without f2f it is ONE of the two, for every sheet
    one = KcFromFit(FIT)(Bt, Bn)
    assert np.all(np.minimum(np.abs(one / plus - 1.0), np.abs(one / minus - 1.0)) < 1e-12)
    assert KcFromFit(FIT, signed=True).info()["parameters"]["signed_field_angle"] is True
    np.testing.assert_allclose(PowerLawFitN(FIT, signed=True).kc(Bt, Bn), plus, rtol=1e-12)  # the law with n from the fit, too
    with pytest.raises(ValueError, match="averages the two orientations"):
        KcFromFit(senatore.superox(15.0, f2f=True), signed=True)
    with pytest.raises(ValueError, match="needs a fit with sigma_c_surface"):
        KcFromFit(object(), signed=True)
    with pytest.raises(ValueError, match=r"face must be \+1 or -1"):
        Sheet((0, 0), (1, 0), None, 0, face=0)


def stack(faces, flip=(), law=None):
    """tapes 4 mm wide along x, 0.2 mm apart, in a field of 1 T at 45 degrees; ``flip``: sheets drawn from right to left"""
    law = law or PowerLaw(KcFromFit(FIT, signed=True), n=25.0)
    sheets = []
    for k, f in enumerate(faces):
        a, b = (-2e-3, k * 2e-4), (2e-3, k * 2e-4)
        sheets.append(Sheet(*((b, a) if k in flip else (a, b)), law, group=k, ne=8, face=f))
    m = Model2D(sheets, [dict(circuit=k, weight=1.0) for k in range(len(faces))])
    m.Bext = lambda t: (S, S)
    return m


def test_each_sheet_sees_the_angle_of_its_own_orientation():
    """In a common field of 1 T at 45 degrees: a tape and its mirror image (``face=-1``) have the two critical
    currents of the law; a tape turned end for end has the same as before; and a pair of tapes that face each
    other has, in the mean, what the folded face-to-face law gives both."""
    kc = KcFromFit(FIT, signed=True)
    plus, minus = kc(np.array([S]), np.array([S]))[0], kc(np.array([S]), np.array([-S]))[0]
    m = stack([1, -1, 1, -1], flip=(2, 3))
    m.update_kc(np.zeros(m.N), 0.0)
    per_sheet = [m.kc[m.esheet == k] for k in range(4)]
    for got, want in zip(per_sheet, (plus, minus, plus, minus), strict=True):  # sheets 2 and 3 are drawn the other way round
        np.testing.assert_allclose(got, want, rtol=1e-12)
    folded = stack([1, 1], law=PowerLaw(KcFromFit(senatore.superox(15.0, f2f=True)), n=25.0))
    folded.update_kc(np.zeros(folded.N), 0.0)
    assert folded.kc[0] == pytest.approx(0.5 * (plus + minus), rel=1e-12) and np.ptp(folded.kc) < 1e-9 * plus
    # a law that takes |Bt| and |Bn| does not notice the face
    sym = stack([1, -1], law=PowerLaw(KcFleiter.hts14(), n=30.0))
    sym.update_kc(np.zeros(sym.N), 0.0)
    assert np.ptp(sym.kc) < 1e-9 * sym.kc[0]


def test_kc_term_of_the_jacobian_carries_the_face():
    """d(h w E)/dx through Kc(B(K)) for a pair of tapes that face each other, carrying current in the field:
    the analytic term (cx, cy) against a finite difference of the electric field at fixed K. With the sign of
    ``face`` missing from the chain rule the mirrored tape's rows would have the wrong sign in their normal
    part. (Constant n. With ``PowerLawFitN`` the term leaves out the change of n with Kc and is about half the
    finite difference, for either face: an inexact Jacobian that was there before, see KNOWN_ISSUES.)"""
    m = stack([1, -1])
    rng = np.random.default_rng(5)
    x = m.Uinc @ np.array([150.0, -100.0]) + 20.0 * rng.normal(size=m.N) * (np.arange(m.N) < m.n_int)
    dx = rng.normal(size=m.N)
    K = m.Dx @ x
    m.update_kc(x, 0.0)
    _, dE = m.Efield(K)
    cx, cy = m._kc_jacobian(x, 0.0, dE)
    lin = cx * (m.Bxo @ (m.Dx @ dx)) + cy * (m.Byo @ (m.Dx @ dx))
    eps = 1e-3
    m.update_kc(x + eps * dx, 0.0)
    Ep = m.Efield(K)[0]
    m.update_kc(x - eps * dx, 0.0)
    Em = m.Efield(K)[0]
    fd = m.hw * (Ep - Em) / (2 * eps)
    assert np.max(np.abs(lin)) > 0.0
    np.testing.assert_allclose(lin, fd, rtol=2e-3, atol=2e-4 * np.max(np.abs(fd)))
    # and it matters: without the face the mirrored tape's term is different
    m.face_e[:] = 1.0
    m.update_kc(x, 0.0)
    cx1, cy1 = m._kc_jacobian(x, 0.0, m.Efield(K)[1])
    second = m.esheet == 1
    assert np.max(np.abs((cx1 - cx)[second]) + np.abs((cy1 - cy)[second])) > 0.05 * np.max(np.abs(cy[second]))


def test_a_face_to_face_pair_carrying_current():
    """Two tapes that face each other, each ramped to 60 % of its critical current in the field: the run
    converges with Kc(B) in the Newton Jacobian, and the two tapes dissipate differently (they see mirrored
    angles), which the folded law cannot show."""
    def run(law, faces):
        m = stack(faces, law=law)
        m.update_kc(np.zeros(m.N), 0.0)
        Ic = np.array([np.sum((m.kc * m.h)[m.esheet == k]) for k in range(2)])
        out = m.run(lambda t: 0.6 * Ic * min(t, 1.0), 1.0, record=[1.0], dt_max=0.1, scheme="euler")[-1]
        return m, Ic, np.array([out["Qel"][m.esheet == k].sum() for k in range(2)])

    m, Ic, Q = run(PowerLaw(KcFromFit(FIT, signed=True), n=25.0), [1, -1])
    assert m.nrej == 0 and abs(Ic[0] / Ic[1] - 1.0) > 0.05 and np.all(Q > 0.0)
    _, Icf, _ = run(PowerLaw(KcFromFit(senatore.superox(15.0, f2f=True)), n=25.0), [1, 1])
    assert abs(Icf[0] / Icf[1] - 1.0) < 1e-9 and Icf[0] == pytest.approx(Ic.mean(), rel=1e-9)
    picard = stack([1, -1])
    picard.jc_newton = False
    picard.update_kc(np.zeros(picard.N), 0.0)
    op = picard.run(lambda t: 0.6 * Ic * min(t, 1.0), 1.0, record=[1.0], dt_max=0.1, scheme="euler")[-1]
    assert np.array([op["Qel"][picard.esheet == k].sum() for k in range(2)]) == pytest.approx(Q, rel=2e-2)  # Kc lagged: the same answer
