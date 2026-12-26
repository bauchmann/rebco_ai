"""Signed field angles in 3D (``Model3D(tape_direction=)``) for tapes that are not mirror symmetric: the law
receives the tangential field with the sign of its component across the tape, w = n x direction.

A measured tape has its ab peak tilted against the tape plane (12 % between +45 and -45 degrees for the SuperOx
fit at 15 K and 1 T). The tests: what the law is handed, against the fit's own evaluation from field vectors
(the research code's cable solvers used it); an endless tape in a tilted field against the 2D solver for both
orientations (a 2D sheet with face=+1 is a tape whose direction is t x n); laws without a sign do not notice.
"""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import KcFromFit, PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials import senatore
from rebco_ai.materials.critical_current import KcKim

FIT = senatore.superox(15.0)
S = 1.0 / np.sqrt(2.0)


def strip(n=4, L=2e-3):
    return rect_mesh(np.linspace(-2e-3, 2e-3, n + 1), np.linspace(0.0, L, 5), periodic=True)


def test_what_the_law_is_handed():
    """"transverse": exactly the fit's own evaluation from the field vector, the normal and the width direction
    (angle of the components across the tape and along the normal, the size of all of B). "tangent" (the
    default): the same wherever the field has no component along the tape; with one, the angle is the one
    between B and the normal. Reversing the direction mirrors the angle; a field along the tape alone is in
    the tape's plane either way."""
    law = PowerLaw(KcFromFit(FIT, signed=True), n=25.0)
    mesh = strip()
    d = np.array([0.0, -1.0, 0.0])  # w = n x d = +x
    n, w = mesh.n, np.tile([1.0, 0.0, 0.0], (mesh.Ne, 1))
    tra = Model3D(mesh, law, tape_direction=d, angle_plane="transverse", self_field=False)
    tan = Model3D(mesh, law, tape_direction=lambda c: np.tile(d, (len(c), 1)), self_field=False)
    rev = Model3D(mesh, law, tape_direction=-d, self_field=False)
    assert np.allclose(tra.wdir, w) and np.allclose(rev.wdir, -w)
    for B in ([S, 0.0, S], [S, 0.0, -S], [-0.3, 0.0, 0.8], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]):
        ref = FIT.sigma_c_signed(np.tile(B, (mesh.Ne, 1)), n, w)
        for m in (tra, tan):
            m.update_kc(B)
            np.testing.assert_allclose(m.kc, ref, rtol=1e-12)
        rev.update_kc(B)
        np.testing.assert_allclose(rev.kc, FIT.sigma_c_signed(np.tile([-B[0], B[1], B[2]], (mesh.Ne, 1)), n, w), rtol=1e-12)
    tan.update_kc([S, 0.0, S])
    plus = tan.kc.copy()
    tan.update_kc([S, 0.0, -S])
    assert abs(plus[0] / tan.kc[0] - 1.0) > 0.05  # 1 T at +-45 degrees: 12 %
    B = np.array([0.3, 0.8, 0.5])  # most of it along the tape
    tra.update_kc(B)
    np.testing.assert_allclose(tra.kc, FIT.sigma_c_signed(np.tile(B, (mesh.Ne, 1)), n, w), rtol=1e-12)
    tan.update_kc(B)
    np.testing.assert_allclose(tan.kc, FIT.sigma_c_surface(np.linalg.norm(B), np.degrees(np.arctan2(0.5, np.hypot(0.3, 0.8)))), rtol=1e-12)
    assert abs(tan.kc[0] / tra.kc[0] - 1.0) > 0.02
    for m in (tra, tan):  # along the tape only: in the plane, no sign
        m.update_kc([0.0, 1.0, 0.0])
        np.testing.assert_allclose(m.kc, FIT.sigma_c_surface(1.0, 0.0), rtol=1e-12)
    with pytest.raises(ValueError, match="no width direction"):
        Model3D(mesh, law, tape_direction=[0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="angle_plane"):
        Model3D(mesh, law, tape_direction=d, angle_plane="other")


def test_laws_without_a_sign_do_not_notice():
    law = lambda: PowerLaw(KcKim(), n=25.0)
    field = lambda t: np.array([0.02 * t, 0.0, 0.03 * t])
    run = lambda **kw: Model3D(strip(8), law(), images=periodic_images(2e-3, 4, axis=1), **kw).run(field, 1.0, dt_max=0.1, record=[1.0])[-1]
    a, b = run(), run(tape_direction=[0.0, 1.0, 0.0])
    np.testing.assert_allclose(b["x"], a["x"], rtol=0, atol=1e-12 * np.abs(a["x"]).max())
    assert b["Qtr"] == pytest.approx(a["Qtr"], rel=1e-12)


@pytest.mark.parametrize("face,direction", [(1, -1.0), (-1, 1.0)])
def test_endless_tape_in_a_tilted_field_against_the_2d_solver(face, direction):
    """A 4 mm tape with the SuperOx fit at 15 K, signed angles, in a field at 45 degrees ramped to 1 T: one period
    with periodic images in 3D against a sheet per unit length in 2D, for both orientations of the tape. A 2D
    sheet from p1 to p2 with face = +1 is the 3D tape whose direction is t x n: here -y. Loss per length:
    +0.24 % and +0.003 % against 2D; the two orientations differ by 1.7 % (0.930 and 0.946 J/m), so the
    tolerance of 0.5 % tells a wrong sign from a right one."""
    a, L = 2e-3, 2e-3
    law = lambda: PowerLaw(KcFromFit(FIT, signed=True), n=25.0)
    sh = Sheet((-a, 0.0), (a, 0.0), law(), group=0, ne=16, grade=0.6, face=face)
    m2 = Model2D([sh], [dict(circuit=0, weight=1.0)])
    m2.Bext = lambda t: (S * min(t, 1.0), S * min(t, 1.0))
    o2 = m2.run(lambda t: np.array([0.0]), 1.0, record=[1.0], dt_max=0.02, dt_plateau=(0.02, 1.0))[-1]
    m3 = Model3D(rect_mesh(-a + 2 * a * sh.s, np.linspace(0.0, L, 5), periodic=True), law(), images=periodic_images(L, 8, axis=1), tape_direction=[0.0, direction, 0.0])
    o3 = m3.run(lambda t: np.array([S * min(t, 1.0), 0.0, S * min(t, 1.0)]), 1.0, record=[1.0], dt_max=0.02)[-1]
    assert o3["Qtr"] / L == pytest.approx(o2["Qtr"], rel=5e-3)
    assert o2["Qtr"] == pytest.approx(0.9278 if face == 1 else 0.9458, rel=2e-3)  # so that the two stay apart
