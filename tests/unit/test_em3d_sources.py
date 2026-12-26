"""Coils as sources of a 3D sheet model (``kernels.segments``, ``Model3D(sources=...)``): a field that is not
uniform, through its vector potential in the equations and its flux density in Kc(B).

References: closed forms for a circular loop and a long wire; a Helmholtz pair, whose field at the centre is
uniform to fourth order, against the same run with a uniform field; the mutual inductance of two coaxial circles
(Maxwell's formula with elliptic integrals) for the current induced in a thin ohmic ring.
"""

import numpy as np
import pytest
from scipy.special import ellipe, ellipk

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import MU0, Model3D, annulus_mesh, rect_mesh
from rebco_ai.kernels.segments import Coil, circular_loop, racetrack_rect
from rebco_ai.materials.critical_current import KcKim


def test_segment_fields_against_closed_forms():
    c = circular_loop(0.5, n=360)
    z = np.array([0.0, 0.2, 1.0])
    X = np.column_stack([0 * z, 0 * z, z])
    np.testing.assert_allclose(c.B(X)[:, 2], MU0 * 0.25 / (2 * (0.25 + z**2) ** 1.5), rtol=1e-8)  # measured 2e-10
    # B = curl A (central differences)
    rng = np.random.default_rng(0)
    P = rng.normal(size=(5, 3)) * 0.3 + np.array([0.1, 0.0, 0.2])
    h, curl = 1e-5, np.zeros((5, 3))
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        dA = (c.A(P + e) - c.A(P - e)) / (2 * h)
        for j in range(3):
            if i != j:
                curl[:, 3 - i - j] += (1.0 if (j - i) % 3 == 1 else -1.0) * dA[:, j]
    assert np.max(np.abs(curl - c.B(P))) < 1e-6 * np.abs(c.B(P)).max()  # measured 4e-9
    wire = Coil(np.array([[0.0, 0.0, -500.0]]), np.array([[0.0, 0.0, 500.0]]), 1.0)
    assert wire.B(np.array([[0.1, 0.0, 0.0]]))[0, 1] == pytest.approx(MU0 / (2 * np.pi * 0.1), rel=1e-7)
    # a thick winding as a bundle of filaments: far away the dipole field of its ampere-turns times the area
    # enclosed, averaged over the width (a rounded square of straight part 0.1 and corner radius r: 0.01 + 0.4 r + pi r^2)
    rt = racetrack_rect((0.0, 0.0), 0.2, 0.2, 0.05, 0.025, -0.05, 0.1, turns=100.0)
    xg, wg = np.polynomial.legendre.leggauss(8)
    r = 0.05 - (xg + 1.0) / 2.0 * 0.025
    area = float(wg @ (0.01 + 0.4 * r + np.pi * r**2)) / 2.0
    far = rt.B(np.array([[0.0, 0.0, 5.0]]))[0, 2]
    assert far == pytest.approx(MU0 * 100.0 * area / (2.0 * np.pi * 5.0**3), rel=2e-3)  # (size / distance)^2 = 4e-4 left


def helmholtz(R, turns=1.0):
    return [circular_loop(R, center=(0.0, 0.0, s * R / 2), turns=turns, n=720, name=f"helmholtz {s:+d}") for s in (-1, 1)]


def test_helmholtz_pair_is_a_uniform_field_for_a_small_strip():
    """A strip of 4 x 12 mm at the centre of a pair of radius 0.25 m: the field there is (4/5)^(3/2) mu0 I / R,
    uniform to (r / R)^4 = 3e-7. The run driven by the coil currents equals the run in that uniform field,
    with a Kim law so that Kc(B) sees the sources' field too."""
    R = 0.25
    law = PowerLaw(KcKim(Jc0=1e10, B0=20e-3), n=25.0)
    mesh = lambda: rect_mesh(2e-3 * np.sin(0.5 * np.pi * np.linspace(-1, 1, 9)), np.linspace(-6e-3, 6e-3, 13))
    Bc = 0.8**1.5 * MU0 / R
    I = lambda t: np.array([1.0, 1.0]) * 0.02 / Bc * np.sin(2 * np.pi * t)  # 20 mT peak
    kw = dict(record=[0.25, 0.75], dt_max=0.025)
    a = Model3D(mesh(), law, sources=helmholtz(R))
    assert np.allclose(a.src_B.sum(axis=0), [0.0, 0.0, Bc], rtol=0, atol=1e-5 * Bc)
    a.kc_newton_tol = 1e-9  # the default 1e-4 (Kc inside the Newton iteration) closes the energy identity below to 1e-6 only
    ra = a.run(None, 0.75, source_currents=I, **kw, scheme="euler")
    b = Model3D(mesh(), law)
    b.kc_newton_tol = 1e-9
    rb = b.run(lambda t: np.array([0.0, 0.0, Bc * I(t)[0]]), 0.75, **kw, scheme="euler")
    for u, v in zip(ra, rb, strict=True):
        assert np.max(np.abs(u["T"] - v["T"])) < 1e-5 * np.abs(v["T"]).max()
        assert u["Q"] == pytest.approx(v["Q"], rel=1e-5) and u["Wext"] == pytest.approx(v["Wext"], rel=1e-5)
        np.testing.assert_allclose(u["kc"], v["kc"], rtol=1e-5)
        assert u["Wext"] == pytest.approx(u["Q"] + u["W"] + u["Dnum"], rel=1e-9)  # the sources' work is in the book
    assert ra[0]["source_currents"] == pytest.approx(I(0.25))
    # the field at a point off the strip: sources plus sheet currents
    X = np.array([[0.0, 0.0, 0.05]])
    assert a.field_at(ra[0]["x"], X, source_currents=I(0.25))[0, 2] == pytest.approx(0.02, rel=2e-3)
    with pytest.raises(ValueError, match="no sources"):
        Model3D(mesh(), law).run(None, 0.1, source_currents=I, scheme="euler")


def mutual_of_coaxial_circles(a, b, d):
    k2 = 4 * a * b / ((a + b) ** 2 + d**2)
    k = np.sqrt(k2)
    return MU0 * np.sqrt(a * b) * ((2 / k - k) * ellipk(k2) - 2 / k * ellipe(k2))


@pytest.mark.parametrize("scheme", ["euler", "bdf2"])
def test_current_induced_in_a_thin_ring_by_a_coaxial_loop(scheme):
    """A narrow ohmic ring (radius 20 mm, 1 mm wide) under a loop of radius 15 mm at a distance of 10 mm, far
    from uniform over the ring. Loop current ramped linearly: once the ring's L / R has passed (6 us here)
    the ring carries -M dI/dt / R_ring. M from Maxwell's formula at the ring's mean radius (a ring 5 % wide:
    the flux through its mean circle is that through the ring to second order in the width; measured 0.2 %)."""
    r1, r2, rho = 19.5e-3, 20.5e-3, 1e-4  # sheet resistance 0.1 mOhm per square
    ring = annulus_mesh(r1, r2, nr=2, nt=96)
    loop = circular_loop(15e-3, center=(0.0, 0.0, 10e-3), n=360)
    m = Model3D(ring, Ohmic(rho), sources=[loop])
    rate = 1000.0  # A / s
    r = m.run(None, 2e-3, record=[2e-3], dt_max=1e-4, source_currents=lambda t: np.array([rate * t]), scheme=scheme)[-1]
    R_ring = rho * 2 * np.pi / np.log(r2 / r1)  # of a flat annulus, current around
    M = mutual_of_coaxial_circles(15e-3, 20e-3, 10e-3)
    assert m.hole_currents(r["x"])[0] == pytest.approx(-M * rate / R_ring, rel=0.01)
    assert r["Qtr"] > 0.0 and abs(r["Wext"]) > 0.0
