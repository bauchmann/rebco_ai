"""Coil cross-sections (``coils.cross_section``): the geometry against its own definition, and the field of a dipole made
with it, without and with iron, against closed forms."""

from itertools import pairwise

import numpy as np
import pytest

from rebco_ai.coils import CableEnvelope, cos_theta_block, line_harmonics, sheets_of
from rebco_ai.em2d.iron import BHCurve, Iron, sector_mesh
from rebco_ai.em2d.model import Model2D
from rebco_ai.kernels.log2d import Images

MU0 = 4e-7 * np.pi
CABLE = CableEnvelope(15e-3, 1.7e-3, 2.1e-3, ins_width=0.15e-3, ins_thick=0.12e-3)  # invented, of a usual size


def edge_distance(a, b):
    """The distance of the segment a-b from the origin, and where along it (0 .. 1) it is reached."""
    f = np.clip(-a @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
    return np.linalg.norm(a + f * (b - a)), f


@pytest.mark.parametrize(("phi", "alpha", "where"), [(3.0, 3.0, "between"), (3.0, 25.0, "last"), (55.0, 35.0, "first")])
def test_turns_lie_against_the_mandrel_and_each_other(phi, alpha, where):
    r = 28e-3
    c = np.array([t.corners(True) for t in cos_theta_block(CABLE, 9, r, np.radians(phi), np.radians(alpha))])
    contact = [edge_distance(q[0], q[3]) for q in c]
    np.testing.assert_allclose([d for d, _ in contact], r, rtol=1e-12)  # against it, and nowhere inside
    f = contact[0][1]
    assert {"between": 0.0 < f < 1.0, "first": f == 0.0, "last": f == 1.0}[where]
    d = c[0, 1] - c[0, 0]
    assert np.arctan2(d[1], d[0]) == pytest.approx(np.radians(alpha), abs=1e-12)
    p = r * np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi))])  # the first face's line goes through (r, phi)
    assert abs(d[0] * (p - c[0, 0])[1] - d[1] * (p - c[0, 0])[0]) / np.linalg.norm(d) < 1e-15
    for a, b in pairwise(c):  # both corners of the next first face on the line of the last face
        e = (a[2] - a[3]) / np.linalg.norm(a[2] - a[3])
        for q in (b[0], b[1]):
            assert abs(e[0] * (q - a[3])[1] - e[1] * (q - a[3])[0]) < 1e-15


# ROXIE 26.1 on an invented single-aperture dipole without iron: 10 kA, cable 12 x 1.5 / 1.9 mm of 2 x 10 strands,
# insulation 0.15 (edges) and 0.12 mm (faces); blocks (turns, radius mm, phi, alpha deg) below. Per turn the x, y (mm) of
# two strands (its .marg file): the 5th from the inner edge in the first layer, the 6th in the second; and b_n.
ROXIE_BLOCKS = [(8, 30.0, 1.0, 0.0), (6, 30.0, 27.0, 40.0), (3, 30.0, 55.0, 45.0)]
ROXIE_STRANDS = np.array([
    (35.537202607, 1.063513872, 36.722871275, 1.933393064),
    (35.435706121, 2.980963264, 36.591728346, 3.889870638),
    (35.227884495, 4.891129201, 36.352976166, 5.838055139),
    (34.913986709, 6.789041220, 36.006898070, 7.772933875),
    (34.494361944, 8.669718020, 35.553878986, 9.689484482),
    (33.969458106, 10.528160455, 34.994403916, 11.582667965),
    (33.339819680, 12.359343766, 34.329055744, 13.447420974),
    (32.606084841, 14.158208753, 33.558512314, 15.278647020),
    (30.916315626, 17.837130460, 31.265442954, 19.265629710),
    (29.890056757, 19.495650683, 30.191386761, 20.934990889),
    (28.776675619, 21.087936476, 29.029873581, 22.536518814),
    (27.579983074, 22.610571464, 27.784767741, 24.066786846),
    (26.303810459, 24.060236529, 26.459954355, 25.522467388),
    (24.952019150, 25.433707269, 25.059348830, 26.900329353),
    (20.744121054, 28.874982137, 20.967417934, 30.328473968),
    (19.127868360, 29.957398821, 19.302604948, 31.417524544),
    (17.446318755, 30.950920308, 17.572300953, 32.416058010),
])  # fmt: skip
ROXIE_B1 = -3.118689
ROXIE_BN = {3: 53.48908, 5: -62.94297, 7: 11.02786, 9: -1.88403, 11: 0.45021, 13: -0.08894, 15: -0.13497}


def test_strands_and_harmonics_are_roxies():
    """To the printed digits: positions to 1e-9 mm, B1 to 1e-6 T, b_n to 1e-5 units."""
    cab = CableEnvelope(12e-3, 1.5e-3, 1.9e-3, ins_width=0.15e-3, ins_thick=0.12e-3)
    turns = [t for n, r, phi, alpha in ROXIE_BLOCKS for t in cos_theta_block(cab, n, r * 1e-3, np.radians(phi), np.radians(alpha))]
    pts = np.array([t.points(2, 10) for t in turns])
    got = 1e3 * np.column_stack([pts[:, 0, 4], pts[:, 1, 5]])
    np.testing.assert_allclose(got, ROXIE_STRANDS, atol=1.1e-9)
    C = line_harmonics(pts, 10e3 / 20, 17e-3, Images.sector(2, mirror=1))
    assert C[0].real == pytest.approx(ROXIE_B1, abs=6e-7)
    for n, b in ROXIE_BN.items():
        assert 1e4 * C[n - 1].real / C[0].real == pytest.approx(b, abs=6e-6)


def test_insulation_is_a_layer_of_constant_thickness():
    t = cos_theta_block(CABLE, 1, 28e-3, 0.1, 0.3)[0]
    bare, ins = t.corners(), t.corners(True)
    n = lambda q: np.array([-(q[2] - q[3])[1], (q[2] - q[3])[0]]) / np.linalg.norm(q[2] - q[3])
    assert (ins[3] - bare[3]) @ n(bare) == pytest.approx(CABLE.ins_thick, rel=1e-9)
    area = lambda q: 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)))
    assert area(bare) == pytest.approx(15e-3 * 1.9e-3, rel=1e-12)


def test_content_is_a_choice_layers_and_strands():
    t = cos_theta_block(CABLE, 1, 28e-3, 0.0, 0.0)[0]
    assert t.layers(5).shape == (5, 2, 2)
    p = t.points(2, 18).reshape(-1, 2)
    assert len(p) == 36
    np.testing.assert_allclose(p.mean(axis=0), t.to_global(7.5e-3, 0.0), atol=1e-16)


def radial_dipole(n, r1, r2, half_angle):
    """Cables whose keystone IS the angular pitch: n of them fill the sector 0 .. half_angle exactly."""
    ks = half_angle / n
    w = (r2 - r1) * np.cos(0.5 * ks)
    cab = CableEnvelope(w, 2 * r1 * np.sin(0.5 * ks), 2 * r2 * np.sin(0.5 * ks))
    return cos_theta_block(cab, n, r1 * np.cos(0.5 * ks), 0.0, 0.0)  # the mandrel inside the chords


def sector_harmonics(N, I, r1, r2, half, R, Ri=None):
    """B_n (n odd) of the dipole: current per unit radius and angle constant, as cables give it. Every line
    current at (r, theta) and its three images give -(2 mu0 I / pi) cos(n theta) R^(n-1) / r^n; iron of infinite
    permeability outside Ri adds the same current at Ri^2 / r."""
    out = []
    for n in (1, 3, 5, 7):
        rad = np.log(r2 / r1) if n == 1 else (r1 ** (1 - n) - r2 ** (1 - n)) / (n - 1)
        if Ri is not None:
            rad += (r2 ** (n + 1) - r1 ** (n + 1)) / ((n + 1) * Ri ** (2 * n))
        out.append(-2 * MU0 / np.pi * N * I / (half * (r2 - r1)) * np.sin(n * half) / n * R ** (n - 1) * rad)
    return np.array(out)


@pytest.mark.parametrize("iron", [False, True])
def test_sixty_degree_dipole_against_the_closed_form(iron):
    """Two layers per cable, 30 cables in 60 degrees. The cables differ from the sector in two known ways, with ks
    the angular pitch: the layers are lines at the middle of half-cables (a midpoint rule in the angle: B_n larger
    by (n ks)^2 / 96), and their edges are chords, so the layers lie closer to the axis by 3 ks^2 / 32 (B_n larger by n
    times that). Together 1.3e-4, 8.9e-4 and 1.4e-3 for n = 1, 5, 7, which is what must come out, to 1e-5. b3 vanishes
    at 60 degrees. With iron only its mesh is tested (chords and linear elements), to 2e-3."""
    r1, r2, half, N, I, R, Ri = 28e-3, 43e-3, np.pi / 3, 30, 11e3, 17e-3, 60e-3
    turns = radial_dipole(N, r1, r2, half)
    last = turns[-1].corners()
    assert np.arctan2(last[3, 1], last[3, 0]) == pytest.approx(half, rel=1e-12)  # the block closes on itself
    sheets, groups = sheets_of(turns, 2, ne=12)
    fe = Iron(sector_mesh(Ri, 0.3, np.pi / 2, nr=24, nt=48, cut=False, hold="b"), BHCurve.linear(1e6)) if iron else None
    m = Model2D(sheets, groups, images=Images.sector(2, mirror=1), iron=fe, aperture=dict(x0=0.0, y0=0.0, R_ref=R, npts=64), source_only=True)
    C = m.harmonics(m.uniform_state(I))
    ref = sector_harmonics(N, I, r1, r2, half, R, Ri if iron else None)
    n, ks = np.array([1, 5, 7]), half / N
    known = 1.0 if iron else 1.0 + (n * ks) ** 2 / 96 + n * 3 * ks**2 / 32
    np.testing.assert_allclose(C.real[n - 1], ref[[0, 2, 3]] * known, rtol=2e-3 if iron else 1e-5)
    assert abs(C.real[2] / C.real[0]) < (1e-4 if iron else 1e-12)
    assert np.max(np.abs(C.imag)) < 1e-9 * abs(C.real[0]) and np.max(np.abs(C.real[1::2])) < 1e-9 * abs(C.real[0])


def test_refusals():
    with pytest.raises(ValueError, match="no thickness"):
        CableEnvelope(10e-3, 0.1e-3, 2e-3, ins_width=2e-3)
    with pytest.raises(ValueError, match="does not reach"):
        cos_theta_block(CABLE, 60, 28e-3, 0.0, np.radians(80.0))
