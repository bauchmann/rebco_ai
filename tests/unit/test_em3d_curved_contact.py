"""Contacts between curved faces (``mortar.face_overlap_matrices``; ``Model3D(contacts=[dict(..., gap=)])``):
coaxial tubes, and a spiral winding in contact with its next wrap.

The overlap kernel is the research code's (``striation/heat_iface.py`` face_face; equal to it to 1e-15 on
cylinders and on a spiral, compared once at the port). The checks here are geometric (the overlap is the area
of the mid-surface) and electric: the terminal voltage of two soldered tubes and of a spiral with turn-to-turn
contact against one-dimensional line models solved in the test.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em3d import Model3D, join_meshes, rect_mesh
from rebco_ai.em3d.mortar import face_overlap_matrices, overlap_matrices, planar_chart, smooth_patches
from rebco_ai.em3d.volume import TetMesh, box_tets

balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]


def tube(R, z0, z1, nz, nphi, twist=0.0):
    wrap = lambda p: np.column_stack([R * np.cos(p[:, 1] / R + twist), R * np.sin(p[:, 1] / R + twist), p[:, 0]])
    return rect_mesh(np.linspace(z0, z1, nz + 1), np.linspace(0.0, 2 * np.pi * R, nphi + 1), transform=wrap, periodic=True)


def spiral(r0, pitch, turns, w, nphi, nz=4):
    r = lambda th: r0 + pitch * th / (2 * np.pi)
    wind = lambda p: np.column_stack([r(p[:, 1]) * np.cos(p[:, 1]), r(p[:, 1]) * np.sin(p[:, 1]), p[:, 0]])
    return rect_mesh(np.linspace(0.0, w, nz + 1), np.linspace(0.0, 2 * np.pi * turns, int(nphi * turns) + 1), transform=wind)


def test_planar_sheets_give_the_planar_mortar():
    a = rect_mesh(np.linspace(-1.0, 1.0, 9), np.linspace(-2.0, 2.0, 17))
    yb = np.concatenate([np.linspace(-2.0, 0.0, 9), np.linspace(0.0, 2.0, 14)[1:]])
    b = rect_mesh(np.linspace(-1.0, 1.0, 12), yb, transform=lambda p: p + np.array([0.7, -0.5, 0.1]))
    m = join_meshes([a, b], regions="part")
    tk, tl = m.t[m.region == 0], m.t[m.region == 1]
    ref = overlap_matrices(m.N, tk, tl, planar_chart(m.p, [0.0, 0.0, 1.0])[0])
    new = face_overlap_matrices(m.p, tk, tl, gap=0.2)
    for k in range(3):
        assert abs(ref[k] - new[k]).max() < 1e-14
    assert new[3]["w"].sum() == pytest.approx(1.3 * 3.5, rel=1e-12)
    assert face_overlap_matrices(m.p, tk, tl, gap=0.05)[3]["w"].sum() == 0.0  # further apart than the gap: no contact


def test_overlap_on_cylinders_and_on_a_spiral_is_the_mid_surface():
    """Two coaxial tubes with meshes that match neither along nor around: the overlap is the area of the
    cylinder half-way between them, short by the faceting (second order: -2.0e-3, -5.7e-4 with 24 and 48 around).
    A spiral against its next wrap: the turn-to-turn area (-7e-4 with 48 per turn)."""
    R, d, L = 5e-3, 0.2e-3, 0.02
    err = []
    for nphi in (24, 48):
        m = join_meshes([tube(R, 0.0, L, 10, nphi), tube(R + d, 0.0, L, 13, nphi + 8, twist=0.1)], regions="part")
        Kkk, Kkl, Kll, q = face_overlap_matrices(m.p, m.t[m.region == 0], m.t[m.region == 1], gap=1.5 * d)
        err.append(q["w"].sum() / (2 * np.pi * (R + d / 2) * L) - 1.0)
        # no transfer between equal potentials, on any pair of meshes
        assert np.abs((Kkk + Kll - Kkl - Kkl.T) @ np.ones(m.N)).max() < 1e-18
    assert -4e-3 < err[0] < 0.0 and abs(err[1]) < 0.35 * abs(err[0])
    r0, pitch, turns, w = 5e-3, 0.12e-3, 6, 4e-3
    s = spiral(r0, pitch, turns, w, 48)
    q = face_overlap_matrices(s.p, s.t, s.t, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)[3]
    th = np.linspace(0.0, 2 * np.pi * (turns - 1), 20001)
    length = np.trapezoid(np.hypot(r0 + pitch * th / (2 * np.pi) + pitch / 2, pitch / (2 * np.pi)), th)
    assert q["w"].sum() == pytest.approx(length * w, rel=2e-3)
    # without gap_min a wrap would pair with itself; without oneside every pair would count twice
    twice = face_overlap_matrices(s.p, s.t, s.t, gap=1.5 * pitch, gap_min=0.5 * pitch)[3]["w"].sum()
    assert twice == pytest.approx(2.0 * q["w"].sum(), rel=1e-9)


def two_lines(r1, r2, g, a, Lo, b, n=4000):
    """Line 1 on [-a, Lo], line 2 on [0, Lo + b], a conductance g per length between them on [0, Lo]; 1 A into
    line 1 at -a, line 2 grounded at Lo + b: the potential at the feed."""
    h = (a + Lo + b) / n
    x = -a + h * np.arange(n + 1)
    on1, on2 = x <= Lo + 1e-12, x >= -1e-12
    i1, i2 = -np.ones(n + 1, int), -np.ones(n + 1, int)
    i1[on1] = np.arange(on1.sum())
    i2[on2] = on1.sum() + np.arange(on2.sum())
    N = int(on1.sum() + on2.sum())
    Am = sp.lil_matrix((N, N))

    def link(i, j, c):
        Am[i, i] += c
        Am[j, j] += c
        Am[i, j] -= c
        Am[j, i] -= c

    for k in range(n):
        for idx, r in ((i1, r1), (i2, r2)):
            if idx[k] >= 0 and idx[k + 1] >= 0:
                link(idx[k], idx[k + 1], 1.0 / (r * h))
    both = np.nonzero(on1 & on2)[0]
    wts = np.full(len(both), h)
    wts[[0, -1]] *= 0.5
    for k, wk in zip(both, wts, strict=True):
        link(i1[k], i2[k], g * wk)
    rhs = np.zeros(N)
    rhs[i1[0]] = 1.0
    keep = np.setdiff1d(np.arange(N), [i2[n]])
    V = np.zeros(N)
    V[keep] = spla.spsolve(Am.tocsr()[keep][:, keep], rhs[keep])
    return float(V[i1[0]])


@pytest.mark.parametrize("transfer_length", [5e-3, 2e-3])
def test_two_soldered_tubes_against_the_line_model(transfer_length):
    """An inner and an outer tube of different sheet resistance, soldered over 20 mm, meshes that do not match:
    current into the inner tube's free end, out of the outer one's. Terminal voltage against two lines with the
    conductance of the cylindrical layer between them: +0.6 % with 16 elements around (the contact's area is
    1.3 % short by the faceting), +0.14 % with 32."""
    R, d, a, Lo, b, I0, Rs1, Rs2 = 5e-3, 0.2e-3, 10e-3, 20e-3, 10e-3, 100.0, 1e-5, 4e-6
    r1, r2 = Rs1 / (2 * np.pi * R), Rs2 / (2 * np.pi * (R + d))
    g = 1.0 / (transfer_length**2 * (r1 + r2))
    rho_c = 2 * np.pi * (R + d / 2) / g
    mesh = join_meshes([tube(R, -a, Lo, 30, 16), tube(R + d, 0.0, Lo + b, 30, 20, twist=0.13)], regions="part")
    rad = lambda p: np.hypot(p[:, 0], p[:, 1])
    m = Model3D(mesh, {0: Ohmic(Rs1), 1: Ohmic(Rs2)}, contacts=[dict(regions=(0, 1), rho=rho_c, gap=1.5 * d)],
                electrodes=[dict(name="lead", sheet_nodes=lambda p: (p[:, 2] < -a + 1e-9) & (rad(p) < R + d / 2)),
                            dict(name="ground", sheet_nodes=lambda p: (p[:, 2] > Lo + b - 1e-9) & (rad(p) > R + d / 2), ground=True)])  # fmt: skip
    r = m.run(None, 20e-3, breakpoints=[2e-3], record=[20e-3], dt_max=2e-3, electrode_currents=lambda t: np.array([I0 * min(t / 2e-3, 1.0)]), scheme="euler")[-1]
    assert r["electrode_potential"]["lead"] == pytest.approx(I0 * two_lines(r1, r2, g, a, Lo, b), rel=0.012)
    assert m.contacts[0]["area"] == pytest.approx(2 * np.pi * (R + d / 2) * Lo, rel=0.02)
    assert r["contact_net_current"][0] == pytest.approx(I0, rel=1e-9) and abs(balance(r)) < 1e-8


def spiral_line(r0, pitch, turns, w, Rs, rho_c, per_turn=2000):
    """A spiral strip as a line: conduction along it, and through the contact between a point and the point one
    turn further out. 1 A into the inner end, the outer end grounded: the potential of the inner end."""
    n = int(per_turn * turns)
    th = np.linspace(0.0, 2 * np.pi * turns, n + 1)
    dth = th[1] - th[0]
    r = r0 + pitch * th / (2 * np.pi)
    Am = sp.lil_matrix((n + 1, n + 1))

    def link(i, j, c):
        Am[i, i] += c
        Am[j, j] += c
        Am[i, j] -= c
        Am[j, i] -= c

    for i in range(n):
        link(i, i + 1, w / (Rs * np.hypot(0.5 * (r[i] + r[i + 1]), pitch / (2 * np.pi)) * dth))
    wts = np.full(n + 1 - per_turn, dth)
    wts[[0, -1]] *= 0.5
    for i in range(n + 1 - per_turn):
        link(i, i + per_turn, w * np.hypot(r[i] + pitch / 2, pitch / (2 * np.pi)) * wts[i] / rho_c)
    rhs = np.zeros(n + 1)
    rhs[0] = 1.0
    V = np.zeros(n + 1)
    V[:n] = spla.spsolve(Am.tocsr()[:n][:, :n], rhs[:n])
    return float(V[0])


@pytest.mark.parametrize("rho_c", [1e-6, 1e-8, 1e-10])
def test_spiral_with_turn_to_turn_contact_against_the_ladder(rho_c):
    """Six turns of an ohmic strip, 0.12 mm apart, in contact with the next wrap: current into the inner end, out
    of the outer. With a poor contact (1e-6 ohm m^2) the current follows the strip; with a good one (1e-10) it
    crosses the turns and the voltage is 23 times lower. Terminal voltage against the ladder: -0.07 %, -0.01 %,
    -0.16 % with 48 elements per turn (-0.02, -0.002, -0.04 % with 96)."""
    r0, pitch, turns, w, Rs, I0 = 5e-3, 0.12e-3, 6, 4e-3, 1e-5, 10.0
    rad = lambda p: np.hypot(p[:, 0], p[:, 1])
    m = Model3D(spiral(r0, pitch, turns, w, 48), Ohmic(Rs),
                contacts=[dict(regions=(0, 0), rho=rho_c, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)],
                electrodes=[dict(name="inner", sheet_nodes=lambda p: rad(p) < r0 + 1e-9),
                            dict(name="outer", sheet_nodes=lambda p: rad(p) > r0 + pitch * turns - 1e-9, ground=True)])  # fmt: skip
    r = m.run(None, 0.2, breakpoints=[0.02], record=[0.2], dt_max=0.02, electrode_currents=lambda t: np.array([I0 * min(t / 0.02, 1.0)]), scheme="euler")[-1]
    U = r["electrode_potential"]["inner"]
    assert U == pytest.approx(I0 * spiral_line(r0, pitch, turns, w, Rs, rho_c), rel=4e-3)
    assert abs(balance(r)) < 1e-6
    along = I0 * Rs * 0.2001 / w  # the strip alone, 0.2 m long
    assert (U > 0.99 * along) if rho_c == 1e-6 else (U < 0.6 * along)
    with pytest.raises(ValueError, match="in contact with itself needs gap"):
        Model3D(spiral(r0, pitch, 2, w, 24), Ohmic(Rs), contacts=[(0, 0, rho_c)])


GAP, W, A_, LO, B_ = 50e-6, 4e-3, 10e-3, 20e-3, 10e-3


def lap_joint(contact, ny=30):
    strip = rect_mesh(np.linspace(0, W, 6), np.linspace(-A_, LO, ny + 4), transform=lambda p: p + np.array([0.0, 0.0, GAP]))
    bar = TetMesh(*box_tets(np.linspace(0, W, 5), np.linspace(0.0, LO + B_, ny + 1), np.linspace(-1e-3, 0.0, 3)), 2e-9)
    return Model3D(strip, Ohmic(1e-5), volume=bar, contacts=[contact])


def test_sheet_on_a_block_through_the_curved_path_is_the_planar_contact():
    """A tape on a copper bar, meshes that do not match: with ``gap`` the contact form is the planar one to
    rounding. It was 1.6 % off (the area 0.07 % too large) while the vertex normals of the bar's top face were
    averaged with those of its sides round the edges: the faces are now taken patch by patch between creases."""
    a = lap_joint((0, "volume", 1e-9))
    b = lap_joint(dict(regions=(0, "volume"), rho=1e-9, gap=1.5 * GAP))
    assert b.contacts[0]["area"] == pytest.approx(W * LO, rel=1e-12)
    assert abs(a.Lc - b.Lc).max() < 1e-12 * abs(a.Lc).max()
    bf = b.vol.boundary_faces_outward()
    patch = smooth_patches(b.vol.p, bf)
    assert len(np.unique(patch)) == 6  # the six faces of the bar


def rod(R, z0, z1, nr, nz):
    """A round rod of tetrahedra: a box mesh with its square cross-section mapped onto the disc."""
    p, t = box_tets(np.linspace(-1, 1, nr + 1), np.linspace(-1, 1, nr + 1), np.linspace(z0, z1, nz + 1))
    r = np.hypot(p[:, 0], p[:, 1])
    s = np.where(r > 0, np.maximum(abs(p[:, 0]), abs(p[:, 1])) / np.where(r > 0, r, 1.0), 0.0)
    return np.column_stack([R * p[:, 0] * s, R * p[:, 1] * s, p[:, 2]]), t


def test_tube_soldered_round_a_copper_rod_against_the_line_model():
    """A sheet tube soldered over 12 mm round a copper rod (a curved face of a volume): current into the tube's
    free end, out of the rod's. Against the two lines, the rod's with the cross-section its mesh has (a polygon
    of 16 sides: 2.6 % less than the disc): +0.6 % on this mesh, the contact's area 0.5 % short by the faceting (+1.1 % and
    +0.6 % against the disc's cross-section with 16 and 24 sides)."""
    R, d, a, Lo, b, I0, Rs, rho, lt = 2e-3, 0.1e-3, 6e-3, 12e-3, 6e-3, 100.0, 1e-5, 2e-9, 4e-3
    vol = TetMesh(*rod(R, 0.0, Lo + b, 4, 12), rho)
    r1, r2 = Rs / (2 * np.pi * (R + d)), rho * (Lo + b) / vol.vol.sum()
    g = 1.0 / (lt**2 * (r1 + r2))
    m = Model3D(tube(R + d, -a, Lo, 16, 14, twist=0.13), Ohmic(Rs), volume=vol,
                contacts=[dict(regions=(0, "volume"), rho=2 * np.pi * (R + d / 2) / g, gap=2.5 * d)],
                electrodes=[dict(name="lead", sheet_nodes=lambda p: p[:, 2] < -a + 1e-9),
                            dict(name="ground", volume_nodes=lambda p: p[:, 2] > Lo + b - 1e-9, ground=True)])  # fmt: skip
    r = m.run(None, 20e-3, breakpoints=[2e-3], record=[20e-3], dt_max=2e-3, electrode_currents=lambda t: np.array([I0 * min(t / 2e-3, 1.0)]), scheme="euler")[-1]
    U = r["electrode_potential"]["lead"]
    assert U == pytest.approx(I0 * two_lines(r1, r2, g, a, Lo, b), rel=0.012)
    assert m.contacts[0]["area"] == pytest.approx(2 * np.pi * (R + d / 2) * Lo, rel=0.01)
    assert r["contact_net_current"][0] == pytest.approx(I0, rel=1e-9)
    assert abs((r["Wsrc"] - r["Q"] - r["Qc"] - r["Qv"] - r["W"] - r["Dnum"]) / r["Wsrc"]) < 1e-7


def test_boundary_faces_of_a_volume_point_outwards():
    vol = TetMesh(*box_tets(np.linspace(0, 0.03, 4), np.linspace(0, 0.02, 3), np.linspace(0, 0.01, 3), keep=lambda c: ~((c[:, 0] > 0.01) & (c[:, 0] < 0.02) & (c[:, 1] < 0.01))), 1e-8)
    f = vol.boundary_faces_outward()
    assert np.array_equal(np.sort(f, axis=1), vol.bfaces)
    nA = 0.5 * np.cross(vol.p[f[:, 1]] - vol.p[f[:, 0]], vol.p[f[:, 2]] - vol.p[f[:, 0]])
    # divergence theorem: the outward area vectors sum to zero, and (1/3) sum centroid . area vector is the volume
    assert np.abs(nA.sum(axis=0)).max() < 1e-18
    assert np.einsum("ij,ij->", vol.p[f].mean(axis=1), nA) / 3.0 == pytest.approx(vol.vol.sum(), rel=1e-12)
