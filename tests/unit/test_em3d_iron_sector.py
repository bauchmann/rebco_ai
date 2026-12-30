"""Sector symmetry of the 3D iron (``Iron3D(images=sector_images(...))``, D25): one sector of a body that goes
all the way round, against the whole body written out. The iron's two cut faces are found, taken out of its
surface and tied: the potential on one is s times the L2 projection of the other's turned trace, so that the
two faces need not have the same mesh (D23); the master is the face with the coarser trace. Generic bodies
only (a ring, a cylinder): no magnet's yoke belongs here (D7)."""

import warnings

import numpy as np
import pytest

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em3d import Model3D, SurfaceMesh, rect_mesh
from rebco_ai.em3d.iron import MU0, Iron3D, cut_face_tie
from rebco_ai.em3d.volume import box_tets
from rebco_ai.linalg.hmat_point import combine_images, mirror_images, sector_images
from rebco_ai.materials.bh import BHCurve
from rebco_ai.materials.critical_current import KcKim

STEEL = BHCurve(np.array([0.0, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0, 2.4]), np.array([0.0, 60.0, 150.0, 400.0, 1500.0, 8000.0, 30000.0, 3.4e5]))
X = np.array([[0.0, 0.0, 0.03], [0.004, 0.003, 0.002], [0.05, 0.01, 0.004], [-0.02, 0.045, -0.012], [0.012, -0.03, 0.02]])  # in the air, in any sector


def cyl(q):
    """(r, phi, z) -> (x, y, z)."""
    return np.column_stack([q[:, 0] * np.cos(q[:, 1]), q[:, 0] * np.sin(q[:, 1]), q[:, 2]])


def sector(r, phi, z, move=None):
    """A sector of a ring (or, with r[0] = 0, of a cylinder) on a grid in (r, phi, z), six tetrahedra per cell.
    move: a map of the grid's (r, phi, z), to shift nodes before the sector is bent. The two faces phi = const
    have the same triangles turned, unless ``move`` says otherwise."""
    q, t = box_tets(r, phi, z)
    p = cyl(q if move is None else move(q))
    _, first, inv = np.unique(np.round(p / 1e-10).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    t = np.asarray(inv).ravel()[t]  # the nodes on the axis of a cylinder are one node per height
    return p[first], t[[len(set(row)) == 4 for row in t]]


def written_out(p, t, images):
    """The whole body from its sector: a copy per image, coinciding nodes merged. Returns p, t and per copy the
    sign of the potential and the whole mesh's node of every node of the sector."""
    P = np.vstack([p @ np.asarray(R).T + tt for R, tt, _ in images])
    _, first, inv = np.unique(np.round(P / 1e-9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    return P[first], inv[np.vstack([t + k * len(p) for k in range(len(images))])], [(sg, inv[k * len(p) : (k + 1) * len(p)]) for k, (_, _, sg) in enumerate(images)]


R0 = 0.03
FIELDS = {  # source fields H = -grad Phi (A/m per unit amplitude) with Phi(g x) = s Phi(x) under the sector's rotation
    "dipole": lambda Y: np.column_stack([0.3 * Y[:, 2] / R0, np.ones(len(Y)), 0.3 * Y[:, 0] / R0]),  # Phi = -y - 0.3 x z / R0
    "quadrupole": lambda Y: np.column_stack([Y[:, 1] * (1 + Y[:, 2] / R0), Y[:, 0] * (1 + Y[:, 2] / R0), Y[:, 0] * Y[:, 1] / R0]) / R0,  # Phi = -x y (1 + z / R0)
    "sextupole": lambda Y: np.column_stack([6 * Y[:, 0] * Y[:, 1], 3 * (Y[:, 0] ** 2 - Y[:, 1] ** 2), np.zeros(len(Y))]) / R0**2,  # Phi = -(3 x^2 y - y^3)
    "periodic": lambda Y: np.column_stack([Y[:, 0], Y[:, 1], -2 * Y[:, 2] + 0.5 * R0]) / R0,  # Phi = -(x^2 + y^2) / 2 + z^2 - 0.5 R0 z: the same in every sector
}
RING = (np.linspace(0.02, 0.04, 4), np.linspace(-0.008, 0.012, 4))
CASES = {  # the images, the field, r and z of the grid, cells in phi
    "half a ring, dipole (n = 2: the two cut faces in one plane)": (sector_images(2), "dipole", *RING, 6),
    "a quarter of a ring, quadrupole": (sector_images(4), "quadrupole", *RING, 4),
    "a sixth of a ring, sextupole": (sector_images(6), "sextupole", *RING, 3),
    "a third of a ring, periodic": (sector_images(3, antiperiodic=False), "periodic", *RING, 5),
    "a quarter of a cylinder, quadrupole (the axis held)": (sector_images(4), "quadrupole", np.linspace(0.0, 0.03, 4), RING[1], 3),
    "a third of a cylinder, periodic (the axis in both faces)": (sector_images(3, antiperiodic=False), "periodic", np.linspace(0.0, 0.03, 4), RING[1], 4),
    "an eighth of a ring: a quarter with an odd mirror in z": (combine_images(sector_images(4), mirror_images("z", signs=[-1.0])), "quadrupole_z", RING[0], np.linspace(0.0, 0.012, 3), 4),
}
FIELDS["quadrupole_z"] = lambda Y: np.column_stack([Y[:, 1] * Y[:, 2], Y[:, 0] * Y[:, 2], Y[:, 0] * Y[:, 1]]) / R0**2  # Phi = -x y z: odd in z too


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("steel", ["linear", "saturating"])
def test_one_sector_against_the_whole_body(case, steel):
    """One sector with the same triangles on its two cut faces against the whole body: the reaction field in the
    air, the reduced potential and the vector potential (the boundary elements', whose charge solve ties the two
    cut faces face to face; and the magnetisation's) to 1e-9 (measured 1e-12 to 1e-11), linear and far into
    saturation, in the same number of Newton iterations; the potential in the iron of every
    copy up to the constant that a periodic body leaves free."""
    images, field, r, z, nphi = CASES[case]
    n = sum(1 for R, _, _ in images if R[2, 2] > 0)
    bh, H0 = (BHCurve.linear(500.0), 1e4) if steel == "linear" else (STEEL, 4e6)
    p, t = sector(r, np.linspace(0.0, 2 * np.pi / n, nphi + 1), z)
    pf, tf, copies = written_out(p, t, images)
    Hs = lambda Y: H0 * FIELDS[field](Y)
    part, whole = Iron3D(p, t, bh, images=images), Iron3D(pf, tf, bh)
    assert len(part.ties) == 1 and part.nt * len(images) == whole.nt  # the cut faces are not boundary
    assert np.all(np.isin(np.abs(part.ties[0]["sP"]), [0.0, 1.0]))  # the same nodes on both: a permutation
    sp_, sw = part.solve(Hs), whole.solve(Hs)
    assert sp_.converged and sw.converged and abs(sp_.it - sw.it) <= 3  # the two line searches part at rounding where the steel saturates
    if steel == "saturating":
        assert np.linalg.norm(part.B_iron(sp_), axis=1).max() > 2.5
    Bp, Bw = part.field_at(sp_, X), whole.field_at(sw, X)
    assert np.abs(Bp - Bw).max() < 1e-9 * np.abs(Bw).max()
    assert np.abs(part.potential_at(sp_, X) - whole.potential_at(sw, X)).max() < 1e-9 * np.abs(whole.potential_at(sw, X)).max()
    assert part.boundary_potential() and whole.boundary_potential()
    for source in ("boundary", "magnetisation"):
        Ap, Aw = part.vector_potential_at(sp_, 3 * X, source=source), whole.vector_potential_at(sw, 3 * X, source=source)
        assert np.abs(Ap - Aw).max() < 1e-9 * np.abs(Aw).max()
    odd = any(sg < 0 for _, _, sg in images)
    const = np.mean([sw.psi[nodes] - sg * sp_.psi for sg, nodes in copies])  # the whole body's own free constant
    for sg, nodes in copies:
        assert np.abs(sw.psi[nodes] - const - sg * sp_.psi).max() < 1e-8 * np.abs(sp_.psi).max()
    assert (len(part.held) > 0) == (odd and (r[0] == 0.0 or len(images) > n))  # the axis of an antiperiodic sector, an odd mirror plane


def split_face_triangle(p, t, on_face):
    """One more node on a face of the mesh: the first tetrahedron with a face whose three corners satisfy
    ``on_face`` is cut in three about that face's centroid. Nothing else changes (the face is on the cut: no
    tetrahedron shares it)."""
    for k, tet in enumerate(t):
        for drop in range(4):
            f = np.delete(tet, drop)
            if on_face(p[f]).all():
                m = len(p)
                new = [np.where(tet == f[j], m, tet) for j in range(3)]
                return np.vstack([p, p[f].mean(axis=0)]), np.vstack([np.delete(t, k, axis=0), new])
    raise ValueError("no such face")


QUARTER = (np.linspace(0.02, 0.04, 5), np.linspace(0.0, np.pi / 2, 6), np.linspace(-0.008, 0.012, 5))


def slide(amount):
    """Nodes moved in r within their surface phi = const, growing from the first cut face (nothing) to the
    second: there the nodes inside the face AND those on its edges z = const sit elsewhere than on the first."""
    r0, r1 = QUARTER[0][0], QUARTER[0][-1]
    return lambda q: np.column_stack([q[:, 0] + amount * (q[:, 1] / QUARTER[1][-1]) * (r1 - r0) * np.sin(np.pi * (q[:, 0] - r0) / (r1 - r0)), q[:, 1], q[:, 2]])


def test_the_tie_of_two_different_triangulations_of_a_face():
    """``cut_face_tie`` on a plane face that stands askew in space, meshed 3 x 2 (the master) and 5 x 4 with
    shifted nodes (the slave), the master a quarter turn about z away: both mass matrices sum to the area, the
    projection Mss^-1 Msm has unit row sums and carries a function that is linear on the face over exactly
    (1e-12), and with the same triangles on both it is the identity."""
    def face(nu, nv, shift=0.0):
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
        u = u + shift * np.sin(np.pi * u) * np.sin(np.pi * v)
        idx = lambda i, j: i * (nv + 1) + j
        tri = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)) for i in range(nu) for j in range(nv)] + [(idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)) for i in range(nu) for j in range(nv)]
        return np.column_stack([0.01 + 0.02 * u.ravel(), np.zeros(u.size), -0.005 + 0.015 * v.ravel() + 0.004 * u.ravel()]), np.array(tri)

    R = sector_images(4)[1][0]
    pm, tm = face(3, 2)
    ps, ts = face(5, 4, shift=0.07)
    p = np.vstack([pm, ps @ R.T])
    nm_, ns_, Mss, Msm = cut_face_tie(p, tm, ts + len(pm), R, np.zeros(3))
    area = 0.02 * 0.015
    assert Mss.sum() == pytest.approx(area, rel=1e-12) and Msm.sum() == pytest.approx(area, rel=1e-12)
    P = np.linalg.solve(Mss, Msm)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)
    lin = lambda y: 3.0 + 40.0 * y[:, 0] - 25.0 * y[:, 2]  # of the master's coordinates
    np.testing.assert_allclose(P @ lin(p[nm_]), lin(p[ns_] @ R), atol=1e-12)
    same = np.vstack([pm, pm @ R.T])
    _, _, Mss, Msm = cut_face_tie(same, tm, tm + len(pm), R, np.zeros(3))
    np.testing.assert_allclose(np.linalg.solve(Mss, Msm), np.eye(len(pm)), atol=1e-12)
    with pytest.raises(ValueError, match="not images of each other"):
        cut_face_tie(np.vstack([pm, 1.1 * ps @ R.T]), tm, ts + len(pm), R, np.zeros(3))


@pytest.mark.parametrize("mesh", ["nodes moved on the second face", "a node more on the second face", "a node more on the first face"])
def test_cut_faces_with_different_meshes(mesh):
    """A quarter of a ring whose two cut faces do not have the same mesh: the second face's nodes moved (inside
    the face and along its rim), or one of the faces with a node more than the other.
    - The master is the face with fewer nodes, whichever of the two it is.
    - A patch test of the tie: iron of mu_r = 1 in a uniform axial field is not there at all, and the potential
      is linear, -H z. A tie that carries linear functions over exactly leaves the reaction at rounding (1e-9 of
      mu0 H; a pointwise tie of moved nodes would not).
    - In the quadrupole's field with steel at 2 T, against the sector with the same mesh on both faces. One node
      more, at the centroid of a triangle: the same field to rounding, because the projection of a trace that is
      linear on that triangle puts the new node on it (the two meshes hold the same functions). Nodes moved:
      another discretisation of the same problem, 2.2e-3 apart on this mesh and 4.7e-4 on one twice as fine
      (second order); asserted 1e-2, and that refining at least halves it."""
    images = sector_images(4)
    p0, t0 = sector(*QUARTER)
    if mesh == "nodes moved on the second face":
        p, t = sector(*QUARTER, move=slide(0.1))
    else:
        phi = 0.0 if "first" in mesh else np.pi / 2
        p, t = split_face_triangle(p0, t0, lambda y: np.abs(np.arctan2(y[:, 1], y[:, 0]) - phi) < 1e-9)
    Hq = lambda Y: 3e5 * FIELDS["quadrupole"](Y)
    ref, part = Iron3D(p0, t0, STEEL, images=images), Iron3D(p, t, STEEL, images=images)
    tie = part.ties[0]
    assert not np.all(np.isin(np.abs(tie["sP"]), [0.0, 1.0]))
    assert tie["nodes"][0] <= tie["nodes"][1]
    on_first = np.abs(part.p[tie["master"]][:, 1]).max() < 1e-12  # the first face is the plane y = 0
    assert on_first == (mesh != "a node more on the first face")
    sq = part.solve(Hq)
    Bq, Br = part.field_at(sq, X), ref.field_at(ref.solve(Hq), X)
    apart = np.abs(Bq - Br).max() / np.abs(Br).max()
    # the boundary elements' vector potential needs the same triangles on both cut faces: here the magnetisation's
    assert ref.boundary_potential() and not part.boundary_potential()
    np.testing.assert_array_equal(part.vector_potential_at(sq, 3 * X), part.vector_potential_at(sq, 3 * X, source="magnetisation"))
    with pytest.raises(NotImplementedError, match="same triangles"):
        part.vector_potential_at(sq, 3 * X, source="boundary")
    assert apart < (1e-2 if "moved" in mesh else 1e-9)
    if "moved" in mesh:
        fine = [np.linspace(v[0], v[-1], 2 * len(v) - 1) for v in QUARTER]
        a, b = Iron3D(*sector(*fine), STEEL, images=images), Iron3D(*sector(*fine, move=slide(0.1)), STEEL, images=images)
        Ba, Bb = a.field_at(a.solve(Hq), X), b.field_at(b.solve(Hq), X)
        assert 1e-5 < np.abs(Ba - Bb).max() / np.abs(Ba).max() < 0.5 * apart
    # the patch test, on the periodic sector of the same mesh
    per = sector_images(4, antiperiodic=False)
    air = Iron3D(p, t, BHCurve.linear(1.0), images=per)
    st = air.solve(lambda Y: np.tile([0.0, 0.0, 1e4], (len(Y), 1)))
    assert np.abs(air.field_at(st, X)).max() < 1e-9 * MU0 * 1e4
    assert np.ptp(st.psi + 1e4 * air.p[:, 2]) < 1e-9 * 1e4 * np.ptp(air.p[:, 2])


def test_a_sector_of_sheets_with_its_iron_against_the_whole():
    """Three flat strips at 120 degrees over an iron ring, in an axial field ramp (the periodic sector; a
    uniform field has no other sector symmetry): one strip and a third of the ring against the three strips and
    the ring. Loss, state, the iron's field at the strip and the field in the air: 1e-6 (the coupling of sheets
    and iron is iterated to a tolerance), with the same mesh on the two cut faces and with nodes moved on one
    (then against its own whole only in the loss, 1e-2: the whole ring of that mesh cannot be written out)."""
    law = lambda: PowerLaw(KcKim(2.5e4, 0.05), n=25.0)
    images = sector_images(3, antiperiodic=False)
    turn = lambda y, a: y @ np.array([[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    one = rect_mesh(np.linspace(0.022, 0.030, 7), np.linspace(-0.004, 0.004, 7), transform=lambda q: turn(q + np.array([0.0, 0.0, 0.006]), np.pi / 3))
    three = SurfaceMesh(np.vstack([one.p @ R.T for R, _, _ in images]), np.vstack([one.t + k * one.N for k in range(3)]))
    grid = (np.linspace(0.018, 0.034, 4), np.linspace(0.0, 2 * np.pi / 3, 6), np.linspace(-0.004, 0.004, 3))
    p, t = sector(*grid)
    pf, tf, _ = written_out(p, t, images)
    field = lambda t_: np.array([0.0, 0.0, 0.03 * min(t_ / 0.05, 1.0)])
    kw = dict(dt_max=0.005, record=[0.05])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        part = Model3D(one, law(), images=images, iron=Iron3D(p, t, STEEL, images=images))
        full = Model3D(three, law(), iron=Iron3D(pf, tf, STEEL))
        rp, rf = (m.run(field, 0.05, **kw)[-1] for m in (part, full))
        bare = Model3D(one, law(), images=images).run(field, 0.05, **kw)[-1]
        r0, r1 = grid[0][0], grid[0][-1]
        moved = lambda q: np.column_stack([q[:, 0] + 0.1 * (q[:, 1] / grid[1][-1]) * (r1 - r0) * np.sin(np.pi * (q[:, 0] - r0) / (r1 - r0)), q[:, 1], q[:, 2]])
        other = Model3D(one, law(), images=images, iron=Iron3D(*sector(*grid, move=moved), STEEL, images=images))
        ro = other.run(field, 0.05, **kw)[-1]
    assert rp["iron"].converged and 3.0 * rp["Qtr"] == pytest.approx(rf["Qtr"], rel=1e-6)
    assert np.abs(rp["x"][: part.N] - rf["x"][: part.N]).max() < 1e-6 * np.abs(rf["x"]).max()
    assert np.abs(rp["B_iron"] - rf["B_iron"][: one.Ne]).max() < 1e-6 * np.abs(rf["B_iron"]).max()
    assert abs(bare["Qtr"] / rp["Qtr"] - 1.0) > 0.02  # the ring matters
    Xp = np.array([[0.0, 0.0, -5e-3], [0.02, 0.03, 0.012], [-0.05, 0.01, 0.0]])
    Bp = part.field_at(rp["x"], Xp, B=field(0.05), iron_state=rp["iron"])
    Bf = full.field_at(rf["x"], Xp, B=field(0.05), iron_state=rf["iron"])
    assert np.abs(Bp - Bf).max() < 1e-6 * np.abs(Bf).max()
    assert not np.all(np.isin(np.abs(other.iron.ties[0]["sP"]), [0.0, 1.0])) and ro["Qtr"] == pytest.approx(rp["Qtr"], rel=1e-2)


def test_a_quadrupole_sector_of_sheets_with_its_iron_against_the_whole():
    """The antiperiodic sector with everything in it: four strips over an iron ring, driven by four loops whose
    currents alternate (a uniform field has no such symmetry): one strip and a quarter of the ring against the
    four strips and the ring. Loss and state 1e-6, the strips' currents alternating in the whole model."""
    from rebco_ai.kernels.segments import circular_loop

    law = lambda: PowerLaw(KcKim(2.5e4, 0.05), n=25.0)
    images = sector_images(4)
    turn = lambda y, a: y @ np.array([[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    one = rect_mesh(np.linspace(0.022, 0.030, 7), np.linspace(-0.004, 0.004, 7), transform=lambda q: turn(q + np.array([0.0, 0.0, 0.006]), np.pi / 4))
    four = SurfaceMesh(np.vstack([one.p @ R.T for R, _, _ in images]), np.vstack([one.t + k * one.N for k in range(4)]))
    p, t = sector(np.linspace(0.018, 0.034, 4), np.linspace(0.0, np.pi / 2, 5), np.linspace(-0.004, 0.004, 3))
    pf, tf, _ = written_out(p, t, images)
    c, a = 0.03 * np.cos(np.pi / 4), 0.03 * np.sin(np.pi / 4)
    loops = [circular_loop(0.008, center=(sx * c, sy * a, 0.016), axis=2) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    cur = lambda t_: 3000.0 * min(t_, 1.0) * np.array([1.0, -1.0, 1.0, -1.0])
    kw = dict(dt_max=0.1, record=[1.0], source_currents=cur)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        part = Model3D(one, law(), images=images, sources=loops, iron=Iron3D(p, t, STEEL, images=images))
        full = Model3D(four, law(), sources=loops, iron=Iron3D(pf, tf, STEEL))
        rp, rf = (m.run(None, 1.0, **kw)[-1] for m in (part, full))
        bare = Model3D(one, law(), images=images, sources=loops).run(None, 1.0, **kw)[-1]
    assert rp["iron"].converged and rp["Qtr"] > 0.0 and 4.0 * rp["Qtr"] == pytest.approx(rf["Qtr"], rel=1e-6)
    xs = np.concatenate([sg * rp["x"][: part.N] for _, _, sg in images])
    assert np.abs(xs - rf["x"][: full.N]).max() < 1e-6 * np.abs(rf["x"]).max()
    assert abs(bare["Qtr"] / rp["Qtr"] - 1.0) > 0.02  # the ring matters


def test_what_is_refused():
    """Iron and model share their images (D23), also for a sector; cut faces that are not images of each other."""
    p, t = sector(*QUARTER)
    one = rect_mesh(np.linspace(0.022, 0.030, 5), np.linspace(-0.004, 0.004, 5), transform=lambda q: (q + np.array([0.0, 0.03, 0.02]))[:, [0, 1, 2]])
    law = PowerLaw(KcKim(2.5e4, 0.05), n=25.0)
    with pytest.raises(ValueError, match="same images"):
        Model3D(one, law, images=sector_images(4), iron=Iron3D(p, t, STEEL, images=sector_images(4, antiperiodic=False)))
    # a quarter ring meshed over 80 degrees only: it does not reach its image, and both ends are surface
    q80, t80 = sector(QUARTER[0], np.linspace(0.0, np.radians(80.0), 6), QUARTER[2])
    assert Iron3D(q80, t80, STEEL, images=sector_images(4)).ties == []
