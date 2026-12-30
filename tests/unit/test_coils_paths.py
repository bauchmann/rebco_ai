"""The further paths of a ``coils.Winding`` (``coils.paths``): ``Straight``, ``Spline``, ``FlaredRacetrack`` and
``CantedCosTheta``. Each against something that does not come from its own code: a closed-form length, curvature or
field, an exact property of the construction, or the line model of a strip fed through its terminals. The numbers in
the docstrings are measured (ARM, 2026-12-30); the bounds leave a factor of about two unless said otherwise."""

import numpy as np
import pytest

from rebco_ai.coils import CantedCosTheta, FlaredRacetrack, Magnet, Racetrack, Spline, Straight, Winding
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.em3d import mortar
from rebco_ai.materials.critical_current import KcConst

MU0 = 4e-7 * np.pi
W, RS, RHO, I0 = 4e-3, 1e-5, 2e-9, 50.0  # the strip of ``test_em3d_windings``: width, sheet resistance, terminal layer, current
LAM = np.sqrt(RHO / RS)
ENDS = [dict(name="in", end="start", rho=RHO), dict(name="out", end="end", rho=RHO, ground=True)]
balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]
area = lambda m: 0.5 * np.linalg.norm(np.cross(m.p[m.t[:, 1]] - m.p[m.t[:, 0]], m.p[m.t[:, 2]] - m.p[m.t[:, 0]]), axis=1).sum()


def filament(P, pts):
    """Flux density (T) at the points P of 1 A along the polyline pts: the closed form of every straight piece."""
    out = np.zeros((len(P), 3))
    for i, p in enumerate(P):
        r1, r2 = pts[:-1] - p, pts[1:] - p
        n1, n2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2, axis=1)
        out[i] = 1e-7 * ((n1 + n2) / (n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=1)))) @ np.cross(r1, r2)
    return out


def middle(mesh, n_across, n_along):
    """The middle line of a sheet of ``rect_mesh`` (nodes j * (n_across + 1) + i): the mean of its two edges."""
    return mesh.p[: (n_along + 1) * (n_across + 1)].reshape(n_along + 1, n_across + 1, 3)[:, [0, -1]].mean(axis=1)


def line_model(L, La, Lb):
    """Resistance of an ohmic strip of length L fed through layers over La at one end and Lb at the other
    (``test_strip_fed_through_layered_electrodes_against_the_line_model``)."""
    return RS / W * (LAM / np.tanh(La / LAM) + LAM / np.tanh(Lb / LAM) + L - La - Lb)


def fed(winding, T=0.05):
    m = winding.model()
    return m.run(None, T, breakpoints=[5e-3], record=[T], dt_max=5e-3, electrode_currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]


def quarter(p0, t0, t1, a):
    """The cubic Bezier that stands for a quarter circle of radius a from p0, its direction turning from t0 to t1."""
    k = 4.0 / 3.0 * (np.sqrt(2.0) - 1.0)
    return np.array([p0, p0 + k * a * t0, p0 + a * t0 + (1.0 - k) * a * t1, p0 + a * t0 + a * t1])


def test_a_straight_cable_is_the_strip_between_two_terminals():
    """Geometry: the sheet is flat, its width along the part of ``across`` perpendicular to the cable (round-off). The
    field of its middle line is the closed form of a finite straight filament (one segment or forty: round-off,
    1e-12 asked). As a winding with a terminal over 10 mm at each end it is the strip of ``test_em3d_windings``,
    whose terminal voltage follows the line model to -2.1e-4 with 1 mm elements (the number of that test; 4e-4
    asked); "start" and "end" name the same terminals as "inner" and "outer"."""
    st = Straight((0.0, 0.0, 0.0), (0.04, 0.0, 0.0), across=(0.0, 1.0, 1.0))
    mesh, info = st.sheet(W, 40, 4)
    assert info["length"] == pytest.approx(0.04, rel=1e-14) and st.turns == 1 and st.terminal_turns == pytest.approx(0.1)
    np.testing.assert_allclose(st.b, [0.0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-15)
    np.testing.assert_allclose(mesh.n, np.tile(np.cross(st.b, st.t), (mesh.Ne, 1)), atol=1e-12)  # the normal is b x t
    assert area(mesh) == pytest.approx(0.04 * W, rel=1e-12) and 0.0 < info["s_tri"].min() < info["s_tri"].max() < 1.0
    B = filament(np.array([[0.02, 0.01, 0.0]]), middle(mesh, 4, 40))[0]
    np.testing.assert_allclose(B, [0.0, 0.0, 1e-7 / 0.01 * 2.0 * 0.02 / np.hypot(0.02, 0.01)], rtol=1e-12, atol=1e-20)
    path = Straight((0.0, 0.0, 0.0), (0.0, 0.04, 0.0), across=(1.0, 0.0, 0.0), terminal=10e-3)
    w = Winding(path, Ohmic(RS), height=W, n_along=40, n_across=4, terminals=ENDS)
    r = fed(w)
    assert r["electrode_potential"]["in"] == pytest.approx(I0 * line_model(0.04, 10e-3, 10e-3), rel=4e-4) and abs(balance(r)) < 1e-8
    same = Winding(path, Ohmic(RS), height=W, n_along=40, n_across=4, terminals=[dict(ENDS[0], end="inner"), dict(ENDS[1], end="outer")])
    for a, b in zip(w.electrodes(), same.electrodes(), strict=True):
        np.testing.assert_array_equal(a["sheet_triangles"], b["sheet_triangles"])
    assert len(w.electrodes()[0]["sheet_triangles"]) == 10 * 4 * 2 and w.info()["paths"][0]["type"] == "Straight"
    # what an open path refuses: a contact from turn to turn, a cross-section, and what does not define it
    with pytest.raises(ValueError, match="do not lie against each other"):
        Winding(path, Ohmic(RS), height=W, contact=1e-8)
    with pytest.raises(NotImplementedError, match="no cross-section"):
        w.cross_section()
    with pytest.raises(ValueError, match="one point"):
        Straight((0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="across is along the path"):
        Straight((0, 0, 0), (0, 0, 1))
    with pytest.raises(ValueError, match="terminal"):
        Straight((0, 0, 0), (1, 0, 0), terminal=0.6)


def test_a_bezier_spline_has_its_length_its_curvature_and_a_frame_without_twist():
    """Length: the parabola y = x^2 over -1 .. 1 as one quadratic Bezier, sqrt(5) + asinh(2) / 2, to round-off (1e-13
    asked); its stations lie on it (round-off) at equal distances (chords equal to 6e-4, the chords' own second order
    at 50 elements; 2e-3 asked), and ``bending`` gives its curvature 2 / (1 + 4 x^2)^1.5 to 5.5e-5 at 400 elements
    (2e-4 asked), all of it the easy way with ``across`` out of the plane.

    The frame: three quarter turns in the planes xy, yz and zx, the direction going from x to y to z and back to x.
    Each piece is plane, so its directions lie on a great circle whatever the cubic does in between, and the three
    arcs bound an octant of the sphere: carried without twist, the width comes back turned by the octant's solid
    angle pi / 2 about x, from z to -y, exactly (1e-18 measured, 1e-12 asked), for any number of elements. The frame
    stays perpendicular to the path and of unit length, and its twist by differences is 1e-3 rad/m beside curvatures
    of 20 /m."""
    par = Spline(np.array([[-1.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 1.0, 0.0]]))
    assert par.length == pytest.approx(np.sqrt(5.0) + 0.5 * np.arcsinh(2.0), rel=1e-13)
    _, r, t, b = par._line(50)
    d = np.linalg.norm(np.diff(r, axis=0), axis=1)
    assert np.abs(r[:, 1] - r[:, 0] ** 2).max() < 1e-14 and np.ptp(d) / d.mean() < 2e-3
    np.testing.assert_allclose(b, np.tile([0.0, 0.0, 1.0], (51, 1)), atol=1e-15)
    bd = par.bending(400)
    x = np.interp(bd["length"], np.linspace(0.0, par.length, 401), par._line(400)[1][:, 0])
    np.testing.assert_allclose(bd["easy"], 2.0 / (1.0 + 4.0 * x**2) ** 1.5, rtol=2e-4)
    assert np.abs(bd["hard"]).max() == 0.0 and np.abs(bd["twist"]).max() == 0.0

    e, a = np.eye(3), 0.05
    s1 = quarter(np.zeros(3), e[0], e[1], a)
    s2 = quarter(s1[-1], e[1], e[2], a)
    s3 = quarter(s2[-1], e[2], e[0], a)
    octant = Spline([s1, s2, s3], across=(0.0, 0.0, 1.0))
    assert octant.length == pytest.approx(3 * 0.5 * np.pi * a, rel=2e-4)  # +1.4e-4: the cubic is not the circle
    for n in (6, 30, 300):
        _, r, t, b = octant._line(n)
        np.testing.assert_allclose(t[-1], e[0], atol=1e-12)
        np.testing.assert_allclose(b[-1], -e[1], atol=1e-12)
        assert np.abs(np.sum(b * t, axis=1)).max() < 1e-14 and np.abs(np.linalg.norm(b, axis=1) - 1.0).max() < 1e-14
    bd = octant.bending(600)
    assert np.abs(bd["twist"]).max() < 5e-3 and np.abs(bd["hard"]).max() == pytest.approx(1.0 / a, rel=0.02) and np.abs(bd["easy"]).max() == pytest.approx(1.0 / a, rel=0.02)
    # the orientation as a function instead: the width along z wherever the path allows
    free = Spline([s1], across=lambda u: np.tile([0.0, 0.3, 1.0], (len(u), 1)))
    _, r, t, b = free._line(20)
    assert np.all(b[:, 2] > 0.9) and np.abs(np.sum(b * t, axis=1)).max() < 1e-14 and free.info()["orientation"] == "given"
    with pytest.raises(ValueError, match="in its direction"):
        Spline([s1, s3 - s3[0] + s1[-1]])  # s3 leaves along z where s1 arrives along y
    with pytest.raises(ValueError, match="control points"):
        Spline(np.zeros((1, 3)))


def test_a_winding_on_a_spline_carries_its_current_from_end_to_end():
    """Two quarter turns of radius 0.2 m, one bent the easy way and one the hard way, 4 mm wide, with a terminal over
    a fifteenth of the length at each end (four elements of sixty): the terminal voltage is the line model's with the
    spline's length, to -1.4e-3 with 60 elements (-3.7e-4 with 120, -1.1e-4 with 240: second order; 3e-3 asked). What
    is left at the end, about 2e-5, is the current crowding to the inside of the hard-way bend, (w / a)^2 / 12 on
    half the length. The energy balance closes to 3e-8 (1e-6 asked); the polygon of 60 chords is 1.1e-4 shorter than the
    spline (3e-4 asked).
    A cable of two tapes on the same path: two sheets 0.1 mm apart all the way (to 1.2e-7 m: the facets of the curved
    sheets; 5e-7 asked), their contact over the whole face (the spline's length times the width, to -1.2e-3 at 30 elements;
    3e-3 asked), both under the terminals."""
    e, a = np.eye(3), 0.2
    s1 = quarter(np.zeros(3), e[0], e[1], a)
    s2 = quarter(s1[-1], e[1], e[2], a)
    L = Spline([s1, s2]).length
    path = Spline([s1, s2], terminal=L / 15.0)
    w = Winding(path, Ohmic(RS), height=W, n_along=60, n_across=4, terminals=ENDS)
    r = fed(w)
    assert r["electrode_potential"]["in"] == pytest.approx(I0 * line_model(L, L / 15.0, L / 15.0), rel=3e-3) and abs(balance(r)) < 1e-6
    assert w.sheets[0]["length"] == pytest.approx(L, rel=3e-4) and w.info()["paths"][0]["orientation"] == "transported without twist"
    tape = Tape(PowerLaw(KcConst(3e4), 30.0), width=W)
    cable = Winding(path, Stack(tape, 2, 1e-4, contact=1e-8), n_along=30, n_across=2, terminals=ENDS)
    m = cable.model()
    cent = lambda k: cable.mesh.p[cable.mesh.t[cable.mesh.region == k]].mean(axis=1)
    d = np.linalg.norm(cent(1) - cent(0), axis=1)
    assert len(m.contacts) == 1 and m.contacts[0]["area"] == pytest.approx(L * W, rel=3e-3) and np.abs(d - 1e-4).max() < 5e-7
    assert sorted(np.unique(cable.mesh.region[cable.electrodes()[0]["sheet_triangles"]])) == [0, 1]


def test_a_flared_racetrack_is_the_flat_one_bent_in_the_plane_of_its_tape():
    """Against the flat racetrack with the developed straight (straight + 2 (r_flare flare + ramp)), same mesh counts:
    nothing moves between -straight / 2 and straight / 2, and no node moves in y (exactly). The tape's middle line
    keeps its length (-2.3e-5: chords of the bend instead of straight steps; 1e-4 asked) and the sheet its area
    (-9.1e-5; 3e-4 asked). The ends are plane sheets wound about the tilted axis (-sin flare, 0, cos flare): their
    normals are perpendicular to it (2e-14; 1e-11 asked). The outermost point of the middle line is where the
    construction puts it, z = z0 + h / 2 + r_flare (1 - cos flare) + (ramp + rho) sin flare with rho its distance
    from the end's centre on the flat racetrack (1e-10 m; 1e-9 asked). A turn still lies one pitch from the next all
    the way round: the faces of the turn-to-turn contact have the flat racetrack's area (-9.0e-5; 3e-4 asked).
    Without flare it is ``Racetrack`` bit for bit. The definition is this package's, not ROXIE's."""
    r_in, Ls, pitch, turns, h, al, Rf, ramp = 0.02, 0.1, 0.3e-3, 3, 4e-3, 0.3, 0.08, 0.01
    path = FlaredRacetrack(r_in, Ls, pitch, turns, al, Rf, ramp=ramp)
    assert path.developed == pytest.approx(Ls + 2.0 * (Rf * al + ramp), rel=1e-15) and path.wraps
    flat = Racetrack(r_in, path.developed, pitch, turns)
    m0, i0 = flat.sheet(h, (12, 40), 4)
    m1, i1 = path.sheet(h, (12, 40), 4)
    np.testing.assert_array_equal(m1.t, m0.t)
    np.testing.assert_array_equal(i1["s_tri"], i0["s_tri"])
    inside = np.abs(m0.p[:, 0]) <= 0.5 * Ls
    assert inside.sum() > 100 and np.abs(m1.p - m0.p)[inside].max() < 1e-15 and np.array_equal(m1.p[:, 1], m0.p[:, 1])
    na = i1["elements_along"]
    c0, c1 = middle(m0, 4, na), middle(m1, 4, na)
    length = lambda c: np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
    assert length(c0) == pytest.approx(i0["length"], rel=1e-12) and length(c1) == pytest.approx(length(c0), rel=1e-4)
    assert area(m1) == pytest.approx(area(m0), rel=3e-4)
    nu, end = np.array([-np.sin(al), 0.0, np.cos(al)]), np.isin(i1["stretch_tri"], [1, 3])
    assert np.abs(m1.n[end & (m1.cent[:, 0] > 0)] @ nu).max() < 1e-11 and np.abs(m1.n[end & (m1.cent[:, 0] < 0)] @ (nu * [-1.0, 1.0, 1.0])).max() < 1e-11
    k = np.argmax(c0[:, 0])
    rho = np.hypot(c0[k, 0] - 0.5 * flat.straight, c0[k, 1])
    np.testing.assert_allclose(c1[k], [0.5 * Ls + Rf * np.sin(al) + (ramp + rho) * np.cos(al), c0[k, 1], 0.5 * h + Rf * (1.0 - np.cos(al)) + (ramp + rho) * np.sin(al)], atol=1e-9)
    faces = lambda m: mortar.face_overlap_matrices(m.p, m.t, m.t, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)[3]["w"].sum()
    assert faces(m1) == pytest.approx(faces(m0), rel=3e-4)
    np.testing.assert_array_equal(FlaredRacetrack(r_in, Ls, pitch, turns, 0.0, Rf).sheet(h, (12, 40), 4)[0].p, Racetrack(r_in, Ls, pitch, turns).sheet(h, (12, 40), 4)[0].p)
    # an end each way: up at +x, down at -x, each to the height of its own construction; the area stays (-6.1e-5)
    two = FlaredRacetrack(r_in, Ls, pitch, turns, (0.3, -0.2), Rf)
    m2 = two.sheet(h, (12, 40), 4)[0]
    assert m2.p[m2.p[:, 0] > 0, 2].min() >= -1e-15 and m2.p[m2.p[:, 0] < 0, 2].max() <= h + 1e-15 and m2.p[:, 2].min() < -h
    assert area(m2) == pytest.approx(area(Racetrack(r_in, two.developed, pitch, turns).sheet(h, (12, 40), 4)[0]), rel=3e-4)
    with pytest.raises(ValueError, match="half its width"):
        FlaredRacetrack(r_in, Ls, pitch, turns, al, 1e-3).sheet(h, (12, 40), 4)
    with pytest.raises(ValueError, match="r_flare > 0"):
        FlaredRacetrack(r_in, Ls, pitch, turns, al, Rf, ramp=-1.0)


def test_a_winding_on_a_flared_racetrack_has_its_contacts_its_terminals_and_its_cross_section():
    """With a turn-to-turn contact and terminals over the inner and outer turn, on a ramp of the current: the model
    runs, its energy balance closes to round-off (2e-16 measured, 1e-10 asked) and the terminal voltage is that of the
    flat racetrack of the same developed length to +6e-4 (the two differ in their inductance only; 5e-3 asked). The
    cross-section is the flat one's with the turns' lengths 2 developed + 2 pi rho."""
    args = dict(height=W, contact=1e-8, n_along=(8, 12), n_across=2, terminals=[dict(name="in", end="outer", rho=1e-8), dict(name="out", end="inner", rho=1e-8, ground=True)])
    path = FlaredRacetrack(0.02, 0.06, 0.3e-3, 3, 0.3, 0.08, ramp=0.005)
    v = []
    for p in (path, Racetrack(0.02, path.developed, 0.3e-3, 3)):
        m = Winding(p, Ohmic(RS), **args).model()
        r = m.run(None, 2e-3, record=[2e-3], dt_max=2e-4, electrode_currents=lambda t: np.array([10.0 * min(t / 1e-3, 1.0)]), scheme="euler")[-1]
        assert len(m.contacts) == 1 and m.contacts[0]["area"] > 0.0 and abs(balance(r)) < 1e-10
        v.append(r["electrode_potential"]["in"])
    assert v[0] == pytest.approx(v[1], rel=5e-3) and v[0] > 0.0
    w = Winding(path, Ohmic(RS), **args)
    cs = w.cross_section()
    np.testing.assert_allclose(cs.turn_lengths()[:3], 2.0 * path.developed + 2.0 * np.pi * (0.02 + 0.3e-3 * np.arange(1, 4)), rtol=1e-14)
    assert (cs.metric, cs.symmetry) == ("cartesian", (-1, 0)) and w.info()["paths"][0]["type"] == "FlaredRacetrack"


def test_a_canted_layer_makes_the_field_of_its_sheet_currents():
    """One layer, 30 mm radius, 4 mm pitch, tilted by 30 degrees, a filament along the middle line of its sheet (48
    elements per turn). On the axis in the middle of a long layer the field is the continuous sheet's: across,
    (0, -mu0 I / (2 pitch tan(tilt)), 0), and along, mu0 I / pitch. The ends take from it as (radius / length)^2:
    +7.4e-3 and -8.2e-3 at 120 turns, +1.9e-3 and -2.0e-3 at 240 (asked: 3e-3 there), so that the two lengths
    extrapolate to the closed forms to +7e-6 and +1.1e-4 (asked: 3e-4). B_x is zero by symmetry (1e-20 T).
    Order 2: the same sheet current as cos(2 theta) gives the gradient mu0 I / (2 pitch tan(tilt) radius), B_y = -g x
    and B_x = -g y; at 10 mm in 240 turns to -3.1e-3 and -2.9e-3 (asked: 6e-3).
    A pair of layers with opposite tilt and sense: the transverse fields add (to the sum of the two closed forms as
    one layer does, +2.2e-3; 4e-3 asked) and the solenoid fields cancel (to 7.3e-4 of one layer's; 2e-3 asked)."""
    R, w, tilt, na = 0.03, 0.004, np.radians(30.0), 48
    dipole, solenoid = MU0 / (2.0 * w * np.tan(tilt)), MU0 / w

    def on_axis(turns, order=1, at=((0.0, 0.0),), **kw):
        mesh, _ = CantedCosTheta(kw.pop("radius", R), w, turns, kw.pop("tilt", tilt), order=order, **kw).sheet(4e-3, na, 1)
        return filament(np.array([[x, y, 0.5 * w * turns] for x, y in at]), middle(mesh, 1, turns * na))

    B1, B2 = on_axis(120)[0], on_axis(240)[0]
    assert abs(B2[0]) < 1e-15 and B2[1] == pytest.approx(-dipole, rel=3e-3) and B2[2] == pytest.approx(solenoid, rel=3e-3)
    extrapolated = (4.0 * B2 - B1) / 3.0
    assert extrapolated[1] == pytest.approx(-dipole, rel=3e-4) and extrapolated[2] == pytest.approx(solenoid, rel=3e-4)
    Bq = on_axis(240, order=2, at=((0.01, 0.0), (0.0, 0.01)))
    g = dipole / R
    assert Bq[0, 1] == pytest.approx(-g * 0.01, rel=6e-3) and Bq[1, 0] == pytest.approx(-g * 0.01, rel=6e-3) and abs(Bq[0, 0]) < 1e-3 * g * 0.01
    pair = B2 + on_axis(240, radius=R + 5e-3, tilt=-tilt, ccw=False)[0]
    assert pair[1] == pytest.approx(-2.0 * dipole, rel=4e-3) and abs(pair[2]) < 2e-3 * solenoid


def test_the_canted_path_its_length_its_bending_and_how_the_tape_lies():
    """The length of a turn against the integral of the closed-form speed (scipy's quadrature): -7.1e-4 with 48
    elements per turn and -1.8e-4 with 96, the polygon's second order (asked: 1e-3 and 2.5e-4). The curvature from
    ``bending`` (2000 elements per turn) against |r' x r''| / |r'|^3 of the closed form: 8.6e-6 (asked: 5e-5). On
    edge the tape's width is along the radius exactly, and its bending in its own plane is the closed form
    -radius / (radius^2 + (dz / dphi)^2), to 4.9e-6 of 1 / radius (asked: 2e-5). Flat, the normal of the sheet is
    radial and inwards (the facets' normals: -0.9973 or closer to -1 at 48 elements per turn and two across; -0.995 asked)."""
    from scipy.integrate import quad

    R, w, tilt = 0.03, 0.004, np.radians(30.0)
    cct = CantedCosTheta(R, w, 3, tilt)
    assert cct.amplitude == pytest.approx(R / np.tan(tilt)) and not cct.wraps and cct.pitch == w
    per_turn = quad(lambda p: float(np.linalg.norm(cct.centre_line(np.array([p]))[1])), 0.0, 2.0 * np.pi, epsabs=0.0, epsrel=1e-12)[0]
    for na, tol in ((48, 1e-3), (96, 2.5e-4)):
        mesh, info = cct.sheet(4e-3, na, 2)
        assert 0.0 < 1.0 - info["length"] / (3 * per_turn) < tol and info["elements_along"] == 3 * na
    z = middle(mesh, 2, 3 * 96)[:, 2]
    assert z[-1] - z[0] == pytest.approx(3 * w, rel=1e-12) and np.ptp(np.hypot(*mesh.p[:, :2].T)) == pytest.approx(4e-3, rel=1e-12)  # three pitches on; the width along the radius
    bd = cct.bending(2000)
    phi = 2.0 * np.pi * (np.arange(3 * 2000) + 0.5) / 2000
    _, d = cct.centre_line(phi)
    dd = np.column_stack([-R * np.cos(phi), -R * np.sin(phi), -cct.amplitude * np.sin(phi)])
    np.testing.assert_allclose(np.hypot(bd["easy"], bd["hard"]), np.linalg.norm(np.cross(d, dd), axis=1) / np.linalg.norm(d, axis=1) ** 3, rtol=5e-5)
    np.testing.assert_allclose(bd["hard"], -R / (R**2 + d[:, 2] ** 2), atol=2e-5 / R)
    flat, _ = CantedCosTheta(R, w, 3, tilt, lay="flat").sheet(4e-3, 48, 2)
    er = flat.cent * [1.0, 1.0, 0.0]
    assert np.all(np.sum(flat.n * er, axis=1) / np.linalg.norm(er, axis=1) < -0.995)
    for bad in (dict(tilt=0.0), dict(tilt=2.0), dict(order=0), dict(lay="up"), dict(terminal=2.0)):
        with pytest.raises(ValueError, match="CantedCosTheta"):
            CantedCosTheta(R, w, 3, **dict(dict(tilt=tilt), **bad))


def test_windings_on_canted_layers_run_and_join_in_a_magnet():
    """Three turns on edge with a terminal over a quarter turn at each end, ohmic: the terminal voltage is the line
    model's with the lengths of the path's own polygon, to -6.3e-3 with 24 elements per turn (-2.1e-3 with 48, -1.1e-3
    with 96; asked: 1.2e-2): the elements, and the current crowding to the inside of a tape bent in its own plane.
    The energy balance closes to 1.4e-8 (1e-6 asked). A turn-to-turn contact is refused. Two layers of opposite tilt
    and sense are a magnet in series: one model, each layer's first terminal on the supply."""
    ends = [dict(name="in", end="inner", rho=RHO), dict(name="out", end="outer", rho=RHO, ground=True)]
    path = CantedCosTheta(0.03, 6e-3, 3, np.radians(40.0), terminal=0.25)
    w = Winding(path, Ohmic(RS), height=W, n_along=24, n_across=2, terminals=ends)
    assert len(w.electrodes()[0]["sheet_triangles"]) == len(w.electrodes()[1]["sheet_triangles"]) == 6 * 2 * 2
    r = fed(w)
    Ln = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path._line(24)[1], axis=0), axis=1))])
    assert r["electrode_potential"]["in"] == pytest.approx(I0 * line_model(Ln[-1], Ln[6], Ln[-1] - Ln[-7]), rel=1.2e-2) and abs(balance(r)) < 1e-6
    with pytest.raises(ValueError, match="do not lie against each other"):
        Winding(path, Ohmic(RS), height=W, contact=1e-8, n_along=24, n_across=2)
    layer = lambda R, tilt, ccw: Winding(CantedCosTheta(R, 6e-3, 3, tilt, ccw=ccw, terminal=0.25), Ohmic(RS), height=W, n_along=24, n_across=2, terminals=ends)
    mag = Magnet(dict(inner=layer(0.03, 0.7, True), outer=layer(0.036, -0.7, False)))
    m = mag.model()
    assert m.circuit_names == ["inner: in", "outer: in"] and m.contacts == [] and mag.info()["coils"]["outer"]["paths"][0]["ccw"] is False
    np.testing.assert_array_equal(mag.currents(lambda t: 5.0)(0.0), [5.0, 5.0])
