"""An applied field from data on a closed boundary (``em3d.boundary.BoundaryField3D``,
``em2d.boundary.BoundaryField2D``; 0.122.52): the current sheet on the boundary whose field has the prescribed normal
flux density, as a source of the 3D model, of the 2D model and of the strand model.

References: the field that was prescribed, inside the boundary; a uniform field through a boundary against the
models' own uniform field; a loop through a boundary against the loop itself as the source.

``em2d.boundary.BoundaryFieldAxi`` is the axisymmetric form (ring currents on a curve of the (z, r) half plane): the
last four tests. Its references are loops as polygons of straight segments in 3D (``kernels.segments``), which share
nothing with the ring kernels the class is built on, and the model's own uniform axial field."""

import warnings

import numpy as np
import pytest

from rebco_ai.coils import CrossSection, Magnet, Turn
from rebco_ai.coils.coil import LineSources
from rebco_ai.coils.cross_section import line_field
from rebco_ai.conductors.rutherford import copper_wire
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import BoundaryField2D, BoundaryFieldAxi, Model2D, Sheet, circle_curve, half_circle_curve
from rebco_ai.em2d.iron import (
    BHCurve,
    Iron,
    IronAxisymmetric,
    IronMesh,
    axi_torus_mesh,
    disc_mesh,
    sector_mesh,
)
from rebco_ai.em2d.strands import MU0, StrandDynamics, StrandOperators
from rebco_ai.em3d import BoundaryField3D, Model3D, box_surface, rect_mesh, sphere_surface
from rebco_ai.em3d.iron import Iron3D
from rebco_ai.em3d.volume import box_tets
from rebco_ai.kernels import ring
from rebco_ai.kernels.segments import circular_loop
from rebco_ai.materials.critical_current import KcKim

LAW = lambda: PowerLaw(KcKim(2.5e4, 0.02), n=25.0)
LINES = [(0.09, 0.02, 1000.0), (-0.07, 0.05, -1000.0), (0.0, -0.12, 400.0)]


def lines_B(x, y):
    bx = by = 0.0
    for xs, ys, cur in LINES:
        r2 = (x - xs) ** 2 + (y - ys) ** 2
        bx, by = bx - MU0 * cur / (2 * np.pi) * (y - ys) / r2, by + MU0 * cur / (2 * np.pi) * (x - xs) / r2
    return bx, by


lines_A = lambda x, y: sum(-MU0 * cur / (4 * np.pi) * np.log((x - xs) ** 2 + (y - ys) ** 2) for xs, ys, cur in LINES)


@pytest.mark.parametrize("n, tol", [(200, (1e-3, 6e-3, 6e-2)), (800, (5e-4, 5e-4, 4e-3))])
def test_a_loop_outside_a_sphere_is_its_field_inside(n, tol):
    """A loop of 80 mm radius outside a sphere of 50 mm: the sheet's flux density and the curl of its vector
    potential against the loop's, at 0.3, 0.7 and 0.9 of the radius. 200 nodes (edges up to 18 mm): 4.5e-4, 3.0e-3,
    3.3e-2 of the largest field; 800 nodes (9 mm): 2.1e-4, 2.1e-4, 1.8e-3. The field is good from about two edges
    inside the surface. The curl of A agrees with B to the digits given: one set of sources."""
    coil = circular_loop(0.08, center=(0.03, 0.0, 0.09), n=400)
    bf = BoundaryField3D(*sphere_surface((0.0, 0.0, 0.0), 0.05, n), coil.B)
    assert abs(bf.net_flux) < 1e-8 and bf.info()["nodes"] == n
    u = np.random.default_rng(0).normal(size=(100, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    for f, tl in zip((0.3, 0.7, 0.9), tol, strict=True):
        X, e = f * 0.05 * u, 1e-5
        ref = coil.B(X)
        curl = np.zeros_like(X)
        for a in range(3):
            d = np.zeros(3)
            d[a] = e
            dA = (bf.A(X + d) - bf.A(X - d)) / (2 * e)
            b, c = (a + 1) % 3, (a + 2) % 3
            curl[:, c] += dA[:, b]
            curl[:, b] -= dA[:, c]
        assert np.abs(bf.B(X) - ref).max() < tl * np.abs(ref).max() and np.abs(curl - ref).max() < tl * np.abs(ref).max()


def test_a_field_through_a_boundary_drives_the_3d_model_as_the_field_itself():
    """A strip with a Kim law (so that the source's B is in Kc too). In a uniform field through a sphere of 800
    nodes it runs as in the model's own uniform field: loss +1.8e-4, state 9e-5 (200 nodes: 3.2e-4, 1.6e-4). In a
    loop's field through a sphere as with the loop as the source: loss +2.2e-4; through a box of 7 mm edges 1 mm
    from the strip's ends: +2.3e-3."""
    mesh = lambda: rect_mesh(np.linspace(-2e-3, 2e-3, 9), np.linspace(-4e-3, 4e-3, 13))
    Bdir, amp = np.array([0.1, -0.2, 1.0]), lambda t: 0.03 * t
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = Model3D(mesh(), LAW()).run(lambda t: amp(t) * Bdir, 1.0, dt_max=0.1, record=[1.0])[-1]
        bf = BoundaryField3D(*sphere_surface((0.0, 0.0, 0.0), 0.012, 800), lambda X: np.tile(Bdir, (len(X), 1)))
        b = Model3D(mesh(), LAW(), sources=[bf]).run(None, 1.0, dt_max=0.1, record=[1.0], source_currents=lambda t: np.array([amp(t)]))[-1]
        assert a["Qtr"] > 0.0 and b["Qtr"] == pytest.approx(a["Qtr"], rel=5e-4) and np.abs(b["x"] - a["x"]).max() < 3e-4 * np.abs(a["x"]).max()
        loop = circular_loop(0.02, center=(0.0, 0.0, 0.012), n=180)
        run = lambda src: Model3D(mesh(), LAW(), sources=[src]).run(None, 1.0, dt_max=0.1, record=[1.0], source_currents=lambda t: np.array([400.0 * t]))[-1]["Qtr"]
        ref = run(loop)
        assert run(BoundaryField3D(*sphere_surface((0.0, 0.0, 0.0), 0.008, 800), loop.B)) == pytest.approx(ref, rel=1e-3)
        assert run(BoundaryField3D(*box_surface((-4e-3, -6e-3, -3e-3), (4e-3, 6e-3, 3e-3), (8, 12, 6)), loop.B)) == pytest.approx(ref, rel=6e-3)


def test_what_a_boundary_in_3d_refuses():
    p, t = sphere_surface((0.0, 0.0, 0.0), 0.01, 100)
    uniform = lambda X: np.tile([0.0, 0.0, 1.0], (len(X), 1))
    with pytest.raises(ValueError, match="not closed"):
        BoundaryField3D(p, t[:-1], uniform)
    with pytest.raises(ValueError, match="point inwards"):
        BoundaryField3D(p, t[:, [0, 2, 1]], uniform)
    with pytest.raises(ValueError, match="without sources inside"):
        BoundaryField3D(p, t, lambda X: X)  # the field of a charge: all of its flux leaves
    bf = BoundaryField3D(p, t, np.tile([0.0, 0.0, 1.0], (len(t), 1)))  # values at the centroids
    np.testing.assert_allclose(bf.B(np.zeros((1, 3))), [[0.0, 0.0, 1.0]], atol=5e-3)
    for f in (bf.A, bf.B):
        with pytest.raises(ValueError, match="outside its surface"):
            f(np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]]))
    pb, tb = box_surface((0.0, 0.0, 0.0), (2.0, 1.0, 1.0), (4, 2, 2))
    assert len(pb) == 5 * 3 * 3 - 3 and len(tb) == 2 * 2 * (8 + 8 + 4)  # the nodes of the faces, counted once


@pytest.mark.parametrize("given", ["B", "A"])
def test_line_currents_outside_a_circle_are_their_field_inside(given):
    """Three line currents outside a circle of 50 mm, from their B (its normal component summed to A_z along the
    curve) or from their A_z: second order in the segment. B at 0.9 R within 9.8e-4 of the largest field with 64
    segments, 1.9e-4 with 128, 4.4e-5 with 256; A within 3.2e-4, 7.5e-5, 1.7e-5 of its range. With A given the
    potential is the prescribed one, constant included; with B it is fixed up to a constant."""
    rng = np.random.default_rng(0)
    err = []
    for n in (64, 128):
        bf = BoundaryField2D(circle_curve((0.0, 0.0), 0.05, n), **({"B": lines_B} if given == "B" else {"A": lines_A}))
        ph = rng.uniform(0, 2 * np.pi, 100)
        x, y = 0.045 * np.cos(ph), 0.045 * np.sin(ph)
        A, ref = bf(0.0, x, y), lines_A(x, y)
        bx, by = bf.B(0.0, x, y)
        ex, ey = lines_B(x, y)
        shift = 0.0 if given == "A" else (A - ref).mean()
        err.append((np.abs(A - shift - ref).max() / np.ptp(ref), max(np.abs(bx - ex).max(), np.abs(by - ey).max()) / np.hypot(ex, ey).max()))
    assert err[0][0] < 5e-4 and err[0][1] < 1.5e-3 and err[1][0] < 1.2e-4 and err[1][1] < 3e-4
    assert bf.info()["given"] == given and abs(bf.net_flux) < 1e-12
    with pytest.raises(ValueError, match="outside its curve"):
        bf(0.0, np.array([0.0, 0.06]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="one of the two"):
        BoundaryField2D(circle_curve((0.0, 0.0), 0.05, 16))
    with pytest.raises(ValueError, match="without sources inside"):
        BoundaryField2D(circle_curve((0.0, 0.0), 0.05, 16), B=lambda x, y: (x, y))


def test_a_field_through_a_curve_drives_the_2d_model_and_a_strand_as_the_field_itself():
    """A strip with a Kim law in a uniform field through a circle of 64 segments runs as in the model's ``Bext``:
    loss -3.0e-4, state 1.7e-4 (32 segments: -1.2e-3; 128: -7e-5), with the boundary's flux density in Kc(B). A
    clockwise curve is the same field. One free strand in a ramp through a circle of 64 segments has the
    magnetisation -(2 tau / mu0) dB/dt to 4e-4 (16 segments: 6e-3), and none along the other axis."""
    strip = lambda **kw: Model2D([Sheet((-2e-3, 0.0), (2e-3, 0.0), LAW(), group=0, ne=40)], [dict(circuit=0, weight=1.0)], **kw)
    Bx, By = 0.01, 0.04
    kw = dict(record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0))
    zero = lambda t: np.array([0.0])
    ref = strip()
    ref.Bext = lambda t: (Bx * t, By * t)
    a = ref.run(zero, 1.0, **kw)[-1]
    uniform = lambda x, y: (np.full_like(x, Bx), np.full_like(x, By))
    curve = circle_curve((0.0, 0.0), 4e-3, 64)
    b = strip(aext=BoundaryField2D(curve, B=uniform, scale=lambda t: t)).run(zero, 1.0, **kw)[-1]
    c = strip(aext=BoundaryField2D(curve[::-1], B=uniform, scale=lambda t: t)).run(zero, 1.0, **kw)[-1]
    assert a["Qtr"] > 0.0 and b["Qtr"] == pytest.approx(a["Qtr"], rel=1e-3) and np.abs(b["x"] - a["x"]).max() < 5e-4 * np.abs(a["x"]).max()
    assert c["Qtr"] == pytest.approx(b["Qtr"], rel=1e-9)
    r, tau, rate = 4e-4, 0.02, 0.5
    bf = BoundaryField2D(circle_curve((0.0, 0.0), 5e-3, 64), B=lambda x, y: (0.0 * x, rate + 0.0 * x), scale=lambda t: min(t, 1.0))
    out = StrandDynamics(StrandOperators([[0.0, 0.0]], r), bf, tau=tau).run(np.linspace(0.0, 1.0, 201))
    m = out[-1]["m_if"][0]
    assert m[1] / (np.pi * r * r) == pytest.approx(-2 * tau / MU0 * rate, rel=1.5e-3) and abs(m[0]) < 1e-12 * abs(m[1])


STEEL = BHCurve(np.array([0.0, 0.6, 1.2, 1.5, 1.7, 1.9, 2.05, 2.2]), np.array([0.0, 100, 300, 1000, 3000, 1e4, 3e4, 1e5]), source="made up for the test: a saturating curve")


def _wires(x, current):
    wire = copper_wire("wire", 2e-3, 1e-3)
    return CrossSection.symmetric([Turn(wire.cable, x + 1.5e-3 * k, -1e-3, np.pi / 2, 1, 1.0) for k in range(2)], {1: current}, {1: (1, 1)}, {1: wire}, (-1, 0))


@pytest.mark.parametrize("bh, current, tol", [(BHCurve.linear(800.0), 1000.0, 2e-5), (STEEL, 2e5, 5e-6)])
def test_the_yoke_of_the_strand_model_answers_an_applied_field(bh, current, tol):
    """Two strands at 30 mm in a yoke, no current of their own, in the field of four line currents at 50 mm that is
    ramped and held (DECISIONS D79). After the hold the field at the strands is the lines' plus the yoke's answer to
    them, which the static magnet of those wires in the same yoke gives independently (wires as 2 mm sheets against
    lines): 5.8e-6 of the field with a linear yoke, where the yoke's share is 21 %, and 8.5e-7 with a saturating one
    at 6 T (15 %). During the ramp the strands' interfilament moment is -(2 tau / mu0) area dB/dt of that total field,
    to 3e-6. Until 0.122.53 the yoke did not see the applied field (the strands had the lines' field alone). A source
    given as a plain function is refused with a yoke: it has no values at the iron."""
    mesh = sector_mesh(0.08, 0.12, np.pi, nr=4, nt=24, theta0=-0.5 * np.pi, cut=False, hold="ab")
    outer = Magnet(_wires(0.05, current), mesh, bh)
    xo = outer.dynamics(lambda t: 0.0).ops.xy
    pts, cur = np.concatenate([xo, xo * [-1.0, 1.0]]), np.array([current, current, -current, -current])
    src = LineSources(pts, cur, np.zeros(4, int), lambda t: np.array([min(t, 1.0)]))
    inner = Magnet(_wires(0.03, 1000.0), mesh, bh)
    sd = inner.dynamics(lambda t: 0.0, source=src, tau=0.02)
    out = sd.run(np.linspace(0.0, 1.5, 31))
    xy = sd.ops.xy
    bx, by = outer.reaction(xy)
    lf = line_field(xy, pts, cur)
    ref = np.column_stack([lf[0] + bx, lf[1] + by])
    assert np.hypot(bx, by).max() > 0.1 * np.abs(ref).max()  # the yoke's answer is a real share of the field
    assert np.abs(out[-1]["B"] - ref).max() < tol * np.abs(ref).max()
    if current == 1000.0:  # the linear yoke: the field rises linearly in the ramp
        np.testing.assert_allclose(out[10]["m_if"][:, 1], -2 * 0.02 / MU0 * ref[:, 1] * sd.area, rtol=1e-5)
    with pytest.raises(ValueError, match="values at the strands only"):
        inner.dynamics(lambda t: 0.0, source=lambda t: (np.zeros((len(xy), 2)), np.zeros(len(xy))), tau=0.02)


def test_a_boundary_round_iron_is_the_fields_sources_with_that_iron():
    """The boundary's field is the field WITHOUT the model's iron, which answers it as it answers any source.
    2D: a strip beside a saturating iron disc (which raises the strip's loss by 25 %) in the field of two line
    currents, given directly and through a circle of 128 segments round strip and disc: loss -7.7e-5, state 4.1e-5
    (64 segments: -3.1e-4; 256: -1.9e-5). 3D: a strip under an iron block (+20 % loss) in a loop's field, directly
    and through a sphere of 800 nodes: loss +1.5e-4, state 1.2e-4."""
    pts, cur = np.array([[0.06, 0.01], [-0.05, -0.02]]), np.array([4000.0, -4000.0])
    lines, unit = LineSources(pts, cur, np.zeros(2, int), lambda t: np.array([t])), LineSources(pts, cur, np.zeros(2, int), lambda t: np.array([1.0]))
    strip = lambda **kw: Model2D([Sheet((-2e-3, 0.0), (2e-3, 0.0), LAW(), group=0, ne=40)], [dict(circuit=0, weight=1.0)], **kw)

    def disc():
        dm = disc_mesh(3e-3, nr=3, nt=12)
        return Iron(IronMesh(dm.p + [0.0, 5e-3], dm.tri, dm.iface, dm.dir_nodes), STEEL)

    kw = dict(record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0))
    zero = lambda t: np.array([0.0])
    a, air = strip(aext=lines, iron=disc()).run(zero, 1.0, **kw)[-1], strip(aext=lines).run(zero, 1.0, **kw)[-1]
    bf = BoundaryField2D(circle_curve((0.0, 2e-3), 0.02, 128), B=lambda x, y: unit.B(0.0, x, y), scale=lambda t: t)
    b = strip(aext=bf, iron=disc()).run(zero, 1.0, **kw)[-1]
    assert a["Qtr"] > 1.2 * air["Qtr"] and b["Qtr"] == pytest.approx(a["Qtr"], rel=3e-4) and np.abs(b["x"] - a["x"]).max() < 2e-4 * np.abs(a["x"]).max()
    mesh = lambda: rect_mesh(np.linspace(-2e-3, 2e-3, 9), np.linspace(-4e-3, 4e-3, 13))
    fe = lambda: Iron3D(*box_tets(np.linspace(-3e-3, 3e-3, 4), np.linspace(-4e-3, 4e-3, 5), np.linspace(1e-3, 4e-3, 3)), STEEL)
    loop = circular_loop(0.03, center=(0.0, 0.0, 0.0), n=180)
    run = lambda src, iron: Model3D(mesh(), LAW(), sources=[src], iron=iron).run(None, 1.0, dt_max=0.1, record=[1.0], source_currents=lambda t: np.array([3000.0 * t]))[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref, free = run(loop, fe()), run(loop, None)
        got = run(BoundaryField3D(*sphere_surface((0.0, 0.0, 1e-3), 0.012, 800), loop.B), fe())
    assert ref["Qtr"] > 1.15 * free["Qtr"] and got["Qtr"] == pytest.approx(ref["Qtr"], rel=6e-4) and np.abs(got["x"] - ref["x"]).max() < 5e-4 * np.abs(ref["x"]).max()


# ---------------------------------------------------------------------------------------------- axisymmetric
RINGS = [(0.08, 0.03, 1000.0), (0.12, -0.05, -700.0), (0.02, 0.09, 300.0)]  # radius, z, current: all outside 50 mm about the origin
POLYGONS = [circular_loop(a, center=(0.0, 0.0, za), n=3000, turns=cur) for a, za, cur in RINGS]
rings_A = lambda z, r: sum(MU0 * cur * ring.m_ring(a, r, z - za) / (2 * np.pi * r) for a, za, cur in RINGS)


def rings_B(z, r):
    b = [ring.ring_b(a, za, r, z) for a, za, _ in RINGS]
    return sum(MU0 * cur * bz for (_, _, cur), (bz, _) in zip(RINGS, b, strict=True)), sum(MU0 * cur * br for (_, _, cur), (_, br) in zip(RINGS, b, strict=True))


def polygons(z, r):
    """(A_theta, Bz, Br) at (z, r) of the loops as polygons of 3000 straight segments in 3D (within 2e-13 of the elliptic integrals at r = 20 mm)."""
    X = np.column_stack([r, 0.0 * r, z])
    A, B = sum(c.A(X) for c in POLYGONS), sum(c.B(X) for c in POLYGONS)
    return A[:, 1], B[:, 2], B[:, 0]


@pytest.mark.parametrize("given", ["B", "A"])
def test_loops_outside_a_half_circle_are_their_field_inside(given):
    """Three coaxial loops outside a sphere of 50 mm, whose section is a half circle from the axis to the axis, from
    their (Bz, Br) (the normal component summed to psi from the axis) or from their A_theta: second order in the
    segment, and the same numbers either way. Against the loops as polygons in 3D, at 0.3, 0.7 and 0.9 of the radius,
    B over the largest field: 7.1e-4, 9.2e-4, 1.3e-3 with 32 segments; 1.8e-4, 2.1e-4, 2.8e-4 with 64; 4.4e-5,
    5.2e-5, 6.4e-5 with 128. A_theta over its largest value: 6.8e-4, 8.4e-4, 9.8e-4; 1.7e-4, 2.0e-4, 2.3e-4; 4.2e-5,
    4.9e-5, 5.4e-5. The bounds are 1.5 times those; the ratio between two refinements is 4.0 to 4.6 (bound: 3.5 to 5).
    There is no free constant: psi = 0 on the axis."""
    th = np.random.default_rng(0).uniform(0.0, np.pi, 100)
    bound = {32: ((1.1e-3, 1.4e-3, 2.0e-3), (1.1e-3, 1.3e-3, 1.5e-3)), 64: ((2.7e-4, 3.2e-4, 4.2e-4), (2.6e-4, 3.0e-4, 3.5e-4)), 128: ((6.6e-5, 7.8e-5, 9.6e-5), (6.3e-5, 7.4e-5, 8.1e-5))}
    err = {}
    for n in bound:
        bf = BoundaryFieldAxi(half_circle_curve(0.0, 0.05, n), **({"B": rings_B} if given == "B" else {"A": rings_A}))
        for k, f in enumerate((0.3, 0.7, 0.9)):
            z, r = f * 0.05 * np.cos(th), f * 0.05 * np.sin(th)
            A, ez, er = polygons(z, r)
            bz, br = bf.B(0.0, z, r)
            err[n, k] = max(np.abs(bz - ez).max(), np.abs(br - er).max()) / np.hypot(ez, er).max(), np.abs(bf(0.0, z, r) - A).max() / np.abs(A).max()
            assert err[n, k][0] < bound[n][0][k] and err[n, k][1] < bound[n][1][k]
        np.testing.assert_allclose(bf.psi(0.0, z, r), r * bf(0.0, z, r), rtol=1e-13)
    for k in range(2):  # at 0.9 of the radius 32 segments are not yet two segments from the curve
        for q in range(2):
            assert 3.5 < err[32, k][q] / err[64, k][q] < 5.0 and 3.5 < err[64, k][q] / err[128, k][q] < 5.0
    info = bf.info()
    assert info["given"] == given and info["metric"] == bf.metric == "axi" and info["closed_by"] == "the axis" and info["segments"] == 128 and abs(bf.net_flux) < 1e-12


def test_the_boundary_field_next_to_the_axis_and_on_it():
    """The axis is not a boundary of the region: 64 segments on the half circle of 50 mm. On the axis Bz against the
    loops' closed form a^2 / 2 (a^2 + dz^2)^(3/2) within 1.6e-4 of the largest (bound 2.5e-4), Br = 0 exactly and
    A_theta = 0. At r = 1e-9, 1e-6, 1e-4 and 1e-3 m, against the polygons: Bz 1.6e-4, A_theta 1.6e-4 of its own
    largest value (it falls as r: the error is relative, down to r = 1 nm), Br within 3e-6 of the largest Bz."""
    bf = BoundaryFieldAxi(half_circle_curve(0.0, 0.05, 64), B=rings_B)
    z = np.linspace(-0.04, 0.04, 9)
    on = sum(MU0 * cur * a * a / (2.0 * (a * a + (z - za) ** 2) ** 1.5) for a, za, cur in RINGS)
    bz, br = bf.B(0.0, z, 0.0 * z)
    assert np.abs(bz - on).max() < 2.5e-4 * np.abs(on).max() and not np.any(br) and not np.any(bf(0.0, z, 0.0 * z))
    for r in (1e-9, 1e-6, 1e-4, 1e-3):
        A, ez, er = polygons(z, np.full(9, r))
        bz, br = bf.B(0.0, z, np.full(9, r))
        assert np.abs(bz - ez).max() < 2.5e-4 * np.abs(ez).max() and np.abs(br - er).max() < 5e-6 * np.abs(ez).max()
        assert np.abs(bf(0.0, z, np.full(9, r)) - A).max() < 2.5e-4 * np.abs(A).max()


def test_a_field_through_a_curve_drives_the_axisymmetric_model_as_the_field_itself():
    """A band with a Kim law at 30 mm in a uniform axial field through a half circle of 64 segments from the axis
    runs as in the model's ``Bext``: loss -1.3e-4, state 3.8e-5 (32 segments: -5.2e-4; 128: -3.3e-5), the boundary's
    flux density in Kc(B) and in ``field_at`` (-1.5e-4 at 10 mm and on the axis). The other sense of the curve is the
    same field. A rectangle listed as a closed polygon with one side on the axis, 80 segments off it: +6.6e-5. The
    section of a torus round the band (64 segments, not reaching the axis) with A_theta = B r / 2: -2.4e-4 (32: -9.5e-4; 128: -6.2e-5).
    With a saturating iron ring outside the band (which nearly doubles the loss) and the curve round both: -9.2e-5,
    state 8.3e-5: the iron answers the boundary's field. Bounds: twice the measured values."""
    band = lambda **kw: Model2D([Sheet((-2e-3, 0.03), (2e-3, 0.0302), LAW(), group=0, ne=40)], [dict(circuit=0, weight=0.0)], metric="axi", **kw)
    kw = dict(record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0))
    zero = lambda t: np.array([0.0])

    def own(B0, **mk):
        m = band(**mk)
        m.Bext = lambda t: (B0 * t, 0.0)
        return m.run(zero, 1.0, **kw)[-1]

    uniform = lambda B0: lambda z, r: (np.full_like(z, B0), np.zeros_like(z))
    a = own(0.05)
    half = half_circle_curve(0.0, 0.04, 64)
    m = band(aext=BoundaryFieldAxi(half, B=uniform(0.05), scale=lambda t: t))
    b = m.run(zero, 1.0, **kw)[-1]
    assert a["Qtr"] > 0.0 and b["Qtr"] == pytest.approx(a["Qtr"], rel=2.6e-4) and np.abs(b["x"] - a["x"]).max() < 8e-5 * np.abs(a["x"]).max()
    bz, br = m.field_at(0.0 * b["x"], np.array([0.0, 0.0]), np.array([0.01, 0.0]), t=1.0)
    np.testing.assert_allclose(bz, 0.05, rtol=3e-4)
    assert np.abs(br).max() < 1e-15
    c = band(aext=BoundaryFieldAxi(half[::-1], B=uniform(0.05), scale=lambda t: t)).run(zero, 1.0, **kw)[-1]
    assert c["Qtr"] == pytest.approx(b["Qtr"], rel=1e-9)
    z, r = np.linspace(-0.01, 0.01, 17), np.linspace(0.0, 0.04, 33)
    rect = np.concatenate([np.column_stack([z, 0 * z])[:-1], np.column_stack([0 * r + 0.01, r])[:-1], np.column_stack([z[::-1], 0 * z + 0.04])[:-1], np.column_stack([0 * r - 0.01, r[::-1]])[:-1]])
    bf = BoundaryFieldAxi(rect, B=uniform(0.05), scale=lambda t: t)
    assert len(bf.L) == 80 and bf.axis and band(aext=bf).run(zero, 1.0, **kw)[-1]["Qtr"] == pytest.approx(a["Qtr"], rel=1.4e-4)
    torus = BoundaryFieldAxi(circle_curve((0.0, 0.03), 6e-3, 64), A=lambda z, r: 0.5 * 0.05 * r, scale=lambda t: t)
    assert torus.info()["closed_by"].startswith("itself") and band(aext=torus).run(zero, 1.0, **kw)[-1]["Qtr"] == pytest.approx(a["Qtr"], rel=5e-4)
    fe = lambda: Iron(axi_torus_mesh(0.032, 0.036, -3e-3, 3e-3, nr=3, nz=5), STEEL, metric=IronAxisymmetric())
    air, a = own(0.4), own(0.4, iron=fe())
    b = band(iron=fe(), aext=BoundaryFieldAxi(half_circle_curve(0.0, 0.045, 64), B=uniform(0.4), scale=lambda t: t)).run(zero, 1.0, **kw)[-1]
    assert a["Qtr"] > 1.9 * air["Qtr"] and b["Qtr"] == pytest.approx(a["Qtr"], rel=1.9e-4) and np.abs(b["x"] - a["x"]).max() < 1.7e-4 * np.abs(a["x"]).max()


def test_what_a_boundary_in_the_half_plane_refuses():
    """B on a curve that does not reach the axis (the flux through its hole is not in it); a point outside the
    curve, in the hole of a torus section, or at r < 0; a field with sources inside (psi does not come back to zero
    at the other end of the curve), which a (Bz, Br) with the components exchanged also is; a corner at r < 0; a
    curve that reaches the axis twice."""
    uniform = lambda z, r: (np.ones_like(z), np.zeros_like(z))
    with pytest.raises(ValueError, match="does not reach the axis"):
        BoundaryFieldAxi(circle_curve((0.0, 0.03), 6e-3, 64), B=uniform)
    torus = BoundaryFieldAxi(circle_curve((0.0, 0.03), 6e-3, 64), A=lambda z, r: 0.5 * r)
    np.testing.assert_allclose(torus.B(0.0, np.array([0.0]), np.array([0.03]))[0], 1.0, rtol=1e-3)
    half = BoundaryFieldAxi(half_circle_curve(0.0, 0.04, 32), B=uniform)
    for f, zr in ((torus, (0.0, 0.01)), (torus, (0.0, 0.04)), (torus.B, (0.0, 0.01)), (half, (0.05, 0.0)), (half.B, (0.0, 0.041)), (half, (0.0, -0.01))):
        with pytest.raises(ValueError, match="outside its curve"):
            f(0.0, np.array([0.0, zr[0]]), np.array([0.02 if f in (half, half.B) else 0.03, zr[1]]))
    for B in (lambda z, r: (z, r), lambda z, r: (np.zeros_like(z), np.ones_like(z))):
        with pytest.raises(ValueError, match="without sources inside"):
            BoundaryFieldAxi(half_circle_curve(0.0, 0.04, 32), B=B)
    with pytest.raises(ValueError, match="r >= 0"):
        BoundaryFieldAxi(circle_curve((0.0, 0.0), 0.04, 32), B=uniform)
    with pytest.raises(ValueError, match="reaches the axis 2 times"):
        BoundaryFieldAxi(np.concatenate([half_circle_curve(0.0, 0.04, 16), half_circle_curve(0.1, 0.04, 16)]), B=uniform)
    with pytest.raises(ValueError, match="one of the two"):
        BoundaryFieldAxi(half_circle_curve(0.0, 0.04, 32))
    with pytest.raises(ValueError, match="at least 8"):
        BoundaryFieldAxi(half_circle_curve(0.0, 0.04, 6), B=uniform)


def test_a_field_object_of_the_other_metric_is_refused():
    """A field object carries its metric. A Cartesian boundary field or table in an axisymmetric model, or the reverse,
    was accepted until 0.122.54 and its A_z read as A_theta (or the reverse): refused now. A plain function has no
    metric and is taken as the model's."""
    from rebco_ai.kernels.tables import FieldTable2D

    sheet = [Sheet((-2e-3, 0.03), (2e-3, 0.0302), LAW(), group=0, ne=8)]
    cart = BoundaryField2D(circle_curve((0.0, 0.03), 0.01, 16), B=lambda x, y: (0.0 * x, 1.0 + 0.0 * x))
    u, v = np.linspace(-0.01, 0.01, 3), np.linspace(0.0, 0.05, 3)
    axi = FieldTable2D(u, v, A=np.zeros((3, 3)), metric="axi")
    with pytest.raises(ValueError, match="of the metric 'cart' and the model of 'axi'"):
        Model2D(sheet, [dict(circuit=0, weight=0.0)], metric="axi", aext=cart)
    with pytest.raises(ValueError, match="of the metric 'axi' and the model of 'cart'"):
        Model2D(sheet, [dict(circuit=0, weight=1.0)], aext=axi)
    assert Model2D(sheet, [dict(circuit=0, weight=0.0)], metric="axi", aext=lambda t, z, r: 0.0 * z).aext is not None


def test_the_constant_that_b_leaves_free_is_set_by_zero_at():
    """From B the potential is fixed up to a constant: zero at the curve's first corner, or at ``zero_at``. With the
    lines' potential shifted to vanish at the same point the two agree to 5.7e-5 of its range (128 segments; the
    potential's own error), where without ``zero_at`` they differ by the potential at the first corner, 89 % of the
    range here. A circuit that closes through odd images needs the zero on the symmetry line
    (``test_built_not_run_strand_source.py`` measures what it costs otherwise: an induced current 53 to 161 % off)."""
    curve = circle_curve((0.0, 0.0), 0.05, 128)
    at = (0.0, 0.01)
    free, pinned = BoundaryField2D(curve, B=lines_B), BoundaryField2D(curve, B=lines_B, zero_at=at)
    rng = np.random.default_rng(2)
    ph = rng.uniform(0, 2 * np.pi, 50)
    x, y = 0.03 * np.cos(ph), 0.03 * np.sin(ph)
    ref = lines_A(x, y) - lines_A(np.array([at[0]]), np.array([at[1]]))[0]
    span = np.ptp(lines_A(x, y))
    assert abs(float(pinned(0.0, np.array([at[0]]), np.array([at[1]]))[0])) < 1e-15 * span + 1e-18
    assert np.abs(pinned(0.0, x, y) - ref).max() < 2e-4 * span and np.abs(free(0.0, x, y) - ref).max() > 0.1 * span
    bx, by = pinned.B(0.0, x, y)
    fx, fy = free.B(0.0, x, y)
    np.testing.assert_array_equal(bx, fx)
    np.testing.assert_array_equal(by, fy)

