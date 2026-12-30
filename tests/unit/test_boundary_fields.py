"""An applied field from data on a closed boundary (``em3d.boundary.BoundaryField3D``,
``em2d.boundary.BoundaryField2D``; 0.122.52): the current sheet on the boundary whose field has the prescribed normal
flux density, as a source of the 3D model, of the 2D model and of the strand model.

References: the field that was prescribed, inside the boundary; a uniform field through a boundary against the
models' own uniform field; a loop through a boundary against the loop itself as the source."""

import warnings

import numpy as np
import pytest

from rebco_ai.coils import CrossSection, Magnet, Turn
from rebco_ai.coils.coil import LineSources
from rebco_ai.coils.cross_section import line_field
from rebco_ai.conductors.rutherford import copper_wire
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import BoundaryField2D, Model2D, Sheet, circle_curve
from rebco_ai.em2d.iron import BHCurve, Iron, IronMesh, disc_mesh, sector_mesh
from rebco_ai.em2d.strands import MU0, StrandDynamics, StrandOperators
from rebco_ai.em3d import BoundaryField3D, Model3D, box_surface, rect_mesh, sphere_surface
from rebco_ai.em3d.iron import Iron3D
from rebco_ai.em3d.volume import box_tets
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
