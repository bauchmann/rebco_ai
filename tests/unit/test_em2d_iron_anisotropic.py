"""Anisotropic iron in the 2D solver (``em2d.iron.Iron`` with ``materials.bh.AnisotropicBH`` and
``LaminatedBH``): closed forms, the isotropic limits, and a homogenised block against the plates it stands for."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.iron import MU0, Iron, IronMesh, axi_ball_mesh, disc_mesh
from rebco_ai.kernels import log2d
from rebco_ai.materials.bh import AnisotropicBH, BHCurve, LaminatedBH, parallel

HD = np.concatenate([[0.0], np.logspace(0.5, 7.2, 90)])
STEEL = BHCurve(MU0 * HD + 2.0 * (2 / np.pi) * np.arctan(np.pi * 2000 * MU0 * HD / 4.0), HD, source="made up for the test: smooth, saturating at 2 T")


class Stub:
    """the least a model must offer the iron: one tiny sheet element, far away and without current"""

    def __init__(self, x=0.5, y=0.5, length=1e-5):
        self.E = np.array([[x - length / 2, y, x + length / 2, y]])
        self.xc, self.yc, self.h = np.array([x]), np.array([y]), np.array([length])
        self.Ne, self.images, self.length = 1, log2d.NO_IMAGES, length
        self.metric = type("M", (), dict(axisym=False, name="cart"))()


def in_field(mesh, law, B0, **kw):
    """the iron in a uniform applied field B0 = (Bx, By): A_z = Bx y - By x at the collocation points"""
    fe = Iron(mesh, law, **kw)
    fe.attach(Stub())
    st = fe.solve(np.zeros(1), A_ext_coll=B0[0] * fe.xm[:, 1] - B0[1] * fe.xm[:, 0])
    assert st["converged"]
    return fe, st


def rect(x0, x1, y0, y1, nx, ny):
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nid = lambda i, j: i * (ny + 1) + j
    tri = [t for i in range(nx) for j in range(ny) for t in ([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1)], [nid(i, j), nid(i + 1, j + 1), nid(i, j + 1)])]
    iface = [e for i in range(nx) for e in ([nid(i, 0), nid(i + 1, 0)], [nid(i, ny), nid(i + 1, ny)])]
    iface += [e for j in range(ny) for e in ([nid(0, j), nid(0, j + 1)], [nid(nx, j), nid(nx, j + 1)])]
    return IronMesh(np.column_stack([X.ravel(), Y.ravel()]), np.array(tri), np.array(iface), [])


@pytest.mark.parametrize("angle", [0.0, 0.6])
def test_anisotropic_cylinder_in_a_transverse_field(angle):
    """A cylinder with mu_r = 200 along e and 3 across it, in a uniform field that is along neither: H inside
    is uniform with the components 2 H0_i / (mu_i + 1) on the principal axes. 7.0e-4 and 3.5e-4 off on 8 rings
    of 48 elements, 1.8e-4 and 0.9e-4 on 16 of 96 (second order), and the same to 1e-11 with the axis turned by
    0.6 rad: the answer turns with the axis. Linear: one Newton step."""
    e = np.array([np.cos(angle), np.sin(angle)])
    t = np.array([-e[1], e[0]])
    B0, err = np.array([0.7, 0.4]), []
    for nr, nt in ((8, 48), (16, 96)):
        fe, st = in_field(disc_mesh(0.05, nr=nr, nt=nt), AnisotropicBH(BHCurve.linear(200.0), BHCurve.linear(3.0), e), B0)
        assert st["its"] == 1
        hx, hy = fe.H_iron(st)
        H = np.array([np.average(hx, weights=fe.area), np.average(hy, weights=fe.area)])
        err.append([(H @ e) / (2 * (B0 @ e) / MU0 / 201.0) - 1.0, (H @ t) / (2 * (B0 @ t) / MU0 / 4.0) - 1.0])
        assert np.std(hx) < 1e-9 * abs(H[0]) + 1e-9 * abs(H[1])  # uniform
    err = np.abs(err)
    assert err[0].max() < 1e-3 and err[1].max() < 2.5e-4 and np.all(err[1] < 0.3 * err[0])
    if angle:
        ref, _ = in_field(disc_mesh(0.05, nr=8, nt=48), AnisotropicBH(BHCurve.linear(200.0), BHCurve.linear(3.0), (1.0, 0.0)), np.array([B0 @ e, B0 @ t]))
        assert err[0, 0] == pytest.approx(abs(np.average(ref.H_iron(_)[0], weights=ref.area) / (2 * (B0 @ e) / MU0 / 201.0) - 1.0), rel=1e-6)


def test_isotropic_limits():
    """Equal linear curves along and across are isotropic linear iron: the same potential to rounding (2e-15).
    And where the flux runs along the axis everywhere, the across curve does not matter: a saturating cylinder
    in a uniform field along e has a uniform field inside, so with the packed curve along e and mu_r = 3 across
    it is the isotropic packed cylinder (to 1e-6 of the potential: the discrete field has a transverse part of
    the order of the mesh error, on which the two laws differ)."""
    mesh = disc_mesh(0.05, nr=8, nt=48)
    B0 = np.array([0.0, 1.5])
    a = in_field(mesh, BHCurve.linear(50.0), B0)[1]["A"]
    b = in_field(mesh, AnisotropicBH(BHCurve.linear(50.0), BHCurve.linear(50.0), (0.3, 1.0)), B0)[1]["A"]
    assert np.abs(a - b).max() < 1e-12 * np.abs(a).max()
    pk = parallel(STEEL, 0.78)
    fi, si = in_field(mesh, pk, B0)
    fa, sa = in_field(mesh, AnisotropicBH(pk, BHCurve.linear(3.0), (0.0, 1.0)), B0)
    assert np.sqrt(si["b2"].max()) > 1.5  # above the knee of the packed curve
    assert np.abs(si["A"] - sa["A"]).max() < 1e-4 * np.abs(si["A"]).max()
    assert abs(sa["its"] - si["its"]) <= 2
    assert fa.iron_energy_correction(sa) == pytest.approx(fi.iron_energy_correction(si), rel=1e-4)
    np.testing.assert_allclose(fa.H_iron(sa)[1], fi.H_iron(si)[1], rtol=1e-3)


@pytest.mark.parametrize("kind", ["separable", "laminated"])
def test_assembled_tangent_is_exact_and_symmetric(kind):
    """The FEM block of the Newton matrix for a saturated anisotropic disc in an oblique field: it is the
    derivative of the residual (central difference along a random direction, 1e-8) and symmetric to rounding.
    Both hold for the separable law and for the stack of plates."""
    law = AnisotropicBH.laminated(STEEL, 0.78, (0.3, 1.0), coupled=kind == "laminated")
    fe, st = in_field(disc_mesh(0.05, nr=6, nt=32), law, np.array([1.2, 1.6]))
    assert np.sqrt(st["b2"].max()) > 1.8
    A = st["A"]
    _, J, *_ = fe._fem(A)
    v, h = np.random.default_rng(0).standard_normal(len(A)) * np.abs(A).max(), 1e-6
    fd = (fe._fem(A + h * v)[0] - fe._fem(A - h * v)[0]) / (2 * h)
    assert np.linalg.norm(J @ v - fd) < 1e-7 * np.linalg.norm(fd)
    assert abs(J - J.T).max() < 1e-14 * abs(J).max()
    assert np.all(st["nu_across"] != st["nu"])  # both secants are in the state (the linearisation's cache watches both)


def stack_and_block(solid, B0, plates):
    """reaction field at four points outside a 40 x 40 mm block: the homogenised laws and N explicit plates"""
    a, hgt, f = 0.02, 0.04, 0.78
    pts = np.array([[0.05, 0.0], [0.0, 0.05], [0.04, 0.04], [0.03, -0.045]])

    def field(mesh, law):
        fe, st = in_field(mesh, law, B0)
        return np.concatenate(fe.B_points(st, pts[:, 0], pts[:, 1]))

    block = rect(-a, a, -hgt / 2, hgt / 2, 24, 24)
    out = dict(coupled=field(block, LaminatedBH(solid, f, (0.0, 1.0))), separable=field(block, AnisotropicBH.laminated(solid, f, (0.0, 1.0), coupled=False)),
               isotropic=field(block, parallel(solid, f)))  # fmt: skip
    for N in plates:
        p = hgt / N
        out[N] = field(IronMesh.merge([rect(-a, a, -hgt / 2 + (k + 0.5 * (1 - f)) * p, -hgt / 2 + (k + 0.5 * (1 + f)) * p, 40, 2) for k in range(N)]), solid)
    return out


def test_homogenised_block_against_its_plates_linear():
    """A block of plates (iron fraction 0.78, mu_r = 1000, normal y) in a uniform field at 53 degrees to the
    plates, against 4 and 8 plates meshed one by one: the reaction field outside differs by 3.2 % and 1.4 %
    (first order in the pitch: the plates' ends), where an isotropic block with the packing factor is 39 % off.
    Linear iron: the separable law and the stack's law are the same law."""
    out = stack_and_block(BHCurve.linear(1000.0), np.array([0.6, 0.8]), (4, 8))
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    assert rel(out["separable"], out["coupled"]) < 1e-12
    assert rel(out[4], out["coupled"]) < 0.04 and rel(out[8], out["coupled"]) < 0.5 * rel(out[4], out["coupled"])
    assert rel(out["isotropic"], out["coupled"]) > 0.3


def test_homogenised_block_against_its_plates_saturating():
    """The same block of saturating iron in 1 T at 45 degrees to the plates (2.9 T in the iron), against 4
    plates: the stack's law is 1.5 % off (0.6 % against 8 plates), the separable law 11 %, because it lets each
    direction saturate by itself; the isotropic packed curve 21 %. As many Newton iterations as the plates."""
    out = stack_and_block(STEEL, np.array([1.0, 1.0]) / np.sqrt(2.0), (4,))
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    assert rel(out[4], out["coupled"]) < 0.025
    assert 0.07 < rel(out[4], out["separable"]) < 0.16
    assert rel(out[4], out["isotropic"]) > 0.15


def test_towers_that_point_at_the_centre_of_a_ball():
    """Axisymmetric, the axis from a point: a ball with mu_r = 4 along the radius and 12 across it in a uniform
    axial field. The potential inside goes like r^n cos(theta) with n (n + 1) mu_rad = 2 mu_tan, n = 2 here, and
    outside the ball is the dipole of an isotropic one with mu_r = n mu_rad = 8. Checked on the reaction field
    at three points outside: 3.4 % on 6 x 12 elements and 0.87 % on 12 x 24, second order, and the size of the
    isotropic ball's own error on these meshes (2.7 % and 0.67 % at mu_r = 8). With mu_r = 50 along the radius
    and 3 across it, n = 0.11 and the field is singular at the centre: 0.6 %, 0.35 %, 0.26 % on three meshes,
    not asserted."""
    mu_eff, R, B0 = 8.0, 0.3, 1.0
    z, r = np.array([0.6, 0.0, 0.5]), np.array([0.05, 0.7, 0.5])
    d = np.hypot(z, r)
    mom = (mu_eff - 1.0) / (mu_eff + 2.0) * R**3 * B0  # B = mom (3 cos(th) x^ - z^) / d^3
    ref = np.concatenate([mom * (3 * z * z / d**2 - 1.0) / d**3, mom * 3 * z * r / d**5])
    err = []
    for k in (1, 2):
        m = Model2D([Sheet((-0.1, 0.5), (0.1, 0.5), Ohmic(1e-12), group=0, ne=4)], [dict(circuit=0, weight=1.0)], metric="axi",
                    iron=Iron(axi_ball_mesh(R, 6 * k, 12 * k), AnisotropicBH(BHCurve.linear(4.0), BHCurve.linear(12.0), {"from_point": (0.0, 0.0)}), metric="axi"))  # fmt: skip
        st = m.iron.solve(np.zeros(m.Ne), A_ext_coll=0.5 * B0 * m.iron.xm[:, 1] ** 2)
        err.append(np.linalg.norm(np.concatenate(m.iron.B_points(st, z, r)) - ref) / np.linalg.norm(ref))
    assert err[1] < 1.2e-2 and err[1] < 0.3 * err[0]


def test_report_and_refusals(tmp_path):
    """The law reaches the run report of a run with its axis, structure and both curves (one figure each); an
    axis out of the model plane is refused with the reason."""
    from rebco_ai.post.report import RunReport

    law = LaminatedBH(STEEL, 0.78, (1.0, 0.0))
    info = law.info()
    assert info["law"] == "LaminatedBH" and info["axis"] == dict(constant=[1.0, 0.0]) and info["iron_fraction"] == 0.78 and info["along"]["mixing"]["rule"].startswith("series")
    m = Model2D([Sheet((-0.05, 0.5), (0.05, 0.5), Ohmic(1e-12), group=0, ne=4)], [dict(circuit=0, weight=1.0)], metric="axi", iron=Iron(axi_ball_mesh(0.3, 4, 8), law, metric="axi"))
    assert m.iron.aniso and not m.iron.is_linear
    with RunReport("anisotropic", purpose="the anisotropic law in a run report", path=tmp_path / "r.html") as rep:
        m.run(lambda t: np.array([100.0 * t]), 1.0, record=[1.0], dt_max=0.5, report=rep, scheme="euler")
    mats = [e for e in rep.rec["materials"] if e["role"].startswith("anisotropic iron law")]
    assert len(mats) == 1 and mats[0]["info"]["law"] == "LaminatedBH" and mats[0]["info"]["structure"]["iron_fraction"] == 0.78
    assert len(mats[0]["figs"]) == 2  # the curve along the axis and the one across it
    with pytest.raises(ValueError, match="model plane"):
        fe = Iron(disc_mesh(0.05, nr=4, nt=16), AnisotropicBH(STEEL, STEEL, (0.0, 0.0, 1.0)))
        fe.attach(Stub())
