"""The iron's vector potential (``Iron3D.vector_potential_at``) and what it is for: iron beside sheets with
electrodes or contacts, whose current is not closed (``Model3D(iron=, electrodes=)``, 0.122.51)."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.em3d.iron import MU0, Iron3D
from rebco_ai.em3d.volume import box_tets, delaunay_ball
from rebco_ai.materials.bh import BHCurve

STEEL = BHCurve(np.array([0.0, 0.6, 1.2, 1.5, 1.7, 1.9, 2.05, 2.2]), np.array([0.0, 100, 300, 1000, 3000, 1e4, 3e4, 1e5]), source="made up for the test: a saturating curve")


def block(n):
    p, t = box_tets(np.linspace(-4e-3, 4e-3, 4 * n + 1), np.linspace(-6e-3, 6e-3, 6 * n + 1), np.linspace(0.0, 6e-3, 3 * n + 1))
    fe = Iron3D(p, t, STEEL)
    return fe, fe.solve(np.tile([0.0, 30.0, 2000.0], (len(fe.cen), 1)))


def test_a_uniformly_magnetised_ball_is_a_dipole_outside():
    """A magnet with recoil permeability 1 has M = Br / mu0 in every tetrahedron, and outside a ball that is the
    dipole of its moment. With every tetrahedron taken exactly (its faces' surface currents) the polyhedron
    is that dipole to 1e-3 from 1.2 radii on (measured: 3.5e-4 at 1.2 R, 3.2e-5 at 3 R; what is left is the
    polyhedron's shape), and so it is with the default reach, which takes the far ones as dipoles (4.2e-4, 3.4e-5;
    dipoles alone: 1.8e-3 at 1.2 R)."""
    Rb = 0.01
    p, t = delaunay_ball(Rb, n_shells=4)
    Br = np.tile([0.0, 0.3, 1.0], (len(t), 1))
    fe = Iron3D(p, t, STEEL, Br=Br, mu_r_magnet=1.0)
    st = fe.solve(np.zeros((len(fe.cen), 3)))
    np.testing.assert_allclose(fe.magnetisation(st), Br / MU0, atol=1e-9 / MU0)
    mom = Br[0] / MU0 * fe.vol.sum()
    rng = np.random.default_rng(3)
    u = rng.normal(size=(60, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    for far, tol in ((1.2, 1e-3), (3.0, 1e-4)):
        X = far * Rb * u
        dip = 1e-7 * np.cross(mom[None, :], X) / (far * Rb) ** 3
        for near in (1e9, None):
            assert np.abs(fe.vector_potential_at(st, X, near=near) - dip).max() < tol * np.abs(dip).max()


def test_near_the_iron_a_tetrahedron_is_not_a_dipole():
    """Under a block of 3456 tetrahedra with 1 mm cells, against every tetrahedron taken exactly: dipoles alone
    are 6.7 % off at 0.15 mm, 1.1 % at 0.5 mm and 0.3 % at 2 mm; the default (exact within 4 longest edges)
    6e-4, 6e-4 and 8e-4, which is the dipoles of the tetrahedra beyond that reach (a reach of 2 edges: 1.6e-3
    to 1.8e-3, of 6: 1e-4 to 2e-4). Either is far below what the magnetisation itself is off by (the next
    test)."""
    fe, st = block(2)
    rng = np.random.default_rng(1)
    h = 1e-3
    for d, crude in ((0.15, 0.04), (0.5, 0.007), (2.0, 0.002)):
        X = np.column_stack([rng.uniform(-3e-3, 3e-3, 200), rng.uniform(-5e-3, 5e-3, 200), np.full(200, -d * h)])
        exact = fe.vector_potential_at(st, X, near=1e9)
        err = lambda near, X=X, exact=exact: np.abs(fe.vector_potential_at(st, X, near=near) - exact).max() / np.abs(exact).max()
        assert err(None) < 1.5e-3 and err(0.0) > crude


@pytest.mark.parametrize("n, tol", [(1, 0.15), (2, 0.05)])
def test_the_circulation_of_the_potential_is_the_flux_of_the_field(n, tol):
    """Round a 3 mm square 0.4 mm under a saturating block: the line integral of A (the magnetisation's) against
    the flux of B (the boundary elements'). Two representations of one discrete solution, which agree as the
    mesh is refined: +12.9 % with 432 tetrahedra, +3.8 % with 3456, +2.2 % with 11 664; 2 mm away +8.9, +2.9,
    +1.4 %. The flux itself moves by 3 % over those meshes, the circulation by 13 %: the magnetisation is the
    cruder one (M = (mu_r - 1) H, and H in the iron is small and of first order)."""
    fe, st = block(n)
    c, a = np.array([1.1e-3, -0.7e-3, -0.4e-3]), 1.5e-3
    g, w = np.polynomial.legendre.leggauss(12)
    corners = c + a * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    circ = 0.0
    for k in range(4):
        p0, p1 = corners[k], corners[(k + 1) % 4]
        circ += float(np.sum(0.5 * w * (fe.vector_potential_at(st, p0 + 0.5 * (g[:, None] + 1) * (p1 - p0)) @ (p1 - p0))))
    Xs = np.array([[c[0] + a * u, c[1] + a * v, c[2]] for u in g for v in g])
    flux = float(np.sum(np.outer(w, w).ravel() * fe.field_at(st, Xs)[:, 2]) * a * a)
    assert flux > 5e-9 and 0.0 < circ / flux - 1.0 < tol


def test_a_strip_beside_iron_is_fed_alike_through_a_terminal_and_through_electrodes():
    """An ohmic strip ramped to 72 A in 50 ms, an iron block 1 mm above its middle. Fed through a terminal its
    current is closed through the terminal's rim and the iron enters as its flux (and the line integral of its
    potential along the open ends); fed through two electrodes the current is grad psi, whose rows take the
    iron's potential on the triangles. The iron adds 31 % to the inductive voltage of the ramp (12.8 uV on
    40.6), the same in both to 1.1 % of what it adds, and the work of its field agrees to 1.1 %. Before
    0.122.51 the second model was refused."""
    W, L, Rs = 4e-3, 40e-3, 1e-5
    cur = lambda t: np.array([72.0 * min(t / 0.05, 1.0)])
    kw = dict(breakpoints=[0.05], record=[0.05, 0.1], dt_max=0.005, scheme="euler")
    el = [dict(name="in", sheet_nodes=lambda p: p[:, 1] < 1e-9), dict(name="out", sheet_nodes=lambda p: p[:, 1] > L - 1e-9, ground=True)]
    V = {}
    for iron in (False, True):
        fe = lambda: Iron3D(*box_tets(np.linspace(-4e-3, 8e-3, 7), np.linspace(8e-3, 32e-3, 9), np.linspace(1e-3, 7e-3, 4)), STEEL) if iron else None
        me = Model3D(rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 41)), Ohmic(Rs), electrodes=el, iron=fe())
        mt = Model3D(rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 41), open_ends=True), Ohmic(Rs), iron=fe())
        re, rt = me.run(None, 0.1, electrode_currents=cur, **kw), mt.run(None, 0.1, currents=cur, **kw)
        V[iron] = (re[0]["electrode_potential"]["in"] - 72.0 * Rs * L / W, rt[0]["V"][0] - 72.0 * Rs * L / W)
        assert re[1]["electrode_potential"]["in"] == pytest.approx(72.0 * Rs * L / W, rel=1e-6)  # held: no inductive voltage, iron or not
        if iron:
            assert me.npsi > 0 and re[0]["Wirontr"] == pytest.approx(rt[0]["Wirontr"], rel=0.02) and re[0]["Wirontr"] < 0.0
            assert re[1]["iron"].converged and me.nrej == mt.nrej == 0
    assert V[False][0] == pytest.approx(V[False][1], rel=1e-6)
    add_e, add_t = V[True][0] - V[False][0], V[True][1] - V[False][1]
    assert add_t > 0.25 * V[False][1] and add_e == pytest.approx(add_t, rel=0.02)
