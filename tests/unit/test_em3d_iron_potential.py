"""The iron's vector potential (``Iron3D.vector_potential_at``: of the boundary elements' field, or of the
magnetisation) and what it is for: iron beside sheets with electrodes or contacts, whose current is not closed
(``Model3D(iron=, electrodes=)``, 0.122.51)."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.em3d.iron import MU0, Iron3D, _field_ops
from rebco_ai.em3d.volume import box_tets, delaunay_ball
from rebco_ai.kernels.tri3d import DUNAVANT7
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
    dipoles alone: 1.8e-3 at 1.2 R). The boundary elements' potential knows nothing of M: it is built from psi + u
    and q on the surface, and is the same dipole (5.9e-4 at 1.2 R and 2.6e-5 at 3 R with every tetrahedron
    exact, 6.4e-4 and 2.2e-5 with the default reach)."""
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
            for source in ("magnetisation", "boundary"):
                assert np.abs(fe.vector_potential_at(st, X, near=near, source=source) - dip).max() < tol * np.abs(dip).max()


@pytest.mark.parametrize("source, crude", [("magnetisation", (0.04, 0.007, 0.002)), ("boundary", (0.03, 0.004, 0.0013))])
def test_near_the_iron_a_tetrahedron_is_not_a_dipole(source, crude):
    """Under a block of 3456 tetrahedra with 1 mm cells, against every tetrahedron taken exactly: dipoles alone
    are 6.7 % off at 0.15 mm, 1.1 % at 0.5 mm and 0.3 % at 2 mm; the default (exact within 4 longest edges)
    6e-4, 6e-4 and 8e-4, which is the dipoles of the tetrahedra beyond that reach (a reach of 2 edges: 1.6e-3
    to 1.8e-3, of 6: 1e-4 to 2e-4). Either is far below what the magnetisation itself is off by (the test
    after the next). The boundary source has the same sum for its tetrahedra (the magnetisation that stands
    for the charges q) and the shell exact everywhere: dipoles alone 5.0 %, 0.56 % and 0.20 %, the default
    3.6e-4, 3.4e-4 and 4.7e-4 (a reach of 2: 1e-3, of 6: 1e-4)."""
    fe, st = block(2)
    rng = np.random.default_rng(1)
    h = 1e-3
    for d, cr in zip((0.15, 0.5, 2.0), crude, strict=True):
        X = np.column_stack([rng.uniform(-3e-3, 3e-3, 200), rng.uniform(-5e-3, 5e-3, 200), np.full(200, -d * h)])
        exact = fe.vector_potential_at(st, X, near=1e9, source=source)
        err = lambda near, X=X, exact=exact: np.abs(fe.vector_potential_at(st, X, near=near, source=source) - exact).max() / np.abs(exact).max()
        assert err(None) < 1.5e-3 and err(0.0) > cr


def _circulation_and_flux(fe, st, c, a, ng=12, field=None, **kw):
    """The line integral of A round the square of half side a about c (normal z, 12 Gauss points a side) and the
    flux of B through it (ng x ng points): B from ``field_at``, or from ``field`` (points -> B)."""
    g, w = np.polynomial.legendre.leggauss(12)
    corners = c + a * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    circ = 0.0
    for k in range(4):
        p0, p1 = corners[k], corners[(k + 1) % 4]
        circ += float(np.sum(0.5 * w * (fe.vector_potential_at(st, p0 + 0.5 * (g[:, None] + 1) * (p1 - p0), **kw) @ (p1 - p0))))
    g, w = np.polynomial.legendre.leggauss(ng)
    Xs = np.array([[c[0] + a * u, c[1] + a * v, c[2]] for u in g for v in g])
    B = fe.field_at(st, Xs, method="dense") if field is None else field(Xs)
    return circ, float(np.sum(np.outer(w, w).ravel() * B[:, 2]) * a * a)


def _field_with_split_triangles(fe, st, X):
    """The boundary elements' field with every boundary triangle split in 16 (phi interpolated, q copied): the
    same boundary data, the double layer's 7-point rule on triangles a quarter the size."""
    V, f = fe.V, (st.psi[fe.bnodes] + st.u)[fe.tnode]
    for _ in range(2):
        m = [(V[:, i] + V[:, (i + 1) % 3]) / 2 for i in range(3)]
        fm = [(f[:, i] + f[:, (i + 1) % 3]) / 2 for i in range(3)]
        V = np.concatenate([np.stack(x, axis=1) for x in ((V[:, 0], m[0], m[2]), (m[0], V[:, 1], m[1]), (m[2], m[1], V[:, 2]), (m[0], m[1], m[2]))])
        f = np.concatenate([np.stack(x, axis=1) for x in ((f[:, 0], fm[0], fm[2]), (fm[0], f[:, 1], fm[1]), (fm[2], fm[1], f[:, 2]), (fm[0], fm[1], fm[2]))])
    nv = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    area = 0.5 * np.linalg.norm(nv, axis=1)
    D, S = _field_ops(X, np.ascontiguousarray(V), nv / (2.0 * area[:, None]), area, np.arange(3 * len(V)).reshape(-1, 3), 3 * len(V), DUNAVANT7, 1e-3 * float(np.sqrt(fe.area.min())))
    return MU0 * np.stack([D[k] @ f.ravel() + S[k] @ np.tile(st.q, 16) for k in range(3)], axis=1)


@pytest.mark.parametrize("n", [1, 2])
def test_the_circulation_of_the_boundary_potential_is_the_flux_of_the_boundary_field(n):
    """The default potential is built from the boundary data that ``field_at`` uses, by identities and one
    sparse solve, so round a 3 mm square under a saturating block its line integral IS the flux of that field:

        2 mm under the block, every tetrahedron exact, the flux by 40 x 40 points: +1.4e-4 with 432 tetrahedra,
            +1.2e-7 with 3456, +1.3e-8 with 11 664 (the magnetisation's: +8.9 %, +2.9 %, +1.4 %);
        the same with the default reach (dipoles beyond 4 edges): +1.4e-4, +2.4e-4, +1e-4;
        0.4 mm under it (a fifth and less of an element): +1.7 %, -2.7e-6, +6.2e-4 against ``field_at``, but
            1.2e-6, 6e-8, 5e-8 against the field with every boundary triangle split in 16. There it is the double
            layer's 7-point rule in ``field_at`` that is off, not the potential, whose integrals are exact.

    Tolerances: ten times what was measured, 1e-5 at the least."""
    fe, st = block(n)
    assert fe.boundary_potential()
    c, a = np.array([1.1e-3, -0.7e-3, -2e-3]), 1.5e-3
    circ, flux = _circulation_and_flux(fe, st, c, a, ng=40, near=1e9)
    assert flux > 5e-9 and abs(circ / flux - 1.0) < (1.5e-3, 1e-5)[n - 1]
    assert abs(_circulation_and_flux(fe, st, c, a, ng=40)[0] / flux - 1.0) < 2.5e-3
    c[2] = -0.4e-3
    circ, flux = _circulation_and_flux(fe, st, c, a, ng=40, near=1e9, field=lambda Y: _field_with_split_triangles(fe, st, Y))
    assert abs(circ / flux - 1.0) < 1e-5
    assert abs(circ / _circulation_and_flux(fe, st, c, a, ng=40)[1] - 1.0) < (0.03, 1e-4)[n - 1]


@pytest.mark.parametrize("bem", ["dense", "hmat"])
def test_the_boundary_potential_of_two_bodies_one_of_them_a_magnet(bem):
    """A saturating block and a magnet under it, 5 mm apart, the loop in the gap, 2.5 mm from either: each body
    has a free constant and a charge that adds up to zero by itself, the magnet's remanence is in psi and q and
    needs nothing more. Circulation against flux: -3e-10 (the magnetisation's potential: +0.95 %), and the
    same -3e-10 on the data of the compressed boundary elements' solve. Asserted 1e-5."""
    p1, t1 = box_tets(np.linspace(-4e-3, 4e-3, 9), np.linspace(-6e-3, 6e-3, 13), np.linspace(0.0, 6e-3, 7))
    p2, t2 = box_tets(np.linspace(-3e-3, 5e-3, 9), np.linspace(-4e-3, 4e-3, 9), np.linspace(-9e-3, -5e-3, 5))
    Br = np.zeros((len(t1) + len(t2), 3))
    Br[len(t1) :] = [0.2, 0.0, 1.0]
    fe = Iron3D(np.vstack([p1, p2]), np.vstack([t1, t2 + len(p1)]), STEEL, Br=Br, bem=bem)
    st = fe.solve(np.tile([0.0, 30.0, 2000.0], (len(fe.cen), 1)))
    assert fe.n_bodies == 2 and fe.boundary_potential() and fe._charge["floating"].sum() == 2
    c = np.array([1.1e-3, -0.7e-3, -2.5e-3])
    circ, flux = _circulation_and_flux(fe, st, c, 1.5e-3, ng=40, near=1e9)
    assert flux > 1e-6 and abs(circ / flux - 1.0) < 1e-5
    if bem == "dense":
        assert abs(_circulation_and_flux(fe, st, c, 1.5e-3, ng=40, source="magnetisation")[0] / flux - 1.0) > 5e-3
        M = fe.charge_magnetisation(st.q)  # M . n = -q on Gamma, as built
        assert np.abs(np.einsum("tk,tk->t", M[fe.tri_tet], fe.n) + st.q).max() < 1e-8 * np.abs(st.q).max()


@pytest.mark.parametrize("n, tol", [(1, 0.15), (2, 0.05)])
def test_the_circulation_of_the_magnetisations_potential_is_the_flux_of_the_field(n, tol):
    """Round a 3 mm square 0.4 mm under a saturating block: the line integral of A (the magnetisation's,
    source="magnetisation") against the flux of B (the boundary elements'). Two representations of one discrete solution, which agree as the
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
        circ += float(np.sum(0.5 * w * (fe.vector_potential_at(st, p0 + 0.5 * (g[:, None] + 1) * (p1 - p0), source="magnetisation") @ (p1 - p0))))
    Xs = np.array([[c[0] + a * u, c[1] + a * v, c[2]] for u in g for v in g])
    flux = float(np.sum(np.outer(w, w).ravel() * fe.field_at(st, Xs)[:, 2]) * a * a)
    assert flux > 5e-9 and 0.0 < circ / flux - 1.0 < tol


def test_a_strip_beside_iron_is_fed_alike_through_a_terminal_and_through_electrodes():
    """An ohmic strip ramped to 72 A in 50 ms, an iron block 1 mm above its middle. Fed through a terminal its
    current is closed through the terminal's rim and the iron enters as its flux (and the line integral of its
    potential along the open ends); fed through two electrodes the current is grad psi, whose rows take the
    iron's potential on the triangles. The iron adds 33 % to the inductive voltage of the ramp (13.3 uV on
    40.6), the same in both to 0.30 % of what it adds, and the work of its field agrees to 0.30 %. What is left
    is the sheet's own quadrature (B at the centroids against A at three points): 0.064 % with twice the
    triangles along and across the strip, 0.018 % with four times. With the magnetisation's potential, which
    this used until the boundary elements' was built, the two feeds were 1.05 % apart and stayed so on the
    finer strips (1.29 %, 1.34 %): two representations of the iron. Tolerance 0.6 %, twice what is measured.
    Before 0.122.51 the second model was refused."""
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
            assert me.npsi > 0 and re[0]["Wirontr"] == pytest.approx(rt[0]["Wirontr"], rel=0.006) and re[0]["Wirontr"] < 0.0
            assert re[1]["iron"].converged and me.nrej == mt.nrej == 0
    assert V[False][0] == pytest.approx(V[False][1], rel=1e-6)
    add_e, add_t = V[True][0] - V[False][0], V[True][1] - V[False][1]
    assert add_t > 0.25 * V[False][1] and add_e == pytest.approx(add_t, rel=0.006)
