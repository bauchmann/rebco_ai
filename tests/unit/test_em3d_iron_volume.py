"""Iron together with a volume conductor in one model (``Model3D(iron=, volume=)``): the iron is magnetised by
the field of the volume's currents as well, and the volume's rows take the flux of the iron's field, int J_i . A
with the iron's vector potential on the tetrahedra.

References: the flux of the iron's FIELD (``Iron3D.field_at``, which the vector potential is not made from)
through caps on the loops of a ring's current; the same ring and the same plate as thin sheets (the sheets'
coupling to iron has its own tests, ``test_em3d_iron.py``); the multipole series of a sphere inside a loop; and
the time steps of the coupled run against one linear system that holds the iron as a matrix.
"""

import numpy as np
import pytest
from scipy.special import binom, eval_legendre

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em3d import Model3D, annulus_mesh, rect_mesh
from rebco_ai.em3d.iron import MU0, Iron3D
from rebco_ai.em3d.volume import TetMesh, annulus_tets, box_tets, delaunay_ball
from rebco_ai.linalg.hmat_point import mirror_images
from rebco_ai.materials.bh import BHCurve

STEEL = BHCurve(np.array([0.0, 0.6, 1.2, 1.5, 1.7, 1.9, 2.05, 2.2]), np.array([0.0, 100, 300, 1000, 3000, 1e4, 3e4, 1e5]), source="made up for the test: a saturating curve")
RHO = 2e-8  # ohm m
RI, RO, RS = 0.014, 0.016, 0.01  # the ring's radii and the sphere's
# every model has sheets: a small one half a metre away where only the volume is looked at
FAR = lambda: rect_mesh(np.linspace(-1e-4, 1e-4, 3), np.linspace(-1e-4, 1e-4, 3), transform=lambda p: p + np.array([0.5, 0.0, 0.0]))


def volume_ring(h, n_az=96, n_rad=1, n_shells=4, mur=1000.0):
    """A copper ring of height h as tetrahedra round a sphere at its centre; the sheet is far away."""
    fe = Iron3D(*delaunay_ball(RS, n_shells=n_shells), BHCurve.linear(mur))
    vol = TetMesh(*annulus_tets(RI, RO, h, n_az=n_az, n_rad=n_rad, n_z=1, z0=-h / 2), RHO, holes=[((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))])
    return Model3D(FAR(), Ohmic(1e-4), volume=vol, iron=fe), fe


def ramp_state(m):
    """The volume's steady currents in a field ramp along z (the sheet's left at zero): a current round the ring."""
    x = np.zeros(m.N)
    x[m.vol0 :] = np.linalg.solve(m.Rvol[m.vol0 : m.N, m.vol0 : m.N].toarray(), -m.b_all[m.vol0 : m.N, 2])
    return x


def cap_flux(fe, st, r, z=0.0, nth=48, nph=96):
    """The flux of the iron's field through the loop of radius r at the height z, taken through the cap of the
    sphere about the origin that the loop bounds (it clears the iron; the disc would cut it)."""
    rho, th0 = np.hypot(r, z), np.arctan2(r, z)
    g, w = np.polynomial.legendre.leggauss(nth)
    th, ph = 0.5 * th0 * (g + 1.0), (np.arange(nph) + 0.5) * 2.0 * np.pi / nph
    n = np.array([[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)] for t in th for p in ph])
    Bn = np.einsum("ik,ik->i", fe.field_at(st, rho * n), n).reshape(nth, nph).mean(axis=1)
    return 2.0 * np.pi * rho**2 * float(np.sum(0.5 * th0 * w * np.sin(th) * Bn))


def test_ring_of_tetrahedra_links_the_flux_of_the_irons_field():
    """A current round a copper ring of 2 x 0.2 mm (the steady state of a field ramp) magnetises the sphere
    inside it, and the flux of the iron's field linked with it is x . iron_flux = int J . A dV.

    Against the flux of ``field_at`` through the loops: the ring's current is sum_t J_phi V_t / (2 pi r_t) loops,
    each linked with the flux through its cap. Measured -3.7e-5 with three cells across the ring (4 shells in
    the sphere), +2.2e-3 with one, where a current constant per tetrahedron is a coarse picture of loops
    (1.6 % of |J| is not azimuthal); tolerance 5e-4 on the first.
    Against the same ring as a sheet of resistance rho / h (three cells across): -0.13 % in the added inductance
    per ampere squared, while the ring's OWN inductance is 2.9 % lower for its thickness (the geometric mean
    distance of 2 x 0.2 mm against a line of 2 mm: 0.095 mu0 a = 1.8 nH on 67.9); tolerance 0.5 %.
    Against the multipole series of a sphere in a loop of 15 mm (``test_em3d_iron.py``): -3.4 % (the polyhedron
    of 4 shells lacks volume, -2.66 % for the sheet ring there, and this current is not a line); tolerance 5 %."""
    h = 2e-4
    m, fe = volume_ring(h, n_rad=3)
    x = ramp_state(m)
    st = fe.solve(m.iron_source(x))
    flux = m.iron_flux(st)[0]
    assert flux.shape == (m.N + m.nt,)
    c, J = m.vol.cent, m.volume_current(x)
    rc = np.hypot(c[:, 0], c[:, 1])
    loops = (J[:, 1] * c[:, 0] - J[:, 0] * c[:, 1]) / rc * m.vol.vol / (2.0 * np.pi * rc)  # A: the loop current of every tetrahedron
    rr = np.linspace(RI, RO, 5)
    caps = np.polyval(np.polyfit(rr - 0.015, [cap_flux(fe, st, r) for r in rr], 4), rc - 0.015)
    linked, I = float(x @ flux[: m.N]), float(loops.sum())
    assert linked == pytest.approx(float(loops @ caps), rel=5e-4)
    dL = linked / I**2
    # the same ring as a sheet
    ms = Model3D(annulus_mesh(RI, RO, nr=3, nt=96), Ohmic(RHO / h), iron=fe)
    Rm = np.column_stack([ms.resistive(e)[0] for e in np.eye(ms.N)])
    xs = np.linalg.solve(Rm, -ms.b_all[: ms.N, 2])
    Is = xs[ms.mesh.n_int]  # the stream function on the hole: the current round it
    assert I == pytest.approx(Is, rel=2e-3)
    dLs = float(xs @ ms.iron_flux(fe.solve(ms.iron_source(xs)))[0][: ms.N]) / Is**2
    assert dL == pytest.approx(dLs, rel=5e-3)
    L0, L0s = float(x @ m.Mv(x)) / I**2, float(xs @ ms.Mv(xs)) / Is**2
    assert 0.96 < L0 / L0s < 0.98 and dL > 0.25 * L0
    series, mu = 0.0, 1000.0
    q = np.linspace(0.0, 1.0, 20001)
    for k in range(8):
        l_ = 2 * k + 1
        series += ((mu - 1.0) * l_ / (mu * l_ + l_ + 1)) * binom(-0.5, k) * (l_ + 1) * (RS / 0.015) ** (2 * l_ + 1) * np.trapezoid(eval_legendre(l_, q), q)
    assert dL == pytest.approx(MU0 * np.pi * 0.015 * series, rel=0.05)


def test_coupled_steps_are_those_of_the_iron_as_a_matrix():
    """With linear iron its flux is a matrix on the state, M_iron (column by column: the iron solved in the field
    of every unit unknown). The coupled run (the volume with the iron's flux frozen, the iron in the volume's
    field, to iron_tol = 1e-4 of the flux) must then take the implicit-Euler steps of M + M_iron in one solve:
    2.2e-7 of the state after 8 steps of a quarter of the decay time, in 3 passes a step (2.1e-11 with
    iron_tol = 1e-8, 4 passes); tolerance 1e-5. M_iron is symmetric to 3.7e-6 of its largest entry (reciprocity
    through the boundary elements; tolerance 1e-4), and the ring's decay is 27.7 % slower with the sphere.
    Energy: implicit Euler's identity with the iron's work in it, to 1.8e-7 of the loss (tolerance 1e-5: what
    iron_tol leaves), and the trapezoid book of that work is the drop of x . M_iron x / 2, the energy the iron
    held (8.5e-7: M_iron's asymmetry; tolerance 1e-4). 49 unknowns in the ring (24 cells round it)."""
    m, fe = volume_ring(2e-4, n_az=24)
    v0, N = m.vol0, m.N
    Mi = np.column_stack([m.iron_flux(fe.solve(m.iron_source(e)))[0][v0:N] for e in np.eye(N)[v0:]])
    assert np.abs(Mi - Mi.T).max() < 1e-4 * np.abs(Mi).max()
    M, Rv = m.Mall[v0:N, v0:N], m.Rvol[v0:N, v0:N].toarray()
    x0 = ramp_state(m)
    x0 /= np.abs(x0).max()
    tau, tau0 = (1.0 / np.linalg.eigvals(np.linalg.solve(L, Rv)).real.min() for L in (M + Mi, M))
    assert 1.25 < tau / tau0 < 1.30
    n, dt = 8, tau / 4.0
    out = m.run(None, n * dt, dt_max=dt, x0=x0, record_all=True, scheme="euler")
    assert len(out) == n + 1 and m.stats["iron_passes"] == 3 * n and m.nrej == 0
    step, xe = np.linalg.solve(M + Mi + dt * Rv, M + Mi), x0[v0:].copy()
    for r in out[1:]:
        xe = step @ xe
        assert np.abs(r["x"][v0:N] - xe).max() < 1e-5 * np.abs(xe).max()
    r = out[-1]
    assert r["iron"].converged and 0.1 < np.abs(xe).max() < 0.2  # two decay times
    W0 = 0.5 * float(x0[v0:] @ M @ x0[v0:])
    assert r["Wiron"] + r["Wext"] + r["Wsrc"] == pytest.approx(r["Q"] + r["Qv"] + r["W"] - W0 + r["Dnum"], abs=1e-5 * r["Qv"])
    held = 0.5 * float(x0[v0:] @ Mi @ x0[v0:] - xe @ Mi @ xe)
    assert r["Wirontr"] == pytest.approx(held, rel=1e-4) and 0.15 * r["Qvtr"] < r["Wirontr"] < 0.25 * r["Qvtr"]


def plate_over_a_block(volume, iron, gap=3e-3, d=0.25e-3):
    """A copper plate of 12 x 16 x 0.25 mm in a field ramp of 1.5 T in a millisecond along its normal, as one
    layer of tetrahedra or as a sheet at its mid-plane; under one half of it a steel block of 8 x 10 x 6 mm."""
    xe, ye = np.linspace(-6e-3, 6e-3, 9), np.linspace(-8e-3, 8e-3, 11)
    fe = Iron3D(*box_tets(np.linspace(1e-3, 9e-3, 5), np.linspace(-5e-3, 5e-3, 5), np.linspace(-6e-3, 0.0, 4) - gap), STEEL) if iron else None
    if volume:
        m = Model3D(FAR(), Ohmic(1e-4), volume=TetMesh(*box_tets(xe, ye, np.linspace(-d, 0.0, 2)), 2e-9), iron=fe)
    else:
        m = Model3D(rect_mesh(xe, ye, transform=lambda q: q + np.array([0.0, 0.0, -d / 2])), Ohmic(2e-9 / d), iron=fe)
    r = m.run(lambda t: np.array([0.0, 0.0, 1.5e3 * t]), 1e-3, record=[1e-3], dt_max=1e-4, scheme="euler")[-1]
    return m, r


def test_copper_plate_over_a_saturating_block_as_a_volume_and_as_a_sheet():
    """Many unknowns and nonlinear iron: the eddy currents of a plate over the edge of a steel block (3 mm
    below; the largest |B| in one of its tetrahedra is 4.2 T on the made-up curve). The block adds 21.44 % to the plate's loss in the ramp
    with the plate as tetrahedra and 21.44 % with the plate as a sheet (21.50 and 21.49 % with the block's mesh
    twice as fine, 21.39 and 21.40 % with 12 x 16 cells in the plate): the two ratios agree to 1e-4, tolerance
    1e-3. The losses themselves differ by 2.3 % with and without the block, which is the plate's discretisation
    (``test_em3d_mixed.py``). The work of the iron's field on the currents: +2.0 % (the same discretisation);
    tolerance 4 %. Implicit Euler's identity with that work in it: 1.5e-5 (what iron_tol leaves; tolerance 1e-4). At 1 mm the ratios are 27.61 and 27.85 % (27.65 and 27.58 % on the finer block): there the
    sheets' flux, from the iron's field at the centroids, feels the block's elements."""
    mv, rv = plate_over_a_block(True, True)
    _, r0 = plate_over_a_block(True, False)
    ms, rs = plate_over_a_block(False, True)
    _, rs0 = plate_over_a_block(False, False)
    gain_v, gain_s = rv["Qvtr"] / r0["Qvtr"], rs["Qtr"] / rs0["Qtr"]
    assert gain_v == pytest.approx(gain_s, rel=1e-3) and gain_v > 1.2
    assert rv["Wiron"] == pytest.approx(rs["Wiron"], rel=0.04) and rv["Wiron"] > 0.05 * rv["Qv"]
    assert np.linalg.norm(mv.iron.B_iron(rv["iron"]), axis=1).max() > 2.0 and rv["iron"].converged
    assert mv.nrej == ms.nrej == 0 and mv.stats["iron_passes"] < 1.2 * ms.stats["iron_passes"]
    # implicit Euler's identity with the volume's loss and the iron's work in it
    assert rv["Wiron"] + rv["Wext"] == pytest.approx(rv["Q"] + rv["Qv"] + rv["W"] + rv["Dnum"], rel=1e-4)
    # the total field under the plate has the iron's part and the plate's
    X = np.array([[-3e-3, 0.0, -2e-3]])
    B = mv.field_at(rv["x"], X, iron_state=rv["iron"])[0, 2]
    assert abs(B - mv.field_at(rv["x"], X)[0, 2]) > 0.01 and abs(mv.field_at(rv["x"], X)[0, 2]) > 0.01


def bar_between_electrodes(iron):
    """100 A ramped in a second into one end face of a copper bar of 20 x 4 x 2 mm, the other grounded; 1 mm
    under it a block of mu_r = 1000."""
    L, W, h = 20e-3, 4e-3, 2e-3
    bar = TetMesh(*box_tets(np.linspace(0, L, 11), np.linspace(0, W, 3), np.linspace(0, h, 3)), 2e-9)
    fe = Iron3D(*box_tets(np.linspace(5e-3, 15e-3, 6), np.linspace(-1e-3, 5e-3, 4), np.linspace(-5e-3, -1e-3, 3)), BHCurve.linear(1000.0)) if iron else None
    m = Model3D(FAR(), Ohmic(1e-6), volume=bar, iron=fe, electrodes=[dict(name="in", volume_nodes=lambda p: p[:, 0] < 1e-9),
                                                                     dict(name="out", volume_nodes=lambda p: p[:, 0] > L - 1e-9, ground=True)])  # fmt: skip
    return m, m.run(None, 1.0, record=[1.0], dt_max=0.1, electrode_currents=lambda t: np.array([100.0 * t]), scheme="euler")[-1]


def test_bar_fed_through_electrodes_beside_an_iron_block():
    """The part grad psi of the volume's current is not closed; its rows take int grad psi . A as the others do.
    In a slow ramp the current is uniform (to 9e-5), and the iron adds dL dI/dt to the feed's potential, with
    dL = int J . A dV / I^2 of the uniform current: taken here from the iron solved in that current's field
    (``tet3d.field``), with every tetrahedron of the iron exact and 27 points per tetrahedron of the bar. It is
    1.317 nH, 13 % of what the bar's own inductance adds; the run has 1.2e-4 more, tolerance 2e-3. This checks
    the rows of psi and the feed's potential, not the potential A itself (the ring's test does). Implicit
    Euler's identity with the supply's and the iron's work: 4.4e-8 of the supply's; tolerance 1e-5."""
    from rebco_ai.kernels import tet3d

    m, r = bar_between_electrodes(True)
    _, r0 = bar_between_electrodes(False)
    assert m.npsi > 0 and r["Jvol"][:, 0].std() < 1e-3 * r["Jvol"][:, 0].mean()
    bar, fe, area = m.vol, m.iron, 4e-3 * 2e-3
    J = np.zeros((bar.Nt, 3))
    J[:, 0] = 1.0 / area
    st = fe.solve(tet3d.field(bar.p, bar.t, J, fe.cen) / MU0)
    Bq, wq = tet3d.tet_rule(3)
    A = fe.vector_potential_at(st, np.einsum("qa,tac->qtc", Bq, bar.p[bar.t]).reshape(-1, 3), near=1e9).reshape(len(wq), bar.Nt, 3)
    dL = float(np.einsum("q,qt,t->", wq, A[:, :, 0], bar.vol)) / area
    added = r["electrode_potential"]["in"] - r0["electrode_potential"]["in"]
    assert added == pytest.approx(dL * 100.0, rel=2e-3) and added > 0.1 * (r0["electrode_potential"]["in"] - 100.0 * 2e-9 * 20e-3 / area)
    assert r["Wsrc"] + r["Wext"] + r["Wiron"] == pytest.approx(r["Q"] + r["Qc"] + r["Qv"] + r["W"] + r["Dnum"], abs=1e-5 * r["Wsrc"])


def test_iron_with_a_volume_conductor_and_images_is_refused():
    """The field of the volume's currents with images is not built (``Model3D._volume_field``), so the iron
    could not be given its source: refused when the model is made."""
    images = mirror_images("z", [-1.0])
    fe = Iron3D(*box_tets(np.linspace(-2e-3, 2e-3, 3), np.linspace(-2e-3, 2e-3, 3), np.linspace(0.0, 2e-3, 2)), STEEL, images=images)
    vol = TetMesh(*box_tets(np.linspace(-2e-3, 2e-3, 3), np.linspace(-2e-3, 2e-3, 3), np.linspace(4e-3, 5e-3, 2)), RHO)
    sheet = rect_mesh(np.linspace(-1e-3, 1e-3, 3), np.linspace(-1e-3, 1e-3, 3), transform=lambda p: p + np.array([0.0, 0.0, 8e-3]))
    with pytest.raises(NotImplementedError, match="iron with a volume conductor and images"):
        Model3D(sheet, Ohmic(1e-4), volume=vol, iron=fe, images=images)
