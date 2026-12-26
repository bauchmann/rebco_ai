"""The 3D stream-function model (``em3d.Model3D``), dense operators.

Three kinds of reference, of different worth:
  * closed form: the Brandt-Indenbom magnetisation of a long strip in a perpendicular field,
    int T dx = -Kc a^2 tanh(pi H / Kc), read at the middle of a strip six times as long as wide;
  * another code: a flat ring in the axisymmetric 2D solver (``em2d``), which shares nothing with this one but
    the sheet laws: ring current, moment, loss and energy, with a normal and with a superconducting ring. This
    is also the test of a hole as an unknown, and of the flux through the hole in its equation;
  * the research code (``striation/surfT.py``), same algorithm: nodal T after a field ramp on a flat, a bent
    and a striated strip, to 2e-9. That is the size of the research code's quadrature-constant error
    (``kernels.tri3d``); measured 2.5e-10.
Exact properties of the scheme (energy identity of implicit Euler) are asked to 1e-9.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.circuits import Diagonal
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em3d import MU0, Model3D, SurfaceMesh, annulus_mesh, join_meshes, operators, rect_mesh
from rebco_ai.linalg.hmat_point import mirror_images, periodic_images
from rebco_ai.materials.critical_current import KcConst, KcKim
from rebco_ai.post.report import RunReport

REF = json.loads((Path(__file__).parent / "data" / "em3d_reference.json").read_text())
BEND = lambda p: np.column_stack([p[:, 0], np.sin(p[:, 1] / 2.0) * 2.0, 2.0 * (1.0 - np.cos(p[:, 1] / 2.0)) + 0.1 * p[:, 0]])
NORMALISED = PowerLaw(KcConst(1.0), n=25.0, Ec=MU0)  # the research code's units: Kc = 1 A/m, Ec = mu0 V/m, lengths in m


def test_mesh_geometry_and_boundary_loops():
    m = rect_mesh(np.linspace(-1, 1, 5), np.linspace(-2, 2, 7), transform=BEND)
    assert (m.N, m.Ne, m.n_sheets, m.n_holes) == (35, 48, 1, 0) and m.ndof == 15 and len(m.rims[0]) == 20
    assert m.area.sum() == pytest.approx(8.0 * np.sqrt(1.01), rel=2e-2)  # bent without stretching, tilted by 0.1 in x
    np.testing.assert_allclose(m.G.sum(axis=1), 0.0, atol=1e-12)  # the gradients of the three hat functions cancel
    np.testing.assert_allclose(np.einsum("eki,ei->ek", m.G, m.n), 0.0, atol=1e-12)  # and lie in the triangle
    # a linear function of position has the gradient it should, projected into each triangle
    a = np.array([0.3, -0.7, 0.2])
    g = m.grad(m.p @ a)
    np.testing.assert_allclose(g, a - (m.n @ a)[:, None] * m.n, atol=1e-12)
    np.testing.assert_allclose(m.current_density(m.p @ a), np.cross(g, m.n), atol=1e-12)
    ring = annulus_mesh(0.02, 0.03, nr=4, nt=24)
    assert (ring.n_holes, len(ring.rims[0]), len(ring.holes[0])) == (1, 24, 24) and ring.ndof == 3 * 24 + 1
    assert np.allclose(np.linalg.norm(ring.p[ring.holes[0]], axis=1), 0.02) and np.allclose(ring.n, [0, 0, 1])
    two = SurfaceMesh(np.vstack([ring.p, ring.p + [0.1, 0, 0]]), np.vstack([ring.t, ring.t + ring.N]))
    assert (two.n_sheets, two.n_holes, len(two.rims)) == (2, 2, 2)
    with pytest.raises(ValueError, match="more than two triangles"):
        SurfaceMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]], [[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    with pytest.raises(ValueError, match="degenerate"):
        SurfaceMesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])


def test_operators_are_symmetric_positive_and_scale():
    m = rect_mesh(np.linspace(-1, 1, 5), np.linspace(-2, 2, 7), transform=BEND)
    Pc = operators.laplace_dense(m)
    M = operators.inductance_dense(m, Pc)
    P = Pc[0]
    assert sorted(Pc) == [0, 1, 2] and Pc[1] is P and Pc[2] is P  # a bent sheet has all three components; without images one matrix
    Mi = M[np.ix_(m.interior, m.interior)]
    assert np.abs(P - P.T).max() == 0.0 and np.abs(M - M.T).max() < 1e-12 * np.abs(M).max()
    assert np.linalg.eigvalsh(Mi).min() > 0.0  # energy of any current distribution is positive
    np.testing.assert_allclose(M @ np.ones(m.N), 0.0, atol=1e-12 * np.abs(M).max())  # a constant T is no current
    big = rect_mesh(2 * np.linspace(-1, 1, 5), 2 * np.linspace(-2, 2, 7), transform=lambda p: 2 * BEND(p / 2))
    np.testing.assert_allclose(operators.inductance_dense(big, operators.laplace_dense(big)), 2.0 * M, rtol=0, atol=1e-11 * np.abs(M).max())  # an inductance is a length
    # the far field (areas over centroid distance) meets the near field: moving the boundary changes little
    P6 = operators.laplace_dense(m, near_factor=6.0)[0]
    assert 0.0 < np.max(np.abs(P6 - P) / P) < 0.01
    assert np.max(np.abs(np.diag(operators.laplace_dense(m, self_term=4)[0]) / np.diag(P) - 1.0)) < 5e-4
    assert sorted(operators.laplace_dense(rect_mesh(np.linspace(-1, 1, 3), np.linspace(-1, 1, 3)))) == [0, 1]  # flat in z = 0: no z current


@pytest.mark.parametrize("name", ["flat", "bent", "striated"])
def test_field_ramp_matches_the_research_code(name):
    r = REF[name]
    col = np.array(r["col"])
    mesh = rect_mesh(r["xe"], r["ye"], transform=BEND if name == "bent" else None, region=col)
    laws = {1: NORMALISED, 0: Ohmic(50.0 * MU0)} if 0 in col else NORMALISED  # the research code's rho_n = 50
    old = dict(self_term=4, sub_factor=0.0)  # its diagonal: the outer triangle cut 4 x 4; no subdivision of close pairs
    m = Model3D(mesh, laws, far_points=1, **old)  # and its far field: one point per triangle, exact within 4 edges
    P = operators.laplace_dense(mesh, **old)
    np.testing.assert_allclose(P[0][:3, :12], r["P_sample"], rtol=2e-9)
    np.testing.assert_allclose(np.diag(operators.inductance_dense(mesh, P)) / MU0, r["M_diag"], rtol=3e-9)
    out = m.run(lambda t: np.array([0.0, 0.0, MU0 * t]), 0.6, record=[0.6], dt_max=0.04, scheme="euler")[-1]
    T_old = np.array(r["T"])
    assert m.nsteps == len(r["H"]) and m.nrej == 0
    np.testing.assert_allclose(out["T"], T_old, rtol=0, atol=2e-9 * np.abs(T_old).max())
    exact = Model3D(mesh, laws).run(lambda t: np.array([0.0, 0.0, MU0 * t]), 0.6, record=[0.6], dt_max=0.04, scheme="euler")[-1]
    assert 1e-6 < np.max(np.abs(exact["T"] - T_old)) / np.abs(T_old).max() < 2e-3  # the exact diagonal and the six far points (D42) move the answer a little


def test_brandt_indenbom_strip():
    """A strip of half-width a = 1 m, 12 m long, Kc = 1 A/m, field ramped at 2 Kc per unit of time (fast, so
    that the power law's creep takes little). int T dx across the middle against -Kc a^2 tanh(pi H / Kc):
    measured -0.9 %, -1.1 %, -0.2 %, +0.6 %, +0.8 % at H / Kc = 0.1, 0.2, 0.4, 0.8, 2 on this mesh (the research
    code's test asks 2 % on a finer one)."""
    nx = 16
    xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, nx + 1))
    ye = np.linspace(-6.0, 6.0, 25)
    m = Model3D(rect_mesh(xe, ye), NORMALISED)
    out = m.run(lambda t: np.array([0.0, 0.0, MU0 * 2.0 * t]), 1.0, record=[0.05, 0.1, 0.2, 0.4, 1.0], dt_max=0.01, scheme="euler")
    mid = int(np.argmin(np.abs(ye)))
    for r in out:
        H = r["B"][2] / MU0
        got = -np.trapezoid(r["T"].reshape(len(ye), nx + 1)[mid], xe)
        assert got == pytest.approx(np.tanh(np.pi * H), rel=0.02), H
        assert r["Wext"] == pytest.approx(r["Q"] + r["W"] + r["Dnum"], rel=1e-9)  # implicit Euler's energy identity
        assert r["m"][2] < 0.0 and abs(r["m"][0]) + abs(r["m"][1]) < 1e-9 * abs(r["m"][2])  # diamagnetic, along z
    assert np.max(out[-1]["K"] / out[-1]["kc"]) < 1.5 and m.nrej == 0


@pytest.mark.parametrize("kind", ["normal", "superconducting"])
def test_flat_ring_against_the_axisymmetric_solver(kind):
    """A flat ring, 20 to 30 mm, in a rising axial field: in 3D a sheet with a hole, in the axisymmetric 2D
    solver one sheet from r = 20 to 30 mm closed on itself. Measured on this mesh (8 x 48): ring current 0.02 %
    (normal) and 0.22 % (superconducting), moment 0.25 % and 0.48 %, loss 0.3 % and 0.44 %, energy 0.3 % and
    0.7 %; two to five times closer on 16 x 96. Without the flux through the hole in the hole's equation the
    ring current would be driven by the flux through the sheet only."""
    r1, r2 = 0.02, 0.03
    law, Bdot, t_end, dt = (Ohmic(2e-7), 1.0, 2e-3, 2e-5) if kind == "normal" else (PowerLaw(KcConst(2e4), n=25.0), 0.05, 1.0, 0.02)
    m2 = Model2D([Sheet((0.0, r1), (0.0, r2), law, group=0, ne=8, grade=0.6)], [dict(circuit=0, weight=1.0)], metric="axi")
    m2.Bext = lambda t: (Bdot * t, 0.0)
    o2 = m2.run_circuit(Diagonal({0: (1.0, 0.0, 0.0)}, 1), t_end, record=[t_end], dt0=dt, growth=1.0, scheme="euler")[-1]
    m3 = Model3D(annulus_mesh(r1, r2, nr=8, nt=48, grade=0.6), law)
    o3 = m3.run(lambda t: np.array([0.0, 0.0, Bdot * t]), t_end, record=[t_end], dt_max=dt, scheme="euler")[-1]
    assert m3.hole_area[0] == pytest.approx([0.0, 0.0, np.pi * r1**2], rel=3e-3, abs=1e-12)  # a 48-gon
    assert m3.hole_currents(o3["x"])[0] == pytest.approx(o2["I"][0], rel=5e-3) and o2["I"][0] < 0.0
    assert o3["m"][2] == pytest.approx(m2.moment_z(o2["x"]), rel=1e-2)
    assert o3["Q"] == pytest.approx(o2["Q"], rel=1e-2) and o3["W"] == pytest.approx(o2["W"], rel=1.5e-2)
    assert o3["Wext"] == pytest.approx(o3["Q"] + o3["W"] + o3["Dnum"], rel=1e-9)


def test_second_order_scheme_and_the_corner_step(tmp_path):
    """A normal-conducting ring in a field ramped for 1 ms and then held for 2 ms, which is about four of its
    time constants: the ring current at the end against 400 steps per millisecond. Implicit Euler +35 %, +18 %
    at 10 and 20 steps per millisecond (first order); BDF2 -4.9 %, -1.2 % (second). And the report of a run."""
    mesh = annulus_mesh(0.02, 0.03, nr=4, nt=24)
    m = Model3D(mesh, Ohmic(1e-5))
    B = lambda t: np.array([0.0, 0.0, min(t, 1e-3)])
    run = lambda scheme, n, **kw: m.run(B, 3e-3, breakpoints=[1e-3], record=[1e-3, 3e-3], dt_max=1e-3 / n, scheme=scheme, **kw)
    ref = run("bdf2", 400)
    I = lambda out, k: m.hole_currents(out[k]["x"])[0]
    err = {(s, n): abs(I(run(s, n), 1) / I(ref, 1) - 1.0) for s in ("euler", "bdf2") for n in (10, 20)}
    assert err["bdf2", 20] < err["bdf2", 10] / 3.0 and err["bdf2", 20] < 0.1 * err["euler", 20] and err["euler", 20] > err["euler", 10] / 2.5
    out = run("bdf2", 10)
    assert np.isnan(out[-1]["Dnum"]) and out[-1]["Qtr"] > 0.0
    ts = []
    m.run(B, 3e-3, breakpoints=[1e-3], dt_max=1e-4, dt_corner=1e-5, callback=lambda mm, x, t: ts.append(t), scheme="euler")
    d = np.diff([0.0, *ts])
    k = int(np.argmin(np.abs(np.array(ts) - 1e-3)))
    np.testing.assert_allclose(d[k + 1 : k + 3], [1e-5, 1.3e-5], rtol=1e-9)
    with RunReport("em3d_test", purpose="a ring in a field ramp", path=tmp_path / "ring.html") as rep:
        m.run(B, 2e-3, breakpoints=[1e-3], record=[2e-3], dt_max=1e-4, report=rep, scheme="euler")
    assert rep.rec["solver"]["unknowns"] == m.N and rep.rec["solver"]["holes"] == 1 and rep.rec["counters"]["steps"] == m.nsteps
    assert [r_["title"] for r_ in rep.rec["results"]][:3] == ["Loss", "Magnetic moment", "Magnetic energy of the sheet currents"]
    with pytest.raises(ValueError, match="'euler' or 'bdf2'"):
        m.run(B, 1e-3, scheme="cn")


def test_krylov_solve_gives_the_direct_answer():
    xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, 9))
    out = {}
    for lin in ("direct", "krylov"):
        m = Model3D(rect_mesh(xe, np.linspace(-3.0, 3.0, 13)), NORMALISED)
        m.linear = lin
        out[lin] = (m.run(lambda t: np.array([0.0, 0.0, MU0 * 2.0 * t]), 0.3, record=[0.3], dt_max=0.02, scheme="euler")[-1], dict(m.stats))
    (a, sa), (b, sb) = out["direct"], out["krylov"]
    np.testing.assert_allclose(b["T"], a["T"], rtol=0, atol=1e-8 * np.abs(a["T"]).max())
    assert b["Q"] == pytest.approx(a["Q"], rel=1e-8) and sa["gmres"] == 0 and sb["gmres"] > 0 and sb["factorisations"] < sa["factorisations"]


def test_laws_by_region_and_field_dependent_kc():
    xe, ye = np.linspace(-1e-3, 1e-3, 5), np.linspace(-2e-3, 2e-3, 7)
    col = np.array([1, 1, 0, 1])
    mesh = rect_mesh(xe, ye, region=col)
    kim = PowerLaw(KcKim(Jc0=1e11, B0=0.1), n=25.0)
    with pytest.raises(ValueError, match="give a law for each"):
        Model3D(mesh, kim)
    with pytest.raises(ValueError, match=r"no sheet law for the mesh regions \[0\]"):
        Model3D(mesh, {1: kim})
    m = Model3D(mesh, {1: kim, 0: Ohmic(1e-4)})
    sc = mesh.region == 1
    one = np.ones(1)
    m.update_kc(np.array([0.0, 0.0, 0.2]))  # along the normal of a sheet in the plane z = 0
    np.testing.assert_allclose(m.kc[sc], kim.kc(0.0 * one, 0.2 * one, None)[0], rtol=1e-12)
    m.update_kc(np.array([0.12, -0.16, 0.0]))  # in the plane: 0.2 T tangential
    np.testing.assert_allclose(m.kc[sc], kim.kc(0.2 * one, 0.0 * one, None)[0], rtol=1e-12)
    assert kim.kc(0.2 * one, 0.0 * one, None)[0] != pytest.approx(kim.kc(0.0 * one, 0.2 * one, None)[0], rel=1e-3)  # the law is anisotropic
    assert m.self_field  # a law that depends on B gets the sheet currents' own field by default (test_em3d_field.py)
    m = Model3D(mesh, {1: kim, 0: Ohmic(1e-4)}, self_field=False)
    out = m.run(lambda t: np.array([0.0, 0.0, 0.02 * t]), 1.0, record=[1.0], dt_max=0.1, scheme="euler")[-1]
    assert out["kc"][sc][0] == pytest.approx(kim.kc(0.0 * one, 0.02 * one, None)[0], rel=1e-12) and out["Q"] > 0.0


# ------------------------------------------------------------------ images, periodic strips, transport current
def test_periodic_cell_is_the_strip_written_out():
    """One period of a strip with 2K + 1 periodic images against the same strip meshed over all 2K + 1 periods:
    the Laplace matrix of the cell is the sum of the long strip's blocks (exactly where both are exact; 1e-3
    where one of them uses the far-field rule for a pair that the other treats as near), and M T on the central
    period agrees for a periodic T. This is what found the wrong triangle in the image near field."""
    a, L, ny, K = 2e-3, 4e-3, 4, 2
    xe = np.linspace(-a, a, 7)
    cell = rect_mesh(xe, np.linspace(0.0, L, ny + 1), periodic=True)
    assert (cell.n_sheets, cell.n_holes, cell.n_terminals, cell.nfree) == (1, 0, 1, 5 * ny)
    assert np.allclose(cell.p[cell.rims[0], 0], -a) and np.allclose(cell.p[cell.terminals[0], 0], a)
    Pc = operators.laplace_dense(cell, periodic_images(L, K, axis=1))
    long_ = rect_mesh(xe, np.linspace(-K * L, (K + 1) * L, (2 * K + 1) * ny + 1))
    Pl = operators.laplace_dense(long_)[0]
    ntp = ny * 6 * 2
    Psum = sum(Pl[K * ntp : (K + 1) * ntp, m * ntp : (m + 1) * ntp] for m in range(2 * K + 1))
    rel = np.abs(Pc[0] - Psum) / np.abs(Psum)
    assert np.median(rel) < 1e-13 and rel.max() < 2e-3
    x = np.random.default_rng(0).normal(size=cell.ndof)
    Tc = (cell.Q @ x).reshape(ny + 1, 7)
    np.testing.assert_allclose(Tc[0], Tc[-1])  # the seam: one value at both ends of the period
    assert np.all(Tc[:, 0] == 0.0) and np.all(Tc[:, -1] == -x[-1])  # rim, and the terminal: T = -I (0.119.0, D58)
    yc = (operators.inductance_dense(cell, Pc) @ Tc.ravel()).reshape(ny + 1, 7)
    yc[0] += yc[-1]  # the seam node's test function has a half on either side
    Tl = np.vstack([Tc[:-1]] * (2 * K + 1) + [Tc[-1:]]).ravel()
    yl = (operators.inductance_dense(long_, {0: Pl, 1: Pl}) @ Tl).reshape(-1, 7)[K * ny : (K + 1) * ny]
    np.testing.assert_allclose(yc[:-1], yl, rtol=0, atol=5e-3 * np.abs(yl).max())


def test_endless_strip_against_the_2d_solver():
    """A 4 mm tape, endless: one period with periodic images in 3D, a single sheet per unit length in 2D, the
    same nodes across the width and the same power law. Transport current ramped to 0.8 Ic and held; a
    perpendicular field ramped to 30 mT. Loss per length with a chain of 34 mm (17 images of 2 mm): transport
    -0.9 %, field +0.2 %; with 10 mm -8.4 % and +1.5 %, with 122 mm -0.2 % and +0.08 %: the chain has to be many
    widths long, most of all for a net current. The source's energy balance closes to 1e-13."""
    a, Kc, L = 2e-3, 2e4, 2e-3
    law = PowerLaw(KcConst(Kc), n=25.0)
    sh = Sheet((-a, 0.0), (a, 0.0), law, group=0, ne=16, grade=0.6)
    xe = -a + 2 * a * sh.s
    cur = lambda t: np.array([0.8 * Kc * 2 * a * min(t, 1.0)])
    o2 = Model2D([sh], [dict(circuit=0, weight=1.0)]).run(cur, 1.5, breakpoints=[1.0], record=[1.0, 1.5], dt_max=0.02, dt_plateau=(0.02, 1.0), scheme="euler")
    m2 = Model2D([Sheet((-a, 0.0), (a, 0.0), law, group=0, ne=16, grade=0.6)], [dict(circuit=0, weight=1.0)])
    m2.Bext = lambda t: (0.0, 0.03 * min(t, 1.0))
    o2b = m2.run(lambda t: np.array([0.0]), 1.0, record=[1.0], dt_max=0.02, dt_plateau=(0.02, 1.0), scheme="euler")[-1]
    m3 = Model3D(rect_mesh(xe, np.linspace(0.0, L, 5), periodic=True), law, images=periodic_images(L, 8, axis=1))
    o3 = m3.run(None, 1.5, breakpoints=[1.0], record=[1.0, 1.5], dt_max=0.02, currents=cur, scheme="euler")
    for r3, r2 in zip(o3, o2, strict=True):
        assert r3["Q"] / L == pytest.approx(r2["Q"], rel=0.02) and r3["I"][0] == pytest.approx(cur(r3["t"])[0])
        assert r3["Wsrc"] + r3["Wext"] == pytest.approx(r3["Q"] + r3["W"] + r3["Dnum"], rel=1e-9)
    assert o3[0]["V"][0] > 0.0 and o3[1]["V"][0] < 0.2 * o3[0]["V"][0]  # the voltage of the ramp is inductive
    # a positive current flows towards +y (T = -I on the terminal, falling with x: (grad T) x n = +y; 0.119.0, D58;
    # towards -y before), and spreads from the edges inwards
    K3 = m3.mesh.current_density(o3[0]["T"])
    # (the triangles' diagonals alternate, so the mesh is not the same at every y: 1 % of Kc flows across)
    assert np.all(K3[:, 1] >= -1e-9 * Kc) and K3[:, 1].max() > 0.5 * Kc and np.abs(K3[:, 0]).max() < 0.02 * Kc and m3.terminal_currents(o3[0]["x"])[0] == pytest.approx(64.0)
    o3b = m3.run(lambda t: np.array([0.0, 0.0, 0.03 * min(t, 1.0)]), 1.0, record=[1.0], dt_max=0.02, scheme="euler")[-1]
    assert o3b["Q"] / L == pytest.approx(o2b["Q"], rel=0.01) and abs(o3b["I"][0]) == 0.0
    # the moment per length of an endless strip is int T dx: the periodic formula has all of it, 1/2 int r x K half
    mz = m3.moment_periodic(o3b["x"], axis=1)[2] / L
    Tm = o3b["T"].reshape(5, 17)[2]
    assert mz == pytest.approx(np.trapezoid(Tm, xe), rel=1e-3) and o3b["m"][2] == pytest.approx(0.5 * mz * L, rel=1e-3)


def test_two_tapes_by_mirror_image():
    """Two tapes side by side in a perpendicular field, meshed both, against one of them with its mirror image
    in the plane x = 0. A uniform axial field is odd under that mirror and the stream function even (s = +1)."""
    law = PowerLaw(KcConst(2e4), n=25.0)
    xe, ye = np.linspace(1e-3, 5e-3, 7), np.linspace(-4e-3, 4e-3, 9)
    one = rect_mesh(xe, ye)
    left = rect_mesh(-xe[::-1], ye)
    both = SurfaceMesh(np.vstack([one.p, left.p]), np.vstack([one.t, left.t + one.N]))
    B = lambda t: np.array([0.0, 0.0, 0.02 * t])
    full = Model3D(both, law).run(B, 1.0, record=[1.0], dt_max=0.05, scheme="euler")[-1]
    half_model = Model3D(one, law, images=mirror_images("x", signs=[1.0]))
    half = half_model.run(B, 1.0, record=[1.0], dt_max=0.05, scheme="euler")[-1]
    np.testing.assert_allclose(half["T"], full["T"][: one.N], rtol=0, atol=2e-3 * np.abs(full["T"]).max())  # far-field rule on different pairs
    assert half["Q"] == pytest.approx(0.5 * full["Q"], rel=2e-3) and half["W"] == pytest.approx(0.5 * full["W"], rel=2e-3)
    alone = Model3D(one, law).run(B, 1.0, record=[1.0], dt_max=0.05, scheme="euler")[-1]
    assert abs(alone["Q"] / half["Q"] - 1.0) > 0.02  # the neighbour matters
    assert half_model.images.n == 2 and half_model.images.W[:, 1].tolist() == [1.0, -1.0, -1.0]  # s det(R) R_cc
    with pytest.raises(ValueError, match="identity exactly once"):
        Model3D(one, law, images=[(np.diag([-1.0, 1.0, 1.0]), np.zeros(3), 1.0)])


def test_striated_tape_against_the_2d_solver():
    """Reference B1 of the research code: an endless tape cut into 4 filaments of 0.94 mm by grooves of 80 um,
    in a perpendicular AC field of about twice a filament's penetration scale. In 3D four periodic strips in
    one mesh (four sheets, each with a terminal held at zero current: the filaments are not connected), in 2D
    four sheets per unit length with zero current each. Loss per length and cycle: measured +0.15 % with a
    chain of 21 mm, +0.09 % with 61 mm (the research code quoted 1 to 3 %). The unstriated tape of the same
    width loses 4.2 times as much, so the comparison sees the striation."""
    nf, wf, gr, Kc, L = 4, 0.94e-3, 0.08e-3, 2e4, 1e-3
    law = PowerLaw(KcConst(Kc), n=25.0)
    x0 = [-(nf * wf + (nf - 1) * gr) / 2 + k * (wf + gr) for k in range(nf)]
    mk = lambda k: Sheet((x0[k], 0.0), (x0[k] + wf, 0.0), law, group=k, ne=10, grade=0.6)
    B0 = MU0 * Kc
    Bf = lambda t: B0 * np.sin(2 * np.pi * t)
    m2 = Model2D([mk(k) for k in range(nf)], [dict(circuit=k, weight=1.0) for k in range(nf)])
    m2.Bext = lambda t: (0.0, Bf(t))
    o2 = m2.run(lambda t: np.zeros(nf), 1.25, record=[1.25], dt_max=0.01, dt_plateau=(0.01, 1.0), scheme="euler")[-1]
    w = nf * wf + (nf - 1) * gr
    mu = Model2D([Sheet((-w / 2, 0.0), (w / 2, 0.0), law, group=0, ne=40, grade=0.6)], [dict(circuit=0, weight=1.0)])
    mu.Bext = lambda t: (0.0, Bf(t))
    ou = mu.run(lambda t: np.zeros(1), 1.25, record=[1.25], dt_max=0.01, dt_plateau=(0.01, 1.0), scheme="euler")[-1]
    mesh = join_meshes([rect_mesh(x0[k] + wf * mk(k).s, np.linspace(0.0, L, 5), periodic=True) for k in range(nf)], regions="part")
    assert (mesh.n_sheets, mesh.n_terminals, mesh.n_holes) == (4, 4, 0) and list(np.unique(mesh.region)) == [0, 1, 2, 3]
    m3 = Model3D(mesh, {k: law for k in range(nf)}, images=periodic_images(L, 10, axis=1))
    o3 = m3.run(lambda t: np.array([0.0, 0.0, Bf(t)]), 1.25, record=[1.25], dt_max=0.01, scheme="euler")[-1]
    assert o3["Q"] / L == pytest.approx(o2["Q"], rel=0.01)
    assert np.all(o3["I"] == 0.0) and ou["Q"] > 3.5 * o2["Q"]


def test_interface_for_stepping_a_model_yourself():
    """What ``USAGE.md`` promises to keep stable for a study that runs its own time loop (the cable project's
    like-for-like comparison with the research code does): the names exist with these arguments, and a loop of
    ``step`` is ``run`` with implicit Euler on the same steps."""
    import inspect

    law = PowerLaw(KcConst(2e4), n=25.0)
    mesh = lambda: rect_mesh(np.linspace(-2e-3, 2e-3, 7), np.linspace(-6e-3, 6e-3, 13))
    m = Model3D(mesh(), law)
    for name in ("N", "nt", "stats", "step", "update_kc", "report_setup", "K", "energy", "strand_currents", "field_at", "self_field_at_centroids"):
        assert hasattr(m, name), name
    assert list(inspect.signature(m.step).parameters)[:5] == ["x_old", "B_old", "B_new", "dt", "I_new"]
    assert list(inspect.signature(m.update_kc).parameters) == ["B", "T", "x", "source_currents", "self_field"]  # self_field: added at the end in 0.54.4
    B = lambda t: np.array([0.0, 0.0, 0.02 * t])
    x, dt = np.zeros(m.N + m.nt), 0.05
    for k in range(4):
        x, info = m.step(x, B(k * dt), B((k + 1) * dt), dt)
        assert info["ok"] and info["newton"] >= 1 and info["s"].shape == (m.mesh.Ne,) and info["E"].shape == (m.mesh.Ne,)
    ref = Model3D(mesh(), law).run(B, 4 * dt, dt_max=dt, dt_corner=False, scheme="euler", record=[4 * dt])[-1]
    assert np.abs(x - ref["x"]).max() < 1e-6 * np.abs(ref["x"]).max()


def test_six_far_points_are_the_default_and_far_points_1_is_the_old_operator():
    """DECISIONS D42. A model without options takes a triangle beyond 2 longest edges as 6 quadrature points; with
    ``far_points=1`` it is one point beyond 4 edges, the operator of every version up to 0.100.1. Against the
    inductance with EVERY pair integrated, a product: the default to 2e-6 (measured 4e-7 to 6e-7; the compressed
    one to 1e-5, its tolerance), the old operator between 1e-4 and 1e-3 (measured 4.3e-4). The loss of a field
    ramp up and down: 1e-6 (measured 4e-8) against 2e-4 to 2e-3 (measured 8.3e-4). The field for Kc(B) follows
    the model; each part can still be set on its own."""
    mesh = rect_mesh(np.linspace(-2e-3, 2e-3, 13), np.linspace(-6e-3, 6e-3, 37))
    law = PowerLaw(KcConst(1e5), 30.0)
    exact = Model3D(mesh, law, near_factor=1e3)
    new, old, comp = Model3D(mesh, law), Model3D(mesh, law, far_points=1), Model3D(mesh, law, compress={})
    assert [m.settings["far_points"] for m in (new, old, comp)] == [6, 1, 6] and [m.settings["near_factor"] for m in (new, old, comp)] == [2.0, 4.0, 2.0]
    assert comp.cop.far_points == 6 and Model3D(mesh, law, compress=dict(far_points=1)).settings["near_factor"] == 4.0
    assert Model3D(mesh, law, near_factor=1.0).settings == dict(new.settings, near_factor=1.0)
    x = np.random.default_rng(0).normal(size=exact.N)
    err = lambda m: np.linalg.norm(m.Mv(x) - exact.Mv(x)) / np.linalg.norm(exact.Mv(x))
    assert err(new) < 2e-6 and err(comp) < 1e-5 and 1e-4 < err(old) < 1e-3
    field = lambda t: np.array([0.0, 0.0, 0.05 * (1.0 - abs(t - 1.0))])
    Q = [m.run(field, 2.0, breakpoints=[1.0], record=[2.0], dt_max=0.1)[-1]["Qtr"] for m in (exact, new, old)]
    assert abs(Q[1] / Q[0] - 1.0) < 1e-6 and 2e-4 < abs(Q[2] / Q[0] - 1.0) < 2e-3
    fo = new.field.info()
    assert fo["far_points"] == 6 and fo["near_factor"] == 2.0 and old.field.info()["far_points"] == 1 and old.field.info()["near_factor"] == 4.0
    assert Model3D(mesh, law, field=dict(far_points=1)).field.info()["near_factor"] == 4.0  # one point keeps its four edges
