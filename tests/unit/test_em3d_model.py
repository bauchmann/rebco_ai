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

from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.circuit import Diagonal
from rebco_ai.em3d import MU0, Model3D, SurfaceMesh, annulus_mesh, operators, rect_mesh
from rebco_ai.materials.critical_current import KcConst, KcKim
from rebco_ai.materials.sheet import Ohmic, PowerLaw
from rebco_ai.report import RunReport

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
    P = operators.laplace_dense(m)
    M = operators.inductance_dense(m, P)
    Mi = M[np.ix_(m.interior, m.interior)]
    assert np.abs(P - P.T).max() == 0.0 and np.abs(M - M.T).max() < 1e-12 * np.abs(M).max()
    assert np.linalg.eigvalsh(Mi).min() > 0.0  # energy of any current distribution is positive
    np.testing.assert_allclose(M @ np.ones(m.N), 0.0, atol=1e-12 * np.abs(M).max())  # a constant T is no current
    big = rect_mesh(2 * np.linspace(-1, 1, 5), 2 * np.linspace(-2, 2, 7), transform=lambda p: 2 * BEND(p / 2))
    np.testing.assert_allclose(operators.inductance_dense(big, operators.laplace_dense(big)), 2.0 * M, rtol=0, atol=1e-11 * np.abs(M).max())  # an inductance is a length
    # the far field (areas over centroid distance) meets the near field: moving the boundary changes little
    P6 = operators.laplace_dense(m, near_factor=6.0)
    assert 0.0 < np.max(np.abs(P6 - P) / P) < 0.01
    assert np.max(np.abs(np.diag(operators.laplace_dense(m, self_term=4)) / np.diag(P) - 1.0)) < 5e-4


@pytest.mark.parametrize("name", ["flat", "bent", "striated"])
def test_field_ramp_matches_the_research_code(name):
    r = REF[name]
    col = np.array(r["col"])
    mesh = rect_mesh(r["xe"], r["ye"], transform=BEND if name == "bent" else None, region=col)
    laws = {1: NORMALISED, 0: Ohmic(50.0 * MU0)} if 0 in col else NORMALISED  # the research code's rho_n = 50
    m = Model3D(mesh, laws, self_term=4)  # its diagonal: the outer triangle cut 4 x 4
    P = operators.laplace_dense(mesh, self_term=4)
    np.testing.assert_allclose(P[:3, :12], r["P_sample"], rtol=2e-9)
    np.testing.assert_allclose(np.diag(operators.inductance_dense(mesh, P)) / MU0, r["M_diag"], rtol=3e-9)
    out = m.run(lambda t: np.array([0.0, 0.0, MU0 * t]), 0.6, record=[0.6], dt_max=0.04)[-1]
    T_old = np.array(r["T"])
    assert m.nsteps == len(r["H"]) and m.nrej == 0
    np.testing.assert_allclose(out["T"], T_old, rtol=0, atol=2e-9 * np.abs(T_old).max())
    exact = Model3D(mesh, laws).run(lambda t: np.array([0.0, 0.0, MU0 * t]), 0.6, record=[0.6], dt_max=0.04)[-1]
    assert 1e-6 < np.max(np.abs(exact["T"] - T_old)) / np.abs(T_old).max() < 2e-3  # the exact diagonal moves the answer a little


def test_brandt_indenbom_strip():
    """A strip of half-width a = 1 m, 12 m long, Kc = 1 A/m, field ramped at 2 Kc per unit of time (fast, so
    that the power law's creep takes little). int T dx across the middle against -Kc a^2 tanh(pi H / Kc):
    measured -0.9 %, -1.1 %, -0.2 %, +0.6 %, +0.8 % at H / Kc = 0.1, 0.2, 0.4, 0.8, 2 on this mesh (the research
    code's test asks 2 % on a finer one)."""
    nx = 16
    xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, nx + 1))
    ye = np.linspace(-6.0, 6.0, 25)
    m = Model3D(rect_mesh(xe, ye), NORMALISED)
    out = m.run(lambda t: np.array([0.0, 0.0, MU0 * 2.0 * t]), 1.0, record=[0.05, 0.1, 0.2, 0.4, 1.0], dt_max=0.01)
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
    o2 = m2.run_circuit(Diagonal({0: (1.0, 0.0, 0.0)}, 1), t_end, record=[t_end], dt0=dt, growth=1.0)[-1]
    m3 = Model3D(annulus_mesh(r1, r2, nr=8, nt=48, grade=0.6), law)
    o3 = m3.run(lambda t: np.array([0.0, 0.0, Bdot * t]), t_end, record=[t_end], dt_max=dt)[-1]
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
    m.run(B, 3e-3, breakpoints=[1e-3], dt_max=1e-4, dt_corner=1e-5, callback=lambda mm, x, t: ts.append(t))
    d = np.diff([0.0, *ts])
    k = int(np.argmin(np.abs(np.array(ts) - 1e-3)))
    np.testing.assert_allclose(d[k + 1 : k + 3], [1e-5, 1.3e-5], rtol=1e-9)
    with RunReport("em3d_test", purpose="a ring in a field ramp", path=tmp_path / "ring.html") as rep:
        m.run(B, 2e-3, breakpoints=[1e-3], record=[2e-3], dt_max=1e-4, report=rep)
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
        out[lin] = (m.run(lambda t: np.array([0.0, 0.0, MU0 * 2.0 * t]), 0.3, record=[0.3], dt_max=0.02)[-1], dict(m.stats))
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
    out = m.run(lambda t: np.array([0.0, 0.0, 0.02 * t]), 1.0, record=[1.0], dt_max=0.1)[-1]
    assert out["kc"][sc][0] == pytest.approx(kim.kc(0.0 * one, 0.02 * one, None)[0], rel=1e-12) and out["Q"] > 0.0
