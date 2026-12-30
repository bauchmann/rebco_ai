"""Eddy currents in volume conductors (``em3d.volume``, ``kernels.tet3d``): tetrahedra, edge elements, no air mesh.

References: the research code (``striation/volT.py``) on a small structured plate with and without a hole
(``data/make_em3d_volume_reference.py``; the two codes do the same arithmetic, compared at 1e-10); closed forms
for a sphere in a field ramp; the TEAM 7 measurements (``benchmarks.team7``).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.benchmarks import team7
from rebco_ai.em3d import volume
from rebco_ai.em3d.volume import MU0, TetMesh, VolumeModel, box_tets, delaunay_ball, inductance_dense
from rebco_ai.kernels import tet3d
from rebco_ai.kernels.segments import circular_loop
from rebco_ai.post.report import RunReport

REF = json.loads((Path(__file__).parent / "data" / "em3d_volume_reference.json").read_text())
HOLE = lambda q: ~((q[:, 0] > 0.01) & (q[:, 0] < 0.03) & (q[:, 1] > 0.01) & (q[:, 1] < 0.03))
rel = lambda a, r: float(np.max(np.abs(np.asarray(a) - np.asarray(r))) / np.max(np.abs(r)))


def test_potential_of_a_tetrahedron():
    rng = np.random.default_rng(2)
    v = rng.normal(size=(4, 3))
    B, w = tet3d.tet_rule(6)
    vol = abs(np.linalg.det(v[1:] - v[0])) / 6.0
    assert w.sum() == pytest.approx(1.0) and B.sum(axis=1) == pytest.approx(1.0)
    for r in (np.array([3.0, -2.0, 4.0]), np.array([0.5, 6.0, -1.0])):  # outside: a smooth integrand for the rule
        quad = vol * float(w @ (1.0 / np.linalg.norm(B @ v - r, axis=1)))
        phi, gx, gy, gz = tet3d.tet_potential_gradient(*r, v)
        assert phi == pytest.approx(quad, rel=1e-8)
        h, fd = 1e-5, np.zeros(3)
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            fd[k] = (tet3d.tet_potential_gradient(*(r + e), v)[0] - tet3d.tet_potential_gradient(*(r - e), v)[0]) / (2 * h)
        np.testing.assert_allclose([gx, gy, gz], fd, rtol=1e-6)
    # inside, at the centroid: finite, and larger than at any of the outside points
    assert tet3d.tet_potential_gradient(*v.mean(axis=0), v)[0] > phi


def test_structured_mesh_and_gauge():
    c = REF["cases"]["plate_with_hole"]
    p, t = box_tets(c["xe"], c["ye"], c["ze"], keep=HOLE)
    m = TetMesh(p, t, 1.0 / REF["sigma"], holes=[(h[0], h[1]) for h in c["holes"]])
    assert m.vol.sum() == pytest.approx(0.06 * 0.05 * 0.01 - 0.02 * 0.02 * 0.01, rel=1e-12)
    assert (m.Nt, m.ndof, m.n_missing) == (c["tets"], c["ndof"], 0) and len(m.Jh) == 1
    # every admissible current is spanned: unknowns = interior faces - tetrahedra + 1 (the cycles of the dual graph)
    assert m.ndof == m.n_face_int - m.Nt + 1
    # the hole's basis current is solenoidal with no flux through the walls: its flux through every
    # tetrahedron's faces sums to zero
    J = m.Jh[0]
    assert np.abs(np.einsum("tkc,tc->t", m.fnA, J)).max() < 1e-9 * np.abs(np.einsum("tkc,tc->tk", m.fnA, J)).max()
    # without the hole given, it is found algebraically
    auto = TetMesh(p, t, 1.0 / REF["sigma"])
    assert auto.ndof == m.ndof and len(auto.Jh) == 1


@pytest.mark.parametrize("name", list(REF["cases"]))
def test_operators_and_modal_response_match_the_research_code(name):
    c = REF["cases"][name]
    p, t = box_tets(c["xe"], c["ye"], c["ze"], keep=None if name == "plate" else HOLE)
    m = TetMesh(p, t, 1.0 / REF["sigma"], holes=[(h[0], h[1]) for h in c["holes"]])
    model = VolumeModel(m, near_rule="uniform")  # the research code's rule; the graded one: test_graded_near_rule
    R, L = model.R.toarray(), model.L
    assert rel(np.diag(R), c["R_diag"]) < 1e-12 and rel(np.diag(L), c["L_diag"]) < 1e-12 and rel(L[0], c["L_row0"]) < 1e-12
    assert np.abs(L - L.T).max() < 1e-14 * np.abs(L).max() and np.linalg.eigvalsh(L).min() > 0.0
    dB = np.array([0.3, -0.2, 1.0])
    assert rel(model.linked_flux(B=dB).real, c["b"]) < 1e-12
    tau, _ = model.modes(5)
    assert rel(tau, c["tau"]) < 1e-10
    x = model.steady_ramp(dBdt=dB)
    assert model.power(x) == pytest.approx(c["P_steady"], rel=1e-10)
    assert rel(model.current(x), c["J_steady"]) < 1e-10
    assert rel(model.field_at(x, np.array(c["X"])), c["B_points"]) < 1e-10
    assert rel(inductance_dense(m, near_rule="uniform"), L) < 1e-15


def test_graded_near_rule():
    """The near pairs once each, with the rule graded by the pair's geometry (``volume.pair_values``, 0.89.0):
    symmetric by construction, the touching pairs as before to rounding, the others nearer the exact integrals
    than the old 27-point rule (measured: docs/dev/PERFORMANCE.md), and L itself moves by little."""
    rng = np.random.default_rng(3)
    e = np.linspace(0.0, 0.02, 6)
    m = TetMesh(*box_tets(e, e, np.linspace(0.0, 0.01, 4)), 1e-8)
    I, J = volume.near_pairs(m, 5.0)  # far enough for q > 1.5
    g, u = volume.pair_values(m, I, J), volume.pair_values(m, I, J, rule="uniform")
    np.testing.assert_allclose(volume.pair_values(m, J, I), g, rtol=1e-13)  # symmetric
    B, w = tet3d.tet_rule(3)
    old = 0.5 * (tet3d.pair_integrals(m.p, m.t, m.vol, I, J, B, w) + tet3d.pair_integrals(m.p, m.t, m.vol, J, I, B, w))
    np.testing.assert_allclose(u, old, rtol=1e-13)  # the same rule, once per pair
    shared, q = tet3d.pair_geometry(m.p, m.t, m.cent, I, J)
    touch = shared > 0
    assert touch.any() and (~touch).any() and q[~touch].max() > 1.5  # every rule of the table is used
    np.testing.assert_allclose(g[touch], old[touch], rtol=1e-13)
    s = rng.choice(np.where(~touch)[0], 300, replace=False)
    ref = volume.pair_values(m, I[s], J[s], nq=6, rule="uniform")
    eg, eu = np.abs(g[s] / ref - 1.0), np.abs(old[s] / ref - 1.0)
    assert eg.max() < eu.max() and eg.max() < 3e-5 and np.abs(g / old - 1.0).max() < 1e-4
    # the potential with the per-tetrahedron geometry against tet_potential_gradient
    v = m.p[m.t[7]]
    F, E, w4, w6a, w6b = np.empty((4, 13)), np.empty((6, 4)), np.empty(4), np.empty(6), np.empty(6)
    tet3d._tet_geometry(v, F, E)
    for r in (v.mean(axis=0), v[0] + 1e-3 * (v[1] - v[0]), np.array([0.05, -0.01, 0.02]), v[0] + 0.3 * (v[1] - v[0]) + 0.3 * (v[2] - v[0])):
        assert tet3d._tet_potential_pre(*r, v, F, E, w4, w6a, w6b) == pytest.approx(tet3d.tet_potential_gradient(*r, v)[0], rel=1e-13)
    # the dense inductance moves by little; the rule is chosen per pair, not per path
    Lg, Lu = inductance_dense(m), inductance_dense(m, near_rule="uniform")
    x = rng.standard_normal(m.ndof)
    assert 0.0 < np.linalg.norm((Lg - Lu) @ x) < 1e-4 * np.linalg.norm(Lu @ x) and np.abs(Lg - Lg.T).max() < 1e-14 * np.abs(Lg).max()
    with pytest.raises(ValueError):
        volume.pair_values(m, I[:3], J[:3], rule="gauss")


def test_sphere_in_a_field_ramp():
    """A copper ball of 20 mm radius, dB/dt = 2 T/s: steady power 2 pi sigma a^5 Bdot^2 / 15, slowest decay time
    mu0 sigma a^2 / pi^2. The mesh is a polyhedron inscribed in the sphere (volume -4.6 % and -2.7 % with 3 and 4
    shells), and the power goes with a^5: measured -9.7 % and -5.6 %, the time constant -5.5 % and -3.2 %."""
    a, sig, Bd = 0.02, 5.65e7, 2.0
    P_exact, tau_exact = 2 * np.pi / 15 * sig * a**5 * Bd**2, MU0 * sig * a**2 / np.pi**2
    err = []
    for shells in (3, 4):
        p, t = delaunay_ball(a, shells)
        m = TetMesh(p, t, 1.0 / sig)
        model = VolumeModel(m)
        x = model.steady_ramp(dBdt=[Bd, 0.0, 0.0])
        dv = m.vol.sum() / (4 / 3 * np.pi * a**3) - 1.0
        err.append((dv, model.power(x) / P_exact - 1.0, model.modes(1)[0][0] / tau_exact - 1.0))
        assert m.n_missing == 0
    for dv, dp, dt in err:
        assert -0.06 < dv < 0.0 and 1.5 * dv > dp > 2.6 * dv and 0.9 * dv > dt > 1.5 * dv  # between the 5/3 and 2/3 powers of the volume, roughly
    assert abs(err[1][1]) < 0.65 * abs(err[0][1]) and abs(err[1][2]) < 0.65 * abs(err[0][2])


def test_compressed_operator_and_a_distant_coil():
    xe, ye, ze = np.linspace(0.0, 0.12, 13), np.linspace(0.0, 0.10, 11), np.linspace(0.0, 0.012, 3)
    hole = lambda q: ~((q[:, 0] > 0.02) & (q[:, 0] < 0.06) & (q[:, 1] > 0.02) & (q[:, 1] < 0.06))
    m = TetMesh(*box_tets(xe, ye, ze, keep=hole), 1.0 / 3.526e7, holes=[((0.04, 0.04, 0.0), (0.0, 0.0, 1.0))])
    R = 2.0  # a Helmholtz pair far larger than the plate: uniform to (0.1 / 2)^4
    pair = [circular_loop(R, center=(0.06, 0.05, 0.006 + s * R / 2), n=720) for s in (-1, 1)]
    Bc = 0.8**1.5 * MU0 / R
    dense, comp = VolumeModel(m, sources=pair), VolumeModel(m, sources=pair, compress=dict(tol=1e-8, near_factor=2.0))
    x = np.random.default_rng(0).normal(size=m.ndof)
    assert rel(comp.Lv(x), dense.Lv(x)) < 1e-7
    assert np.linalg.eigvalsh(comp.op.Lnear.toarray()).min() > 0.0  # the shifted near field: positive definite
    batched = VolumeModel(m, sources=pair, compress=dict(tol=1e-8, near_factor=2.0, device="batched"))  # a GPU's product, with numpy
    assert rel(batched.Lv(x), comp.Lv(x)) < 1e-12 and batched.op.H.info()["device"] == "batched"
    for f in (50.0, 200.0):
        xd = dense.frequency(f, B=[0.0, 0.0, 1e-3])
        xc = comp.frequency(f, B=[0.0, 0.0, 1e-3], tol=1e-10)
        xs = dense.frequency(f, source_currents=[1e-3 / Bc, 1e-3 / Bc])
        assert np.linalg.norm(xc - xd) < 1e-7 * np.linalg.norm(xd)
        assert np.linalg.norm(xs - xd) < 1e-4 * np.linalg.norm(xd)  # the pair's field is uniform to 6e-6 here
        assert dense.power(xd) > 0.0 and comp.power(xc) == pytest.approx(dense.power(xd), rel=1e-7)
    assert comp.stats["gmres"] > 0
    # the eddy currents shield: inside the hole the total field is smaller than the applied one, and lags it
    Bh = dense.field_at(xd, np.array([[0.04, 0.04, 0.006]]), B=[0.0, 0.0, 1e-3])[0, 2]
    assert 0.0 < Bh.real < 1e-3 and Bh.imag < 0.0


def test_team7_on_a_coarse_structured_mesh(tmp_path):
    """TEAM 7 on cells of 18 mm in two layers (2640 tetrahedra, under a second). RMS difference from the
    measurement over the line's largest measured value: at 50 Hz 1.6 % and 3.8 % (line A1-B1, in phase and a
    quarter period later), 3.2 % and 3.1 % (A2-B2); at 200 Hz in phase 2.0 % and 3.9 %.
    At 200 Hz a quarter period later the model is 31 % and 48 % off, and stays so on every mesh tried (37 % and
    53 % at 37 000 tetrahedra); the research code found the same, and its notes say that others do. It is pinned
    here so that a change is noticed, not because it is understood."""
    n = round(0.294 / 0.018)
    xe = np.linspace(0.0, 0.294, n + 1)
    for edge in (0.018, 0.126):
        xe[np.argmin(np.abs(xe - edge))] = edge
    hx, hy = team7.HOLE["x"], team7.HOLE["y"]
    keep = lambda q: ~((q[:, 0] > hx[0]) & (q[:, 0] < hx[1]) & (q[:, 1] > hy[0]) & (q[:, 1] < hy[1]))
    m = TetMesh(*box_tets(xe, xe, np.linspace(0.0, 0.019, 3), keep=keep), 1.0 / team7.SIGMA, holes=[((0.072, 0.072, 0.0), (0.0, 0.0, 1.0))])
    model = VolumeModel(m, sources=[team7.coil()], compress=dict(tol=1e-6))
    rms = lambda sim, meas: float(np.sqrt(np.mean((sim - meas) ** 2)) / np.abs(meas).max())
    err = {}
    rep = RunReport("team7", purpose="unit test", path=tmp_path / "team7.html")
    for f in team7.FREQUENCIES:
        x = model.frequency(f, source_currents=[1.0], report=rep)
        for line in ("A1-B1", "A2-B2"):
            _, re, im = team7.bz(line, f)
            B = model.field_at(x, team7.points(line), source_currents=[1.0])[:, 2]
            err[(line, f)] = (rms(B.real, re), rms(-B.imag, im))
    for line in ("A1-B1", "A2-B2"):
        assert err[(line, 50.0)][0] < 0.05 and err[(line, 50.0)][1] < 0.05 and err[(line, 200.0)][0] < 0.05
    assert 0.25 < err[("A1-B1", 200.0)][1] < 0.40 and 0.40 < err[("A2-B2", 200.0)][1] < 0.56
    rep.write()
    txt = (tmp_path / "team7.html").read_text()
    assert "ohmic power at 50 Hz" in txt and "tree-cotree gauge" in txt and "TEAM 7 coil" in txt


def ball_model(shells=3, **kw):
    a, sig = 0.02, 5.65e7
    return VolumeModel(TetMesh(*delaunay_ball(a, shells), 1.0 / sig), **kw)


@pytest.mark.parametrize("path", ["dense", "compressed"])
def test_time_stepping_against_the_exact_modal_solution(path, tmp_path):
    """A field that starts rising at 2 T/s at t = 0: the discrete system's own exact solution is a sum of
    decaying modes, so the difference is the time integration alone. Largest error of the state over its final
    size: measured 6e-4, 7e-5 for rtol 1e-3, 1e-4 with BDF2 (75 and 214 steps), 2e-3 with implicit Euler at
    1e-4 (329 steps)."""
    ref = ball_model()
    tau, V = ref.modes()
    yinf = (V.T @ (-ref.linked_flux(B=[2.0, 0.0, 0.0]).real)) * tau
    exact = lambda t: V @ (yinf * (1.0 - np.exp(-t / tau)))
    scale = np.abs(exact(20e-3)).max()
    B = lambda t: np.array([2.0 * t, 0.0, 0.0])
    kw = {} if path == "dense" else dict(compress=dict(tol=1e-8, near_factor=2.0))
    steps = {}
    for scheme, rtol, bound in (("bdf2", 1e-3, 2e-3), ("bdf2", 1e-4, 2e-4), ("euler", 1e-4, 5e-3), ("bdf3", 1e-4, 1e-4)):
        m = ball_model(**kw)
        with RunReport("ball", purpose="unit test", path=tmp_path / f"{scheme}{rtol}.html") as rep:
            out = m.run(20e-3, B=B, record=[1e-3, 5e-3, 20e-3], rtol=rtol, scheme=scheme, report=rep)
        assert [r["t"] for r in out] == pytest.approx([1e-3, 5e-3, 20e-3], rel=1e-12)
        assert max(np.abs(r["x"] - exact(r["t"])).max() for r in out) < bound * scale
        assert m.stats.get("gmres_failures", 0) == 0
        assert path != "dense" or m._lu[1].kind == "cholesky"  # c L + R is positive definite (0.122.10: LU until then)
        steps[(scheme, rtol)] = m.stats["steps"]
        # the books: dissipated energy against the exact one, the magnetic energy from the step's own L x
        xe = exact(20e-3)
        assert out[-1]["W"] == pytest.approx(0.5 * float(xe @ (ref.L @ xe)), rel=5 * bound)
        tt = np.linspace(0.0, 20e-3, 4001)
        Pex = np.array([ref.power(exact(q)) for q in tt])
        assert out[-1]["Q"] == pytest.approx(np.trapezoid(Pex, tt), rel=5 * bound)
    assert steps[("bdf2", 1e-4)] < steps[("euler", 1e-4)] and steps[("bdf2", 1e-3)] < steps[("bdf2", 1e-4)]
    assert steps[("bdf3", 1e-4)] < 0.6 * steps[("bdf2", 1e-4)]  # third order: 101 steps against 207, and half the error
    assert "Ohmic power in the conductor" in (tmp_path / "bdf20.0001.html").read_text()


def test_third_order_scheme_on_a_forced_oscillation():
    """A sinusoidal field from rest, six periods, against the frequency domain's periodic state: with rtol 1e-4 the
    third-order scheme takes about 90 steps per period where BDF2 takes about 240, and is closer (3e-5 against
    1.4e-4 of the amplitude). The tolerance is relative to the largest state of the run: relative to the state of
    the instant it rejected a quarter of the steps where the oscillation passes through zero."""
    ref = ball_model()
    f, n = 50.0, 6
    w = 2 * np.pi * f
    B = lambda t: np.array([0.0, 0.0, 1e-3 * np.sin(w * t)])
    xf = ref.frequency(f, B=[0.0, 0.0, 1e-3])
    t1 = (n + 0.25) / f
    exact = np.imag(xf * np.exp(1j * w * t1))
    got = {}
    for scheme in ("bdf2", "bdf3"):
        m = ball_model()
        out = m.run(t1, B=B, rtol=1e-4, scheme=scheme, record=[t1], dt_max=1 / (20 * f))
        got[scheme] = (m.stats["steps"] / (n + 0.25), np.abs(out[-1]["x"] - exact).max() / np.abs(xf).max(), m.stats["rejected"])
    assert got["bdf3"][0] < 0.45 * got["bdf2"][0] and got["bdf3"][0] < 110
    assert got["bdf3"][1] < 1e-4 and got["bdf2"][1] < 3e-4
    assert got["bdf3"][2] < 0.15 * got["bdf3"][0] * (n + 0.25)
    with pytest.raises(ValueError, match="bdf3"):
        ball_model().run(1e-3, B=B, scheme="rk4")


# 57 s on one thread with a warm numba cache and 131 to 145 s with a cold one (the RAT session's measurement), the
# longest test of the unit suite by a factor of 1.5 to 3: run with the reference tests since 2026-11-30, when the
# unit job hit its one-hour limit (docs/dev/TESTING.md). Nothing in it needs reference data.
@pytest.mark.reference
def test_settings_of_the_compressed_time_integration():
    """The linear solves of a compressed run stop at a hundredth of the step tolerance (at most 1e-6), not at 1e-8
    whatever the step tolerance; ``time_tol`` overrides. The preconditioner is renewed when the step has changed by
    ``refactor`` (3; 1.5 before). Neither moves the result beyond the step tolerance: the dissipated energy of a
    field ramp agrees to 1e-6 between the old settings and the new, with fewer iterations and factorisations."""
    B = lambda t: np.array([2.0 * t, 0.0, 0.0])
    old, new = ball_model(compress=dict(tol=1e-8, near_factor=2.0)), ball_model(compress=dict(tol=1e-8, near_factor=2.0))
    old.time_tol, old.refactor = 1e-8, 1.5
    ro, rn = old.run(20e-3, B=B, rtol=1e-4, record=[20e-3])[-1], new.run(20e-3, B=B, rtol=1e-4, record=[20e-3])[-1]
    assert new._lin_tol == 1e-6 and old._lin_tol == 1e-8 and new.refactor == 3.0
    assert rn["Q"] == pytest.approx(ro["Q"], rel=1e-6) and np.abs(rn["x"] - ro["x"]).max() < 1e-5 * np.abs(ro["x"]).max()
    assert new.stats["steps"] == old.stats["steps"] and new.stats["gmres"] < 0.75 * old.stats["gmres"]
    assert new.stats["factorisations"] < old.stats["factorisations"] and new.stats["gmres_failures"] == 0
    tight = ball_model(compress=dict(tol=1e-8, near_factor=2.0))
    tight.run(1e-3, B=B, rtol=1e-7)
    assert tight._lin_tol == pytest.approx(1e-9)
    # the defaults of the compressed operator: H-matrix tolerance 1e-5, preconditioner within a quarter of a size
    assert ball_model(compress=dict(pc_factor=0.5)).op.Lnear.nnz > ball_model(compress={}).op.Lnear.nnz


def test_time_domain_reaches_the_frequency_domain_state():
    """A sinusoidal field switched on smoothly over one period: after six periods of the slowest decay the
    state at the source's maximum and a quarter period later are the real part and minus the imaginary part of
    the frequency-domain solution. A breakpoint where the switching-on ends."""
    m = ball_model()
    f = 200.0  # the slowest decay time of the ball is 2.6 ms: half a period
    w, B0 = 2 * np.pi * f, 0.01
    ramp = lambda t: 0.5 * (1.0 - np.cos(np.pi * min(t * f, 1.0)))
    B = lambda t: np.array([0.0, 0.0, B0 * np.cos(w * t) * ramp(t)])
    t0 = 8.0 / f
    out = m.run(t0 + 0.25 / f, B=B, breakpoints=[1.0 / f], record=[t0, t0 + 0.25 / f], rtol=1e-5, dt_max=1.0 / (100 * f))
    X = m.frequency(f, B=[0.0, 0.0, B0])
    scale = np.abs(X).max()
    assert np.abs(out[0]["x"] - X.real).max() < 2e-3 * scale and np.abs(out[1]["x"] + X.imag).max() < 2e-3 * scale
    # the power averaged over the last period is the frequency domain's mean power
    tr = m.trace
    last = tr["t"] >= t0 - 0.75 / f
    mean = np.trapezoid(tr["P"][last], tr["t"][last]) / (tr["t"][last][-1] - tr["t"][last][0])
    assert mean == pytest.approx(m.power(X), rel=5e-3)
    with pytest.raises(RuntimeError, match="more than 5 steps"):
        m.run(1e-2, B=B, max_steps=5)


def test_after_a_failed_solve_gmres_goes_on_from_its_iterate():
    """The volume's last resort (0.122.46): after ``krylov_m`` iterations GMRES goes on once from its iterate, as in
    every other model; until then a failure was counted and the inexact step taken ("report"). Failures are forced
    here by a basis of 10 vectors on a field ramp that needs about 11 iterations per step. Measured: 33 failures
    with the continuation against 99 without, 4 rejected steps against 14, and the 173 steps of the run that never
    fails against 184; the dissipated energy within 5e-7 either way. The bounds leave a factor of 1.5 to 2."""
    import warnings

    B = lambda t: np.array([2.0 * t, 0.0, 0.0])
    res = {}
    for name, mk, fail in (("free", 200, "continue"), ("report", 10, "report"), ("continue", 10, "continue")):
        m = ball_model(compress=dict(tol=1e-8, near_factor=2.0))
        m.krylov_m, m._kept.on_fail = mk, fail
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "the step is inexact": counted below
            Q = m.run(20e-3, B=B, rtol=1e-4, record=[20e-3])[-1]["Q"]
        res[name] = (Q, dict(m.stats))
    free, rep, con = (res[k][1] for k in ("free", "report", "continue"))
    assert free["gmres_failures"] == 0 and ball_model(compress={})._kept.on_fail == "continue"
    assert con["gmres_failures"] < 0.5 * rep["gmres_failures"] and rep["gmres_failures"] > 50
    assert con["rejected"] < rep["rejected"] and abs(con["steps"] - free["steps"]) <= 0.03 * free["steps"]
    assert res["continue"][0] == pytest.approx(res["free"][0], rel=1e-5)


def test_record_times_do_not_leave_slivers_of_steps():
    """The run lands on its stops by the sheet models' rule (``linalg.runloop.Stops``, 0.122.47): where less than two
    steps are left before a stop the rest is halved. Until then the volume cut its step at the stop and left the
    remainder to the next one, after which the steps may only double. A field ramp with 40 record times at rtol
    1e-3, against the exact modal solution: 103 steps and a largest error of 3.8e-4 (113 steps and 3.3e-4 before;
    with 200 records 245 against 263). The bounds: under the old count, and the error within twice the measured."""
    ref = ball_model()
    tau, V = ref.modes()
    yinf = (V.T @ (-ref.linked_flux(B=[2.0, 0.0, 0.0]).real)) * tau
    exact = lambda t: V @ (yinf * (1.0 - np.exp(-t / tau)))
    rec = [*(np.linspace(0, 20e-3, 41)[1:] * (1 - 1e-3 * np.sin(np.arange(1, 41))))[:-1], 20e-3]
    m = ball_model()
    out = m.run(20e-3, B=lambda t: np.array([2.0 * t, 0.0, 0.0]), rtol=1e-3, record=rec)
    assert len(out) == 40 and [r["t"] for r in out] == pytest.approx(rec, rel=1e-12)
    assert m.stats["steps"] <= 108
    assert max(np.abs(r["x"] - exact(r["t"])).max() for r in out) < 8e-4 * np.abs(exact(20e-3)).max()
