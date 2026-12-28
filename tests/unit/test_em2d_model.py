"""2D thin-sheet model: against the old code (tests/unit/data/em2d_reference.json, old-code commit 291f50c) and,
independently of it, against analytic results and its own energy balance.

Tolerance against the old code: the first port (0.7.0) agreed bit for bit on the machine that generated the
reference. Since 0.8.0 the Newton systems are solved iteratively (to 1e-6 of the true residual) instead of by a
dense solve, and on another platform the last bits differ anyway; Newton amplifies either up to its own
tolerance (1e-8 of the current scale). So states are compared to 1e-6 of their scale and the integrated
quantities to 1e-6 relative. The step sequence must be identical.

Quantities that vanish (by symmetry or by constraint) are determined only to the solver tolerance, so they get
an absolute floor: 1e-9 of Ec = 1e-4 V/m for a group voltage (a strip in an applied field: -5.9e-18 V/m in the
reference), and 1e-11 A for currents, the Newton tolerance at its smallest scale. An iterative solve keeps the
net current of a sheet to its residual, not exactly: 1e-23 A where the reference has 0.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.benchmarks import psi_stack
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import MU0, Model2D, Sheet
from rebco_ai.kernels import log2d
from rebco_ai.materials.critical_current import KcConst, KcKim

REF = json.loads((Path(__file__).parent / "data" / "em2d_reference.json").read_text())


def check(name, out, m):
    r = REF[name]
    assert (m.nsteps, m.nrej, m.N, m.Ne) == (r["nsteps"], r["nrej"], r["N"], r["Ne"])
    assert len(out) == len(r["records"])
    for a, b in zip(out, r["records"]):
        assert a["t"] == pytest.approx(b["t"], abs=1e-12)
        for k in ("x", "u", "I"):
            vb = np.asarray(b[k], float)
            floor = 1e-13 if k == "u" else 1e-11
            np.testing.assert_allclose(a[k], vb, rtol=0, atol=1e-6 * np.max(np.abs(vb)) + floor, err_msg=f"{name} {k}")
        for k in ("Q", "W", "Wsrc", "Dnum", "Wext", "Qtr"):
            scale = max(abs(x[k]) for x in r["records"]) or 1.0
            assert a[k] == pytest.approx(b[k], rel=1e-6, abs=1e-9 * scale), (name, k)


def strip(Kc, n, ne=40, a=2e-3, transport=True):
    law = PowerLaw(KcConst(Kc), n=n)
    return Model2D([Sheet((-a, 0), (a, 0), law, group=0, ne=ne, grade=0.6)], [dict(circuit=0, weight=1.0 if transport else 0.0)])


# ------------------------------------------------------------------------------------- against the old code
def test_strip_with_transport_current_matches_the_old_code():
    m = strip(6e5, 30.0)
    cur = lambda t: np.array([1200.0 * np.sin(2 * np.pi * t / 4.0)])
    check("strip_transport", m.run(cur, 5.0, record=[1.0, 2.0, 5.0], dt_max=0.02, dt_plateau=(0.02, 1.0), scheme="euler"), m)
    np.testing.assert_allclose(m.M[:5, :5], REF["strip_M"], rtol=1e-10)
    assert m.energy(m.shielded_state(np.array([100.0]))) == pytest.approx(REF["strip_energy_shielded"], rel=1e-9)
    np.testing.assert_allclose(m.inductance_uniform(), REF["strip_L_uniform"], rtol=1e-10)


def test_strip_in_an_applied_field_matches_the_old_code():
    m = strip(1e5, 40.0, transport=False)
    m.Bext = lambda t: (0.0, 0.05 * t)
    out = m.run(lambda t: np.array([0.0]), 2.4, record=[0.6, 1.2, 2.4], dt_max=0.02, dt_plateau=(0.02, 1.0), scheme="euler")
    check("strip_field", out, m)
    for r, mom in zip(out, REF["strip_field"]["moment"]):
        np.testing.assert_allclose(m.moment(r["x"]), mom, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("name, circuit, newton", [("psi_ins", "INS", True), ("psi_ni", "NI", True), ("psi_ins_picard", "INS", False)])
def test_small_psi_stack_matches_the_old_code(name, circuit, newton):
    """Field-dependent Kc (Kim law): in the Newton Jacobian, and lagged in the fixed-point variant."""
    m, p = psi_stack.build(ne=16, circuit=circuit)
    m.jc_newton = newton
    cur = lambda t: np.array([p["Ipk"] * np.sin(2 * np.pi * t / p["Tp"])])
    check(name, m.run(cur, 500.0, record=[100.0, 400.0, 500.0], dt_max=2.0, dt_plateau=(2.0, 1.0), scheme="euler"), m)


def _two_sheets():
    law = PowerLaw(KcKim(), n=25.0)
    sheets = [Sheet((10e-3, 2e-3), (13e-3, 4.5e-3), law, group=0, ne=14, grade=0.5), Sheet((12e-3, 6e-3), (16e-3, 6e-3), law, group=1, ne=14, grade=0.5)]
    return Model2D(sheets, [dict(circuit=0, weight=1.0), dict(circuit=0, weight=-0.5)], images=log2d.Images.quarter_odd(),
                   aperture=dict(x0=0.0, y0=0.0, R_ref=5e-3, npts=64))  # fmt: skip


def test_ramp_and_hold_with_symmetry_and_harmonics_matches_the_old_code():
    """Current-change limit on the ramp, geometric growth on the plateau, a breakpoint, a rotated sheet,
    quarter symmetry, field harmonics."""
    m = _two_sheets()
    ramp = lambda t: np.array([min(t, 10.0) * 40.0])
    out = m.run(ramp, 60.0, breakpoints=[10.0], record=[5.0, 10.0, 60.0], dt_max=20.0, dI_max=10.0, dt_plateau=(0.5, 1.5), scheme="euler")
    check("ramp_hold", out, m)
    C = np.array(REF["ramp_hold"]["C_re"]) + 1j * np.array(REF["ramp_hold"]["C_im"])
    np.testing.assert_allclose(np.array([r["C"] for r in out]), C, rtol=0, atol=1e-6 * np.max(np.abs(C)))
    assert m.n_copies == 4


def test_error_driven_steps_match_the_old_code():
    m, p = psi_stack.build(ne=12)
    cur = lambda t: np.array([p["Ipk"] * np.sin(2 * np.pi * t / p["Tp"])])
    check("psi_lte", m.run(cur, 400.0, record=[100.0, 400.0], dt_max=20.0, lte=dict(rtol=1e-3), scheme="euler"), m)


# ------------------------------------------------------------------------------------- independent of the old code
def test_brandt_indenbom_virgin_magnetisation():
    """Thin strip of half-width a in a perpendicular field: m = -Kc a^2 tanh(pi Ha / Kc) (Brandt-Indenbom,
    critical state). n = 100 leaves a creep deficit below 1 %."""
    a, Kc = 2e-3, 1e5
    m = strip(Kc, 100, ne=120, transport=False)
    rate, Bmax = 0.05, 0.12
    m.Bext = lambda t: (0.0, rate * t)
    T = Bmax / rate
    out = m.run(lambda t: np.array([0.0]), T, record=[0.25 * T, 0.5 * T, T], dt_max=T / 120, dt_plateau=(T / 120, 1.0), scheme="euler")
    for r in out:
        ana = -Kc * a * a * np.tanh(np.pi * (rate * r["t"] / MU0) / Kc)
        assert m.moment(r["x"])[1] == pytest.approx(ana, rel=1e-2)


def test_norris_transport_loss_and_energy_balance():
    """One tape, constant Kc, I_peak = 0.5 Ic. Norris (critical state, thin strip): 26.8 mJ/m per cycle for
    Ic = 2400 A. A power law with n = 100 gives slightly more; GetDP T-A gave 29.6 mJ/m. And the discrete
    energy identity of implicit Euler: source work = loss + stored energy + numerical dissipation."""
    Kc, Tp = 6e5, 4.0
    Ic = 4e-3 * Kc
    i = 0.5
    norris = MU0 * Ic**2 / np.pi * ((1 - i) * np.log(1 - i) + (1 + i) * np.log(1 + i) - i**2)
    assert norris == pytest.approx(26.8e-3, rel=5e-3)
    m = strip(Kc, 100, ne=160)
    cur = lambda t: np.array([i * Ic * np.sin(2 * np.pi * t / Tp)])
    out = m.run(cur, 1.25 * Tp, record=[0.25 * Tp, 1.25 * Tp], dt_max=Tp / 800, dt_plateau=(Tp / 800, 1.0), scheme="euler")
    Q = out[-1]["Q"] - out[0]["Q"]
    assert Q == pytest.approx(29.6e-3, rel=0.03) and 1.0 < Q / norris < 1.15
    bal = (out[-1]["Wsrc"] - out[0]["Wsrc"]) - Q - (out[-1]["W"] - out[0]["W"]) - (out[-1]["Dnum"] - out[0]["Dnum"])
    assert abs(bal) < 1e-6 * Q
    assert abs((out[-1]["Qtr"] - out[0]["Qtr"]) / Q - 1) < 0.01  # the two loss books agree on fine steps


def test_newton_matrix_assembly_matches_the_formula():
    """The compiled one-pass assembly against the numpy expression it replaced, with and without the Kc(B)
    term, in both precisions; and what the scaling is for: a condition number above 1e7 falls below 1e4."""
    import scipy.sparse as sp

    m, _ = psi_stack.build(ne=10)
    rng = np.random.default_rng(3)
    N, n, dt = m.N, m.N + m.ng, 0.7
    hd = rng.uniform(1e-18, 1e-14, m.Ne)
    cx, cy = rng.standard_normal(m.Ne) * 1e-12, rng.standard_normal(m.Ne) * 1e-12
    for R in (None, (cx, cy)):
        J = m.M / dt + (m.DxT @ sp.diags(hd) @ m.Dx).toarray()
        if R is not None:
            J += m.DxT @ (m.DxT @ (cx[:, None] * m.Bxo + cy[:, None] * m.Byo).T).T
        A = np.zeros((n, n))
        A[:N, :N], A[:N, N:], A[N:, :N] = J, m.C.T.toarray(), m.C.toarray()
        d, _ = m._scaling(dt, hd)
        want = d[:, None] * A * d[None, :]
        np.testing.assert_allclose(m._newton_matrix(dt, hd, R, d, d, np.float64), want, rtol=1e-12, atol=1e-14)
        A32 = m._newton_matrix(dt, hd, R, d, d, np.float32)
        assert A32.dtype == np.float32
        np.testing.assert_allclose(A32, want, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.diag(want)[:N], 1.0, rtol=0.05 if R is not None else 1e-12)
        assert np.linalg.cond(A) > 1e7 and np.linalg.cond(want) < 1e4


def test_krylov_and_direct_solves_agree():
    """The default solves the Newton systems by GMRES with a kept single-precision inverse as preconditioner;
    ``linear = "direct"`` solves each one densely in double precision. Same Newton iteration either way: same
    steps, same iteration count, states within the Newton tolerance, and far fewer O(N^3) operations."""
    cur = lambda t: np.array([500.0 * np.sin(2 * np.pi * t / 400.0)])
    res = {}
    for linear in ("direct", "krylov"):
        m, _ = psi_stack.build(ne=16)
        m.linear = linear
        res[linear] = (m.run(cur, 200.0, record=[100.0, 200.0], dt_max=2.0, dt_plateau=(2.0, 1.0), scheme="euler"), dict(m.stats), m.nsteps)
    (a, sa, na), (b, sb, nb) = res["direct"], res["krylov"]
    assert na == nb and abs(sa["newton"] - sb["newton"]) <= 0.02 * sa["newton"]
    for ra, rb in zip(a, b):
        np.testing.assert_allclose(rb["x"], ra["x"], rtol=0, atol=1e-6 * np.max(np.abs(ra["x"])))
        assert rb["Q"] == pytest.approx(ra["Q"], rel=1e-6)
    assert sa["gmres"] == 0 and sa["factorisations"] == sa["direct_solves"] == sa["linear_solves"]
    assert sb["gmres"] > 0 and sb["factorisations"] < 0.25 * sb["linear_solves"]
    m.linear = "lu"
    with pytest.raises(ValueError, match="krylov"):
        m.run(cur, 1.0, scheme="euler")


def test_an_ill_conditioned_newton_matrix_goes_to_the_direct_solve():
    """Intermediate Newton iterates far above Kc give tangents many decades apart; the scaled matrix then has a
    condition number of 1e9 and more, and its single-precision inverse is useless as a preconditioner. The
    solver must notice on the first use (too many iterations for a new preconditioner), solve that system
    directly, back off, and return the double-precision answer."""
    m, _ = psi_stack.build(ne=16)
    rng = np.random.default_rng(1)
    dE = np.full(m.Ne, 1e-12)
    dE[rng.choice(m.Ne, 12, replace=False)] = 1e3  # a dozen elements 15 decades stiffer than the rest
    rhs = np.concatenate([rng.standard_normal(m.N) * 1e-9, np.zeros(m.ng)])
    m.linear = "direct"
    exact = m._lin_solve(1.0, dE, rhs)
    m.linear = "krylov"
    sol = m._lin_solve(1.0, dE, rhs)
    assert m.stats["poor_preconditioners"] == 1 and m.stats["direct_solves"] == 2 and m._kept_dense.P is None
    np.testing.assert_allclose(sol, exact, rtol=1e-12)
    m._lin_solve(1.0, dE, rhs)  # the back-off: no attempt to build one for the next system
    assert m.stats["preconditioners"] == 1 and m.stats["direct_solves"] == 3
    # a benign matrix afterwards: a preconditioner is built, accepted, and reused for a neighbouring matrix
    dE = np.full(m.Ne, 1e-12)
    a = m._lin_solve(1.0, dE, rhs)
    b = m._lin_solve(1.0, 1.3 * dE, rhs)
    assert m.stats["preconditioners"] == 2 and m.stats["direct_solves"] == 3 and m._kept_dense.P is not None
    m.linear = "direct"
    np.testing.assert_allclose(a, m._lin_solve(1.0, dE, rhs), rtol=1e-4, atol=1e-6 * np.max(np.abs(a)))
    np.testing.assert_allclose(b, m._lin_solve(1.0, 1.3 * dE, rhs), rtol=1e-4, atol=1e-6 * np.max(np.abs(b)))


def test_a_run_through_ill_conditioned_iterates_lands_on_the_direct_result():
    """500 A per tape (the benchmark's hard case, in small): the two solver paths must take the same steps and
    agree within the Newton tolerance although the iterates on the way are ill-conditioned."""
    res = {}
    for linear in ("direct", "krylov"):
        m, _ = psi_stack.build(ne=16, **psi_stack.COMSOL)
        m.linear = linear
        cur = lambda t: np.array([2500.0 * np.sin(2 * np.pi * t / 400.0)])
        res[linear] = (m.run(cur, 100.0, record=[100.0], dt_max=1.0, dt_plateau=(1.0, 1.0), scheme="euler"), m.nsteps, m.nrej)
    (a, na, ra_), (b, nb, rb_) = res["direct"], res["krylov"]
    assert (na, ra_) == (nb, rb_) == (100, 0)
    np.testing.assert_allclose(b[0]["x"], a[0]["x"], rtol=0, atol=1e-6 * np.max(np.abs(a[0]["x"])))
    assert b[0]["Q"] == pytest.approx(a[0]["Q"], rel=1e-6)


def _present(images, x0=0.0):
    law = PowerLaw(KcConst(1e5), n=30.0)
    sheets = [Sheet((10e-3, 2e-3), (13e-3, 4.5e-3), law, group=0, ne=14), Sheet((12e-3, 6e-3), (16e-3, 6e-3), law, group=1, ne=14)]
    m = Model2D(sheets, [dict(circuit=0, weight=1.0), dict(circuit=0, weight=-0.5)], images=images, aperture=dict(x0=x0, y0=0.0, R_ref=3e-3, npts=64))
    c = m.harmonics(m.shielded_state(m.group_currents(np.array([100.0]))), nmax=6)
    s = np.max(np.abs(c))
    return "".join(("b" if abs(v.real) > 1e-10 * s else "-") + ("a" if abs(v.imag) > 1e-10 * s else "-") for v in c)


def test_which_harmonics_a_mirror_symmetry_forces_to_zero():
    """A model with mirror images cannot produce some harmonics at all, and which ones depends on the symmetry
    and on where the aperture sits. Two characters per order n = 1..6: normal (b) and skew (a) present or not."""
    assert _present(None) == "ba" * 6
    assert _present(log2d.Images.half_odd_x()) == "b--a" * 3
    assert _present(log2d.Images.half_even_x()) == "-ab-" * 3
    assert _present(log2d.Images.quarter_odd()) == "---a" * 3
    assert _present(log2d.Images.quarter_odd(), x0=5e-3) == "-a" * 6


def test_harmonics_refuse_what_they_cannot_do():
    m = _two_sheets()
    x = m.shielded_state(m.group_currents(np.array([100.0])))
    assert m.harmonics(x).shape == (15,)
    m.Bext = lambda t: (0.0, 1.0)
    with pytest.raises(NotImplementedError, match="applied field"):
        m.harmonics(x)
    m2 = strip(1e5, 30.0)
    with pytest.raises(ValueError, match="aperture"):
        m2.harmonics(np.zeros(m2.N))


def test_run_fills_a_report(tmp_path):
    from rebco_ai.post import report

    with report.RunReport("psi_small", purpose="unit test: a model run writes its report", path=tmp_path / "r.html") as rep:
        res = psi_stack.run(ne=12, dt=4.0, report=rep)
    rec = report.load(tmp_path / "r.html")
    assert rec["status"] == "COMPLETED" and rec["missing_sections"] == ["9. Data files"]
    assert rec["solver"]["unknowns"] == 60 and rec["solver"]["time_integration"] == "implicit Euler"
    assert rec["counters"]["steps"] == 200 and rec["counters"]["newton"] > 200 and rec["counters"]["factorisations"] > 0
    assert rec["inputs"]["PSI stack benchmark"]["Ipk"] == 500.0 and rec["inputs"]["PSI stack benchmark"]["dt"] == 4.0
    assert "PSI" in rec["materials"][0]["info"]["kc_model"]["source"]["citation"]
    assert rec["geometry"][0]["stats"]["group 0"]["count"] == 12 and len(rec["geometry"][0]["stats"]) == 5
    scal = {s["name"]: s["value"] for s in rec["scalars"]}
    assert scal["loss of the last cycle (implicit Euler book)"] == pytest.approx(res["Q"])


def test_a_step_that_fails_at_the_smallest_step_raises():
    """``Model2D.run`` halves a step that Newton does not solve; at ``dt_min`` it raised nothing until 0.122.8 and
    took the unconverged state into its records, where ``run_circuit`` and ``Model3D.run`` raise. Now it raises
    too, with the last good state in the exception. (A Newton that never converges, by taking its iterations away.)"""
    m = strip(6e5, 30.0, ne=10)
    cur = lambda t: np.array([1200.0 * t])
    step = m.step

    def failing(*a, **k):
        xn, un, info = step(*a, **k)
        return xn, un, dict(info, ok=False)

    m.step = failing
    with pytest.raises(RuntimeError, match="collapsed") as e:
        m.run(cur, 1.0, record=[1.0], dt_max=0.1, dt_min=1e-3)
    assert e.value.state["t"] == 0.0 and e.value.state["x"].shape == (m.N,)


def test_the_volume_conductors_step_rule_on_a_sheet_model():
    """``run(lte=dict(estimate="extrapolation", scale="run"))``: the rule ``VolumeModel`` steps with, as an option
    of the sheet models' error-driven runs. A strip with transport current through 1.25 periods at rtol 1e-3,
    against 2500 fixed steps: with about the steps of the default estimate (measured 100 against 108) the loss is
    within 0.5 % (measured +0.25 %) where the default's is 0.9 % off, and far fewer steps are rejected (7, 39)."""
    cur = lambda t: np.array([1200.0 * np.sin(2 * np.pi * t / 4.0)])

    def run(**kw):
        m = strip(6e5, 30.0)
        return m, m.run(cur, 5.0, record=[5.0], **kw)[-1]["Qtr"]

    _, ref = run(dt_max=0.002, dt_plateau=(0.002, 1.0))
    ma, qa = run(dt_max=1.0, lte=dict(rtol=1e-3))
    mb, qb = run(dt_max=1.0, lte=dict(rtol=1e-3, estimate="extrapolation", scale="run"))
    assert mb.nsteps < 1.1 * ma.nsteps and mb.nrej < 0.5 * ma.nrej
    assert abs(qb / ref - 1.0) < 5e-3 < abs(qa / ref - 1.0)
