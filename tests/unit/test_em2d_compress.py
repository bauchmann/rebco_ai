"""``Model2D(compress=...)``: M and the self-field operators as H-matrices, Newton systems by GMRES with a sparse
near-field preconditioner (``em2d.compressed``, ``Model2D._lin_solve_compressed``).

Every test compares the compressed path with the dense path of the same model, small enough for both, the
dense one solved DIRECTLY (``linear = "direct"``): compressed operators + GMRES + sparse LU against dense
matrices + LAPACK, not two iterative paths against each other. The dense path is itself tested against the
research code and closed forms (test_em2d_model.py, test_em2d_axi.py, test_em2d_circuit.py, test_em2d_iron.py).
Ported from the research code's tests/test_compress.py, plus what is new here: the Kc(B) Newton term, circuits
and four-fold images on the compressed path.

Tolerances. Operators at ACA tolerance 1e-10: products to 1e-8 of their largest entry (measured 5e-11).
Trajectories: the two paths solve every Newton system differently (GMRES to 1e-6 of the true residual, or
1e-10 with a circuit) and Newton stops at 1e-8 of the current scale, so states agree to about 1e-8, not to the
ACA tolerance: 1e-6 of their scale is asserted, as between the dense path's own two solvers
(test_em2d_model.py), and the step sequence must be identical.
"""

import warnings

import numpy as np
import pytest

from rebco_ai.benchmarks import hts14
from rebco_ai.circuits import TurnLadder, turn_contact_resistance
from rebco_ai.conductors.sheet import Ohmic, PowerLaw, Stabilised
from rebco_ai.em2d import MU0, Model2D, Sheet
from rebco_ai.em2d.compressed import CompressedM, CompressedOp
from rebco_ai.em2d.iron import Iron, axi_torus_mesh
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials import thermal
from rebco_ai.materials.bh import BHCurve
from rebco_ai.materials.critical_current import KcConst, KcKim, KcLinearT
from rebco_ai.post import report
from rebco_ai.quench.sheets2d import Adiabatic

COMP = dict(tol=1e-10, leaf=32)
KIM = PowerLaw(KcKim(Jc0=1e11, B0=0.1), n=25.0)  # Kc = 2e5 A/m at zero field
CASES = [("axi", "none"), ("axi", "mirror"), ("cart", "none"), ("cart", "quarter")]
IMAGES = dict(none=Images, mirror=Images.half_even_x, quarter=Images.quarter_odd)


def model(metric="axi", compress=None, kind="none", ne=12, npan=10, z0=1.0, law=None, **kw):
    """Ten short tapes: side by side along the axis of a solenoid (axi), or a stack off the symmetry planes
    (cart)."""
    law = law or PowerLaw(KcConst(2e5), n=25.0)
    if metric == "axi":
        sh = [Sheet((z0 + k * 12.5e-3, 0.11 + k * 2e-4), (z0 + k * 12.5e-3 + 6e-3, 0.11 + k * 2e-4), law, group=k, ne=ne) for k in range(npan)]
    else:
        sh = [Sheet((3e-3, 5e-3 + k * 4e-4), (7e-3, 5e-3 + k * 4e-4), law, group=k, ne=ne) for k in range(npan)]
    m = Model2D(sh, [dict(circuit=0, weight=1.0)] * npan, metric=metric, images=IMAGES[kind](), compress=compress, **kw)
    if compress is None:
        m.linear = "direct"
    return m


def ramp(m, I=400.0, **kw):
    opts = dict(record=[1.5], dt_max=0.05, dt_plateau=(0.05, 1.2), scheme="euler")
    opts.update(kw)
    return m.run(lambda t: np.array([I * min(t, 1.0)]), 1.5, **opts)[-1]


def same(ra, rb, tol=1e-6):
    assert np.abs(rb["x"] - ra["x"]).max() < tol * np.abs(ra["x"]).max()
    for k in ("Q", "Qtr", "W"):
        assert rb[k] == pytest.approx(ra[k], rel=tol)


@pytest.mark.parametrize("engine", ["compiled", "python"])
@pytest.mark.parametrize("metric,kind", CASES)
def test_compressed_M_matches_the_dense_one(metric, kind, engine):
    """engine "compiled": one H-matrix holding every image term (``em2d.hmat2d``); "python": one per term."""
    a, b = model(metric, None, kind), model(metric, dict(COMP, engine=engine), kind)
    assert isinstance(b.M, CompressedM) and isinstance(a.M, np.ndarray)
    nimg = len(IMAGES[kind]().terms)
    assert len(b.M.terms) == (1 if engine == "compiled" else nimg) and b.M.info()["images"] == nimg
    x = np.random.default_rng(0).normal(size=a.N)
    assert np.abs((b.M @ x) - (a.M @ x)).max() < 1e-8 * np.abs(a.M @ x).max()
    assert b.energy(x) == pytest.approx(a.energy(x), rel=1e-9)
    X = np.random.default_rng(1).normal(size=(a.N, 3))  # several columns: what inductance_uniform sends
    assert np.abs((b.M @ X) - (a.M @ X)).max() < 1e-8 * np.abs(a.M @ X).max()


@pytest.mark.parametrize("engine", ["compiled", "python"])
def test_the_mirror_is_really_applied(engine):
    """With the mirror plane next to the conductor the image is a near interaction, at 1 m a far one: an error in
    the admissibility against the image (compiled: one tree, every block tested against every image; python: a
    tree per image term) shows in one and not in the other."""
    for z0 in (0.002, 1.0):
        d0, d1 = model("axi", None, "none", z0=z0), model("axi", None, "mirror", z0=z0)
        c1 = model("axi", dict(COMP, engine=engine), "mirror", z0=z0)
        x = np.random.default_rng(0).normal(size=d0.N)
        assert np.abs((d1.M @ x) - (d0.M @ x)).max() > 1e-6 * np.abs(d0.M @ x).max()  # the mirror does something
        assert np.abs((c1.M @ x) - (d1.M @ x)).max() < 1e-8 * np.abs(d1.M @ x).max()


@pytest.mark.parametrize("engine", ["compiled", "python"])
@pytest.mark.parametrize("metric,kind", CASES)
def test_the_field_operators_compress_too(metric, kind, engine):
    """Bxo and Byo are a second pair of dense (Ne, Ne) matrices; without them compressed a field-dependent Kc,
    most of the physics of a screening-current calculation, could not run at scale."""
    a, b = model(metric, None, kind, law=KIM), model(metric, dict(COMP, engine=engine), kind, law=KIM)
    assert isinstance(b.Bxo, CompressedOp) and isinstance(a.Bxo, np.ndarray)
    K = np.random.default_rng(0).normal(size=a.Ne)
    scale = max(np.abs(a.Bxo @ K).max(), np.abs(a.Byo @ K).max())
    for ce, de in ((b.Bxo, a.Bxo), (b.Byo, a.Byo)):
        assert np.abs((ce @ K) - (de @ K)).max() < 1e-8 * scale
    x = np.random.default_rng(2).normal(size=a.N)  # and through the model's own field evaluation
    (ax, ay), (bx, by) = a.fields(x, 0.0)[:2], b.fields(x, 0.0)[:2]
    scale = max(np.abs(ax).max(), np.abs(ay).max())
    assert np.abs(bx - ax).max() < 1e-8 * scale and np.abs(by - ay).max() < 1e-8 * scale


@pytest.mark.parametrize("metric,kind", CASES)
def test_a_compressed_run_matches_the_direct_solve(metric, kind):
    """A solved trajectory, constant Kc: the compression error enters a nonlinear iteration, so a tolerance
    that looks fine on a product could still move where the power law lands."""
    a, b = model(metric, None, kind), model(metric, COMP, kind)
    ra, rb = ramp(a), ramp(b)
    assert a.nsteps == b.nsteps and b.nrej == 0
    same(ra, rb)
    st = b.stats
    assert st["gmres_failures"] == 0 and st["direct_solves"] == 0
    # the preconditioner is worth having: few iterations per system, and it is kept across steps (measured: 2.8
    # iterations per Newton system in the axisymmetric cases, 5.5 and 12.5 in the Cartesian stack without and
    # with its images; one factorisation for the 30 steps)
    assert st["gmres"] < 25 * st["linear_solves"]
    assert st["sparse_factorisations"] <= 3


@pytest.mark.parametrize("scheme", ["euler", "bdf2"])
def test_a_quench_on_the_compressed_path_matches_the_dense_one(scheme):
    """Ten tapes ramped to 1.1 Ic with copper in parallel and a critical current that falls with the
    temperature, each tape adiabatic: they warm by 2 to 3 K. The thermal coupling sits above the linear
    solver, so the compressed path must give the dense temperatures (measured: to 3e-12 K) and the same books."""
    law = Stabilised(KcLinearT(KcConst(5e4), T0=20.0, Tc=80.0), n=25.0, t_cu=20e-6, RRR=50.0, T0=20.0)
    out = []
    for comp in (None, COMP):
        m = model("axi", comp, law=law)
        th = Adiabatic(m, thermal.Copper(50.0), 20e-6, 20.0, cells="sheet", dT_max=5.0)
        r = m.run(lambda t: np.array([330.0 * min(t / 0.02, 1.0)]), 0.05, record=[0.05], dt_max=1e-3, dt_plateau=(1e-3, 1.0), thermal=th, scheme=scheme)[-1]
        out.append((r, th, m))
    (ra, tha, a), (rb, thb, b) = out
    assert ra["T"].min() - 20.0 > 1.5 and a.nsteps == b.nsteps and b.nrej == 0 and b.stats["gmres_failures"] == 0
    np.testing.assert_allclose(rb["T"], ra["T"], rtol=0, atol=1e-7)
    same(ra, rb)
    assert thb.energy["stored"] == pytest.approx(tha.energy["stored"], rel=1e-8)
    assert thb.energy["source"] == pytest.approx(rb["Qtr" if scheme == "bdf2" else "Q"] / b.n_copies, rel=1e-9)


def test_a_second_order_run_matches_the_direct_solve():
    """``scheme="bdf2"`` is the same step from a combined old state over a shortened interval, so the compressed
    path takes it as it is: the trajectory equals the dense one, and the preconditioner is not rebuilt more
    often than for implicit Euler (the shortened interval changes once, after the first step and each corner)."""
    a, b, e = model("axi", None), model("axi", COMP), model("axi", COMP)
    ra, rb = ramp(a, scheme="bdf2"), ramp(b, scheme="bdf2")
    ramp(e)
    assert a.nsteps == b.nsteps and b.nrej == 0 and b.stats["gmres_failures"] == 0
    same(ra, rb)
    assert rb["Qtr"] != pytest.approx(ramp(model("axi", None))["Qtr"], rel=1e-3)  # and it is not the Euler trajectory
    assert b.stats["sparse_factorisations"] <= e.stats["sparse_factorisations"] + 3


@pytest.mark.parametrize("metric,kind", CASES)
@pytest.mark.parametrize("newton", [True, False])
def test_a_field_dependent_run_matches_the_direct_solve(metric, kind, newton):
    """Everything compressed at once, Kc(B) from the compressed self-field operators: in the Newton Jacobian
    (matrix-free here; the research code's compressed path could only lag it) and lagged."""
    out = []
    for comp in (None, COMP):
        m = model(metric, comp, kind, law=KIM)
        m.jc_newton = newton
        out.append((ramp(m, I=300.0, kappa_iters=1 if newton else 3), m))
    (ra, a), (rb, b) = out
    assert a.nsteps == b.nsteps and b.stats["gmres_failures"] == 0
    same(ra, rb)
    assert (b.stats["kc_jacobians"] > 0) == newton


def test_a_circuit_run_matches_the_direct_solve():
    """A no-insulation pancake, every turn a circuit with its contact resistance: the circuit border in the
    sparse preconditioner and the tighter tolerance that a circuit needs."""
    nt, w, r0, pitch = 6, 4e-3, 0.02, 0.15e-3
    r = r0 + np.arange(nt) * pitch
    R = turn_contact_resistance(1e-8, w, 2 * np.pi * r)
    out = []
    for comp in (None, dict(tol=1e-10, leaf=16)):
        sh = [Sheet((0.2e-3, r[j]), (0.2e-3 + w, r[j]), KIM, group=j, ne=12, grade=0.5) for j in range(nt)]
        m = Model2D(sh, [dict(circuit=j, weight=1.0) for j in range(nt)], images=Images.half_even_x(), metric="axi", compress=comp)
        if comp is None:
            m.linear = "direct"
        net = TurnLadder(m.nc, range(nt), R, mult=2, I_T=lambda t: 200.0 * min(t / 2.0, 1.0))
        out.append((m.run_circuit(net, 3.0, dt0=0.02, growth=1.3, dt_max=0.25, record_all=True, scheme="euler"), m))
    (sa, _), (sb, b) = out
    assert len(sa) == len(sb) and b.stats["gmres_failures"] == 0 and b.stats["sparse_factorisations"] > 0
    Iscale = 200.0
    for p, q in zip(sa, sb, strict=True):
        assert p["t"] == pytest.approx(q["t"], abs=1e-12)
        assert np.abs(p["I"] - q["I"]).max() < 1e-6 * Iscale
        assert np.abs(p["x"] - q["x"]).max() < 1e-6 * np.abs(sa[-1]["x"]).max()
    assert max(np.ptp(p["I"]) for p in sa) > 1e-3 * Iscale  # the turns carry different currents during the ramp: the ladder is active


def test_iron_on_the_compressed_path():
    """The iron's term Dx^T U W Dx / dt is of low rank: applied in the Jacobian product and left out of the
    preconditioner, at a small cost in iterations (research code: 22.6 against 18.0 per step)."""
    mesh = axi_torus_mesh(0.20, 0.30, -0.12, 0.12, nr=4, nz=8)
    law = PowerLaw(KcConst(2e5), n=25.0)
    out = []
    for comp in (None, COMP):
        sh = [Sheet((-6e-3 + k * 4e-3, 0.08 + k * 3e-4), (6e-3 + k * 4e-3, 0.08 + k * 3e-4), law, group=k, ne=12) for k in range(8)]
        m = Model2D(sh, [dict(circuit=0, weight=1.0)] * 8, metric="axi", iron=Iron(mesh, BHCurve.linear(500.0), metric="axi"), compress=comp)
        if comp is None:
            m.linear = "direct"
        out.append((m.run(lambda t: np.array([300.0 * min(t, 1.0)]), 1.5, record=[1.5], dt_max=0.1, scheme="euler")[-1], m))
    (ra, a), (rb, b) = out
    assert a.nsteps == b.nsteps and b.stats["gmres_failures"] == 0
    same(ra, rb)
    assert rb["Wtot"] == pytest.approx(ra["Wtot"], rel=1e-6)
    assert b.stats["gmres"] < 25 * b.stats["linear_solves"]


def test_inductance_uniform_with_a_compressed_M():
    a, b = model("axi", None, npan=6, ne=6), model("axi", COMP, npan=6, ne=6)
    La, Lb = a.inductance_uniform(), b.inductance_uniform()
    assert np.abs(Lb - La).max() < 1e-8 * np.abs(La).max()


def test_the_near_part_is_sparse_and_symmetric():
    """What the preconditioner is factorised from. On a mesh large enough to have a far field."""
    b = model("axi", dict(tol=1e-8, leaf=16), npan=24, ne=12)
    n = b.M.near
    assert n.shape == (b.N, b.N)
    assert n.nnz < 0.6 * b.N * b.N
    assert abs(n - n.T).max() < 1e-12 * abs(n).max()
    info = b.M.info()
    assert info["image_terms"] == 1 and info["blocks_at_kmax"] == 0 and info["mean_rank"] > 1


def test_the_near_part_is_a_truncation_of_M_not_of_P():
    """Sheets of 48 elements in clusters of 16: cluster boundaries run through every sheet. Every stored
    entry of M_near must be the exact entry of M. Dx^T P_near Dx (what the research code factorised) is not:
    where one element of a stream-function node is stored and its neighbour is not, a dipole's small
    difference becomes a monopole term, and the matrix gets eigenvalues larger than any M has, of both signs.
    Measured here: entries wrong by 0.63 of the largest entry of M; lowest eigenvalue -2.1e-5 against -1.5e-6
    for the consistent truncation, the largest eigenvalue of M being 1.7e-5."""
    a, b = model("cart", None, npan=12, ne=48), model("cart", dict(tol=1e-9, leaf=16), npan=12, ne=48)
    near = b.M.near.toarray()
    naive = (MU0 * (b.DxT @ b.M.terms[0][1].near_csr() @ b.Dx)).toarray()
    scale = np.abs(a.M).max()
    nz, nz0 = near != 0.0, naive != 0.0
    assert 0.2 < nz.mean() < nz0.mean() < 0.6  # sparse, and a little sparser than the naive one
    # 1e-12, not 1e-13: the compiled entries integrate pairs beyond 2 lengths by Gauss, the dense path by the closed form,
    # which carries (d/L)^2 eps there (em2d.hmat2d); measured 2.8e-13
    assert np.abs(near[nz] - a.M[nz]).max() < 1e-12 * scale
    assert np.abs(naive[nz0] - a.M[nz0]).max() > 0.1 * scale  # the defect is there to be avoided
    top = np.linalg.eigvalsh(a.M)[-1]
    assert np.linalg.eigvalsh(near)[0] > -0.15 * top
    assert np.linalg.eigvalsh(naive)[0] < -top


@pytest.mark.parametrize("sheet_modes", [False, True])
def test_the_preconditioner_is_exact_where_nothing_is_truncated(sheet_modes):
    """Leaves larger than the model: M_near is M. With a linear sheet law the Newton matrix is then exactly
    what the preconditioner inverts, so every system must converge in one iteration; two are allowed with the
    sheet currents eliminated, whose factors are held in single precision. This checks the algebra of both
    preconditioners (the change of basis and the block elimination of ``_sheet_preconditioner`` included),
    with four image terms and several tapes per group."""
    law = Ohmic(1e-6)
    sh = [Sheet((3e-3 + c * 6e-3 + j * 3e-4, 5e-3), (3e-3 + c * 6e-3 + j * 3e-4, 9e-3), law, group=c, ne=12) for c in range(6) for j in range(4)]
    m = Model2D(sh, [dict(circuit=0, weight=1.0)] * 6, images=Images.quarter_odd(), compress=dict(tol=1e-9, leaf=4096))
    m.krylov_compressed["sheet_modes"] = sheet_modes
    assert all(h.nlr == 0 for _, h in m.M.terms)
    m.run(lambda t: np.array([100.0 * t]), 0.5, record=[0.5], dt_max=0.05, scheme="euler")
    st = m.stats
    assert st["gmres_failures"] == 0 and st["sparse_factorisations"] <= 2
    assert 0 < st["gmres"] <= (2 if sheet_modes else 1) * st["linear_solves"]


def test_the_sheet_currents_far_field_in_the_preconditioner():
    """Where several sheets share a group (the tapes of a soldered stack) their net currents are free, and
    the long range of those currents is what a near-field preconditioner lacks. A small version of the
    block-coil benchmark (76 cables of 3 lines, 1368 unknowns), start of the ramp: both preconditioners give
    the direct solve's result; restoring the sheet currents' far field takes the iterations per system from
    13.4 to 1.7 (measured)."""
    cur, kw = (lambda t: np.array([20.6 * t])), dict(record=[20.0], dt_max=10.0)
    d = hts14.build(n_lines=3, ne=6, iron=False)
    d.linear = "direct"
    rd = d.run(cur, 20.0, **kw, scheme="euler")[-1]
    its = {}
    for sm in (False, True):
        m = hts14.build(n_lines=3, ne=6, iron=False, compress=dict(tol=1e-8, leaf=32))
        m.krylov_compressed["sheet_modes"] = sm
        r = m.run(cur, 20.0, **kw, scheme="euler")[-1]
        assert m.nsteps == d.nsteps and m.stats["gmres_failures"] == 0
        same(rd, r, tol=3e-6)  # ACA at 1e-8 on a state that is almost entirely shielding currents: measured 3e-7
        its[sm] = m.stats["gmres"] / m.stats["linear_solves"]
    assert its[True] < 4.0 and its[False] > 3.0 * its[True]
    # "auto" uses it while its two (N - ns, ns) single-precision arrays fit the budget
    assert m._sheet_modes() is True
    m.krylov_compressed.update(sheet_modes="auto", sheet_bytes=8.0 * (m.N - m.ns) * m.ns - 1.0)
    assert m._sheet_modes() is False


def test_field_ops_false_with_a_field_dependent_law():
    """Without self-field operators Kc is evaluated without the self field: a legitimate mode, and no
    operator is built for it."""
    m = model("axi", COMP, law=KIM, field_ops=False)
    assert m.jc_field_dep is False and not isinstance(m.Bxo, CompressedOp)
    r = m.run(lambda t: np.array([300.0 * t]), 0.4, record=[0.4], dt_max=0.1, scheme="euler")[-1]
    assert r["Q"] > 0.0 and np.all(np.isfinite(r["x"]))


def test_the_compressed_path_refuses_what_it_cannot_do():
    m = model("axi", COMP)
    with pytest.raises(NotImplementedError, match="shielded_state"):
        m.shielded_state(np.zeros(10))
    m.linear = "direct"
    with pytest.raises(ValueError, match="dense matrices"):
        ramp(m)
    with pytest.raises(ValueError, match="unknown compress option"):
        model("axi", dict(tol=1e-8, lump=True))


def test_a_gmres_failure_warns_and_does_not_factorise_again():
    """Asked for a residual that cannot be reached, with one iteration: every solve fails. Every failure must
    be counted and warned about, and a preconditioner that has never converged must not be factorised again
    (the research code refactorised the same matrix after every failure: 19 useless LUs in 12 steps on the
    case where this was found, and it returned the inexact correction without a word)."""
    m = model("axi", COMP)
    m.krylov["eta"] = 1e-300
    m.krylov_compressed.update(atol=0.0, m_min=1, m_max=1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.run(lambda t: np.array([400.0 * min(t, 1.0)]), 0.3, record=[0.3], dt_max=0.05, scheme="euler")
        warned = [x for x in w if "GMRES did not reach" in str(x.message)]
    st = m.stats
    assert st["gmres_failures"] == st["linear_solves"] > 0
    assert len(warned) == st["gmres_failures"]
    assert st["sparse_factorisations"] <= m.nsteps + m.nrej + 1  # at most one per change of step size


def test_gmres_goes_on_from_its_iterate_in_the_models_scaling():
    """A basis of three vectors, so that kept preconditioners run out of it: GMRES goes on from the iterate (0.122.5),
    with a new preconditioner, and the run is the dense one. The start value is the correction itself and the
    iteration runs in the preconditioner's scaling: handed over unscaled it cost 117 Newton systems where 8 serve
    (found by the record of solves before it was released). Against starting again from zero: no more iterations
    (measured 172 against 197)."""
    a = model("axi")
    ra = ramp(a)
    n = {}
    for mode in ("continue", "retry"):
        b = model("axi", COMP)
        b.krylov_compressed.update(m_min=3, m_max=3)
        assert b._kept.on_fail == "continue"
        b._kept.on_fail = mode
        rb = ramp(b)
        same(ra, rb)
        assert b.nsteps == a.nsteps and b.nrej == 0 and b.stats["gmres_failures"] == 0
        n[mode] = b.stats["gmres"], b._kept.continued
    assert n["continue"][1] > 5 and n["retry"][1] == 0
    assert n["continue"][0] <= n["retry"][0]


def test_a_drifting_preconditioner_is_retired_on_its_iteration_count():
    """The rule: the count on a new factorisation is the baseline, and the LU is retired once a solve needs
    more than 1.6 times that and more than ``refresh``. With the floor removed and the drift factor at 1 the
    rule must bite, and cost more factorisations than the default."""
    n = {}
    for tag, upd in (("default", {}), ("eager", dict(refresh=1, drift=1.0))):
        m = model("axi", COMP, law=KIM)
        m.krylov_compressed.update(upd)
        ramp(m, I=300.0)
        n[tag] = (m.stats["sparse_factorisations"], m.nsteps)
    assert n["eager"][0] > n["default"][0]
    assert n["default"][0] <= 5


def test_the_run_report_records_the_compression(tmp_path):
    m = model("cart", COMP, "quarter", law=KIM)
    with report.RunReport("compressed", purpose="unit test: compression in the run report", path=tmp_path / "r.html") as rep:
        ramp(m, I=300.0, report=rep)
    c = rep.rec["solver"]["compression"]
    assert c["M"]["images"] == 4 and c["field"]["Bxo"]["MB"] > 0
    assert c["settings"]["drift"] == 1.6 and c["sheet_modes_in_preconditioner"] is True
    assert rep.rec["counters"]["sparse_factorisations"] > 0 and rep.rec["counters"]["gmres_failures"] == 0
