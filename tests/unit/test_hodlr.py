"""``linalg.hodlr``: the hierarchical factorisation of a kernel matrix plus a sparse one, and its use as the
preconditioner of the compressed models (``compress=dict(pc="hlu")``).

The factorisation is compared with LAPACK's solve of the same dense matrix; the models with their own direct
dense path, as in ``test_em2d_compress.py`` and ``test_em3d_compress.py``. Tolerances are stated where they are
used, with what was measured.
"""

import warnings

import numba as nb
import numpy as np
import pytest
import scipy.sparse as sp

from rebco_ai.circuits import TurnLadder, turn_contact_resistance
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d import model as em2d_model
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.kernels.log2d import Images
from rebco_ai.linalg.hodlr import Hodlr, cross_approximation
from rebco_ai.materials.critical_current import KcConst, KcKim
from rebco_ai.post.report import RunReport


def log_kernel(N=900, seed=1):
    """Points in the unit square with the kernel -log r and a diagonal like a Galerkin self term: positive
    definite, condition number about 70 with the sparse part below."""
    rng = np.random.default_rng(seed)
    X = rng.random((N, 2))
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(d, 1.0)
    K = -np.log(d)
    np.fill_diagonal(K, 6.0)
    S = sp.random(N, N, 3.0 / N, random_state=2)
    S = (S + S.T + sp.diags(np.full(N, 30.0))).tocsr()
    return X, K, S


@pytest.mark.parametrize("tol", [1e-2, 1e-4, 1e-6, 1e-8])
def test_the_factorisation_against_a_dense_solve(tol):
    """The error of the compressed matrix and of the solve follow the tolerance: it is a relative Frobenius
    error per block, and the matrix is well conditioned (20), so the solve's error is the matrix's (measured:
    0.4 times the tolerance for the product and 0.4 to 0.5 for the solve, at all four)."""
    X, K, S = log_kernel()
    h = Hodlr(X, lambda I, J: K[np.ix_(I, J)], leaf=32, tol=tol)
    v = np.random.default_rng(0).standard_normal((len(X), 3))
    assert np.linalg.norm(h.apply(v) - K @ v) < 3.0 * tol * np.linalg.norm(K @ v)
    A = 0.7 * K + S.toarray()
    inv = h.factor(0.7, S)
    x, xe = inv.solve(v), np.linalg.solve(A, v)
    assert np.linalg.norm(x - xe) < 5.0 * tol * np.linalg.norm(xe)
    assert np.linalg.norm(inv.solve(v[:, 0]) - xe[:, 0]) < 5.0 * tol * np.linalg.norm(xe[:, 0])  # one right-hand side
    if tol == 1e-2:
        assert np.linalg.norm(x - xe) > 1e-4 * np.linalg.norm(xe)  # and the knob does something
    assert len(h.rank_by_level()) >= 4 and inv.megabytes() > 0.0 and inv.factor_work > 0.0


def test_the_sparse_part_may_be_a_diagonal_or_absent():
    """The 2D models factorise kernel + diagonal (on the elements); a time step that changes only rescales K."""
    X, K, _ = log_kernel(500)
    h = Hodlr(X, lambda I, J: K[np.ix_(I, J)], leaf=32, tol=1e-8)
    v = np.random.default_rng(0).standard_normal(len(X))
    d = np.linspace(1.0, 50.0, len(X))
    for scale, diag in ((1.0, None), (0.01, d), (100.0, d)):
        A = scale * K + (0.0 if diag is None else np.diag(diag))
        xe = np.linalg.solve(A, v)
        # 1e-8 per block, times the condition number (50 to 2e4, the bare kernel's): measured 1e-10 to 2e-7
        assert np.linalg.norm(h.factor(scale, diag).solve(v) - xe) < 1e-5 * np.linalg.norm(xe)


def test_cross_approximation_resolves_what_the_first_crosses_miss():
    """A smooth block plus a few rows that are large on a few columns only, as next to a cut: the result must
    hold them too, whichever rows the pivoting visits first."""
    rng = np.random.default_rng(3)
    m, n = 300, 260
    x, y = np.linspace(0.0, 1.0, m), np.linspace(2.0, 3.0, n)
    B = 1.0 / (x[:, None] - y[None, :]) ** 2  # smooth: rank 6 at 1e-8
    B[:6, :6] += 5.0 * rng.standard_normal((6, 6))  # and six rows that are not
    for tol in (1e-3, 1e-8):
        U, V = cross_approximation(lambda i: B[i], lambda j: B[:, j], m, n, tol)
        assert np.linalg.norm(B - U @ V.T) < tol * np.linalg.norm(B)  # measured 1e-4 to 3e-4 of it, with 11 and 14 crosses
        assert U.shape[1] <= 20
    # three rows in three thousand that are large, as where a cut follows a winding and few rows touch it. (This
    # block is resolved with or without the audit of the heaviest rows; the case that needed it is the 40-turn coil
    # bisected by turns, PERFORMANCE.md, too large for a unit test.)
    m2 = 3000
    x2 = np.linspace(0.0, 1.0, m2)
    B2 = 1.0 / (x2[:, None] - y[None, :]) ** 2
    B2[1500:1503] += 30.0 * rng.standard_normal((3, n))
    U, V = cross_approximation(lambda i: B2[i], lambda j: B2[:, j], m2, n, 1e-4)
    assert np.linalg.norm(B2 - U @ V.T) < 1e-4 * np.linalg.norm(B2)
    U, V = cross_approximation(lambda i: np.zeros(n), lambda j: np.zeros(m), m, n, 1e-6)
    assert U.shape[1] == 0  # a block that vanishes
    F = rng.standard_normal((20, 20))  # not of low rank at all: returned in full, not cut off
    U, V = cross_approximation(lambda i: F[i], lambda j: F[:, j], 20, 20, 1e-10)
    assert np.linalg.norm(F - U @ V.T) < 1e-8 * np.linalg.norm(F)


def test_a_saddle_point_needs_its_pairs_kept_together():
    """Two unknowns per node of a chain: u with a kernel that is small beside its coupling to p, p with a
    negative diagonal and none of the kernel: the shape of a current potential and the voltage of a contact.
    Bisected with each node's two unknowns in one cluster, the solve has the accuracy of the compression. With
    the pairs torn apart a diagonal block holds some u without their p and is nearly singular beside its
    coupling, and the Woodbury recursion loses digits: six here, and on the 3D no-insulation coil 1e-2 was left
    of 1e-9."""
    n = 400
    x = np.arange(n) / n
    Ku = 1e-6 * (-np.log(np.abs(x[:, None] - x[None, :]) + 0.3 / n))
    G = sp.diags([np.full(n - 1, -1.0), np.full(n, 2.1), np.full(n - 1, -1.0)], [-1, 0, 1])  # u_i with p_i and its neighbours
    S = sp.bmat([[None, G], [G.T, -0.5 * sp.identity(n)]]).tocsr()
    X = np.concatenate([x, x])[:, None]
    A = S.toarray()
    A[:n, :n] += Ku

    def block(I, J):
        out = np.zeros((len(I), len(J)))
        iu, ju = I < n, J < n
        out[np.ix_(iu, ju)] = Ku[np.ix_(I[iu], J[ju])]
        return out

    v = np.random.default_rng(0).standard_normal(2 * n)
    xe = np.linalg.solve(A, v)
    err = {}
    for name, groups, Xn in (("together", np.concatenate([np.arange(n), np.arange(n)]), X), ("apart", None, np.concatenate([x, x + 2.0])[:, None])):
        inv = Hodlr(Xn, block, leaf=32, tol=1e-9, groups=groups).factor(1.0, S)
        err[name] = np.linalg.norm(inv.solve(v) - xe) / np.linalg.norm(xe)
    assert err["together"] < 1e-9  # measured 4e-13
    assert err["apart"] > 1000.0 * err["together"]  # measured 2e-6: the reason the option exists


@pytest.mark.parametrize("shape", [(599, 348), (348, 599), (1062, 769), (40, 40), (700, 1), (5, 9)])
def test_the_factorisation_used_for_truncation(shape):
    """``_qr`` and its compiled twin: A = Q R with orthonormal Q, on the shapes the truncation meets (tall, wide,
    square, one column), graded over eight decades as the crosses of a block are. To 1e-12 (measured 5e-15: backward
    stable Householder, so a few units of round-off times the size).

    The first three shapes are ones on which the unpivoted routine (LAPACK's dgeqrf, what ``numpy.linalg.qr`` calls)
    wrote outside its buffers in Apple's Accelerate on macOS 26.5: the reason these two exist. That cannot be seen
    from a result (the factors came back right and the process failed later), so it is not what is asserted here."""
    from rebco_ai.linalg.hodlr import _qr, _qr_compiled

    m, n = shape
    A = np.random.default_rng(0).standard_normal((m, n)) @ np.diag(np.logspace(0, -8, n))
    for f in (_qr, _qr_compiled):
        Q, R = f(A)
        assert Q.shape == (m, min(m, n)) and R.shape == (min(m, n), n)
        assert np.abs(Q @ R - A).max() < 1e-12
        assert np.abs(Q.T @ Q - np.eye(min(m, n))).max() < 1e-12


@nb.njit
def _dense_prep(data, rows, cols):
    return 0


@nb.njit
def _dense_row(data, ctx, rows, cols, i, out):
    for j in range(len(cols)):
        out[j] = data[0][rows[i], cols[j]]


@nb.njit
def _dense_col(data, ctx, rows, cols, j, out):
    for i in range(len(rows)):
        out[i] = data[0][rows[i], cols[j]]


@pytest.mark.parametrize("tol", [1e-3, 1e-7])
def test_the_compiled_compression_against_a_dense_solve(tol):
    """The blocks compressed by the compiled cross approximation (``Hodlr(kernel=)``: what the models use, where
    the set-up time was) instead of one cross at a time through Python: the same accuracy against LAPACK
    (measured 0.9 times the tolerance for the product, 0.5 for the solve), and the same factors whether the blocks are
    done one after the other or in threads."""
    X, K, S = log_kernel()
    block = lambda I, J: K[np.ix_(I, J)]
    kernel = (_dense_prep, _dense_row, _dense_col, (K,))
    h1 = Hodlr(X, block, leaf=32, tol=tol, kernel=kernel)
    h2 = Hodlr(X, block, leaf=32, tol=tol, kernel=kernel, threads=3)
    assert all(np.array_equal(a, b) for a, b in zip(h1.U, h2.U, strict=True))
    v = np.random.default_rng(0).standard_normal((len(X), 2))
    assert np.linalg.norm(h1.apply(v) - K @ v) < 3.0 * tol * np.linalg.norm(K @ v)
    xe = np.linalg.solve(0.7 * K + S.toarray(), v)
    assert np.linalg.norm(h2.factor(0.7, S).solve(v) - xe) < 5.0 * tol * np.linalg.norm(xe)
    py = Hodlr(X, block, leaf=32, tol=tol)  # through Python: other crosses (another random sequence), the same ranks to a few
    assert abs(int(h1.ranks.sum()) - int(py.ranks.sum())) <= 0.05 * py.ranks.sum()


# ------------------------------------------------------------------------------------------ in the 2D model
COMP = dict(tol=1e-10, leaf=32)
HLU = dict(COMP, pc="hlu", pc_tol=1e-6, pc_leaf=32)
KIM = PowerLaw(KcKim(Jc0=1e11, B0=0.1), n=25.0)


def model2d(metric, compress, kind, ne=12, npan=10, law=None):
    """Ten short tapes (``test_em2d_compress.py``): along the axis of a solenoid, or a Cartesian stack."""
    law = law or PowerLaw(KcConst(2e5), n=25.0)
    if metric == "axi":
        sh = [Sheet((1.0 + k * 12.5e-3, 0.11 + k * 2e-4), (1.0 + k * 12.5e-3 + 6e-3, 0.11 + k * 2e-4), law, group=k, ne=ne) for k in range(npan)]
    else:
        sh = [Sheet((3e-3, 5e-3 + k * 4e-4), (7e-3, 5e-3 + k * 4e-4), law, group=k, ne=ne) for k in range(npan)]
    images = dict(none=Images, mirror=Images.half_even_x, quarter=Images.quarter_odd)[kind]()
    m = Model2D(sh, [dict(circuit=0, weight=1.0)] * npan, metric=metric, images=images, compress=compress)
    if compress is None:
        m.linear = "direct"
    return m


def ramp(m, I=400.0):
    return m.run(lambda t: np.array([I * min(t, 1.0)]), 1.5, record=[1.5], dt_max=0.05, dt_plateau=(0.05, 1.2), scheme="euler")[-1]


@pytest.mark.parametrize("metric,kind,law", [("axi", "mirror", None), ("cart", "quarter", None), ("cart", "none", KIM)])
def test_a_2d_run_with_the_hierarchical_preconditioner_matches_the_direct_solve(metric, kind, law):
    """Same equations, another preconditioner: the trajectory is the dense direct path's to what Newton's
    tolerance leaves (1e-6 of the state's scale, as for the default preconditioner in ``test_em2d_compress.py``),
    with the same steps. With a field-dependent Kc the Jacobian term it adds is not in the preconditioner."""
    a, b = model2d(metric, None, kind, law=law), model2d(metric, HLU, kind, law=law)
    ra, rb = ramp(a, 300.0 if law else 400.0), ramp(b, 300.0 if law else 400.0)
    assert a.nsteps == b.nsteps and b.nrej == 0
    assert np.abs(rb["x"] - ra["x"]).max() < 1e-6 * np.abs(ra["x"]).max()
    for k in ("Q", "Qtr", "W"):
        assert rb[k] == pytest.approx(ra[k], rel=1e-6)
    st = b.stats
    assert st["gmres_failures"] == 0 and b._hodlr is not None and b.pc == "hlu"
    # measured: 0.9 and 1.4 iterations per Newton system with a constant Kc (65 for 76 systems, 160 for 117), 3.8
    # with Kc(B) (404 for 107). On meshes this small a factorisation costs less than one iteration, so the model
    # ends up making a new one for nearly every system (63, 116 and 106 of them).
    assert st["gmres"] <= (6 if law else 3) * st["linear_solves"]
    assert b._hlu_eager and st["sparse_factorisations"] <= st["linear_solves"]


def test_the_iteration_count_does_not_grow_with_the_mesh():
    """What the factorisation is for. A Cartesian stack with its images at 120 and at 960 unknowns, every Newton
    system with a new preconditioner (so that what is counted is the preconditioner and not how long it is
    kept). With the near field alone the count grows like the square root of the number of unknowns (measured
    2.5 and 7.3 iterations per system: 2.9 times for 8 times the unknowns); with the whole operator factorised
    it stays where it is (1.4 and 1.7 at pc_tol = 1e-6)."""
    its = {}
    for pc, comp in (("hlu", HLU), ("near", COMP)):
        for ne, npan in ((12, 10), (48, 20)):
            m = model2d("cart", comp, "quarter", ne=ne, npan=npan)
            m.krylov_compressed.update(always=True, sheet_modes=False)
            ramp(m)
            assert m.stats["gmres_failures"] == 0
            its[pc, m.N] = m.stats["gmres"] / m.stats["linear_solves"]
    assert its["hlu", 960] < 2.5 and its["hlu", 960] < 1.5 * its["hlu", 120]
    assert its["near", 960] > 2.0 * its["near", 120] and its["near", 960] > 3.0 * its["hlu", 960]


def test_a_circuit_run_with_the_hierarchical_preconditioner():
    """A no-insulation pancake, every turn a circuit: the group rows and the circuit border are eliminated by a
    dense Schur complement around the factorisation, at the tolerance a circuit needs (1e-10)."""
    nt, w = 6, 4e-3
    r = 0.02 + np.arange(nt) * 0.15e-3
    R = turn_contact_resistance(1e-8, w, 2 * np.pi * r)
    out = []
    for comp in (None, dict(tol=1e-10, leaf=16, pc="hlu", pc_tol=1e-6, pc_leaf=16)):
        sh = [Sheet((0.2e-3, r[j]), (0.2e-3 + w, r[j]), KIM, group=j, ne=12, grade=0.5) for j in range(nt)]
        m = Model2D(sh, [dict(circuit=j, weight=1.0) for j in range(nt)], images=Images.half_even_x(), metric="axi", compress=comp)
        if comp is None:
            m.linear = "direct"
        net = TurnLadder(m.nc, range(nt), R, mult=2, I_T=lambda t: 200.0 * min(t / 2.0, 1.0))
        out.append((m.run_circuit(net, 3.0, dt0=0.02, growth=1.3, dt_max=0.25, record_all=True, scheme="euler"), m))
    (sa, _), (sb, b) = out
    assert len(sa) == len(sb) and b.stats["gmres_failures"] == 0
    for p, q in zip(sa, sb, strict=True):
        assert np.abs(p["I"] - q["I"]).max() < 1e-6 * 200.0  # as the default preconditioner is held to
        assert np.abs(p["x"] - q["x"]).max() < 1e-6 * np.abs(sa[-1]["x"]).max()


def test_the_option_is_checked():
    with pytest.raises(ValueError, match="'near' or 'hlu'"):
        model2d("cart", dict(COMP, pc="ilu"), "none")
    assert model2d("cart", dict(COMP, pc="near"), "none").pc is None  # the near-field LU, by its name


def test_the_default_follows_the_size(monkeypatch):
    """D31: with ``compress=`` and no ``pc``, the hierarchical factorisation from ``PC_HLU_FROM`` unknowns (10 000:
    where it was measured to win) and the near-field LU below; a ``pc`` that is given is kept either way. The
    threshold is lowered here to the size of a test model."""
    assert em2d_model.PC_HLU_FROM == 10000
    assert model2d("cart", COMP, "none").pc is None and model2d("cart", None, "none").pc is None  # 120 unknowns; dense
    monkeypatch.setattr(em2d_model, "PC_HLU_FROM", 100)
    m = model2d("cart", COMP, "quarter")
    assert m.pc == "hlu"
    assert model2d("cart", dict(COMP, pc="near"), "none").pc is None and model2d("cart", None, "none").pc is None
    r, rd = ramp(m), ramp(model2d("cart", None, "quarter"))
    assert m._hodlr is not None and m.stats["gmres_failures"] == 0
    assert rd["Qtr"] == pytest.approx(r["Qtr"], rel=1e-5)  # pc_tol at its default 1e-3: still the same run (Newton's tolerance)


def test_the_run_report_names_the_preconditioner(tmp_path):
    m = model2d("cart", HLU, "quarter")
    with RunReport("hlu", purpose="unit test", path=tmp_path / "r.html") as rep:
        m.run(lambda t: np.array([400.0 * min(t, 1.0)]), 0.2, record=[0.2], dt_max=0.05, scheme="euler", report=rep)
    comp = rep.rec["solver"]["compression"]
    assert comp["preconditioner"] == "hlu" and "hierarchical factorisation" in comp["linear_solver"]
    assert rep.rec["counters"]["hlu_factor_s"] > 0.0 and rep.rec["counters"]["gmres_failures"] == 0


# ------------------------------------------------------------------------------------------ in the 3D model
def test_a_3d_run_with_the_hierarchical_preconditioner_matches_the_dense_path():
    """A strip in a ramped field (``test_em3d_compress.py``): the dense path's result to 2e-7, as the default
    preconditioner is held to, in fewer iterations per Newton system than the near-field factorisation needs."""
    xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, 13))
    law = PowerLaw(KcConst(1.0), n=25.0, Ec=MU0)
    B = lambda t: np.array([0.0, 0.0, MU0 * 2.0 * min(t, 0.3)])
    out = {}
    for name, comp in (("dense", None), ("near", dict(tol=1e-8)), ("hlu", dict(tol=1e-8, pc="hlu", pc_tol=1e-6, pc_leaf=32))):
        m = Model3D(rect_mesh(xe, np.linspace(-4.0, 4.0, 33)), law, compress=comp)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a GMRES failure warns
            out[name] = (m.run(B, 0.4, breakpoints=[0.3], record=[0.3, 0.4], dt_max=0.02, scheme="euler"), m)
    (dense, md), (hlu, mh), mn = out["dense"], out["hlu"], out["near"][1]
    assert mh.nsteps == md.nsteps and mh.nrej == 0 and mh.stats["gmres_failures"] == 0 and mh._hodlr is not None
    for a, b in zip(dense, hlu, strict=True):
        np.testing.assert_allclose(b["T"], a["T"], rtol=0, atol=2e-7 * np.abs(a["T"]).max())  # measured 1e-9
        assert b["Qtr"] == pytest.approx(a["Qtr"], rel=1e-7) and b["W"] == pytest.approx(a["W"], rel=1e-7)
    assert mh.stats["gmres"] < 0.7 * mn.stats["gmres"]  # measured 305 against 646, for 91 and 92 Newton systems
