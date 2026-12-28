"""The compressed path of the 3D model (``Model3D(compress=...)``): the inductance as an H-matrix far field plus
an exact sparse near field, Newton systems by GMRES with a sparse factorisation of the near field.

The reference is the dense path of the same model, which is tested against a closed form, the 2D solvers and
the research code in ``test_em3d_model.py``. Tolerances: the operator to a few times its ACA tolerance; a run
to the same, since the two paths solve the same equations to the Newton tolerance.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import MU0, Model3D, annulus_mesh, operators, rect_mesh
from rebco_ai.em3d.compressed import CompressedInductance
from rebco_ai.linalg.hmat_point import mirror_images, periodic_images
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.post.report import RunReport

BEND = lambda p: np.column_stack([p[:, 0], np.sin(p[:, 1] / 2.0) * 2.0, 2.0 * (1.0 - np.cos(p[:, 1] / 2.0)) + 0.1 * p[:, 0]])
LAW = PowerLaw(KcConst(1.0), n=25.0, Ec=MU0)
CASES = {
    "bent strip": (lambda: rect_mesh(np.linspace(-1, 1, 13), np.linspace(-3, 3, 37), transform=BEND), None),
    "periodic strip": (lambda: rect_mesh(np.linspace(-1, 1, 13), np.linspace(0, 6, 37), periodic=True), periodic_images(6.0, 2, axis=1)),
    "mirrored strip": (lambda: rect_mesh(np.linspace(0.2, 2.2, 13), np.linspace(-3, 3, 37)), mirror_images("x", signs=[1.0])),
}


@pytest.mark.parametrize("name", list(CASES))
def test_operator_against_the_dense_matrix(name):
    make, imgs = CASES[name]
    mesh, img = make(), operators.Images(imgs)
    Md = operators.inductance_dense(mesh, operators.laplace_dense(mesh, img))
    C = CompressedInductance(mesh, img, tol=1e-8)
    v = np.random.default_rng(0).normal(size=mesh.N)
    assert np.linalg.norm(C.apply(v) - Md @ v) < 5e-8 * np.linalg.norm(Md @ v)  # measured 2e-9 to 5e-9
    loose = CompressedInductance(mesh, img, tol=1e-4)
    assert 1e-7 < np.linalg.norm(loose.apply(v) - Md @ v) / np.linalg.norm(Md @ v) < 1e-3
    # the near field alone, as the preconditioner sees it: positive definite, and close enough to M that the
    # preconditioned operator's spectrum lies in a narrow band (measured 0.91 to 3.1 with the shifted kernel)
    Q = mesh.Q
    Mf = np.asarray(Q.T @ (Q.T @ Md).T)[: mesh.nfree, : mesh.nfree]
    for shift in (True, False):
        Mn = (Q.T @ C.near_matrix(2.0, shift) @ Q).toarray()[: mesh.nfree, : mesh.nfree]
        assert np.linalg.eigvalsh(0.5 * (Mn + Mn.T)).min() > 0.0
        w = np.linalg.eigvals(np.linalg.solve(Mn, Mf)).real
        assert 0.5 < w.min() and w.max() < 4.0
    assert np.count_nonzero(Mn) < 0.5 * Mn.size and C.info()["triangles"] == mesh.Ne
    with pytest.raises(ValueError, match="kept up to pc_store"):
        C.near_matrix(3.0)


@pytest.mark.parametrize("scheme", ["euler", "bdf2"])
def test_field_ramp_matches_the_dense_path(scheme):
    xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, 13))
    B = lambda t: np.array([0.0, 0.0, MU0 * 2.0 * min(t, 0.3)])
    out = {}
    for comp in (None, dict(tol=1e-8)):
        m = Model3D(rect_mesh(xe, np.linspace(-4.0, 4.0, 33)), LAW, compress=comp)
        out[comp is None] = (m.run(B, 0.4, breakpoints=[0.3], record=[0.3, 0.4], dt_max=0.02, scheme=scheme), m)
    (dense, md), (comp, mc) = out[True], out[False]
    assert mc.compressed and not md.compressed and mc.nsteps == md.nsteps and mc.nrej == 0
    for a, b in zip(dense, comp, strict=True):
        np.testing.assert_allclose(b["T"], a["T"], rtol=0, atol=2e-7 * np.abs(a["T"]).max())  # measured 3e-9
        assert b["Qtr"] == pytest.approx(a["Qtr"], rel=1e-7) and b["W"] == pytest.approx(a["W"], rel=1e-7)
        np.testing.assert_allclose(b["m"], a["m"], rtol=0, atol=1e-7 * np.abs(a["m"]).max())
    if scheme == "euler":
        assert comp[-1]["Wext"] == pytest.approx(comp[-1]["Q"] + comp[-1]["W"] + comp[-1]["Dnum"], rel=1e-7)
    st = mc.stats
    # the linear systems are solved only as accurately as the Newton residual deserves (Eisenstat-Walker), which
    # costs a few Newton iterations (142 against 136) and saves half of the GMRES iterations
    assert st["gmres_failures"] == 0 and st["newton"] <= 1.15 * md.stats["newton"]
    assert st["gmres"] < 12 * st["newton"] and st["factorisations"] < 0.2 * st["newton"]  # measured: 6 to 8 iterations per system
    if scheme == "euler":
        # the far field through the batched product (a GPU's, with numpy in cupy's place): the same run
        mb = Model3D(rect_mesh(xe, np.linspace(-4.0, 4.0, 33)), LAW, compress=dict(tol=1e-8, device="batched"))
        ob = mb.run(B, 0.4, breakpoints=[0.3], record=[0.3, 0.4], dt_max=0.02, scheme=scheme)
        assert mb.cop.info()["kernels"][0]["device"] == "batched" and mb.nsteps == mc.nsteps
        assert ob[-1]["Qtr"] == pytest.approx(comp[-1]["Qtr"], rel=1e-9) and mb.stats["gmres"] == st["gmres"]
        with pytest.raises(ValueError, match="device is None"):
            Model3D(rect_mesh(xe, np.linspace(-4.0, 4.0, 9)), LAW, compress=dict(device="cuda"))


def test_transport_current_holes_and_regions_on_the_compressed_path(tmp_path):
    """An endless strip with a transport current (images, a terminal), and a normal-conducting ring (a hole):
    the compressed path against the dense one; and the report says what was compressed."""
    L, a, Kc = 2.0, 1.0, 1.0
    cur = lambda t: np.array([0.7 * 2 * a * Kc * min(t, 1.0)])
    res = []
    for comp in (None, {}):
        m = Model3D(rect_mesh(np.linspace(-a, a, 13), np.linspace(0.0, L, 9), periodic=True), LAW, images=periodic_images(L, 6, axis=1), compress=comp)
        res.append(m.run(None, 1.0, record=[1.0], dt_max=0.05, currents=cur, scheme="euler")[-1])
    assert res[1]["Q"] == pytest.approx(res[0]["Q"], rel=1e-5) and res[1]["V"][0] == pytest.approx(res[0]["V"][0], rel=1e-5)
    assert res[1]["Wsrc"] == pytest.approx(res[1]["Q"] + res[1]["W"] + res[1]["Dnum"], rel=1e-6)
    ring = []
    for comp in (None, {}):
        m = Model3D(annulus_mesh(0.02, 0.03, nr=6, nt=36), Ohmic(1e-5), compress=comp)
        with RunReport("em3d_compress_test", purpose="a ring", path=tmp_path / f"ring{comp is None}.html") as rep:
            ring.append(m.run(lambda t: np.array([0.0, 0.0, min(t, 1e-3)]), 2e-3, breakpoints=[1e-3], record=[2e-3], dt_max=1e-4, scheme="bdf2", report=rep)[-1])
        assert (rep.rec["solver"]["compression"] is None) == (comp is None)
    assert m.hole_currents(ring[1]["x"])[0] == pytest.approx(m.hole_currents(ring[0]["x"])[0], rel=1e-5)
    assert "sparse LU of the near field" in rep.rec["solver"]["linear_solver"] and rep.rec["counters"]["gmres"] > 0
    with pytest.raises(ValueError, match="unknown compress option"):
        Model3D(annulus_mesh(0.02, 0.03, nr=2, nt=12), Ohmic(1e-5), compress=dict(rank=3))


@pytest.mark.parametrize("name", list(CASES))
def test_near_part_built_by_row_ranges_is_the_one_built_at_once(name):
    """The exact near part is assembled a range of triangles at a time (0.47.0: all at once it took 250 bytes
    per pair, 7 GB on a wound stack of 19 200 triangles). Whatever the range, it is the matrix that the pairs
    of ``operators.near_field`` make: sum over images of weight x (exact - point value), the self terms on the
    diagonal, symmetric part; and the pairs kept for the preconditioner are the same."""
    make, imgs = CASES[name]
    mesh, img = make(), operators.Images(imgs)
    nf = operators.near_field(mesh, img)
    by_rows = operators.NearField(mesh, img)
    parts = [by_rows.rows(a, min(mesh.Ne, a + 97)) for a in range(0, mesh.Ne, 97)]
    for m in range(img.n):
        for k in range(5):
            np.testing.assert_array_equal(np.concatenate([p[m][k] for p in parts]), nf[m][k])
    sv = operators.self_terms(mesh, "exact")
    for chunk in (2000, 50):
        C = CompressedInductance(mesh, img, tol=1e-6, chunk=chunk)
        for c in C.comps:
            ref = sum(sp.coo_matrix((img.W[c, m] * (x[2] - x[3]), (x[0], x[1])), shape=(mesh.Ne, mesh.Ne)).tocsr() for m, x in enumerate(nf))
            ref = ref + sp.diags(img.W[c, img.idm] * sv)
            ref = 0.5 * (ref + ref.T)
            assert abs(C.C[c] - ref).max() < 1e-13 * abs(ref).max() and abs(C.C[c] - C.C[c].T).max() < 1e-15 * abs(ref).max()
        assert C.n_near == sum(len(x[0]) for x in nf)
        for m, x in enumerate(nf):
            k = x[4] < C.pc_store * np.maximum(mesh.diam[x[0]], mesh.diam[x[1]])
            np.testing.assert_array_equal(C.pairs[m][0], x[0][k])
            np.testing.assert_array_equal(C.pairs[m][2], x[2][k])


@pytest.mark.parametrize("name", list(CASES))
def test_far_points_in_the_inductance(name):
    """``far_points``: an ordinary triangle as 6 quadrature points in the far field of the inductance (0.73.0), so
    that the exact near part can end at 1 or 2 longest edges instead of 4. The reference is the dense operator
    with EVERY pair integrated (near_factor 1000), not the dense operator of the model, which has the same point
    far field as the compressed one. Relative error of a product with a random state, measured on these cases:
    the default (one point, 4 edges) 2.4e-4 to 3.0e-4, with 152 to 157 near pairs per triangle; 6 points at 1
    edge 1.1e-4 with 12 to 13 pairs; 6 points at 2 edges 5.7e-7 with 42 to 44; one point at 1 edge 1.8e-2."""
    make, imgs = CASES[name]
    mesh, img = make(), operators.Images(imgs)
    Md = operators.inductance_dense(mesh, operators.laplace_dense(mesh, img, near_factor=1e3))
    v = np.random.default_rng(0).normal(size=mesh.N)
    ref = Md @ v
    err = lambda C: np.linalg.norm(C.apply(v) - ref) / np.linalg.norm(ref)
    default = CompressedInductance(mesh, img, tol=1e-8)
    one, two = CompressedInductance(mesh, img, tol=1e-8, far_points=6, near_factor=1.0), CompressedInductance(mesh, img, tol=1e-8, far_points=6, near_factor=2.0)
    assert 1e-4 < err(default) < 5e-4  # the point far field's own level: not a tolerance of the compression
    assert err(one) < 3e-4 and one.n_near < 0.1 * default.n_near
    assert err(two) < 5e-6 and two.n_near < 0.3 * default.n_near
    assert err(CompressedInductance(mesh, img, tol=1e-8, near_factor=1.0)) > 5e-3
    assert one.far_points == 6 and default.far_points == 1
    with pytest.raises(ValueError, match="far_points"):
        CompressedInductance(mesh, img, far_points=4)


def test_model_with_far_points_in_inductance_and_field():
    """A field ramp on a strip with ``compress=dict(far_points=6)``, ``near_factor=1`` and the same for the field
    of Kc(B) is not asked for here (constant Kc): loss, energy and moment against the dense model, whose far field
    is one point beyond 4 edges. The two differ by the point far field's error, 3e-4 of the operator: asked 2e-3,
    measured -2.8e-4 in the loss and +1.8e-4 in the energy (with 6 points at 2 edges the same to 2e-5: it is the
    dense model that is off). No GMRES failure, and no more Newton iterations than 1.15 times the dense run's.
    With a volume conductor the option is refused."""
    xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, 13))
    B = lambda t: np.array([0.0, 0.0, MU0 * 2.0 * min(t, 0.3)])
    md = Model3D(rect_mesh(xe, np.linspace(-4.0, 4.0, 33)), LAW)
    dense = md.run(B, 0.4, breakpoints=[0.3], record=[0.4], dt_max=0.02)[-1]
    mc = Model3D(rect_mesh(xe, np.linspace(-4.0, 4.0, 33)), LAW, compress=dict(tol=1e-8, far_points=6), near_factor=1.0)
    comp = mc.run(B, 0.4, breakpoints=[0.3], record=[0.4], dt_max=0.02)[-1]
    assert mc.cop.far_points == 6 and mc.cop.n_near < 0.15 * 154 * mc.mesh.Ne
    assert comp["Qtr"] == pytest.approx(dense["Qtr"], rel=2e-3) and comp["W"] == pytest.approx(dense["W"], rel=2e-3)
    np.testing.assert_allclose(comp["m"], dense["m"], rtol=0, atol=2e-3 * np.abs(dense["m"]).max())
    assert mc.stats["gmres_failures"] == 0 and mc.stats["newton"] <= 1.15 * md.stats["newton"]


def test_build_of_the_near_part_symmetrises_in_place_and_reports_its_memory():
    """0.80.0. The sparse correction of every kernel is made symmetric by giving each entry and its transpose
    their mean, in place (until 0.79.0 through a permutation of all entries, 20 bytes per pair beside the 12 that
    are kept). Checked: the routine against (C + C^T) / 2 of scipy on a random matrix with a symmetric pattern, to
    rounding; a pattern that is not symmetric is recognised; and the operator's corrections are symmetric.
    ``info()["peak_rss_mb"]`` gives the process's memory high-water mark after each stage of the build, rising."""
    import scipy.sparse as sp

    from rebco_ai.em3d.compressed import _join, _symmetric_pattern, _symmetrise_csr

    rng = np.random.default_rng(1)
    A = sp.random(300, 300, density=0.05, random_state=3, format="csr")
    P = (A + A.T).tocsr()  # a symmetric pattern
    P.data = rng.normal(size=P.nnz)  # with values that are not symmetric
    P.sort_indices()
    ref = (0.5 * (P + P.T)).tocsr()
    ref.sort_indices()
    assert _symmetric_pattern(P.indptr, P.indices) and _symmetrise_csr(P.indptr, P.indices, P.data) == 0
    assert np.array_equal(P.indices, ref.indices) and np.allclose(P.data, ref.data, rtol=1e-15, atol=0.0)
    U = sp.triu(A, k=1).tocsr()
    U.sort_indices()
    assert U.nnz > 0 and not _symmetric_pattern(U.indptr, U.indices)
    chunks = [np.arange(3), np.arange(3, 7), np.zeros(0, int)]
    assert np.array_equal(_join(chunks), np.arange(7)) and chunks == [] and len(_join([], np.int32)) == 0
    make, imgs = CASES["periodic strip"]
    C = CompressedInductance(make(), operators.Images(imgs), tol=1e-6)
    for Cc, _, _ in C.group.values():
        assert abs(Cc - Cc.T).max() == 0.0
    rss = list(C.info()["peak_rss_mb"].values())
    assert len(rss) == 4 and rss == sorted(rss) and rss[0] > 10 and C.info()["preconditioner_pairs"] > 0


def test_near_matrix_block_by_block_is_the_matrix_made_whole():
    """0.81.0: ``near_matrix`` sends the kept pairs through the products with the maps to the unknowns a block at
    a time and takes the symmetric part afterwards, where it formed the whole pair matrix first. Against that
    construction written out here with scipy (sum over the images, symmetric part, self terms, two products):
    1e-13 of the largest entry (measured 4e-16), with periodic images, with and without the shift. Not covered
    by this test: several blocks (the strip's pairs fit in one) and a sector's rotated images, whose cross terms
    between components were compared with the old routine by hand at the change (the same 2e-16)."""
    import scipy.sparse as sp

    make, imgs = CASES["periodic strip"]
    mesh, img = make(), operators.Images(imgs)
    C = CompressedInductance(mesh, img, tol=1e-6)
    Ne, A, diam = mesh.Ne, mesh.area, mesh.diam
    for pcf, shift in ((2.0, True), (1.0, False)):
        ref = sp.csr_matrix((mesh.N, mesh.N))
        for _C, _H, cs in C.group.values():
            Pn = sp.csr_matrix((Ne, Ne))
            for m, (I, J, ex, d) in enumerate(C.pairs):
                rc = pcf * np.maximum(diam[I], diam[J])
                k = d < rc
                Pn = Pn + sp.coo_matrix((img.W[cs[0], m] * (ex[k] - (A[I[k]] * A[J[k]] / rc[k] if shift else 0.0)), (I[k], J[k])), shape=(Ne, Ne)).tocsr()
            Pn = Pn + sp.diags(img.W[cs[0], img.idm] * (C.selfv - (A * A / (pcf * diam) if shift else 0.0)))
            Pn = 0.5 * (Pn + Pn.T)
            for c in cs:
                ref = ref + C.WcT[c] @ Pn @ C.Wc[c]
        ref = MU0 / (4.0 * np.pi) * ref
        got = C.near_matrix(pcf, shift)
        assert abs(got - ref).max() < 1e-13 * abs(ref).max()


def test_near_matrix_times_a_dense_array_is_one_function():
    """``compressed.near_times``: scipy's product below ``CSR_PAR_MIN_NNZ`` entries, the parallel one above; the
    same numbers either way. (The switch stood in four places until 0.122.10.)"""
    import scipy.sparse as sp

    from rebco_ai.em3d import compressed as cp

    rng = np.random.default_rng(0)
    C = sp.random(300, 300, density=0.05, random_state=rng, format="csr")
    X = rng.standard_normal((300, 3))
    small = cp.near_times(C, X)
    old, cp.CSR_PAR_MIN_NNZ = cp.CSR_PAR_MIN_NNZ, 0
    try:
        big = cp.near_times(C, X)
    finally:
        cp.CSR_PAR_MIN_NNZ = old
    assert np.allclose(small, C @ X, rtol=0, atol=1e-13) and np.allclose(big, small, rtol=0, atol=1e-13)
