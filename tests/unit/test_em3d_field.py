"""The field of the sheet currents (``em3d.field.SheetField``, ``kernels.tri3d.potential_gradient``) and Kc(B)
with it in ``Model3D``.

References: the closed-form potential of a triangle differentiated numerically; the sum of the exact fields of
ALL triangles (no tree, no point sources); the closed-form field of an endless strip with a uniform current; the
2D solver for a strip with a Kim law in its own field. Tolerances are stated with the measured values.
"""

import warnings

import numpy as np
import pytest

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.em3d.field import SheetField
from rebco_ai.em3d.operators import Images
from rebco_ai.kernels import tri3d
from rebco_ai.linalg.hmat_point import mirror_images, periodic_images
from rebco_ai.materials.critical_current import KcKim

XE, YE = np.sin(0.5 * np.pi * np.linspace(-1, 1, 13)), np.linspace(-3.0, 3.0, 31)
BEND = lambda p: np.column_stack([p[:, 0], np.sin(p[:, 1] / 2.0) * 2.0, 2.0 * (1.0 - np.cos(p[:, 1] / 2.0)) + 0.1 * p[:, 0]])
CASES = {
    "flat": (lambda: rect_mesh(XE, YE), None),
    "bent": (lambda: rect_mesh(XE, YE, transform=BEND), None),
    # two sheets 0.06 apart with opposite currents, triangles 0.2 long: closer than their own size
    "close_pair": (lambda: rect_mesh(XE, YE, transform=lambda p: p + np.array([0.0, 0.0, 0.03])), mirror_images("z", signs=[-1.0])),
    "periodic": (lambda: rect_mesh(XE, YE), periodic_images(6.0, 2, axis=1)),
}


def smooth_current(mesh):
    T = np.cos(0.5 * np.pi * mesh.p[:, 0]) * (1.0 + 0.3 * np.sin(mesh.p[:, 1]))
    return mesh.current_density(T)


def exact_all_pairs(mesh, images, K):
    """B at the centroids as the sum of the exact field of every triangle of every image."""
    img, v = Images(images), [mesh.p[mesh.t[:, k]] for k in range(3)]
    B = np.zeros((mesh.Ne, 3))
    I, J = np.divmod(np.arange(mesh.Ne**2), mesh.Ne)
    for m in range(img.n):
        g = tri3d.potential_gradient(mesh.cent[I], *(vk[J] @ img.R[m].T + img.t[m] for vk in v), on_triangle=(I == J) if m == img.idm else None)
        con = -np.cross(K[J] * img.W[:, m][None, :], g)
        for k in range(3):
            B[:, k] += np.bincount(I, weights=con[:, k], minlength=mesh.Ne)
    return MU0 / (4.0 * np.pi) * B


def test_gradient_of_the_triangle_potential():
    rng = np.random.default_rng(1)
    a, b, c = rng.normal(size=(3, 100, 3))
    x = (a + b + c) / 3.0 + rng.normal(size=(100, 3)) * rng.uniform(0.05, 3.0, 100)[:, None]
    g = tri3d.potential_gradient(x, a, b, c)
    h, fd = 1e-6, np.zeros((100, 3))
    for i in range(100):
        v = np.array([a[i], b[i], c[i]])
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            fd[i, k] = (tri3d.tri_potential(x[i] + e, v) - tri3d.tri_potential(x[i] - e, v)) / (2.0 * h)
    assert np.max(np.linalg.norm(g - fd, axis=1) / np.linalg.norm(g, axis=1)) < 1e-5  # the difference quotient's error; measured 3e-7
    # on the triangle: the mean of the two faces, whose normal parts differ by 4 pi (the tangential field jumps by mu0 K)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None]
    cen = (a + b + c) / 3.0
    up, dn = tri3d.potential_gradient(cen + 1e-9 * n, a, b, c), tri3d.potential_gradient(cen - 1e-9 * n, a, b, c)
    pv = tri3d.potential_gradient(cen, a, b, c, on_triangle=np.ones(100, bool))
    np.testing.assert_allclose(pv, 0.5 * (up + dn), atol=1e-6)
    np.testing.assert_allclose(np.einsum("ij,ij->i", dn - up, n), 4.0 * np.pi, rtol=1e-6)


@pytest.mark.parametrize("name", list(CASES))
def test_field_at_the_centroids_against_all_pairs_exact(name):
    """Measured largest error over the largest field: flat 2.0e-4, close pair 3.3e-4, periodic 2.7e-4 (the
    point sources beyond 4 sizes and the tree at an opening of 0.1, in about equal parts). Without the exact
    near part 33 to 42 %."""
    make, images = CASES[name]
    mesh = make()
    K = smooth_current(mesh)
    ref = exact_all_pairs(mesh, images, K)
    scale = np.abs(ref).max()
    f = SheetField(mesh, images)
    assert np.max(np.abs(f.at_centroids(K) - ref)) < 1e-3 * scale
    assert np.max(np.abs(SheetField(mesh, images, near_factor=2.0).at_centroids(K) - ref)) < 5e-3 * scale  # measured 1.3e-3 to 1.7e-3
    assert np.max(np.abs(SheetField(mesh, images, near_factor=0.0).at_centroids(K) - ref)) > 0.2 * scale
    assert f.info()["near_pairs"] > 100 * mesh.Ne and f.megabytes() < 10.0


def test_endless_strip_with_a_uniform_current():
    """K along y on a strip |x| < a in z = 0: on the sheet Bz = -(mu0 K / 2 pi) ln((a + x) / (a - x)) and no
    in-plane field (principal value); off it the two closed forms below. A chain of 801 periods of 1 for a = 1."""
    mesh = rect_mesh(np.linspace(-1.0, 1.0, 41), np.linspace(-0.5, 0.5, 21))
    K = np.tile([0.0, 1.0, 0.0], (mesh.Ne, 1))
    f = SheetField(mesh, periodic_images(1.0, 400, axis=1))
    B = f.at_centroids(K)
    x = mesh.cent[:, 0]
    an = -MU0 / (2.0 * np.pi) * np.log((1.0 + x) / (1.0 - x))
    assert np.max(np.abs(B[:, 2] - an)) < 2e-3 * np.abs(an).max()
    assert np.abs(B[:, :2]).max() < 1e-12 * np.abs(an).max()
    X = np.array([[0.3, 0.0, 0.02], [0.3, 0.1, 0.5], [1.5, 0.0, 0.0], [0.0, 0.2, -0.004]])  # two of them closer than a triangle
    xx, zz = X[:, 0], X[:, 2]
    with np.errstate(divide="ignore"):
        Bx = MU0 / (2.0 * np.pi) * (np.arctan((1.0 - xx) / zz) + np.arctan((1.0 + xx) / zz))
    Bz = -MU0 / (4.0 * np.pi) * np.log(((xx + 1.0) ** 2 + zz**2) / ((xx - 1.0) ** 2 + zz**2))
    Bp = f.at_points(K, X)
    np.testing.assert_allclose(Bp[:, 0], np.where(zz == 0.0, 0.0, Bx), rtol=1e-5, atol=1e-6 * MU0)  # measured 2e-6 (the chain's ends)
    np.testing.assert_allclose(Bp[:, 2], Bz, rtol=1e-5, atol=1e-6 * MU0)


def test_strip_with_a_kim_law_in_its_own_field_against_the_2d_solver():
    """A 4 mm tape whose self field at Ic (mu0 Kc / 2 = 12 mT) is comparable with the law's B0 = 20 mT:
    transport current ramped to 0.6 Ic0 and held. The 2D solver has Kc(B(K)) inside its Newton iteration; so has
    the 3D model since 0.46.0 (the end of this test). Before, and still with ``kc_in_newton = False``, the
    3D model evaluates Kc at the extrapolated state (and solves a step up to three times, Kc updated in between,
    where it has no extrapolation: the first step and the one after the corner).
    Loss per length: measured -0.1 % and -0.2 % (end of ramp, end of hold) with a chain of 70 mm. Without the
    self field the loss is 24 % lower, so the comparison sees it.
    The error of the extrapolated Kc against a converged one is second order in the step (AC transport at 0.7
    Ic, 62 / 125 / 250 steps per period: +0.80 / +0.20 / +0.05 % of the loss; field AC -0.29 / -0.10 / -0.03 %),
    below the error of the time integration itself (implicit Euler -5 %, BDF2 +1 % at 62 steps)."""
    a, L = 2e-3, 2e-3
    kim = KcKim(Jc0=1e10, B0=20e-3, alpha=0.7, k=0.3, delta=2e-6)
    law = PowerLaw(kim, n=25.0)
    mk = lambda: Sheet((-a, 0.0), (a, 0.0), law, group=0, ne=16, grade=0.6)
    xe = -a + 2 * a * mk().s
    Ic0 = float(kim(np.zeros(1), np.zeros(1))[0]) * 2 * a
    cur = lambda t: np.array([0.6 * Ic0 * min(t, 1.0)])
    kw = dict(breakpoints=[1.0], record=[1.0, 1.5], dt_max=0.02)
    o2 = Model2D([mk()], [dict(circuit=0, weight=1.0)]).run(cur, 1.5, dt_plateau=(0.02, 1.0), **kw, scheme="euler")
    mesh = lambda: rect_mesh(xe, np.linspace(0.0, L, 5), periodic=True)
    m3 = Model3D(mesh(), law, images=periodic_images(L, 17, axis=1))
    assert m3.self_field and (m3.kappa_iters, m3.kappa_iters_corner, m3.kappa_tol) == (1, 3, 1e-3) and m3.kc_in_newton
    m3.kc_in_newton = False  # first the scheme of passes (the default until 0.46.0)
    o3 = m3.run(None, 1.5, currents=cur, **kw, scheme="euler")
    for r3, r2 in zip(o3, o2, strict=True):
        assert r3["Q"] / L == pytest.approx(r2["Q"], rel=0.01)
    assert 0 < m3.stats["kc_passes"] <= 4  # the two steps without an extrapolation only
    # Kc is the law at the total field of the record
    r = o3[-1]
    Bn = r["Bself"] @ np.array([0.0, 0.0, 1.0])
    Bt = np.linalg.norm(r["Bself"][:, :2], axis=1)
    np.testing.assert_allclose(r["kc"], kim(Bt, Bn), rtol=2e-3)  # Kc at the extrapolated state against the field of the solution
    assert r["kc"].min() < 0.82 * r["kc"].max() and np.abs(Bt).max() < 1e-9  # a flat sheet has no in-plane self field
    off = Model3D(mesh(), law, images=periodic_images(L, 17, axis=1), self_field=False)
    o_off = off.run(None, 1.5, currents=cur, **kw, scheme="euler")
    assert o_off[-1]["Q"] < 0.8 * o3[-1]["Q"] and "Bself" not in o_off[-1]
    # the compressed path has the same loop and the same field evaluation
    comp = Model3D(mesh(), law, images=periodic_images(L, 17, axis=1), compress=dict(tol=1e-8))
    comp.kc_in_newton = False
    o_comp = comp.run(None, 1.5, currents=cur, **kw, scheme="euler")
    assert o_comp[-1]["Q"] == pytest.approx(o3[-1]["Q"], rel=1e-5) and comp.stats["gmres_failures"] == 0
    # Kc converged in every step: the same loss within 0.1 % (measured 0.03 %), for 1.5 times the Newton iterations
    conv = Model3D(mesh(), law, images=periodic_images(L, 17, axis=1))
    conv.kappa_iters, conv.kappa_tol, conv.kc_in_newton = 6, 1e-5, False
    o_conv = conv.run(None, 1.5, currents=cur, **kw, scheme="euler")
    assert o_conv[-1]["Q"] == pytest.approx(o3[-1]["Q"], rel=1e-3) and conv.stats["kc_passes"] > 75
    assert conv.stats["newton"] > 1.3 * m3.stats["newton"]
    # the default since 0.46.0: Kc inside the Newton iteration. The loss of the converged passes to 1e-4 (measured
    # 2e-6) for fewer Newton iterations than they take, and Kc IS the law at the field of the recorded state
    for kw3 in ({}, dict(compress=dict(tol=1e-8))):
        new = Model3D(mesh(), law, images=periodic_images(L, 17, axis=1), **kw3)
        o_new = new.run(None, 1.5, currents=cur, **kw, scheme="euler")
        assert o_new[-1]["Q"] == pytest.approx(o_conv[-1]["Q"], rel=1e-4)
        assert new.stats["kc_passes"] == 0 and new.stats["kc_evaluations"] > new.stats["newton"] and new.stats.get("kc_fallbacks", 0) == 0
        assert new.stats["newton"] < 0.85 * conv.stats["newton"]
        rn = o_new[-1]
        np.testing.assert_allclose(rn["kc"], kim(np.linalg.norm(rn["Bself"][:, :2], axis=1), rn["Bself"] @ np.array([0.0, 0.0, 1.0])), rtol=1e-4)


def test_field_at_points_of_a_model():
    """``Model3D.field_at``: the sheet currents' field plus the applied one, far above a magnetised strip the
    field of its moment."""
    law = PowerLaw(KcKim(Jc0=1e10, B0=20e-3), n=25.0)
    m = Model3D(rect_mesh(np.linspace(-2e-3, 2e-3, 9), np.linspace(-6e-3, 6e-3, 25)), law)
    Ba = np.array([0.0, 0.0, 5e-3])
    r = m.run(lambda t: Ba * t, 1.0, record=[1.0], dt_max=0.1, scheme="euler")[-1]
    X = np.array([[0.0, 0.0, 0.2], [0.15, 0.0, 0.0]])
    B = m.field_at(r["x"], X, B=Ba) - Ba
    mom = r["m"]
    for xk, bk in zip(X, B, strict=True):
        d = np.linalg.norm(xk)
        dip = MU0 / (4.0 * np.pi) * (3.0 * xk * (mom @ xk) / d**5 - mom / d**3)
        np.testing.assert_allclose(bk, dip, rtol=5e-3, atol=1e-3 * np.abs(dip).max())


def test_kc_inside_newton_gives_up_at_once_where_its_update_is_no_descent_direction():
    """Three tapes of 2 mm stacked 0.1 mm apart, joined at the ends, in 50 mT at 65 Hz, with the database fit of
    Kc(B, angle) and 32 steps per period: the self field's hold on Kc is strong, the Jacobian leaves dKc/dx out,
    and on 7 of the 40 steps no step length along the Newton update lowers the residual with Kc following. Until
    0.54.4 the iteration then stood still for its 60 iterations, each with 12 residuals and a field evaluation
    for each (5698 evaluations in this run, 9 of 10 of its time; 72 % of a run of the cable project with 3456
    triangles), before the step was redone with Kc held. Now the field of the update is evaluated once and
    serves every step length (it is linear in the state), and the first exhausted line search ends the
    iteration: 212 evaluations, the same loss to 14 digits.
    The loss with 400 steps is 5.4135e-3 J/m: the 40 steps are 1.7 % above it, as before."""
    from rebco_ai.conductors.sheet import KcFromFit
    from rebco_ai.conductors.tape_cables import stack_cable
    from rebco_ai.materials import senatore

    L, f = 12e-3, 65.44
    mesh, info = stack_cable(3, 2e-3, 0.1e-3, L, nz=4, nu=6, parallel="all")
    law = PowerLaw(KcFromFit(senatore.superox(77.5), Bfloor=0.0, signed=True), n=25.0)
    m = Model3D(mesh, {r: law for r in range(3)}, images=periodic_images(L, 3, axis=2), tape_direction=info["direction"], angle_plane="transverse")
    solves, live, step = [], [], m.step

    def counted(*a, **k):
        e0 = m.stats.get("kc_evaluations", 0)
        x, i = step(*a, **k)
        solves.append((i["newton"], m.stats.get("kc_evaluations", 0) - e0, i["ok"]))
        live.append(m._kc_live is not None)
        return x, i

    m.step = counted
    T = 1.0 / f
    out = m.run(lambda t: np.array([0.0, 0.05 * np.sin(2 * np.pi * f * t), 0.0]), 1.25 * T, record=[0.25 * T, 1.25 * T], dt_max=1.25 * T / 40)
    assert (out[1]["Qtr"] - out[0]["Qtr"]) / L == pytest.approx(5.4135e-3, rel=0.03)  # measured +1.7 %
    assert m.stats["steps"] == 40 and m.stats["rejected"] == 0
    assert 3 <= m.stats["kc_fallbacks"] <= 12  # measured 7 (the count depends on rounding at the line search's threshold)
    for (newton, evaluations, ok), inside in zip(solves, live, strict=True):
        assert evaluations == (newton + 1 if inside else 0)  # one for the start, one per update
        assert ok or (inside and newton <= 3)  # a stalled iteration ends at its first exhausted line search (measured: at the first update)
    assert sum(not ok for _, _, ok in solves) == m.stats["kc_fallbacks"]


def _needle_stack(tapes=4, nx=6, nz=6, aspect=60.0):
    from rebco_ai.em3d.mesh import join_meshes

    w = 4e-3
    ze = np.linspace(0.0, nz * aspect * w / nx, nz + 1)
    return join_meshes([rect_mesh(np.linspace(-w / 2, w / 2, nx + 1), ze, transform=lambda p, k=k: p + np.array([0.0, 0.0, 0.3e-3 * k])) for k in range(tapes)]), w, ze[-1]


def test_field_on_needle_elements_with_the_needle_far_field():
    """Kc(B) on long, thin triangles (roadmap N4): four tapes 0.3 mm apart on triangles 60 times as long as wide.
    With one point per triangle in the far field everything within four LENGTHS of a needle has to be exact;
    with ``needle_far`` a needle is 10 points along its median and exact only near its axis. Against the exact
    field of every pair: both within 1e-3 of the largest field (measured 3e-5 and 5e-5: the tree's opening and
    the points' neglect of the width), with a third of the exact pairs. Ordinary triangles are not touched: the
    same numbers to the bit with and without the option."""
    mesh, w, L = _needle_stack()
    T = np.cos(np.pi * mesh.p[:, 0] / w) * (1.0 + 0.3 * np.sin(2 * np.pi * mesh.p[:, 1] / L)) * (1.0 + 200.0 * mesh.p[:, 2])
    K = mesh.current_density(T)
    ref = exact_all_pairs(mesh, None, K)
    scale = np.abs(ref).max()
    point, needle = SheetField(mesh, None), SheetField(mesh, None, needle_far=10)
    assert needle.info()["needles"] == mesh.Ne
    assert np.abs(point.at_centroids(K) - ref).max() < 1e-3 * scale
    assert np.abs(needle.at_centroids(K) - ref).max() < 1e-3 * scale
    assert needle.n_near < 0.5 * point.n_near
    assert np.abs(SheetField(mesh, None, needle_far=10, near_factor=0.0, needle_reach=0.0).at_centroids(K) - ref).max() > 0.05 * scale  # the near part is needed
    flat = rect_mesh(XE, YE)
    Kf = smooth_current(flat)
    assert np.array_equal(SheetField(flat, None, needle_far=10).at_centroids(Kf), SheetField(flat, None).at_centroids(Kf))


def test_model_on_needles_takes_the_needle_far_field_for_kc():
    """``Model3D(pair_rule="extruded", compress=dict(needle_far=10))`` gives its field evaluation the same far
    field; a field ramp with a Kim law then gives the loss of the model whose field is exact within four
    lengths, to 1e-4 (measured 2e-6), and ``field=dict(needle_far=0)`` keeps the old evaluation."""
    mesh, _, _ = _needle_stack(tapes=3, nx=6, nz=6, aspect=40.0)
    law = lambda: PowerLaw(KcKim(2.5e4, 0.02), n=25.0)
    B = lambda t: np.array([0.0, 0.0, 0.03 * t])
    out = []
    for field in (None, dict(needle_far=0)):
        m = Model3D(mesh, law(), pair_rule="extruded", compress=dict(needle_far=10, tol=1e-8), field=field)
        r = m.run(B, 1.0, dt_max=0.1, record=[1.0])[-1]
        out.append((r["Qtr"], m.field.info()))
    assert out[0][1]["needle_far"] == 10 and out[1][1]["needle_far"] == 0 and out[0][1]["near_pairs"] < 0.6 * out[1][1]["near_pairs"]
    assert out[0][0] == pytest.approx(out[1][0], rel=1e-4)


def test_compiled_gradient_against_the_numpy_one():
    """``tri3d.potential_gradient`` is one compiled closed form per pair since 0.64.0; the numpy version it replaced
    is kept as the reference. The same arithmetic in another order of the sums: 1e-11 of the largest entry
    (measured 1e-12 on these random triangles, some of them slivers), the principal value included."""
    rng = np.random.default_rng(5)
    k = 20000
    a, b, c = (rng.standard_normal((k, 3)) for _ in range(3))
    x = 2.0 * rng.standard_normal((k, 3))
    pv = np.zeros(k, bool)
    pv[:500] = True
    x[:500] = (a[:500] + b[:500] + c[:500]) / 3.0
    ref = tri3d.potential_gradient_numpy(x, a, b, c, pv)
    assert np.abs(tri3d.potential_gradient(x, a, b, c, pv) - ref).max() < 1e-11 * np.abs(ref).max()
    # without the principal value a point ON its triangle has a solid angle of +- 2 pi by the sign of a rounding: left out
    o = slice(500, None)
    assert np.abs(tri3d.potential_gradient(x[o], a[o], b[o], c[o]) - ref[o]).max() < 1e-11 * np.abs(ref).max()


@pytest.mark.parametrize("name", [*CASES, "needles", "needles_far", "graded", "no_near"])
def test_compiled_near_build_is_the_numpy_one(name):
    """The near part of ``SheetField`` built by the compiled passes (0.64.0: cell lists, count, fill; parallel over
    the targets) against the build it replaced (a k-d tree's lists, numpy on all pairs, one global sort).
    Asked for: the SAME pairs in the same order, row by row (integer arrays, compared exactly: both builds test
    the same squared distance against the same squared reach), and values equal to 2e-6 of the largest entry
    (they are stored in float32, 6e-8, and differ before that by the order of a sum of three edge terms that
    cancel; measured 0 on five of these cases and 3e-13 on the bent sheet). "graded": triangle sizes over a factor of 30, which is several reach classes of the
    cell lists. "no_near": near_factor 0, where only a triangle itself is its own near pair."""
    kw = {}
    if name in CASES:
        make, images = CASES[name]
        mesh = make()
    elif name.startswith("needles"):
        mesh, images = _needle_stack()[0], None
        kw = dict(needle_far=10) if name == "needles_far" else {}
    elif name == "graded":
        mesh, images = rect_mesh(np.geomspace(0.01, 1.0, 25) - 0.5, np.geomspace(0.02, 3.0, 30)), periodic_images(4.0, 1, axis=1)
    else:
        mesh, images, kw = CASES["close_pair"][0](), CASES["close_pair"][1], dict(near_factor=0.0)
    new, old = SheetField(mesh, images, **kw), SheetField(mesh, images, near_build="numpy", **kw)
    assert new.n_near == old.n_near and new.n_near >= mesh.Ne
    for a in ("ptr", "col", "pimg"):
        assert np.array_equal(getattr(new, a), getattr(old, a)), a
        assert getattr(new, a).dtype == getattr(old, a).dtype
    assert new.g.dtype == np.float32 and np.abs(new.g - old.g).max() < 2e-6 * np.abs(old.g).max()
    K = smooth_current(mesh)
    assert np.abs(new.at_centroids(K) - old.at_centroids(K)).max() < 1e-6 * np.abs(old.at_centroids(K)).max()
    with pytest.raises(ValueError, match="near_build"):
        SheetField(mesh, images, near_build="fast")


@pytest.mark.parametrize("name", list(CASES))
def test_far_points_reach_the_same_accuracy_with_a_tenth_of_the_near_pairs(name):
    """``far_points``: an ordinary triangle as 3 or 6 quadrature points in the far field (0.66.0), so that the exact
    part can end at 1.5 or 1 longest edges instead of 4. Against the exact field of every pair, over the largest
    field: 6 points and near_factor 1 measured 1.8e-4 to 3.6e-4 on these cases, 3 points and 1.5 measured 1.0e-4
    to 3.3e-4; the default (one point, 4 edges) 1.4e-4 to 3.3e-4. That is the tree's own error at an opening of
    0.1 in all three, hence the same bound 1e-3 as for the default. ONE point at near_factor 1 is 8e-3 to 1.1e-2
    (asserted above 4e-3: the points are what makes the short reach possible). Near pairs: 13 to 25 per triangle
    against 141 to 282."""
    make, images = CASES[name]
    mesh = make()
    K = smooth_current(mesh)
    ref = exact_all_pairs(mesh, images, K)
    scale = np.abs(ref).max()
    default = SheetField(mesh, images)
    six, three = SheetField(mesh, images, far_points=6, near_factor=1.0), SheetField(mesh, images, far_points=3, near_factor=1.5)
    assert np.abs(six.at_centroids(K) - ref).max() < 1e-3 * scale
    assert np.abs(three.at_centroids(K) - ref).max() < 1e-3 * scale
    assert np.abs(SheetField(mesh, images, near_factor=1.0).at_centroids(K) - ref).max() > 4e-3 * scale
    assert six.n_near < 0.12 * default.n_near and three.n_near < 0.25 * default.n_near
    assert six.info()["far_points"] == 6 and default.info()["far_points"] == 1
    with pytest.raises(ValueError, match="far_points"):
        SheetField(mesh, images, far_points=7)
    with pytest.raises(ValueError, match="far_points"):
        SheetField(mesh, images, far_points=3, near_build="numpy")


def test_far_points_with_needles_and_in_a_model():
    """Needles keep their points along the median; the ordinary triangles beside them get the rule. On the stack of
    needle tapes joined with an ordinary sheet: within 1e-3 of all pairs exact (measured 9e-5). And
    ``Model3D(field=dict(far_points=6, near_factor=1.0))`` gives the loss of a field ramp with a Kim law to 1e-3 of
    the default field evaluation's (measured 7e-6; without the self field the loss is 0.7 % off, so the comparison
    sees it)."""
    from rebco_ai.em3d.mesh import join_meshes

    needle, w, _ = _needle_stack(tapes=3)
    mesh = join_meshes([needle, rect_mesh(np.linspace(-w / 2, w / 2, 5), np.linspace(0.0, 8e-3, 9), transform=lambda p: p + np.array([0.0, 0.0, 1.2e-3]))])
    K = mesh.current_density(np.cos(np.pi * mesh.p[:, 0] / w) * (1.0 + 200.0 * mesh.p[:, 2]))
    ref = exact_all_pairs(mesh, None, K)
    f = SheetField(mesh, None, needle_far=10, far_points=6, near_factor=1.0)
    assert 0 < f.n_needles < mesh.Ne
    assert np.abs(f.at_centroids(K) - ref).max() < 1e-3 * np.abs(ref).max()
    strip = rect_mesh(np.sin(0.5 * np.pi * np.linspace(-1, 1, 9)) * 2e-3, np.linspace(0.0, 8e-3, 9))
    out = []
    for field in (dict(far_points=1, near_factor=4.0), dict(far_points=6, near_factor=1.0), None):
        m = Model3D(strip, PowerLaw(KcKim(Jc0=1e10, B0=20e-3, alpha=0.7, k=0.3, delta=2e-6), n=25.0), images=periodic_images(8e-3, 3, axis=1), field=field)
        out.append(m.run(lambda t: np.array([0.0, 0.0, 0.03 * t]), 1.0, dt_max=0.1, record=[1.0])[-1]["Qtr"])
        assert m.field.info()["far_points"] == (field["far_points"] if field else 6)  # the default since D42: 6 points, 2 edges
        assert m.field.info()["near_factor"] == (field["near_factor"] if field else 2.0)
    assert out[1] == pytest.approx(out[0], rel=1e-3) and out[2] == pytest.approx(out[0], rel=1e-3)


def _three_tapes(**kw):
    from rebco_ai.conductors.sheet import KcFromFit
    from rebco_ai.conductors.tape_cables import stack_cable
    from rebco_ai.materials import senatore

    L = 12e-3
    mesh, info = stack_cable(3, 2e-3, 0.1e-3, L, nz=4, nu=6, parallel="all")
    law = PowerLaw(KcFromFit(senatore.superox(77.5), Bfloor=0.0, signed=True), n=25.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a raw fit with the self field on: the case of the test above, kept as it is
        return Model3D(mesh, {r: law for r in range(3)}, images=periodic_images(L, 3, axis=2), tape_direction=info["direction"], angle_plane="transverse", **kw), L


def test_the_term_of_kc_in_the_newton_matrix_is_the_derivative_of_the_residual():
    """``Model3D._kc_term``: its product with v against the central difference of the resistive term F along v with
    Kc following the field of the state and the currents held (the part of dF/dx that the sparse Jacobian leaves
    out). 1e-5 of the term measured (the fit's Kc by differences of 0.1 mT, the law's by 1e-6 of Kc); asked 1e-3."""
    m, _ = _three_tapes()
    rng = np.random.default_rng(3)
    Ba = np.array([0.0, 0.03, 0.0])
    x = np.zeros(m.N + m.nt)
    x[: m.N] = 0.4 * rng.standard_normal(m.N)
    x[: m.N] *= 0.6 * np.median(m.kc_on(np.arange(m.mesh.Ne), Ba, self_field=np.zeros((m.mesh.Ne, 3)))) / np.abs(m.g(x)).max()
    v = np.zeros_like(x)
    v[: m.N] = rng.standard_normal(m.N) * np.abs(x[: m.N]).max()
    Bx, Bv = m.self_field_at_centroids(x), m.self_field_at_centroids(v)
    g = m.g(x)

    def F(eps):
        m.update_kc(Ba, self_field=Bx + eps * Bv)
        return m._F(m.law(g)[0])[: m.N]

    eps = 1e-4
    fd = (F(eps) - F(-eps)) / (2.0 * eps)
    m.update_kc(Ba, self_field=Bx)
    got = m._kc_term((Ba, None), Bx, x)(v[: m.N])
    assert np.abs(fd).max() > 0.0
    np.testing.assert_allclose(got, fd, rtol=1e-3, atol=1e-3 * np.abs(fd).max())


@pytest.mark.parametrize("kw", [{}, dict(compress=dict(tol=1e-8))], ids=["dense", "compressed"])
def test_kc_in_the_newton_matrix_leaves_no_step_to_be_redone(kw):
    """The three tapes of the test above with ``kc_jacobian = True``: the update is a Newton update of the
    residual with Kc following, so the line search finds a length on every step and none is redone with Kc held
    (7 of 40 without the term), in fewer Newton iterations (181 against 232 dense, 192 against 237 compressed).
    The price is a field evaluation in every Krylov iteration (1243 against 212), which is why it is an option:
    on this case it is faster dense (the redone steps cost more) and no faster compressed. The loss moves by
    0.4 %, the difference between Kc at the new state on every step and Kc held on the seven."""
    f = 65.44
    T = 1.0 / f
    out = {}
    for jac in (False, True):
        m, L = _three_tapes(**kw)
        m.kc_jacobian = jac
        o = m.run(lambda t: np.array([0.0, 0.05 * np.sin(2 * np.pi * f * t), 0.0]), 1.25 * T, record=[0.25 * T, 1.25 * T], dt_max=1.25 * T / 40)
        out[jac] = ((o[1]["Qtr"] - o[0]["Qtr"]) / L, dict(m.stats))
    (q0, s0), (q1, s1) = out[False], out[True]
    assert s1["steps"] == 40 and s1["rejected"] == 0 and s1.get("kc_fallbacks", 0) == 0 and s0["kc_fallbacks"] >= 3
    assert s1["newton"] < 0.9 * s0["newton"]  # measured 0.78 and 0.81
    assert s1["kc_jacobians"] == s1["newton"] and s1.get("gmres_failures", 0) == 0 and "kc_jacobians" not in s0
    assert q1 == pytest.approx(q0, rel=0.01)  # measured 0.43 %
    assert q1 == pytest.approx(5.4135e-3, rel=0.03)  # the loss with 400 steps: +2.2 %
