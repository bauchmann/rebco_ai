"""Heat conduction in 3D (``rebco_ai.thermal``): shells on triangles in space, tetrahedra, and the interfaces
between surfaces (``face_face``) and between the edges of a shell and a surface (``edge_face``).

The checks are those of the research code's ``val_heatfem.py`` (eigenvalues, exact overlaps, the exact
implicit-Euler rate of two bodies that equilibrate, the energy book), against closed forms; the solver itself is
the 2D one (``test_thermal.py``), which the research code's states and operators are compared with there.
"""

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from rebco_ai.em3d.volume import TetMesh, box_tets
from rebco_ai.materials import thermal as HM
from rebco_ai.thermal import Block, HeatModel, Interface, edge_face, face_face
from rebco_ai.thermal.mesh import boundary_edges


def square(n, Lx=1.0, Ly=1.0, jitter=0.0, seed=0, z=0.0):
    """Triangles on [0, Lx] x [0, Ly] at height z, interior nodes moved at random by ``jitter`` cells."""
    x, y = np.linspace(0, Lx, n + 1), np.linspace(0, Ly, n + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    if jitter:
        rng = np.random.default_rng(seed)
        X[1:-1, 1:-1] += jitter * Lx / n * rng.uniform(-0.5, 0.5, (n - 1, n - 1))
        Y[1:-1, 1:-1] += jitter * Ly / n * rng.uniform(-0.5, 0.5, (n - 1, n - 1))
    idx = lambda i, j: i * (n + 1) + j
    t = [[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)] for i in range(n) for j in range(n)]
    t += [[idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)] for i in range(n) for j in range(n)]
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)]), np.array(t)


def icosphere(level):
    """Unit sphere: an icosahedron, every triangle split in four ``level`` times."""
    g = (1 + 5**0.5) / 2
    p = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], float)
    t = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])  # fmt: skip
    p /= np.linalg.norm(p, axis=1)[:, None]
    for _ in range(level):
        mid, pts, tn = {}, list(p), []

        def m(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid:
                v = pts[a] + pts[b]
                pts.append(v / np.linalg.norm(v))
                mid[key] = len(pts) - 1
            return mid[key]

        for a, b, c in t:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            tn += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        p, t = np.array(pts), np.array(tn)
    return p, t


def cylinder(r, nth, nz, L=0.2, rot=0.0):
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False) + rot
    TH, Z = np.meshgrid(th, np.linspace(0, L, nz + 1), indexing="ij")
    idx = lambda i, j: (i % nth) * (nz + 1) + j
    t = [[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)] for i in range(nth) for j in range(nz)]
    t += [[idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)] for i in range(nth) for j in range(nz)]
    return np.column_stack([r * np.cos(TH).ravel(), r * np.sin(TH).ravel(), Z.ravel()]), np.array(t)


def lowest_eig(model, T0=10.0):
    """Lowest non-zero eigenvalue of K v = lambda C v."""
    T = np.full(model.N, T0)
    return np.sort(sla.eigh(model.K(T).toarray(), np.diag(model.C(T)), eigvals_only=True))[1]


def test_lowest_diffusion_eigenvalue_on_tetrahedra_and_on_a_curved_shell():
    """Semi-discrete, no time error: the lowest non-zero Neumann eigenvalue of a cube of tetrahedra (pi^2), of
    the same cube with a conductivity of 1/4 along x (pi^2 / 4), and of a shell on the unit sphere (l (l + 1) =
    2: the gradients must be tangent to the faceted surface). Second order in the element size."""
    law = HM.Const(k=1.0, cv=1.0)
    lawa = HM.Const(k=1.0, cv=1.0)
    lawa.k_perp = lambda T, B=0.0: 0.25 + 0 * np.asarray(T, float)
    for name, exact in (("tets", np.pi**2), ("anisotropic", 0.25 * np.pi**2), ("sphere", 2.0)):
        err = []
        for n in (4, 8):
            if name == "sphere":
                p, t = icosphere(n // 4)
                m = HeatModel(p, [Block(t, law, weight=1e-3)])
            else:
                p, t = box_tets(*(np.linspace(0, 1, n + 1),) * 3)
                m = HeatModel(p, [Block(t, law if name == "tets" else lawa, axis=None if name == "tets" else np.tile([1.0, 0.0, 0.0], (len(t), 1)))])
            err.append(abs(lowest_eig(m) / exact - 1.0))
        assert err[1] < 0.35 * err[0], (name, err)
        assert err[1] < 0.05, (name, err)


def two_shells():
    """Two shells of 1 m x 0.5 m, 2 mm apart, on meshes that have nothing to do with each other."""
    pA, tA = square(7, 1.0, 0.5, jitter=0.25, seed=1)
    pB, tB = square(11, 1.0, 0.5, jitter=0.25, seed=2, z=2e-3)
    return np.vstack([pA, pB]), tA, tB + len(pA), len(pA)


def test_face_overlaps_are_exact_on_non_matching_flat_shells():
    p, tA, tB, _ = two_shells()
    pr = face_face(p, tA, tB, gap=3e-3)
    assert pr["measure"] == pytest.approx(0.5, rel=1e-13)
    x, y = p[:, 0], p[:, 1]
    S = lambda key, a, b, f, g: sum(f[pr[a][:, i]] @ (pr[key][:, i, j] * g[pr[b][:, j]]) for i in range(3) for j in range(3))
    for key, a, b in (("Maa", "na", "na"), ("Mab", "na", "nb"), ("Mbb", "nb", "nb")):
        assert S(key, a, b, x, x) == pytest.approx(0.5 / 3, rel=1e-13)  # int x^2 over 1 x 0.5
        assert S(key, a, b, 1 + x, 2 + y) == pytest.approx(0.5 * 1.5 * 2.25, rel=1e-13)  # int (1 + x)(2 + y)
    f = Interface(pr, h=1.0)
    np.testing.assert_allclose(f.M.sum(axis=2), 0.0, atol=1e-16)  # nothing flows between equal temperatures
    assert f.area.sum() == pytest.approx(0.5, rel=1e-13)
    assert len(face_face(p, tA, tB, gap=1e-3)["na"]) == 0  # further apart than that


def test_overlap_of_two_cylinders_is_the_mid_surface_at_second_order():
    err = []
    for nth in (32, 64):
        p1, t1 = cylinder(0.1, nth, nth // 8)
        p2, t2 = cylinder(0.101, int(nth * 1.37), nth // 6, rot=0.3)
        pr = face_face(np.vstack([p1, p2]), t1, t2 + len(p1), gap=2e-3)
        err.append(pr["measure"] / (2 * np.pi * 0.1005 * 0.2) - 1.0)
    assert -2e-3 < err[0] < 0.0 and abs(err[1]) < 0.3 * abs(err[0])  # research code: -6.2e-4 at 64


def test_two_shells_equilibrate_through_a_face_interface_at_the_exact_rate():
    """Two isothermal shells of capacities C1, C2 joined by h A: the difference decays by
    (1 + dt h A (1/C1 + 1/C2))^-1 per step, whatever the two meshes; nothing is stored or lost."""
    p, tA, tB, na = two_shells()
    m = HeatModel(p, [Block(tA, HM.Const(k=1e5, cv=1e3), weight=1e-3), Block(tB, HM.Const(k=1e5, cv=3e3), weight=1e-3)],
                  interfaces=[Interface(face_face(p, tA, tB, gap=3e-3), h=200.0)])  # fmt: skip
    C1, C2, hA = 1e3 * 0.5e-3, 3e3 * 0.5e-3, 200.0 * 0.5
    T = np.where(np.arange(len(p)) < na, 10.0, 4.0)
    dt, n = 2e-3, 25
    for _ in range(n):
        T, _ = m.step(T, dt)
    assert T[na:].mean() - T[:na].mean() == pytest.approx(-6.0 * (1 + dt * hA * (1 / C1 + 1 / C2)) ** -n, abs=1e-5)
    assert abs(m.energy["stored"]) < 1e-9 * C1 * 6.0


def strip_on_a_plate():
    """A plate (1 m x 1 m at z = 0) and a strip that stands on it on edge: x = 0.3, y in [0, 0.4], from z = 1 mm
    to 50 mm, twelve elements along. Returns the nodes, the two triangulations, the strip's lower edges."""
    pP, tP = square(9, 1.0, 1.0, jitter=0.3, seed=3)
    ys, zs = np.linspace(0, 0.4, 13), np.array([1e-3, 0.05])
    Ys, Zs = np.meshgrid(ys, zs, indexing="ij")
    pS = np.column_stack([np.full(Ys.size, 0.3), Ys.ravel(), Zs.ravel()])
    tS = np.array([[2 * i, 2 * i + 2, 2 * i + 3] for i in range(12)] + [[2 * i, 2 * i + 3, 2 * i + 1] for i in range(12)]) + len(pP)
    p = np.vstack([pP, pS])
    be = boundary_edges(tS)
    return p, tP, tS, be[np.all(np.abs(p[be, 2] - 1e-3) < 1e-12, axis=1)], len(pP)


def test_edges_of_a_shell_on_a_plate():
    """The contact of the strip's lower edge with the plate: its length exactly, the integrals of a linear
    function exactly, and the two bodies equilibrating at the rate of h x length x footprint width."""
    p, tP, tS, bot, nP = strip_on_a_plate()
    pr = edge_face(p, bot, tP, gap=2e-3)
    assert pr["measure"] == pytest.approx(0.4, rel=1e-13)
    y = p[:, 1]
    Mab = sp.coo_matrix((pr["Mab"].ravel(), (np.repeat(pr["na"], 3, axis=1).ravel(), np.tile(pr["nb"], (1, 2)).ravel())), shape=(len(p), len(p))).tocsr()
    assert y @ Mab @ y == pytest.approx(0.4**3 / 3, rel=1e-13)  # the same function seen from the edge and from the plate
    assert len(edge_face(p, bot, tP, gap=0.5e-3)["na"]) == 0
    w, law1, law2 = 0.5e-3, HM.Const(k=1e5, cv=1e3), HM.Const(k=1e5, cv=3e3)
    m = HeatModel(p, [Block(tP, law1, weight=1e-2), Block(tS, law2, weight=1e-3)], interfaces=[Interface(pr, h=1000.0, width=w)])
    C1, C2, hA = 1e3 * 1e-2, 3e3 * 1e-3 * 0.4 * 0.049, 1000.0 * w * 0.4
    T = np.where(np.arange(len(p)) < nP, 4.0, 20.0)
    for _ in range(25):
        T, _ = m.step(T, 0.2)
    assert T[nP:].mean() - T[:nP].mean() == pytest.approx(16.0 * (1 + 0.2 * hA * (1 / C1 + 1 / C2)) ** -25, abs=2e-3)  # the plate is not quite isothermal


def test_energy_book_with_copper_a_layer_and_its_capacity():
    """Copper plate, copper strip, 0.5 mm of G-10 under the strip's edge, 1 W into the strip from 4.2 K: what is
    put in is what is stored, in the copper and in the layer, to the Newton tolerance."""
    p, tP, tS, bot, nP = strip_on_a_plate()
    m = HeatModel(p, [Block(tP, HM.Copper(100.0), weight=1e-2), Block(tS, HM.Copper(100.0), weight=0.5e-3)],
                  interfaces=[Interface(edge_face(p, bot, tP, gap=2e-3), layer=(0.5e-3, HM.G10()), width=0.5e-3)])  # fmt: skip
    T, F = np.full(len(p), 4.2), np.zeros(len(p))
    F[nP:] = 1.0 / (len(p) - nP)
    for _ in range(20):
        T, info = m.step(T, 0.05, F=F)
        assert info["ok"]
    E = m.energy
    assert E["source"] == pytest.approx(1.0, rel=1e-12)
    assert abs(E["stored"] - E["source"]) < 1e-9 * E["source"]
    assert T[nP:].max() > T[:nP].max() > 4.2


def test_heated_shell_on_a_block_of_tetrahedra():
    """A shell that covers the top of a copper-like block across a contact layer, heated uniformly, the block's
    bottom held at T0: in the steady state the heat flows straight down, and the shell is at
    T0 + q (1/h + H/k) with q the power per area (the fields are linear: exact for any pair of meshes)."""
    Lx, Ly, H, k, h, q, T0 = 0.02, 0.01, 0.005, 400.0, 2000.0, 5e3, 4.0
    pv, tv = box_tets(np.linspace(0, Lx, 6), np.linspace(0, Ly, 4), np.linspace(-H, 0.0, 4))
    ps, ts = square(7, Lx, Ly, jitter=0.25, seed=5, z=1e-4)
    p = np.vstack([pv, ps])
    ts = ts + len(pv)
    shell = Block(ts, HM.Const(k=100.0, cv=1e3), weight=1e-4)
    bf = TetMesh(pv, tv, 1.0).boundary_faces_outward()
    top = bf[np.all(np.abs(pv[bf][:, :, 2]) < 1e-12, axis=1)]
    pr = face_face(p, ts, top, gap=2e-4)
    assert pr["measure"] == pytest.approx(Lx * Ly, rel=1e-12)
    m = HeatModel(p, [Block(tv, HM.Const(k=k, cv=1e3)), shell], interfaces=[Interface(pr, h=h)])
    fixed = np.nonzero(np.abs(p[:, 2] + H) < 1e-12)[0]
    F = shell.load(np.full(len(ts), q) * 0.5 * np.linalg.norm(np.cross(p[ts[:, 1]] - p[ts[:, 0]], p[ts[:, 2]] - p[ts[:, 0]]), axis=1), len(p))
    T = np.full(len(p), T0)
    for _ in range(6):
        T, _ = m.step(T, 1e4, F=F, fixed=fixed, T_fixed=T0)
    np.testing.assert_allclose(T[len(pv) :], T0 + q * (1 / h + H / k), rtol=1e-6)
    np.testing.assert_allclose(T[np.abs(p[:, 2]) < 1e-12], T0 + q * H / k, rtol=1e-6)


def test_resolved_layer_between_two_shells_converges_to_a_line_reference():
    """The layer between two surfaces resolved through its thickness (``Interface(n_layer=)``) in 3D, as the 2D
    test of the same name: two 100 um copper shells on non-matching triangulations across 150 um of Kapton at
    4.2 K, one of them pulsed for 2 ms. Reference: the stack as line elements ACROSS the layer, the Kapton
    resolved by 200. The interface law (one sub-layer) is more than 1 K off on the heated side; resolved, the
    error falls at second order in the sub-layers (1.69, 0.24, 0.065 K with 1, 4, 8: the 2D numbers), and what
    is put in is what is stored. The internal
    temperatures hang on the nodes of the first surface: (n - 1) per node."""
    t_lay, t_cu, q, t_pulse, t_end, dt = 150e-6, 100e-6, 1e8, 2e-3, 5e-3, 5e-5
    times = (1e-3, 2e-3, 5e-3)
    cu, kap = HM.Copper(100.0), HM.Kapton()

    def march(m, F, nA, nB):
        T = np.full(m.N, 4.2)
        out, t, ti = [], 0.0, list(times)
        while t < t_end - 1e-15:
            T, info = m.step(T, dt, F=F if t < t_pulse - 1e-15 else None)
            assert info["ok"]
            t += dt
            if ti and t >= ti[0] - 1e-12:
                out.append((T[nA].mean(), T[nB].mean()))
                ti.pop(0)
        return np.array(out)

    nc, nref = 4, 200
    x = np.concatenate([np.linspace(-t_cu, 0, nc + 1)[:-1], np.linspace(0, t_lay, nref + 1), np.linspace(t_lay, t_lay + t_cu, nc + 1)[1:]])
    e = np.column_stack([np.arange(len(x) - 1), np.arange(1, len(x))])
    ref = HeatModel(np.column_stack([x, np.zeros_like(x)]), [Block(e[:nc], cu), Block(e[nc : nc + nref], kap), Block(e[nc + nref :], cu)])
    R = march(ref, ref.blocks[0].load(np.full(nc, q * t_cu / nc), ref.N), np.arange(nc + 1), np.arange(len(x) - nc - 1, len(x)))

    side = 10e-3
    pa, ta = square(4, side, side)
    pb, tb = square(5, side, side, jitter=0.3, seed=1, z=t_lay)
    p, tb = np.vstack([pa, pb]), tb + len(pa)
    pr = face_face(p, ta, tb, gap=2 * t_lay)
    assert pr["measure"] == pytest.approx(side**2, rel=1e-12)
    err = {}
    for n in (1, 4, 8):
        m = HeatModel(p, [Block(ta, cu, weight=t_cu), Block(tb, cu, weight=t_cu)], interfaces=[Interface(pr, layer=(t_lay, kap), n_layer=n)])
        bA = m.blocks[0]
        Rn = march(m, bA.load(q * bA.vol, m.N), np.arange(len(pa)), np.arange(len(pa), len(p)))
        err[n] = np.abs(Rn - R).max()
        assert m.N == len(p) + (n - 1) * len(pa)
        assert m.energy["stored"] == pytest.approx(m.energy["source"], rel=1e-9)
        assert m.energy["source"] == pytest.approx(q * t_cu * side**2 * t_pulse, rel=1e-9)
    assert err[1] > 1.0
    assert err[4] < 0.3 and err[8] < 0.35 * err[4]
