"""Heat conduction (``rebco_ai.thermal``) in 2D, Cartesian and axisymmetric: against the old code
(tests/unit/data/thermal_reference.json, old-code commit 291f50c) and against closed forms.

Tolerance against the old code. Both codes stop Newton at a temperature update below 1e-7 K or a residual
below 1e-12 of the step's energy scale, and solve each Newton system by GMRES to 1e-10; the implementations of
GMRES differ. Converged temperatures therefore agree far below 1e-7 K but not to rounding: 1e-6 K is asked for
(states of 4-20 K), and 1e-6 relative for the energy books, with a floor of 1e-9 of the largest book entry for
the Newton residual, which is noise. Operators are compared to 1e-12: they involve no solver.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla

from rebco_ai.materials import thermal as HM
from rebco_ai.post.report import RunReport
from rebco_ai.thermal import Block, HeatModel, Interface, Links, Robin, axi_width, edge_edge, mesh

REF = json.loads((Path(__file__).parent / "data" / "thermal_reference.json").read_text())


# ------------------------------------------------------------------ against the old code
def build(name):
    """the case of make_thermal_reference.py, from the stored meshes. The axisymmetric footprints are the OLD
    code's, passed in as numbers: its axi_width divided by the total overlap length instead of each pair's and
    is 16 times too small here (see test_axisymmetric_interface_footprints for the right ones)."""
    r = REF[name]
    axisym, n_layer = name.startswith("axi"), 3 if name.endswith("layer3") else 1
    p = np.array(r["p"])
    tA, tB, tape = np.array(r["tA"]), np.array(r["tB"]), np.array(r["tape"])
    cu, steel, kap = HM.Copper(100.0, source=dict(k="NIST-RATIONAL", cv="NIST-CLAMPED")), HM.SS316(), HM.Kapton()  # the old code's copper (k the default until 0.122.31, cv until 0.122.35)
    lay = HM.Layup([(20e-6, cu), (50e-6, steel)])  # not Hastelloy: its k was replaced in 0.4.0 and differs from the old code's
    blocks = [Block(tA, cu, axisym=axisym, name="A"), Block(tB, lay, axis=np.tile([1.0, 0.0], (len(tB), 1)), axisym=axisym, name="B"),
              Block(tape, cu, weight=50e-6, axisym=axisym, name="tape")]  # fmt: skip
    pr = edge_edge(p, np.array(r["eA_x1"]), np.array(r["eB_x0"]), gap=0.5e-3)
    width = np.array(r["width"]) if axisym else 1.0
    f = Interface(pr, layer=(150e-6, kap), width=width, n_layer=n_layer, R_extra=lambda T: 1e-5 / np.maximum(T, 1.0))
    if axisym:  # the old footprints are those of side A divided by the number of pairs' worth of length
        np.testing.assert_allclose(width, axi_width(pr, p, side="a") * pr["length"] / pr["measure"], rtol=1e-12)
    links = Links([r["link"][0]], [r["link"][1]], lambda Tm: 2e-3 * Tm)
    robin = Robin(np.array(r["robin_nodes"]), np.array(r["robin_area"]), lambda T: 300.0 * T / 4.2, 4.2)
    return HeatModel(p, blocks, links=[links], robin=[robin], interfaces=[f]), pr, f, r


@pytest.mark.parametrize("name", ["cart", "cart_layer3", "axi", "axi_layer3"])
def test_every_ingredient_at_once_matches_the_old_code(name):
    """Two blocks on non-matching meshes joined across Kapton (as a law and resolved), an anisotropic layup, a
    tape sharing nodes, a temperature-dependent link, cooling with h(T), a held edge whose temperature rises,
    a heat load: 12 steps of growing length."""
    m, pr, f, r = build(name)
    assert (m.N, m.N_given) == (r["N"], r["N_given"])
    assert m.volume() == pytest.approx(r["volume"], rel=1e-13)
    assert pr["measure"] == pytest.approx(r["iface_measure"], rel=1e-13)
    assert np.sum(f.area) == pytest.approx(np.sum(pr["length"] * f.width), rel=1e-13)  # the old attribute was not an area
    np.testing.assert_allclose(f.width, r["width"], rtol=1e-13)
    Tu = np.full(m.N, 17.0)
    np.testing.assert_allclose(m.K(Tu).toarray()[:5, :8], r["K_uniform_17K"], rtol=1e-12, atol=1e-12 * np.abs(r["K_uniform_17K"]).max())
    np.testing.assert_allclose(m.C(Tu), r["C_17K"], rtol=1e-12)
    np.testing.assert_allclose(m.H(Tu), r["H_17K"], rtol=1e-12)
    fixed, F = np.array(r["fixed"]), np.array(r["F"])
    T = np.full(m.N, 4.2)
    for s in r["steps"]:
        T, info = m.step(T, s["dt"], F=F, fixed=fixed, T_fixed=np.full(len(fixed), 4.2 + 300.0 * s["t"]))
        assert info["ok"]
        np.testing.assert_allclose(T, s["T"], rtol=0, atol=1e-6)
        big = max(abs(v) for v in s["book"].values())
        for k, v in s["book"].items():
            assert info["book"][k] == pytest.approx(v, rel=1e-6, abs=1e-9 * big), k
    for k, v in r["energy"].items():
        assert m.energy[k] == pytest.approx(v, rel=1e-6, abs=1e-9 * abs(r["energy"]["stored"])), k
    e = m.energy
    assert e["stored"] == pytest.approx(e["source"] - e["robin"] + e["dirichlet"] + e["residual"], rel=1e-12)
    assert m.stats["exact_factorisations"] == 0 and m.stats["unconverged_steps"] == 0


# ------------------------------------------------------------------ meshes used below
def jittered_square(n, Lx=1.0, Ly=1.0, jitter=0.2, seed=0):
    p, tri, ed = mesh.rectangle(0.0, Lx, 0.0, Ly, n, n)
    rng = np.random.default_rng(seed)
    inner = (p[:, 0] > 1e-12) & (p[:, 0] < Lx - 1e-12) & (p[:, 1] > 1e-12) & (p[:, 1] < Ly - 1e-12)
    p[inner] += jitter * rng.uniform(-1, 1, (inner.sum(), 2)) * np.array([Lx, Ly]) / n / 2
    return p, tri, ed


def lowest_eig(m):
    T = np.full(m.N, 10.0)
    return sla.eigh(m.K(T).toarray(), np.diag(m.C(T)), eigvals_only=True, subset_by_index=[0, 1])[1]


def annulus_zr(r1, r2, H, nr=24, nz=3):
    """meridional rectangle [0, H] x [r1, r2] in (z, r)"""
    p, tri, ed = mesh.rectangle(0.0, H, r1, r2, nz, nr)
    return p, tri, ed


# ------------------------------------------------------------------ space and time discretisation
def test_lowest_diffusion_eigenvalue_converges_at_second_order():
    """Semi-discrete (no time error): lowest non-zero Neumann eigenvalue of -k Laplace = lambda cv on a line,
    a jittered triangulation and an anisotropic one; the error falls about 4x per halving of h."""
    law = HM.Const(k=1.0, cv=1.0)
    for name in ("line", "triangles", "anisotropic"):
        err = []
        for n in (4, 8):
            if name == "line":
                p, e = mesh.line((0.0, 0.0), (1.0, 0.0), 4 * n)
                m, exact = HeatModel(p, [Block(e, law, weight=1e-2)]), np.pi**2
            elif name == "triangles":
                p, e, _ = jittered_square(n)
                m, exact = HeatModel(p, [Block(e, law, weight=1e-3)]), np.pi**2
            else:
                p, e, _ = jittered_square(n)
                lawa = HM.Const(k=1.0, cv=1.0)
                lawa.k_perp = lambda T, B=0.0: 0.25 + 0 * np.asarray(T, float)
                m, exact = HeatModel(p, [Block(e, lawa, axis=np.tile([1.0, 0.0], (len(e), 1)))]), 0.25 * np.pi**2
            err.append(abs(lowest_eig(m) / exact - 1.0))
        assert err[1] < 0.35 * err[0], (name, err)
        assert err[1] < 0.04, (name, err)


def test_backward_euler_reproduces_its_own_decay_factor():
    """A cosine mode on a line decays by (1 + lambda_h dt)^-1 per step, lambda_h the DISCRETE eigenvalue: the
    solver must give that to rounding, and the exponential to first order in dt."""
    p, e = mesh.line((0.0, 0.0), (1.0, 0.0), 200)
    m = HeatModel(p, [Block(e, HM.Const(1.0, 1.0))])
    lam = lowest_eig(m)
    mode = np.cos(np.pi * p[:, 0])
    t_end, err = 0.1, []
    for ns in (10, 20, 40):
        T = 10.0 + mode
        for _ in range(ns):
            T, _info = m.step(T, t_end / ns)
        amp = (T - 10.0) @ mode / (mode @ mode)
        assert amp == pytest.approx((1 + lam * t_end / ns) ** -ns, rel=1e-6)
        err.append(abs(amp / np.exp(-lam * t_end) - 1))
    assert err[1] < 0.6 * err[0] and err[2] < 0.6 * err[1]


def test_enthalpy_form_lands_on_the_exact_temperature_for_any_step():
    """Adiabatic heating with cv = a T^3 from 4 K to about 100 K, where a lagged heat capacity overshoots by a
    large factor: the enthalpy form is exact for 1 step as for 8. With a non-uniform source and conduction the
    stored energy equals the energy put in."""
    a, T0, Pv = 0.1, 4.0, 2.5e6
    law = HM.Debye3(a=a, k=1.0)
    p, e, _ = mesh.rectangle(0.0, 0.01, 0.0, 0.01, 3, 3)
    m = HeatModel(p, [Block(e, law)])
    b = m.blocks[0]
    exact = (T0**4 + 4 * Pv * 1.0 / a) ** 0.25
    for ns in (1, 8):
        T = np.full(m.N, T0)
        F = b.load(Pv * b.vol, m.N)
        for _ in range(ns):
            T, _ = m.step(T, 1.0 / ns, F=F)
        assert T.mean() == pytest.approx(exact, rel=1e-5)
        assert np.ptp(T) < 1e-9 * exact
    lagged = T0
    for _ in range(8):
        lagged += 1.0 / 8 * Pv / law.cv(lagged)
    assert lagged > 100 * exact  # what the enthalpy form avoids
    m2 = HeatModel(p, [Block(e, HM.Debye3(a=a, k=0.3))])
    b = m2.blocks[0]
    F = b.load(Pv * b.vol * 3 * p[e, 0].mean(axis=1) / 0.01, m2.N)
    T = np.full(m2.N, T0)
    for _ in range(20):
        T, _ = m2.step(T, 0.05, F=F)
    assert np.ptp(T) > 1.0
    assert m2.energy["stored"] == pytest.approx(m2.energy["source"], rel=1e-9)


def test_convective_cooling_of_a_lumped_body():
    """An isothermal body cooled through h A: T_n = T_ext + dT (1 + dt h A / C)^-n exactly."""
    p, e, ed = mesh.rectangle(0.0, 0.01, 0.0, 0.01, 2, 2)
    nodes, area = mesh.edge_areas(p, np.vstack(list(ed.values())), depth=1.0)
    assert area.sum() == pytest.approx(0.04)
    m = HeatModel(p, [Block(e, HM.Const(k=1e6, cv=2e3))], robin=[Robin(nodes, area, 50.0, 4.2)])
    C, hA, dt, n = 2e3 * 1e-4, 50.0 * 0.04, 0.01, 20
    T = np.full(m.N, 10.0)
    for _ in range(n):
        T, _ = m.step(T, dt)
    assert T.mean() == pytest.approx(4.2 + 5.8 * (1 + dt * hA / C) ** -n, abs=1e-6)
    assert m.energy["stored"] + m.energy["robin"] == pytest.approx(0.0, abs=1e-9)


def test_dirichlet_sector_of_an_annulus_and_the_kirchhoff_transform():
    """Steady conduction between two held arcs of a quarter annulus (Cartesian triangles): T = a ln r + b at
    second order; and with copper's k(T), which varies fivefold from 4 to 20 K, the Kirchhoff variable
    int k dT is the one that is linear in ln r. That is the test of the full Newton Jacobian."""
    r1, r2, T1, T2 = 0.02, 0.05, 4.2, 20.0

    def sector(n):
        q, tri, _ = mesh.rectangle(0.0, 1.0, 0.0, 1.0, n, 4 * n)
        r, th = r1 + (r2 - r1) * q[:, 0], 0.5 * np.pi * q[:, 1]
        return np.column_stack([r * np.cos(th), r * np.sin(th)]), tri, r

    def solve(law, n):
        p, tri, r = sector(n)
        m = HeatModel(p, [Block(tri, law, weight=1e-3)])
        fx = np.flatnonzero((np.abs(r - r1) < 1e-9) | (np.abs(r - r2) < 1e-9))
        T, info = m.step(np.full(m.N, 10.0), 1e6, fixed=fx, T_fixed=np.where(np.abs(r[fx] - r1) < 1e-9, T1, T2), maxit=100)
        assert info["ok"]
        return T, r, m

    a = (T2 - T1) / np.log(r2 / r1)
    err = []
    for n in (8, 16):
        T, r, _ = solve(HM.Const(k=400.0, cv=1e3), n)
        err.append(np.abs(T - (T1 + a * np.log(r / r1))).max())
    assert err[1] < 0.3 * err[0]
    cu = HM.Copper(100.0)
    T, r, m = solve(cu, 24)
    Tg = np.linspace(T1, T2, 4001)
    kg = cu.k(Tg)
    Kir = np.concatenate([[0], np.cumsum(0.5 * (kg[1:] + kg[:-1]) * np.diff(Tg))])
    assert np.abs(np.interp(T, Tg, Kir) - Kir[-1] * np.log(r / r1) / np.log(r2 / r1)).max() < 1e-3 * Kir[-1]
    assert m.stats["exact_factorisations"] == 0


def test_normal_zone_front_travels_at_the_wilson_speed():
    """1D adiabatic front with a step heat generation G above T_t: v = sqrt(G k / (T_t - T0)) / C."""
    Lx, k, C, G, T0, Tt, n, dt, dTs = 0.6, 500.0, 2e4, 2e8, 4.2, 20.0, 480, 2e-4, 0.05
    v_exact = np.sqrt(G * k / (Tt - T0)) / C
    p, e = mesh.line((0.0, 0.0), (Lx, 0.0), n)
    m = HeatModel(p, [Block(e, HM.Const(k=k, cv=C))])
    w = np.zeros(m.N)
    w[m.blocks[0].nodes] = m.blocks[0].lv

    def qfun(T):
        s = np.clip((T - Tt) / dTs + 0.5, 0, 1)  # the generation ramps over dTs
        return G * w * s, G * w * np.where(np.abs(T - Tt) < dTs / 2, 1 / dTs, 0.0)

    T = np.where(p[:, 0] < 0.05, Tt + 5.0, T0)
    t, xs, ts = 0.0, [], []
    while t < 0.12:
        T, _info = m.step(T, dt, qfun=qfun)
        t += dt
        i = np.flatnonzero(T > Tt).max()
        xs.append(p[i, 0] + (T[i] - Tt) / (T[i] - T[i + 1]) * (p[i + 1, 0] - p[i, 0]))
        ts.append(t)
    xs, ts = np.array(xs), np.array(ts)
    v = np.polyfit(ts[ts > 0.04], xs[ts > 0.04], 1)[0]
    assert v == pytest.approx(v_exact, rel=0.04)  # first order in dt: 2 % at dt = 1e-4 in the research code's table


# ------------------------------------------------------------------ axisymmetry
def test_volume_of_a_solid_of_revolution_is_exact():
    r1, r2, H = 0.2, 0.5, 0.3
    p, tri, _ = annulus_zr(r1, r2, H, nr=7, nz=3)
    m = HeatModel(p, [Block(tri, HM.Const(k=1.0, cv=1.0), axisym=True)])
    assert m.axisym
    assert m.volume() == pytest.approx(np.pi * (r2**2 - r1**2) * H, rel=1e-13)
    with pytest.raises(ValueError, match="every block must agree"):
        HeatModel(p, [Block(tri[:5], HM.Const(), axisym=True), Block(tri[5:], HM.Const())])


def test_axisymmetric_nodal_shares_are_exact_and_positive():
    """An equal split (1/m) conserves the total and misplaces (r_i - rbar) / ((m + 1) rbar) of each share."""
    p, tri, _ = annulus_zr(0.01, 0.05, 0.02, nr=4, nz=2)
    b = Block(tri, HM.Const(), axisym=True)
    b._setup(p)
    r = p[tri, 1]
    rbar = r.mean(axis=1)
    np.testing.assert_allclose(b.nw.sum(axis=1), 1.0, atol=1e-14)
    assert np.all(b.nw > 0.0)
    np.testing.assert_allclose(b.nw * b.m - 1.0, (r - rbar[:, None]) / ((b.m + 1) * rbar[:, None]), atol=1e-14)
    assert b.lv.sum() == pytest.approx(b.vol.sum(), rel=1e-13)
    assert np.max(np.abs(b.nw * b.m - 1.0)) > 0.05
    q, tq, _ = annulus_zr(0.0, 0.02, 0.01, nr=3, nz=2)  # elements touching the axis are allowed
    assert HeatModel(q, [Block(tq, HM.Const(), axisym=True)]).volume() == pytest.approx(np.pi * 0.02**2 * 0.01, rel=1e-13)


def test_radial_conduction_is_logarithmic():
    """T(r) = T1 + (T2 - T1) ln(r/r1) / ln(r2/r1), through power 2 pi H k (T1 - T2) / ln(r2/r1). A Cartesian
    stiffness would give a straight line and a power 2.5 % off: this is the test that 2 pi r is in the
    stiffness and not merely in the volume."""
    r1, r2, H, k, T1, T2 = 0.2, 0.5, 0.3, 7.0, 40.0, 10.0
    p, tri, _ = annulus_zr(r1, r2, H, nr=60, nz=2)
    m = HeatModel(p, [Block(tri, HM.Const(k=k, cv=1.0), axisym=True)])
    inner = np.nonzero(np.abs(p[:, 1] - r1) < 1e-12)[0]
    outer = np.nonzero(np.abs(p[:, 1] - r2) < 1e-12)[0]
    fixed = np.concatenate([inner, outer])
    T = m.step(np.full(len(p), T2), 1e9, fixed=fixed, T_fixed=np.concatenate([np.full(len(inner), T1), np.full(len(outer), T2)]))[0]
    ana = T1 + (T2 - T1) * np.log(p[:, 1] / r1) / np.log(r2 / r1)
    assert np.max(np.abs(T - ana)) < 2e-3 * (T1 - T2)
    assert np.max(np.abs(T1 + (T2 - T1) * (p[:, 1] - r1) / (r2 - r1) - ana)) > 0.05 * (T1 - T2)
    flux = m.K(T) @ T
    assert abs(flux[inner].sum()) == pytest.approx(2.0 * np.pi * H * k * (T1 - T2) / np.log(r2 / r1), rel=3e-4)
    assert flux[inner].sum() == pytest.approx(-flux[outer].sum(), rel=1e-9)


def test_axial_conduction_through_a_cylindrical_shell():
    """A line block revolved is a shell with the conducting cross-section 2 pi a t."""
    a, Lz, t, k, dT, nz = 0.25, 0.4, 1e-3, 5.0, 12.0, 40
    p, el = mesh.line((0.0, a), (Lz, a), nz)
    m = HeatModel(p, [Block(el, HM.Const(k=k, cv=1.0), weight=t, axisym=True)])
    assert m.volume() == pytest.approx(2.0 * np.pi * a * t * Lz, rel=1e-13)
    T = m.step(np.zeros(nz + 1), 1e9, fixed=np.array([0, nz]), T_fixed=np.array([dT, 0.0]))[0]
    np.testing.assert_allclose(T, dT * (1.0 - p[:, 0] / Lz), atol=1e-9 * dT)
    assert abs((m.K(T) @ T)[0]) == pytest.approx(k * 2.0 * np.pi * a * t * dT / Lz, rel=1e-9)


def test_flat_limit_against_a_plane_slab():
    d, H, k, dT = 2e-3, 0.01, 3.0, 20.0
    errs = []
    for R in (0.02, 0.2, 2.0):
        p, tri, _ = annulus_zr(R, R + d, H, nr=24, nz=2)
        m = HeatModel(p, [Block(tri, HM.Const(k=k, cv=1.0), axisym=True)])
        inner = np.nonzero(np.abs(p[:, 1] - R) < 1e-12)[0]
        outer = np.nonzero(np.abs(p[:, 1] - (R + d)) < 1e-12)[0]
        T = m.step(np.zeros(len(p)), 1e9, fixed=np.concatenate([inner, outer]),
                   T_fixed=np.concatenate([np.full(len(inner), dT), np.zeros(len(outer))]))[0]  # fmt: skip
        P = abs((m.K(T) @ T)[inner].sum())
        errs.append(abs(P / (k * (2.0 * np.pi * (R + 0.5 * d) * H) * dT / d) - 1.0))
    assert errs[-1] < 1e-6
    assert errs[-1] < errs[-2] < errs[0]


def test_uniform_heating_stays_uniform_in_axisymmetry():
    """The sharp test that ``load`` and the lumped capacity use the SAME nodal shares: both put the right total
    in, so an energy balance cannot tell an equal split from the exact one, but a mismatch makes a radial
    gradient out of a uniform power density."""
    r1, r2, H, a, q = 0.05, 0.09, 0.02, 3.0, 5e4
    p, tri, _ = annulus_zr(r1, r2, H, nr=9, nz=3)
    law = HM.Debye3(a=a, k=0.5)
    b = Block(tri, law, axisym=True)
    m = HeatModel(p, [b])
    T0, t_end = 4.0, 20.0
    for nsteps in (1, 7):
        T = np.full(len(p), T0)
        for _ in range(nsteps):
            T = m.step(T, t_end / nsteps, F=b.load(q * b.vol, m.N))[0]
        assert np.ptp(T) < 1e-9 * T.mean()
        assert T.mean() == pytest.approx(float(law.T_of_h(law.h(T0) + q * t_end)), rel=1e-9)
        assert T.mean() == pytest.approx((T0**4 + 4.0 * q * t_end / a) ** 0.25, rel=1e-5)
    assert m.energy["stored"] == pytest.approx(m.energy["source"], rel=1e-12)
    assert m.energy["source"] == pytest.approx(2 * q * m.volume() * t_end, rel=1e-12)
    equal = np.bincount(tri.ravel(), weights=np.repeat(q * b.vol / 3, 3), minlength=m.N)  # the wrong load
    Tw = m.step(np.full(len(p), T0), t_end, F=equal, commit=False)[0]
    assert np.ptp(Tw) > 1e-4 * Tw.mean()  # 1e-3 here, against 1e-9 with the right shares


def test_boundary_areas_of_revolved_edges_are_exact():
    p = np.array([[0.0, 0.1], [0.0, 0.3], [0.2, 0.3], [0.5, 0.0]])
    nodes, area = mesh.edge_areas(p, [[0, 1], [1, 2], [2, 3]], axisym=True)
    assert list(nodes) == [0, 1, 2, 3]
    cone = np.pi * 0.3 * np.hypot(0.3, 0.3)
    assert area.sum() == pytest.approx(np.pi * (0.3**2 - 0.1**2) + 2 * np.pi * 0.3 * 0.2 + cone, rel=1e-13)
    assert area[3] == pytest.approx(cone / 3, rel=1e-13)  # the node on the axis carries a third of the cone
    _, flat = mesh.edge_areas(p, [[0, 1], [1, 2]], depth=2.0)
    assert flat.sum() == pytest.approx(2.0 * 0.4)


def test_contact_conductance_from_a_contact_resistivity():
    """h = L0 T / rho_ct as a callable, which Robin and Interface accept."""
    h = HM.contact_conductance_wf(1.1e-6)
    assert h(20.0) == pytest.approx(2.44e-8 * 20.0 / 1.1e-6, rel=1e-12)
    assert h(20.0) / h(4.5) == pytest.approx(20.0 / 4.5, rel=1e-14)
    area, dT = 1e-4, 10.0
    p, el = mesh.line((0.0, 0.3), (1e-3, 0.3), 1)
    m = HeatModel(p, [Block(el, HM.Const(k=1e-9, cv=1.0), weight=area, axisym=True)], robin=[Robin(np.array([1]), np.array([area]), h, 0.0)])
    T, info = m.step(np.full(2, dT), 1e9, fixed=np.array([0]), T_fixed=np.array([dT]))
    assert abs(info["book"]["robin"] / 1e9) == pytest.approx(h(T[1]) * area * T[1], rel=1e-6)


# ------------------------------------------------------------------ interfaces between non-matching meshes
def two_strips(ny_a=10, ny_b=17, gap=0.4e-3, r0=0.0):
    """two strips 4 mm wide, side by side across ``gap``, B shifted along the edge and meshed differently"""
    pa, ta, ea = mesh.rectangle(0.0, 4e-3, r0, r0 + 0.3, 1, ny_a)
    pb, tb, eb = mesh.rectangle(4e-3 + gap, 8e-3 + gap, r0 + 0.1, r0 + 0.45, 1, ny_b)
    return np.vstack([pa, pb]), ta, tb + len(pa), ea["x1"], eb["x0"] + len(pa), len(pa)


def test_overlap_integrals_are_exact_on_non_matching_edges():
    p, _ta, _tb, ea, eb, _ = two_strips()
    pr = edge_edge(p, ea, eb, gap=1e-3)
    assert pr["measure"] == pytest.approx(0.2, abs=1e-14)
    y = p[:, 1]
    M = lambda key, na, nb: sum(y[pr[na][:, i]] @ (pr[key][:, i, j] * y[pr[nb][:, j]]) for i in range(2) for j in range(2))
    for key, na, nb in (("Maa", "na", "na"), ("Mab", "na", "nb"), ("Mbb", "nb", "nb")):
        assert M(key, na, nb) == pytest.approx((0.3**3 - 0.1**3) / 3, rel=1e-13)  # int y^2 over the overlap
    f = Interface(pr, h=1.0)
    np.testing.assert_allclose(f.M.sum(axis=2), 0.0, atol=1e-16)  # nothing flows between equal temperatures
    assert len(edge_edge(p, ea, eb, gap=0.2e-3)["na"]) == 0  # the gap is larger than that
    with pytest.raises(ValueError, match="no pairs"):
        Interface(edge_edge(p, ea, eb, gap=0.2e-3), h=1.0)
    with pytest.raises(ValueError, match="either h= or layer="):
        Interface(pr)
    with pytest.raises(ValueError, match="needs layer"):
        Interface(pr, h=1.0, n_layer=2)


def test_two_bodies_equilibrate_through_an_interface_at_the_exact_rate():
    """Two isothermal strips of capacities C1, C2 joined by h A: the difference decays by
    (1 + dt h A (1/C1 + 1/C2))^-1 per step, whatever the two meshes."""
    p, ta, tb, ea, eb, na = two_strips()
    pr = edge_edge(p, ea, eb, gap=1e-3)
    m = HeatModel(p, [Block(ta, HM.Const(k=1e7, cv=1e3)), Block(tb, HM.Const(k=1e7, cv=3e3))], interfaces=[Interface(pr, h=200.0)])
    C1, C2, hA = 1e3 * 4e-3 * 0.3, 3e3 * 4e-3 * 0.35, 200.0 * 0.2
    T = np.where(np.arange(len(p)) < na, 10.0, 4.0)
    dt, n = 2e-3, 25
    for _ in range(n):
        T, _ = m.step(T, dt)
    assert T[na:].mean() - T[:na].mean() == pytest.approx(-6.0 * (1 + dt * hA * (1 / C1 + 1 / C2)) ** -n, abs=1e-4)  # k = 1e7 makes the strips isothermal to 5e-5
    assert abs(m.energy["stored"]) < 1e-6  # nothing enters or leaves: 7 J moved between the strips (rounding of k = 1e7)


def test_layer_capacity_is_in_the_energy_book():
    p, ta, tb, ea, eb, na = two_strips()
    pr = edge_edge(p, ea, eb, gap=1e-3)
    g10 = HM.G10()
    f = Interface(pr, layer=(0.4e-3, g10))
    m = HeatModel(p, [Block(ta, HM.Copper(100.0)), Block(tb, HM.Copper(100.0))], interfaces=[f])
    assert f.cap and f.cap_w.sum() == pytest.approx(0.4e-3 * 0.2, rel=1e-13)  # the layer's volume per metre
    F = np.zeros(m.N)
    F[na:] = 1.0
    T = np.full(m.N, 4.2)
    for _ in range(20):
        T, _ = m.step(T, 0.05, F=F)
    assert m.energy["stored"] == pytest.approx(m.energy["source"], rel=1e-8)
    assert T[na:].mean() > T[:na].mean() > 4.2
    bare = sum(float((b.lv * b.law.h(T[b.nodes])).sum() - (b.lv * b.law.h(np.full(len(b.nodes), 4.2))).sum()) for b in m.blocks)
    assert bare < 0.999 * m.energy["stored"]  # the rest is in the layer


def test_axisymmetric_interface_footprints():
    """Edges along r facing each other across a gap in z (pancake to pancake): the interface area is the annulus
    of the overlap, exactly. Edges along z at two radii (turn to turn): the mid-surface gives the cylindrical
    layer's conductance 2 pi H k / ln(r_b / r_a) to second order in t / r, side A's radius to first order."""
    p, _ta, _tb, ea, eb, _na = two_strips(r0=0.05)
    pr = edge_edge(p, ea, eb, gap=1e-3)
    w = axi_width(pr, p)
    np.testing.assert_allclose(w, axi_width(pr, p, side="a"), rtol=1e-13)
    assert np.sum(pr["length"] * w) == pytest.approx(np.pi * (0.35**2 - 0.15**2), rel=1e-13)
    ra, H, k = 0.03, 0.01, 0.2
    err = {}
    for t in (0.3e-3, 3e-3):
        pa, ela = mesh.line((0.0, ra), (H, ra), 7)
        pb, elb = mesh.line((0.0, ra + t), (H, ra + t), 5)
        q = np.vstack([pa, pb])
        prs = edge_edge(q, ela, elb + len(pa), gap=2 * t)
        exact = 2 * np.pi * H * k / np.log((ra + t) / ra)
        for side in ("mid", "a"):
            f = Interface(prs, h=k / t, width=axi_width(prs, q, side=side))
            T = np.concatenate([np.full(len(pa), 9.0), np.full(len(pb), 8.0)])
            err[(side, t)] = abs(f.heat_flow(T) / exact - 1.0)
    assert err[("mid", 0.3e-3)] < 1e-5 and err[("a", 0.3e-3)] == pytest.approx(0.3e-3 / (2 * ra), rel=0.02)
    assert err[("mid", 3e-3)] == pytest.approx((3e-3 / ra) ** 2 / 12, rel=0.1)
    with pytest.raises(ValueError, match="side must be"):
        axi_width(prs, q, side="b")


@pytest.mark.parametrize("axisym", [False, True])
def test_resolved_insulation_layer_converges_to_a_line_reference(axisym):
    """Two 100 um copper sheets seen edge-on (line blocks on non-matching meshes) across 150 um of Kapton at
    4.2 K, sheet A pulsed. Reference: the same stack as line elements ACROSS the layer, the Kapton resolved by
    200. The interface law (one sub-layer) is more than 1 K off on the heated side; the resolved layer converges
    at second order in the number of sub-layers, with the energy book closed. In axisymmetry the sheets are
    turns at r = 0.5 m, where the curvature is 3e-4 of the answer."""
    t_lay, t_cu, Ly, q, t_pulse, t_end, dt = 150e-6, 100e-6, 10e-3, 1e8, 2e-3, 5e-3, 5e-5
    times = (1e-3, 2e-3, 5e-3)
    cu, kap = HM.Copper(100.0), HM.Kapton()
    r0 = 0.5 if axisym else 0.0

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
    ref = HeatModel(np.column_stack([x, np.zeros_like(x)]), [Block(e[:nc], cu, weight=Ly), Block(e[nc : nc + nref], kap, weight=Ly), Block(e[nc + nref :], cu, weight=Ly)])
    R = march(ref, ref.blocks[0].load(np.full(nc, q * Ly * t_cu / nc), ref.N), np.arange(nc + 1), np.arange(len(x) - nc - 1, len(x)))

    # the sheets: lines along the first coordinate (z in axisymmetry), at r0 and r0 + t_lay
    pa, ea = mesh.line((0.0, r0), (Ly, r0), 5)
    pb, eb = mesh.line((0.0, r0 + t_lay), (Ly, r0 + t_lay), 7)
    p = np.vstack([pa, pb])
    eb = eb + len(pa)
    pr = edge_edge(p, ea, eb, gap=2 * t_lay)
    width = axi_width(pr, p) if axisym else 1.0
    scale = 2 * np.pi * r0 if axisym else 1.0
    err = {}
    for n in (1, 4, 8):
        f = Interface(pr, layer=(t_lay, kap), n_layer=n, width=width)
        m = HeatModel(p, [Block(ea, cu, weight=t_cu, axisym=axisym), Block(eb, cu, weight=t_cu, axisym=axisym)], interfaces=[f])
        bA = m.blocks[0]
        Rn = march(m, bA.load(q * bA.vol, m.N), np.arange(len(pa)), np.arange(len(pa), len(p)))
        err[n] = np.abs(Rn - R).max()
        assert m.N == len(p) + (n - 1) * len(pa)
        assert m.energy["stored"] == pytest.approx(m.energy["source"], rel=1e-9)
        assert m.energy["source"] == pytest.approx(q * t_cu * Ly * t_pulse * scale, rel=1e-9)
    assert err[1] > 1.0
    assert err[4] < 0.3 and err[8] < 0.35 * err[4]


# ------------------------------------------------------------------ the time loop and its report
def test_run_adapts_its_steps_and_fills_a_report(tmp_path):
    p, tri, ed = mesh.rectangle(0.0, 4e-3, 0.02, 0.03, 4, 8)
    cu = HM.Copper(50.0)
    nodes, area = mesh.edge_areas(p, ed["y1"], axisym=True)
    m = HeatModel(p, [Block(tri, cu, axisym=True, name="copper ring")], robin=[Robin(nodes, area, 500.0, 4.2)])
    b = m.blocks[0]
    F = b.load(np.where(p[tri, 1].mean(axis=1) < 0.0225, 2e7, 0.0) * b.vol, m.N)
    pulse = lambda t0, t1: F * np.clip((0.02 - t0) / (t1 - t0), 0.0, 1.0)  # the load averaged over the step
    seen = []
    with RunReport("heat_test", purpose="a heated copper ring cooled on its outer face", path=tmp_path / "heat.html") as rep:
        T = m.run(np.full(m.N, 4.2), 0.05, 1e-4, dT_max=0.5, F_of_t=pulse,
                  record=lambda t, T, info: seen.append(t), report=rep)  # fmt: skip
        np.savetxt(tmp_path / "trace.csv", np.column_stack([m.trace["t"], m.trace["Tmax"]]), header="t_s, Tmax_K", delimiter=",")
        rep.add_data_file(tmp_path / "trace.csv", embed=True)
    tr = m.trace
    assert tr["t"][-1] == pytest.approx(0.05) and len(seen) == len(tr["t"]) - 1 == m.stats["steps"]
    assert np.all(np.diff(tr["t"]) > 0) and np.max(np.abs(np.diff(tr["Tmax"]))) <= 0.5 + 1e-9
    assert np.diff(tr["t"]).max() > 3 * np.diff(tr["t"]).min()  # the step grew
    assert T.max() > 4.3 and tr["Tmax"].max() > T.max()  # heated, then cooling
    assert tr["stored"][-1] == pytest.approx(tr["source"][-1] - tr["robin"][-1], rel=1e-8)
    assert tr["source"][-1] == pytest.approx(F.sum() * 0.02, rel=1e-9)
    assert (tmp_path / "heat.html").stat().st_size > 1e5
    assert rep.rec["missing_sections"] == []
    titles = [r["title"] for r in rep.rec["results"]]
    assert "Energy book" in titles and any(t.startswith("Temperature at the nodes, to scale") for t in titles)
    assert any("copper ring" in mt["role"] for mt in rep.rec["materials"])
    # error-driven steps reach the same state
    m2 = HeatModel(p, [Block(tri, cu, axisym=True)], robin=[Robin(nodes, area, 500.0, 4.2)])
    T2 = m2.run(np.full(m2.N, 4.2), 0.05, 1e-5, dT_max=5.0, F_of_t=pulse, lte=dict(rtol=1e-3, atol=1e-3))
    assert np.max(np.abs(T2 - T)) < 0.05 * (T.max() - 4.2)
    assert m.in_range(T) == {}
