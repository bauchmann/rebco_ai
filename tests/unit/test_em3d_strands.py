"""Strands joined at the ends of an endless cable (``SurfaceMesh(parallel=)``): they share the voltage per
period, and only the sum of their currents is prescribed."""

import json
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.conductors.tape_cables import helical_layers, helical_tapes
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.em3d.mesh import SurfaceMesh, join_meshes
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials.critical_current import KcConst

L = 2e-3


def two_strips(x1=-3e-3, w1=2e-3, x2=2e-3, w2=3e-3, n=6, parallel="all", z2=0.0):
    """Two endless strips along y, centred at x1 and x2 (the second lifted by z2), one period with a seam."""
    a = rect_mesh(np.linspace(x1 - w1 / 2, x1 + w1 / 2, n + 1), np.linspace(0.0, L, 5), periodic=True)
    b = rect_mesh(np.linspace(x2 - w2 / 2, x2 + w2 / 2, n + 1), np.linspace(0.0, L, 5), periodic=True, transform=lambda p: p + np.array([0.0, 0.0, z2]))
    m = join_meshes([a, b], regions="part")
    return m if parallel is None else m.joined(parallel)


def test_joined_strands_in_the_unknown_map():
    """Two strands joined: the first one's current is an unknown, placed after the interior nodes; its column
    is -1 on that strand's second edge and +1 on the last strand's, whose loop is the one terminal left (a strand's
    current I is T = -I on its second edge: positive along the strand, 0.119.0, D58)."""
    free, mesh = two_strips(parallel=None), two_strips()
    assert (free.n_terminals, free.n_shared, len(free.strands)) == (2, 0, 2) and free.terminal_strands == [[0], [1]]
    assert (mesh.n_terminals, mesh.n_shared, mesh.nfree) == (1, 1, free.nfree + 1) and mesh.terminal_strands == [[0, 1]]
    assert np.allclose(mesh.period, [0.0, L, 0.0])
    x = np.zeros(mesh.ndof)
    x[mesh.n_int], x[-1] = 2.0, 5.0  # 2 A in the first strand of 5 A in all
    T = mesh.Q @ x
    assert np.allclose(T[mesh.strands[0]], -2.0) and np.allclose(T[mesh.strands[1]], -3.0)
    np.testing.assert_allclose(mesh.Qstrand @ x, [2.0, 3.0])
    assert mesh.info()["strands_joined"] == [[0, 1]] and two_strips(parallel=[[1, 0]]).terminal_strands == [[1, 0]]
    with pytest.raises(ValueError, match="distinct terminal numbers"):
        two_strips(parallel=[[0, 2]])


def test_periodic_gauge_agrees_with_the_flux_form_for_closed_currents():
    """The applied field's coupling of joined strands is int K . A in a gauge that is periodic. For the
    interior nodes (closed currents) it must be the flux through the basis functions, which the model uses
    otherwise; only the strands' columns differ."""
    free = Model3D(two_strips(parallel=None, z2=1e-3), {0: Ohmic(1e-3), 1: Ohmic(1e-3)}, images=periodic_images(L, 3, axis=1))
    par = Model3D(two_strips(z2=1e-3), {0: Ohmic(1e-3), 1: Ohmic(1e-3)}, images=periodic_images(L, 3, axis=1))
    n = par.mesh.n_int
    np.testing.assert_allclose(par.b_all[:n], free.b_all[:n], rtol=0, atol=1e-12 * np.abs(free.b_all).max())
    d = par.mesh.period / np.linalg.norm(par.mesh.period)
    for k in range(3):  # and the columns of the strands are int K . A with the same A, element by element
        e = np.eye(3)[k]
        A = 0.5 * (e @ d) * np.cross(d[None, :], par.mesh.cent) + np.outer(par.mesh.cent @ np.cross(d, e), d)
        x = np.zeros(par.N + par.nt)
        x[n] = 1.0
        assert par.b_all[n, k] == pytest.approx(float(np.sum(par.K(x) * A * par.mesh.area[:, None])), rel=1e-12, abs=1e-18)


@pytest.mark.parametrize("z2", [0.0, 1e-3])
def test_circulating_current_of_two_joined_strips_in_a_field_ramp(z2):
    """Two ohmic strips joined at infinity, no transport current, in a perpendicular field ramped at a constant
    rate. Once the inductive transient is over, E_y = dB/dt (x - c) on both strips with ONE constant c (the
    common voltage), and the currents add to zero: I_1 = dB/dt g_1 (x_1 - c), g = width / sheet resistance,
    c = (g_1 x_1 + g_2 x_2) / (g_1 + g_2). It is the flux BETWEEN the strips that drives it, which the surface of
    neither holds: with the flux through the basis functions alone the current comes out as +0.67 mA instead of -6.67 mA. Not joined,
    each strip carries none. (z2: the second strip lifted, where the flux between them is the same.)"""
    x1, w1, x2, w2, R1, R2, Bdot = -3e-3, 2e-3, 2e-3, 3e-3, 1e-3, 3e-3, 2.0
    m = Model3D(two_strips(x1, w1, x2, w2, z2=z2), {0: Ohmic(R1), 1: Ohmic(R2)}, images=periodic_images(L, 8, axis=1))
    assert m.nt == 1 and m.mesh.n_shared == 1
    tau = 4e-7 * np.pi * 3e-3 / 1e-3
    r = m.run(lambda t: np.array([0.0, 0.0, Bdot * t]), 60 * tau, dt_max=3 * tau, record=[60 * tau], scheme="euler")[-1]
    g1, g2 = w1 / R1, w2 / R2
    c = (g1 * x1 + g2 * x2) / (g1 + g2)
    I = m.strand_currents(r["x"])
    assert I[0] + I[1] == pytest.approx(0.0, abs=1e-12 * abs(I[0]))
    assert abs(I[0]) == pytest.approx(Bdot * g1 * abs(x1 - c), rel=1e-6)
    # Lenz: the loop's own field opposes the rise of Bz between the strips, so the strip at the larger x carries +y... checked below by the sign of the moment
    K = m.K(r["x"])
    assert float(np.sum(m.mesh.area * (m.mesh.cent[:, 0] * K[:, 1]))) < 0.0  # m_z < 0 against dBz/dt > 0
    # the same strips not joined carry no net current each, and lose less
    free = Model3D(two_strips(x1, w1, x2, w2, z2=z2, parallel=None), {0: Ohmic(R1), 1: Ohmic(R2)}, images=periodic_images(L, 8, axis=1))
    r0 = free.run(lambda t: np.array([0.0, 0.0, Bdot * t]), 60 * tau, dt_max=3 * tau, record=[60 * tau], scheme="euler")[-1]
    np.testing.assert_allclose(free.strand_currents(r0["x"]), 0.0, atol=1e-15)
    p = lambda mod, x: float(mod.resistive(x)[0] @ x)
    Pj = Bdot**2 * (L * (w1**3 / R1 + w2**3 / R2) / 12.0)  # each strip's own eddy currents, per period
    assert p(free, r0["x"]) == pytest.approx(Pj, rel=0.03)
    assert p(m, r["x"]) == pytest.approx(Pj + Bdot**2 * L * (g1 * (x1 - c) ** 2 + g2 * (x2 - c) ** 2), rel=0.03)


def test_transport_current_splits_by_resistance_and_the_books_close():
    """A transport current through two joined ohmic strips ends up shared as the conductances (DC), having
    started shared as the inductances. The supply's work is the loss plus the stored energy (trapezoid books)."""
    R1, R2, w1, w2 = 1e-3, 3e-3, 2e-3, 3e-3
    m = Model3D(two_strips(w1=w1, w2=w2), {0: Ohmic(R1), 1: Ohmic(R2)}, images=periodic_images(L, 8, axis=1))
    tau = 4e-7 * np.pi * 3e-3 / 1e-3
    cur = lambda t: np.array([10.0 * min(t / (0.2 * tau), 1.0)])
    out = m.run(None, 80 * tau, currents=cur, breakpoints=[0.2 * tau], dt_max=2 * tau, record=[0.2 * tau, 80 * tau])
    g1, g2 = w1 / R1, w2 / R2
    I_early, I_late = m.strand_currents(out[0]["x"]), m.strand_currents(out[-1]["x"])
    np.testing.assert_allclose(I_late, 10.0 * np.array([g1, g2]) / (g1 + g2), rtol=1e-6)
    assert I_early.sum() == pytest.approx(10.0, rel=1e-12) and abs(I_early[0] / 10.0 - g1 / (g1 + g2)) > 0.05  # not the DC share yet (57 % against 67 %)
    r = out[-1]
    assert r["Wsrctr"] == pytest.approx(r["Qtr"] + r["W"], rel=2e-3)
    assert r["V"][0] == pytest.approx(10.0 * L / (g1 + g2), rel=1e-6)  # the common voltage per period


# ------------------------------------------------------------------ against the research code's strand solver
REF = json.loads((Path(__file__).parent / "data" / "em3d_strand_reference.json").read_text())


@pytest.mark.parametrize("name", list(REF["cases"]))
def test_joined_tapes_of_a_cable_match_the_research_code(name):
    """Endless cables whose tapes are joined at the ends, in a transverse AC field with a transport current: one
    layer of three striated tapes, and two layers of two tapes with opposite helicity, against the research
    code's ``surfT_pc.StrandProblem(connection="parallel")`` on the same mesh (``data/make_em3d_strand_reference.py``,
    tolerances tightened): the stream function at the end of a period, the loss, the tapes' currents through the
    period and the voltage per period.
    The research code's positive current is T = +I on a strand's second edge, ours T = -I since 0.119.0 (D58): its
    run is ours with the current reversed, and its strand currents and voltage are ours with the other sign."""
    c, g = REF["cases"][name], REF["geo"]
    mesh, info = helical_layers(g["R"], g["p"], c["counts"], g["nfil"], g["wf"], g["wg"], dr=g["dr"], phase=g["phase"], cf=g["cf"], cg=1, ns=g["ns"], parallel="all")
    if len(c["counts"]) > 1:
        # The research code's mesh of a left-handed layer: the right-handed one mirrored and its triangles' corners
        # swapped. There a strand current of one sign runs the OTHER way along z than in the right-handed layer, so
        # the joined cable's two layers carry opposite currents: its fault, ours up to 0.117.2 (KNOWN_ISSUES 0.118.0).
        # Rebuilt here because the comparison is of the operators on the same mesh, which it still is.
        parts = []
        for i, nt in enumerate(c["counts"]):
            part, _ = helical_tapes(g["R"] + i * g["dr"], g["p"], nt, g["nfil"], g["wf"], g["wg"], cf=g["cf"], cg=1, ns=g["ns"], phase0=g["phase"] * i)
            if i % 2:
                p_ = part.p * np.array([1.0, -1.0, 1.0])
                part = SurfaceMesh(p_, part.t[:, [0, 2, 1]], part.region, merge=part.merge)
            parts.append(part)
        mesh = join_meshes(parts).joined("all")
    assert np.abs(mesh.p - np.array(c["p"])).max() < 1e-12 * g["p"] and np.array_equal(mesh.t, np.array(c["t"]))
    n = sum(c["counts"])
    assert (len(mesh.strands), mesh.n_shared, mesh.n_terminals) == (n, n - 1, 1) and [lay["helicity"] for lay in info["layers"]] == [1, -1][: len(c["counts"])]
    laws = {0: PowerLaw(KcConst(1.0), n=REF["n"], Ec=MU0), 1: Ohmic(MU0 * REF["rho_g"])}
    m = Model3D(mesh, laws, images=periodic_images(info["period"], REF["K"], axis=2), self_term=4, far_points=1)  # the research code's operator
    rec = np.array(c["rec"])
    got = []
    r = m.run(lambda t: np.array([MU0 * REF["Hm"] * np.sin(2 * np.pi * t), 0.0, 0.0]), 1.0, record=[1.0], dt_max=1.0 / REF["steps"], scheme="euler", dt_corner=False,
              currents=lambda t: np.array([-REF["I0"] * np.sin(2 * np.pi * t)]), callback=lambda mod, x, t: got.append((t, *(-mod.strand_currents(x)))))[-1]  # fmt: skip
    got = np.array(got)
    assert len(got) == REF["steps"] and np.allclose(got[:, 0], rec[:, 0])
    assert np.max(np.abs(r["T"] - np.array(c["T"]))) < 1e-7 * np.abs(c["T"]).max()
    np.testing.assert_allclose(got[:, 1:], rec[:, 3:], rtol=0, atol=1e-7 * REF["I0"])
    assert r["Qtr"] / MU0 == pytest.approx(rec[-1, 1], rel=1e-7)
    assert -r["V"][0] / MU0 == pytest.approx(rec[-1, 2], rel=1e-6)
    assert m.nrej == 0 and m.stats["gmres_failures"] == 0


# ------------------------------------------------------------------ joined strands in contact
def stacked(ny=16, parallel="all"):
    """Two endless strips of the same width on top of each other, 0.1 mm apart; the lower one has a resistive
    stretch over a quarter of the period (region 1)."""
    xe, ye = np.linspace(-1e-3, 1e-3, 5), np.linspace(0.0, 8e-3, ny + 1)
    reg = np.zeros((ny, 4), int)
    reg[(ye[:-1] >= 3e-3 - 1e-12) & (ye[1:] <= 5e-3 + 1e-12)] = 1
    a = rect_mesh(xe, ye, periodic=True, region=reg)
    b = rect_mesh(xe, ye, periodic=True, region=np.full((ny, 4), 2), transform=lambda p: p + np.array([0.0, 0.0, 1e-4]))
    m = join_meshes([a, b])
    return m if parallel is None else m.joined(parallel)


def ladder(GA, GB, gc, I, Lp):
    """Two resistive lines along y joined by a distributed contact, one period: node potentials phi_A, phi_B on
    a uniform grid with phi(Lp) = phi(0) - U; GA (cells): the lines' conductance times length (S m), gc: the
    contact's conductance per length (S / m). Returns the voltage per period and the loss per period in the lines
    and in the contact, for the total current I."""
    n = len(GA)
    h = Lp / n
    A = np.zeros((2 * n + 1, 2 * n + 1))  # unknowns: phi_A (n), phi_B (n), U
    rhs = np.zeros(2 * n + 1)
    for line, G in enumerate((GA, GB)):
        for i in range(n):  # cell i between nodes i and i + 1 (node n = node 0, lower by U)
            a_, b_ = line * n + i, line * n + (i + 1) % n
            g = G[i] / h
            for r_, s_ in ((a_, 1.0), (b_, -1.0)):
                A[r_, a_] += s_ * g
                A[r_, b_] -= s_ * g
                if i == n - 1:
                    A[r_, 2 * n] += s_ * g  # phi at node n is phi_0 - U
    for i in range(n):  # the contact, lumped at the nodes
        A[i, i] += gc * h
        A[i, n + i] -= gc * h
        A[n + i, n + i] += gc * h
        A[n + i, i] -= gc * h
    # the total current through the cut in cell 0, and phi_B(0) = 0
    A[2 * n, 0], A[2 * n, 1], A[2 * n, n], A[2 * n, n + 1] = GA[0] / h, -GA[0] / h, GB[0] / h, -GB[0] / h
    rhs[2 * n] = I
    A[n, :] = 0.0
    A[n, n] = 1.0
    x = np.linalg.solve(A, rhs)
    pa, pb, U = x[:n], x[n : 2 * n], x[2 * n]
    ea = np.diff(np.append(pa, pa[0] - U)) / h
    eb = np.diff(np.append(pb, pb[0] - U)) / h
    return U, float(np.sum(GA * ea**2 + GB * eb**2) * h), float(gc * h * np.sum((pa - pb) ** 2))


def test_joined_strands_in_contact_bypass_a_resistive_stretch():
    """Two stacked strips joined at the ends and in contact along their faces; the lower one has a stretch a
    hundred times more resistive. In the DC limit this is two resistive lines with a distributed contact (a
    ladder, solved here on 1600 cells): the voltage per period and the losses in the strips and in the contact
    agree within 2 % and 6 % on 16 cells per period (measured: voltage -1.4, -0.39, -0.10 % and contact loss +4.5,
    +1.8, +0.5 % on 16, 32, 64 cells: second order). A contact of very high resistance changes nothing, and endless
    strands in contact that are NOT joined are refused (their potential difference would not be periodic)."""
    RA, RB, rho_c, I, w, Lp = 1e-4, 4e-4, 2e-10, 10.0, 2e-3, 8e-3
    laws = {0: Ohmic(RA), 1: Ohmic(100 * RA), 2: Ohmic(RB)}
    img = periodic_images(Lp, 4, axis=1)
    tau = 4e-7 * np.pi * w / RA
    cur = lambda t: np.array([I * min(t / tau, 1.0)])
    run = lambda mod: mod.run(None, 200 * tau, currents=cur, breakpoints=[tau], dt_max=10 * tau, record=[200 * tau])[-1]
    m = Model3D(stacked(), laws, images=img, contacts=[(0, 2, rho_c), (1, 2, rho_c)])
    r = run(m)
    n = 1600
    yc = (np.arange(n) + 0.5) * Lp / n
    GA = np.where((yc > 3e-3) & (yc < 5e-3), w / (100 * RA), w / RA)
    U, P_lines, P_contact = ladder(GA, np.full(n, w / RB), w / rho_c, I, Lp)
    p_sheets = float(m.resistive(r["x"])[0] @ r["x"])
    assert r["V"][0] == pytest.approx(U, rel=0.02)
    assert I * r["V"][0] == pytest.approx(P_lines + P_contact, rel=0.02)
    assert I * r["V"][0] - p_sheets == pytest.approx(P_contact, rel=0.06) and P_contact > 0.05 * P_lines
    # no contact: the strips share the current once and for all, at a higher voltage
    r0 = run(Model3D(stacked(), laws, images=img))
    U0 = I / (1.0 / (np.sum(1.0 / GA) * Lp / n) + w / (RB * Lp))
    assert r0["V"][0] == pytest.approx(U0, rel=1e-6) and U0 > 1.2 * U
    weak = run(Model3D(stacked(), laws, images=img, contacts=[(0, 2, 1e6 * rho_c), (1, 2, 1e6 * rho_c)]))
    assert weak["V"][0] == pytest.approx(r0["V"][0], rel=1e-4)
    with pytest.raises(ValueError, match="not joined"):
        Model3D(stacked(parallel=None), laws, images=img, contacts=[(0, 2, rho_c), (1, 2, rho_c)])


@pytest.mark.parametrize("counts, alternate, parallel", [([6], False, "all"), ([6, 6], False, "all"), ([6, 6], True, "all"), ([6, 6, 6], True, "all"), ([6, 6], True, None)])
def test_layers_of_either_hand_carry_the_transport_current_the_same_way(counts, alternate, parallel):
    """Found by the cable project on 2026-12-19: up to 0.117.2 a left-handed layer carried a strand current of one
    sign the OTHER way along the cable than a right-handed one, and layers joined at the cable's ends
    (``parallel="all"``) then held the signed sum: 1000 A asked for gave -500 and +500 A in two layers, -435, +500 and
    -65 A in three, and no field outside. The resolved model and the striated sheet shared it, so their agreement did
    not show it; the research code has it too.

    1000 A ramped into layers of six tapes 50 um apart, no applied field. Asked: every layer's axial current has the
    sign of the total; the layers' sum is the current asked for to 1e-6; the field at 20 mm from the axis is that
    of a wire, mu0 I / (2 pi r), to 1e-3 (the tapes' helix adds an axial field outside that falls off with the pitch;
    measured 2e-5); the normals point outwards in both hands; a positive current runs along ``direction``, towards
    +z (0.119.0, D58: the other way before)."""
    R0, pitch, I = 2.7975e-3, 20.73e-3, 1000.0
    mesh, info = helical_layers(R0, pitch, counts, 1, 2e-3, 0.0, dr=5e-5, phase=0.37, alternate=alternate, parallel=parallel, cf=3, ns=16)
    m = Model3D(mesh, PowerLaw(KcConst(3e5), n=30.0), images=periodic_images(pitch, 30, axis=2), self_field=False)
    m.run(None, 10.0, currents=lambda t: np.full(m.nt, I * t / 10.0), dt_max=5.0)
    x, lay = m.last["x"], info["layer_of_tri"]
    K, total = m.K(x), I * m.nt
    axial = np.array([(mesh.area * K[:, 2])[lay == i].sum() / pitch for i in range(len(counts))])
    assert np.all(axial > 0.0) and axial.sum() == pytest.approx(total, rel=1e-6)
    assert np.all(mesh.area * np.sum(K * info["direction"], axis=1) >= 0.0) or parallel is not None
    B = np.asarray(m.field_at(x, np.array([[0.02, 0.0, 0.5 * pitch]])))[0]
    assert B[1] == pytest.approx(MU0 * total / (2 * np.pi * 0.02), rel=1e-3) and abs(B[0]) < 1e-3 * abs(B[1])
    radial = mesh.cent * np.array([1.0, 1.0, 0.0])
    assert np.all(np.sum(mesh.n * radial, axis=1) > 0.0)
    if alternate:
        assert [la["helicity"] for la in info["layers"]] == [1, -1, 1][: len(counts)]
