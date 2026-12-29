"""Nonlinear iron by FEM-BEM (``em2d.iron``) and its coupling into ``Model2D``: against the old code
(tests/unit/data/em2d_iron_reference.json, old-code commit 291f50c) and, independently of it, against the two
boundary-element identities, the method of images, a ball in a uniform field, mirror symmetry, reciprocity and
the energy balance.

Tolerances against the old code.
Cartesian: the kernels are the same closed forms, so operators agree to 1e-12 and iron states to 1e-9 (the
iron's Newton stops at 1e-10 of the source potential). Coupled runs: as in test_em2d_model.py, 1e-6 of scale.
Axisymmetric: the double-layer kernel is not the old one in its quadrature (a rule graded towards the foot of
a close point instead of plain Gauss, test_kernels_ring.py) and in its gradient next to the axis. At the
collocation points and at the field points of these cases (none within a few edge lengths of the axis, none
closer to an edge than a tenth of its length) the old kernel was accurate too: measured differences are 8e-9
in the boundary matrix, 4e-8 in the iron state, 1e-8 in the fields. 1e-6 is asked for. The identity "double
layer of a constant = 1/2" holds to 2e-9 in the old code and to rounding here.
The exception is iron that TOUCHES THE AXIS (the ball): on an edge that ends on the axis the old self term of
the double layer was 1.3e-4 off (5e-6 absolute against brute-force quadrature; 8e-11 here,
test_kernels_ring.py), because the radius varies from zero to twice its mean along such an edge and the old
plain Gauss rule could not follow the remainder. The ball's states differ by 1.5e-5 for that reason; 1e-4 is
asked for there.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.circuits import Diagonal
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em2d import MU0, Model2D, Sheet
from rebco_ai.em2d.iron import (
    Iron,
    IronAxisymmetric,
    IronCartesian,
    IronMesh,
    axi_ball_mesh,
    axi_torus_mesh,
    disc_mesh,
)
from rebco_ai.kernels import log2d, ring
from rebco_ai.materials.bh import NU0, BHCurve
from rebco_ai.materials.critical_current import KcConst, KcKim
from rebco_ai.post.report import RunReport

REF = json.loads((Path(__file__).parent / "data" / "em2d_iron_reference.json").read_text())
BH_B, BH_H = np.array(REF["BH"]["B"]), np.array(REF["BH"]["H"])
PTS = np.array([[0.0, 0.08], [0.0, -0.12], [0.07, 0.03], [-0.09, 0.0], [0.12, 0.05]])
PZ, PR = np.array([0.05, 0.0, 0.3, -0.2]), np.array([0.0, 0.1, 0.05, 0.4]) + 1e-3
BARREL = dict(r0=0.20, r1=0.30, z0=-0.12, z1=0.12)


def stored_mesh(name):
    d = REF[name]["mesh"]
    return IronMesh(d["p"], d["tri"], d["iface"], d["dir_nodes"])


def close(got, want, rel, floor=0.0, msg=""):
    want = np.asarray(want, float)
    np.testing.assert_allclose(got, want, rtol=0, atol=rel * np.max(np.abs(want)) + floor, err_msg=msg)


def check_records(name, out, m, rel=1e-6, skip=("Dnum",)):
    r = REF[name]
    assert (m.nsteps, m.nrej, m.N, m.Ne) == (r["nsteps"], r["nrej"], r["N"], r["Ne"])
    for a, b in zip(out, r["records"], strict=True):
        assert a["t"] == pytest.approx(b["t"], abs=1e-12)
        for k in ("x", "u", "I"):
            close(a[k], b[k], rel, 1e-13 if k == "u" else 1e-11, f"{name} {k}")
        for k in ("Q", "W", "Wsrc", "Dnum", "Wext", "Qtr"):
            if k not in skip:
                scale = max(abs(x[k]) for x in r["records"]) or 1.0
                assert a[k] == pytest.approx(b[k], rel=max(rel, 1e-6), abs=1e-9 * scale), (name, k)


# ------------------------------------------------------------------ the B-H curve
def test_bh_curve_interpolation_energy_and_packing(tmp_path):
    bh = BHCurve(BH_B, BH_H, source="test points")
    for B, H in zip(BH_B[1:], BH_H[1:], strict=True):
        assert bh.H_of_B(B) == pytest.approx(H, rel=1e-13)
    assert bh.nu_of(0.0)[0] == pytest.approx(BH_H[1] / BH_B[1])  # constant initial permeability
    for Bx in (10.0, 50.0):  # the nodes of the continuation lie on the free-space slope
        assert bh.H_of_B(Bx) == pytest.approx(BH_H[-1] + (Bx - BH_B[-1]) * NU0, rel=1e-12)
    b2 = np.linspace(0.0, 9.0, 4001)
    w = bh.w_of(b2)
    np.testing.assert_allclose(np.gradient(w, b2)[5:-5], 0.5 * bh.nu_of(b2)[0][5:-5], rtol=2e-3)  # dw/d(b2) = nu / 2
    assert not bh.is_linear and bh.info()["mu_r_initial"] == pytest.approx(0.2 / 100.0 / MU0)
    lin = BHCurve.linear(500.0)
    assert lin.is_linear and lin.nu_of(np.array([0.0, 4.0]))[0] == pytest.approx(NU0 / 500.0) and lin.w_of(4.0) == pytest.approx(0.5 * NU0 / 500.0 * 4.0)
    np.savetxt(tmp_path / "bh.txt", np.column_stack([BH_B, BH_H]))
    packed = BHCurve.from_file(tmp_path / "bh.txt", pack=0.98)
    assert packed.H_of_B(0.98 * 1.6 + 0.02 * MU0 * 3000.0) == pytest.approx(3000.0, rel=1e-12)  # iron and gaps in parallel
    with pytest.raises(ValueError, match="increase strictly"):
        BHCurve([0.0, 1.0, 0.9], [0.0, 100.0, 200.0])


def test_bh_curve_packing_from_arrays_equals_from_file_and_reaches_the_report(tmp_path):
    """BHCurve(B, H, pack=) and BHCurve.from_file(fname, pack=) are the same curve (one code path now, so to
    rounding: 1e-15), and the packing factor is in the run report's material entry."""
    from rebco_ai.post import report

    np.savetxt(tmp_path / "bh.txt", np.column_stack([BH_B, BH_H]), fmt="%.17g")
    arr, fil = BHCurve(BH_B, BH_H, pack=0.985), BHCurve.from_file(tmp_path / "bh.txt", pack=0.985)
    for a, b in ((arr.b2, fil.b2), (arr.nu, fil.nu), *zip(arr.points, fil.points, strict=True)):
        np.testing.assert_allclose(a, b, rtol=1e-15, atol=0.0)
    assert arr.pack == fil.pack == 0.985 and BHCurve(BH_B, BH_H).pack == 1.0
    assert arr.H_of_B(0.985 * 1.6 + 0.015 * MU0 * 3000.0) == pytest.approx(3000.0, rel=1e-12)  # iron and gaps in parallel
    with pytest.raises(ValueError, match="packing factor"):
        BHCurve(BH_B, BH_H, pack=1.2)
    with report.RunReport("bh_pack", purpose="unit test: packing factor in the report", path=tmp_path / "bh_pack.html") as rep:
        rep.add_material(arr, role="yoke")
    (entry,) = report.load(tmp_path / "bh_pack.html")["materials"]
    assert entry["role"] == "yoke" and entry["info"]["packing_factor"] == 0.985


# ------------------------------------------------------------------ Cartesian, against the old code
@pytest.mark.parametrize("name", ["lin", "nl"])
def test_cartesian_ring_operators_and_static_solve_match_the_old_code(name):
    r = REF["cart_ring_" + name]
    bh = BHCurve.linear(1000.0) if name == "lin" else BHCurve(BH_B, BH_H)
    fe = Iron(stored_mesh("cart_ring_" + name), bh)
    m = Model2D([Sheet((0.08, -2e-3), (0.08, 2e-3), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], iron=fe)
    x = m.Uinc @ np.array([r["I"]])
    st = fe.solve(m.Dx @ x)
    assert st["its"] == r["state"]["its"] and st["converged"]
    for k in ("A", "q") if name == "lin" else ("A", "q", "b2"):
        close(st[k], r["state"][k], 1e-9, msg=k)
    # |B|^2 of the state belongs to the returned potential (the old code returned that of the previous Newton
    # iterate: zero for linear iron solved from a cold start)
    bx_fe, by_fe = fe.B_iron(st)
    np.testing.assert_allclose(st["b2"], bx_fe**2 + by_fe**2, rtol=1e-12)
    assert st["b2"].max() > 0.0
    bx, by = fe.B_points(st, PTS[:, 0], PTS[:, 1])
    close(bx, r["Bx"], 1e-9)
    close(by, r["By"], 1e-9)
    bsx, bsy = fe.B_sheets(st)
    close(bsx, r["Bsx"], 1e-9)
    close(bsy, r["Bsy"], 1e-9)
    close(fe.Ar_sheets(st), r["Ar"], 1e-9)
    close(fe.A_points(st, PTS[:, 0], PTS[:, 1]), r["A_pts"], 1e-9)
    close(fe.linearization(st)[0], r["U"], 1e-8)
    assert m.energy_total(x, st) == pytest.approx(r["energy_total"], rel=1e-9)
    assert fe.iron_energy_correction(st) == pytest.approx(r["energy_corr"], rel=1e-8, abs=1e-12)
    if name == "lin":
        for key, got in (("V", fe.V[:6, :12]), ("KA", fe.KA[:6, :12]), ("S", fe.S[:6]), ("Rq", fe.Rq[:, :8]), ("RA", fe.RA[:, :8])):
            close(got, r[key], 1e-12, msg=key)
        close(m.shielded_state(np.array([100.0])), r["x_shielded"], 1e-9)
    else:
        assert np.sqrt(st["b2"].max()) > 1.6 and fe.iron_energy_correction(st) < 0.0  # saturated


def quarter_model(law=None):
    law = PowerLaw(KcKim(B0=0.5, layers=2.0), n=25.0) if law is None else law
    sheets = [Sheet((0.030 + 0.3e-3 * j, 0.002), (0.030 + 0.3e-3 * j, 0.012), law, group=0, ne=12, grade=0.6) for j in range(3)]
    return Model2D(sheets, [dict(circuit=0, weight=1.0)], images=log2d.Images.quarter_odd(), iron=Iron(stored_mesh("cart_quarter_run"), BHCurve(BH_B, BH_H)),
                   aperture=dict(x0=0.0, y0=0.0, R_ref=0.015, npts=64))  # fmt: skip


@pytest.mark.parametrize("linear", ["krylov", "direct"])
def test_cartesian_run_with_a_saturating_yoke_matches_the_old_code(linear):
    """Three sheets joined in parallel inside a thin iron shell that the ramp takes to 1.9 T: quarter symmetry
    with held nodes on both axes, Kc(B) with the iron's field in it and in the Newton Jacobian, the iron's
    linearization in the sheet solver's Jacobian, harmonics including the iron's field."""
    r = REF["cart_quarter_run"]
    m = quarter_model()
    m.linear = linear
    cur = lambda t: np.array([min(t, 10.0) * 1200.0])
    out = m.run(cur, 20.0, breakpoints=[10.0], record=[5.0, 10.0, 20.0], dt_max=5.0, dI_max=600.0, dt_plateau=(0.5, 1.5), scheme="euler")
    check_records("cart_quarter_run", out, m)
    for a, (re, im) in zip(out, r["C"], strict=True):  # quarter symmetry about the centre: only a2, a4, ... exist
        close(a["C"].imag, im, 1e-6)
        close(a["C"].real, re, 0.0, 1e-12)
        assert np.max(np.abs(a["C"].real)) < 1e-12 < 1e-6 * np.max(np.abs(a["C"].imag))
    st = m.iron.state
    close(st["A"], r["iron"]["A"], 1e-6)
    close(st["q"], r["iron"]["q"], 1e-6)
    assert np.sqrt(st["b2"].max()) == pytest.approx(r["b_max"], rel=1e-6) and r["b_max"] > 1.9
    assert m.energy_total(out[-1]["x"], st) == pytest.approx(r["energy_total"], rel=1e-6)
    assert out[-1]["Wtot"] == pytest.approx(r["energy_total"], rel=1e-6)
    assert m.iron.stats["solves"] > 50 and m.iron.stats["linearizations"] > 3


def test_cartesian_run_with_lagged_kc_matches_the_old_code():
    m = quarter_model()
    m.jc_newton = False
    out = m.run(lambda t: np.array([min(t, 10.0) * 1200.0]), 10.0, record=[10.0], dt_max=5.0, dI_max=600.0, dt_plateau=(0.5, 1.5), scheme="euler")
    check_records("cart_quarter_picard", out, m, rel=1e-5)  # the fixed-point loop stops at 1e-4 in Kc


# ------------------------------------------------------------------ Cartesian, independent
class Stub:
    """the least a model must offer the iron: one tiny sheet element standing for a line current at (x, y)"""

    def __init__(self, x, y, length=1e-5):
        self.E = np.array([[x - length / 2, y, x + length / 2, y]])
        self.xc, self.yc, self.h = np.array([x]), np.array([y]), np.array([length])
        self.Ne, self.images, self.length = 1, log2d.NO_IMAGES, length
        self.metric = type("M", (), dict(axisym=False, name="cart"))()


def test_bem_identities_on_a_disc():
    """The first two things to check when a coupled answer is wrong: the double layer of a constant on a closed
    curve (normal into the iron) is 1/2 at a boundary point, and Green's identity holds for a potential that
    is harmonic inside the iron (here that of a line current outside the disc)."""
    mesh = disc_mesh(0.05, nr=10, nt=64)
    fe = Iron(mesh, BHCurve.linear(1.0))
    fe.attach(Stub(0.1, 0.0))
    np.testing.assert_allclose(fe.KA @ np.ones(fe.NG), 0.5, atol=1e-12)
    I, x0 = 1000.0, 0.1
    pg, xm = mesh.p[fe.gnodes], fe.xm
    Ag = -MU0 * I / (2 * np.pi) * np.log(np.hypot(pg[:, 0] - x0, pg[:, 1]))
    q = -MU0 * I / (2 * np.pi) * ((xm[:, 0] - x0) * mesh.n[:, 0] + xm[:, 1] * mesh.n[:, 1]) / ((xm[:, 0] - x0) ** 2 + xm[:, 1] ** 2)
    As = fe.S @ np.array([I / 1e-5])
    assert np.max(np.abs(fe.BA @ Ag - fe.V @ q - As)) < 2e-3 * np.max(np.abs(As))  # P1 on 64 chords of the circle


@pytest.mark.parametrize("mur", [10.0, 1000.0])
def test_line_current_beside_a_linear_cylinder_against_images(mur):
    """Outside a cylinder of radius R and permeability mu_r, a line current I at distance d sees the images
    k I at R^2 / d and -k I at the centre, k = (mu_r - 1) / (mu_r + 1)."""
    R0, d, I = 0.05, 0.1, 1000.0
    stub = Stub(d, 0.0)
    fe = Iron(disc_mesh(R0, nr=12, nt=96), BHCurve.linear(mur))
    fe.attach(stub)
    st = fe.solve(np.array([I / stub.length]))
    k, b = (mur - 1) / (mur + 1), R0**2 / d
    bx, by = fe.B_points(st, PTS[:4, 0], PTS[:4, 1])

    def line(I0, x0, px, py):
        r2 = (px - x0) ** 2 + py**2
        return np.array([-MU0 * I0 / (2 * np.pi) * py / r2, MU0 * I0 / (2 * np.pi) * (px - x0) / r2])

    for (px, py), Bx, By in zip(PTS[:4], bx, by, strict=True):
        ana = line(k * I, b, px, py) + line(-k * I, 0.0, px, py)
        assert np.hypot(Bx - ana[0], By - ana[1]) < 2e-3 * np.hypot(*ana)


def test_harmonics_include_the_iron_and_follow_the_image_rule():
    """A go-and-return pair of line currents at +-a inside an iron ring of inner radius Rs and very large
    permeability: each harmonic n of the pair is multiplied by 1 + (a / Rs)^(2n) (image currents at Rs^2 / a).
    Only odd n exist for the pair."""
    a, Rs, I = 0.01, 0.03, 1000.0
    sheets = [Sheet((a, -1e-5), (a, 1e-5), Ohmic(1e-9), group=0, ne=1)]
    mk = lambda iron: Model2D(sheets, [dict(circuit=0, weight=1.0)], images=log2d.Images.half_odd_x(), iron=iron, aperture=dict(x0=0.0, y0=0.0, R_ref=0.005, npts=64))
    bare = mk(None)
    x = bare.Uinc @ np.array([I])
    c0 = bare.harmonics(x, nmax=6)
    m = mk(Iron(disc_mesh(0.06, nr=6, nt=96, R_in=Rs), BHCurve.linear(1e6), images=log2d.NO_IMAGES))
    c1 = m.harmonics(x, nmax=6)
    for n in (1, 3, 5):
        assert abs(c0[n - 1]) > 1e-9
        assert (c1[n - 1] / c0[n - 1]).real == pytest.approx(1.0 + (a / Rs) ** (2 * n), rel=2e-3)
        assert abs((c1[n - 1] / c0[n - 1]).imag) < 1e-6
    assert abs(c1[1]) < 1e-9 * abs(c1[0])  # even terms stay forbidden


def test_energy_balance_with_linear_iron_and_reciprocity():
    """With linear iron the sheet solver sees an inductance matrix M + Dx^T U W Dx, which must be symmetric
    (reciprocity of the FEM-BEM coupling), and implicit Euler's energy identity holds with the total energy:
    source work = loss + change of (sheets + iron) energy + numerical dissipation."""
    m = quarter_model(PowerLaw(KcConst(6e5), n=25.0))
    m.iron.bh = BHCurve.linear(300.0)
    m.linear = "direct"
    Us = m.Uinc.toarray()  # uniform current in each sheet: the 3 x 3 inductance of the sheets
    G = Us.T @ m._iron_term(m.iron.linearization(m.iron_state(np.zeros(m.N)), rel_change=0.0))[2] @ Us
    assert np.max(np.abs(G - G.T)) < 0.01 * np.max(np.abs(G))  # collocation is symmetric only up to discretisation
    assert np.all(G > 0.1 * (Us.T @ m.M @ Us))  # the iron matters here
    Tp = 4.0
    out = m.run(lambda t: np.array([6000.0 * np.sin(2 * np.pi * t / Tp)]), 1.25 * Tp, record=[0.25 * Tp, 1.25 * Tp], dt_max=Tp / 200, dt_plateau=(Tp / 200, 1.0), scheme="euler")
    a, b = out
    Q = b["Q"] - a["Q"]
    assert Q > 0.0
    # exact only as far as the coupling is symmetric (0.2 % here), and the energy swinging in and out of the
    # field twice per period is 29 J/m against a loss of 12: the identity closes to 0.4 % of that energy
    assert (b["Wsrc"] - a["Wsrc"]) - Q - (b["Wtot"] - a["Wtot"]) - (b["Dnum"] - a["Dnum"]) == pytest.approx(0.0, abs=1e-2 * a["Wtot"])
    assert a["Wtot"] > Q
    assert b["Wtot"] > 1.1 * b["W"]  # the iron stores a good part of it


def test_iron_makes_a_circuit_run_equal_to_a_prescribed_one():
    """A network that prescribes the current (rows 0 V + 1 I - I(t) = 0) must reproduce ``run`` with iron: the
    same Newton system with the circuit border around it."""
    cur = lambda t: 2000.0 * t
    m1 = quarter_model()
    out1 = m1.run(lambda t: np.array([cur(t)]), 2.0, record=[2.0], dt_max=0.25, dt_plateau=(0.25, 1.0), scheme="euler")

    class Source:
        nz, free, mult = 0, [0], 1

        def rows(self, t, dt, V, I, z, z_old):
            return np.array([I[0] - cur(t)]), np.zeros((1, 1)), np.ones((1, 1)), np.zeros((1, 0))

    m2 = quarter_model()
    out2 = m2.run_circuit(Source(), 2.0, record=[2.0], dt0=0.25, growth=1.0, dt_max=0.25, scheme="euler")
    close(out2[-1]["x"], out1[-1]["x"], 1e-6)
    assert out2[-1]["I"][0] == pytest.approx(4000.0, rel=1e-9)
    assert out2[-1]["V"][0] == pytest.approx(-out1[-1]["u"][0], rel=1e-5)
    assert isinstance(Diagonal({0: (1.0, 0.0, 0.0)}, 1).power(0.0, [1.0], []), dict)


# ------------------------------------------------------------------ axisymmetric, against the old code
def test_axisymmetric_barrel_operators_and_solve_match_the_old_code():
    r = REF["axi_barrel_lin"]
    fe = Iron(stored_mesh("axi_barrel_lin"), BHCurve.linear(1000.0), metric=IronAxisymmetric(order=16))
    m = Model2D([Sheet((-0.08, 0.08), (0.08, 0.08), Ohmic(1e-12), group=0, ne=10)], [dict(circuit=0, weight=1.0)], metric="axi", iron=fe)
    close(fe.V[:6, :12], r["V"], 1e-10)
    close(fe.S[:6], r["S"], 1e-10)
    close(fe.KA[:6, :12], r["KA"], 1e-6)
    assert np.max(np.abs(fe.KA @ np.ones(fe.NG) - 0.5)) < 1e-12  # the old code: 2.0e-9 at this order
    x = m.Uinc @ np.array([2000.0])
    st = fe.solve(m.Dx @ x)
    close(st["A"], r["state"]["A"], 1e-6)
    close(st["q"], r["state"]["q"], 1e-6)
    bz, br = fe.B_points(st, PZ, PR)
    close(bz, r["Bz"], 1e-6)
    close(br, r["Br"], 1e-6)
    bsz, bsr = fe.B_sheets(st)
    close(bsz, r["Bsz"], 1e-6)
    close(bsr, r["Bsr"], 1e-6)
    close(fe.Ar_sheets(st), r["Ar"], 1e-6)
    close(fe.A_points(st, PZ, PR), r["psi_pts"], 1e-6)
    close(fe.linearization(st)[0], r["U"], 1e-6)
    assert m.energy_total(x, st) == pytest.approx(r["energy_total"], rel=1e-5)


@pytest.mark.parametrize("name,B0", [("lin", 0.35), ("nl", 1.0)])
def test_axisymmetric_ball_in_an_applied_field_matches_the_old_code(name, B0):
    """Tolerance 1e-4: the old self terms on the two edges at the poles (see the module text)."""
    r = REF["axi_ball_" + name]
    bh = BHCurve.linear(200.0) if name == "lin" else BHCurve(BH_B, BH_H)
    fe = Iron(stored_mesh("axi_ball_" + name), bh, metric=IronAxisymmetric(order=16))
    m = Model2D([Sheet((-0.02, 0.10), (0.02, 0.10), Ohmic(1e-12), group=0, ne=6)], [dict(circuit=0, weight=1.0)], metric="axi", iron=fe)
    m.Bext = lambda t: (B0, 0.0)
    st = m.iron_state(np.zeros(m.N))
    assert st["its"] == r["state"]["its"]
    close(st["A"], r["state"]["A"], 1e-4)
    close(st["q"], r["state"]["q"], 1e-4)
    bz, br = fe.B_sheets(st)
    close(bz, r["Bsz"], 1e-4)
    close(br, r["Bsr"], 1e-4)
    assert fe.iron_energy_correction(st) == pytest.approx(r["energy_corr"], rel=1e-4, abs=1e-12)


def test_axisymmetric_run_with_a_saturating_ring_matches_the_old_code():
    """A four-turn pancake with a 1.2 mm iron ring just outside it, ramped until the ring is at 1.5 T."""
    r = REF["axi_barrel_run"]
    law = PowerLaw(KcKim(B0=0.5, layers=2.0), n=25.0)
    sheets = [Sheet((-2e-3, 0.08 + j * 0.15e-3), (2e-3, 0.08 + j * 0.15e-3), law, group=j, ne=12, grade=0.5) for j in range(4)]
    fe = Iron(stored_mesh("axi_barrel_run"), BHCurve(BH_B, BH_H), metric=IronAxisymmetric(order=16))
    m = Model2D(sheets, [dict(circuit=0, weight=1.0) for _ in range(4)], metric="axi", iron=fe)
    out = m.run(lambda t: np.array([min(t, 10.0) * 80.0]), 30.0, breakpoints=[10.0], record=[5.0, 10.0, 30.0], dt_max=10.0, dI_max=40.0, dt_plateau=(0.5, 1.5), scheme="euler")
    check_records("axi_barrel_run", out, m, rel=1e-6)
    st = m.iron.state
    close(st["A"], r["iron"]["A"], 1e-6)
    assert np.sqrt(st["b2"].max()) == pytest.approx(r["b_max"], rel=1e-6) and r["b_max"] > 1.4
    bz, br = fe.B_points(st, PZ, PR)
    # the first point is 1 mm (1.3 edge lengths) from the axis, where the old kernel's gradient begins to err:
    # 5e-6 there (measured), 1e-8 at the other points
    close(bz, r["Bz_iron"], 2e-5)
    close(br, r["Br_iron"], 2e-5)
    close(bz[1:], r["Bz_iron"][1:], 1e-6)
    assert m.energy_total(out[-1]["x"], st) == pytest.approx(r["energy_total"], rel=1e-6)
    # the field on the axis includes the iron: the same solenoid without it gives less
    bare = Model2D(sheets, [dict(circuit=0, weight=1.0) for _ in range(4)], metric="axi")
    assert m.bz_axis(out[-1]["x"], 0.0)[0] > bare.bz_axis(out[-1]["x"], 0.0)[0] > 0.0


# ------------------------------------------------------------------ axisymmetric, independent
def attach(mesh, bh, images=None, order=16, a=0.08, L=0.16, ne=20):
    """an axisymmetric iron attached to a thin solenoid of radius a and length L (which may carry no current;
    it must lie in the air: a = 0.5 around the 0.3 m ball)"""
    images = log2d.NO_IMAGES if images is None else images
    z0 = 1e-6 if len(ring.axi_terms(images)) > 1 else -0.5 * L
    m = Model2D([Sheet((z0, a), (0.5 * L, a), Ohmic(1e-12), group=0, ne=ne)], [dict(circuit=0, weight=1.0)], metric="axi",
                iron=Iron(mesh, bh, images=images, metric=IronAxisymmetric(order=order)), images=images)  # fmt: skip
    return m.iron, m


def ball_in_field(mesh, bh, B0):
    """psi_ext = B_0 r^2 / 2 at the collocation points, no sheet current. Returns (B_z, B_r) per triangle from
    the TOTAL psi, the mean radii, the iron and the state."""
    iron, m = attach(mesh, bh, a=0.5, ne=4)
    st = iron.solve(np.zeros(m.Ne), A_ext_coll=0.5 * B0 * iron.xm[:, 1] ** 2)
    Bz, Br = iron.B_iron(st)
    return Bz, Br, mesh.p[mesh.tri, 1].mean(axis=1), iron, st


def test_axisymmetric_double_layer_of_a_constant_is_one_half():
    """psi = const is in the null space of -div((1/r) grad), so Green's identity with u = 1 gives
    int (1/r_y) dG/dn_y ds_y = 1/2 at a point on a boundary that is closed in the meridional half-plane (a
    barrel is; a ball is not: its axis segment is a diameter). The sharpest check of the conormal double layer."""
    iron, _ = attach(axi_torus_mesh(**BARREL, nr=4, nz=8), BHCurve.linear(1.0))
    assert np.max(np.abs(iron.KA @ np.ones(iron.NG) - 0.5)) < 1e-12


@pytest.mark.parametrize("kind", ["barrel", "ball"])
def test_axisymmetric_green_identity_converges_at_second_order(kind):
    """For a source harmonic inside the iron, BA psi_s - V q_s - psi_s(collocation) = 0; discretised (P1 psi,
    P0 q) the residual falls like h^2. On the ball this also shows that the arc alone carries the whole
    representation."""
    a, za = (0.05, 0.0) if kind == "barrel" else (0.8, 0.0)  # a source ring in the bore / outside the ball
    errs = []
    for k in (1, 2, 4):
        mesh = axi_torus_mesh(**BARREL, nr=4 * k, nz=8 * k) if kind == "barrel" else axi_ball_mesh(0.3, 6 * k, 12 * k)
        iron, _ = attach(mesh, BHCurve.linear(1.0), ne=4, a=0.5 if kind == "ball" else 0.08)
        pg, xm = mesh.p[iron.gnodes], iron.xm
        psi_g = ring.m_ring(a, pg[:, 1], pg[:, 0] - za) / (2 * np.pi)
        psi_c = ring.m_ring(a, xm[:, 1], xm[:, 0] - za) / (2 * np.pi)
        Bz, Br = ring.ring_b(a, za, xm[:, 1], xm[:, 0])
        q = -Br * mesh.n[:, 0] + Bz * mesh.n[:, 1]  # (1/r) dpsi_s/dn
        errs.append(np.abs(iron.BA @ psi_g - iron.V @ q - psi_c).max() / np.abs(psi_c).max())
    assert errs[0] < 1e-2
    assert errs[1] < 0.4 * errs[0] and errs[2] < 0.4 * errs[1]


@pytest.mark.parametrize("mu_r", [2.0, 10.0, 1000.0])
def test_ball_in_a_uniform_axial_field(mu_r):
    """B_in = 3 mu_r / (mu_r + 2) B_0, uniform: the quantitative check of the coupled solver on a domain that
    touches the axis. B is read from rbar > 0.3 R: on the triangles at the axis it is first-order noise, which
    must fall with the mesh."""
    ana = 3.0 * mu_r / (mu_r + 2.0)
    rel, noise = [], []
    for k in (1, 2, 4):
        Bz, Br, rbar, _, _ = ball_in_field(axi_ball_mesh(0.3, 6 * k, 12 * k), BHCurve.linear(mu_r), 1.0)
        keep = rbar > 0.3 * 0.3
        rel.append(abs(Bz[keep].mean() / ana - 1.0))
        noise.append(max(np.abs(Br[keep]).max(), Bz[keep].std()))
    assert rel[-1] < 1e-3
    assert noise[-1] < 0.35 * noise[0]


def test_ball_meshed_as_a_half_with_a_mirror_matches_the_full_ball():
    """The mirror plane z = 0 is the natural condition for psi: no held nodes, no boundary elements there."""
    full, half = axi_ball_mesh(0.3, 12, 24), axi_ball_mesh(0.3, 12, 12, half=True)
    ironf, mf = attach(full, BHCurve.linear(500.0), a=0.5, ne=4)
    stf = ironf.solve(np.zeros(mf.Ne), A_ext_coll=0.5 * ironf.xm[:, 1] ** 2)
    ironh, mh = attach(half, BHCurve.linear(500.0), images=log2d.Images.half_even_x(), a=0.5, ne=4)
    sth = ironh.solve(np.zeros(mh.Ne), A_ext_coll=0.5 * ironh.xm[:, 1] ** 2)
    kf = {(round(z, 12), round(r, 12)): i for i, (z, r) in enumerate(full.p)}
    idx = np.array([kf[(round(z, 12), round(r, 12))] for z, r in half.p])
    assert np.max(np.abs(stf["A"][idx] - sth["A"])) < 2e-3 * np.max(np.abs(sth["A"]))


def test_unit_permeability_gives_no_reaction():
    """mu_r = 1 is air: reaction potential and field on the sheets vanish, up to the discretisation of Green's
    identity, which falls with the mesh. No factor or sign in the chain can be wrong and still give zero."""
    errs = []
    for k in (1, 2):
        iron, m = attach(axi_torus_mesh(**BARREL, nr=6 * k, nz=12 * k), BHCurve.linear(1.0))
        K = m.Dx @ (m.Uinc @ np.array([2000.0]))
        bz, br = iron.B_sheets(iron.solve(K))
        errs.append(max(np.abs(bz).max(), np.abs(br).max()) / np.abs(m.Bxo @ K).max())
    assert errs[0] < 1e-3 and errs[1] < errs[0]


def test_axisymmetric_inductance_with_iron_is_symmetric():
    iron, m = attach(axi_torus_mesh(**BARREL, nr=6, nz=12), BHCurve.linear(1000.0))
    st = iron.solve(m.Dx @ (m.Uinc @ np.array([2000.0])))
    Mt = m.M + m._iron_term(iron.linearization(st))[2]
    assert np.max(np.abs(Mt - Mt.T)) < 1e-6 * np.max(np.abs(Mt))


def test_barrel_yoke_raises_the_field_on_the_axis():
    """Positive, monotone in mu_r, saturating as mu_r grows. ``bz_axis`` includes the iron's reaction field."""
    bz = []
    for mu_r in (1.0, 50.0, 1000.0, 1e5):
        iron, m = attach(axi_torus_mesh(**BARREL, nr=6, nz=12), BHCurve.linear(mu_r))
        x = m.Uinc @ np.array([2000.0])
        st = m.iron_state(x)
        bz.append(m.bz_axis(x, 0.0, iron_state=st)[0])
        if mu_r == 50.0:
            assert bz[-1] == pytest.approx(m.bz_axis(x, 0.0)[0], rel=1e-12)  # computed on demand from x
            sheets_only = MU0 * (ring.field_matrix_axi(np.array([0.0]), np.array([0.0]), m.E)[0] @ (m.Dx @ x))[0]
            assert bz[-1] - sheets_only == pytest.approx(iron.B_points(st, [0.0], [0.0])[0][0], rel=1e-12)
            assert m.psi_at(x, 0.0, 0.05)[0] > MU0 * (ring.psi_points_axi(np.array([0.0]), np.array([0.05]), m.E) @ (m.Dx @ x))[0]
    assert bz[0] < bz[1] < bz[2] < bz[3]
    assert bz[3] / bz[0] - 1.0 > 0.01
    assert abs(bz[3] / bz[2] - 1.0) < 1e-3


def test_iron_newton_converges_deep_in_saturation():
    """A ring driven from a cold start to 2.7, 5.5 and 13.6 T. The illustrative B-H curve has hard kinks at 1.8
    to 2.2 T, where a full Newton step overshoots: undamped (the research code, and this port at first) the
    2.7 T case ran out of iterations, also from a warm start. Now a solve that has not converged after 12 plain
    iterations starts again with backtracking on the residual norm; where plain Newton converges nothing changes."""
    for I, its_max in ((1e5, 8), (2e5, 12 + 15), (5e5, 12 + 20), (2e6, 12)):
        fe = Iron(stored_mesh("cart_ring_nl"), BHCurve(BH_B, BH_H))
        m = Model2D([Sheet((0.08, -2e-3), (0.08, 2e-3), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], iron=fe)
        st = fe.solve(m.Dx @ (m.Uinc @ np.array([I])))
        assert st["converged"] and st["its"] <= its_max and fe.stats["unconverged"] == 0
        if I == 1e5:
            assert fe.stats["damped"] == 0 and st["its"] == REF["cart_ring_nl"]["state"]["its"]
        if I == 2e5:
            assert fe.stats["damped"] > 0 and np.sqrt(st["b2"].max()) > 2.5
        # the converged state satisfies both equations: FEM rows and collocation rows
        r, _, _, _, _ = fe._fem(st["A"])
        assert np.max(np.abs((r + fe.Mq @ st["q"])[fe.free])) < 1e-8 * np.max(np.abs(fe.Mq @ st["q"]))
        assert np.max(np.abs(fe.BA @ st["A"][fe.gnodes] - fe.V @ st["q"] - st["As"])) < 1e-9 * np.max(np.abs(st["As"]))


def test_nonlinear_ball_reaches_the_initial_permeability_and_saturates():
    bh = BHCurve(BH_B, BH_H)
    mu_i = (BH_B[1] / BH_H[1]) / MU0
    mesh = axi_ball_mesh(0.3, 12, 24)
    out = {}
    for B0 in (1e-4, 1.0):
        Bz, _, rbar, iron, st = ball_in_field(mesh, bh, B0)
        assert st["converged"]
        out[B0] = (Bz[rbar > 0.09].mean() / (3.0 * mu_i / (mu_i + 2.0) * B0), st["its"], iron.iron_energy_correction(st))
    assert abs(out[1e-4][0] - 1.0) < 5e-3  # linear at vanishing field
    assert out[1e-4][2] == 0.0  # the first B-H segment has constant nu
    assert 0.7 < out[1.0][0] < 0.9  # clearly saturated
    assert out[1.0][2] < 0.0 and out[1.0][1] <= 20


def test_a_sheet_inside_the_iron_is_refused():
    """The boundary representation holds in the air only. A sheet element inside the iron gives numbers, and
    wrong ones (a grossly asymmetric inductance was the symptom when a test case of this file had it)."""
    sh = [Sheet((-0.05, 0.26), (0.05, 0.26), Ohmic(1e-12), group=0, ne=4)]
    with pytest.raises(ValueError, match="inside the iron"):
        Model2D(sh, [dict(circuit=0, weight=1.0)], metric="axi", iron=Iron(axi_torus_mesh(**BARREL, nr=4, nz=8), BHCurve.linear(10.0), metric="axi"))


def test_metric_mismatch_and_bad_meshes_are_refused():
    mesh = axi_torus_mesh(**BARREL, nr=4, nz=8)
    sh = [Sheet((-0.08, 0.08), (0.08, 0.08), Ohmic(1e-12), group=0, ne=4)]
    g = [dict(circuit=0, weight=1.0)]
    with pytest.raises(ValueError, match="does not match"):
        Model2D(sh, g, metric="axi", iron=Iron(mesh, BHCurve.linear(10.0), metric=IronCartesian()))
    with pytest.raises(ValueError, match="does not match"):
        Model2D([Sheet((-2e-3, 0), (2e-3, 0), Ohmic(1e-12), group=0, ne=4)], g, iron=Iron(mesh, BHCurve.linear(10.0), metric="axi"))
    with pytest.raises(ValueError):
        Model2D(sh, g, metric="axi", images=log2d.Images.quarter_odd(), iron=Iron(mesh, BHCurve.linear(10.0), metric="axi"))
    with pytest.raises(ValueError, match="'cart' or 'axi'"):
        Iron(mesh, BHCurve.linear(10.0), metric="polar")
    with pytest.raises(ValueError, match="not an edge of any triangle"):
        IronMesh(mesh.p, mesh.tri, [[0, len(mesh.p) - 1]])


def test_an_applied_field_reaches_the_iron_through_the_model():
    """A yoke must see ``Bext`` and ``aext``, not only the sheet currents. Through the model, not by calling
    ``iron.solve`` with the potential by hand, which would bypass the wiring this test is about."""
    B0 = 0.35
    iron, m = attach(axi_ball_mesh(0.05, 6, 10), BHCurve.linear(200.0))
    m.Bext = lambda t: (B0, 0.0)
    appl = m._iron_applied(0.0)
    np.testing.assert_allclose(appl, 0.5 * B0 * iron.xm[:, 1] ** 2, rtol=1e-12)  # psi = r A_theta, A_theta = B r / 2
    K0 = np.zeros(m.Ne)
    wired = m.iron_state(np.zeros(m.N))
    direct = iron.solve(K0, A_ext_coll=0.5 * B0 * iron.xm[:, 1] ** 2)
    np.testing.assert_allclose(wired["A"], direct["A"], rtol=0, atol=1e-12 * np.abs(direct["A"]).max())
    assert np.abs(wired["A"]).max() > 1e3 * max(np.abs(iron.solve(K0)["A"]).max(), 1e-30)
    with pytest.raises(ValueError, match="give t"):
        m.field_at(np.zeros(m.N), 0.2, 0.0)  # the iron's state depends on the applied field
    bz = m.field_at(np.zeros(m.N), 0.2, 0.0, t=0.0)[0][0]
    assert bz == pytest.approx(B0 + iron.B_points(wired, [0.2], [0.0])[0][0], rel=1e-12) and bz > B0  # on the axis beyond the pole
    m.Bext = None
    m.aext = lambda t, z, r: 0.5 * B0 * r  # the same field as a potential
    np.testing.assert_allclose(m.iron_state(np.zeros(m.N))["A"], wired["A"], rtol=0, atol=1e-12 * np.abs(wired["A"]).max())


def test_structured_meshes():
    d = disc_mesh(0.05, nr=5, nt=24)
    assert len(d.p) == 1 + 5 * 24 and len(d.iface) == 24 and len(d.dir_nodes) == 0
    ring_ = disc_mesh(0.05, nr=3, nt=24, R_in=0.03)
    assert len(ring_.iface) == 48
    for me, area in ((d, np.pi * 0.05**2), (ring_, np.pi * (0.05**2 - 0.03**2))):
        X = me.p[me.tri]
        d1, d2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
        a = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        assert a.sum() == pytest.approx(area, rel=0.02)  # chords
        mid = 0.5 * (me.p[me.iface[:, 0]] + me.p[me.iface[:, 1]])
        outward = np.einsum("ij,ij->i", me.n, mid) * np.where(np.hypot(*mid.T) > 0.04, 1.0, -1.0)
        assert np.all(outward < 0.0)  # normals point from the air into the iron
    b = axi_ball_mesh(0.3, 4, 8)
    assert np.all(np.abs(b.p[b.dir_nodes, 1]) < 1e-13) and len(b.dir_nodes) == 2 * 4 + 1
    assert len(axi_ball_mesh(0.3, 4, 8, half=True).dir_nodes) == 4


def test_a_yoke_meshed_with_gmsh():
    """The HTS14 benchmark's quarter yoke drawn and meshed by gmsh and read by ``IronMesh.from_gmsh``. No node numbers
    or counts: they change with gmsh's version (4.15.2 makes 1198 nodes, the shipped mesh has 1200)."""
    pytest.importorskip("gmsh")
    from rebco_ai.benchmarks import hts14

    me, Y = hts14.yoke_mesh_gmsh(), hts14.YOKE
    r, height = Y["rounding"], Y["cut_top"] - Y["cut_bottom"]
    X = me.p[me.tri]
    d1, d2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
    area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum()
    length = np.linalg.norm(me.p[me.iface[:, 1]] - me.p[me.iface[:, 0]], axis=1).sum()
    # chords of 16 mm on the arc of 350 mm and of 4 mm on the corners of 10 mm: 3.4e-4 and 2.9e-4 short
    assert area == pytest.approx(np.pi * Y["R"] ** 2 / 4 - Y["cut_x"] * height + 2 * (1 - np.pi / 4) * r**2, rel=5e-4)
    assert length == pytest.approx(np.pi * Y["R"] / 2 + 2 * (Y["cut_x"] - r) + height - 2 * r + np.pi * r, rel=5e-4)
    on_axis = np.abs(me.p).min(axis=1) < 1e-12
    np.testing.assert_array_equal(np.sort(np.unique(me.dir_nodes)), np.flatnonzero(on_axis))
    mid = 0.5 * (me.p[me.iface[:, 0]] + me.p[me.iface[:, 1]])
    outer = np.hypot(*mid.T) > 0.9 * Y["R"]
    assert np.all(np.einsum("ij,ij->i", me.n, mid)[outer] < 0.0)  # normals point from the air into the iron


def test_run_report_describes_the_iron(tmp_path):
    m = quarter_model()
    with RunReport("iron_test", purpose="sheets in a saturating shell", path=tmp_path / "iron.html") as rep:
        m.run(lambda t: np.array([1200.0 * t]), 2.0, record=[2.0], dt_max=0.5, dt_plateau=(0.5, 1.0), report=rep, scheme="euler")
    # from the report's record, not by searching the page: the page embeds the working tree's diff, in which any
    # string of this repository can occur (a search for a title that no longer existed passed that way)
    rec = rep.rec
    geo = rec["geometry"][0]
    assert len(rec["geometry"]) == 1 and geo["title"] == "Cross-section, conductor and iron: fundamental domain, to scale"
    assert {"iron-air interface (boundary elements)", "iron (finite elements)", "held nodes (potential = 0)"} <= set(geo["stats"])
    assert geo["params"]["iron"]["interface_edges"] == m.iron.Nb
    assert any(mt["role"] == "iron B-H curve" for mt in rec["materials"])
    assert rec["computation"]["counters"]["iron_newton"] > 0 and rec["solver"]["iron"]["newton_tolerance"] == m.iron.tol
    titles = [r["title"] for r in rec["results"]]
    assert "Field in the iron at the last time" in titles and any(t.startswith("Field map") for t in titles)
    assert all("Data" in s for s in rec["missing_sections"])  # the driver adds data files; the model fills the rest


def test_iron_meshes_of_several_pieces_are_merged():
    """``IronMesh.merge`` (0.92.0): the pieces of a yoke that do not touch, each meshed on its own, as one mesh.
    Checked: counts and index shifts; one piece merged alone is that piece; ``regions="piece"`` numbers the
    triangles by piece; and a coil between two end plates that mirror each other in z = 0 has a field that is
    even in z for Bz and odd for Br to 1e-5 of its size (measured 3e-7: the two plates' meshes are translates of
    each other, not mirror images, so their diagonals run the same way); with one plate alone the field is
    not symmetric, by 3.2e-3 of its size (asserted above 1e-3: 10 000 times the tolerance above). A piece with a cut is refused."""
    from rebco_ai.conductors.sheet import Ohmic
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.em2d.iron import Iron, IronMesh, axi_torus_mesh
    from rebco_ai.materials.bh import BHCurve

    a, b = axi_torus_mesh(0.07, 0.10, 0.04, 0.06, nr=3, nz=4), axi_torus_mesh(0.07, 0.10, -0.06, -0.04, nr=3, nz=4)
    both = IronMesh.merge([a, b])
    assert len(both.p) == len(a.p) + len(b.p) and len(both.tri) == len(a.tri) + len(b.tri) and len(both.iface) == len(a.iface) + len(b.iface)
    assert both.tri[len(a.tri) :].min() == len(a.p) and both.iface[len(a.iface) :].min() >= len(a.p)
    one = IronMesh.merge([a])
    assert np.array_equal(one.p, a.p) and np.array_equal(one.tri, a.tri) and np.array_equal(one.iface, a.iface)
    assert list(np.unique(IronMesh.merge([a, b], regions="piece").region)) == [0, 1] and list(np.unique(both.region)) == [0]

    def field(mesh):
        m = Model2D([Sheet((-0.02, 0.05), (0.02, 0.05), Ohmic(1e-12), group=0, ne=16)], [dict(circuit=0, weight=1.0)], metric="axi",
                    iron=Iron(mesh, BHCurve.linear(200.0), metric="axi"))  # fmt: skip
        z = np.array([-0.03, 0.03, -0.01, 0.01])
        return m.field_at(m.Uinc @ np.array([500.0]), z, np.full(4, 0.03))

    bz, br = field(both)
    scale = np.abs(bz).max()
    assert abs(bz[0] - bz[1]) < 1e-5 * scale and abs(bz[2] - bz[3]) < 1e-5 * scale
    assert abs(br[0] + br[1]) < 1e-5 * scale and abs(br[2] + br[3]) < 1e-5 * scale
    bz1, _ = field(a)
    assert abs(bz1[0] - bz1[1]) > 1e-3 * scale  # one plate alone: not symmetric (measured 3.2e-3)
    with pytest.raises(NotImplementedError, match="cut"):
        IronMesh.merge([IronMesh(a.p, a.tri, a.iface, cut=([0], [1]))])
    with pytest.raises(ValueError):
        IronMesh.merge([])


def test_iron_pieces_that_touch_are_refused_or_welded():
    """Two pieces of iron side by side, their common face given as boundary of both (what ``IronMesh.merge`` made
    of touching pieces until 0.115.2, without a word): the field outside a barrel cut in two at r = 2 m was 3 %
    off with mu_r = 1000 in both halves, 43 % low with 1000 inside and 50 outside, and 6.7 times too high with
    two different stacks of plates. Now: refused, by ``merge`` and by any ``IronMesh`` with an interface edge on
    another; ``merge(weld=True)`` joins the pieces (shared nodes, the common edges dropped), and the result is
    that of the barrel meshed as one with two regions, to rounding (1e-12; mu_r = 1000 against 50). Pieces whose
    nodes do not match along the face are refused also with weld=True."""
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.em2d.iron import Iron, IronMesh, axi_torus_mesh
    from rebco_ai.materials.bh import BHCurve

    a, b = axi_torus_mesh(1.5, 2.0, -1.5, 1.5, nr=3, nz=12), axi_torus_mesh(2.0, 2.5, -1.5, 1.5, nr=3, nz=12)
    with pytest.raises(ValueError, match="pieces of iron that touch are one body"):
        IronMesh.merge([a, b], regions="piece")
    with pytest.raises(ValueError, match="weld=True"):
        IronMesh(np.vstack([a.p, b.p]), np.vstack([a.tri, b.tri + len(a.p)]), np.vstack([a.iface, b.iface + len(a.p)]))
    with pytest.raises(ValueError, match="lie on other interface edges"):
        IronMesh.merge([a, axi_torus_mesh(2.0, 2.5, -1.5, 1.5, nr=3, nz=9)], weld=True)
    two = IronMesh.merge([a, b], regions="piece", weld=True)
    one = axi_torus_mesh(1.5, 2.5, -1.5, 1.5, nr=6, nz=12)
    one.region = (one.p[one.tri, 1].mean(axis=1) > 2.0).astype(int)
    assert len(two.p) == len(one.p) and len(two.tri) == len(one.tri) and len(two.iface) == len(one.iface)
    laws = {0: BHCurve.linear(1000.0), 1: BHCurve.linear(50.0)}
    out = []
    for mesh in (one, two):
        m = Model2D([Sheet((-1.0, 1.0), (1.0, 1.0), None, group=0, ne=20)], [dict(circuit=0, weight=1.0)], metric="axi", iron=Iron(mesh, laws, metric="axi"), source_only=True)
        x = m.uniform_state([1e6])
        out.append(np.concatenate(m.field_at(x, np.array([0.0, 1.0, 2.0]), np.array([3.0, 0.5, 3.0]))))
    np.testing.assert_allclose(out[1], out[0], rtol=1e-10, atol=1e-12 * np.abs(out[0]).max())
    # pieces that do not touch are welded to what they were
    c = axi_torus_mesh(3.0, 3.5, -1.5, 1.5, nr=3, nz=12)
    apart, plain = IronMesh.merge([a, c], weld=True), IronMesh.merge([a, c])
    assert np.array_equal(apart.p, plain.p) and np.array_equal(apart.tri, plain.tri) and np.array_equal(apart.iface, plain.iface)


def test_bordered_factorisation_against_a_dense_solve():
    """The iron's Jacobian [[J, Mq], [BA, V]] factorised in the order of its shape (a band, then the dense boundary
    block) solves as numpy does, for one right-hand side and for several, on a matrix with a dense, nonsymmetric V.
    Tolerance: 1e-10 relative, the conditioning of this small system (1e4) times round-off with margin."""
    import scipy.sparse as sp

    from rebco_ai.em2d.iron import _BorderedLU

    rng = np.random.default_rng(3)
    n, nb = 60, 9
    L = sp.diags([-1.0, 2.2, -1.0], [-1, 0, 1], shape=(n, n)).tolil()
    L[0, n - 1] = L[n - 1, 0] = -0.3  # not a pure band
    J = sp.csr_matrix(L)
    G = np.zeros(n, bool)
    G[[3, 17, 18, 40, 59]] = True  # the unknowns the boundary elements touch, anywhere in the numbering
    Mq = sp.csr_matrix((rng.normal(size=(5, nb)).ravel(), (np.repeat(np.flatnonzero(G), nb), np.tile(np.arange(nb), 5))), shape=(n, nb))
    BA = sp.csr_matrix((rng.normal(size=(nb, 5)).ravel(), (np.repeat(np.arange(nb), 5), np.tile(np.flatnonzero(G), nb))), shape=(nb, n))
    V = rng.normal(size=(nb, nb)) + 4.0 * np.eye(nb)
    order = _BorderedLU.ordering(J, G)
    assert sorted(order) == list(range(n)) and set(order[-5:]) == set(np.flatnonzero(G))
    lu = _BorderedLU(J, Mq, BA, V, order)
    full = np.block([[J.toarray(), Mq.toarray()], [BA.toarray(), V]])
    for b in (rng.normal(size=n + nb), rng.normal(size=(n + nb, 4))):
        x = lu.solve(b)
        assert np.abs(x - np.linalg.solve(full, b)).max() < 1e-10 * np.abs(x).max()


def test_the_iron_newton_keeps_its_factorisation_and_takes_the_same_steps():
    """A saturating ring driven through a ramp of currents, each solve warm from the last, as a sheet model's Newton
    does. With the factorisation kept and the steps solved by GMRES on the true Jacobian (``Iron.direction``), the
    states are those of a factorisation at every step (``stale = 0``, the code until 0.122.32): the potential to 1e-7
    of its largest value (each step is solved to 1e-8 and the Newton tolerance is 1e-10), in the same number of Newton
    iterations give or take one, with fewer factorisations. Linear iron is factorised once for all solves."""
    currents = np.linspace(2e4, 1.2e5, 11)
    states, stats = {}, {}
    for stale in (0, 12):
        fe = Iron(stored_mesh("cart_ring_nl"), BHCurve(BH_B, BH_H))
        fe.stale = stale
        m = Model2D([Sheet((0.08, -2e-3), (0.08, 2e-3), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], iron=fe)
        st, out = None, []
        for I in currents:
            st = fe.solve(m.Dx @ (m.Uinc @ np.array([I])), warm=st)
            assert st["converged"]
            out.append((st["A"].copy(), st["its"]))
        states[stale], stats[stale] = out, dict(fe.stats)
    for (A0, i0), (A1, i1) in zip(states[0], states[12], strict=True):
        assert np.abs(A1 - A0).max() < 1e-7 * np.abs(A0).max() and abs(i1 - i0) <= 1
    assert stats[0]["factorisations"] == stats[0]["newton"] and stats[0]["gmres"] == 0
    assert stats[12]["factorisations"] < 0.7 * stats[12]["newton"] and stats[12]["unconverged"] == 0
    assert stats[12]["damped"] == stats[0]["damped"]

    fe = Iron(stored_mesh("cart_ring_nl"), BHCurve.linear(1000.0))
    m = Model2D([Sheet((0.08, -2e-3), (0.08, 2e-3), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], iron=fe)
    for I in currents[:4]:
        assert fe.solve(m.Dx @ (m.Uinc @ np.array([I])))["converged"]
    assert fe.stats["factorisations"] == 1 and fe.stats["gmres"] == 0
