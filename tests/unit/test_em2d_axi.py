"""Axisymmetric branch of the 2D thin-sheet model: against the old code (tests/unit/data/em2d_axi_reference.json,
old-code commit 291f50c) and, independently of it, against closed forms (solenoid field on the axis, dipole far
field, the flux function's definition), an L-R network whose L and R the test assembles itself, the Cartesian
path in the flat limit, a mirrored half model against the full one, and the energy balance.

The ring kernels are checked in test_kernels_ring.py. What is checked here is the MODEL: that metric="axi"
solves the right equation, with inductances in H instead of H/m, voltages in V instead of V/m and energies in J
instead of J/m, and that the Cartesian path is unchanged.

Tolerance against the old code: as in test_em2d_model.py. The old code solves every Newton system densely, this
one iteratively to 1e-6 of the true residual, and Newton amplifies either up to its own tolerance (1e-8 of the
current scale). States are compared to 1e-6 of their scale, integrated quantities to 1e-6 relative; the step
sequence must be identical. Floors for quantities that vanish: 1e-13 V for a group voltage (1e-9 of Ec times a
circumference of order 1 m) and 1e-11 A for currents. Post-processed fields are linear in the state: 1e-6 of
the largest value of the record.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em2d import MU0, Axisymmetric, Model2D, Sheet
from rebco_ai.kernels import log2d, ring
from rebco_ai.materials.critical_current import KcConst, KcKim

REF = json.loads((Path(__file__).parent / "data" / "em2d_axi_reference.json").read_text())
PZ, PR = np.array([0.0, 0.01, 0.05, 0.0, 0.02, 0.3]), np.array([0.0, 0.0, 0.0, 0.02, 0.04, 0.1])


def check(name, out, m, field_time=False):
    r = REF[name]
    assert (m.nsteps, m.nrej, m.N, m.Ne) == (r["nsteps"], r["nrej"], r["N"], r["Ne"])
    assert len(out) == len(r["records"])
    for a, b, post in zip(out, r["records"], r["post"]):
        assert a["t"] == pytest.approx(b["t"], abs=1e-12)
        for k in ("x", "u", "I"):
            vb = np.asarray(b[k], float)
            floor = 1e-13 if k == "u" else 1e-11
            np.testing.assert_allclose(a[k], vb, rtol=0, atol=1e-6 * np.max(np.abs(vb)) + floor, err_msg=f"{name} {k}")
        for k in ("Q", "W", "Wsrc", "Dnum", "Wext", "Qtr"):
            scale = max(abs(x[k]) for x in r["records"]) or 1.0
            assert a[k] == pytest.approx(b[k], rel=1e-6, abs=1e-9 * scale), (name, k)
        bz, br = m.field_at(a["x"], PZ, PR, t=a["t"] if field_time else None)
        for got, key in ((bz, "Bz"), (br, "Br"), (m.psi_at(a["x"], PZ, PR), "psi")):
            np.testing.assert_allclose(got, post[key], rtol=0, atol=1e-6 * np.max(np.abs(post[key])), err_msg=f"{name} {key}")
        assert m.moment_z(a["x"]) == pytest.approx(post["moment_z"], rel=1e-6)


def band(law, weight, **kw):
    """a 4 mm band wound almost face-on (width along z, slightly conical) at r = 30 mm"""
    return Model2D([Sheet((-2e-3, 0.03), (2e-3, 0.0302), law, group=0, ne=40, grade=0.6)], [dict(circuit=0, weight=weight)],
                   metric="axi", **kw)  # fmt: skip


def solenoid(a, L, ne=40, law=None, **kw):
    """one thin cylindrical sheet: p1 = (-L/2, a), p2 = (L/2, a) in (x, y) = (z, r)"""
    return Model2D([Sheet((-0.5 * L, a), (0.5 * L, a), law or Ohmic(1e-9), group=0, ne=ne)], [dict(circuit=0, weight=1.0)],
                   metric="axi", **kw)  # fmt: skip


# ------------------------------------------------------------------------------------- against the old code
def test_annulus_with_transport_current_matches_the_old_code():
    R0, aw = 0.25, 2e-3
    m = Model2D([Sheet((0.0, R0 - aw), (0.0, R0 + aw), PowerLaw(KcConst(6e5), n=30.0), group=0, ne=40, grade=0.6)],
                [dict(circuit=0, weight=1.0)], metric="axi")  # fmt: skip
    cur = lambda t: np.array([1200.0 * np.sin(2 * np.pi * t / 4.0)])
    check("annulus_transport", m.run(cur, 5.0, record=[1.0, 2.0, 5.0], dt_max=0.02, dt_plateau=(0.02, 1.0), scheme="euler"), m)
    np.testing.assert_allclose(m.M[:5, :5], REF["annulus_M"], rtol=1e-10)
    assert m.energy(m.shielded_state(np.array([100.0]))) == pytest.approx(REF["annulus_energy_shielded"], rel=1e-9)
    np.testing.assert_allclose(m.inductance_uniform(), REF["annulus_L_uniform"], rtol=1e-10)


def test_band_in_an_axial_field_matches_the_old_code():
    m = band(PowerLaw(KcConst(1e5), n=40.0), 0.0)
    m.Bext = lambda t: (0.05 * t, 0.0)
    out = m.run(lambda t: np.array([0.0]), 2.4, record=[0.6, 1.2, 2.4], dt_max=0.02, dt_plateau=(0.02, 1.0), scheme="euler")
    check("cone_field", out, m, field_time=True)


def test_band_in_the_field_of_an_external_ring_matches_the_old_code():
    """A non-uniform applied field through ``aext``: the potential of a coaxial ring with a ramped current."""
    aext = lambda t, z, r: MU0 * 4e4 * t * ring.ring_a_theta(0.05, 0.01, r, z)
    m = band(PowerLaw(KcConst(1e5), n=40.0), 0.0, aext=aext)
    out = m.run(lambda t: np.array([0.0]), 2.4, record=[0.6, 1.2, 2.4], dt_max=0.02, dt_plateau=(0.02, 1.0), scheme="euler")
    check("cone_aext", out, m, field_time=True)


def pancake(circuit):
    """half of a small double pancake: 4 turns wound face-on at z > 0, mirrored about z = 0"""
    law = PowerLaw(KcKim(), n=25.0)
    sheets = [Sheet((0.2e-3, 0.02 + j * 0.15e-3), (4.2e-3, 0.02 + j * 0.15e-3), law, group=j if circuit == "INS" else 0, ne=14, grade=0.5)
              for j in range(4)]  # fmt: skip
    groups = [dict(circuit=0, weight=1.0) for _ in range(4)] if circuit == "INS" else [dict(circuit=0, weight=4.0)]
    return Model2D(sheets, groups, images=log2d.Images.half_even_x(), metric="axi")


@pytest.mark.parametrize("name, circuit, newton", [("pancake_ins", "INS", True), ("pancake_ni", "NI", True), ("pancake_ins_picard", "INS", False)])
def test_pancake_with_field_dependent_kc_matches_the_old_code(name, circuit, newton):
    """Kim law: Kc(B) from the ring field operators, in the Newton Jacobian and lagged; turns in series and
    in parallel; a mirror about z = 0; a ramp with a current-change limit and a plateau."""
    m = pancake(circuit)
    m.jc_newton = newton
    ramp = lambda t: np.array([min(t, 10.0) * 60.0])
    check(name, m.run(ramp, 60.0, breakpoints=[10.0], record=[5.0, 10.0, 60.0], dt_max=20.0, dI_max=15.0, dt_plateau=(0.5, 1.5), scheme="euler"), m)
    assert m.n_copies == 2


# ------------------------------------------------------------------------------------- the Cartesian path
def test_the_cartesian_metric_is_the_default_and_unchanged():
    """metric="cart" multiplies by a weight of exactly 1.0: same matrices, same run, bit for bit."""
    law = PowerLaw(KcConst(1e5), n=30)
    mk = lambda **kw: Model2D([Sheet((-2e-3, 0), (2e-3, 0), law, group=0, ne=40)], [dict(circuit=0, weight=0.0)], **kw)
    m0, m1 = mk(), mk(metric="cart")
    assert not m0.metric.axisym and np.array_equal(m0.hw, m0.h) and np.array_equal(m0.M, m1.M)
    for mm in (m0, m1):
        mm.Bext = lambda t: (0.0, 0.05 * t)
    o0 = m0.run(lambda t: np.array([0.0]), 1.0, record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0), scheme="euler")
    o1 = m1.run(lambda t: np.array([0.0]), 1.0, record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0), scheme="euler")
    assert np.array_equal(o0[-1]["x"], o1[-1]["x"]) and o0[-1]["Q"] == o1[-1]["Q"]
    with pytest.raises(ValueError, match="cart"):
        mk(metric="cyl")


def test_axisymmetric_refuses_what_it_cannot_do():
    law = Ohmic(1e-9)
    sh = [Sheet((0.01, 0.05), (0.1, 0.05), law, group=0, ne=4)]
    g = [dict(circuit=0, weight=1.0)]
    with pytest.raises(ValueError, match="r > 0"):  # a sheet on the axis has no circumference
        Model2D([Sheet((-0.1, 0.0), (0.1, 0.0), law, group=0, ne=4)], g, metric="axi")
    with pytest.raises(ValueError, match="r >= 0"):
        Model2D([Sheet((0.0, -0.01), (0.0, 0.02), law, group=0, ne=4)], g, metric="axi")
    with pytest.raises(ValueError, match="mirror in r"):  # the axis is not a mirror plane
        Model2D(sh, g, metric="axi", images=log2d.Images.quarter_odd())
    with pytest.raises(ValueError, match="z >= 0"):  # the fundamental domain of a z mirror
        Model2D([Sheet((-0.1, 0.05), (0.1, 0.05), law, group=0, ne=4)], g, metric="axi", images=log2d.Images.half_even_x())
    with pytest.raises(ValueError, match="counted twice"):  # a band lying in the mirror plane
        Model2D([Sheet((0.0, 0.05), (0.0, 0.06), law, group=0, ne=4)], g, metric="axi", images=log2d.Images.half_even_x())
    with pytest.raises(ValueError, match="harmonics"):
        Model2D(sh, g, metric="axi", aperture=dict(x0=0, y0=0, R_ref=0.01))
    m = Model2D(sh, g, metric="axi")
    with pytest.raises(NotImplementedError):
        m.harmonics(np.zeros(m.N))
    with pytest.raises(NotImplementedError):
        m.moment(np.zeros(m.N))
    m.Bext = lambda t: (0.0, 1.0)
    with pytest.raises(ValueError, match="radial"):  # a uniform B_r is not solenoidal
        m.Aext_int(0.0)
    mc = Model2D([Sheet((-2e-3, 0), (2e-3, 0), law, group=0, ne=4)], g)
    for call in (lambda: mc.bz_axis(np.zeros(mc.N), 0.0), lambda: mc.psi_at(np.zeros(mc.N), 0.0, 0.1), lambda: mc.moment_z(np.zeros(mc.N))):
        with pytest.raises(NotImplementedError, match="axisymmetric"):
            call()


# ------------------------------------------------------------------------------------- statics, closed forms
def bz_thin_solenoid(a, L, K, z):
    """On-axis field of a cylindrical sheet of radius a, length L, uniform sheet current K (A/m): the ring
    field integrated in z, elementary and independent of everything in kernels.ring."""
    z = np.asarray(z, float)
    p, m = 0.5 * L + z, 0.5 * L - z
    return 0.5 * MU0 * K * (m / np.hypot(m, a) + p / np.hypot(p, a))


@pytest.mark.parametrize("a,L", [(0.05, 0.2), (0.05, 0.02), (0.3, 0.3)])
def test_solenoid_on_axis_field(a, L):
    """A uniform sheet current against the elementary formula, end to end through bz_axis, at points on the
    axis, where the near-field log subtraction must be switched off. 1e-9: the Gauss rule on the far bands."""
    m = solenoid(a, L, ne=60)
    current = 1234.0
    x = m.Uinc @ np.array([current])
    z = np.array([0.0, 0.1 * L, 0.5 * L, 0.9 * L, 3.0 * L])
    assert m.bz_axis(x, z) == pytest.approx(bz_thin_solenoid(a, L, current / L, z), rel=1e-9)


def test_solenoid_moment_and_far_field_dipole():
    """m_z = pi a^2 I, and far away on the axis the field is the dipole field mu0 m / (2 pi z^3) of that
    moment (3e-4: the next multipole at z = 20 m of a 0.2 m solenoid)."""
    a, L, current = 0.05, 0.2, 500.0
    m = solenoid(a, L, ne=80)
    x = m.Uinc @ np.array([current])
    assert m.moment_z(x) == pytest.approx(np.pi * a * a * current, rel=1e-12)
    for z in (20.0, 60.0):
        assert m.bz_axis(x, z)[0] == pytest.approx(MU0 * m.moment_z(x) / (2 * np.pi * z**3), rel=3e-4)


def test_flux_function_integrates_the_field():
    """2 pi psi(z, r) is the flux through the circle of radius r at z: psi = int_0^r B_z r' dr', integrated here
    by quadrature over field_at. psi_at and field_at carry different singular subtractions.
    psi does not plateau outside the winding: the return flux crosses the midplane there."""
    a, L, current = 0.05, 0.4, 300.0
    m = solenoid(a, L, ne=120)
    x = m.Uinc @ np.array([current])
    u, w = np.polynomial.legendre.leggauss(200)
    for z, r in ((0.0, 0.5 * a), (0.0, 2.0 * a), (0.3 * L, 1.5 * a)):
        # B_z jumps by K where the path crosses the sheet at r = a: split the quadrature there
        edges = sorted({0.0, r} | ({a} if r > a else set()))
        tot = 0.0
        for lo, hi in pairwise(edges):
            rp = 0.5 * (hi - lo) * (u + 1.0) + lo
            wp = 0.5 * (hi - lo) * w
            tot += float(wp @ (m.field_at(x, np.full(len(u), z), rp)[0] * rp))
        assert m.psi_at(x, z, r)[0] == pytest.approx(tot, rel=1e-9)
    assert m.psi_at(x, 0.0, 0.0)[0] == 0.0
    far = m.psi_at(x, np.zeros(3), np.array([3.0, 10.0, 30.0]) * a)
    assert far[0] > far[1] > far[2] > 0.0 and far[2] < 0.2 * far[0]


def test_applied_field_in_field_at():
    """With a time, field_at adds the applied field: Bext, and aext differentiated numerically. A uniform
    axial field given as aext = B r / 2 must come back as (B, 0) (1e-6: the central difference of r A)."""
    m = solenoid(0.05, 0.1, ne=8, aext=lambda t, z, r: 0.5 * 0.3 * t * r)
    m.Bext = lambda t: (0.1 * t, 0.0)
    x = np.zeros(m.N)
    bz, br = m.field_at(x, np.array([0.0, 0.2]), np.array([0.03, 0.4]), t=2.0)
    assert bz == pytest.approx(0.2 + 0.6, rel=1e-6) and np.all(np.abs(br) < 1e-9)
    assert np.all(m.field_at(x, 0.0, 0.03)[0] == 0.0)  # without a time: the sheet currents only


# ------------------------------------------------------------------------------------- dynamics: L and R
def test_coupled_rings_return_the_voltages_of_their_L_R_network():
    """Four coaxial one-element bands (a four-pancake stack) driven by prescribed currents. With one element
    per band the unknowns are the band currents, so the discrete system is exactly
        u = -(M (I - I_old) / dt + R I),
    u in VOLTS, with M in henries from the ring kernel and R = rho (2 pi a) / w: sheet resistance times
    circumference over width. Both are assembled here, from potential_matrix_axi and from sheet physics, not
    read off the model, so Dx^T P Dx, the mu0 and the per-element weight are all on trial: without the 2 pi r
    weight the resistive voltage is wrong by the circumference.
    (The research code checks the same network through a free decay; that needs circuits with free currents,
    which are not ported yet.)

    With one unknown per band the constraint fixes the state, Newton has nothing to iterate on, and the voltage
    comes from a single linear solve: exact to rounding with the direct solve (1e-9 asked), and to the GMRES
    tolerance eta = 1e-6 of the largest voltage with the default solver. Measured: 3e-15 and 4e-8 to 9e-8."""
    n, a, w, dz, rho = 4, 0.3, 4e-3, 6e-3, 2e-7
    sheets = [Sheet((k * dz, a - 0.5 * w), (k * dz, a + 0.5 * w), Ohmic(rho), group=k, ne=1) for k in range(n)]
    m = Model2D(sheets, [dict(circuit=k, weight=1.0) for k in range(n)], metric="axi")

    Mref = MU0 * ring.potential_matrix_axi(m.E, order=12) / np.outer(m.h, m.h)  # K = I / h on a one-element band
    Rref = np.diag(rho * (2.0 * np.pi * a) / m.h)
    np.testing.assert_allclose(m.M, Mref, rtol=1e-12)
    assert np.min(np.abs(Mref[0, 1:] / Mref[0, 0])) > 0.3  # genuinely coupled, not four separate rings
    # the self term against the thin-ring formula with the strip's geometric mean distance w exp(-3/2)
    assert Mref[0, 0] == pytest.approx(MU0 * a * (np.log(8 * a / (w * np.exp(-1.5))) - 2.0), rel=1e-3)

    tau = Mref[0, 0] / Rref[0, 0]
    rates = np.array([1000.0, -400.0, 0.0, 250.0]) / tau  # A/s: inductive and resistive voltages comparable
    cur = lambda t: rates * t
    dt = 0.05 * tau
    for linear, tol in (("direct", 1e-9), ("krylov", 1e-6)):
        m.linear = linear
        out = m.run(cur, 20 * dt, record_all=True, dt_max=dt, dt_plateau=(dt, 1.0), scheme="euler")
        assert len(out) == 21
        for r0, r1 in pairwise(out):
            want = -(Mref @ (r1["I"] - r0["I"]) / dt + Rref @ r1["I"])
            np.testing.assert_allclose(r1["u"], want, rtol=0, atol=tol * np.max(np.abs(want)), err_msg=linear)
            np.testing.assert_allclose(r1["I"], cur(r1["t"]), rtol=1e-12, atol=1e-9)
        # the loss book in joules: sum of R I^2 dt at the end of each step (implicit Euler's own book)
        q = sum(dt * float(r["I"] @ Rref @ r["I"]) for r in out[1:])
        assert out[-1]["Q"] == pytest.approx(q, rel=1e-9)
    np.testing.assert_allclose(m.inductance_uniform(), Mref, rtol=1e-12)


# ------------------------------------------------------------------------------------- the flat limit
def test_annulus_recovers_the_cartesian_strip_at_large_radius():
    """An annulus of half-width aw at radius R in a uniform axial field is locally the Brandt-Indenbom strip:
    its moment per unit circumference, m_z / (2 pi R), must converge to the Cartesian path's moment as R / aw
    grows. Same solver, mesh, law and excitation, only the kernel and the weight exchanged; and the Cartesian
    run reproduces m = -Kc aw^2 tanh(pi Ha / Kc) to 1 % (creep at n = 100), so both ends are pinned.
    Measured deviations: 1.1e-1, 1.0e-2, 1.0e-3 at R = 0.02, 0.2, 2 m (first order in aw / R)."""
    aw, Kc, n, ne = 2e-3, 1e5, 100, 120
    rate, Bmax = 0.05, 0.12
    law = PowerLaw(KcConst(Kc), n=n)
    T = Bmax / rate
    kw = dict(record=[T], dt_max=T / 120, dt_plateau=(T / 120, 1.0))

    mc = Model2D([Sheet((-aw, 0), (aw, 0), law, group=0, ne=ne, grade=0.6)], [dict(circuit=0, weight=0.0)])
    mc.Bext = lambda t: (0.0, rate * t)
    mcart = mc.moment(mc.run(lambda t: np.array([0.0]), T, **kw, scheme="euler")[-1]["x"])[1]
    assert mcart == pytest.approx(-Kc * aw * aw * np.tanh(np.pi * (Bmax / MU0) / Kc), rel=1e-2)

    errs = []
    for R in (0.02, 0.2, 2.0):
        ma = Model2D([Sheet((0.0, R - aw), (0.0, R + aw), law, group=0, ne=ne, grade=0.6)], [dict(circuit=0, weight=0.0)], metric="axi")
        ma.Bext = lambda t: (rate * t, 0.0)
        per_turn = ma.moment_z(ma.run(lambda t: np.array([0.0]), T, **kw, scheme="euler")[-1]["x"]) / (2.0 * np.pi * R)
        assert per_turn < 0.0  # diamagnetic
        errs.append(abs(per_turn / mcart - 1.0))
    assert errs[2] < 2e-3 and errs[2] < errs[1] < errs[0]


# ------------------------------------------------------------------------------------- symmetry and energy
def test_half_model_with_a_mirror_reproduces_the_full_solenoid():
    """A band from -L/2 to L/2 against its upper half with the mirror about z = 0 (the current keeps its
    sign), on the same elements: the same loss, energy, voltage, axis field and moment of the FULL magnet.
    The half model has half the unknowns, and its Newton iteration is a different one: 1e-6, the solver
    tolerance."""
    a, L, ne = 0.03, 8e-3, 40
    law = PowerLaw(KcConst(3e5), n=25.0)
    full = Model2D([Sheet((-0.5 * L, a), (0.5 * L, a), law, group=0, ne=2 * ne)], [dict(circuit=0, weight=1.0)], metric="axi")
    half = Model2D([Sheet((0.0, a), (0.5 * L, a), law, group=0, ne=ne)], [dict(circuit=0, weight=0.5)], metric="axi",
                   images=log2d.Images.half_even_x())  # fmt: skip
    cur = lambda t: np.array([1500.0 * np.sin(2 * np.pi * t / 4.0)])
    kw = dict(record=[1.0, 3.0], dt_max=0.02, dt_plateau=(0.02, 1.0))
    of, oh = full.run(cur, 3.0, **kw, scheme="euler"), half.run(cur, 3.0, **kw, scheme="euler")
    assert (full.n_copies, half.n_copies) == (1, 2) and full.nsteps == half.nsteps
    z = np.array([0.0, 2e-3, 0.02])
    for rf, rh in zip(of, oh, strict=True):
        for k in ("Q", "Qtr", "W", "Wsrc"):
            assert rh[k] == pytest.approx(rf[k], rel=1e-6), k
        assert rh["u"][0] == pytest.approx(rf["u"][0], rel=1e-6)  # the turn voltage, not half of it
        assert half.moment_z(rh["x"]) == pytest.approx(full.moment_z(rf["x"]), rel=1e-6)
        np.testing.assert_allclose(half.bz_axis(rh["x"], z), full.bz_axis(rf["x"], z), rtol=1e-6)
        np.testing.assert_allclose(half.psi_at(rh["x"], z, 0.02), full.psi_at(rf["x"], z, 0.02), rtol=1e-6)


def test_axisymmetric_energy_balance_and_transport_loss():
    """Source work = loss + stored energy + implicit-Euler numerical dissipation, in joules. A property of the
    discretisation, so it holds to solver tolerance: the check that the weight went on every term.
    And the transport loss per unit circumference, Q / (2 pi R), against the Cartesian strip with the same law,
    mesh and steps: the flat limit of the quantity most runs are made for. The annulus differs from the strip
    by curvature, aw / R = 8e-3; measured 3.8e-3 here and 4.7e-5 at ten times the radius."""
    aw, Kc, R, Tp = 2e-3, 6e5, 0.25, 4.0
    Ic = 2 * aw * Kc
    law = PowerLaw(KcConst(Kc), n=30)
    cur = lambda t: np.array([0.5 * Ic * np.sin(2 * np.pi * t / Tp)])
    Q = {}
    for metric, p1, p2 in (("axi", (0.0, R - aw), (0.0, R + aw)), ("cart", (-aw, 0.0), (aw, 0.0))):
        m = Model2D([Sheet(p1, p2, law, group=0, ne=100, grade=0.6)], [dict(circuit=0, weight=1.0)], metric=metric)
        out = m.run(cur, 1.25 * Tp, record=[0.25 * Tp, 1.25 * Tp], dt_max=Tp / 400, dt_plateau=(Tp / 400, 1.0), scheme="euler")
        Q[metric] = out[-1]["Q"] - out[0]["Q"]
        assert Q[metric] > 0.0
        bal = (out[-1]["Wsrc"] - out[0]["Wsrc"]) - Q[metric] - (out[-1]["W"] - out[0]["W"]) - (out[-1]["Dnum"] - out[0]["Dnum"])
        assert abs(bal) < 1e-6 * Q[metric], metric
    assert Q["axi"] / (2 * np.pi * R) == pytest.approx(Q["cart"], rel=5e-3)


def test_the_metric_and_its_order_are_exposed():
    m = Model2D([Sheet((0.0, 0.1), (4e-3, 0.1), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], metric=Axisymmetric(order=8))
    m12 = Model2D([Sheet((0.0, 0.1), (4e-3, 0.1), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], metric="axi")
    assert m.metric.order == 8 and m12.metric.order == 12 and m.metric.name == "axi"
    np.testing.assert_allclose(m.M, m12.M, rtol=1e-8)  # order 8 already saturates
    np.testing.assert_allclose(m.w, 2 * np.pi * 0.1)
