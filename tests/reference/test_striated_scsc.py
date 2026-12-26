"""Case C of docs/dev/ANISOTROPIC_SHEET.md: the SCSC cable as three unstriated helical sheets with a filament
cell per triangle (``em3d.striated``), against the resolved benchmark.

The reference number is NOT recomputed here: 1.3871e-3 J/m per cycle at 50 mT and 65.44 Hz is the loss of
``docs/dev/profile_3d/scsc.py ac B=0.05`` (every filament and groove meshed, 14 112 triangles, implicit Euler at
160 steps per cycle, trapezoid book) with the groove resistance of 0.105.0 (2.475e-3 ohm), run on an M3 Max on
2026-12-08 in 69 s. With the resistance up to 0.104.0 (2.585e-3) it was 1.3765e-3, on lxplus at four far-field
tolerances and on a GPU with the same five digits (PERFORMANCE.md, "The far field's tolerance for sheets").
"""

import numpy as np
import pytest

from rebco_ai.benchmarks import scsc
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape_cables import helical_tapes
from rebco_ai.em3d import Model3D
from rebco_ai.em3d.striated import StriatedSheet, cells_across, edge_columns, filament_groups, rim_columns
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials.critical_current import KcConst

RESOLVED = 1.3871e-3  # J/m per cycle


@pytest.mark.reference
def test_scsc_cable_loss_with_filament_cells():
    """Five macro columns across a tape of ten filaments: 1440 triangles and 576 unknowns against 14 112
    triangles. BDF2 at 160 steps per cycle. Measured 1.3502e-3, -2.7 % (asked 3 %, the note's threshold for the
    hysteresis loss); both numbers moved by +0.8 % with the groove resistance of 0.105.0, their ratio by nothing.
    With the resistance before: 8 and 10 columns -1.5 % and -1.2 %; 96 elements along instead of 48: -2.5 %; 320
    steps per cycle: -2.7 %. 33 s on an M3 Max. Tolerance: the comparison is between two models, not between
    platforms; the macro run itself is deterministic to rounding."""
    s = scsc.SAMPLES[None]
    wf, wg = s["wf"], s["wg"]
    W = scsc.N_FILAMENTS * wf + (scsc.N_FILAMENTS - 1) * wg
    mesh, info = helical_tapes(R=scsc.RADIUS, pitch=scsc.PITCH, ntape=scsc.N_TAPES, nfil=1, wf=W, wg=0.0, cf=5, cg=1, ns=48)
    model = Model3D(mesh, PowerLaw(KcConst(scsc.kc()), n=scsc.N_VALUE, Ec=scsc.EC), images=periodic_images(info["period"], 3, axis=2))
    cells, index = cells_across(info["across"], info["across_width"], W, wf, wg)
    ss = StriatedSheet(model, cells, info["direction"], scsc.kc(), n=scsc.N_VALUE, Ec=scsc.EC, R_groove=scsc.GROOVE_SHEET_RESISTANCE, index=index, scheme="bdf2")
    f, B = 65.44, 0.05
    Bf = lambda t: np.array([B * np.sin(2 * np.pi * f * t), 0.0, 0.0])
    ss.run(Bf, 0.25 / f, 1.0 / (160 * f))
    q0 = ss.Q
    ss.run(Bf, 1.25 / f, 1.0 / (160 * f))
    assert ss.stats["cell_fail"] == 0
    assert (ss.Q - q0) / info["period"] == pytest.approx(RESOLVED, rel=0.03)


def _coupling_curve(columns=None, cf=5, ns=24):
    """tau (s) and the geometry factor 4 mu0 Q_peak / B^2 (m^2) of the sheet model of the SCSC cable: Bx = 0.15 mT
    sin(2 pi f t) at half, once and twice 11.37 kHz, BDF2 at 160 steps per cycle, the loss of the second cycle
    after a quarter period, fitted to a Debye curve."""
    from rebco_ai.em3d import MU0
    from rebco_ai.em3d.ac import debye_fit

    s = scsc.SAMPLES[None]
    wf, wg = s["wf"], s["wg"]
    W = scsc.N_FILAMENTS * wf + (scsc.N_FILAMENTS - 1) * wg
    mesh, info = helical_tapes(R=scsc.RADIUS, pitch=scsc.PITCH, ntape=scsc.N_TAPES, nfil=1, wf=W, wg=0.0, cf=cf, cg=1, ns=ns,
                               columns=None if columns is None else edge_columns(W, wf + wg, columns))  # fmt: skip
    model = Model3D(mesh, PowerLaw(KcConst(scsc.kc()), n=scsc.N_VALUE, Ec=scsc.EC), images=periodic_images(info["period"], 3, axis=2))
    cells, index = cells_across(info["across"], info["across_width"], W, wf, wg)
    groups = filament_groups(info["across"], info["across_width"], W, wf, wg, info["station"])  # nothing to group with equal columns
    B, freqs, Q = 0.15e-3, [5684.0, 11368.0, 22736.0], []
    for f in freqs:
        ss = StriatedSheet(model, cells, info["direction"], scsc.kc(), n=scsc.N_VALUE, Ec=scsc.EC, R_groove=scsc.GROOVE_SHEET_RESISTANCE, index=index, scheme="bdf2",
                           groups=groups)  # fmt: skip
        Bf = lambda t, f=f: np.array([B * np.sin(2 * np.pi * f * t), 0.0, 0.0])
        ss.run(Bf, 1.25 / f, 1.0 / (160 * f))
        q0 = ss.Q
        ss.run(Bf, 2.25 / f, 1.0 / (160 * f))
        assert ss.stats["cell_fail"] == 0
        Q.append((ss.Q - q0) / info["period"])
    Qp, tau = debye_fit(freqs, Q)
    return tau, 4.0 * MU0 * Qp / B**2


@pytest.mark.reference
def test_scsc_coupling_time_constant_with_filament_cells():
    """The coupling currents between the filaments of the sheet, in the linear regime (the sheet has no
    frequency-domain form, so this is a time-domain run; 24 elements along a tape per pitch, which changes nothing:
    48 gives the same to 0.7 %).

    The reference is NOT recomputed: the resolved model's small-signal response (``em3d.ac``) at the same three
    frequencies and the same 24 elements along, with 16 elements per filament (24 336 triangles, 279 s):
    tau = 13.99 us, geometry factor 3.493e-5 m^2 (groove resistance of 0.105.0; with the one before, 13.40 us and
    the same factor: the time constant goes as the inverse of the resistance and the factor does not depend on
    it). That reference is itself still falling with its mesh (4, 8, 16 per filament: 3.548e-5, 3.514e-5,
    3.493e-5, and the time constant by 1.9 and 1.0 %), towards about 3.46e-5.

    Columns graded towards the tape's edges (``edge_columns(interior=3)``, 11 columns, their cells driven per
    filament: ``filament_groups``): measured 14.31 us (+2.3 %) and 3.299e-5 (-5.6 %); asked 3 % and 7 %. The
    three narrow columns at each edge are one filament and carry its uniform current (the hold of 0.114.2), so
    this is a mesh of seven columns for the coupling current: meshed as such, without groups, 14.25 us and
    3.233e-5. (Until 0.114.1, the group's columns free: 14.16 us and 3.380e-5, -3.2 %; that freedom cost 7 to 35 %
    in the hysteresis loss. From 0.114.2 to 0.116.0 the hold forbade the filament's current to change along the
    tape: 16.55 us and 2.298e-5, 34 % low, and this test failed in the nightly run for three nights before it
    was read.) Five EQUAL columns: 13.99 us and 3.000e-5, 14 % low in the coupling
    loss, which is the first-order error of equal columns at the edges (10 columns 7 %, 20 columns 4 %;
    ANISOTROPIC_SHEET.md section 25) and is asserted as such so that the test says what a coarse mesh does.
    Both are held to 2 % of what was measured. 196 s on an M3 Max."""
    tau, A = _coupling_curve(columns=3)
    assert tau == pytest.approx(13.99e-6, rel=0.03) and tau == pytest.approx(14.31e-6, rel=0.02)
    assert A == pytest.approx(3.493e-5, rel=0.07) and A == pytest.approx(3.299e-5, rel=0.02)
    tau5, A5 = _coupling_curve(cf=5)
    assert tau5 == pytest.approx(13.99e-6, rel=0.03) and A5 == pytest.approx(3.000e-5, rel=0.02) and A5 < 0.9 * 3.493e-5


@pytest.mark.reference
def test_two_helical_layers_with_transport_current():
    """Two layers of three striated tapes each (five filaments of 0.392 mm, grooves of 10 um and 2.6e-4 ohm, pitch
    20 mm, alternating helicity, all tapes joined at the ends), a transverse field ramped to 5 mu0 Kc and the
    transport current to 0.6 Ic together in 100 s, 100 implicit Euler steps. The case that exposed the wrong
    filament direction on helical meshes (0.86.0): before, the sheet lost 6.6e-5 and 4.4e-4 J per period here.

    The reference is the resolved model with EIGHT elements per filament (12 672 triangles, run on 2026-12-19 with
    0.118.0): 1.4523e-5 J per period at half the ramp and 3.7923e-5 at its end. It is not recomputed here. Up to
    0.117.2 the left-handed layer carried its current the other way, in the reference and in the sheet alike, and
    the cable no net current (KNOWN_ISSUES 0.118.0); the numbers were then 1.4513e-5 and 3.7922e-5, 0.07 % and
    0.003 % away: at 5 mu0 Kc this case is the field's. With TWO elements per filament the resolved model gives
    1.4075e-5 and 3.0991e-5: 3 % and 18 % low, which is the resolution the cable project's references of case D
    have. Without transport current two elements are enough (1.2710e-5 and 2.7962e-5 against 1.2863e-5 and
    2.8201e-5 with eight).
    The sheet (1440 triangles): measured 1.4526e-5 and 3.8845e-5, +0.02 % and +2.4 %; asked 3 % and 5 %."""
    from rebco_ai.conductors.tape_cables import helical_layers
    from rebco_ai.em3d import MU0

    nfil, wf, wg, KC, n = 5, 0.392e-3, 10e-6, 2e4, 25.0
    W = nfil * wf + (nfil - 1) * wg
    mesh, info = helical_layers(1.5e-3, 20e-3, [3, 3], 1, W, 0.0, dr=5e-5, phase=0.37, alternate=True, parallel="all", cf=nfil, cg=1, ns=24)
    model = Model3D(mesh, PowerLaw(KcConst(KC), n=n), images=periodic_images(info["period"], 3, axis=2))
    cells, index = cells_across(info["across"], info["across_width"], W, wf, wg)
    ss = StriatedSheet(model, cells, info["direction"], KC, n=n, R_groove=2.6e-4, index=index)
    ts, Ic = 100.0, 6 * nfil * wf * KC
    Bf = lambda t: np.array([5.0 * MU0 * KC * t / ts, 0.0, 0.0])
    cur = lambda t: np.array([0.6 * Ic * min(t / ts, 1.0)])
    ss.run(Bf, 0.5 * ts, ts / 100, currents=cur)
    assert ss.Q == pytest.approx(1.4523e-5, rel=0.03)
    ss.run(Bf, ts, ts / 100, currents=cur)
    assert ss.stats["cell_fail"] == 0
    assert ss.Q == pytest.approx(3.7923e-5, rel=0.05)
    # the six tapes share the cable's current and all carry it the same way
    I = model.strand_currents(ss.x)
    assert I.sum() == pytest.approx(cur(ts)[0], rel=1e-9) and np.all(I > 0.0)


@pytest.mark.reference
def test_two_helical_layers_with_transport_current_and_rows():
    """The case above with ``rows=`` (0.117.0, DECISIONS D57): the five filaments of every station of every tape
    solved together, the macro model without the 2D field and potential of the station's own cross-section. On a
    helix what the macro model keeps is the curvature, the twist, the other tapes and the other layer, so this is
    the test of the split where it is not trivial (on a straight endless tape nothing is left of it).

    Same reference (resolved, eight elements per filament: 1.4523e-5 and 3.7923e-5 J per period). Measured
    1.4474e-5 and 3.8569e-5, -0.34 % and +1.70 % (single cells: +0.02 % and +2.43 %); asked 3 % and 5 % of the
    reference as above, and 1 % of what was measured, so that a change of the split shows. 29 s on an M5 Pro,
    145 Newton iterations where the single cells take 200."""
    from rebco_ai.conductors.tape_cables import helical_layers
    from rebco_ai.em3d import MU0
    from rebco_ai.em3d.tapecell import TapeCell

    nfil, wf, wg, KC, n = 5, 0.392e-3, 10e-6, 2e4, 25.0
    W = nfil * wf + (nfil - 1) * wg
    mesh, info = helical_layers(1.5e-3, 20e-3, [3, 3], 1, W, 0.0, dr=5e-5, phase=0.37, alternate=True, parallel="all", cf=nfil, cg=1, ns=24)
    model = Model3D(mesh, PowerLaw(KcConst(KC), n=n), images=periodic_images(info["period"], 3, axis=2))
    rows = dict(across=info["across"], width=info["across_width"], station=info["station"])
    ss = StriatedSheet(model, TapeCell(wf, wg, nfil), info["direction"], KC, n=n, R_groove=2.6e-4, rows=rows)
    ts, Ic = 100.0, 6 * nfil * wf * KC
    Bf = lambda t: np.array([5.0 * MU0 * KC * t / ts, 0.0, 0.0])
    cur = lambda t: np.array([0.6 * Ic * min(t / ts, 1.0)])
    ss.run(Bf, 0.5 * ts, ts / 100, currents=cur)
    assert ss.Q == pytest.approx(1.4523e-5, rel=0.03) and ss.Q == pytest.approx(1.4474e-5, rel=0.01)
    ss.run(Bf, ts, ts / 100, currents=cur)
    assert ss.stats["cell_fail"] == 0
    assert ss.Q == pytest.approx(3.7923e-5, rel=0.05) and ss.Q == pytest.approx(3.8569e-5, rel=0.01)


@pytest.mark.reference
def test_one_helical_layer_of_close_tapes_with_rim_columns():
    """Six striated tapes side by side on one layer, 0.23 mm apart (five filaments, radius 2.8 mm, pitch 20.73 mm),
    a transverse field to 1.07 mu0 Kc, down to a tenth and up again, no transport current: the filaments are
    uncoupled, so what a tape shows its neighbours is its cells' moments on the macro nodes. Those are zero at the
    tape's rim, and with one column per filament the loss is LOW: the cable project's question of 2026-12-16.

    Reference, not recomputed: the resolved model with eight elements per filament and 32 stations per pitch
    (16 896 triangles, implicit Euler, 40 steps a ramp, 121 s): 5.91634e-3, 3.27968e-3 and 3.27905e-3 J per period for
    the three ramps; with transport current 64 stations give 0.2 % more than 32. Measured with ``rim_columns``: -0.33,
    -1.22 and -1.18 %, asked 2 %; with one column per filament -1.17, -3.37 and -3.33 %, asserted to be worse than 2 %,
    so that a change of the projection shows."""
    from rebco_ai.conductors.tape_cables import helical_layers
    from rebco_ai.em3d import MU0
    from rebco_ai.em3d.tapecell import TapeCell

    nfil, wf, wg, KC, ts = 5, 0.392e-3, 10e-6, 6.5e5, 1334.0
    W = nfil * wf + (nfil - 1) * wg
    Bf = lambda t: np.array([0.87 * np.interp(t / ts, [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 0.1, 1.0]), 0.0, 0.0])
    assert 0.87 / (MU0 * KC) == pytest.approx(1.065, abs=1e-3)
    ref, err = np.array([5.91634e-3, 3.27968e-3, 3.27905e-3]), []
    for kw in (dict(columns=rim_columns(wf, wg, nfil)), dict(cf=nfil)):
        mesh, info = helical_layers(2.7975e-3, 20.73e-3, [6], 1, W, 0.0, parallel="all", cg=1, ns=32, **kw)
        model = Model3D(mesh, PowerLaw(KcConst(KC), n=30.0), images=periodic_images(info["period"], 3, axis=2), compress=dict(tol=1e-5))
        rows = dict(across=info["across"], width=info["across_width"], station=info["station"])
        ss = StriatedSheet(model, TapeCell(wf, wg, nfil), info["direction"], KC, n=30.0, R_groove=2.6e-4, rows=rows)
        q = [0.0]
        for k in (1, 2, 3):
            ss.run(Bf, k * ts, ts / 40, currents=lambda t: np.array([0.0]))
            q.append(ss.Q)
        err.append(np.diff(q) / ref - 1.0)
        assert ss.stats["cell_fail"] == 0
    print(err)
    assert np.abs(err[0]).max() < 0.02
    assert err[1][1] < -0.02 and err[1][2] < -0.02
