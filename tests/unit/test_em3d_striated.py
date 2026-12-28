"""A striated tape as an anisotropic sheet with a filament cell (``em3d.striated``, EXPERIMENTAL; the formulation
and its verification plan: docs/dev/ANISOTROPIC_SHEET.md, DECISIONS D38).

Case A, the cell alone, against the 2D solver (another code: Galerkin log-kernel sheets), which has the same
power law; a critical-state closed form would differ by the creep (Brandt's strip: +6 % at n = 25 here).
Case B, the macro model with one cell per triangle against the resolved ``Model3D`` of the same tape, grooves
meshed: endless (the filaments exchange current only through infinity) and of finite length (the currents
cross the grooves near the ends). Tolerances are the note's (1 % for the cell, 3 % for the tape) unless a
measured value is stated.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.em3d.striated import CellStates, FilamentCell, StriatedSheet
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials.critical_current import KcConst

KC, NEXP = 2e4, 25.0
LAW = PowerLaw(KcConst(KC), n=NEXP)


def _cell_loss(cell, B0, nt=200, cycles=1.25):
    cs = CellStates(cell, 1)
    Bf = lambda t: B0 * np.sin(2 * np.pi * t)
    Q, dt = 0.0, 1.0 / nt
    for i in range(round(cycles * nt)):
        out, _ = cs.step(0.0, 0.0, Bf((i + 1) * dt) - Bf(i * dt), dt, KC, 1e-4, NEXP, commit=True)
        assert out[0, 4] > 0  # the cell's Newton converged
        Q += out[0, 2] * cell.a * dt
    return Q


def test_cell_alone_against_the_2d_solver():
    """A filament of 0.94 mm, no net current, normal AC field of amplitude mu0 Kc, loss per length over 1.25
    cycles. Without neighbours against one sheet of the 2D solver: measured 4e-5 apart (asked 1 %: the two share
    nothing but the law). In an endless row with grooves of 80 um: the 2D solver has no periodic images, so the
    reference is rows of 5, 11 and 21 strips per strip (3.7056e-4, 3.8068e-4, 3.8570e-4 J/m, run for this test on
    2026-11-29 with 16 elements per strip and steps of 0.005) extrapolated linearly in 1 / N from the last two:
    3.912e-4, itself uncertain by some 0.5 %; the cell gives 3.932e-4. And a row with grooves five filaments wide
    is the single strip to 1 % (measured 0.3 %)."""
    wf, g, B0 = 0.94e-3, 0.08e-3, MU0 * KC
    m2 = Model2D([Sheet((-wf / 2, 0.0), (wf / 2, 0.0), LAW, group=0, ne=16, grade=0.6)], [dict(circuit=0, weight=1.0)])
    m2.Bext = lambda t: (0.0, B0 * np.sin(2 * np.pi * t))
    ref = m2.run(lambda t: np.zeros(1), 1.25, record=[1.25], dt_max=0.005, dt_plateau=(0.005, 1.0), scheme="euler")[-1]["Q"]
    alone = _cell_loss(FilamentCell(wf, g, kind="isolated"), B0)
    assert alone == pytest.approx(ref, rel=0.01)
    assert _cell_loss(FilamentCell(wf, g), B0) == pytest.approx(3.912e-4, rel=0.01)
    assert _cell_loss(FilamentCell(wf, 5 * wf), B0) == pytest.approx(alone, rel=0.01)
    assert _cell_loss(FilamentCell(wf, g), B0) > 1.15 * alone  # the neighbours matter: +19 %


def test_cell_sensitivities_are_the_derivatives():
    """What the macro Newton takes from the cell: dE0 and dMc with respect to the macro current and to the normal
    field at the end of the step, against central differences from the same starting state (asked 1e-6; measured
    1e-8 to 1e-7). And the two cross terms are one number, as the energy wants: dE0/dBn dt = dMc/dKm."""
    cell = FilamentCell(0.3e-3, 0.02e-3)
    cs = CellStates(cell, 1)
    cs.step(0.3 * KC, 0.0, 4e-3, 0.01, KC, 1e-4, NEXP, commit=True)
    Km, dB, dt = 0.5 * KC, 2e-3, 0.01
    sens = cs.step(Km, 0.0, dB, dt, KC, 1e-4, NEXP)[1]
    for col, (dK, dBn) in enumerate([(1e-4 * KC, 0.0), (0.0, 1e-7)]):
        up, dn = cs.step(Km + dK, 0.0, dB + dBn, dt, KC, 1e-4, NEXP)[0], cs.step(Km - dK, 0.0, dB - dBn, dt, KC, 1e-4, NEXP)[0]
        fd = (up[0, :2] - dn[0, :2]) / (2 * (dK + dBn))
        assert sens[0, 2 * col : 2 * col + 2] == pytest.approx(fd, rel=1e-6)
    assert sens[0, 2] * dt == pytest.approx(sens[0, 1], rel=1e-9)  # reciprocity: dE0/dBn dt = dMc/dKm


def test_cell_sensitivities_with_a_crossing_current():
    """The nine sensitivities with a crossing current Ky in the cell (0.113.0): E0, the moment Mc and the
    filament's resistance Ry to the crossing current, with respect to Km, Bn and Ky, against central differences
    (asked 1e-5; measured 1e-9 to 2e-7). Until 0.112.1 the Jacobian had neither the answers to Ky nor those of Ry."""
    cell = FilamentCell(0.3e-3, 0.02e-3)
    cs = CellStates(cell, 1)
    cs.step(0.3 * KC, 0.1 * KC, 4e-3, 0.01, KC, 1e-4, NEXP, commit=True)
    Km, Ky, dB, dt = 0.7 * KC, 0.4 * KC, 2e-3, 0.01
    sens = cs.step(Km, Ky, dB, dt, KC, 1e-4, NEXP)[1][0]
    where = {0: (0, 1, 6), 1: (2, 3, 7), 2: (4, 5, 8)}  # the columns of dE0, dMc, dRy per input
    for col, (dK, dBn, dKy) in enumerate([(1e-4 * KC, 0.0, 0.0), (0.0, 1e-7, 0.0), (0.0, 0.0, 1e-4 * KC)]):
        up = cs.step(Km + dK, Ky + dKy, dB + dBn, dt, KC, 1e-4, NEXP)[0][0]
        dn = cs.step(Km - dK, Ky - dKy, dB - dBn, dt, KC, 1e-4, NEXP)[0][0]
        fd = (up[[0, 1, 3]] - dn[[0, 1, 3]]) / (2 * (dK + dBn + dKy))
        assert sens[list(where[col])] == pytest.approx(fd, rel=1e-5)


def _tape(nf, wf, g, ye, periodic, Rg, ne=8):
    """The resolved mesh of a tape of nf filaments (ne graded elements across each, one across a groove) with its
    laws, and the macro mesh with one column per filament and the edge columns marked."""
    a, w = wf + g, nf * wf + (nf - 1) * g
    sf = 0.5 * (1 + np.sin(0.5 * np.pi * np.linspace(-1, 1, ne + 1)))
    xe, reg = [-w / 2], []
    for k in range(nf):
        xe += list(-w / 2 + k * a + wf * sf[1:])
        reg += [1] * ne
        if k < nf - 1:
            xe.append(-w / 2 + (k + 1) * a)
            reg.append(0)
    xm = np.array([-w / 2] + [-w / 2 + k * a - g / 2 for k in range(1, nf)] + [w / 2])
    macro = rect_mesh(xm, ye, periodic=periodic)
    edge = ((macro.cent[:, 0] < xm[1]) | (macro.cent[:, 0] > xm[-2])).astype(int)
    return rect_mesh(np.array(xe), ye, region=reg, periodic=periodic), {1: LAW, 0: Ohmic(Rg)}, macro, edge


def test_endless_tape_against_the_resolved_model():
    """Six filaments of 0.3 mm with grooves of 20 um, endless (periodic images), normal AC field of amplitude
    mu0 Kc, 1.25 cycles in steps of 0.01. The filaments share current through infinity, so the tape screens as a
    whole AND every filament is magnetised: both parts of the split carry weight. Macro 48 triangles against 424.
    Loss: measured -1.3 % (asked 3 %). The stream function at the grooves, which is the filaments' net currents:
    measured within 3 % of the largest (asked 5 %)."""
    nf, wf, g, L = 6, 0.3e-3, 0.02e-3, 0.6e-3
    ye, img = np.linspace(0.0, L, 5), periodic_images(L, 10, axis=1)
    Bf = lambda t: np.array([0.0, 0.0, MU0 * KC * np.sin(2 * np.pi * t)])
    mesh, laws, macro, edge = _tape(nf, wf, g, ye, True, 1e-4)
    mr = Model3D(mesh, laws, images=img)
    ref = mr.run(Bf, 1.25, record=[1.25], dt_max=0.01, scheme="euler")[-1]
    mm = Model3D(macro, LAW, images=img)
    ss = StriatedSheet(mm, [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)], (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=edge)
    ss.run(Bf, 1.25, 0.01)
    assert ss.stats["cell_fail"] == 0
    assert ss.Q == pytest.approx(ref["Q"], rel=0.03)
    # the moment per period of an endless tape: against the resolved model's moment_periodic, asked 3 %;
    # its plain moment() counts the filaments' magnetisation at half and is not the same quantity
    assert ss.moment(periodic_axis=1)[2] == pytest.approx(mr.moment_periodic(ref["x"], axis=1)[2], rel=0.03)
    Tm = (mm.Q @ ss.x)[: nf + 1]
    Tr = ref["T"][: 9 * nf]  # the first row of the resolved mesh: 8 elements and a groove per filament
    grooves = np.array([0.0] + [0.5 * (Tr[9 * k - 1] + Tr[9 * k]) for k in range(1, nf)] + [0.0])
    assert np.abs(Tm - grooves).max() < 0.05 * np.abs(grooves).max()


@pytest.mark.parametrize("Rg", [1e-6, 1e-4])
def test_finite_tape_with_coupling_currents_against_the_resolved_model(Rg):
    """Six filaments, 6 mm long, 24 elements along, normal AC field of amplitude mu0 Kc to t = 0.75 in steps of
    0.01: the currents cross the grooves near the ends. Groove sheet resistance 1e-6 ohm (the filaments coupled:
    the moment at the peak is more than twice the other's) and 1e-4 ohm (nearly decoupled).
    Loss, asked 3 %: measured -0.8 % (coupled) and +2.1 % (decoupled).
    Moment, asked 5 %: measured +1.2 % and +3.6 %, the same at both times.
    NOT converged along the tape in the decoupled case: with 16 elements along, +4.0 % in loss and +5.8 % in
    moment; with 24, the numbers above; halving the time step changes nothing in the fourth digit, and a
    resolved reference with 16 elements per filament instead of 8 gives the same. The suspect is the ends, where
    a filament's magnetisation currents close and the cell knows no end; not established. A tape of FOUR filaments,
    4 mm long: moment 7.7 % off. From 1e-6 to 1e-2 ohm over 1.25 cycles: loss -0.8 to +2.3 %, moment 0.7 to 3.7 %
    (PERFORMANCE.md)."""
    nf, wf, g = 6, 0.3e-3, 0.02e-3
    ye = np.linspace(-3e-3, 3e-3, 25)
    Bf = lambda t: np.array([0.0, 0.0, MU0 * KC * np.sin(2 * np.pi * t)])
    mesh, laws, macro, edge = _tape(nf, wf, g, ye, False, Rg)
    mr = Model3D(mesh, laws)
    ref = mr.run(Bf, 0.75, record=[0.25, 0.75], dt_max=0.01, scheme="euler")
    mm = Model3D(macro, LAW)
    ss = StriatedSheet(mm, [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)], (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=Rg, index=edge)
    ss.run(Bf, 0.25, 0.01)
    m1 = ss.moment()[2]
    ss.run(Bf, 0.75, 0.01)
    assert m1 == pytest.approx(ref[0]["m"][2], rel=0.05)
    assert ss.Q == pytest.approx(ref[1]["Q"], rel=0.03)
    assert ss.moment()[2] == pytest.approx(ref[1]["m"][2], rel=0.05)


@pytest.mark.parametrize("amp", [0.3, 1.0])
def test_kc_of_the_field_at_every_point_of_the_filaments(amp):
    """``StriatedSheet(Kc=None)``: the model's law, here a Kim law whose field scale of 5 mT is far below the
    applied amplitude (mu0 Kc0 = 25 mT times ``amp``), so that Kc varies by a factor of 1.3 to 2 across the tape
    and through the cycle. Endless tape of six filaments, 1.25 cycles in steps of 0.01, against the resolved model
    with its self field. Loss: measured +0.3 % (amp 0.3) and -1.7 % (amp 1); asked 3 %. The same macro model with
    Kc held at its zero-field value is 24 % low and 41 % high: the comparison sees the field dependence, and the
    cell's share of it. Two passes on Kc per step; four give the same to 2e-3 (measured)."""
    from rebco_ai.materials.critical_current import KcKim

    nf, wf, g, L = 6, 0.3e-3, 0.02e-3, 0.6e-3
    law = PowerLaw(KcKim(Jc0=1e10, B0=5e-3, alpha=0.7, k=0.3, delta=2e-6), n=NEXP)
    ye, img = np.linspace(0.0, L, 5), periodic_images(L, 10, axis=1)
    Bf = lambda t: np.array([0.0, 0.0, amp * MU0 * KC * np.sin(2 * np.pi * t)])
    mesh, laws, macro, edge = _tape(nf, wf, g, ye, True, 1e-4)
    ref = Model3D(mesh, {1: law, 0: laws[0]}, images=img).run(Bf, 1.25, record=[1.25], dt_max=0.01, scheme="euler")[-1]["Q"]
    cells = [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)]
    ss = StriatedSheet(Model3D(macro, law, images=img), cells, (0.0, 1.0, 0.0), R_groove=1e-4, index=edge)
    ss.run(Bf, 1.25, 0.01)
    assert ss.stats["cell_fail"] == 0 and ss.Kc.shape == (macro.Ne, 16) and ss.Kc.max() > 1.25 * ss.Kc.min()
    assert ss.Q == pytest.approx(ref, rel=0.03)
    const = StriatedSheet(Model3D(macro, law, images=img), cells, (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=edge)
    const.run(Bf, 1.25, 0.01)
    assert abs(const.Q / ref - 1.0) > 0.2


def test_compressed_model_gives_the_dense_result():
    """With ``Model3D(compress=...)`` nothing is a matrix: the inductance, the field at the centroids and the
    cells' moments on the nodes are products, and the Newton systems go to flexible GMRES with a sparse LU of the
    near inductance and the law's tangent as preconditioner (0.75.0). The finite tape of six filaments to
    t = 0.5: loss, moment and state against the dense path, asked 1e-6 (measured 3e-9, 3e-11, 3e-11; the Newton
    corrections are solved to 1e-7). No GMRES failure, at most 10 iterations per Newton system (measured 6.4),
    one factorisation for the 50 steps."""
    nf, wf, g = 6, 0.3e-3, 0.02e-3
    ye = np.linspace(-3e-3, 3e-3, 25)
    Bf = lambda t: np.array([0.0, 0.0, MU0 * KC * np.sin(2 * np.pi * t)])
    macro, edge = _tape(nf, wf, g, ye, False, 1e-4)[2:]
    out = []
    for comp in (None, dict(tol=1e-8)):
        ss = StriatedSheet(Model3D(macro, LAW, compress=comp), [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)], (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=edge)
        ss.normal_field = None  # the field tree, as until 0.113.0; the H-matrix operator below
        ss.run(Bf, 0.5, 0.01)
        out.append(ss)
    dense, comp = out
    assert not comp.dense and dense.dense
    assert comp.Q == pytest.approx(dense.Q, rel=1e-6) and comp.moment()[2] == pytest.approx(dense.moment()[2], rel=1e-6)
    assert np.abs(comp.x - dense.x).max() < 1e-6 * np.abs(dense.x).max()
    st = comp.stats
    assert st["gmres_failures"] == 0 and st["gmres"] <= 10 * st["newton"] and st["factorisations"] <= 2
    # 0.95.0: inside the Krylov products the field tree is coarser (theta 0.4); with the model's own tree there
    # (theta None) the result is the same to 1e-8, with fewer Newton iterations (measured 94 against 102)
    ss = StriatedSheet(Model3D(macro, LAW, compress=dict(tol=1e-8)), [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)], (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=edge)
    ss.krylov["theta"] = None
    ss.normal_field = None
    ss.run(Bf, 0.5, 0.01)
    assert comp.krylov["theta"] == 0.4 and ss.Q == pytest.approx(comp.Q, rel=1e-8) and ss.stats["newton"] <= st["newton"]
    assert st["factor_kind"] in ("DenseFactor", "CholmodFactor", "SuperLU")
    # 0.113.0: a Newton correction is solved only as far as that iteration can use it (krylov["forcing"]); with
    # every correction solved to 1e-7 (forcing 0, as until 0.112.1) the loss is the same to 1e-6 for more GMRES
    fx = StriatedSheet(Model3D(macro, LAW, compress=dict(tol=1e-8)), [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)], (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=edge)
    fx.krylov["forcing"] = 0.0
    fx.normal_field = None
    fx.run(Bf, 0.5, 0.01)
    # (measured: 395 GMRES iterations against 724 for the same 110 Newton iterations, the loss to 5e-9)
    assert fx.Q == pytest.approx(comp.Q, rel=1e-6) and st["gmres"] < 0.8 * fx.stats["gmres"]
    # 0.114.0: the cells' normal field as an H-matrix operator on the nodal stream function (the default,
    # tol 1e-5), in the residual and in the Krylov products. Against the dense path only to 1e-4: the dense path's
    # field matrix is made with the field tree at an opening of 0.1, which is 1e-4 off the direct sum
    # (test_em3d_normal_field.py), the operator 6e-8. Measured: the loss 1.7e-5 from the dense path's at either
    # tolerance, the two operators' losses 2e-9 apart; no more Newton iterations than with the tree.
    hq = []
    for tol in (1e-5, 1e-8):
        hs = StriatedSheet(Model3D(macro, LAW, compress=dict(tol=1e-8)), [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)], (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=edge)
        assert hs.normal_field == dict(tol=1e-5, leaf=32)
        hs.normal_field["tol"] = tol
        hs.run(Bf, 0.5, 0.01)
        assert hs._nf and hs.stats["normal_field_mb"] > 0.0 and hs.stats["gmres_failures"] == 0
        assert hs.Q == pytest.approx(dense.Q, rel=1e-4) and hs.moment()[2] == pytest.approx(dense.moment()[2], rel=1e-4)
        assert hs.stats["newton"] <= st["newton"]
        # 0.114.1: where a step's time goes, by part (wall seconds; the cells' field includes the operator's build)
        sec = hs.stats["seconds"]
        assert set(sec) == {"field", "inductance", "cells", "kc", "precond", "factor"} and all(v > 0.0 for k, v in sec.items() if k != "kc")
        assert sec["field"] >= hs.stats["normal_field_s"]
        hq.append(hs.Q)
    assert hq[0] == pytest.approx(hq[1], rel=1e-6)


def test_bdf2_is_second_order_where_euler_is_first():
    """``scheme="bdf2"`` (0.76.0): a BDF2 step is an implicit Euler step of 2 dt / 3 from (4 old - older) / 3 (for
    unequal steps of dt / a0 from c1 old + c2 older, ``linalg.stepctl.bdf2_as_euler``, since 0.122.9), for
    the macro flux, the applied field and the cells alike; the loss by the trapezoid rule. The finite tape with
    grooves of 1e-5 ohm (a coupling time constant inside the cycle) to t = 0.75, against BDF2 at 400 steps per
    cycle. Measured at 100 steps per cycle: BDF2 1e-5 in loss and 4e-4 in moment (asked 2e-3); Euler -4.9e-3 and
    +2.3e-2 (asked: more than 3e-3 and 1e-2 off), halving with the step (Euler at 200 and 400: -2.5e-3, -1.2e-3)."""
    nf, wf, g = 6, 0.3e-3, 0.02e-3
    Bf = lambda t: np.array([0.0, 0.0, MU0 * KC * np.sin(2 * np.pi * t)])
    macro, edge = _tape(nf, wf, g, np.linspace(-3e-3, 3e-3, 25), False, 1e-5)[2:]
    mm = Model3D(macro, LAW)

    def run(scheme, nt):
        ss = StriatedSheet(mm, [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)], (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-5, index=edge, scheme=scheme)
        ss.run(Bf, 0.75, 1.0 / nt)
        return ss.Q, ss.moment()[2]

    ref, b, e = run("bdf2", 400), run("bdf2", 100), run("euler", 100)
    assert b[0] == pytest.approx(ref[0], rel=2e-3) and b[1] == pytest.approx(ref[1], rel=2e-3)
    assert abs(e[0] / ref[0] - 1.0) > 3e-3 and abs(e[1] / ref[1] - 1.0) > 1e-2
    with pytest.raises(ValueError, match="scheme"):
        StriatedSheet(mm, FilamentCell(wf, g), (0.0, 1.0, 0.0), KC, scheme="rk4")


def test_macro_mesh_that_does_not_follow_the_filaments():
    """Ten filaments of 184 um with grooves of 17 um (the SCSC cable's tape), endless, on a macro mesh of FIVE
    uniform columns: a column holds two filaments, and ``cells_across`` gives the two edge columns a kernel
    blended between the periodic and the edge one (mix 0.75: one of their two filaments is an edge filament).
    Loss over 1.25 cycles against the resolved tape (712 triangles against 40): measured -0.7 % (asked 3 %);
    with one column per filament -1.5 %, with 3 to 8 columns -2.0 to -0.7 %.
    Where the grooves conduct well (1e-6 ohm, a finite tape) the columns must resolve the tape's own screening
    current as on any tape: 3 columns are 14 % low there, 8 columns 0.8 % (ANISOTROPIC_SHEET.md section 14)."""
    from rebco_ai.em3d.striated import cells_across

    nf, wf, g, L = 10, 0.184e-3, 0.017e-3, 0.4e-3
    w = nf * wf + (nf - 1) * g
    ye, img = np.linspace(0.0, L, 5), periodic_images(L, 10, axis=1)
    Bf = lambda t: np.array([0.0, 0.0, MU0 * KC * np.sin(2 * np.pi * t)])
    mesh, laws = _tape(nf, wf, g, ye, True, 1e-4)[:2]
    ref = Model3D(mesh, laws, images=img).run(Bf, 1.25, record=[1.25], dt_max=0.01, scheme="euler")[-1]["Q"]
    xm = np.linspace(-w / 2, w / 2, 6)
    macro = rect_mesh(xm, ye, periodic=True)
    col = np.searchsorted(xm, macro.cent[:, 0]) - 1
    cells, index = cells_across(0.5 * (xm[1:] + xm[:-1])[col], np.diff(xm)[col], w, wf, g)
    assert [round(c.mix, 2) for c in cells] == [0.75, 1.0] and sorted(np.bincount(index)) == [16, 24]
    ss = StriatedSheet(Model3D(macro, LAW, images=img), cells, (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=index)
    ss.run(Bf, 1.25, 0.01)
    assert ss.Q == pytest.approx(ref, rel=0.03)


def test_helical_tapes_report_where_a_triangle_sits_across_its_tape():
    """``helical_tapes`` gives per triangle the middle and the width of its column across the tape (0.77.0), which
    ``cells_across`` needs. Checked against the geometry: the distance of the centroid from the tape's centre
    line, measured along the surface across the tape, for a tape of one "filament" (an unstriated sheet)."""
    from rebco_ai.conductors.tape_cables import helical_tapes

    R, pitch, W = 1.5e-3, 9.48e-3, 2e-3
    mesh, info = helical_tapes(R=R, pitch=pitch, ntape=3, nfil=1, wf=W, wg=0.0, cf=5, ns=24)
    assert info["across"].shape == (mesh.Ne,) and np.allclose(info["across_width"], W / 5)
    assert sorted(np.unique(np.round(info["across"] / (W / 5), 6))) == [-2.0, -1.0, 0.0, 1.0, 2.0]
    Pm = 2 * np.pi * R
    sa, ca = Pm / np.hypot(pitch, Pm), pitch / np.hypot(pitch, Pm)
    xi = R * np.arctan2(mesh.cent[:, 1], mesh.cent[:, 0]) - Pm * info["tape_of_tri"] / 3
    u = np.array([[(xi + j * Pm) * ca - (mesh.cent[:, 2] + k * pitch) * sa for j in range(-3, 4)] for k in range(-2, 3)]).reshape(-1, mesh.Ne)
    best = u[np.argmin(np.abs(u - info["across"][None, :]), axis=0), np.arange(mesh.Ne)]
    # a triangle's centroid is a sixth of its column from the column's middle, towards its base
    assert np.abs(best - info["across"]).max() < (W / 5) / 6 * 1.05


def test_columns_graded_towards_the_edges_of_a_tape():
    """``striated.edge_columns``: columns from an eighth of a period at each edge, doubling, until the equal
    interior ones are narrower than the next; symmetric, increasing, from edge to edge. ``helical_tapes(columns=)``
    makes the macro mesh with them (one material only) and reports each triangle's column, which ``cells_across``
    turns into cells: the outermost column lies in the edge filament alone (mix 0.5)."""
    from rebco_ai.conductors.tape_cables import helical_layers, helical_tapes
    from rebco_ai.em3d.striated import cells_across, edge_columns

    wf, g = 184e-6, 17.23e-6
    a, W = wf + g, 10 * wf + 9 * g
    c = edge_columns(W, a, 3)
    w = np.diff(c)
    assert len(c) == 12 and c[0] == -W / 2 and c[-1] == W / 2 and np.all(w > 0) and np.allclose(w, w[::-1])
    np.testing.assert_allclose(w[:4] / a, [0.125, 0.25, 0.5, 1.0])
    assert np.allclose(w[4:7], w[4]) and w[4] > w[3]
    assert len(edge_columns(W, a, 5)) == 14 and len(edge_columns(W, a, 100)) == 101  # interior columns narrower than a / 8: no rim column
    assert len(edge_columns(W, a, 5, first=0.25, ratio=3.0)) == 5 + 2 * 2 + 1
    with pytest.raises(ValueError):
        edge_columns(W, a, 0)
    mesh, info = helical_tapes(R=1.5e-3, pitch=9.48e-3, ntape=3, nfil=1, wf=W, wg=0.0, ns=16, columns=c)
    assert mesh.Ne == 3 * 16 * 2 * 11 and info["nodes_across"] == 12
    assert info["station"].shape == (mesh.Ne,) and np.all(np.bincount(info["station"]) == 2 * 11) and info["station"].max() == 3 * 16 - 1
    np.testing.assert_allclose(np.unique(np.round(info["across_width"], 12)), np.unique(np.round(w, 12)))
    assert info["across"].min() == pytest.approx(-W / 2 + 0.0625 * a) and info["across"].max() == pytest.approx(W / 2 - 0.0625 * a)
    cells, index = cells_across(info["across"], info["across_width"], W, wf, g)
    assert cells[0].mix == 0.5 and cells[-1].mix == 1.0 and np.all(np.asarray([cells[i].mix for i in index])[np.abs(info["across"]) > W / 2 - a] < 1.0)
    for bad in (c[1:], c[::-1], np.concatenate([c[:3], c[2:]])):
        with pytest.raises(ValueError, match="columns"):
            helical_tapes(R=1.5e-3, pitch=9.48e-3, ntape=3, nfil=1, wf=W, wg=0.0, ns=16, columns=bad)
    with pytest.raises(ValueError, match="columns"):
        helical_tapes(R=1.5e-3, pitch=9.48e-3, ntape=3, nfil=2, wf=W / 2, wg=0.0, ns=16, columns=c)
    m2, i2 = helical_layers(1.5e-3, 20e-3, [3, 3], 1, W, 0.0, dr=5e-5, parallel="all", ns=16, columns=c)
    assert m2.Ne == 2 * mesh.Ne and i2["across"].shape == (m2.Ne,) and len(np.unique(i2["station"])) == 2 * 3 * 16


def test_columns_narrower_than_a_filament_are_driven_as_one_filament():
    """A column narrower than a filament must not drive a whole-filament cell with its own current density: at a
    tape's edge under transport current that is several times the filament's average. Until 0.112.1 Newton then
    did not converge (found by the cable project on 0.104.0); with the tangent start of 0.113.0 it does, to a loss
    that is right in a field and wrong at low field (below), and the sheet warns. With ``groups=filament_groups(...)`` the cells of the
    triangles that stand for one filament take the group's mean current and field.

    Two helical tapes of five filaments, joined, 16 elements per turn, field to 5 mu0 Kc and transport current to
    0.8 Ic in 20 steps: with five equal columns 1.7858e-5 J; with nine columns graded towards the edges and NO
    groups a warning and, in this field, 1.7826e-5 J (it is with transport current in a low field that such
    columns are 27 to 71 % high, on a straight tape; the "6.6 times" of 0.113.0 was the snapped diagonal below);
    with groups 1.7760e-5 J (-0.5 %), in about as many Newton iterations as the equal columns. For equal columns of one filament each the groups change nothing: every triangle is its
    own.

    0.114.2: a group's macro current is held uniform (``within``). Without that (``within = 0``, as until
    0.114.1) the columns inside a filament carry a current distribution of their own that nothing resists: here
    the deviation from the group's mean is 69 % of the largest current and the loss 1.7741e-5 J; on a straight
    tape in a field the loss is 7 % low (the next test). Until 0.114.1 this test had 8 elements per turn: there
    the filament direction snapped to the diagonal on 32 of the 288 thin triangles, which the sheet now warns
    of, and which made the held current 20 times too lossy."""
    from rebco_ai.conductors.tape_cables import helical_layers
    from rebco_ai.em3d.striated import cells_across, edge_columns, filament_groups

    nfil, wf, wg, kc, n = 5, 0.392e-3, 10e-6, 2e4, 25.0
    W = nfil * wf + (nfil - 1) * wg
    Bf = lambda t: np.array([5.0 * MU0 * kc * t / 100.0, 0.0, 0.0])
    cur = lambda t: np.array([0.8 * 2 * nfil * wf * kc * t / 100.0])

    def ramp(columns, grouped, steps=20, within=None):
        kw = dict(cf=nfil) if columns is None else dict(columns=columns)
        mesh, info = helical_layers(1.5e-3, 20e-3, [2], 1, W, 0.0, parallel="all", cg=1, ns=16, **kw)
        model = Model3D(mesh, PowerLaw(KcConst(kc), n=n), images=periodic_images(info["period"], 3, axis=2))
        cells, index = cells_across(info["across"], info["across_width"], W, wf, wg)
        groups = filament_groups(info["across"], info["across_width"], W, wf, wg, info["station"])
        ss = StriatedSheet(model, cells, info["direction"], kc, n=n, R_groove=2.6e-4, index=index, groups=groups if grouped else None)
        assert ss.within == 1e3
        if within is not None:
            ss.within = within
        x = np.zeros(ss.Nd)
        for k in range(steps):
            x = ss.step(x, Bf(k * 5.0), Bf((k + 1) * 5.0), 5.0, I_new=cur((k + 1) * 5.0), maxit=30)
        gy = np.sum(model.g(x) * ss.y, axis=1)
        ss.dev = np.abs(ss.Dev @ gy).max() / np.abs(gy).max() if ss.Avg is not None else 0.0
        return ss, groups, info

    eq, g_eq, _ = ramp(None, True)
    assert eq.Avg is None and len(np.unique(g_eq)) == len(g_eq)
    assert eq.Q == pytest.approx(1.7858e-5, rel=1e-3) and eq.stats["cell_fail"] == 0
    cols = edge_columns(W, wf + wg, 3)
    with pytest.warns(UserWarning, match="narrower than a filament"):
        bad, _, _ = ramp(cols, False)
    assert bad.Q == pytest.approx(eq.Q, rel=0.01)  # measured -0.2 %: in a field of 5 mu0 Kc this is not where it is off
    gr, g, info = ramp(cols, True)
    # per station: the three thin columns at each edge are one group, the three columns between are by themselves
    st0 = info["station"] == 0
    sizes = np.sort(np.bincount(np.unique(g[st0], return_inverse=True)[1]))
    assert sizes.tolist() == [1] * 6 + [6, 6]
    assert gr.Q == pytest.approx(1.7760e-5, rel=1e-3) and gr.Q == pytest.approx(eq.Q, rel=0.01) and gr.dev < 1e-3
    free = ramp(cols, True, within=0.0)[0]
    assert free.Q == pytest.approx(1.7741e-5, rel=1e-3) and free.dev > 0.5
    # a helix of 8 elements per turn with these columns: the nearest edge is a diagonal on some triangles
    from rebco_ai.em3d.striated import filament_direction

    coarse, ci = helical_layers(1.5e-3, 20e-3, [2], 1, W, 0.0, parallel="all", cg=1, ns=8, columns=cols)
    with pytest.warns(UserWarning, match="two edges lie about as near"):
        filament_direction(coarse, ci["direction"])
    assert gr.stats["cell_fail"] == 0 and gr.stats["newton"] < 1.3 * eq.stats["newton"]
    with pytest.raises(ValueError, match="groups"):
        StriatedSheet(gr.model, [FilamentCell(wf, wg)], info["direction"], kc, groups=g[:-1])


def test_a_group_of_columns_carries_one_filaments_current():
    """0.114.2, found by the cable project at low field (graded columns with groups 17 % low where equal columns
    were 7 % low). An endless straight tape of five filaments in a normal field ramped to 5 mu0 Kc, no transport
    current, against the resolved tape (8 elements per filament). Eleven columns graded towards the edges, with
    groups. Held to the group's uniform current (``within``, the default) the loss is 0.3 % low (asked 1.5 %);
    with ``within = 0``, as until 0.114.1, 7.2 % low (asked: more than 5 %): the columns inside a filament
    screened it as a perfect conductor would. Five equal columns: 0.9 % low. The value of ``within`` does not
    matter over four decades (20 to 2e5: the same to 1e-4)."""
    from rebco_ai.em3d.striated import cells_across, edge_columns, filament_groups

    nf, wf, g, L = 5, 0.39e-3, 0.01e-3, 0.6e-3
    W = nf * wf + (nf - 1) * g
    ye, img = np.linspace(0.0, L, 5), periodic_images(L, 10, axis=1)
    Bf = lambda t: np.array([0.0, 0.0, 5.0 * MU0 * KC * t])
    mesh, laws, _, _ = _tape(nf, wf, g, ye, True, 1e-4)
    ref = Model3D(mesh, laws, images=img).run(Bf, 1.0, record=[1.0], dt_max=0.02, scheme="euler")[-1]["Q"]
    c = edge_columns(W, wf + g, 5)
    macro = rect_mesh(c, ye, periodic=True)
    k = np.clip(np.searchsorted(c, macro.cent[:, 0]) - 1, 0, len(c) - 2)
    across, width = 0.5 * (c[k] + c[k + 1]), np.diff(c)[k]
    station = np.clip(np.searchsorted(ye, macro.cent[:, 1]) - 1, 0, len(ye) - 2)
    cells, index = cells_across(across, width, W, wf, g)
    groups = filament_groups(across, width, W, wf, g, station)
    q = {}
    for within in (1e3, 0.0, 20.0):
        ss = StriatedSheet(Model3D(macro, LAW, images=img), cells, (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=index, groups=groups)
        ss.within = within
        ss.run(Bf, 1.0, 0.02)
        q[within] = ss.Q
    print({k_: v / ref - 1 for k_, v in q.items()})
    assert abs(q[1e3] / ref - 1.0) < 0.015 and q[0.0] / ref - 1.0 < -0.05
    assert q[20.0] == pytest.approx(q[1e3], rel=1e-3)


def test_a_groups_current_may_change_along_the_tape():
    """0.116.1, found by the nightly reference run (the SCSC cable's coupling time constant with groups: 16.55 us
    and a coupling loss 34 % low since 0.114.2, against 13.99 us; the same filaments meshed as one column each
    14.25 us and 7 % low). The hold of 0.114.2 took one number per group. A group has both triangles of each of
    its columns, and those two take their current along the filaments from two different lines across the tape:
    the filament's current on one line was tied to that on the next, and so along the whole tape, which forbids
    the coupling current. The straight tapes of the 0.114.2 tests are uniform along and could not show it.

    Here, directly on the operator: a stream function that is linear ACROSS the tape with a slope that changes
    ALONG it is a filament current that changes along the tape and is uniform across; the hold must not see it
    (asked 1e-7 of the current: "uniform" is a least-squares fit with a regularisation of 1e-10, measured 6e-9; one number per group sees 12 % of it on this mesh). A stream function curved across the tape
    inside a group must be seen."""
    from rebco_ai.em3d.striated import cells_across, edge_columns, filament_groups

    nf, wf, g, L = 5, 0.39e-3, 0.01e-3, 0.6e-3
    W = nf * wf + (nf - 1) * g
    ye, img = np.linspace(0.0, L, 5), periodic_images(L, 10, axis=1)
    c = edge_columns(W, wf + g, 5)
    macro = rect_mesh(c, ye, periodic=True)
    k = np.clip(np.searchsorted(c, macro.cent[:, 0]) - 1, 0, len(c) - 2)
    across, width = 0.5 * (c[k] + c[k + 1]), np.diff(c)[k]
    station = np.clip(np.searchsorted(ye, macro.cent[:, 1]) - 1, 0, len(ye) - 2)
    cells, index = cells_across(across, width, W, wf, g)
    groups = filament_groups(across, width, W, wf, g, station)
    ss = StriatedSheet(Model3D(macro, LAW, images=img), cells, (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=index, groups=groups)
    x, y = macro.p[:, 0], macro.p[:, 1]
    gyn = sum(sp.diags(ss.y[:, i]) @ macro.Gc[i] for i in range(3))
    along = gyn @ (x * (1.0 + 0.3 * np.sin(2 * np.pi * y / L)))
    assert np.ptp(np.abs(along)) > 0.1 * np.abs(along).max()  # the current does change along the tape
    assert np.abs(ss.Dev @ along).max() < 1e-7 * np.abs(along).max()
    S = sp.csr_matrix((np.ones(macro.Ne), (groups, np.arange(macro.Ne))))
    old = along - S.T @ ((S @ (macro.area * along)) / (S @ macro.area))  # one number per group, as in 0.114.2
    print(np.abs(old).max() / np.abs(along).max())
    assert np.abs(old).max() > 0.05 * np.abs(along).max()
    curved = gyn @ (x * x)
    assert np.abs(ss.Dev @ curved).max() > 0.05 * np.abs(curved).max()


def test_helical_layers_report_across_as_helical_tapes_does():
    """Several layers in one cell, joined at the ends (the cable project's case D): ``across`` and
    ``across_width`` per triangle in the order of the mesh's triangles, which ``joined`` does not change."""
    from rebco_ai.conductors.tape_cables import helical_layers
    from rebco_ai.em3d.striated import cells_across

    W = 5 * 0.392e-3 + 4 * 10e-6
    mesh, info = helical_layers(1.5e-3, 20e-3, [3, 3], 1, W, 0.0, dr=5e-5, parallel="all", cf=4, cg=1, ns=16)
    assert info["across"].shape == (mesh.Ne,) == info["layer_of_tri"].shape and np.allclose(info["across_width"], W / 4)
    for layer in (0, 1):
        k = info["layer_of_tri"] == layer
        assert sorted(np.unique(np.round(info["across"][k] / (W / 4), 6))) == [-1.5, -0.5, 0.5, 1.5]
    cells, index = cells_across(info["across"], info["across_width"], W, 0.392e-3, 10e-6)
    assert len(cells) == 2 and np.bincount(index)[0] == mesh.Ne // 2  # the two outer columns of four are edge columns


def test_transport_current_runs_and_how_far_it_is_off():
    """Transport current through the model's terminal (0.79.0), on the endless tape of six filaments whose grooves
    let the current share inductively: ramp to 0.6 Ic in one unit of time, steps of 0.01. Against the resolved
    tape. The net currents of the filaments (the differences of the macro stream function at the grooves):
    measured 4.81 / 3.31 / 2.68 A against 5.05 / 3.14 / 2.61, within 5 % of the largest (asked 6 %).
    **The loss is 21 % HIGH** (asked: between 1.0 and 1.3 of the resolved, which states the weakness and does not
    excuse it). Neither the cell's resolution (16 or 32 elements) nor the resolved mesh (8 to 32 elements per
    filament) nor the edge cell's kernel (blend 0 to 1: 1.17 to 1.24) is the reason: with transport current
    neighbouring filaments carry very different currents, and a cell assumes its neighbours are like itself.
    At 0.9 Ic the loss is 8 % high at the end of the ramp and 25 % after half a unit of plateau."""
    nf, wf, g, L = 6, 0.3e-3, 0.02e-3, 0.6e-3
    ye, img = np.linspace(0.0, L, 5), periodic_images(L, 10, axis=1)
    cur = lambda t: np.array([0.6 * nf * wf * KC * min(t, 1.0)])
    Bf = lambda t: np.zeros(3)
    mesh, laws, macro, edge = _tape(nf, wf, g, ye, True, 1e-4)
    ref = Model3D(mesh, laws, images=img).run(Bf, 1.0, record=[1.0], dt_max=0.01, scheme="euler", currents=cur)[-1]
    mm = Model3D(macro, LAW, images=img)
    ss = StriatedSheet(mm, [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)], (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=edge)
    ss.run(Bf, 1.0, 0.01, currents=cur)
    Tr = ref["T"][: 9 * nf + 1]
    grooves = np.array([Tr[0]] + [0.5 * (Tr[9 * k - 1] + Tr[9 * k]) for k in range(1, nf)] + [Tr[9 * nf - 1]])
    Im, Ir = -np.diff((mm.Q @ ss.x)[: nf + 1]), -np.diff(grooves)  # T falls across the tape for a positive current (0.119.0, D58)
    assert Im.sum() == pytest.approx(cur(1.0)[0], rel=1e-9) and Ir.sum() == pytest.approx(cur(1.0)[0], rel=1e-9)
    assert np.abs(Im - Ir).max() < 0.06 * Ir.max()
    assert 1.0 < ss.Q / ref["Q"] < 1.3


def test_a_model_with_sources_is_refused():
    """The sheet's flux term and its Kc take the uniform B(t) of ``run`` and nothing else: a model with coils as
    ``sources=`` would run with no applied field, silently. Refused (0.79.0)."""
    from rebco_ai.kernels.segments import circular_loop

    macro = rect_mesh(np.linspace(-1e-3, 1e-3, 5), np.linspace(0.0, 4e-3, 9))
    coil = circular_loop(0.02, center=(0.0, 0.0, 3e-3), n=24, name="primary")
    with pytest.raises(NotImplementedError, match="sources"):
        StriatedSheet(Model3D(macro, LAW, sources=[coil]), FilamentCell(0.3e-3, 0.02e-3), (0.0, 1.0, 0.0), KC)


def test_filament_direction_follows_the_mesh_lines_on_a_helix():
    """The defect of 0.70.0 to 0.85.0 on helical tapes. A stream function that depends only on the coordinate
    across the tape is a current along the filaments and nothing else. With the filaments' direction taken as the
    helix's analytic tangent at each triangle's centroid, 0.5 % of that current on average and 1.0 % at most
    counted as crossing the filaments (asserted: more than 0.5 % somewhere, with 24 elements per turn), and paid
    the grooves' resistance, which with a transport current is a large loss; with the direction of
    the mesh line (``filament_direction``, the default of ``StriatedSheet`` now) none does (1e-12). On a straight
    tape the two are the same direction."""
    from rebco_ai.conductors.tape_cables import helical_tapes
    from rebco_ai.em3d.striated import filament_direction

    W = 2e-3
    mesh, info = helical_tapes(R=1.5e-3, pitch=20e-3, ntape=3, nfil=1, wf=W, wg=0.0, cf=5, ns=24)
    # T at the nodes = the across coordinate of the node's mesh line: per triangle, K is along that line
    g = np.zeros((mesh.Ne, 3))
    P = mesh.p[mesh.t]
    u_tri, h = info["across"], info["across_width"]
    for e in range(mesh.Ne):  # the gradient of the function that is u on the triangle's nodes
        E = P[e]
        d = [np.linalg.norm(np.cross(E[(k + 1) % 3] - E[k], E[(k + 2) % 3] - E[k])) for k in range(3)]
        ed = [(k, (k + 1) % 3) for k in range(3)]
        along = min(ed, key=lambda q: abs(abs(np.dot((E[q[1]] - E[q[0]]) / np.linalg.norm(E[q[1]] - E[q[0]]), info["direction"][e])) - 1.0))
        t = (E[along[1]] - E[along[0]]) / np.linalg.norm(E[along[1]] - E[along[0]])
        g[e] = np.cross(mesh.n[e], t)  # across the mesh line, in the triangle's plane
        assert d[0] > 0 and h[e] > 0 and abs(u_tri[e]) < W
    K = np.cross(g, mesh.n)  # the model's convention, K = g x n: along the mesh line
    snapped, analytic = filament_direction(mesh, info["direction"]), filament_direction(mesh, info["direction"], max_angle=-1.0)
    cross = lambda s: np.linalg.norm(np.cross(K, s), axis=1) / np.linalg.norm(K, axis=1)
    assert cross(snapped).max() < 1e-12
    assert cross(analytic).max() > 0.005
    assert np.all(np.sum(snapped * analytic, axis=1) > 0.9999)  # the same sense, half a degree apart
    flat = rect_mesh(np.linspace(-1e-3, 1e-3, 5), np.linspace(0.0, 4e-3, 9))
    assert np.allclose(filament_direction(flat, (0.0, 1.0, 0.0)), np.array([0.0, 1.0, 0.0]), atol=1e-14)


def test_the_loss_on_a_plateau_needs_steps_that_grow_slowly():
    """``StriatedSheet.relax``: the endless tape of six filaments after a field ramp to 2 mu0 Kc in 20 steps,
    held for 254 s from steps of 1 s, bdf2. With the power law the power at a step's end is n + 1 times as
    sensitive as the state, so steps that double every second step book the loss wrongly: against 16 equal steps
    per doubling the plateau's loss is 5.7 % low with 2 per doubling (asked: more than 3 % off) and 0.2 % with 8
    (asked 0.6 %), while the moment's drift moves by +1.8 % and +0.07 % (asked 5 % and 0.5 %). Until 0.122.8,
    with an Euler step at every doubling, the loss was 11.9 % HIGH at 2 and 0.6 % at 8."""
    nf, wf, g, L = 6, 0.3e-3, 0.02e-3, 0.6e-3
    ye, img = np.linspace(0.0, L, 5), periodic_images(L, 10, axis=1)
    macro, edge = _tape(nf, wf, g, ye, True, 1e-4)[2:]
    mm = Model3D(macro, LAW, images=img)
    Bf = lambda t: np.array([0.0, 0.0, 2.0 * MU0 * KC * min(t / 100.0, 1.0)])

    def plateau(m):
        ss = StriatedSheet(mm, [FilamentCell(wf, g), FilamentCell(wf, g, mix=0.5)], (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, index=edge, scheme="bdf2")
        ss.run(Bf, 100.0, 5.0)
        Q0, m0 = ss.Q, ss.moment(periodic_axis=1)[2]
        ss.relax(Bf, 354.0, 1.0, per_doubling=m)
        assert ss.t == pytest.approx(354.0) and ss.stats["cell_fail"] == 0
        return ss.Q - Q0, ss.moment(periodic_axis=1)[2] - m0

    ref, two, eight = plateau(16), plateau(2), plateau(8)
    assert abs(two[0] / ref[0] - 1.0) > 0.03
    assert eight[0] == pytest.approx(ref[0], rel=6e-3)
    assert two[1] == pytest.approx(ref[1], rel=5e-2) and eight[1] == pytest.approx(ref[1], rel=5e-3)
    with pytest.raises(ValueError, match="per_doubling"):
        StriatedSheet(mm, FilamentCell(wf, g), (0.0, 1.0, 0.0), KC).relax(Bf, 1.0, 0.1, per_doubling=0)



def test_transport_current_up_to_saturation_starts_from_the_tangent_prediction():
    """A step with new terminal currents starts from the old state plus its tangent answer to their change
    (0.113.0). Until 0.112.1 the new currents were set alone, which puts the whole change on the terminals' own
    paths (here 1.5 times the filaments' critical current), and Newton with a power law comes down from an
    overshoot by 1/e per iteration while the combined residual test refuses its steps: on this case (two helical
    layers of two tapes with five filaments, all joined, n = 30, the field to 5 mu0 Kc and the current to 1.2 Ic in
    20 steps) 16, 17, 21, 31 and 55 iterations in the first five steps and none that converged in the sixth, at
    0.36 Ic. This is the stall the cable project met on a cable of 132 tapes (0.95.0 to 0.112.1). Now 2 to 5
    iterations a step and one linear solve for the prediction, through saturation; the loss of the first five
    steps is the old one (4.2112e-6 J)."""
    from rebco_ai.conductors.tape_cables import helical_layers
    from rebco_ai.em3d.striated import cells_across

    nfil, wf, wg, kc, n = 5, 0.392e-3, 10e-6, 2e4, 30.0
    W = nfil * wf + (nfil - 1) * wg
    Bf = lambda t: np.array([5.0 * MU0 * kc * t / 100.0, 0.0, 0.0])
    cur = lambda t: np.array([1.2 * 4 * nfil * wf * kc * t / 100.0])
    mesh, info = helical_layers(1.5e-3, 20e-3, [2, 2], 1, W, 0.0, dr=5e-5, alternate=True, parallel="all", cf=nfil, cg=1, ns=8)
    model = Model3D(mesh, PowerLaw(KcConst(kc), n=n), images=periodic_images(info["period"], 3, axis=2))
    cells, index = cells_across(info["across"], info["across_width"], W, wf, wg)
    ss = StriatedSheet(model, cells, info["direction"], kc, n=n, R_groove=2.6e-4, index=index, scheme="bdf2")
    ss.trace = []
    x, Q5 = np.zeros(ss.Nd), None
    for k in range(20):
        before = ss.stats["newton"]
        x = ss.step(x, Bf(k * 5.0), Bf((k + 1) * 5.0), 5.0, I_new=cur((k + 1) * 5.0), maxit=12)
        assert ss.stats["newton"] - before <= 6
        if k == 4:
            Q5 = ss.Q
    # 4.2112e-6 up to 0.117.2, when the left-handed layer carried its current the other way (KNOWN_ISSUES 0.118.0)
    assert Q5 == pytest.approx(4.2169e-6, rel=1e-4)
    assert ss.stats["newton"] <= 60 and ss.stats["predictor"] == 20 and ss.stats["cell_fail"] == 0  # measured: 51
    assert len(ss.trace) == ss.stats["newton"] and all(lam == 1.0 for *_, lam, _ in ss.trace)  # no step halved
    assert model.strand_currents(x).sum() == pytest.approx(cur(100.0)[0], rel=1e-9)
