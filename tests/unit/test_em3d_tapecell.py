"""The filaments of one cross-section of a striated tape solved together (``em3d.tapecell``): the kernel alone
against the 2D solver, and joined to the striated sheet (``StriatedSheet(rows=...)``, 0.117.0) against the
resolved tape."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em3d import MU0
from rebco_ai.em3d.tapecell import RowStates, TapeCell
from rebco_ai.materials.critical_current import KcConst

KC, NEXP = 2e4, 25.0
LAW = PowerLaw(KcConst(KC), n=NEXP)


@pytest.mark.parametrize("b", [0.0, 0.3])
def test_row_of_unlike_filaments_against_the_2d_solver(b):
    """Three filaments of 0.39 mm with grooves of 10 um carrying UNLIKE transport currents (0.8, 0.5 and 0.45 Ic,
    which is how the filaments of a tape share a transport current), ramped up in one unit of time and down to a
    tenth in the next, without a field and with a normal field of 0.3 mu0 Kc ramped with them. This is the case the
    single-filament cell cannot hold: it takes a filament's neighbours to be in its own state.

    Reference: three sheets of the 2D solver, each its own circuit, 16 elements, implicit Euler at 0.005. The two
    share the power law and nothing else (the row has its own kernel, grading and Newton). Loss per length at the
    end of each ramp, measured: -0.11 % and +0.31 % without field, +0.12 % and +0.11 % with; asked 1 %, which is
    the agreement of the single cell with the same solver. Every row's Newton converges."""
    wf, g, nf, dt = 0.39e-3, 0.01e-3, 3, 0.005
    frac = np.array([0.8, 0.5, 0.45])
    tri = lambda t: min(t, 1.0) if t <= 1.0 else 1.0 - 0.9 * (t - 1.0)
    cell = TapeCell(wf, g, nf)
    sheets = [Sheet((c - wf / 2, 0.0), (c + wf / 2, 0.0), LAW, group=i, ne=16, grade=0.6) for i, c in enumerate(cell.centre)]
    m2 = Model2D(sheets, [dict(circuit=i, weight=1.0) for i in range(nf)])
    m2.Bext = lambda t: (0.0, b * MU0 * KC * tri(t))
    rec = m2.run(lambda t: frac * wf * KC * tri(t), 2.0, record=[1.0, 2.0], dt_max=dt, dt_plateau=(dt, 1.0), scheme="euler")
    rs = RowStates(cell, 1)
    Q, q = 0.0, []
    for i in range(400):
        t = (i + 1) * dt
        out, _ = rs.step(frac * wf * KC * tri(t) / cell.a, 0.0, b * MU0 * KC * (tri(t) - tri(t - dt)), dt, KC, 1e-4, NEXP, commit=True)
        assert (out[0, :, 4] > 0).all()
        Q += out[0, :, 2].sum() * cell.a * dt
        if i in (199, 399):
            q.append(Q)
    print([q[i] / rec[i]["Q"] - 1 for i in range(2)])
    assert q[0] == pytest.approx(rec[0]["Q"], rel=0.01) and q[1] == pytest.approx(rec[1]["Q"], rel=0.01)
    # the filaments carry what was asked: the profile's integral over a filament is the period's current
    I = (rs.profile(0) * cell.h[None, :]).sum(axis=1)
    assert I == pytest.approx(frac * wf * KC * 0.1, rel=1e-12)


def test_one_filament_is_the_isolated_strip():
    """A row of one filament in a normal AC field of amplitude mu0 Kc, no current, 1.25 cycles: the loss of one
    sheet of the 2D solver (measured 4e-5 apart, as the single cell without neighbours; asked 1 %)."""
    wf, B0 = 0.94e-3, MU0 * KC
    m2 = Model2D([Sheet((-wf / 2, 0.0), (wf / 2, 0.0), LAW, group=0, ne=16, grade=0.6)], [dict(circuit=0, weight=1.0)])
    m2.Bext = lambda t: (0.0, B0 * np.sin(2 * np.pi * t))
    ref = m2.run(lambda t: np.zeros(1), 1.25, record=[1.25], dt_max=0.005, dt_plateau=(0.005, 1.0), scheme="euler")[-1]["Q"]
    cell = TapeCell(wf, 0.08e-3, 1)
    rs, Q, dt = RowStates(cell, 1), 0.0, 0.005
    Bf = lambda t: B0 * np.sin(2 * np.pi * t)
    for i in range(250):
        out, _ = rs.step(0.0, 0.0, Bf((i + 1) * dt) - Bf(i * dt), dt, KC, 1e-4, NEXP, commit=True)
        Q += out[0, 0, 2] * cell.a * dt
    print(Q / ref - 1)
    assert Q == pytest.approx(ref, rel=0.01)


def test_row_sensitivities_against_finite_differences():
    """What the macro Newton takes from a row: the answer of every filament's E0, moment and resistance to a
    crossing current to every filament's three inputs. Three filaments with unlike currents, crossing currents
    and field changes, after twenty steps; central differences of 1e-4 Kc and 1e-6 mu0 Kc. Asked 1e-5 of the
    block's largest entry (measured 3e-7, which is the differences' own rounding)."""
    cell = TapeCell(0.39e-3, 0.01e-3, 3, n=10)
    rs, dt = RowStates(cell, 1), 0.01
    Km, Ky, dB = np.array([[0.5, 0.3, 0.7]]) * KC, np.array([[0.02, -0.01, 0.03]]) * KC, np.array([[0.2, 0.1, -0.1]]) * MU0 * KC
    for i in range(20):
        rs.step(Km * (i + 1) / 20, Ky, dB / 20, dt, KC, 1e-4, NEXP, commit=True)
    base = [Km * 1.02, Ky, dB / 20]
    out, sens = rs.step(*base, dt, KC, 1e-4, NEXP)
    assert np.all(out[..., 4] > 0)
    for i, (arg, eps) in enumerate(((0, 1e-4 * KC), (2, 1e-6 * MU0 * KC), (1, 1e-4 * KC))):  # Km, the field, Ky
        for g in range(3):
            up, dn = [v.copy() for v in base], [v.copy() for v in base]
            up[arg][0, g] += eps
            dn[arg][0, g] -= eps
            fd = (rs.step(*up, dt, KC, 1e-4, NEXP)[0] - rs.step(*dn, dt, KC, 1e-4, NEXP)[0])[0] / (2 * eps)
            for o, col in enumerate((0, 1, 3)):
                assert np.abs(fd[:, col] - sens[0, o, i, :, g]).max() < 1e-5 * np.abs(sens[0, o, i]).max()


def _five_filaments(periodic=True, L=0.6e-3, stations=4, parts=1):
    """The macro mesh of a tape of five filaments, ``parts`` equal columns per filament, and its rows."""
    from rebco_ai.em3d import rect_mesh

    nf, wf, g = 5, 0.39e-3, 0.01e-3
    W = nf * (wf + g) - g
    xm = np.concatenate([[-W / 2], -W / 2 - g / 2 + np.arange(1, nf) * (wf + g), [W / 2]])
    ye = np.linspace(0.0, L, stations + 1)
    xc = np.unique(np.concatenate([np.linspace(xm[i], xm[i + 1], parts + 1) for i in range(nf)]))
    macro = rect_mesh(xc, ye, periodic=periodic)
    k = np.clip(np.searchsorted(xc, macro.cent[:, 0]) - 1, 0, len(xc) - 2)
    rows = dict(across=0.5 * (xc[k] + xc[k + 1]), width=np.diff(xc)[k], station=np.clip(np.searchsorted(ye, macro.cent[:, 1]) - 1, 0, stations - 1))
    return nf, wf, g, xm, ye, macro, rows


@pytest.mark.parametrize("parts", [1, 3])
def test_sheet_with_rows_holds_transport_current_at_low_field(parts):
    """The case the single cell cannot hold (KNOWN_ISSUES 0.114.2, 0.116.1): an endless straight tape of five
    filaments, transport current to 0.6 Ic and back to a tenth of it, no field. Reference: the resolved tape with
    16 elements per filament, periodic images. With one cell per triangle the loss of the two ramps is 19.6 % and
    3.4 % high. With ``rows=`` the filaments of a station are solved together and the macro model gives up the 2D
    field and potential of the station's own cross-section: measured -0.15 % and -0.70 %; asked 1.5 %. On this
    tape nothing of the macro model is left but the current sharing, so this tests the split: a share taken out
    twice, or not at all, is an error of the order of the loss.

    parts = 3: three macro columns per filament (held to one current by ``within``). Measured -0.08 % and
    -0.59 %. The share is taken out per macro COLUMN: taken out per filament it was 5.5 % and 6.8 % low here,
    because the nodal moments put the magnetisation currents into the columns beside the grooves."""
    from rebco_ai.conductors.sheet import Ohmic
    from rebco_ai.em3d import Model3D, rect_mesh
    from rebco_ai.em3d.striated import StriatedSheet
    from rebco_ai.linalg.hmat_point import periodic_images

    nf, wf, g, xm, ye, macro, rows = _five_filaments(parts=parts)
    img = periodic_images(ye[-1], 10, axis=1)
    tri = lambda t: min(t, 1.0) if t <= 1.0 else 1.0 - 0.9 * (t - 1.0)
    cur = lambda t: np.array([0.6 * nf * wf * KC * tri(t)])
    B0 = lambda t: np.zeros(3)
    sf = 0.5 * (1 + np.sin(0.5 * np.pi * np.linspace(-1, 1, 17)))
    xe, reg = [xm[0]], []
    for k in range(nf):
        xe += list(xm[0] + k * (wf + g) + wf * sf[1:])
        reg += [1] * 16
        if k < nf - 1:
            xe.append(xm[0] + (k + 1) * (wf + g))
            reg.append(0)
    fine = Model3D(rect_mesh(np.array(xe), ye, region=reg, periodic=True), {1: LAW, 0: Ohmic(1e-4)}, images=img)
    ref = [r["Q"] for r in fine.run(B0, 2.0, record=[1.0, 2.0], dt_max=0.01, scheme="euler", currents=cur)]
    ss = StriatedSheet(Model3D(macro, LAW, images=img), TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, rows=rows)
    ss.run(B0, 1.0, 0.01, currents=cur)
    q1 = ss.Q
    ss.run(B0, 2.0, 0.01, currents=cur)
    print(q1 / ref[0] - 1, (ss.Q - q1) / (ref[1] - ref[0]) - 1, ss.stats["newton"])
    assert ss.stats["cell_fail"] == 0
    assert q1 == pytest.approx(ref[0], rel=0.015) and ss.Q - q1 == pytest.approx(ref[1] - ref[0], rel=0.015)


def test_sheet_with_rows_compressed_gives_the_dense_result():
    """A finite tape of five filaments in a normal AC field of amplitude mu0 Kc to t = 0.5, eight stations: here
    the macro model keeps its ends and its coupling currents, and the Jacobian has the rows' blocks. Dense
    against ``Model3D(compress=...)``, where the blocks are products inside flexible GMRES and the 2D potential
    the macro model gives up is taken out of the preconditioner too: loss and moment asked 1e-5 (measured 6e-7
    and 2e-7), no GMRES failure, at most 6 iterations per Newton system (measured 3.0)."""
    from rebco_ai.em3d import Model3D
    from rebco_ai.em3d.striated import StriatedSheet

    nf, wf, g, _, _, macro, rows = _five_filaments(periodic=False, L=3e-3, stations=8)
    Bf = lambda t: np.array([0.0, 0.0, MU0 * KC * np.sin(2 * np.pi * t)])
    out = []
    for comp in (None, dict(tol=1e-8)):
        ss = StriatedSheet(Model3D(macro, LAW, compress=comp), TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, rows=rows)
        ss.run(Bf, 0.5, 0.01)
        out.append(ss)
    dense, comp = out
    print(comp.Q / dense.Q - 1, comp.moment()[2] / dense.moment()[2] - 1, comp.stats["gmres"] / comp.stats["newton"])
    assert dense.dense and not comp.dense
    assert comp.Q == pytest.approx(dense.Q, rel=1e-5) and comp.moment()[2] == pytest.approx(dense.moment()[2], rel=1e-5)
    assert comp.stats["gmres_failures"] == 0 and comp.stats["gmres"] <= 6 * comp.stats["newton"]


def test_gmres_goes_on_from_where_it_stopped():
    """The Krylov step of the striated sheet when GMRES runs out of iterations (0.119.1, the cable project's
    request 14: rows= on a cable of 21 layers at the start of a plateau). It goes on for the residual that is left
    and adds the two corrections; until 0.119.1 it factorised again and started from zero, so the iterations done
    were lost, and a run in which the preconditioner needs more than m iterations failed on every system. The
    case: the finite tape of five filaments above with m = 3, where a system needs 3 iterations on average and up to 6. Asked:
    restarts happen, no failure, and loss and moment are those of m = 200 to 1e-5 (measured 3e-9 and 1e-10; the
    tolerance of the linear solves is 1e-7 at best). The factorisations: no more than with m = 200 plus one per
    restart of a factorisation that was not new."""
    from rebco_ai.em3d import Model3D
    from rebco_ai.em3d.striated import StriatedSheet

    nf, wf, g, _, _, macro, rows = _five_filaments(periodic=False, L=3e-3, stations=8)
    Bf = lambda t: np.array([0.0, 0.0, MU0 * KC * np.sin(2 * np.pi * t)])
    out = []
    for m in (200, 3):
        ss = StriatedSheet(Model3D(macro, LAW, compress=dict(tol=1e-8)), TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, rows=rows)
        ss.krylov["m"] = m
        ss.run(Bf, 0.25, 0.01)
        out.append(ss)
    full, short = out
    print(short.Q / full.Q - 1, short.moment()[2] / full.moment()[2] - 1, full.stats, short.stats)
    assert full.stats.get("gmres_restarts", 0) == 0 and short.stats["gmres_restarts"] > 0
    assert short.stats["gmres_failures"] == 0
    assert short.Q == pytest.approx(full.Q, rel=1e-5) and short.moment()[2] == pytest.approx(full.moment()[2], rel=1e-5)
    assert short.stats["factorisations"] <= full.stats["factorisations"] + short.stats["gmres_restarts"]


def test_rows_preconditioner_that_is_not_positive_definite():
    """With rows= the preconditioner's matrix (near inductance minus the rows' 2D potential plus the rows' tangent)
    was not positive definite on a cable of 21 layers where the rows are inductive, and was then a poor
    preconditioner (0.119.1, the cable project's request 14). The sheet now tries the Cholesky factorisation with
    less and less of the potential taken out and keeps the first that goes through; with none that does, the LU of
    the matrix without the potential. No small case shows the cable's matrix, so this tests the search and its
    end, not the gain: the finite tape of five filaments with the near inductance replaced by -30 times itself,
    which no share repairs. Asked: with the true near inductance the whole potential is taken out and the
    factorisation is a Cholesky one; with the false one the search ends at share 0 with an LU, GMRES still
    solves every system (measured 305 iterations against 109), and loss and moment are those of the true run to
    1e-5 (measured 3e-9 and 2e-10: a preconditioner changes the iteration counts, not the solution)."""
    from rebco_ai.em3d import Model3D
    from rebco_ai.em3d.striated import StriatedSheet

    nf, wf, g, _, _, macro, rows = _five_filaments(periodic=False, L=3e-3, stations=8)
    Bf = lambda t: np.array([0.0, 0.0, MU0 * KC * np.sin(2 * np.pi * t)])
    out = []
    for scale in (1.0, -30.0):
        model = Model3D(macro, LAW, compress=dict(tol=1e-8))
        model.Mn = (scale * model.Mn).tocsr()
        ss = StriatedSheet(model, TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, rows=rows)
        ss.run(Bf, 0.25, 0.01)
        out.append(ss)
    true, false = out
    print(false.Q / true.Q - 1, false.moment()[2] / true.moment()[2] - 1, true.stats["gmres"], false.stats["gmres"])
    assert true.stats["pc_potential_share"] == 1.0 and true._kept.P.kind == "cholesky"
    assert false.stats["pc_potential_share"] == 0.0 and false._kept.P.kind == "lu"
    assert false.stats["gmres_failures"] == 0 and false.stats["gmres"] > true.stats["gmres"]
    assert false.Q == pytest.approx(true.Q, rel=1e-5) and false.moment()[2] == pytest.approx(true.moment()[2], rel=1e-5)


def _stacked_tapes(layers, stations=8, L=3e-3, gap=1e-4):
    """``layers`` endless flat tapes of five filaments, one above the other ``gap`` apart, one column per filament:
    the macro mesh, its rows and the images of the period."""
    from rebco_ai.em3d import rect_mesh
    from rebco_ai.em3d.mesh import join_meshes
    from rebco_ai.linalg.hmat_point import periodic_images

    nf, wf, g = 5, 0.39e-3, 0.01e-3
    W = nf * (wf + g) - g
    xc = np.concatenate([[-W / 2], -W / 2 - g / 2 + np.arange(1, nf) * (wf + g), [W / 2]])
    ye = np.linspace(0.0, L, stations + 1)
    meshes, across, width, station = [], [], [], []
    for k in range(layers):
        m = rect_mesh(xc, ye, periodic=True, transform=lambda p, k=k: p + np.array([0.0, 0.0, gap * k]))
        c = np.clip(np.searchsorted(xc, m.cent[:, 0]) - 1, 0, nf - 1)
        meshes.append(m)
        across.append(0.5 * (xc[c] + xc[c + 1]))
        width.append(np.diff(xc)[c])
        station.append(k * stations + np.clip(np.searchsorted(ye, m.cent[:, 1]) - 1, 0, stations - 1))
    macro = meshes[0] if layers == 1 else join_meshes(meshes)
    rows = dict(across=np.concatenate(across), width=np.concatenate(width), station=np.concatenate(station))
    return nf, wf, g, macro, rows, periodic_images(L, 10, axis=1)


def _ramp_and_plateau(ss, plateau, amp=1.0, spy=None):
    """Four steps of 0.25 s to a normal field of amp mu0 Kc, then the steps ``plateau``. spy(dt, sens, rho_y, Ky) is
    called with every Newton system of the plateau."""
    Bf = lambda t: np.array([0.0, 0.0, amp * MU0 * KC * min(t, 1.0)])
    keep = ss._krylov_step

    def watched(dt, r1, r2, s1, s2, sens, rho_y, Ky, eta=None):
        if spy is not None and ss.t >= 1.0 - 1e-9:
            spy(dt, sens, rho_y, Ky)
        return keep(dt, r1, r2, s1, s2, sens, rho_y, Ky, eta=eta)

    ss._krylov_step = watched
    x = np.zeros(ss.Nd)
    for k, h in enumerate([0.25] * 4 + list(plateau)):
        if k == 4:
            ss._hist = None  # the plateau begins at a corner: an Euler step, as ``relax`` takes it
        x = ss.step(x, Bf(ss.t), Bf(ss.t + h), h)
    ss.x = x
    return x


@pytest.mark.parametrize("layers", [1, 4])
def test_why_the_rows_preconditioner_loses_definiteness(layers):
    """The cause of 0.119.1's "not known", on the smallest case that shows it: four endless tapes of five filaments
    stacked 0.1 mm apart, a field ramped to mu0 Kc and held. The preconditioner's matrix is the Jacobian's block on
    the macro unknowns WITHOUT one term: near inductance / dt, less the rows' 2D potential U / dt, plus the rows'
    tangent T (plus the crossing resistance). Where the rows are inductive, T - U / dt is NEGATIVE: with the row's
    own currents its filaments' moments screen, and the row's exact 2D inductance is below that of the uniform
    strips the macro model gave up (per metre and in units of mu0 / 2 pi, -0.16 to -1.16 for these five
    filaments). In the Jacobian the same moments carry their 3D flux, (M - U) P dMc/dKm / dt, which the
    preconditioner leaves out (it is dense): the gain is kept and what answers it is not. So the matrix goes
    below zero on the modes on which the inductance is smaller than the gain: currents that alternate between
    neighbouring tapes. It is neither the truncation of the near field (the whole inductance in its place gives
    the same sign) nor the symmetric part.

    Asked at the first system of the plateau's second step (a BDF2 step), with the whole inductance M for the near one, on the lowest mode v of the block
    B = M / dt + T - U / dt + R: four tapes, v.B.v < -0.1 of v.M.v / dt (measured -0.26) with T - U below -0.6 of it
    (-1.25), while the Jacobian's own block is above +0.3 of it (+0.74) and the Schur complement on the macro
    unknowns above +0.5 (+1.08), all its eigenvalues with a positive real part; the search of 0.119.1 then ends at
    a share of 0.8. One tape (a field of 0.3 mu0 Kc,
    so that the rows stay inductive): nothing of the macro model is left between the stations but the current
    sharing, the block is positive and the Jacobian's own block is the same to 1e-3 on its lowest mode
    (measured 1.4e-4): no margin is lost inside a tape. Factors of two on numbers that are properties of the
    matrices, not of a tolerance."""
    import scipy.sparse as sp

    from rebco_ai.em3d import Model3D
    from rebco_ai.em3d.striated import StriatedSheet

    nf, wf, g, macro, rows, img = _stacked_tapes(layers)
    model = Model3D(macro, LAW, compress=dict(tol=1e-8), images=img)
    ss = StriatedSheet(model, TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, rows=rows, scheme="bdf2")
    seen = []
    _ramp_and_plateau(ss, [0.25, 0.25], amp=1.0 if layers > 1 else 0.3, spy=lambda *a: seen.append(a) if abs(a[0] - 0.25 / 1.5) < 1e-9 and not seen else None)
    dt, sens, rho_y, Ky = seen[0]
    N, Ne, A = ss.N, ss.Ne, ss._area
    Gy, Gs = ss.Gy[:, :N], ss.Gs[:, :N]
    sym = lambda Z: 0.5 * (Z + Z.T)
    J, pad = np.zeros((N + Ne, N + Ne)), np.zeros(ss.Nd)
    for j in range(N + Ne):
        e = np.zeros(N + Ne)
        e[j] = 1.0
        pad[:N] = e[:N]
        J[:N, j], J[N:, j] = ss._lin(pad, e[N:], dt, sens, rho_y, Ky)
    J11 = J[:N, :N]
    schur = J11 - J[:N, N:] @ np.linalg.solve(J[N:, N:], J[N:, :N])
    M = sym(np.array([model.Mv(e)[:N] for e in np.eye(ss.Nd)[:N]]).T) / dt
    TU = sym((Gy.T @ sp.diags(A) @ sens.matrix(0, 0) @ Gy).toarray()) - sym(ss._Uw[:, :N].toarray()) / dt
    R = sym((Gs.T @ sp.diags(A * rho_y) @ Gs + Gs.T @ sp.diags(A * Ky) @ sens.matrix(2, 2) @ Gs).toarray())
    B = M + TU + R
    w, V = np.linalg.eigh(B)
    v = V[:, 0]
    q = lambda Z: float(v @ Z @ v)
    print(layers, w[0], q(M), q(TU), q(J11), q(schur), ss.stats.get("pc_potential_share"))
    if layers == 1:
        assert w[0] > 0.0 and q(TU) < 0.0
        assert q(J11) == pytest.approx(w[0], rel=1e-3)
        assert ss.stats["pc_potential_share"] == 1.0
    else:
        assert w[0] < -0.1 * q(M) and q(TU) < -0.6 * q(M)
        assert q(J11) > 0.3 * q(M) and q(schur) > 0.5 * q(M)
        assert np.linalg.eigvals(schur).real.min() > 0.0
        assert ss.stats["pc_potential_share"] == 0.8


def test_rows_preconditioner_clipped_station_by_station():
    """``StriatedSheet.pc_potential`` (experimental; the default "search" is unchanged): "clip" factorises the
    matrix as it is where it is positive definite, and where it is not takes, station by station, the rows'
    tangent less their potential without its negative eigenvalues: what is left is positive definite if the near
    inductance is. A number is a fixed share of the potential taken out. On eight stacked tapes (256 unknowns),
    a ramp and a plateau of eight steps. Asked: the search ends at 0.8, the clipped matrix goes through Cholesky
    with eigenvalues clipped; loss and moment are those of the search to 1e-6 (measured 3e-9 and 5e-9: a
    preconditioner changes the counts, not the solution); no GMRES failure; and the clipped one needs no more
    iterations than the search (measured 621 against 678; asked: not above 1.05 times), while the matrix as it
    is, by LU (share 1), needs more than either (883)."""
    from rebco_ai.em3d import Model3D
    from rebco_ai.em3d.striated import StriatedSheet

    out = {}
    for mode in ("search", "clip", 1.0):
        nf, wf, g, macro, rows, img = _stacked_tapes(8)
        ss = StriatedSheet(Model3D(macro, LAW, compress=dict(tol=1e-8), images=img), TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, rows=rows, scheme="bdf2")
        ss.pc_potential = mode
        _ramp_and_plateau(ss, [0.25, 0.25, 0.5, 0.5, 1, 1, 2, 2])
        out[mode] = ss
    s, c, one = out["search"], out["clip"], out[1.0]
    print(c.Q / s.Q - 1, c.moment()[2] / s.moment()[2] - 1, s.stats["gmres"], c.stats["gmres"], one.stats["gmres"], c.stats["pc_clipped"])
    assert s.stats["pc_potential_share"] == 0.8
    assert c.stats["pc_clipped"] > 0 and c._kept.P.kind == "cholesky"
    assert c.stats["gmres_failures"] == 0 and one.stats["gmres_failures"] == 0
    assert c.Q == pytest.approx(s.Q, rel=1e-6) and c.moment()[2] == pytest.approx(s.moment()[2], rel=1e-6)
    assert one.Q == pytest.approx(s.Q, rel=1e-6)
    assert c.stats["gmres"] <= 1.05 * s.stats["gmres"] < one.stats["gmres"]


def test_rows_refuse_what_they_do_not_hold():
    """Columns that cross from one filament into the next (``edge_columns``' interior columns), groups= beside
    rows=, a TapeCell without rows=: refused with a sentence, not computed wrongly."""
    from rebco_ai.em3d import Model3D, rect_mesh
    from rebco_ai.em3d.striated import FilamentCell, StriatedSheet, edge_columns

    nf, wf, g, _, ye, macro, rows = _five_filaments()
    model = Model3D(macro, LAW)
    with pytest.raises(ValueError, match="rows="):
        StriatedSheet(model, TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC)
    with pytest.raises(ValueError, match="rows="):
        StriatedSheet(model, FilamentCell(wf, g), (0.0, 1.0, 0.0), KC, rows=rows)
    with pytest.raises(NotImplementedError, match="groups"):
        StriatedSheet(model, TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC, rows=rows, groups=np.arange(macro.Ne))
    c = edge_columns(nf * (wf + g) - g, wf + g, 5)
    m2 = rect_mesh(c, ye, periodic=True)
    k = np.clip(np.searchsorted(c, m2.cent[:, 0]) - 1, 0, len(c) - 2)
    bad = dict(across=0.5 * (c[k] + c[k + 1]), width=np.diff(c)[k], station=np.clip(np.searchsorted(ye, m2.cent[:, 1]) - 1, 0, len(ye) - 2))
    with pytest.raises(NotImplementedError, match="inside one filament"):
        StriatedSheet(Model3D(m2, LAW), TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC, rows=bad)


@pytest.mark.parametrize("amp, imax", [(1.0, 0.0), (0.0, 0.6)])
def test_sheet_with_rows_and_the_models_kc_law(amp, imax):
    """``StriatedSheet(Kc=None, rows=...)`` (0.117.1, asked by the cable project: at low applied field the self
    field of the transport current makes Kc, and a fixed Kc is the larger error). Kc(B) at every element of
    every filament from the row's own exact 2D field plus the macro field WITHOUT the station's strips. A Kim law
    with a field scale of 5 mT, a fifth of mu0 Kc0: Kc varies by 1.4 to 2 across the tape. Endless tape of five
    filaments, one ramp, against the resolved tape with 16 elements per filament and the same law.

    A normal field to mu0 Kc0, no current: measured -0.33 %, asked 2 %.
    Transport to 0.6 Ic0, no field: measured +3.0 %, asked 5 %. The REFERENCE is not converged there (8, 16, 32
    elements per filament: -3.0 %, 0, +1.6 %, still rising, and so is the row: +1.2, +3.0, +3.5 % with 8, 16, 32
    elements); against 32 the row is +1.4 % and single cells -2.8 %, and over the ramp down that follows +0.4 %
    against -18 %. With Kc held at its zero-field value the loss is 83 % low: the comparison sees the law."""
    from rebco_ai.conductors.sheet import Ohmic
    from rebco_ai.em3d import Model3D, rect_mesh
    from rebco_ai.em3d.striated import StriatedSheet
    from rebco_ai.linalg.hmat_point import periodic_images
    from rebco_ai.materials.critical_current import KcKim

    nf, wf, g, xm, ye, macro, rows = _five_filaments()
    law = PowerLaw(KcKim(Jc0=1e10, B0=5e-3, alpha=0.7, k=0.3, delta=2e-6), n=NEXP)
    img = periodic_images(ye[-1], 10, axis=1)
    cur = lambda t: np.array([imax * nf * wf * KC * t])
    Bf = lambda t: np.array([0.0, 0.0, amp * MU0 * KC * t])
    sf = 0.5 * (1 + np.sin(0.5 * np.pi * np.linspace(-1, 1, 17)))
    xe, reg = [xm[0]], []
    for k in range(nf):
        xe += list(xm[0] + k * (wf + g) + wf * sf[1:])
        reg += [1] * 16
        if k < nf - 1:
            xe.append(xm[0] + (k + 1) * (wf + g))
            reg.append(0)
    fine = Model3D(rect_mesh(np.array(xe), ye, region=reg, periodic=True), {1: law, 0: Ohmic(1e-4)}, images=img)
    ref = fine.run(Bf, 1.0, record=[1.0], dt_max=0.01, scheme="euler", currents=cur)[-1]["Q"]
    ss = StriatedSheet(Model3D(macro, law, images=img), TapeCell(wf, g, nf), (0.0, 1.0, 0.0), R_groove=1e-4, rows=rows)
    ss.run(Bf, 1.0, 0.01, currents=cur)
    print(ss.Q / ref - 1, ss.Kc.max() / ss.Kc.min())
    assert ss.stats["cell_fail"] == 0 and ss.Kc.shape == (macro.Ne, 16) and ss.Kc.max() > 1.3 * ss.Kc.min()
    assert ss.Q == pytest.approx(ref, rel=0.05 if imax else 0.02)
    if imax:
        const = StriatedSheet(Model3D(macro, law, images=img), TapeCell(wf, g, nf), (0.0, 1.0, 0.0), KC, n=NEXP, R_groove=1e-4, rows=rows)
        const.run(Bf, 1.0, 0.01, currents=cur)
        assert const.Q < 0.5 * ref


def test_no_threaded_blas_inside_parallel_loops():
    """A module with a numba ``prange`` has no LAPACK or BLAS call in its compiled functions (0.117.2): OpenBLAS may
    start its own threads inside numba's, and the cable project's jobs with rows of 32 elements crashed on two
    cluster nodes with 8 BLAS threads and not with one. ``np.linalg`` in plain Python code is fine."""
    import ast
    from pathlib import Path

    import rebco_ai

    bad = []
    for path in sorted(Path(rebco_ai.__file__).parent.rglob("*.py")):
        text = path.read_text()
        if "prange(" not in text:
            continue
        for fn in ast.walk(ast.parse(text)):
            if isinstance(fn, ast.FunctionDef) and any("njit" in ast.dump(d) for d in fn.decorator_list):
                for n in ast.walk(fn):
                    blas = (isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult)) or (isinstance(n, ast.Attribute) and n.attr in ("linalg", "dot", "vdot"))
                    if blas:
                        bad.append(f"{path.name}:{n.lineno} in {fn.name}")
    assert not bad, bad


def test_elimination_against_lapack():
    """``striated._gauss`` (what the cells and rows solve with instead of LAPACK): random systems that need
    pivoting (a zero diagonal), sizes around its panel of eight and those of the rows, several right-hand sides:
    1e-9 of LAPACK's answer (the conditioning of random matrices of this size is below 1e5). A singular matrix gives
    not-a-number, which the rows' Newton reports as not converged."""
    from rebco_ai.em3d.striated import _gauss

    rng = np.random.default_rng(3)
    for m in (1, 2, 7, 8, 9, 15, 16, 17, 75, 155):
        A, R = rng.normal(size=(m, m)), rng.normal(size=(m, 3))
        if m > 1:
            np.fill_diagonal(A, 0.0)
        X, A0 = R.copy(), A.copy()
        _gauss(A, X)
        assert np.array_equal(A, A0)
        assert np.abs(X - np.linalg.solve(A, R)).max() < 1e-9 * np.abs(X).max()
    X = np.ones((3, 1))
    _gauss(np.ones((3, 3)), X)
    assert np.all(np.isnan(X))
