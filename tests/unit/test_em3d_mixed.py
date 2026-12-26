"""Sheets and a volume conductor in one model (``em3d.mixed``, ``Model3D(volume=...)``): coupled through the
inductance, each with its own ohmic or superconducting law.

References: the research code's mixed operator (``striation/ec3d_op.py``; ``data/make_em3d_mixed_reference.py``),
compared at 1e-8 (measured 3e-10: its quadrature weights have ten digits); a thin copper plate modelled as a
volume against the same plate as an ohmic sheet; the volume model on its own.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import MU0, Model3D, join_meshes, rect_mesh
from rebco_ai.em3d.mixed import MixedCompressed, MixedDense
from rebco_ai.em3d.volume import TetMesh, VolumeModel, box_tets
from rebco_ai.kernels import tet3d
from rebco_ai.kernels.segments import circular_loop
from rebco_ai.materials.critical_current import KcConst

REF = json.loads((Path(__file__).parent / "data" / "em3d_mixed_reference.json").read_text())
A, KC, RHO, F = 2e-3, 2e4, 2e-9, 50.0
SC = PowerLaw(KcConst(KC), n=25.0)
STRIP = lambda: rect_mesh(A * np.sin(0.5 * np.pi * np.linspace(-1, 1, 9)), np.linspace(-6e-3, 6e-3, 13), transform=lambda p: p + np.array([0.0, 0.0, 1e-3]))
FIELD = lambda t: np.array([0.0, 0.0, 0.5 * MU0 * KC * np.sin(2 * np.pi * F * t)])


@pytest.mark.parametrize("name", list(REF["cases"]))
def test_combined_inductance_matches_the_research_code(name):
    c = REF["cases"][name]
    sheet = rect_mesh(np.array(REF["xe"]), np.array(REF["ye"]), transform=lambda p: p + np.array(REF["lift"]))
    vol = TetMesh(*box_tets(*REF["box"]), 1e-8)
    assert (sheet.N, vol.ndof) == (c["n_sheet"], c["n_vol"])
    D = [sp.block_diag([sheet.Wc[k], vol.W[k]], format="csr") for k in range(3)]
    imgs = [(np.array(R), np.array(t), s) for R, t, s in c["images"]]
    L = MixedDense(sheet, vol, imgs, self_term=4).inductance(D)
    mc = MixedCompressed(sheet, vol, imgs, self_term=4, tol=1e-11, pc_store=1.0)
    Ln = mc.near_matrix(1.0, True, S={k: D[k] for k in range(3)})
    assert np.abs(L - L.T).max() == 0.0 and np.linalg.eigvalsh(L).min() > -1e-12 * np.linalg.eigvalsh(L).max()
    for x, y, yn in zip(np.array(REF["X"]), np.array(c["LX"]), np.array(c["LnX"]), strict=True):
        assert np.max(np.abs(L @ x - y)) < 1e-8 * np.abs(y).max()
        PK = mc.apply_currents(np.column_stack([D[k] @ x for k in range(3)]))
        assert np.max(np.abs(MU0 / (4 * np.pi) * sum(D[k].T @ PK[:, k] for k in range(3)) - y)) < 1e-8 * np.abs(y).max()
        assert np.max(np.abs(Ln @ x - yn)) < 1e-8 * np.abs(yn).max()
    assert mc.info()["tetrahedra"] == vol.Nt and mc.megabytes() > 0.0


def plate_runs(nx, ny, d=0.25e-3, **kw):
    xe, ye = np.linspace(-6e-3, 6e-3, nx + 1), np.linspace(-8e-3, 8e-3, ny + 1)
    run = dict(record=[1.25 / F], dt_max=1.0 / (80 * F))
    mv = Model3D(STRIP(), SC, volume=TetMesh(*box_tets(xe, ye, np.linspace(-d, 0.0, 2)), RHO), **kw)
    plate = rect_mesh(xe, ye, transform=lambda q: q + np.array([0.0, 0.0, -d / 2]))
    ms = Model3D(join_meshes([STRIP(), plate], regions="part"), {0: SC, 1: Ohmic(RHO / d)})
    return mv, mv.run(FIELD, 1.25 / F, **run, scheme="euler")[-1], ms, ms.run(FIELD, 1.25 / F, **run, scheme="euler")[-1]


def test_thin_copper_plate_as_a_volume_and_as_a_sheet():
    """A superconducting strip 1 mm above a copper plate of 0.25 mm (skin depth 3.2 mm at 50 Hz) in a
    perpendicular AC field: the plate as tetrahedra (one layer) and as an ohmic sheet of resistance rho / d at
    its mid-plane. Total loss over 1.25 periods: +0.9 % with 8 x 10 cells in the plate, +0.4 % with 12 x 16
    (and +0.2 % with 18 x 24): the two models converge to each other. The plate takes two thirds of the loss, so
    the comparison is of the coupling, not of the strip alone."""
    diff = []
    for nx, ny in ((8, 10), (12, 16)):
        mv, rv, ms, rs = plate_runs(nx, ny)
        total = rv["Qtr"] + rv["Qvtr"]
        diff.append(total / rs["Qtr"] - 1.0)
        assert rv["Qvtr"] > 1.5 * rv["Qtr"] > 0.0 and mv.nrej == ms.nrej == 0
        # implicit Euler's identity with the volume's loss in it
        assert rv["Wext"] == pytest.approx(rv["Q"] + rv["Qv"] + rv["W"] + rv["Dnum"], rel=1e-10)
        assert rv["Jvol"].shape == (mv.vol.Nt, 3) and (mv.nvol, mv.N) == (mv.vol.ndof, mv.nT + mv.vol.ndof)
        # the ohmic sheet no longer throttles Newton: about as many iterations as with the volume (it took
        # 1765 against 414 while an ohmic element's update was measured against 1 A/m)
        assert ms.stats["newton"] < 1.2 * mv.stats["newton"]
    assert abs(diff[0]) < 0.015 and abs(diff[1]) < 0.6 * abs(diff[0])


def test_compressed_path_with_a_volume_and_the_field_of_its_currents():
    mv, rv, _, _ = plate_runs(8, 10)
    mc, rc, _, _ = plate_runs(8, 10, compress=dict(tol=1e-9))
    assert np.max(np.abs(rc["x"] - rv["x"])) < 1e-6 * np.abs(rv["x"]).max()
    assert rc["Qvtr"] == pytest.approx(rv["Qvtr"], rel=1e-6) and mc.stats["gmres_failures"] == 0
    # the field at a point above the strip has a part from the plate's eddy currents
    X = np.array([[0.0, 0.0, 5e-3]])
    with_plate = mv.field_at(rv["x"], X)[0, 2]
    x_sheet = rv["x"].copy()
    x_sheet[mv.vol0 : mv.N] = 0.0
    part = with_plate - mv.field_at(x_sheet, X)[0, 2]
    assert part == pytest.approx(tet3d.field(mv.vol.p, mv.vol.t, rv["Jvol"], X)[0, 2], rel=1e-9)
    assert 0.01 * abs(with_plate) < abs(part) < 0.1 * abs(with_plate)  # 2.8 % at this instant (the field is at its peak)


def test_volume_rows_alone_against_the_volume_model():
    """With the sheet far away and tiny, the volume in ``Model3D`` is the volume of ``VolumeModel``: the steady
    eddy-current power in a field ramp, and the flux linked with a coil."""
    xe, ye = np.linspace(-6e-3, 6e-3, 9), np.linspace(-8e-3, 8e-3, 11)
    vol = TetMesh(*box_tets(xe, ye, np.linspace(-1e-3, 0.0, 3)), RHO)
    far = rect_mesh(np.linspace(-1e-4, 1e-4, 3), np.linspace(-1e-4, 1e-4, 3), transform=lambda p: p + np.array([0.5, 0.0, 0.0]))
    loop = circular_loop(8e-3, center=(0.0, 0.0, 4e-3), n=180)
    m = Model3D(far, SC, volume=vol, sources=[loop])
    ref = VolumeModel(vol, sources=[loop])
    np.testing.assert_allclose(m.src_phi[m.vol0 : m.N, 0], ref.src_phi[:, 0], rtol=1e-12)
    np.testing.assert_allclose(m.b_all[m.vol0 : m.N], ref.phi_uniform, rtol=1e-12)
    rate = 0.5  # T/s; the plate's slowest decay time is well below a millisecond here
    tau = ref.modes(1)[0][0]
    r = m.run(lambda t: np.array([0.0, 0.0, rate * t]), 40 * tau, record=[40 * tau], dt_max=tau, scheme="euler")[-1]
    P_steady = ref.power(ref.steady_ramp(dBdt=[0.0, 0.0, rate]))
    assert float(r["x"] @ (m.Rvol @ r["x"])) == pytest.approx(P_steady, rel=1e-6)
