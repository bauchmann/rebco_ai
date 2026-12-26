"""Small-signal frequency response and Debye fit (``em3d.ac``), and the SCSC benchmark's data and model
(``benchmarks.scsc``) on a coarse mesh.

The benchmark at its working mesh (14 112 triangles: coupling time constant, geometry factor, losses against the
readings of the source) is run by ``docs/dev/profile_3d/scsc.py``; its results are in KNOWN_ISSUES 0.35.0. Here:
the tool against a case with a known answer, and the benchmark's parts on a mesh that takes seconds.
"""

import numpy as np
import pytest
import scipy.linalg as sl
import scipy.sparse as sp

from rebco_ai.benchmarks import scsc
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import Model3D, annulus_mesh
from rebco_ai.em3d.ac import debye_fit, frequency_response, small_signal_resistance
from rebco_ai.materials.critical_current import KcConst

MU0 = 4e-7 * np.pi


@pytest.mark.parametrize("path", ["dense", "compressed"])
def test_thin_ring_is_one_debye_mode(path):
    """A narrow ohmic ring in a field along its axis has one mode that carries 99.8 % of the linked flux:
    Q(f) is a Debye curve with the mode's decay time, and its peak is pi Phi^2 / (2 L) (one mode, L = 1 in the
    normalisation V^T M V = 1). Measured: tau -0.05 %, peak +0.08 % (what the other modes add)."""
    rho, B = 1e-4, np.array([0.0, 0.0, 1e-3])
    m = Model3D(annulus_mesh(19.5e-3, 20.5e-3, nr=2, nt=96), Ohmic(rho), **({} if path == "dense" else dict(compress=dict(tol=1e-9))))
    f = np.logspace(1.0, 4.5, 16)
    out = frequency_response(m, f, B=B, tol=1e-10)
    Qp, tau = debye_fit(f, [o["Q"] for o in out])
    ref = Model3D(annulus_mesh(19.5e-3, 20.5e-3, nr=2, nt=96), Ohmic(rho))
    S = sum(GT @ sp.diags(ref.mesh.area * rho) @ G for G, GT in zip(ref.Gx, ref.GxT, strict=True)).toarray()[: ref.N, : ref.N]
    lam, V = sl.eigh(S, ref.M)
    c = V.T @ (ref.b_all[: ref.N] @ B)
    assert c[0] ** 2 > 0.99 * (c**2).sum()
    assert tau == pytest.approx(1.0 / lam[0], rel=5e-3) and Qp == pytest.approx(np.pi * c[0] ** 2 / 2.0, rel=5e-3)
    # the loss is that of the sheets (no contacts, no volume), and the response lags: Im of the moment along the field
    assert all(o["Q"] == o["Q_sheets"] and o["Q_contacts"] == o["Q_volume"] == 0.0 for o in out)
    k = int(np.argmin(np.abs(2 * np.pi * f * tau - 1.0)))
    assert out[k]["m"][2].real < 0.0 and abs(out[k]["m"][2].imag) > 0.5 * abs(out[k]["m"][2].real)
    assert (out[0]["gmres"] > 0) == (path == "compressed")


def test_small_signal_resistance_and_debye_fit():
    mesh = annulus_mesh(1.0, 2.0, nr=2, nt=16)
    mesh2 = type(mesh)(mesh.p, mesh.t, region=(np.arange(mesh.Ne) % 2))
    m = Model3D(mesh2, {0: PowerLaw(KcConst(1e4), n=20.0), 1: Ohmic(3e-4)})
    rho = small_signal_resistance(m)
    assert np.all(rho[mesh2.region == 1] == 3e-4) and np.all(rho[mesh2.region == 0] == pytest.approx(3e-13))
    assert np.all(small_signal_resistance(m, rho_sc=1e-9)[mesh2.region == 0] == 1e-9)
    with pytest.raises(ValueError, match="no ohmic region"):
        small_signal_resistance(Model3D(mesh, PowerLaw(KcConst(1e4), n=20.0)))
    f = np.logspace(1, 5, 30)
    Qp, tau = debye_fit(f, 2.5e-7 * 2 * (2 * np.pi * f * 3e-5) / (1 + (2 * np.pi * f * 3e-5) ** 2))
    assert Qp == pytest.approx(2.5e-7, rel=1e-8) and tau == pytest.approx(3e-5, rel=1e-8)


def test_scsc_data_and_coarse_model():
    """The benchmark's numbers are those of the source, and its model on a coarse mesh (2 elements per filament,
    16 along a tape per pitch: 2784 triangles) behaves like the cable: a Debye curve (points within 1.1 % of it)
    with a time constant of 14.82 us and a geometry factor of 3.57e-5 m^2, which was not calibrated, against the
    measured 3.4e-5. The groove resistance is calibrated to the measured 14 us on a CONVERGED mesh since 0.105.0
    (14.63, 14.34, 14.18 us at 4, 8, 16 elements per filament, extrapolating to 14.00): this coarse mesh is 5.9 %
    above the measurement, and the test holds it to 2 % of that. Until 0.104.0 the constant was calibrated on the
    mesh with 4 per filament and this mesh gave 14.2 us."""
    assert scsc.kc() == pytest.approx(67.2 / (10 * 184e-6)) and scsc.TAU[None] == 14e-6 and scsc.GEOMETRY_FACTOR[None] == 3.4e-5
    assert scsc.measured_loss(50e-3, 65.44) == 1.29e-3 and len(scsc.LOSS) == 5 and "HiTAT-2" in scsc.SOURCE
    s = scsc.SAMPLES[None]
    assert 10 * s["wf"] + 9 * s["wg"] == pytest.approx(scsc.TAPE_WIDTH, rel=5e-3)
    with pytest.raises(KeyError):
        scsc.measured_loss(50e-3, 50.0)
    model, info = scsc.build(cf=2, ns=16)
    assert info["period"] == scsc.PITCH and model.mesh.n_sheets == 3 and model.mesh.Ne == 3 * 16 * 2 * (10 * 2 + 9)
    # tape length per pitch: beta = 1.41 on the slides
    assert info["strand_length"] / scsc.PITCH == pytest.approx(1.41, abs=0.005)
    f = np.logspace(3.0, 5.0, 7)
    out = frequency_response(model, f, B=[0.15e-3, 0.0, 0.0])
    Q = np.array([o["Q"] for o in out]) / info["period"]
    Qp, tau = debye_fit(f, Q)
    fit = Qp * 2 * (2 * np.pi * f * tau) / (1 + (2 * np.pi * f * tau) ** 2)
    assert np.max(np.abs(Q / fit - 1.0)) < 0.03
    assert tau == pytest.approx(14.82e-6, rel=0.02) and tau == pytest.approx(scsc.TAU[None], rel=0.08)
    assert 4 * MU0 * Qp / 0.15e-3**2 == pytest.approx(scsc.GEOMETRY_FACTOR[None], rel=0.08)


def test_scsc_samples_with_bridges():
    """The three samples with superconducting bridges between the filaments: the period holds a whole number of
    bridge intervals (31.2, 20.1, 11.1 mm for the nominal 31, 21, 11), and the grooves lose exactly the area of
    the bridges to the filaments' region. (Time constants and losses of these meshes, 25 000 to 60 000
    triangles: ``docs/dev/profile_3d/scsc.py``, KNOWN_ISSUES 0.45.0.)"""
    got = {s: scsc.bridges(s) for s in (31e-3, 21e-3, 11e-3)}
    assert [len(got[s][0][0]) for s in got] == [3, 2, 6] and all(len(got[s][0]) == 3 for s in got)
    assert [got[s][1] for s in got] == pytest.approx([31.2e-3, 20.05e-3, 11.14e-3], rel=2e-3)
    assert scsc.kc(21e-3) == pytest.approx(67.1 / (10 * 185e-6)) and scsc.TAU[21e-3] == 19e-6
    model, info = scsc.build(cf=1, ns=12, sample=21e-3)
    mesh = model.mesh
    assert info["period"] == pytest.approx(3 * scsc.PITCH) and info["bridge_interval"] == pytest.approx(got[21e-3][1]) and mesh.n_sheets == 3
    wg, S = scsc.SAMPLES[21e-3]["wg"], 3 * info["strand_length"]
    grooves = mesh.area[mesh.region == 1].sum()
    assert grooves == pytest.approx(3 * 9 * wg * (S - 2 * scsc.BRIDGE_LENGTH), rel=0.01)  # flat triangles on a cylinder: -0.4 %
    assert grooves < 3 * 9 * wg * S * (1 - 0.04)
