"""Sheets with open ends (``SurfaceMesh(open_ends=)``, ``rect_mesh(open_ends=True)``): a strip fed from end to
end through a terminal, with the stream function alone."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import Model3D, SurfaceMesh, join_meshes, rect_mesh
from rebco_ai.materials.critical_current import KcConst

W, L = 4e-3, 40e-3


def test_open_ends_make_a_rim_and_a_terminal():
    sh = rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 41), open_ends=True)
    assert (sh.n_terminals, sh.n_holes) == (1, 0)
    assert np.all(sh.p[sh.rims[0], 0] == 0.0) and np.all(sh.p[sh.terminals[0], 0] == W) and len(sh.rims[0]) == len(sh.terminals[0]) == 41
    assert len(sh.open_nodes) == 6 and sh.nfree == 3 * 39 + 6  # the interior and the ends less their corners
    one = rect_mesh(np.linspace(0, W, 2), np.linspace(0, L, 5), open_ends=True)  # one element across: the ends are single edges
    assert one.n_terminals == 1 and one.nfree == 0
    closed = rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 41))
    assert closed.n_terminals == 0 and closed.nfree == 3 * 39 and closed.open_ends is None
    both = join_meshes([sh, closed], regions="part")
    assert both.n_terminals == 1 and both.nfree == sh.nfree + closed.nfree
    with pytest.raises(ValueError, match="periodic or has open ends"):
        rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 41), open_ends=True, periodic=True)
    with pytest.raises(ValueError, match="at least two arcs"):
        SurfaceMesh(closed.p, closed.t, open_ends=lambda p: p[:, 1] < 1e-9)  # one end alone


def test_ohmic_strip_through_a_terminal_is_ohms_law():
    """The current density is uniform and the voltage I Rs L / w to rounding: the linear stream function is in
    the space, and the open ends are equipotentials."""
    Rs, I0 = 1e-5, 50.0
    m = Model3D(rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 41), open_ends=True), Ohmic(Rs))
    assert m.N == 123 and m.npsi == m.nV == 0
    r = m.run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
    K = m.K(r["x"])
    assert r["V"][0] == pytest.approx(I0 * Rs * L / W, rel=1e-9)
    np.testing.assert_allclose(K, np.tile([0.0, I0 / W, 0.0], (len(K), 1)), atol=1e-8 * I0 / W)  # a positive current runs towards +y (0.119.0, D58): T falls from the rim to the terminal
    assert abs((r["Wsrc"] - r["Q"] - r["W"] - r["Dnum"]) / r["Wsrc"]) < 1e-10


def test_terminal_and_electrodes_feed_a_superconducting_strip_alike():
    """A strip ramped to 0.9 Ic and held, fed through a terminal (123 unknowns) and through two electrodes at
    its ends (517): the voltage at the end of the ramp agrees to 2e-4, the magnetic energy to 1e-4, the loss to
    0.3 % (after the hold 1 %: the two differ in how the current meets the end, and the terminal's is the
    research code's)."""
    law = PowerLaw(KcConst(2e4), n=25.0)
    cur = lambda t: np.array([0.9 * 80.0 * min(t / 0.05, 1.0)])
    me = Model3D(rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 41)), law,
                 electrodes=[dict(name="in", sheet_nodes=lambda p: p[:, 1] < 1e-9), dict(name="out", sheet_nodes=lambda p: p[:, 1] > L - 1e-9, ground=True)])  # fmt: skip
    mt = Model3D(rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 41), open_ends=True), law)
    kw = dict(breakpoints=[0.05], record=[0.05, 0.1], dt_max=0.005, scheme="euler")
    re, rt = me.run(None, 0.1, electrode_currents=cur, **kw), mt.run(None, 0.1, currents=cur, **kw)
    assert (me.N, mt.N) == (517, 123)
    assert rt[0]["V"][0] == pytest.approx(re[0]["electrode_potential"]["in"], rel=1e-3)
    for a, b in zip(re, rt, strict=True):
        assert b["W"] == pytest.approx(a["W"], rel=5e-4) and b["Q"] == pytest.approx(a["Q"], rel=0.02)
        mid = np.abs(mt.mesh.cent[:, 1] - L / 2) < L / 2 - 4e-3  # away from the ends, where the two feeds differ
        np.testing.assert_allclose(mt.K(b["x"])[mid], me.K(a["x"])[mid], atol=0.03 * 2e4)  # the same currents, sign included: in at y = 0, out at y = L (0.119.0, D58)
