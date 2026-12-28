"""Circuits in 3D (``Model3D.run(network=)``, ``step_net``): terminals, electrodes and source coils whose
currents are not prescribed but closed by a network (a voltage source, a resistor), and the coils' own
inductances (``kernels.segments``, ``lumped_inductance``)."""

import numpy as np
import pytest
import scipy.linalg as sla
from scipy.special import ellipe, ellipk

from rebco_ai.circuits import Diagonal
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import Model3D, annulus_mesh, rect_mesh
from rebco_ai.em3d.volume import TetMesh, box_tets
from rebco_ai.kernels.segments import circular_loop, inductance_matrix, mutual_inductance, self_inductance
from rebco_ai.materials.critical_current import KcConst

MU0 = 4e-7 * np.pi
W, L, RS = 4e-3, 40e-3, 1e-5


def test_inductances_of_coils_of_segments():
    R, a = 0.05, 1e-3
    c1, c2 = circular_loop(R, n=720), circular_loop(0.03, center=(0, 0, 0.02), n=720)
    k2 = 4 * R * 0.03 / ((R + 0.03) ** 2 + 0.02**2)
    k = np.sqrt(k2)
    M = MU0 * np.sqrt(R * 0.03) * ((2 / k - k) * ellipk(k2) - 2 / k * ellipe(k2))  # Maxwell's two coaxial circles
    assert mutual_inductance(c1, c2) == pytest.approx(M, rel=2e-5) and mutual_inductance(c2, c1) == pytest.approx(M, rel=2e-5)
    # a round wire of radius a with uniform current: L = mu0 R (ln(8 R / a) - 7/4); the offset line is 0.6 % above
    assert self_inductance(c1, 0.7788 * a) == pytest.approx(MU0 * R * (np.log(8 * R / a) - 1.75), rel=0.01)
    Lm = inductance_matrix([c1, c2], 0.7788 * a)
    assert Lm[0, 1] == Lm[1, 0] == pytest.approx(M, rel=2e-5) and Lm[0, 0] > Lm[1, 1] > 0


@pytest.mark.parametrize("compress", [None, {}])
def test_strip_on_a_voltage_source_through_a_resistor(compress):
    """An ohmic strip, fed through its terminal by V0 behind R_ext: the network's row V + R_ext I - V0 = 0 holds
    at every record, the current ends at V0 / (R_ext + R_strip), and what the network delivers is the loss
    plus the magnetic energy plus implicit Euler's own dissipation. Dense and compressed agree."""
    Rext, V0, Rstrip = 2e-4, 0.03, RS * L / W
    m = Model3D(rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, 41), open_ends=True), Ohmic(RS), compress=compress)
    assert m.circuit_names == ["terminal 0"] and m.nc == 1
    out = m.run(None, 2e-3, dt_max=2e-5, record=[2e-5, 2e-4, 2e-3], network=Diagonal({0: (1.0, Rext, -V0)}, m.nc), scheme="euler")
    for r in out:
        I, V = r["circuit_current"][0], r["circuit_voltage"][0]
        assert V + Rext * I - V0 == pytest.approx(0.0, abs=1e-9 * V0)
        assert r["I"][0] == I and r["V"][0] == pytest.approx(V, rel=1e-12)
        assert r["Wnet"] == pytest.approx(r["Q"] + r["W"] + r["Dnum"], rel=1e-7)
    assert 0.0 < out[0]["circuit_current"][0] < out[1]["circuit_current"][0] < out[2]["circuit_current"][0]
    assert out[-1]["circuit_current"][0] == pytest.approx(V0 / (Rext + Rstrip), rel=1e-6)  # 21 time constants later
    assert m.stats["gmres_failures"] == 0


def test_second_order_with_a_network():
    """The same charge at 20 and 40 steps per time constant against 320: implicit Euler halves its error,
    BDF2 quarters it."""
    Rext, V0 = 2e-4, 0.03
    net = lambda m: Diagonal({0: (1.0, Rext, -V0)}, m.nc)

    def current(n, scheme):
        m = Model3D(rect_mesh(np.linspace(0, W, 3), np.linspace(0, L, 21), open_ends=True), Ohmic(RS))
        return m.run(None, 1e-4, dt_max=1e-4 / n, record=[1e-4], network=net(m), scheme=scheme, dt_corner=False)[-1]["circuit_current"][0]

    ref = current(320, "bdf2")
    e1 = [abs(current(n, "euler") / ref - 1) for n in (20, 40)]
    e2 = [abs(current(n, "bdf2") / ref - 1) for n in (20, 40)]
    assert 0.4 * e1[0] < e1[1] < 0.6 * e1[0] and e2[1] < 0.3 * e2[0] and e2[1] < 0.1 * e1[1]


def test_an_inductor_of_the_network_under_the_default_scheme():
    """A strip charged from a voltage source through a resistor and an inductor of the network, to one time constant:
    BDF2 at 40 steps agrees with implicit Euler at 640 to 1e-3 (measured 4e-5; the Euler reference is itself 3e-4
    off). Until 0.122.24 the network's inductor acted as 1.5 times its value under BDF2, the current after one
    time constant was 16 % low, and no step size cured it (``Model2D.run_circuit`` has the reason)."""
    from rebco_ai.circuits import L as Lnet
    from rebco_ai.circuits import Network, R, V, Winding

    Rext, V0, Lx = 2e-4, 0.03, 3e-8
    tau = Lx / (Rext + RS * L / W)

    def current(n, scheme):
        m = Model3D(rect_mesh(np.linspace(0, W, 3), np.linspace(0, L, 21), open_ends=True), Ohmic(RS))
        net = Network([Winding("strip", "a", "0"), Lnet("x", "a", "b", Lx), R("r", "b", "c", Rext), V("v", "c", "0", V0)]).rows_for({"strip": 0}, m.nc)
        return m.run(None, tau, dt_max=tau / n, record=[tau], network=net, scheme=scheme, dt_corner=False)[-1]["circuit_current"][0]

    assert current(40, "bdf2") == pytest.approx(current(640, "euler"), rel=1e-3)


def test_coil_in_a_circuit_next_to_a_ring_is_the_two_loop_transformer():
    """A coil of segments on a voltage source V0 behind R1, and next to it a thin ohmic ring with one unknown
    (the current round its hole): the model IS the pair of coupled loops
    L1 I1' + M I2' + R1 I1 = V0,  M I1' + L2 I2' + R2 I2 = 0, with M, L2 and R2 its own. Against the exact
    solution of that pair: BDF2 to 5e-4 with 800 steps (the ring is ten times faster than the coil); the ring's current rises against the coil's, and
    dies; the coil ends at V0 / R1."""
    coil = circular_loop(0.02, center=(0.0, 0.0, 3e-3), n=180, name="primary")
    L1 = self_inductance(coil, 0.3e-3)
    ring = annulus_mesh(0.018, 0.022, nr=1, nt=96)
    m = Model3D(ring, Ohmic(1e-3), sources=[coil], lumped_inductance=[[L1]])
    assert m.N == 1 and m.circuit_names == ["primary"]
    e = np.ones(1)
    L2, M = float(e @ m.Mv(e)), float(m.src_phi[0, 0])
    R2 = float(m.resistive(e)[0][0])  # the ring's voltage at 1 A
    R1, V0 = 5e-3, 0.1
    A = -np.linalg.solve(np.array([[L1, M], [M, L2]]), np.diag([R1, R2]))
    b = np.linalg.solve(np.array([[L1, M], [M, L2]]), np.array([V0, 0.0]))
    exact = lambda t: np.linalg.solve(A, (sla.expm(A * t) - np.eye(2)) @ b)
    tau = L1 / R1
    times = [0.2 * tau, tau, 5 * tau]
    out = m.run(None, 5 * tau, dt_max=5 * tau / 800, record=times, network=Diagonal({0: (1.0, R1, -V0)}, m.nc))
    for r, t in zip(out, times, strict=True):
        I1, I2 = exact(t)
        assert r["circuit_current"][0] == pytest.approx(I1, rel=5e-4) and r["x"][0] == pytest.approx(I2, rel=5e-3, abs=5e-4 * abs(exact(0.2 * tau)[1]))
        assert r["source_currents"][0] == r["circuit_current"][0]
    assert np.sign(out[0]["x"][0]) == -np.sign(out[0]["circuit_current"][0]) and abs(out[0]["x"][0]) > 5 * abs(out[2]["x"][0])
    assert out[-1]["circuit_current"][0] == pytest.approx(V0 / R1, rel=0.01)
    assert M != 0.0 and abs(M) < np.sqrt(L1 * L2)


def test_joint_on_a_voltage_source_through_its_electrode():
    """A tape soldered on a bar, its lead electrode on V0 behind R_ext instead of a prescribed current: the
    current settles at V0 / (R_ext + R_joint), with R_joint what the same joint shows at a prescribed current,
    and the network's row holds."""
    def joint():
        strip = rect_mesh(np.linspace(0, W, 5), np.linspace(-10e-3, 20e-3, 31), transform=lambda p: p + np.array([0.0, 0.0, 50e-6]))
        bar = TetMesh(*box_tets(np.linspace(0, W, 5), np.linspace(0.0, 30e-3, 31), np.linspace(-1e-3, 0.0, 3)), 2e-9)
        return Model3D(strip, Ohmic(RS), volume=bar, contacts=[(0, "volume", 2e-9)],
                       electrodes=[dict(name="lead", sheet_nodes=lambda p: p[:, 1] < -10e-3 + 1e-9), dict(name="ground", volume_nodes=lambda p: p[:, 1] > 30e-3 - 1e-9, ground=True)])  # fmt: skip

    a = joint()
    ra = a.run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([100.0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
    Rj = ra["electrode_potential"]["lead"] / 100.0
    b = joint()
    assert b.circuit_names == ["lead"]
    Rext, V0 = 3 * Rj, 0.05
    rb = b.run(None, 0.05, record=[0.05], dt_max=5e-3, network=Diagonal({0: (1.0, Rext, -V0)}, b.nc), scheme="euler")[-1]
    I = rb["circuit_current"][0]
    assert I == pytest.approx(V0 / (Rext + Rj), rel=1e-6)
    assert rb["circuit_voltage"][0] == pytest.approx(rb["electrode_potential"]["lead"], rel=1e-12) and rb["circuit_voltage"][0] + Rext * I == pytest.approx(V0, rel=1e-9)
    assert rb["contact_net_current"][0] == pytest.approx(I, rel=1e-8)


def test_superconducting_strip_discharged_into_a_resistor():
    """A superconducting strip carrying 0.8 Ic, then closed on a dump resistor (V + R I = 0): the current
    decays, faster than L / R of the full strip at first (the current is at the edges), and every joule the
    strip gives up is either in the resistor or in the strip."""
    law = PowerLaw(KcConst(2e4), n=25.0)
    m = Model3D(rect_mesh(np.linspace(0, W, 9), np.linspace(0, L, 41), open_ends=True), law)
    I0 = 0.8 * 2e4 * W
    up = m.run(None, 0.02, breakpoints=[0.01], record=[0.02], dt_max=1e-3, currents=lambda t: np.array([I0 * min(t / 0.01, 1.0)]))[-1]
    Rd = 1e-5
    net = Diagonal({0: (1.0, Rd, 0.0)}, m.nc)
    out = m.run(None, 0.02 + 2e-2, t_start=0.02, x0=up["x"], dt_max=2e-4, dt_corner=1e-6, record=[0.02 + 1e-3, 0.02 + 2e-2], network=net, network_state=dict(I=np.array([I0])))
    I1, I2 = out[0]["circuit_current"][0], out[1]["circuit_current"][0]
    assert 0.0 < I2 < I1 < I0 and I2 < 0.05 * I0
    r = out[-1]
    in_resistor = -r["Wnettr"]  # the network takes: I V < 0
    assert in_resistor > 0 and in_resistor + r["Qtr"] == pytest.approx(up["W"] - r["W"], rel=0.02)
    assert m.nrej == 0
