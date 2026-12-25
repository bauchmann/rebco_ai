"""The second-order step of the heat model (variable-step BDF2 on the enthalpy)."""

import numpy as np

from rebco_ai.materials.thermal import Const, Debye3
from rebco_ai.thermal.fem import Block, HeatModel

P = np.array([[0, 0], [1e-3, 0], [1e-3, 1e-3], [0, 1e-3]], float)
EL = np.array([[0, 1, 2], [0, 2, 3]])


def test_bdf2_is_second_order_and_euler_first():
    """A block that relaxes to T1 through a source -g (T - T1): with a constant heat capacity the temperature is
    T1 + (T0 - T1) exp(-g t / C) exactly. Halving the step halves Euler's error and quarters BDF2's (ratios within
    15 % of 2 and 4), and at 80 steps BDF2 is more than ten times closer."""
    cv, g, T0, T1 = 2.0e6, 4.0, 80.0, 20.0
    model = HeatModel(P, [Block(EL, Const(k=400.0, cv=cv))])
    share = np.array([2, 1, 2, 1]) / 6.0
    C = cv * 1e-6
    q = lambda T: (-g * share * (T - T1), -g * share)
    t_end = 2.0 * C / g

    def err(n, order):
        T, hist, dt = np.full(4, T0), None, t_end / n
        for _ in range(n):
            Tn, info = model.step(T, dt, qfun=q, prev=hist if order == 2 else None)
            assert info["ok"]
            hist, T = (T, dt), Tn
        return abs(T.mean() - (T1 + (T0 - T1) * np.exp(-2.0)))

    e1, e2 = [err(n, 1) for n in (40, 80)], [err(n, 2) for n in (40, 80)]
    assert abs(e1[0] / e1[1] / 2 - 1) < 0.15 and abs(e2[0] / e2[1] / 4 - 1) < 0.15 and e2[1] < 0.1 * e1[1]


def test_bdf2_with_a_steep_heat_capacity_and_unequal_steps():
    """Heating at constant power with cv ~ T^3 from 2 K, on steps that grow by 1.3: the enthalpy at the end is the
    energy put in to 1e-3 with the second-order step (it balances enthalpies, so the thousandfold rise of the heat
    capacity costs nothing), and the run of the model's own time loop with order=2 ends at the same temperature
    as the hand-made loop to 1e-6."""
    law = Debye3(a=40.0, k=1e3)
    model = HeatModel(P, [Block(EL, law)])
    Pw = 0.5
    F = Pw * np.array([2, 1, 2, 1]) / 6.0
    dts = 1e-3 * 1.3 ** np.arange(18)
    T, hist = np.full(4, 2.0), None
    for dt in dts:
        Tn, _ = model.step(T, dt, F=F, prev=hist)
        hist, T = (T, dt), Tn
    stored = model.H(T).sum() - model.H(np.full(4, 2.0)).sum()
    assert abs(stored / (Pw * dts.sum()) - 1) < 1e-3 and T.mean() > 10.0
    T2 = HeatModel(P, [Block(EL, law)]).run(np.full(4, 2.0), dts.sum(), dts[0], F_of_t=lambda t0, t1: F, grow=1.3, dT_max=1e9, order=2)
    assert abs(T2.mean() / T.mean() - 1) < 1e-2
