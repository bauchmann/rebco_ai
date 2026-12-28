"""``conductors.tape.Tape``: a tape as one object with the interface's answers (DECISIONS D70, step 2)."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic, PowerLaw, Stabilised
from rebco_ai.conductors.tape import Tape, law_of
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.materials import thermal
from rebco_ai.materials.critical_current import KcConst, KcKim


def test_the_answers_of_a_tape():
    """Critical current, field with the superconductor's share, no magnetisation law, the layup for heat."""
    law = Stabilised(KcKim(2e4, 0.1), 25.0, 40e-6, 100.0, 20.0)
    lay = thermal.Layup([(40e-6, thermal.Copper(100.0))])
    tape = Tape(law, lay, width=4e-3, name="test tape")
    Bt, Bn = np.array([0.0, 0.05]), np.array([0.0, 0.2])
    kc = tape.critical(Bt, Bn)
    assert np.array_equal(kc, law.kc(Bt, Bn)) and kc[1] < kc[0] and (tape.n, tape.Ec) == (25.0, 1e-4)
    E, dE, share = tape.electric_field(np.array([0.5, 50.0]) * kc, Bt, Bn)
    Er, dEr = law.E(np.array([0.5, 50.0]) * kc, kc, law.aux(Bt, Bn))
    assert np.array_equal(E, Er) and np.array_equal(dE, dEr)
    assert share[0] == pytest.approx(1.0, abs=1e-4) and share[1] < 0.05  # below Kc all in the superconductor; at 50 Kc in the copper
    assert tape.magnetisation() is None and tape.heat() is lay and tape.depends_on_field()
    assert Tape(PowerLaw(KcConst(1e4), 30.0)).electric_field(np.array([5e3]), 0.0, 0.0)[2][0] == 1.0
    assert Tape(Ohmic(1e-6)).electric_field(np.array([5e3]), 0.0, 0.0)[2][0] == 0.0 and Tape(Ohmic(1e-6)).n is None
    with pytest.raises(ValueError, match="no layup"):
        Tape(law).heat()
    assert law_of(tape) is law and law_of(law) is law and tape.info()["name"] == "test tape"


def test_a_model_given_a_tape_computes_as_with_its_law():
    """``Sheet(..., tape)`` and ``Model3D(mesh, tape)``: the same numbers as with the bare law, to the last bit
    (the tape holds no physics of its own), and the model keeps the conductor it was given."""
    law = PowerLaw(KcKim(6e5, 0.05), 30.0)
    cur = lambda t: np.array([800.0 * np.sin(2 * np.pi * t / 4.0)])
    out = []
    for c in (law, Tape(law, width=4e-3)):
        sh = Sheet((-2e-3, 0), (2e-3, 0), c, group=0, ne=20, grade=0.6)
        m = Model2D([sh], [dict(circuit=0, weight=1.0)])
        out.append(m.run(cur, 1.0, record=[1.0], dt_max=0.05)[-1])
        assert sh.law is law and sh.conductor is c
    assert np.array_equal(out[0]["x"], out[1]["x"]) and out[0]["Qtr"] == out[1]["Qtr"]
    law3 = PowerLaw(KcConst(2.5e4), 25.0)
    field = lambda t: np.array([0.0, 0.0, 0.02 * t / 0.05])
    res = []
    for c in (law3, Tape(law3), {0: Tape(law3)}):
        m = Model3D(rect_mesh(np.linspace(-2e-3, 2e-3, 7), np.linspace(-4e-3, 4e-3, 9)), c)
        res.append(m.run(field, 0.02, record=[0.02], dt_max=0.005)[-1]["Qtr"])
        assert m.laws[0] is law3 and m.conductors is c
    assert res[0] == res[1] == res[2] and res[0] > 0 and MU0 > 0


def test_the_quench_models_take_the_heat_law_from_the_tape():
    """``Adiabatic(model)`` and ``Conduction.on_model(model)`` without a thermal law: each sheet's or region's
    ``Tape`` answers with its layup and the layup's thickness (0.122.20, D70). The same temperatures as with the
    law and the thickness given beside, to the last bit; a bare law, or a tape without a layup, says what is missing."""
    from rebco_ai.quench.sheets2d import Adiabatic
    from rebco_ai.quench.sheets3d import Conduction

    t_cu = 40e-6
    law = Stabilised(KcConst(2e4), 25.0, t_cu, 100.0, 20.0)
    lay = thermal.Layup([(t_cu, thermal.Copper(100.0))])
    cur = lambda t: np.array([400.0 * min(t / 0.01, 1.0)])
    Ts = []
    for given in (False, True):
        sh = Sheet((-2e-3, 0), (2e-3, 0), law if given else Tape(law, lay), group=0, ne=8)
        m = Model2D([sh], [dict(circuit=0, weight=1.0)])
        th = Adiabatic(m, lay, t_cu, T0=20.0) if given else Adiabatic(m, T0=20.0)
        m.run(cur, 0.05, record=[0.05], dt_max=0.005, thermal=th)
        Ts.append(th.T.copy())
    assert np.array_equal(Ts[0], Ts[1]) and Ts[0].max() > 20.0
    with pytest.raises(ValueError, match="without a layup"):
        Adiabatic(Model2D([Sheet((-2e-3, 0), (2e-3, 0), law, group=0, ne=8)], [dict(circuit=0, weight=1.0)]), T0=20.0)
    with pytest.raises(ValueError, match="without the thermal thickness"):
        Adiabatic(m, lay, T0=20.0)
    mesh = rect_mesh(np.linspace(-2e-3, 2e-3, 5), np.linspace(-4e-3, 4e-3, 9))
    a = Conduction.on_model(Model3D(mesh, Tape(law, lay)), T0=20.0)
    b = Conduction.on_model(Model3D(mesh, law), {0: (lay, t_cu)}, T0=20.0)
    assert a.shells[0].law is lay and np.array_equal(a.shells[0].weight, b.shells[0].weight) and np.allclose(a.shells[0].weight, t_cu)
    with pytest.raises(ValueError, match="region 0"):
        Conduction.on_model(Model3D(mesh, law), T0=20.0)


def test_a_power_law_of_the_users_own_is_stiff_in_both_models():
    """``sheet.is_power_law`` is the one answer to "may this law's elements be treated as stiff": ``PowerLaw`` and its
    subclasses, or any law with ``n`` and ``Ec``. Until 0.122.22 the 2D model asked for ``n`` or the class and the 3D
    model for the class alone, so a power law written by a user (here: one that hands every call to a ``PowerLaw``
    without being one) was stiff in 2D and not in 3D. Now both models mark it as they mark the shipped law and
    compute the same numbers with it, to the last bit."""
    from rebco_ai.conductors import sheet as _sheet

    class Own:
        def __init__(self, law):
            self._law, self.n, self.Ec, self.kc_model = law, law.n, law.Ec, law.kc_model

        def kc(self, Bt, Bn, T=None):
            return self._law.kc(Bt, Bn, T)

        def E(self, K, kc, aux=None):
            return self._law.E(K, kc, aux)

    pl, stab = PowerLaw(KcConst(2.5e4), 25.0), Stabilised(KcKim(2e4, 0.1), 25.0, 40e-6, 100.0, 20.0)
    assert [_sheet.is_power_law(x) for x in (pl, stab, Ohmic(1e-6), Own(pl))] == [True, True, False, True]
    assert [_sheet.is_shunted(x) for x in (pl, stab, Ohmic(1e-6), Own(pl))] == [False, True, False, False]
    field = lambda t: np.array([0.0, 0.0, 0.02 * t / 0.05])
    res = []
    for law in (pl, Own(pl)):
        m = Model3D(rect_mesh(np.linspace(-2e-3, 2e-3, 7), np.linspace(-4e-3, 4e-3, 9)), law)
        assert m.stiff.all() and not m.shunted.any()
        res.append(m.run(field, 0.02, record=[0.02], dt_max=0.005)[-1])
    assert np.array_equal(res[0]["x"], res[1]["x"]) and res[0]["Qtr"] == res[1]["Qtr"]
    cur = lambda t: np.array([800.0 * np.sin(2 * np.pi * t / 4.0)])
    out = []
    for law in (PowerLaw(KcConst(4e5), 30.0),) * 2:
        law = law if not out else Own(law)
        m = Model2D([Sheet((-2e-3, 0), (2e-3, 0), law, group=0, ne=20, grade=0.6)], [dict(circuit=0, weight=1.0)])
        assert m.pl_mask.all()
        out.append(m.run(cur, 1.0, record=[1.0], dt_max=0.05)[-1])
    assert np.array_equal(out[0]["x"], out[1]["x"])
