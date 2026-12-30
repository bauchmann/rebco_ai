"""``coils.Magnet`` of 3D windings (``coils.magnet3d.Magnet3D``; ``docs/dev/COIL_INTERFACE.md`` step 5): several
``Winding`` in one ``Model3D`` with their yoke and their circuit. Each case against the model put together by hand."""

import numpy as np
import pytest

from rebco_ai.circuits import Network, R, V
from rebco_ai.circuits import Winding as Branch
from rebco_ai.coils import Magnet, NotSupported, Pancake, Winding
from rebco_ai.coils.magnet3d import Magnet3D
from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em3d import Model3D, join_meshes
from rebco_ai.em3d.iron import Iron3D
from rebco_ai.em3d.volume import delaunay_ball
from rebco_ai.materials.bh import BHCurve

H, PITCH, RS, RHO = 4e-3, 0.3e-3, 1e-5, 1e-8
ENDS = [dict(name="in", end="outer", rho=RHO), dict(name="out", end="inner", rho=RHO, ground=True)]


def pancake(z0=0.0, r_in=14e-3, turns=2, terminals=ENDS, **kw):
    return Winding(Pancake(r_in, PITCH, turns, z0=z0), Ohmic(RS), height=H, n_along=12, n_across=2, terminals=terminals, **kw)


def test_two_windings_in_a_magnet_are_the_one_model_of_both():
    """The same sheets as one winding of two paths: mesh, regions and inductance bit for bit; each coil keeps its own
    contact and its terminals, named after it."""
    a, b = pancake(), pancake(z0=6e-3, contact=RHO)
    mag = Magnet(dict(lower=a, upper=b))
    assert isinstance(mag, Magnet3D) and mag.supplies == dict(magnet=["lower", "upper"]) and mag.regions_of == dict(lower=[0], upper=[1])
    m = mag.model()
    both = Winding([Pancake(14e-3, PITCH, 2), Pancake(14e-3, PITCH, 2, z0=6e-3)], Ohmic(RS), height=H, n_along=12, n_across=2)
    for k in ("p", "t", "region"):
        np.testing.assert_array_equal(getattr(m.mesh, k), getattr(both.mesh, k), err_msg=k)
    np.testing.assert_array_equal(mag.path_of_tri, both.path_of_tri)
    np.testing.assert_array_equal(mag.s_tri, both.s_tri)
    assert [c["regions"] for c in m.contacts] == [(1, 1)]  # only the upper coil's turns touch
    assert [e["name"] for e in m.electrodes] == ["lower: in", "lower: out", "upper: in", "upper: out"]
    assert m.circuit_names == ["lower: in", "upper: in"] and mag.inlet == dict(lower="lower: in", upper="upper: in")
    # by hand: the two meshes joined, the contact and the electrodes written out with the triangles counted on
    hand = Model3D(join_meshes([a.mesh, b.mesh], regions="part"), {0: Ohmic(RS), 1: Ohmic(RS)}, contacts=[dict(b.network()[0], regions=(1, 1))],
                   electrodes=a.electrodes() + [dict(e, sheet_triangles=e["sheet_triangles"] + a.mesh.Ne) for e in b.electrodes()])  # fmt: skip
    assert m.N == hand.N
    np.testing.assert_array_equal(m.M, hand.M)
    for ea, eb in zip(m.electrodes, hand.electrodes, strict=True):
        np.testing.assert_array_equal(ea["nodes"], eb["nodes"])
    for k in ("tk", "tl"):
        np.testing.assert_array_equal(m.contacts[0][k], hand.contacts[0][k])


def test_supplies_and_the_currents_into_the_terminals():
    tapped = [dict(name="in", end="outer", rho=RHO), dict(name="tap", end="inner", rho=RHO), dict(name="out", end="outer", rho=RHO, ground=True)]
    a, b = pancake(), pancake(z0=6e-3, terminals=tapped)
    ramp = lambda t: 10.0 * t
    series = Magnet([a, b])
    assert list(series.coils) == ["coil1", "coil2"]
    np.testing.assert_array_equal(series.currents(ramp)(2.0), [20.0, 20.0, 0.0])  # coil1: in; coil2: in, tap
    apart = Magnet([a, b], circuit="separate")
    np.testing.assert_array_equal(apart.currents(lambda t: np.array([1.0, 2.0]) * t)(3.0), [3.0, 6.0, 0.0])
    with pytest.raises(ValueError, match="cannot take a supply's current"):
        Magnet([a, pancake(z0=6e-3, terminals=())]).currents(ramp)
    with pytest.raises(NotSupported, match="no network"):
        apart.network(apart.model())
    with pytest.raises(ValueError, match="no laws, symmetry or sections"):
        Magnet([a, b], symmetry=(1, 0))
    with pytest.raises(ValueError, match="are not the coils"):
        Magnet([a, b], circuit=Network([Branch("A", "a", "0"), R("r", "a", "0", 1.0)]))
    with pytest.raises(ValueError, match="the magnet's"):
        series.model(images=[])


def test_windings_round_a_yoke_in_an_applied_field_and_with_a_transport_current():
    """Two pancakes without terminals round an iron ball, in a field across their axis that rises (a field along it is in the plane of every turn): the run of the
    magnet's model is the run of the model by hand with an iron of the same mesh (the same operations: equal), and
    the ball, which gathers the flux, raises the screening currents' moment (1.46 times that in air; asserted: 1.2).
    Windings with terminals or turn-to-turn contacts take a yoke as well (0.122.51; refused before)."""
    ball = lambda: Iron3D(*delaunay_ball(0.01, n_shells=3), BHCurve.linear(500.0))
    a, b = pancake(terminals=()), pancake(z0=6e-3, terminals=())
    mag = Magnet([a, b], iron=ball())
    m = mag.model()
    assert m.iron is mag.iron
    B = lambda t: np.array([0.05 * t / 0.01, 0.0, 0.0])
    run = lambda mod: mod.run(B, 0.01, record=[0.01], dt_max=1e-3, scheme="euler")[-1]
    out = run(m)
    ref = run(Model3D(join_meshes([a.mesh, b.mesh], regions="part"), {0: Ohmic(RS), 1: Ohmic(RS)}, iron=ball()))
    np.testing.assert_array_equal(out["x"], ref["x"])
    assert out["Q"] == ref["Q"] and out["Wiron"] == ref["Wiron"]
    air = run(Magnet([a, b]).model())
    assert air["Q"] > 0.0 and out["m"][0] / air["m"][0] > 1.2
    # with terminals and turn-to-turn contacts a yoke is taken since 0.122.51: on a ramp of the current the ball
    # raises the voltage (insulated turns: by 5.2 %, measured; turns in contact, which the current crosses: 0.4 %)
    cur = lambda t: np.array([10.0 * min(t / 1e-3, 1.0)])
    for kw, gain in ((dict(), 1.04), (dict(contact=RHO), 1.002)):
        v = []
        for fe in (None, ball()):
            mw = Magnet(pancake(**kw), iron=fe).model()
            r = mw.run(None, 0.5e-3, record=[0.5e-3], dt_max=1e-4, electrode_currents=cur, scheme="euler")[-1]
            v.append(r["electrode_potential"]["coil: in"])
        assert mw.npsi > 0 and mw.iron is not None and r["iron"].converged and gain < v[1] / v[0] < 1.08


def test_two_windings_in_a_network_are_a_transformer():
    """One coil on a voltage source behind a resistor, the other closed on a resistor: the first settles at
    V0 / (R + its own resistance) (to 2 %: it is still rising at the end of the run), and while it rises the second
    carries a current of the other sign, which decays (-0.09 A early, -3e-4 A at the end)."""
    a, b = pancake(), pancake(z0=5e-3)
    V0, Rext = 1e-3, 1e-3
    net = Network([Branch("primary", "a", "0"), R("lead", "a", "s", Rext), V("source", "s", "0", V0), Branch("secondary", "b", "0"), R("load", "b", "0", 1e-4)])
    mag = Magnet(dict(primary=a, secondary=b), circuit=net)
    m = mag.model()
    rows = mag.network(m)
    assert sorted(rows.free) == [0, 1]
    out = m.run(None, 2e-3, record=[2e-5, 2e-3], dt_max=2e-5, network=rows, scheme="euler")
    early, late = out[0]["circuit_current"], out[1]["circuit_current"]
    assert early[1] < 0.0 < early[0] < late[0] and abs(late[1]) < 0.1 * abs(early[1])
    # the coil's own resistance from a run at a prescribed current
    alone = Magnet(a).model()
    r1 = alone.run(None, 2e-3, record=[2e-3], dt_max=2e-4, electrode_currents=lambda t: np.array([1.0 * min(t / 2e-4, 1.0)]), scheme="euler")[-1]
    Rcoil = r1["electrode_potential"]["coil: in"] / 1.0
    assert late[0] == pytest.approx(V0 / (Rext + Rcoil), rel=2e-2)
