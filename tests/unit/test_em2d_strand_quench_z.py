"""A quench that travels along the magnet (``em2d.strand_quench_z.QuenchAlong``): the cross-section's quench model with
every node of its heat model a line along z on an h-p mesh of its own."""

import warnings
from pathlib import Path

import numpy as np

from rebco_ai.circuits import Network, R, Winding
from rebco_ai.em2d.strand_quench import StrandQuench
from rebco_ai.em2d.strand_quench_z import QuenchAlong
from rebco_ai.roxie import read_coil

DATA = Path(__file__).parent / "data" / "roxie"


def _coil():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")


def _net(I0=9000.0):
    return Network([Winding("magnet", "a", "0", I0), R("crowbar", "0", "a", 1e-5)])


def test_uniform_along_z_it_is_the_cross_section_model():
    """Heaters on five cables of the invented coil at 9 kA, the half-turns not joined at their ends: nothing varies
    along z, every line keeps its one element, and up to the onset of the quench the heat taken up, the heaters'
    and the cables' temperatures are those of ``StrandQuench`` (1e-3, 1e-3 and 0.03 K asked; the cables' differ by
    the consistent capacity along z against the lumped one of the cross-section and by the time steps).
    After the onset the two differ by their time integration: at 30 ms the cross-section model with these 16
    steps has R = 0.238 mohm and H = 404 J/m, with 256 steps 0.265 and 423, the lines (which choose their own steps
    inside each) 0.277 and 428. Not asserted: it takes a minute."""
    coil = _coil()
    kw = dict(heaters=[dict(turns=[2, 3, 4, 5, 6], face="outer", insulation=0.2e-3, P0=7e5, tau=0.0385, t_fire=0.0)])
    times = np.r_[0, np.geomspace(1e-4, 0.03, 16)][:13]
    a = StrandQuench(coil.dynamics(_net(), length=1.0, strands=(1, 6)), **kw).run(times)[-1]
    qz = QuenchAlong(coil.dynamics(_net(), length=1.0, strands=(1, 6)), order=None, **kw)
    b = qz.run(times)[-1]
    assert b["unknowns"] == 2 * qz.heat.N and b["lines"]["mesh"].p.max() == 1
    assert abs(b["H"] / a["H"] - 1) < 1e-3 and abs(b["T_heaters"][0] / a["T_heaters"][0] - 1) < 1e-3
    assert np.abs(b["T_mean"] - a["T"]).max() < 0.03 and a["R_quench"][0] == b["R_quench"][0] == 0.0
    assert abs(b["E_heaters"] / a["E_heaters"] - 1) < 1e-12


def test_a_quench_spreads_along_its_cable_and_round_the_ends(tmp_path):
    """20 mm of one cable at 12 K, 9 kA, half-turns of 0.3 m. The normal zone grows at a steady 54 m/s (two fronts;
    each millisecond's growth within 20 % of the mean), in that cable alone until the fronts reach its ends at about
    5 ms; then it is in the two half-turns the current passes before and after it, and in no other. With the
    half-turns not joined it stays in the one cable, whose 0.3 m are then all normal. The heat taken up is the Joule
    heat (the integral of R I^2 over the states, 2 %: the trapezoid over millisecond states). The unknowns stay
    within 2.5 times those of the start (2.0 measured, as the fronts pass the ends), of which most are the two per line of the 680 lines where nothing happens:
    the mesh is fine where the fronts are and nowhere else (shortest element under 6 mm, longest the whole line).
    The page of the run has the normal zone's length, the hottest cable's temperature along z and the energy
    balance, whose sum stays within 1e-3 of the field's energy at the start."""
    import json
    import re

    from rebco_ai.roxie import write_transient_viewer

    coil = _coil()
    order, _ = coil.electrical_order()
    k = int(np.flatnonzero(order == 4)[0])
    for joined in (True, False):
        qz = QuenchAlong(coil.dynamics(_net(), length=0.3, strands=(1, 6)), turn_length=0.3, order="coil" if joined else None, atol=0.2, rtol=0.05)
        st = qz.start(0.0, hot=dict(turn=4, T=12.0, length=0.02))
        out = [st]
        for t in np.linspace(0, 0.007, 8)[1:]:
            out.append(qz.run([out[-1]["t"], t], state=out[-1])[-1])
        n = np.array([o["normal_length"] for o in out])
        grow = np.diff(n[:5])
        assert 0.045 < grow.mean() < 0.065 and np.abs(grow / grow.mean() - 1).max() < 0.2
        assert all(np.flatnonzero(o["T"] > 8.0).tolist() == [4] for o in out[:5])
        hot = set(np.flatnonzero(out[-1]["T"] > 8.0).tolist())
        assert hot == ({4, int(order[k - 1]), int(order[k + 1])} if joined else {4})
        assert joined or abs(n[-1] - 0.3) < 1e-3
        P = np.array([0.3 * o["P_joule"].sum() for o in out])
        E = float((0.5 * (P[1:] + P[:-1]) * np.diff([o["t"] for o in out])).sum())
        assert abs((out[-1]["H"] - out[0]["H"]) / E - 1) < 0.02
        m = out[4]["lines"]["mesh"]
        assert max(o["unknowns"] for o in out) < 2.5 * out[0]["unknowns"] and (m.b - m.a).min() < 6e-3 and (m.b - m.a).max() == 0.3
        if joined:
            page = write_transient_viewer(qz, out, tmp_path / "z.html", shares=()).read_text()
            f = json.loads(re.search(r"const D = (\{.*?\});\n", page, re.DOTALL).group(1))["frames"]
            by = {c["name"]: c for c in f["curves"]}
            assert {"Normal zone, all cables", "Sum (should stay)", "Field of the coil", "Heat in the coil"} <= set(by)
            assert sum(c["group"] == "Temperature along the hottest cable" for c in f["curves"]) == 7 and max(by["t = 7.0 ms"]["y"]) > 20.0
            tot, W0 = np.array(by["Sum (should stay)"]["y"]), by["Field of the coil"]["y"][0]
            assert np.abs(tot - tot[0]).max() < 1e-3 * W0


def test_a_heater_strip_that_heats_in_sections():
    """A strip on five cables whose steel heats over 0.12 m of every 0.52 m (the copper-plated pattern of the LHC
    dipoles' strips), no current, 12 ms. The strip's lines and those through its insulation conduct nothing along z
    and jump at the sections' ends: the strip is at 134 K in a heated section and at the coil's 4.2 K between
    (0.2 K asked), with a breakpoint at every end from the start. The pulse's energy is the strip's power over the
    heated share of its length (0.12 / 0.52; 1e-3) and is found as heat (1e-3). The cables under a heated section
    are warmer than between two (6.8 K against 4.3 K here): the scheme refines their lines for it, which it did not
    while each line was corrected with its neighbours held (the four lines of a cable then looked uniform, and the
    whole cable quenched at once, 6 ms late, in place of section by section)."""
    coil = _coil()
    pat = (0.12, 0.52, 0.2)
    qz = QuenchAlong(coil.dynamics(_net(0.0), length=1.0, strands=(1, 6)), turn_length=1.04, order=None, atol=0.2, rtol=0.05,
                     heaters=[dict(turns=[2, 3, 4, 5, 6], face="outer", insulation=0.2e-3, P0=7e5, tau=0.0385, t_fire=0.0, pattern=pat)])  # fmt: skip
    st = qz.start(0.0)
    m0, strip = st["lines"]["mesh"], int(qz.heaters[0]["nodes"][2, 0])
    ends = m0.a[(m0.line == strip) & m0.brk]
    assert np.allclose(ends, [0.2, 0.32, 0.72, 0.84]) and st["unknowns"] > 2 * qz.heat.N
    st = qz.run([0.0, 1e-3, 4e-3, 8e-3, 12e-3], state=st)[-1]
    m, c = st["lines"]["mesh"], st["lines"]["coef"]
    Ts = m.eval(c, np.full(4, strip), np.array([0.1, 0.26, 0.5, 0.78]))
    assert np.abs(Ts[[1, 3]] - Ts[1]).max() < 0.2 and 120.0 < Ts[1] < 150.0 and np.abs(Ts[[0, 2]] - qz.T0).max() < 0.2
    E = 1.04 * qz.heaters[0]["width"] * 7e5 * 0.0385 * (1 - np.exp(-0.012 / 0.0385)) * 0.24 / 1.04
    assert abs(1.0 * st["E_heaters"] / E - 1) < 1e-3 and abs(st["H"] / E - 1) < 1e-3
    Tc = m.eval(c, np.full(4, 16), np.array([0.1, 0.26, 0.5, 0.78]))  # a corner of the middle cable
    assert Tc[1] - Tc[0] > 1.5 and Tc[3] - Tc[2] > 1.5 and (m.line == 16).sum() > 8


def test_the_field_model_may_keep_its_symmetry_and_its_yoke():
    """The heat model holds every half-turn; the strand model may hold the symmetric part only, each cable taking
    field, current and coupling loss from its twin there, and the twin's magnetisation the mean temperature of its
    copies. A spot in one cable of the invented coil, 4 ms: with a quarter of the turns and three images the
    normal zone and the heat are those of the model with every turn (3 % asked; 1.7 % at 4 ms, 0.6 % at 7 ms: what differs is
    that mean), in the same single cable, which is one of 88 and not mirrored into its images. In the yoke the
    peak field is 5.2 T against 3.9 T and the normal zone grows faster (by more than a fifth)."""
    import pytest

    pytest.importorskip("gmsh")
    from rebco_ai.roxie.read import _dynamics

    coil = _coil()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = coil.with_iron(DATA / "yoke.iron", DATA / "yoke.bhdata", h=6e-3, per_element=4, half_circles="in")
    kw = dict(length=0.3, strands=(1, 6), pc=True)
    res = {}
    for name, sd in (("whole", coil.dynamics(_net(), **kw)), ("images", _dynamics(coil, m.turns, m.images, _net(), **kw)), ("yoke", m.dynamics(_net(), **kw))):
        qz = QuenchAlong(sd, turn_length=0.3, atol=0.2, rtol=0.05)
        st = qz.start(0.0, hot=dict(turn=4, T=12.0, length=0.02))
        Bmax = np.hypot(*st["B"].T).max()
        for t in np.linspace(0, 0.004, 5)[1:]:
            st = qz.run([st["t"], t], state=st)[-1]
        assert qz.nc == 88 and np.flatnonzero(st["T_all"] > 8.0).tolist() == [4]
        res[name] = (st["normal_length"], st["H"], Bmax, len(sd.turns))
    assert res["whole"][3] == 88 and res["images"][3] == res["yoke"][3] == 22
    assert abs(res["images"][0] / res["whole"][0] - 1) < 0.03 and abs(res["images"][1] / res["whole"][1] - 1) < 0.03
    assert res["yoke"][2] > 1.3 * res["whole"][2] and res["yoke"][0] > 1.2 * res["whole"][0]


def test_the_block_per_cable_solver_gives_the_same_quench():
    """Newton's linear systems by GMRES with one block per cable (its four lines solved together along z, every other
    line alone, the couplings between blocks iterated) against the whole matrix factorised: the same spot on the
    invented coil after 3 ms, normal zone, heat and hot spot to 1e-3 (the two solvers stop at different residuals,
    and one refinement decision in two thousand unknowns then falls the other way; where the meshes stay the same
    the results agree to all printed digits), with no factorisation of the whole matrix in more than nine solves
    of ten."""
    coil = _coil()
    res = []
    for blocks in (True, False):
        qz = QuenchAlong(coil.dynamics(_net(), length=0.3, strands=(1, 6)), turn_length=0.3, atol=0.2, rtol=0.05, block_solver=blocks)
        st = qz.start(0.0, hot=dict(turn=4, T=12.0, length=0.02))
        for t in (1e-3, 2e-3, 3e-3):
            st = qz.run([st["t"], t], state=st)[-1]
        res.append((st["normal_length"], st["H"], st["T_max"], st["unknowns"]))
        if blocks:
            n = qz.lines.stats
            assert n["block_lu"] > 10 and n.get("lu", 0) < 0.1 * n["block_lu"] + 2
    assert abs(res[0][3] / res[1][3] - 1) < 0.02 and np.allclose(res[0][:3], res[1][:3], rtol=1e-3, atol=0)


def test_the_heat_decides_the_step_through_an_ignition():
    """The lines' time step controlled by the error of the enthalpy (against the heat it takes to warm by 20 K;
    the quench model's default) against the error of the temperature, on a spot that spreads for 6 ms and ignites
    its neighbours: fewer line steps (under three quarters: a cable that runs away from 7 K has almost no heat
    capacity, and an error of a kelvin there is an error of the heat that is lost in what follows), the same
    normal zone, heat and resistance to 1 %. On a 3 m cable over 30 ms: 109 steps against 219, the normal zone
    5.076 m against 5.059 m (tight-tolerance reference 5.065 m)."""
    coil = _coil()
    res = {}
    for name, lines in (("heat", {}), ("temperature", dict(T_heat=None))):
        qz = QuenchAlong(coil.dynamics(_net(), length=1.0, strands=(1, 6)), turn_length=1.0, order=None, lines=lines)
        st = qz.start(0.0, hot=dict(turn=4, T=12.0, length=0.02))
        for t in (2e-3, 4e-3, 6e-3):
            st = qz.run([st["t"], t], state=st)[-1]
        res[name] = (qz.lines.stats["steps"], st["normal_length"], st["H"], st["R_quench"][0])
    assert res["heat"][0] < 0.75 * res["temperature"][0]
    assert np.allclose(res["heat"][1:], res["temperature"][1:], rtol=0.01, atol=0)

