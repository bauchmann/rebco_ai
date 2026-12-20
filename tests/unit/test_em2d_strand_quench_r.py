"""The reduced quench model along the magnet: fronts tracked on a fixed coarse mesh (em2d.strand_quench_r)."""

import warnings
from pathlib import Path

import numpy as np

from rebco_ai.circuits import Network, R, Winding
from rebco_ai.em2d.strand_quench_r import QuenchFronts
from rebco_ai.em2d.strand_quench_z import QuenchAlong
from rebco_ai.roxie import read_coil

DATA = Path(__file__).parent / "data" / "roxie"


def _coil():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")


def _sd(coil, I=9000.0, Rd=0.02):
    return coil.dynamics(Network([Winding("magnet", "a", "0", I), R("dump", "0", "a", Rd)]), length=1.0, strands=(1, 6))


def test_a_tracked_front_against_the_resolved_one():
    """A 3 cm normal spot in a cable of the invented coil at 9 kA, 1 m half-turns on a 20 mohm dump, 6 ms. The reduced
    model has 10 linear elements per line and a front speed of 0.65 of the adiabatic formula (the factor that small
    runs of the full model gave for this conductor, 0.55 to 0.76; QUENCH_REDUCED_MODEL.md 3b); the full model
    resolves the front by h-p adaptivity.

    - The normal length agrees to 15 % (measured: 0.294 against 0.300 m; the factor is known to 5 to 10 %).
    - The stretch's ends have moved by the sum of speed x step, exactly: the bookkeeping.
    - The normal length the fields see is the stretch's to 5 % (measured: 0.294 against 0.283 m): the smear over a
      segment keeps the length, the coarse quadrature of its two kinks does not quite.
    - The guard ahead of a front holds: one cable only is normal. Without it the coarse temperature ahead of the
      front, an interpolation between a hot and a cold node, lights the next segment in every step (the first form
      of this model ran at 200 m/s that way).
    - The hot spot (the adiabatic integral) is within 2 K of the full model's (measured: 22.2 against 22.5 K); the
      coarse temperature is below it."""
    coil = _coil()
    times = np.arange(0.0, 6.01e-3, 0.5e-3)
    hot = dict(turn=28, T=14.0, length=0.03)
    qr = QuenchFronts(_sd(coil), turn_length=1.0, segments=10, speed_factor=0.65)
    red = qr.run(times, hot=hot)
    full = QuenchAlong(_sd(coil), turn_length=1.0).run(times, hot=hot)
    a, b = red[-1]["fronts"]["per"][28][0][:2]
    assert abs(red[-1]["normal_length"] / full[-1]["normal_length"] - 1) < 0.15
    grown = sum(s["fronts"]["per"][28][0][3] * 0.5e-3 for s in red[:-1])
    assert abs((b - 0.515) - grown) < 1e-9 and abs((0.485 - a) - grown) < 1e-9
    assert abs(red[-1]["normal_length"] / (b - a) - 1) < 0.05
    assert [len(p) for p in red[-1]["fronts"]["per"]].count(1) == 1 and sum(len(p) for p in red[-1]["fronts"]["per"]) == 1
    Th = np.nanmax(red[-1]["T_hot"])
    assert abs(Th - full[-1]["T_max"]) < 2.0 and red[-1]["T_all"].max() < Th
    assert red[-1]["unknowns"] == 11 * qr.heat.N


def test_the_speed_factor_and_the_joints():
    """Twice the speed factor, twice the growth of the stretch (to 5 %: the current is nearly the same in 3 ms). And
    with the half-turns joined in the coil's electrical order a front that reaches a cable's end goes on in the next
    half-turn: from a spot 5 cm from the end, the neighbour in the order has a stretch at its joined end after 4 ms."""
    coil = _coil()
    hot = dict(turn=28, T=14.0, length=0.03)
    times = np.arange(0.0, 3.01e-3, 0.5e-3)
    grow = []
    for f in (0.5, 1.0):
        s = QuenchFronts(_sd(coil), turn_length=1.0, segments=10, speed_factor=f, order=None).run(times, hot=hot)[-1]
        a, b = s["fronts"]["per"][28][0][:2]
        grow.append(b - a - 0.03)
    assert abs(grow[1] / grow[0] / 2 - 1) < 0.05
    q = QuenchFronts(_sd(coil), turn_length=1.0, segments=10, speed_factor=0.65)
    s = q.run(np.arange(0.0, 4.01e-3, 0.5e-3), hot=dict(turn=28, T=14.0, length=0.03, z=0.95))[-1]
    o, end = q._joined[(28, 1)]
    assert len(s["fronts"]["per"][o]) == 1
    a, b = s["fronts"]["per"][o][0][:2]
    assert (a == 0.0) if end == 0 else (b == 1.0)


def _delay(coil, kind, t_end=13e-3, dt=0.25e-3, **kw):
    """ms until the neighbours of a cable that is normal over all its length ("tt"), or the cables under a heater
    fired at 0, carry Joule heat; the model, and its last state."""
    heaters = [dict(turns=[40, 41, 42, 43, 44], face="outer", insulation=0.2e-3, P0=7e5, tau=0.0385)] if kind == "heater" else []
    q = QuenchFronts(_sd(coil, Rd=1e-5), turn_length=1.0, segments=2, order=None, speed_factor=0.65, heaters=heaters, **kw)
    st = q.start(0.0, hot=None if kind == "heater" else dict(turn=28, length=2.0))
    for t in np.arange(dt, t_end, dt):
        st = q.run([st["t"], t], state=st)[-1]
        if (st["P_joule"] > 0).sum() >= (5 if kind == "heater" else 3):
            return 1e3 * t, q, st
    return np.inf, q, st


def test_the_lumped_cross_section_against_the_resolved_insulation():
    """Uniform along z, 9 kA: the delay through the insulation with the reduced cross-section (one line per cable,
    lumps through each layer) against ``QuenchAlong``'s with 12 elements through the insulation (converged to
    about 2 %; QUENCH_REDUCED_MODEL.md 3c), read on a grid of 0.25 ms.

    - Turn to turn (a cable normal over all its length, its two neighbours ignite): 3 lumps within 4 % (measured:
      10.5 against 10.5 ms; a grid step is 2.4 %), with 948 unknowns against 6072.
    - Under a heater (70 W/cm2 behind 0.2 mm): 3 lumps within 10 % (measured: 9.5 against 10.25 ms: the strip is
      at 100 K and more and the polyimide's conductivity changes tenfold through the sheet).
    - One conductance without a lump is far early (measured: 6.0 ms turn to turn): the sheet's diffusion time is
      what the lumps are for.
    - One lump is 25 % early under the heater (7.5 ms); with the conductance factor 0.68 it is within 5 % (the
      factor that small runs calibrate; here set by hand for this current and power).
    - One line per cable and strip, and one per lump: the unknowns are 3 per line on 2 elements."""
    coil = _coil()
    t12, q12, _ = _delay(coil, "tt", n_layer=12)
    t3, q3, s3 = _delay(coil, "tt", lumps=3)
    t0, _, _ = _delay(coil, "tt", lumps=0)
    assert abs(t3 / t12 - 1) < 0.04 and t0 < 0.7 * t12
    pairs = len(q3._pairs)
    assert q3.lines.n_lines == q3.nc + 3 * pairs and s3["unknowns"] == 3 * q3.lines.n_lines < 0.2 * 3 * q12.lines.n_lines
    h12, _, _ = _delay(coil, "heater", n_layer=12)
    h3, qh, _ = _delay(coil, "heater", lumps=3)
    h1, _, _ = _delay(coil, "heater", lumps=1)
    hf, _, _ = _delay(coil, "heater", lumps=1, conductance_factor={"heater to coil": 0.68})
    assert abs(h3 / h12 - 1) < 0.10 and h1 < 0.8 * h12 and abs(hf / h12 - 1) < 0.05
    assert qh.lines.n_lines == qh.nc + 5 + 3 * len(qh._pairs)


def test_the_lumped_cross_section_keeps_the_heat():
    """Before anything is normal, the heat in the lumped cross-section (cables, lumps and strips) is what the
    heater has put in: to 1e-3 after 5 ms (the coupling losses of a current that hardly changes are nothing;
    measured: 2e-5). And a conductance factor given as a function gets the pairs' cables, current, field, heat
    input and the strip's power, and steps as the number it returns."""
    coil = _coil()
    _, _, st = _delay(coil, "heater", t_end=5.1e-3, dt=1e-3, lumps=1)
    assert st["E_heaters"] > 1.0 and abs(st["H"] / st["E_heaters"] - 1) < 1e-3
    seen = {}

    def factor(x):
        seen.update(x)
        return np.full(len(x["a"]), 0.68)

    _, _, sf = _delay(coil, "heater", t_end=5.1e-3, dt=1e-3, lumps=1, conductance_factor={"heater to coil": factor})
    _, _, sn = _delay(coil, "heater", t_end=5.1e-3, dt=1e-3, lumps=1, conductance_factor={"heater to coil": 0.68})
    assert set(seen) == {"a", "b", "I", "B", "loss", "power", "P0"}
    assert sorted(np.maximum(seen["a"], seen["b"]).tolist()) == [40, 41, 42, 43, 44] and np.all(np.minimum(seen["a"], seen["b"]) == -1)
    assert np.allclose(seen["I"], 9000.0, rtol=1e-3) and np.all(seen["P0"] == 7e5) and np.all((seen["power"] > 0.8 * 7e5) & (seen["power"] < 7e5))
    np.testing.assert_allclose(sf["T_heaters"], sn["T_heaters"], rtol=2e-3)
