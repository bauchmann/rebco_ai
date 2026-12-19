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
