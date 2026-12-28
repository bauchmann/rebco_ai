"""The reduced quench model along the magnet: fronts tracked on a fixed coarse mesh (quench.fronts)."""

import warnings
from pathlib import Path

import numpy as np

from rebco_ai.circuits import Network, R, Winding
from rebco_ai.io.roxie import read_coil
from rebco_ai.quench.along import QuenchAlong
from rebco_ai.quench.fronts import QuenchFronts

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

    - The normal length agrees to 15 % (measured: both 0.300 m; the factor is known to 5 to 10 %).
    - The stretch's ends have moved by the sum of speed x step, exactly: the bookkeeping.
    - The normal length the fields see is the stretch's to 8 % (measured: 0.300 against 0.283 m): the smear over a
      segment keeps the length, but the nodes just inside the stretch's ends are warm and count as normal whole.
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
    assert abs(red[-1]["normal_length"] / (b - a) - 1) < 0.08
    assert [len(p) for p in red[-1]["fronts"]["per"]].count(1) == 1 and sum(len(p) for p in red[-1]["fronts"]["per"]) == 1
    Th = np.nanmax(red[-1]["T_hot"])
    assert abs(Th - full[-1]["T_max"]) < 2.0 and red[-1]["T_all"].max() < Th
    assert red[-1]["unknowns"] == 11 * qr.heat.N


def test_the_hot_spot_is_integrated_on_the_enthalpy():
    """The adiabatic hot spot of a cable at a held 9 kA, from 4.2 K over 0.2 s (to 174 K), in steps of 10 ms, 2 ms
    and 0.25 ms: the three agree within 0.05 K, because the rule runs on the enthalpy and the capacity's rise by three
    orders of magnitude is integrated exactly (measured: 10 ms -0.030 K, 2 ms -0.0012 K from the limit). Until
    0.122.23 the same midpoint rule ran on T and was 12.9 K and 0.66 K low at these two steps (ALGORITHMS dup. 36)."""
    q = QuenchFronts(_sd(_coil()), turn_length=1.0, segments=10, speed_factor=0.65)
    st = q.start(hot=dict(turn=28, T=14.0, length=0.03))
    I, Bm = np.asarray(st["Iw"], float), np.hypot(st["B"][:, 0], st["B"][:, 1])
    end = []
    for dt in (10e-3, 2e-3, 0.25e-3):
        T = st["T_hot"]
        for _ in range(round(0.2 / dt)):
            T = q._hot(T, st["fronts"], st["lines"], I, Bm, dt)
        end.append(float(np.nanmax(T)))
    assert 170.0 < end[2] < 178.0 and abs(end[0] - end[2]) < 0.05 and abs(end[1] - end[2]) < 0.005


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


def test_a_patterned_heater_quenches_section_by_section(tmp_path):
    """A strip on five cables whose steel heats over 0.12 m of every 0.52 m (the LHC dipoles' copper-plated strips),
    9 kA, 1.04 m half-turns, 3 lumps through the insulation, the default mesh: no element longer than a quarter of
    a heated section.

    - The mesh: the ends of the heated sections (0.2, 0.32, 0.72, 0.84 m) are nodes of every line, no element is
      longer than 0.03 m, and the strip's lines may jump at the four ends. With ``segments=4`` it is the coarsest that
      holds the ends.
    - No temperature falls below the bath's (1e-6 K; the integrals are taken at the nodes). With Gauss points and
      ``segments=4`` the plated stretches fell to -1.6 K.
    - Before anything is normal the heat found is the strip's power over the heated share of its length (1e-3).
    - The covered cables turn normal under the heated sections first, two stretches each, centred on them (1 cm).
    - The fronts then run into the plated stretches. Against ``QuenchAlong`` with the adaptive mesh and 6 elements
      through the insulation (175 s; this model 28 s): the first cable is normal at 10.0 against 9.5 to 10 ms, and the
      normal length at 12, 14, 16 and 20 ms is 1.57, 2.63, 3.28, 4.97 against 1.45, 2.37, 3.28, 5.09 m (15 % asked at
      the first two, where a cable igniting one step of 0.5 ms earlier is 5 to 10 %; 5 % at the last two); the quench
      resistance at 20 ms is 0.128 mohm in both (5 %).
    - The page in three dimensions holds what it shows: a temperature and a normal share per time, half-turn and
      node, and the strip's temperature on both sides of every node."""
    import base64
    import json
    import re

    from rebco_ai.post.roxie_view import write_quench_3d_viewer

    coil = _coil()
    pat = (0.12, 0.52, 0.2)
    q = QuenchFronts(_sd(coil, Rd=1e-5), turn_length=1.04, order=None, lumps=3, speed_factor=0.65,
                     heaters=[dict(turns=[40, 41, 42, 43, 44], face="outer", insulation=0.2e-3, P0=7e5, tau=0.0385, t_fire=0.0, pattern=pat)])  # fmt: skip
    ends = np.array([0.2, 0.32, 0.72, 0.84])
    assert np.abs(q._zn[:, None] - ends).min(axis=0).max() < 1e-12 and np.diff(q._zn).max() < 0.0301 and q._zn[0] == 0.0 and q._zn[-1] == 1.04
    coarse = QuenchFronts(_sd(coil, Rd=1e-5), turn_length=1.04, order=None, segments=4, lumps=3, heaters=[dict(turns=[40, 41], face="outer", insulation=0.2e-3, P0=7e5, tau=0.0385, t_fire=0.0, pattern=pat)])
    assert np.allclose(coarse._zn, [0.0, 0.2, 0.32, 0.52, 0.72, 0.84, 1.04])
    st = q.start(0.0)
    m0, strip = st["lines"]["mesh"], int(q._heater_lines[0][2])
    assert np.allclose(m0.a[(m0.line == strip) & m0.brk], ends) and not m0.brk[m0.line == 0].any()
    out, first, low, length = [st], None, np.inf, {}
    for t in np.arange(0.5e-3, 20.01e-3, 0.5e-3):
        st = q.run([st["t"], t], state=st)[-1]
        out.append(st)
        low, length[round(1e3 * t, 1)] = min(low, st["lines"]["coef"].min()), st["normal_length"]
        if first is None and st["normal_length"] > 0:
            first = st
        if first is None:
            E = q.heaters[0]["width"] * 7e5 * 0.0385 * (1 - np.exp(-t / 0.0385)) * 0.24
            assert abs(st["E_heaters"] / E - 1) < 1e-3 and abs(st["H"] / E - 1) < 1e-3
    assert low > q.T0 - 1e-6
    assert 9e-3 < first["t"] < 11e-3
    lit = [c for c in range(q.nc) if len(first["fronts"]["per"][c])]
    assert sorted(lit) == sorted(int(q._of_coil[k]) for k in (40, 41, 42, 43, 44))
    for c in lit:
        mids = [0.5 * (a + b) for a, b, _, _ in first["fronts"]["per"][c]]
        assert len(mids) == 2 and abs(mids[0] - 0.26) < 0.01 and abs(mids[1] - 0.78) < 0.01
    for t, full, tol in ((12.0, 1.45, 0.15), (14.0, 2.37, 0.15), (16.0, 3.28, 0.05), (20.0, 5.09, 0.05)):
        assert abs(length[t] / full - 1) < tol, (t, length[t], full)
    assert abs(st["R_quench"][0] / 1.283e-4 - 1) < 0.05

    page = write_quench_3d_viewer(q, out, tmp_path / "quench3d.html", title="a patterned heater", max_frames=10)
    d = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page.read_text(encoding="utf-8"), re.DOTALL).group(1))
    nf, nz = len(d["t"]), len(d["z"])
    assert nf == 10 and nz == len(q._zn) and len(d["cables"]) == q.nc == 88 and [x["label"] for x in d["quantities"]] == ["Temperature", "Normal share"]
    T = np.frombuffer(base64.b64decode(d["quantities"][0]["data"]), "<u2").reshape(nf, q.nc, nz) * 0.02
    w = np.frombuffer(base64.b64decode(d["quantities"][1]["data"]), "u1").reshape(nf, q.nc, nz) / 255.0
    c = lit[2]
    zn, zm = q._zn, 0.5 * (q._zn[1:] + q._zn[:-1])
    on, hot, cold = (zn > 0.199) & (zn < 0.321), (zm > 0.2) & (zm < 0.32), (zm > 0.05) & (zm < 0.15)
    assert abs(T[0] - q.T0).max() < 0.02 and T[-1, c, on].min() > 15.0 and w[-1, c, on].min() > 0.99 and w[0].max() == 0.0
    hd = d["heaters"][0]
    Th = np.frombuffer(base64.b64decode(hd["data"]), "<u2").reshape(nf, 5, nz - 1, 2) * 0.02
    assert len(hd["pieces"]) == 5 and hd["pattern"] == list(pat) and Th[-1][:, hot].min() > 100.0 and Th[-1][:, cold].max() < 20.0  # heated; and plated, warmed only by the cable under it
    assert [x["label"] for x in d["curves"]][:2] == ["Current", "Hot spot"] and len(d["curves"][0]["y"]) == nf


def test_one_period_of_a_pattern_repeated():
    """``repeat``: one period of a heater strip's pattern, its ends symmetry planes, counted as many times as it
    repeats along the half-turn. Two periods modelled (1.04 m) against one counted twice (0.52 m, repeat 2), 9 kA,
    half-turns not joined: the heater energy is the same (1e-3), and the quench resistance, the normal length and
    the heat agree to 1 % at 14 ms (measured: 1e-4 or less), with half the unknowns. (With elements of 0.12 and
    0.2 m they differed by 2 % with Gauss points and by 10 % with the integrals at the nodes: where two fronts
    meet in the longer model, one meets its mirror plane in the shorter, and the coarse mesh treats the two
    differently.)"""
    coil = _coil()
    res = []
    for L, rep in ((1.04, 1.0), (0.52, 2.0)):
        q = QuenchFronts(_sd(coil, Rd=1e-5), turn_length=L, repeat=rep, order=None, lumps=3, speed_factor=0.65,
                         heaters=[dict(turns=[40, 41, 42, 43, 44], face="outer", insulation=0.2e-3, P0=7e5, tau=0.0385, t_fire=0.0, pattern=(0.12, 0.52, 0.2))])  # fmt: skip
        st = q.run(np.arange(0.0, 14.01e-3, 0.5e-3))[-1]
        res.append((st["R_quench"][0], st["normal_length"], st["H"], st["E_heaters"], st["unknowns"]))
    a, b = np.array(res)
    assert a[0] > 5e-5 and np.abs(b[:3] / a[:3] - 1).max() < 0.01 and abs(b[3] / a[3] - 1) < 1e-3 and b[4] < 0.6 * a[4]
