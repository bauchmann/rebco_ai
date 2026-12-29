"""A ROXIE input's coil as coupled strands (``Coil.dynamics``, ``Magnet.dynamics``): symmetry, and the yoke in
the loop (``em2d.strands.IronCoupling``) on the invented magnet of ``test_roxie_iron``."""

import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("roxieapi")
from rebco_ai.coils.coil import _dynamics, _symmetric_part
from rebco_ai.io.roxie import read_coil

DATA = Path(__file__).parent / "data" / "roxie"
KW = dict(tau=0.01, twist_pitch=0.1, Rc=50e-6, Ra=10e-6)


def ramp(t):
    return min(t, 1.0)


@pytest.fixture(scope="module")
def coil():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")


def test_a_quadrant_with_images_is_the_whole_coil(coil):
    """2112 strands against 528 and their images, in a ramp, 10 steps. Interfilament loss: equal (1e-5 asked, 4e-7
    measured: the dense solves). Interstrand loss: 0.5 % apart, 1 % asked, and that is physics, not error: the mirror
    image of a cable is twisted the other way, and a real coil's cables are all twisted the same way. With the twist's
    handedness averaged out of T the two agree to rounding (checked when this was written)."""
    ts = np.linspace(0, 1, 11)
    quad, im = _symmetric_part(coil)
    assert 4 * len(quad) == len(coil.turns)
    for reduced, tol in ((True, 0.01), (False, 0.01)):
        a = coil.dynamics(ramp, reduced=reduced, **KW).run(ts)[-1]
        b = _dynamics(coil, quad, im, ramp, reduced=reduced, **KW).run(ts)[-1]
        assert abs(4 * b["P_if"].sum() / a["P_if"].sum() - 1) < 1e-5
        assert abs(4 * b["P_is"].sum() / a["P_is"].sum() - 1) < tol
        assert a["P_is"].sum() > 0.5 * a["P_if"].sum()  # both matter in this case


def test_the_yoke_in_the_loop(coil):
    """Without coupling currents the stepped state is the static magnet's (the same iron solve: rounding). With them, the
    yoke's linearised answer to a change of the strands' moments and currents against a centred difference of its
    nonlinear solve, the change 1 % of the state: 1e-2 asked (4e-4 measured; the factorisation is the last Newton
    iteration's, not the converged state's)."""
    pytest.importorskip("gmsh")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = coil.with_iron(DATA / "yoke.iron", DATA / "yoke.bhdata", h=6e-3, per_element=4, half_circles="in")
    sd = m.dynamics(ramp, rtol=1e-9)
    st = sd.run([0.0, 1.0])[-1]
    B = m.reaction(sd.ops.xy)
    ref = np.c_[B[0], B[1]] + sd.ops.B_of_i(sd.currents0)
    assert np.abs(st["B"] - ref).max() < 1e-9 * np.abs(ref).max()
    sd = m.dynamics(ramp, rtol=1e-8, **KW)
    st = sd.run(np.linspace(0, 1, 6))[-1]
    assert sd.stats["gmres_fail"] == 0 and st["P_if"].sum() > 0 and st["P_is"].sum() > 0
    ic, rng = sd.iron, np.random.default_rng(0)
    mm, ii = st["m_if"], st["i"]
    dm, di = 1e-2 * np.abs(mm).max() * rng.normal(size=mm.shape), 1e-2 * np.abs(ii).max() * rng.normal(size=ii.shape)
    ic.solve(1.0, mm, ii)
    aged, _ = ic.tangent(dm, di)  # from the factorisation the iron has kept through the run
    ic.refresh()
    tB, tA = ic.tangent(dm, di)
    (B1, A1), (B2, A2) = ic.solve(1.0, mm + dm, ii + di), ic.solve(1.0, mm - dm, ii - di)
    assert np.abs(tB - 0.5 * (B1 - B2)).max() < 1e-2 * np.abs(tB).max()
    # the kept factorisation is only the preconditioner of the iron's own solves and the quasi-tangent of the strands'
    # Newton: within 15 % here (5 % measured), which costs iterations, not accuracy
    assert np.abs(aged - tB).max() < 0.15 * np.abs(tB).max()
    assert ic.chord > 5 * ic.full  # the iron is corrected with the factorisation it has; its own damped Newton is the exception
    # the corrected iron is the converged iron: against its own solve from a cold start, factorised at every step.
    # 1e-10 of the largest potential, the Newton tolerance (6e-13 measured; 2.5e-9 until 0.122.33, when a residual
    # floor of 1e-12 of the sources' scale stopped the correction early: the iron's rows are scaled by its reluctivity)
    ic.solve(1.0, mm, ii)
    A = ic.state["A"].copy()
    ic.iron.stale = 0
    ref = ic.iron.solve(1.0 * ic.K0, A_ext_coll=ic.Cm @ mm.ravel() + ic.Ci @ ii)
    assert ref["converged"] and np.abs(A - ref["A"]).max() < 1e-10 * np.abs(ref["A"]).max()
    assert np.abs(tA - 0.5 * (A1 - A2)).max() < 1e-2 * np.abs(tA).max()


def test_fewer_points_than_strands_keep_losses_and_inductance(coil):
    """The invented coil with every strand, and with 1 x 4 points per cable, in a ramp with all three effects. Losses
    of each kind within 3 %, the inductance per metre from the flux linkage within 0.5 % (with the cells' own
    inductance in place of the strands'). A model with cells much
    wider than the cable is thick is refused."""
    from rebco_ai.io.roxie import RoxieNotSupported

    quad, im = _symmetric_part(coil)
    ts = np.linspace(0, 1, 21)
    res = {}
    for name, st in (("all", None), ("few", (1, 4))):
        sd = _dynamics(coil, quad, im, ramp, strands=st, pc=True, **KW)
        out = sd.run(ts, order=2)
        L = (sd.linkage(out[-1]) - sd.linkage(out[10])) / (0.5 * sd.I0)
        res[name] = (out[-1]["E_if"], out[-1]["E_is"], out[-1]["E_pc"], L, sd)
    for k in range(3):
        assert abs(res["few"][k] / res["all"][k] - 1) < 0.03
    assert abs(res["few"][3] / res["all"][3] - 1) < 5e-3 and res["all"][3] > 0
    with pytest.raises(RoxieNotSupported):
        _dynamics(coil, quad, im, ramp, strands=(1, 1), **KW)


def test_few_points_per_cable_in_a_fast_transient(coil):
    """A ramp in 20 ms with an interfilament time constant of 2 ms, second order, 40 steps: where the points of a
    reduced model acted on each other as point dipoles, 1 x 4 points per cable blew up in a discharge through a
    resistor, kept here as the reason for the cells: the current grows about sixfold a step, 5 kA to 5.4 MA in 12
    steps, the same to 2e-7 when the start is changed by as much. (Newton gives up near step 38, at 1e25 A, but when is
    round-off's choice: a CI runner went through all 40 steps, so the growth is asked for and not the failure.) As
    uniformly magnetised cells they run: the current is every strand's to 3e-4, and the interfilament loss that of
    every strand within 2 % for 1 x 4 (1.3 % measured) and 6 % for 1 x 2 points (5.4 %). A quadrant of cells with
    its images is the whole coil of cells (1e-6: the dense solves), which is the test of the mirrored cells."""
    quad, im = _symmetric_part(coil)
    fast = lambda t: min(t / 0.02, 1.0)
    ts = np.linspace(0, 0.02, 41)
    E = {}
    for st in (None, (1, 4), (1, 2)):
        E[st] = _dynamics(coil, quad, im, fast, strands=st, tau=2e-3).run(ts, order=2)[-1]["E_if"].sum()
    assert abs(E[(1, 4)] / E[None] - 1) < 0.02 and abs(E[(1, 2)] / E[None] - 1) < 0.06
    whole = coil.dynamics(fast, strands=(1, 4), tau=2e-3).run(ts, order=2)[-1]["E_if"].sum()
    assert abs(4 * E[(1, 4)] / whole - 1) < 1e-6
    from rebco_ai.em2d.strands import Circuit

    dump = lambda **kw: coil.dynamics(Circuit(2.0, R=0.05, I_start=5000.0), strands=(1, 4), tau=2e-3, **kw)
    assert abs(dump().run(ts, order=2)[-1]["I"] / 3130.0 - 1) < 1e-3  # every strand: 3129.998 A (20 s, not run here)
    assert dump(cells=False).run(ts[:13], order=2)[-1]["I"] > 100 * 5000.0  # 1074 times measured


def test_network_with_the_field_model():
    """The windings of a network as unknowns of the field step. Without magnetisation or coupling currents the coil is
    a set of coupled inductors, M_st = length x w_s . A of one ampere in winding t, so a CLIQ discharge across one of
    two sections must equal the same network on those lumped inductors (1e-6: the same implicit steps, two solvers).
    With interfilament currents the discharge heats the strands: the capacitor's energy is then found in the crowbar,
    the leads, the strands' loss and what the field and the capacitor still hold (3 %: rectangle rule on the heat)."""
    from rebco_ai.circuits import LumpedWindings, cliq

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    turns = [k for k, t in enumerate(coil.turns)]
    A_, B_ = [k for k in turns if coil.turns[k].group == 3], [k for k in turns if coil.turns[k].group != 3]
    length, I0, Cc, U0 = 2.0, 5000.0, 0.02, 300.0
    make = lambda **kw: coil.dynamics(cliq(Cc, U0, 0.0, I0, R_cliq=1e-3, R_crowbar=1e-4), sections=dict(A=A_, B=B_), length=length, strands=(1, 6), **kw)
    sd = make()
    M = length * np.array([[sd.weights[s] @ sd.units[t][1] for t in range(2)] for s in range(2)])
    assert np.abs(M - M.T).max() < 1e-12 * M.max() and M[0, 0] > 0 and M[0, 1] != 0
    Leq = (M[0, 0] * M[1, 1] - M[0, 1] ** 2) / (M[0, 0] + M[1, 1] + 2 * M[0, 1])  # the two sections in parallel, fluxes opposed
    t = np.linspace(0, 2 * np.pi * np.sqrt(Leq * Cc), 121)
    out = sd.run(t, order=2)
    ref = LumpedWindings(M).run(cliq(Cc, U0, 0.0, I0, R_cliq=1e-3, R_crowbar=1e-4), t)
    I, Ir = np.array([o["Iw"] for o in out]), np.array([o["Iw"] for o in ref])
    assert np.abs(I - Ir).max() < 1e-6 * I0 and np.abs(I[:, 0] - I[:, 1]).max() > 0.5 * U0 * np.sqrt(Cc / Leq)
    assert out[-1]["circuit"]["I"]["crowbar"] != 0 and set(out[-1]["circuit"]["V"]) == {"a", "tap", "c1", "c2"}

    sd = make(tau=2e-3)
    out = sd.run(t, order=2)
    s, nim = out[-1], len(sd.ops.images)
    # the field's energy, half the sum of current times potential: the windings' with their flux linkage (which holds the
    # moments' part), the strands' moments with the field they sit in
    field = lambda o: 0.5 * length * (o["Iw"] @ sd.linkage(o) + nim * (o["m_if"] * o["B"]).sum())
    vc = s["net"]["vc"]["cliq"][0]
    lost = s["circuit"]["energy"]["crowbar"] + s["circuit"]["energy"]["cliq_leads"] + s["circuit"]["energy"]["cliq_switch"] + length * nim * s["E_if"]
    start = field(out[0]) + 0.5 * Cc * U0**2
    assert length * nim * s["E_if"] > 1e-3 * 0.5 * Cc * U0**2  # the discharge does heat the strands
    assert abs(field(s) + 0.5 * Cc * vc**2 + lost - start) < 3e-2 * 0.5 * Cc * U0**2


def test_network_with_the_yoke_in_the_loop():
    """A discharge of the invented magnet in its saturating yoke onto a resistor, once as the one-loop ``Circuit`` and
    once as a ``circuits.Network``. The yoke sees the transport current as the model's sheets in the first and as the
    points' line currents in the second (which is what lets it see several windings): the currents agree to 1e-5
    (2e-7 measured) over a discharge that loses a quarter of the current."""
    pytest.importorskip("gmsh")
    from rebco_ai.circuits import Network, R, Winding
    from rebco_ai.em2d.strands import Circuit

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
        m = coil.with_iron(DATA / "yoke.iron", DATA / "yoke.bhdata", h=6e-3, per_element=4, half_circles="in")
    I0, t = 8000.0, np.linspace(0, 0.05, 14)
    one = m.dynamics(Circuit(2.0, R=0.02, I_start=I0), strands=(1, 6), tau=2e-4).run(t, order=2)
    net = m.dynamics(Network([Winding("magnet", "a", "0", I0), R("dump", "0", "a", 0.02)]), length=2.0, strands=(1, 6), tau=2e-4).run(t, order=2)
    Ia, Ib = np.array([o["I"] for o in one]), np.array([o["Iw"][0] for o in net])
    assert Ia[-1] < 0.8 * I0 and np.abs(Ia - Ib).max() < 1e-5 * I0


def test_the_yoke_unfolded_across_a_symmetry_line():
    """``with_iron(unfold="y")`` mirrors the yoke across y = 0 and models the turns on both sides. The iron's field at
    points on both sides is the folded model's: 1e-6 of the largest asked (the same triangles and their images, so
    only the iteration's stopping differs). The two poles as two windings, each a loop of its own with half the
    dump resistance or in series through a node that nothing else is on, discharge as the folded magnet's single
    winding: 1e-5 of the current (as the test above). In series Newton has at most 8 iterations a step (2 to 4
    measured): with the nodes' potentials eliminated the circuit's rows were round-off and it failed in the 4th step."""
    pytest.importorskip("gmsh")
    from rebco_ai.circuits import Network, R, Winding

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
        kw = dict(h=20e-3, per_element=2, half_circles="in")  # coarse: the folded model on the same mesh is the reference
        m, u = coil.with_iron(DATA / "yoke.iron", DATA / "yoke.bhdata", **kw), coil.with_iron(DATA / "yoke.iron", DATA / "yoke.bhdata", unfold="y", **kw)
    assert coil.iron_options["mirror_y"] and len(u.turns) == 2 * len(m.turns)
    mid = np.array([t.to_global(0.5 * t.cable.width, 0.0) for t in u.turns])
    at = np.vstack([mid[::7], [[0.0, 0.0], [0.01, 0.005], [0.01, -0.005]]])
    a, b = np.array(m.reaction(at)), np.array(u.reaction(at))
    assert np.abs(a).max() > 0.05 and np.abs(a - b).max() < 1e-6 * np.abs(a).max()
    with pytest.raises(ValueError, match="not a symmetry line"):
        u.coil.with_iron(u.iron.mesh, u.iron.bh, unfold="y")
    I0, t = 8000.0, np.linspace(0, 0.02, 6)
    one = m.dynamics(Network([Winding("magnet", "a", "0", I0), R("dump", "0", "a", 0.02)]), length=2.0, strands=(1, 6), tau=2e-4).run(t, order=2)
    upper = [k for k in range(len(mid)) if mid[k, 1] > 0]
    net = Network([Winding("up", "a", "0", I0), R("dump_up", "0", "a", 0.01), Winding("low", "b", "0", I0), R("dump_low", "0", "b", 0.01)])
    series = Network([Winding("up", "a", "tap", I0), Winding("low", "tap", "0", I0), R("dump", "0", "a", 0.02)])
    Ia = np.array([o["Iw"][0] for o in one])
    assert Ia[-1] < 0.95 * I0
    for n in (net, series):
        sd = u.dynamics(n, length=2.0, strands=(1, 6), tau=2e-4, sections=dict(up=upper, low=[k for k in range(len(mid)) if mid[k, 1] < 0]))
        two = sd.run(t, order=2)
        assert np.abs(np.array([o["Iw"] for o in two]) - Ia[:, None]).max() < 1e-5 * I0
    assert sd.stats["newton"] <= 8 * (len(t) - 1)
