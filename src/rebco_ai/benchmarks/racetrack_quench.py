"""A racetrack coil with turn-to-turn contact and a local heat pulse: the yardstick for meshes and elements of
the quench models.

Not a magnet and not a conductor: a generic case, made to be cheap and to have every piece of a quench in a
winding with turn-to-turn contact in it (DECISIONS D46, docs/dev/QUENCH_YARDSTICK.md).

  * one spiral racetrack pancake (``coils.windings.racetrack_winding``): inner radius 20 mm, straights of 60 mm,
    12 turns of a tape 4 mm x 100 um, 10 um between the wraps; 3 m of tape, a winding 1.3 mm thick;
  * the tape: 10 um of copper (RRR 50) and 90 um of Hastelloy share the heat; a power law (n = 25) in parallel
    with the copper (``conductors.sheet.Stabilised``); the critical current a Kim law in the field of the coil
    itself, linear in temperature from 4.2 K to zero at 85 K. The Kim law's numbers are chosen for this case
    (1000 A in zero field, halved at 0.2 T; the coil's own critical current is then about 410 A): a law with the
    right shape, NOT a fit of any tape;
  * turn-to-turn contact through the 10 um, thermally stainless steel; no cooling (adiabatic to the outside);
  * terminals: electrodes that touch the whole outer turn ('in') and the whole inner turn ('out', grounded)
    through a soldered layer (1e-10 ohm m^2);
  * protocol: the current is ramped in ``T_RAMP`` and held to ``T_OPEN``, slowly enough for the radial currents of
    the charge to die out without warming the coil much (it is at 12 K then at 320 A); at ``T_OPEN`` a heater puts
    its energy within ``T_HEATER`` into ``HEATER_LENGTH`` of the inner turn in the middle of the half circle at
    -x, where the field is highest.

Three variants (``VARIANTS``), because no single case shows everything, and none has a front that travels far
(QUENCH_YARDSTICK.md has the runs and why):

  "open"       the case as it was asked for: turn-to-turn contact of 1e-8 ohm m^2, 320 A, 1 J, and at ``T_OPEN``
               the supply is taken to zero within ``T_SWITCH`` (open circuit: the current can only close through
               the contacts). The coil discharges in 0.3 s and the current steps round the warm patch through
               the neighbouring turns: the patch stays at 44 K. Converged on 3840 triangles.
  "held"       contact of 1e-6 ohm m^2 and the supply stays at 320 A: once the patch is normal the current leaves
               the spiral and crosses the winding through its contacts, every turn warms, and a hot spot of
               250 K stands at the heater after 0.2 s. The variant that is sensitive to the mesh along the tape.
  "insulated"  contact of 1e-4 ohm m^2, the supply stays at 200 A (half the coil's critical current), 5 J: the
               classical hot spot, a wedge through all turns, 350 K after 60 ms.

What is looked at (``observables``): the hottest temperature, the voltage between the terminals, the field at
the centre (the current that still flows along the tape), and the two ends of the stretch of the inner turn
that is above ``T_FRONT``.
"""

import numpy as np

from ..coils.winding import Racetrack, Winding
from ..conductors.sheet import Stabilised
from ..materials import thermal as HM
from ..materials.critical_current import KcKim, KcLinearT

GEOMETRY = dict(r_in=20e-3, straight=60e-3, t_tape=100e-6, t_contact=10e-6, height=4e-3, turns=12)
T_CU, T_HASTELLOY, RRR = 10e-6, 90e-6, 50.0
T_START, T_CRITICAL, N_VALUE = 4.2, 85.0, 25.0
IC_ZERO_FIELD, B_HALF = 1000.0, 0.2  # A at 20 K without field; the field (T) at which the Kim law has halved it
# turn-to-turn contact (ohm m^2), whether the supply stays on after T_OPEN, the current (A) and the heater's energy (J)
VARIANTS = dict(open=dict(rho_contact=1e-8, held=False, I=320.0, energy=1.0), held=dict(rho_contact=1e-6, held=True, I=320.0, energy=1.0),
                insulated=dict(rho_contact=1e-4, held=True, I=200.0, energy=5.0))
RHO_CONTACT = VARIANTS["open"]["rho_contact"]
T_FRONT = 0.5 * (4.2 + 85.0)  # K: above it a triangle counts as normal (half-way from the start to the critical temperature)
RHO_TERMINAL = 1e-10  # ohm m^2, under the terminals (soldered: they are not to heat the coil while it is charged)
I0 = 320.0  # A
T_RAMP, T_OPEN, T_SWITCH = 3.0, 4.0, 1e-3
T_HEATER, HEATER_ENERGY, HEATER_LENGTH = 5e-3, 1.0, 30e-3  # s, J, m of tape


def kc_model():
    """The critical sheet current density (A/m): Kim in the field, linear in the temperature (module text)."""
    kim = KcKim(Jc0=IC_ZERO_FIELD / GEOMETRY["height"] * (1.0 + 2e-3 / B_HALF), B0=B_HALF, alpha=1.0, k=0.3, delta=1.0, Beps=2e-3, layers=1.0)
    return KcLinearT(kim, T_START, T_CRITICAL)


def supply(t, I=I0, held=False):
    """The supply current (A). held: the supply stays on after ``T_OPEN`` (the variant with a front)."""
    return float(np.interp(t, [0.0, T_RAMP, T_OPEN, T_OPEN + T_SWITCH], [0.0, I, I, I if held else 0.0]))


def build(n_arc=12, n_straight=8, n_z=4, turns=None, rho_contact=RHO_CONTACT, rho_terminal=RHO_TERMINAL, refine=None, cells="tri", **kw):
    """The current model: n_arc elements per half circle, n_straight per straight, n_z across the tape. Further
    arguments go to ``Model3D`` (``compress={}`` beyond a few thousand triangles). refine: (half width in m, k):
    the elements within that length of the heater's middle along the tape, in every turn, are cut into k
    (``racetrack_winding(refine=)``). cells: "tri" or "quad" (``em3d.rect_mesh``). Returns the model and a dict
    with the winding's coordinates per triangle (``racetrack_winding``), the heater's triangles, the centre."""
    G = GEOMETRY
    turns = G["turns"] if turns is None else turns
    pitch = G["t_tape"] + G["t_contact"]
    law = Stabilised(kc_model(), N_VALUE, T_CU, RRR, T_START)
    # the coil as an object (``coils.Winding``, 0.122.39), where this function wrote the mesh, the contact of the
    # sheet with itself and the electrodes out until 0.122.42; the model is the same bit for bit
    winding = Winding(Racetrack(G["r_in"], G["straight"], pitch, turns), law, contact=rho_contact, height=G["height"], n_along=(n_arc, n_straight), n_across=n_z,
                      refine=heater_window(refine, turns), cells=cells,
                      terminals=[dict(name="in", end="outer", rho=rho_terminal), dict(name="out", end="inner", rho=rho_terminal, ground=True)])  # fmt: skip
    mesh, info, s = winding.mesh, winding.sheets[0], winding.s_tri
    model = winding.model(**kw)
    # the heater: HEATER_LENGTH of the inner turn about the middle of the half circle at -x
    inner = s < 1
    mid = float(np.mean(info["length_tri"][inner & (info["stretch_tri"] == 1)]))
    along = info["length_tri"]
    if cells == "quad":  # whole cells: the four pieces of a cell lie at different lengths along the tape
        along = np.repeat(along.reshape(-1, 4).mean(axis=1), 4)
    heater = np.nonzero(inner & (np.abs(along - mid) < 0.5 * HEATER_LENGTH))[0]
    # the chart is (height, turn coordinate x a length per turn); the same on every mesh of the winding, which the
    # polyline's own length is not
    per = 2.0 * G["straight"] + 2.0 * np.pi * (G["r_in"] + 0.5 * pitch * (turns + 1.0))
    info.update(winding=winding, heater=heater, heater_at=mid, centre=np.array([[0.0, 0.0, 0.5 * G["height"]]]), law=law, n=(n_arc, n_straight, n_z),
                chart=np.column_stack([mesh.p[:, 2], info["s"] * per]), build=dict(turns=turns, rho_contact=rho_contact, rho_terminal=rho_terminal, cells=cells, **kw))  # fmt: skip
    return model, info


def heater_window(refine, turns=None):
    """``racetrack_winding``'s refine=(u0, u1, k) for (half width in m, k) about the heater's azimuth (the middle of
    the half circle at -x), or None. A list of windows (u0, u1, k) is passed on as it is."""
    if refine is None:
        return None
    if np.ndim(refine[0]) > 0:
        return [tuple(w) for w in refine]
    G = GEOMETRY
    turns = G["turns"] if turns is None else turns
    r_mean = G["r_in"] + 0.5 * (G["t_tape"] + G["t_contact"]) * (turns + 1.0)
    per = 2.0 * G["straight"] + 2.0 * np.pi * r_mean
    mid = (G["straight"] + 0.5 * np.pi * r_mean) / per
    return max(0.0, mid - float(refine[0]) / per), min(1.0, mid + float(refine[0]) / per), int(refine[1])


def heat(model, info, energy=HEATER_ENERGY, heat_n=None, heat_refine=None, **kw):
    """The heat model (``quench.sheets3d.Conduction.on_model``): the tape as a shell of copper and Hastelloy, the layer
    between the wraps as 10 um of stainless steel, nothing cooled; the heater as a load spread uniformly over the
    heater's triangles from ``T_OPEN`` for ``T_HEATER``.
    heat_n: None, the heat on the current model's own triangles; or (n_arc, n_straight, n_z), a heat mesh of
    its own on the same winding with these element counts (docs/dev/DECOUPLED_MESHES.md), with heat_refine
    (half width in m, k) as ``build``'s refine.
    Further arguments go to ``Conduction`` (``dT_max``, ``T_stop``)."""
    G = GEOMETRY
    tape = HM.Layup([(T_CU, HM.Copper(RRR, source=dict(k="NIST-RATIONAL"))), (T_HASTELLOY, HM.Hastelloy())])
    m = model.mesh
    own = None
    if heat_n is not None:
        pitch = G["t_tape"] + G["t_contact"]
        hm, hi = Racetrack(G["r_in"], G["straight"], pitch, info["turns"]).sheet(G["height"], heat_n[:2], heat_n[2], refine=heater_window(heat_refine, info["turns"]))
        per = 2.0 * G["straight"] + 2.0 * np.pi * (G["r_in"] + 0.5 * pitch * (info["turns"] + 1.0))
        own = {0: dict(p=hm.p, t=hm.t, chart=np.column_stack([hm.p[:, 2], hi["s"] * per]), chart_em=info["chart"])}
    th = info["winding"].heat(model, T_START, between=(G["t_contact"], HM.SS316()), shells={0: (tape, G["t_tape"])}, heat_mesh=own, **kw)
    p_heater = np.zeros(m.Ne)
    p_heater[info["heater"]] = m.area[info["heater"]] / m.area[info["heater"]].sum()
    load = th.triangle_load(p_heater)

    def heater(t0, t1):
        on = max(0.0, min(t1, T_OPEN + T_HEATER) - max(t0, T_OPEN))  # the part of the step in which it is on
        return load * (energy / T_HEATER) * on / max(t1 - t0, 1e-300)

    th.F_extra = heater
    th.chart = info["chart"] if own is None else own[0]["chart"]  # of the heat nodes: for a transfer to another mesh
    th.options = dict(energy=energy, heat_n=heat_n, **kw)
    return th


def refine_at_hot_spots(model, info, th, x, jump=1.0, margin=15e-3, k=4, heat_k=None):
    """The adaptive step (docs/dev/ADAPTIVE_HOT_SPOT.md): the stations along the tape whose temperature differs
    from the next station's by more than ``jump`` (K) are marked, in every turn; their shares of a turn, widened
    by ``margin`` (m) to either side, are the windows in which a new current mesh is cut into k along the tape
    (and the heat mesh, where it is one of its own, into heat_k, default k). The state x and the temperatures
    go over (``em3d.adapt``). Returns the new model, info, heat model and state, and the windows (shares of a
    turn); None for all but the windows when nothing is marked."""
    from ..em3d import adapt

    nz, turns = info["n"][2], info["turns"]
    order = np.argsort(info["length_tri"], kind="stable")
    T = th.T_elem[: model.mesh.Ne][order].reshape(-1, info["tri_per_cell"] * nz).mean(axis=1)  # per station along the tape
    u = info["s_tri"][order].reshape(-1, info["tri_per_cell"] * nz).mean(axis=1)
    d = np.abs(np.diff(T))
    mark = np.concatenate([[0.0], d]) + np.concatenate([d, [0.0]])  # a station next to a jump, on either side
    per = 2.0 * GEOMETRY["straight"] + 2.0 * np.pi * (GEOMETRY["r_in"] + 0.5 * (GEOMETRY["t_tape"] + GEOMETRY["t_contact"]) * (turns + 1.0))
    windows = adapt.hot_windows(u, mark, jump, margin=margin / per, merge=margin / per, period=1.0)
    if not windows:
        return None, None, None, None, windows
    opt = dict(th.options)
    new, ninfo = build(*info["n"], refine=[(a, b, k) for a, b in windows], **info["build"])
    nth = heat(new, ninfo, heat_refine=None if opt.get("heat_n") is None else [(a, b, k if heat_k is None else heat_k) for a, b in windows], **opt)
    y = adapt.state_transfer(model, x, new, info["chart"], ninfo["chart"])
    adapt.heat_transfer(th, nth, {0: (th.chart, nth.chart)})
    return new, ninfo, nth, y, windows


def observables(model, info, x, th=None):
    """From a state: the voltage between the terminals (V), B_z at the centre (T), the magnetic energy (J), and
    with the heat model the hottest temperature (K) and, along the inner turn, the two ends of the stretch that
    is above ``T_FRONT`` (``front_lo``, ``front_hi``: length along the tape from the heater's middle, m; nan
    while nothing is)."""
    out = dict(V=float(x[model.driven[0]["index"]]) if model.driven else 0.0, Bz0=float(model.field_at(x, info["centre"])[0, 2]), W=float(model.energy(x)))
    if th is not None:
        T = th.T_elem[: model.mesh.Ne]
        inner = info["s_tri"] < 1
        hot = inner & (T > T_FRONT)
        d = info["length_tri"] - info["heater_at"]
        out.update(Tmax=float(T.max()), front_lo=float(d[hot].min()) if hot.any() else np.nan, front_hi=float(d[hot].max()) if hot.any() else np.nan)
    return out
