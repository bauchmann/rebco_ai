"""A no-insulation double pancake in axisymmetry, with its run report: charge through the turn-to-turn contacts,
hold, then open the supply into a dump resistor. The terminal current after the switch is a result, and so is
the temperature of every turn: the Joule heat of its contact warms it.

    python examples/ni_pancake_discharge_report.py       # writes runs/ni_pancake_discharge.html, about 10 s

20 turns per pancake of 4 mm tape wound face-on (pitch 0.15 mm, inner radius 20 mm), the two pancakes 0.4 mm
apart; the upper one is modelled and mirrored about z = 0. Every turn is a circuit of its own, shunted by its
contact to the next turn (one contact per turn, R_k = rho_ct / (w 2 pi r_k)). Thermally every turn is on its
own (adiabatic, 20 um of copper and 50 um of Hastelloy, from 20 K): the upper bound of what the contacts can
do to a turn. A generic geometry for showing circuits with free currents, not a model of a particular magnet.
"""

import numpy as np

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.circuit import TurnLadder, turn_contact_resistance
from rebco_ai.em2d.quench import Adiabatic
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials import thermal
from rebco_ai.materials.critical_current import KcKim
from rebco_ai.post.report import RunReport

p = dict(turns=20, width=4e-3, pitch=0.15e-3, r_inner=20e-3, gap=0.4e-3, ne=30, grade=0.7, n=30.0, rho_ct=1e-8,
         I_max=300.0, t_ramp=10.0, t_hold=20.0, t_after=30.0, R_dump=2e-4, T0=20.0, t_cu=20e-6, t_hast=50e-6, RRR=50.0)  # fmt: skip

law = PowerLaw(KcKim(), n=p["n"])  # the Kim law of the PSI benchmark: 2400 A in self field on 4 mm
z0 = 0.5 * p["gap"]
r = p["r_inner"] + np.arange(p["turns"]) * p["pitch"]
turns = [Sheet((z0, r[j]), (z0 + p["width"], r[j]), law, group=j, ne=p["ne"], grade=p["grade"], tag=f"turn {j + 1}") for j in range(p["turns"])]
model = Model2D(turns, [dict(circuit=j, weight=1.0) for j in range(p["turns"])], metric="axi", images=Images.half_even_x())
R = turn_contact_resistance(p["rho_ct"], p["width"], 2 * np.pi * r)
supply = lambda t: p["I_max"] * min(t / p["t_ramp"], 1.0)
net = TurnLadder(model.nc, range(p["turns"]), R, mult=2, I_T=supply)  # mult: the mirrored pancake, in series
tape = thermal.Layup([(p["t_cu"], thermal.Copper(p["RRR"])), (p["t_hast"], thermal.Hastelloy())], name="tape (Cu + Hastelloy)")
th = Adiabatic(model, tape, tape.t, p["T0"], cells="sheet")  # the Kim law here does not follow the temperature: the heat is a result only
t_switch = p["t_ramp"] + p["t_hold"]


def open_supply(state):
    net.extract(p["R_dump"])  # the terminal is now closed through the dump resistor ...
    return [supply(state["t"])]  # ... and its current is an unknown, starting from the supply's value


with RunReport("ni_pancake_discharge", purpose="no-insulation double pancake: charging delay, and a discharge into a dump resistor",
               path="runs/ni_pancake_discharge.html") as rep:  # fmt: skip
    rep.add_inputs(p, group="double pancake")
    bore = []
    out = model.run_circuit(net, t_switch + p["t_after"], breakpoints=[p["t_ramp"]], events={t_switch: open_supply}, record=[p["t_ramp"], t_switch],
                            dt0=1e-2, dt_max=lambda t: 0.25 if t < p["t_ramp"] else 1.0, growth=1.1, thermal=th,
                            callback=lambda m, s: bore.append((s["t"], float(m.bz_axis(s["x"], 0.0)[0]))), report=rep, scheme="euler")  # fmt: skip
    t, b = np.array(bore).T
    it = model.trace["IT"][1:]
    b_per_amp = float(model.bz_axis(model.Uinc @ np.ones(model.ns), 0.0)[0])  # every turn carrying 1 A
    rep.add_result("Field at the centre against the terminal current", t, {"Bz(0, 0) (T)": b, "terminal current x field per ampere (T)": it * b_per_amp},
                   xlabel="t (s)", note="The field follows the current in the TURNS, which lags the terminal current while the contacts carry the difference.")  # fmt: skip
    ramp, hold = out
    rep.add_scalar("mean turn current at the end of the ramp", float(np.mean(ramp["I"])), "A")
    rep.add_scalar("mean turn current at the end of the hold", float(np.mean(hold["I"])), "A")
    rep.add_scalar("stored magnetic energy at the end of the hold", hold["W"], "J")
    last = model.last
    rep.add_scalar("energy dissipated in the contacts, whole run", last["Enet"]["contacts"], "J")
    rep.add_scalar("energy dissipated in the dump resistor", last["Enet"]["ee"], "J")
    rep.add_scalar("loss in the tapes, whole run", last["Qtr"], "J")
    rep.add_result("Temperature of the turns at the end", np.arange(1, p["turns"] + 1), {"T (K)": th.T}, xlabel="turn (1 = innermost)", ylabel="K",
                   note="Every contact heats the turn it shunts; the tapes' own loss comes on top. Nothing conducts between the turns here.")  # fmt: skip
    rep.add_scalar("contact heat put into the turns, both pancakes (implicit-Euler book)", 2 * th.energy["network"], "J")
    rep.add_scalar("warmest turn at the end", float(th.T.max()), "K")
    np.savetxt("runs/ni_pancake_discharge_bore.csv", np.column_stack([t, b, it]), header="t_s, Bz_centre_T, terminal_current_A", delimiter=",")
    rep.add_data_file("runs/ni_pancake_discharge_bore.csv", embed=True)
print(f"turn current at end of ramp {np.mean(ramp['I']):.1f} A of {p['I_max']:.0f} A; stored {hold['W']:.3f} J; contacts {last['Enet']['contacts']:.3f} J, "
      f"dump {last['Enet']['ee']:.3f} J, tapes {last['Qtr']:.4f} J; turns end at {th.T.min():.2f} to {th.T.max():.2f} K; report: {rep.path}")
