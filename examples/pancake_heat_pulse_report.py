"""Heat conduction in the cross-section of a pancake, axisymmetric, with its run report: a heat pulse in one turn
spreads along the tape and, through the turn-to-turn insulation, to its neighbours.

    python examples/pancake_heat_pulse_report.py       # writes runs/pancake_heat_pulse.html, about 3 s

20 turns of 4 mm tape wound face-on (pitch 0.15 mm, inner radius 20 mm), the geometry of
``double_pancake_report.py``. Each turn is a line of elements along z at its radius: 20 um of copper and 50 um
of Hastelloy as one layup, isothermal through its thickness. Between turns 80 um of Kapton, resolved by 4
sub-layers because its own diffusion time is not short against the pulse. The lower tape edges sit on a cold
plate at 20 K. A generic geometry for showing the heat solver, not a model of a particular magnet.
"""

import numpy as np

from rebco_ai.materials import thermal
from rebco_ai.post.report import RunReport
from rebco_ai.thermal import Block, HeatModel, Interface, Robin, axi_width, edge_edge, mesh

p = dict(turns=20, width=4e-3, pitch=0.15e-3, r_inner=20e-3, ne=24, grade=0.5, t_cu=20e-6, t_hast=50e-6, RRR=50.0, t_kapton=80e-6,
         sublayers=4, T0=20.0, h_plate=2000.0, pulse_turn=10, pulse_J=0.2, pulse_s=5e-3, t_end=0.5)  # fmt: skip

tape = thermal.Layup([(p["t_cu"], thermal.Copper(p["RRR"])), (p["t_hast"], thermal.Hastelloy())], name="tape (Cu + Hastelloy)")
kapton = thermal.Kapton()
r = p["r_inner"] + np.arange(p["turns"]) * p["pitch"]
nodes, blocks, lines = [], [], []
for j in range(p["turns"]):  # one line of elements per turn, (z, r)
    q, el = mesh.line((0.0, r[j]), (p["width"], r[j]), p["ne"], grade=p["grade"])
    lines.append(el + sum(len(a) for a in nodes))
    nodes.append(q)
    blocks.append(Block(lines[-1], tape, weight=tape.t, axisym=True, name=f"turn {j + 1}"))
nodes = np.vstack(nodes)
interfaces = []
for j in range(p["turns"] - 1):  # Kapton between each turn and the next
    pairs = edge_edge(nodes, lines[j], lines[j + 1], gap=1.5 * p["pitch"])
    interfaces.append(Interface(pairs, layer=(p["t_kapton"], kapton), n_layer=p["sublayers"], width=axi_width(pairs, nodes), name=f"insulation {j + 1}-{j + 2}"))
foot = np.array([el[0, 0] for el in lines])  # the tape edges at z = 0: an area of thickness x circumference each
plate = Robin(foot, tape.t * 2 * np.pi * r, p["h_plate"], p["T0"])
model = HeatModel(nodes, blocks, robin=[plate], interfaces=interfaces)

hot = model.blocks[p["pulse_turn"] - 1]
F = hot.load(np.full(hot.ne, p["pulse_J"] / p["pulse_s"]) * hot.vol / hot.vol.sum(), model.N)  # W, uniform in the turn
pulse = lambda t0, t1: F * np.clip((p["pulse_s"] - t0) / (t1 - t0), 0.0, 1.0)  # the load averaged over the step
watch = [p["pulse_turn"] + d for d in (0, 1, 2, 4, 8)]
hist = []

with RunReport("pancake_heat_pulse", purpose="axisymmetric heat conduction in a pancake cross-section: a 0.2 J pulse in one turn, insulation resolved",
               path="runs/pancake_heat_pulse.html") as rep:  # fmt: skip
    rep.add_inputs(p, group="pancake")
    T = model.run(np.full(model.N, p["T0"]), p["t_end"], dt0=1e-4, dT_max=1.0, F_of_t=pulse, lte=dict(rtol=1e-3, atol=1e-3),
                  record=lambda t, T, info: hist.append([t] + [float(T[lines[j - 1]].mean()) for j in watch]), report=rep)  # fmt: skip
    hist = np.array(hist)
    rep.add_result("Mean temperature of turns", hist[:, 0], {f"turn {j}": hist[:, 1 + i] for i, j in enumerate(watch)}, xlabel="t (s)", ylabel="K", logx=True,
                   note=f"The pulse is in turn {p['pulse_turn']}.")  # fmt: skip
    peak = float(hist[:, 1].max())
    rep.add_scalar("peak mean temperature of the heated turn", peak, "K")
    rep.add_scalar("peak mean temperature of its neighbour", float(hist[:, 2].max()), "K")
    rep.add_scalar("time of the neighbour's peak", float(hist[np.argmax(hist[:, 2]), 0]), "s")
    rep.add_scalar("energy left in the winding at the end", float(model.energy["stored"]), "J")
    rep.add_scalar("energy removed by the plate", float(model.energy["robin"]), "J")
    np.savetxt("runs/pancake_heat_pulse_turns.csv", hist, header="t_s, " + ", ".join(f"T_turn{j}_K" for j in watch), delimiter=",")
    rep.add_data_file("runs/pancake_heat_pulse_turns.csv", embed=True)
print(f"heated turn peaks at {peak:.2f} K, its neighbour at {hist[:, 2].max():.2f} K after {hist[np.argmax(hist[:, 2]), 0] * 1e3:.1f} ms; "
      f"stored {model.energy['stored']:.4f} J, to the plate {model.energy['robin']:.4f} J of {p['pulse_J']} J; {model.stats['steps']} steps; report: {rep.path}")
