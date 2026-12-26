"""Quench of a pancake at constant current, axisymmetric, in both thermal variants, with their run reports.

    python examples/quench_pancake_report.py     # writes runs/quench_pancake_{adiabatic,conduction}.html, about 20 s

12 turns of 4 mm tape wound face-on (pitch 0.15 mm, inner radius 20 mm) carry 200 A at 20 K. One turn starts
at 60 K, above its current-sharing temperature: its current moves into its copper, which heats.
  adiabatic    every turn keeps its heat: the hot turn runs away alone and reaches the 250 K limit after 48 ms
  conduction   80 um of Kapton to the neighbours (resolved by 3 sub-layers) and conduction along the tape: the
               heat of the one turn spreads over the pancake before it can run away, and the turn RECOVERS; the
               pancake ends at 29 K. Same start, opposite outcome: the adiabatic variant is the conservative
               one, and by how much is what the conduction variant tells.
Critical current linear in temperature (illustrative: 300 A at 20 K, zero at 80 K), copper RRR 50. A generic
geometry for showing the coupling, not a model of a particular magnet. A 2D cross-section has no direction along
the conductor: the whole turn is at one state around its circumference.
"""

import numpy as np

from rebco_ai.conductors.sheet import Stabilised
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.quench import Adiabatic, Conduction
from rebco_ai.materials import thermal
from rebco_ai.materials.critical_current import KcConst, KcLinearT
from rebco_ai.post.report import RunReport
from rebco_ai.thermal import Block, HeatModel, Interface, axi_width, edge_edge, mesh

p = dict(turns=12, width=4e-3, pitch=0.15e-3, r_inner=20e-3, ne=12, grade=0.5, Ic_20K=300.0, Tc=80.0, n=30.0, t_cu=20e-6, t_hast=50e-6, RRR=50.0,
         t_kapton=80e-6, T0=20.0, hot_turn=6, T_hot=60.0, current=200.0, t_end=3.0, T_stop=250.0)  # fmt: skip

law = Stabilised(KcLinearT(KcConst(p["Ic_20K"] / p["width"]), T0=p["T0"], Tc=p["Tc"]), n=p["n"], t_cu=p["t_cu"], RRR=p["RRR"], T0=p["T0"])
tape = thermal.Layup([(p["t_cu"], thermal.Copper(p["RRR"])), (p["t_hast"], thermal.Hastelloy())], name="tape (Cu + Hastelloy)")
r = p["r_inner"] + np.arange(p["turns"]) * p["pitch"]
ends = [((-0.5 * p["width"], r[j]), (0.5 * p["width"], r[j])) for j in range(p["turns"])]


def build():
    sheets = [Sheet(a, b, law, group=j, ne=p["ne"], grade=p["grade"], tag=f"turn {j + 1}") for j, (a, b) in enumerate(ends)]
    return Model2D(sheets, [dict(circuit=0, weight=1.0)] * p["turns"], metric="axi")


def adiabatic(model):
    T0 = np.full(p["turns"], p["T0"])
    T0[p["hot_turn"] - 1] = p["T_hot"]
    return Adiabatic(model, tape, tape.t, T0, cells="sheet", dT_max=3.0, T_stop=p["T_stop"])


def conduction(model):
    nodes, lines, blocks = [], [], {}
    for j, (a, b) in enumerate(ends):  # the same lines of elements as the sheets
        q, el = mesh.line(a, b, p["ne"], grade=p["grade"])
        lines.append(el + sum(len(x) for x in nodes))
        nodes.append(q)
        blocks[j] = Block(lines[-1], tape, weight=tape.t, axisym=True, name=f"turn {j + 1}")
    nodes = np.vstack(nodes)
    ifaces = []
    for j in range(p["turns"] - 1):
        pairs = edge_edge(nodes, lines[j], lines[j + 1], gap=1.5 * p["pitch"])
        ifaces.append(Interface(pairs, layer=(p["t_kapton"], thermal.Kapton()), n_layer=3, width=axi_width(pairs, nodes), name=f"insulation {j + 1}-{j + 2}"))
    heat = HeatModel(nodes, list(blocks.values()), interfaces=ifaces)
    T0 = np.full(heat.N, p["T0"])
    T0[np.unique(lines[p["hot_turn"] - 1])] = p["T_hot"]
    return Conduction(model, heat, blocks, T0, dT_max=3.0, T_stop=p["T_stop"])


current = lambda t: np.array([p["current"]])
summary = {}
for name, make in (("adiabatic", adiabatic), ("conduction", conduction)):
    model = build()
    th = make(model)
    with RunReport(f"quench_pancake_{name}", purpose=f"pancake at 200 A with one turn started at 60 K: {name} variant", path=f"runs/quench_pancake_{name}.html") as rep:
        rep.add_inputs(p, group="pancake")
        turns_T = []
        out = model.run(current, p["t_end"], dt_max=0.05, dt_plateau=(1e-5, 1.4), record=[p["t_end"]], thermal=th, report=rep,
                        callback=lambda m, x, t, acc=turns_T: acc.append([t] + [float(m.T[m.esheet == j].mean()) for j in range(p["turns"])]), scheme="euler")  # fmt: skip
        turns_T = np.array(turns_T)
        rep.add_result("Temperature of every turn", turns_T[:, 0], {f"turn {j + 1}": turns_T[:, 1 + j] for j in range(p["turns"])}, xlabel="t (s)", ylabel="K")
        Tcs = p["T0"] + (p["Tc"] - p["T0"]) * (1.0 - p["current"] / p["Ic_20K"])
        quenched = int(np.sum(turns_T[-1, 1:] > p["Tc"]))
        rep.add_scalar("current-sharing temperature (uniform current, no field dependence)", Tcs, "K")
        rep.add_scalar("turns above Tc at the end", quenched, "")
        rep.add_scalar("turn voltage of the hot turn at the end", float(-out[-1]["u"][p["hot_turn"] - 1]), "V")
        np.savetxt(f"runs/quench_pancake_{name}_turns.csv", turns_T, header="t_s, " + ", ".join(f"T_turn{j + 1}_K" for j in range(p["turns"])), delimiter=",")
        rep.add_data_file(f"runs/quench_pancake_{name}_turns.csv", embed=True)
    summary[name] = (model.stopped["t"] if model.stopped else None, float(turns_T[-1, 1:].max()), quenched, model.nsteps)
for name, (ts, Tmax, nq, ns) in summary.items():
    print(f"{name:10s}: " + (f"hot-spot limit {p['T_stop']:g} K reached at {ts:.3f} s" if ts else f"ran to {p['t_end']:g} s") + f", hottest turn {Tmax:.1f} K, {nq} of {p['turns']} turns above Tc, {ns} steps")
