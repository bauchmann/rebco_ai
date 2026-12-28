# Models of a cross-section (2D and axisymmetric)

Screening currents, loss, magnetisation and harmonics of a cross-section; circuits with free currents; heat conduction. The index of the pages is `USAGE.md`.

## A 2D screening-current model

```python
import numpy as np
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels.log2d import Images
from rebco_ai.conductors import sheet
from rebco_ai.materials import senatore
from rebco_ai.post.report import RunReport

fit = senatore.superox(20.0, n_layers=1)
law = sheet.PowerLawFitN(fit)                       # Kc(B, angle) and n(B, angle) from the fit
tapes = [Sheet((x, -2e-3), (x, 2e-3), law, group=k, ne=60, grade=0.7, tag=f"tape {k}") for k, x in enumerate((0.0, 1e-4))]
model = Model2D(tapes, groups=[dict(circuit=0, weight=0.5)] * 2)          # two insulated tapes sharing the current
current = lambda t: np.array([min(t, 10.0) * 20.0])                     # A, per circuit

with RunReport("two_tapes", purpose="ramp to 200 A and hold", path="runs/two_tapes.html") as rep:
    out = model.run(current, t_end=60.0, breakpoints=[10.0], record=[10.0, 60.0], dI_max=2.0, dt_max=10.0, report=rep)
out[-1]["Qtr"], out[-1]["I"], model.moment(out[-1]["x"])
```

- A sheet is a straight line of elements; `group` says which tapes are joined at their ends (one group) or
  insulated (one group each); `weight` is the share of the circuit current a group carries.
- `record` and `breakpoints` are times the steps land on. Record corners, not a dense grid: every record time
  pins the step size. On a ramp `dI_max` sets the cost; on a plateau the step grows up to `dt_max`.
- **Time integration: `scheme="bdf2"`** is second order and the default since 0.38.0 (`run`, `run_circuit`,
  and `Model3D.run`); `"euler"` (implicit Euler, first order) is the scheme of every reference value and
  documented number up to 0.37.0: name it to reproduce one. With BDF2 the step after every breakpoint is
  a twentieth of the nominal one unless `dt_corner` says otherwise (`False`: none; `KNOWN_ISSUES.md`, 0.39.0):
  give only true corners as `breakpoints`. At equal steps BDF2 costs the
  same number of Newton iterations and its loss is closer by a factor of 4 to 20 (14 T block coil with yoke
  and Kc(B), ramp loss at steps of 20 s: -0.1 %, where implicit Euler's two books are -0.9 % and -3.0 %; it
  is closer at 20 s than implicit Euler at 5 s). With
  `"bdf2"`: quote `Qtr` (and `Enet`), never `Q`; `Dnum` is not defined; a thermal model receives the
  trapezoid of the powers; the first step, and the one after every breakpoint or event, is an Euler step.
- **Loss books.** `Q` is the rectangle book (dt x power at the end of the step), `Qtr` the trapezoid book.
  With implicit Euler neither is reliably the closer one (`KNOWN_ISSUES.md`, 0.15.0): where they differ the
  steps are too long for the loss, and their difference is its uncertainty. With `"bdf2"` the check is the
  energy balance, `Wsrctr - (W - W_start) - Qtr` (with a yoke `Wtot` for `W`): the supply's work less what is
  stored and lost. It is not zero, and it falls with the error of the loss.
- **A plateau needs short first steps.** The relaxation after a ramp ends is fastest at its start:
  `run(..., dt_corner=first step)` makes the step after every breakpoint that short, growing by
  `dt_plateau[1]` from there (`dt_plateau[0]` is the first step of the RUN only: without `dt_corner` a plateau
  continues with the ramp's step). With uniform steps the loss of the first second after a ramp was 20 %
  off in every scheme. Quote a cycle loss from a settled cycle, never from the first.
- **And steps that grow slowly, if the plateau's loss is what you quote.** With a power law the power at a
  step's end is n times as sensitive as the state. Measured on a cable's flat-top (the cable project, resolved
  model, 2026-12-10): with a growth of 1.3 the trapezoid book `Qtr` is 2 % low and the rectangle book 10 %
  low; with 1.1, 0.2 % and 4 %; with 1.05 both are within 2.5 % of each other. The balance
  `Wsrctr - (W - W_start)` lies between the two books and is the check. The striated sheet's counterpart is
  `StriatedSheet.relax(per_doubling=16)` (`KNOWN_ISSUES.md`, 0.112.1).
- **Tapes that face each other.** A measured tape is not mirror symmetric in the field angle. With every tape
  a sheet, give neighbours opposite `face` and a signed law:
  `law = PowerLaw(KcFromFit(senatore.superox(T), signed=True), n)`, `Sheet(p1, p2, law, group, face=+1)` and
  `face=-1` for the tape that faces it. Each sheet then sees the fit at its own signed angle. With one sheet
  standing for a pair, use the folded law with `senatore.superox(T, f2f=True)` instead. Laws without a tilt
  (Fleiter, Kim) ignore `face`.
- **With an applied field** (`model.Bext`) the supply's work `Wsrctr` is not the whole input: the field's work on
  the currents is the record's `Wext` (rectangle book only). The check of a settled cycle there is the
  magnetisation loop: the loss per cycle equals `-∮ m dB` with `model.moment(x)` at the record times.
- **Record keys:** `help(Model2D.run)` lists them. (`Enet` is a key of `run_circuit` only.)
- Symmetry: `images=Images.quarter_odd()` and the like. It forces some field harmonics to zero whatever the
  conductor does (`Model2D.harmonics` lists which).
- The ready-made benchmark: `rebco_ai.benchmarks.psi_stack.run(ne=100, circuit="INS")`.
- Linear solver: nothing to set. To cross-check a result, set `model.linear = "direct"` before `run` (a dense
  double-precision solve per Newton iteration, 3-5x slower); the two must agree to the Newton tolerance.
  `model.stats` counts the work; `direct_solves` and `poor_preconditioners` above a few percent of
  `linear_solves` mean the run passes through ill-conditioned states (currents far above Ic).

## The same model in axisymmetry (solenoids, pancakes)

```python
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels.log2d import Images

# x is read as the machine axis z, y as the radius r. A turn wound face-on is a sheet along z at its radius.
turns = [Sheet((0.2e-3, 0.02 + j * 0.15e-3), (4.2e-3, 0.02 + j * 0.15e-3), law, group=j, ne=50, grade=0.7) for j in range(20)]
model = Model2D(turns, groups=[dict(circuit=0, weight=1.0)] * 20, metric="axi", images=Images.half_even_x())
out = model.run(current, t_end=200.0, breakpoints=[100.0], record=[100.0, 200.0], dI_max=5.0, dt_max=50.0, report=rep)

x = out[-1]["x"]
model.bz_axis(x, [0.0, 0.01])                 # T on the axis: what a Hall probe in the bore reads
model.field_at(x, z, r)                       # (Bz, Br) anywhere, the axis included
model.psi_at(x, z, r)                         # r A_theta; its contours are the field lines
model.moment_z(x)                             # A m^2 of the whole magnet
```

`field_at` works in the Cartesian metric too (since 0.83.0): `model.field_at(x, px, py, t=None, iron_state=None)`
gives (Bx, By) in the air, with images, iron and, with `t`, the applied field. In both metrics it, `psi_at` and
the field maps are compiled direct sums over the elements spread over numba's threads (`NUMBA_NUM_THREADS`),
without a points x elements matrix; the cost is points x elements x images kernel evaluations, about 25 core-ns
each in the Cartesian metric and 100 to 250 in the axisymmetric one.

- **Units become totals.** A group voltage `u` is the turn voltage in V (not V/m), `M` is in H, and `Q`, `Qtr`,
  `W`, `Wsrc` are in J for the whole magnet (not J/m). Nothing has to be multiplied by a length.
- **Each turn is a closed ring.** Turns in series are one group each with `weight=1.0`, as above: they carry the
  same current and each returns its own voltage. One group for several turns means they are joined in parallel.
  A finite turn-to-turn contact resistance needs circuits with free currents: next section.
- **Symmetry: a mirror about z = 0 only.** `Images.half_even_x()` for a solenoid about its midplane (model the
  half at z > 0), `Images.half_odd_x()` for two coils in opposition. The axis is not a mirror plane. A sheet
  must not lie in the mirror plane or cross it. Records are for both halves; `u` is the full turn voltage.
- **Applied field:** `model.Bext = lambda t: (Bz, 0.0)` is a uniform axial field; a uniform radial field does not
  exist in axisymmetry and is refused. Anything else enters as a potential, `Model2D(..., aext=f)` with
  `f(t, z, r)` returning A_theta at the element centres, for instance of an outer coil:
  `MU0 * I(t) * ring.ring_a_theta(a, z_coil, r, z)` from `rebco_ai.kernels.ring`.
- **No harmonics.** `harmonics` and `moment` are Cartesian and raise here; the four functions above replace them.
- `metric=Axisymmetric(order=12, graded=False)` (from `rebco_ai.em2d`) integrates every pair of elements at
  the full Gauss order, as the research code did: six times slower to set up, same result to 1e-13.

## Circuits with free currents (contact resistance, discharges, decays)

`Model2D.run` prescribes every circuit current. When a current is a RESULT (a no-insulation winding charging
through its contacts, a coil discharging into a dump resistor, a shorted ring decaying), a circuit network
closes the terminals and `run_circuit` steps field and network together:

```python
from rebco_ai.circuits import TurnLadder, turn_contact_resistance

# every turn its own circuit, as in the model above but with one circuit per group
model = Model2D(turns, [dict(circuit=j, weight=1.0) for j in range(20)], metric="axi", images=Images.half_even_x())
R = turn_contact_resistance(rho_ct=1e-8, width=4e-3, perimeter=2 * np.pi * r_turns)     # Ohm per turn
net = TurnLadder(model.nc, turns=range(20), R=R, mult=2, I_T=lambda t: 300.0 * min(t / 10.0, 1.0))

def open_supply(state):                       # an event: the supply is replaced by a dump resistor
    net.extract(R_ee=2e-4)                    # optionally diode=DiodeString(m, I_s)
    return [300.0]                            # the terminal current, now an unknown, starts from the supply's value

out = model.run_circuit(net, t_end=60.0, breakpoints=[10.0], events={30.0: open_supply}, record=[10.0, 30.0],
                        dt0=1e-2, dt_max=1.0, report=rep)
model.trace["I"], model.trace["IT"], model.trace["U"]     # turn currents, terminal current and voltage per step
model.last["Enet"]                                        # J dissipated in contacts, dump resistor, diodes
```

- **Networks** (`rebco_ai.circuits`): `TurnLadder` (turn-level ladder of a metal- or no-insulation winding:
  each turn shunted by its contact, V_k = R_k (I_T - I_k); terminal driven by a supply or closed through a
  resistor and a diode string), `Diagonal` (independent rows alpha V + beta I + gamma = 0 per circuit: a short
  is `(1, 0, 0)`, a resistor `(1, R, 0)`). Your own network is a class with `free`, `nz` and
  `rows(t, dt, V, I, z, z_old)` returning the residual rows and their three Jacobians.
- **A finite contact resistance needs a turn length.** In the axisymmetric metric the perimeter is
  2 pi r. In the Cartesian metric the model is per unit length and has no equation a contact resistance
  could enter, unless the turn length is lumped: `groups=[dict(circuit=k, weight=1.0, ell=P_k), ...]` makes the
  circuit voltage `ell` times the voltage per length (with the return leg as a mirror image, `ell` is the
  length of the whole turn, both legs). `model.Llump` (H, circuits x circuits) adds a lumped inductance, for
  coil ends or leads.
- **Books are totals of the network**: the modelled circuits times `net.mult` (2 when the model is one of two
  identical pancakes in series). `Qtr` and `Enet` are trapezoid books, `Q` Euler's own; where the two differ
  the steps are too long for the loss. Switch a supply off through `events=`, not by a terminal current that
  jumps: the trapezoid books need the power after the switch.
- **Contact heat.** With `thermal=` (`QUENCH.md`) the Joule heat of the ladder's contacts,
  R_k (I_T - I_k)^2, warms the turns: by default each contact the turn it shunts (`contact_heat="turn"`;
  `"split"`: half into that turn and half into the next one of `turns`, which then must be in winding order,
  and whose two end turns then get a half and one and a half contacts; `None`: nowhere; an array of shares
  (turns x circuits) for anything else). `thermal.energy["network"]` is the heat that arrived (one copy of
  the circuits).
- **Contact resistance that follows the temperature.** Give `R` as a function of the contacts' temperatures:
  `R = turn_contact_resistance(lambda T: rho_metal(T) * d, width, perimeter)` for a contact that is a layer
  of metal of thickness d, then `TurnLadder(nc, turns, R, T0=20.0, ...)`. With `thermal=` each contact has
  the temperature of the turn it heats, at the new time level like the conductor's own laws; without, it
  stays at `T0`. No resistivity law for contacts is shipped: it is yours to supply.
- **`scheme="bdf2"`** as in `run`: second order, same cost per step. On a discharge switched by an event,
  steps growing by 1.3 from 5 ms: heat within 4.6 % of the released energy where implicit Euler's two books
  are -12.7 % and +17.3 %.
- **Steps**: `dt0` after every breakpoint or event, growing by `growth` (1.3) to `dt_max` (a number or a
  function of t); halved when Newton fails. `lte=dict(rtol=1e-3)` chooses them by the error instead, which is
  the better choice for a decay with several time constants.
- **Continue from a ramp**: `model.run(...)` then `model.run_circuit(net, t_end, t_start=..., state=model.last)`.
- One step at a time: `model.step_net(...)`, or `model.step_circ(...)` for `Diagonal` rows.
- Example with its report: `examples/ni_pancake_discharge_report.py`.

## Heat conduction in 2D (Cartesian and axisymmetric)

```python
from rebco_ai.materials import thermal
from rebco_ai.thermal import Block, HeatModel, Interface, Robin, axi_width, edge_edge, mesh

tape = thermal.Layup([(20e-6, thermal.Copper(50.0)), (50e-6, thermal.Hastelloy())])
pa, ea = mesh.line((0.0, 0.0200), (4e-3, 0.0200), 24)            # two turns seen edge-on: lines along z at their radius
pb, eb = mesh.line((0.0, 0.02015), (4e-3, 0.02015), 24)
p, eb = np.vstack([pa, pb]), eb + len(pa)
pairs = edge_edge(p, ea, eb, gap=0.2e-3)                         # the two lines face each other
kapton = Interface(pairs, layer=(80e-6, thermal.Kapton()), n_layer=4, width=axi_width(pairs, p))
model = HeatModel(p, [Block(ea, tape, weight=tape.t, axisym=True), Block(eb, tape, weight=tape.t, axisym=True)],
                  interfaces=[kapton], robin=[Robin(nodes, areas, h=2000.0, T_ext=20.0)])
F = model.blocks[0].load(P_e, model.N)                           # W per element -> nodal load
T = model.run(np.full(model.N, 20.0), t_end=0.5, dt0=1e-4, dT_max=1.0, F_of_t=lambda t0, t1: F, report=rep)
model.energy                                                     # stored, source, robin, dirichlet, residual (J)
```

- **Blocks and weights.** A block is a set of lines, triangles (or tetrahedra) with one material law and a
  weight that makes the element measure a volume. 2D Cartesian: triangles `weight=depth` (1 gives W/m and J/m),
  a tape seen edge-on is a line block with `weight=thickness * depth`. Axisymmetric (`axisym=True`, coordinates
  (z, r)): triangles 1, lines the thickness; the circumference is applied for you and results are totals.
  Blocks that share nodes share temperatures. `axis=` gives a direction per element along which `law.k_perp`
  applies (the through-thickness direction of a `Layup`).
- **Insulation between non-matching meshes** is an `Interface` built from `edge_edge` pairs: `h=` a conductance
  per area (a number or a function of T, for instance `thermal.contact_conductance_wf(rho_ct)` from a measured
  contact resistivity), or `layer=(thickness, law)`. `width` is the depth of a Cartesian model and
  `axi_width(pairs, p)` in axisymmetry. `n_layer > 1` resolves the layer through its thickness; do that when
  its diffusion time t^2 cv / k is not short against what you look at (KNOWN_ISSUES 0.11.0 has numbers).
  Choose the `gap` of `edge_edge` above the layer thickness and below the distance to the next-nearest edge.
- **Boundary conditions**: adiabatic by default; `Robin(nodes, areas, h, T_ext)` with `mesh.edge_areas(p, edges,
  axisym=...)` for the areas; held nodes through `fixed=` and `T_fixed_of_t=`.
- **Sources**: `F_of_t(t0, t1)` returns the nodal load in W averaged over the step; `qfun(T)` a
  temperature-dependent one with its derivative. `Block.load` shares an element's power out to its nodes with
  the same shares as the heat capacity; do not split it equally yourself in axisymmetry.
- **Steps**: redone at half length when a node moves more than `dT_max`, growing otherwise; or
  `lte=dict(rtol, atol)`. One step: `model.step(T, dt, F=...)`.
- **Energy** is booked from the enthalpy: `stored = source - robin + dirichlet + residual` holds to rounding,
  and `residual` (what Newton left) should be negligible.
- Not yet: coupling to `Model2D` in one time loop (a quench). The pieces exist on both sides: `Model2D.T` takes
  a temperature per element, and the loss per element goes into `Block.load`.
- Example with its report: `examples/pancake_heat_pulse_report.py`. `mesh.line` with the `ne` and `grade` of an
  `em2d.Sheet` gives the same elements as the electromagnetic model.
