# Quench: temperature coupled to the currents

The conductor's temperature coupled to the currents, in 2D and 3D. Heat conduction alone: `MODELS_2D.md`. The index of the pages is `USAGE.md`.

## Quench: the conductor's temperature coupled to the currents

```python
from rebco_ai.quench.sheets2d import Adiabatic, Conduction
from rebco_ai.materials.critical_current import KcLinearT, KcOfT
from rebco_ai.conductors.sheet import Stabilised

law = Stabilised(KcLinearT(kc_at_T0, T0=20.0, Tc=80.0), n=30.0, t_cu=20e-6, RRR=50.0, T0=20.0)   # REBCO || its copper
model = Model2D([Sheet(p1, p2, law, group=j, ne=12) ...], groups, metric="axi")

th = Adiabatic(model, tape_layup, thickness=tape_layup.t, T0=20.0, cells="sheet", T_stop=250.0)   # fast, conservative
#    Conduction(model, heat_model, {sheet index: its Block}, T0=20.0, T_stop=250.0)               # with heat conduction
out = model.run(current, t_end, thermal=th, report=rep)        # or model.run_circuit(net, t_end, thermal=th, ...)
out[-1]["T"]            # K per element; model.trace["Tmax"]; model.stopped if T_stop was reached
```

- **Two variants, one interface.** `Adiabatic`: no heat leaves a cell (an element, a sheet or a parallel group,
  your choice); exact in energy; the conservative estimate of the hot spot. `Conduction`: a
  `thermal.HeatModel` in which each sheet is a line block with the sheet's own elements (`thermal.mesh.line`
  with the same end points, `ne` and `grade`), plus whatever insulation, interfaces and cooling you give it.
  The example `examples/quench_pancake_report.py` runs both from the same start: adiabatically the hot turn
  reaches 250 K in 48 ms; with conduction to its neighbours it recovers.
- **From a coil** (0.122.44): `CrossSection.heat(model, T0, between=...)` builds the `Conduction` model with its
  lines, blocks and the pairs of facing turns (`COILS.md`: The heat model of a coil in 2D). On any `Model2D`:
  `Conduction.on_model(model, shells, T0, pairs=[(sheet a, sheet b, dict(layer=(t, law), gap=...))])`.
- **Laws that follow the temperature:** `sheet.Stabilised` (power law in parallel with copper of rho(T, B));
  `sheet.OhmicT` (a normal sheet); `critical_current.KcLinearT` (Ic linear from T0 to Tc: a textbook
  approximation, labelled as one) and `KcOfT({T: kc_model})` (interpolation between models at several
  temperatures, the way to carry measured data).
- **How it is coupled:** every step solves currents and temperatures at the same new time by a fixed point
  (at most 4 passes, converged to 0.05 K); a step that moves a temperature by more than twice `dT_max` is
  redone shorter. The loss book `Q` of a step is exactly the heat put into the thermal model.
- **With a circuit (`run_circuit`)** the heat source also holds the Joule heat that the network deposits in
  the conductor: the turn-to-turn contacts of a `TurnLadder` (`MODELS_2D.md`, circuits with free currents). Then
  `energy["source"] + energy["unheated"]` = sheet loss of one copy + `energy["network"]`.
  `examples/ni_pancake_discharge_report.py`: a no-insulation double pancake dumped from 300 A, its turns
  ending at about 28 K from 20 K.
- **Discharges need short steps for the temperature.** The heat of a step is dt x (power at its end). On a
  decay this misses what implicit Euler dissipates numerically: 13 % of the released energy with the default
  step growth of `run_circuit` on a no-insulation discharge, under 3 % with `growth=1.05`, 1 to 2 % with
  `lte=`. Compare `Dnum` with the change of `W` (`KNOWN_ISSUES.md`, 0.15.0). `Dnum` is not heat that could
  simply be added: with a supply connected it is mostly the error of the supply's work book.
- **`T_stop`** ends the run at the hot-spot limit. Without it a runaway is followed to temperatures at which
  no material law means anything.
- **In 3D** (`KNOWN_ISSUES.md`, 0.37.0) the heat model lives on the meshes of the current model:

  ```python
  from rebco_ai.quench.sheets3d import Conduction
  from rebco_ai.materials import thermal as HM
  from rebco_ai.materials.copper import rho_cu

  model = Model3D(tape_mesh, Stabilised(...), volume=block, contacts=[dict(regions=(0, "volume"), rho=5e-12, gap=1e-4)], electrodes=[...])
  th = Conduction.on_model(model, {0: (HM.Layup([(40e-6, HM.Copper(100.0)), (50e-6, HM.Hastelloy())]), 90e-6)},   # region: (law, thickness)
                           volume=HM.Copper(100.0), rho_volume=lambda T: rho_cu(T, 100.0),      # the block heats, and its rho follows
                           contacts={0: dict(h=1e5)},                                           # the electric contact 0 as a thermal one
                           T0=4.2, fixed=cold_nodes, T_fixed=4.2, T_stop=200.0)
  out = model.run(None, t_end, electrode_currents=I_of_t, thermal=th, report=rep)
  out[-1]["temperature"], out[-1]["temperature_volume"]      # K per triangle, per tetrahedron; th.energy is the heat book
  ```

  Heat nodes are the sheets' nodes, then the volume's (`fixed=`, `F_extra=` and your own `interfaces=` use that
  numbering). Thin layers between surfaces: `thermal.face_face(p, tA, tB, gap)` (also a spiral against its next
  wrap), `thermal.edge_face` for the edges of a shell on a surface; both go to `thermal.Interface`.
  `docs/dev/profile_3d/quench_block.py` is a complete case: a tape soldered on a copper block, quenched by a heater.
- **What 2D cannot do:** a cross-section has no direction along the conductor. Every turn is at one state along
  its whole length, so there is no normal-zone propagation along the tape and no quench that starts at a point.
