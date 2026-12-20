# Quench of LTS magnets: design of the 2D model (step 1 of 3)

Status 2026-12-18: design, nothing built but the material fits (`materials/cryo.py`, `docs/dev/CRYO_MATERIALS.md`).
The owner's outline is DECISIONS D61, addendum of 2026-12-18 evening. What ROXIE reads and does is in the private notes
`rebco_ai_private_data/roxie_runs/quench_notes/NOTES.md` (source lines, tables, example inputs).

## 1. What the model is

One slice of the magnet of length `length`, every quantity per metre: "one element of a 3D model", so that step 2 (several
slices along the magnet, conduction and a front between them) adds an index and no new physics.

Coupling of heat and electrodynamics (agreed 2026-12-18): strong in every time step, neither one matrix nor a
co-simulation. One shared, error-controlled time step; inside it a block iteration that has converged before the step
is accepted. The strong links are exact in the Newton step: the windings' resistive voltages and Joule heat with the
circuit currents and the temperatures. The weak links are updated between iterations: Jc(B, T) into the persistent
currents, the copper's resistivity into the interfilament time constant, the coupling losses as heat. The two sides keep
their own discretisations (temperatures on their own nodes, fields on the strand model's points) with transfer operators
between them, as for REBCO; the heat side may sub-step inside a field step where a case shows the need. Waveform
relaxation between separate solvers (STEAM's co-simulation) converges slowly exactly where a quench is tightly coupled,
and is not needed when both solvers are ours.

Unknowns of a time step:

| Unknown | Where | Equation |
|---|---|---|
| B, A_z | every model point (`em2d.strands`) | fields = operators applied to the sources, the yoke eliminated (`IronCoupling`) |
| T | every model point; nodes through every insulation layer; every heater strip | enthalpy balance with conduction |
| circuit currents | one per independent loop | Kirchhoff's voltage law per loop |
| capacitor voltages | one per capacitor | C dU/dt = I |

Sources that depend on them: persistent currents through Jc(B, T); interfilament currents through the matrix resistivity
rho(T, B) in the time constant; interstrand currents (contact resistances taken as constant in T, as ROXIE and LEDET do);
the resistive voltage and the Joule heat of a point above its current-sharing temperature; the coupling losses as heat
(quench-back).

## 1a. What is built, and what it reuses (2026-12-19)

`em2d.strand_quench.StrandQuench`: the strand model with a network (`em2d.strands`, `circuits`) coupled to the toolkit's
heat model. Reused from the REBCO work, not rewritten: `thermal.fem.HeatModel` (enthalpy form, Newton, tabulated exact
enthalpies of `materials.thermal.Law`), `thermal.interface.edge_edge` and `Interface` with `n_layer` for the insulation
between cables and under heaters, and the coupling scheme of `em2d.quench` (field step and heat step iterated to
agreement in every time step). New: `CableLaw` (a cable's copper and superconductor as one medium from the fits of
`materials.cryo`), `current_sharing`, the cables as blocks of two triangles on their bare trapezoids, heaters,
detection. A first version had its own network of thermal nodes; the owner asked whether enough was being reused, it
was not, and that version was removed.

| Piece | Where | Checked by |
|---|---|---|
| One circuits module: nodes and elements (R, L, C, V, switch, diode, winding) and the sheet models' rows; presets for energy extraction, CLIQ, ESC; `rows_for` for the sheet models | `circuits` (`em2d.circuit` keeps the old names) | closed forms on lumped windings; a resistor and a capacitor on a REBCO sheet model |
| The windings' currents as unknowns of the field step, with the yoke in the loop | `em2d.strands.StrandDynamics(drive=Network)` | CLIQ on a cross-section against its lumped inductances (1e-6); the yoke against the one-loop path (2e-7) |
| Second-order heat step (variable-step BDF2 on the enthalpy), for REBCO and LTS | `thermal.fem.HeatModel.step(prev=)`, `run(order=2)`, `em2d.quench.Conduction(order=2)` | exact exponential (order 2), cv ~ T^3 on growing steps |
| Cables and insulation, current sharing, the coupled step | `em2d.strand_quench.StrandQuench` | MIITs integral (0.2 %); energy of a coil quenching on its crowbar (0.4 % with 120 steps, second order) |
| Quench heaters: steel strip behind a resolved sheet, ROXIE's pulse, optional bath | `StrandQuench(heaters=)` | pulse energy as enthalpy; delay against the sheet's thickness |
| Temperature in the persistent currents and in the interfilament time constant (copper fit) | `FilamentMagnetisation.T`, `RoxieCoil.dynamics(filament_twist=)` | quench-back in a fast discharge |
| Detection with validation, switches and heaters timed from it | `StrandQuench.protect` | protected against unprotected quench |
| The page: temperatures, hot spot, MIITs, quench resistance, the circuit that ran with currents and states, MIITs curves | `roxie.write_transient_viewer(quench model, states)` | page data; seen in the browser |
| Electrical order of the turns from the input; load lines per block | `RoxieCoil.electrical_order`, static page | ROXIE's connection plot of the LHC dipole |

Not yet: reading ROXIE's quench tables into these arguments (the heaters' covered conductors, pulse and sheets, the
detection and the dump are given by hand; ROXIE's face codes are not decoded); helium in the cable and a bath on the
coil; the comparison with ROXIE's
own quench output; propagation along the magnet (step 2). `Conduction(order=2)` has no test of its own.

**The reduced strand model in fast transients: repaired 2026-12-19.** With fewer points than strands the coupled
system had a growing mode when the interfilament time constant is long against the step; the LHC dipole with 1 x 5
points per cable failed at its first quench step. Cause: a point's moment stood for several strands but acted on its
neighbours as a point dipole, closer than the size of what it stands for. Now such a point is a uniformly magnetised
CELL of the cable (`StrandOperators(cells=...)`, on by default in `RoxieCoil.dynamics(strands=...)`):

- cell to cell, for pairs closer than four cell diameters and for the cell itself, B <- m is the mean over the target
  cell of the field of the source cell's edge currents: sixteen closed-form segment-pair integrals
  (`kernels.log2d.seg_seg`), symmetric, images included. The cell's own term carries its demagnetising factors.
- of the strands' moments a strand sees its own mu0 M / 2 plus the smeared cell's field less that of the round hole
  it sits in (Lorentz), so the local term is mu0 m (1 / (2 A_strands) - 1 / (2 A_cell)); the interstrand moment is the
  cell's edge currents and has no local term left.
- B <- i is the mean over the cell of a line current's field, A <- m its transpose. The line currents stay lines.

B <- m is then a positive operator (the energy of a magnetised body), whatever the cells' shape. Measured on the
invented coil, discharge with tau = 2 ms, second order: interfilament loss against every strand 0.5 % (2 x 6), 0.6 %
(1 x 6), 1.3 % (1 x 4), 5 % (1 x 2), 21 % (1 point per cable). LHC dipole quench (the run below) with 1 x 5 points:
28.32 MIITs and 201.6 K against 28.29 and 200.7 K with every strand, 292 s against 488 s.
Left: with INTERSTRAND currents, cells wider than three cable thicknesses still blow up in a fast discharge (1 x 2
points on the test coil) and are refused: the currents are still lines with a geometric mean distance. The repair of
that is the same idea for the currents (uniform current density per cell, Galerkin).

**Normal-conducting windings in the cross-section: ESC coils of copper (2026-12-19).** A copper wire is a `Conductor`
without superconductor (`roxie.copper_wire`); `coils.arc_layer` lays a single layer of such wires on a cylinder, and
`RoxieCoil.with_winding(turns, conductor)` adds them to a coil as one more block, which carries no current in the input
(static field, harmonics and margins unchanged) and its winding's current as a section of a `circuits.Network`. In the
strand model a wire is one point and a uniformly magnetised rectangle (wires side by side are closer than a round wire
of their area is wide: as round "strands" the first ESC run failed at the firing instant, the reduced model's disease
again); its eddy currents are an interfilament-like moment with tau = mu0 (w^2 + t^2) / (48 rho) (the mean of the two
directions; with `filament_twist` given). In the quench model it is resistive at any current with its own RRR, a block of
the heat model like a cable, with its enamel turn to turn and the distance found to the coil's outer face as polyimide.
Test on the invented coil: resistance against the copper fit 1e-9, flux of the shorted coil kept to 3e-5, the
capacitor's energy found to 0.9 % (80 steps).

*LHC dipole with four invented ESC coils (a script on private data, not a test).* As on MQXFS9 (A. Haziot, HFM Forum,
26 November 2026): one coil per pole, a single layer of 2.1 x 1.05 mm enamelled wire on the outer layer's outside,
0.25 mm from the insulated coil, from the mid-plane to the pole of the outer layer, the go side on one side of the
pole and the return on the other: 49 turns per side here. Per metre: L of the dipole 6.05 mH, of one ESC coil 2.00 mH,
each coupled to the dipole with 1.84 mH (k = 0.53). The connection is mine and open: each ESC coil on a unit of its
own (`circuits.esc`, 20 mF at 1 kV, all fired at 1 ms; these numbers are invented, not a design), the dipole on its
crowbar, no heaters, no dump. 14.24 m, 11 850 A, 1 x 5 points per cable, persistent and interfilament currents with
their temperatures, coil alone: the ESC currents reach 1257 A at 15 ms, the dipole loses 1650 A in those 15 ms by
flux conservation, its first cables are resistive at 2.5 ms (interfilament loss), every block follows; 19.7 MIITs and
a hot spot of 106 K at 0.5 s (with 1 kA still flowing), the copper coils 96 K. With heaters and dump the same magnet
had 28.3 MIITs and 202 K (above), but that case starts from a quench in one cable, and this one from none.
Page: `LHC_MB_ESC.html`. 230 s of wall clock, of which the field solves 89 000 GMRES iterations: the touching wires
make the local preconditioner poor (392 points that are in no cable).

Also wanted by the owner: ROXIE's load-line plot per block and the classical MIITs curves (both in the pages now).

**First run on a real magnet (2026-12-19, a script on private data, not a test).** The LHC main dipole's quench input
(`MB_heaters.data`: 11 850 A, quench in conductor 25, detection validated after 10 ms, two heater circuits of 32
conductors with 7e5 W/m^2 and 38.5 ms fired 5 ms later, 0.15 ohm after 11 ms behind 15.6 H of the sector, a cold diode
across the magnet), with every strand (8960 points, compressed operators), persistent and interfilament currents with
their temperatures, coil alone (no yoke), 14.24 m, 95 output steps to 0.6 s: 488 s of wall clock.

| | ROXIE 2014 (its output beside the input) | this model |
|---|---|---|
| Validation of the detection | 10.03 ms | 10.1 ms |
| MIITs | 29.61 | 28.29 |
| Hot spot | 243.3 K | 200.7 K |

Not like for like, and the agreement in the MIITs must not be read as a validation: ROXIE propagates the quench along
the magnet from a short initial zone and uses tuning factors on its heat transfer (0.43 heater to coil, 20 turn to turn,
2 along the cable), has the yoke, and lumps the insulation; this model quenches conductor 25 along the whole magnet at
once (more resistance early), resolves the insulation, has no tuning and no yoke. The hot spot here is in the cable that
starts the quench; what limits it is the heaters' delay through 0.195 mm of polyimide, which is in both models.
Where the time went: 240 field steps (646 Newton iterations, 21 384 GMRES iterations on the compressed operators) and
3955 heat sub-steps at the onsets. Two field steps near the end did not converge in 30 Newton iterations and were
halved (residual 1e-5 T at 0.5 kA: the persistent currents' law at low field; to be looked at).

## 2. Heat

- **Points.** The same points as the strand model: every strand, or n x m per cable (`RoxieCoil.dynamics(strands=)`).
  A point's heat capacity is the cable's per unit volume times the area it stands for: copper, superconductor, and the
  voids' filling (helium, epoxy or nothing), from `materials.cryo` with the sources the input names.
- **Inside a cable** the points are tied by a conductance from the strands' copper across the cable (default: so large that
  the cable is isothermal within a time step; a number can be given). With one point per cable this is ROXIE's model.
- **Between cables**: the polyimide of both cables and what lies between them, as a `thermal.interface.Interface` with
  `n_layer` nodes through the thickness (default 6 since 2026-12-20; 3 before, which ignites 8 to 18 % early) and its own heat capacity. ROXIE and LEDET lump the insulation's
  capacity into the turn and take the conductance at the mean temperature; with `n_layer = 0` and `lumped=True` we
  reproduce that for comparisons.
- **Heaters**: a steel strip with its own temperature and heat capacity, an insulation sheet to the coil and one to the
  bath or collar, both resolved through the thickness. Power per area P(t): ROXIE's input gives P0, a time constant and a
  delay; a capacitor bank (U, C, strip resistance with rho(T) of steel) is the alternative, and gives ROXIE's exponential
  when the strip's resistance is constant.
- **Bath**: a Robin condition on the faces the input marks as cooled, off by default (adiabatic), as ROXIE's DISCOO.
- **Enthalpy exact**: the step solves H(T_new) - H(T_old) = dt x (conduction + sources), never cv dT (the trap in the
  parent CLAUDE.md: a lagged cv does not conserve energy).

## 3. The quenched conductor

Per point, with the transport current I, the field B and the temperature T:

- Ic(B, T) from the conductor's fit (`materials.lts`), I_sc = min(|I|, Ic), the rest in the matrix: the electric field
  along the cable is E = rho_Cu(T, B, RRR) (|I| - Ic)+ / A_Cu, the heat E I per metre, the voltage E x length.
  This is current sharing between T_cs and T_c without a switch; above T_c it is the copper alone.
- A smooth version for Newton: the power law E = E_c (I_sc / Ic)^n in parallel with the matrix. Default n = 40 for Nb-Ti,
  30 for Nb3Sn; ROXIE's switch at T_cs (its CURRSH options) is the limit of large n. To be compared on one case.
- The persistent-current model sees the same T: Jc(B, T) falls and the magnetisation dies as the conductor warms.
- The superconductor's heat capacity takes its superconducting branch below T_c(B) (the note's rule). ROXIE's rule,
  "below T_c0 and not yet quenched", is available for comparisons.

## 4. Circuit

Built 2026-12-18: `rebco_ai.circuits` (nodes and elements as in a SPICE netlist; the windings' voltages come from the
field model; the rest of the network is its Thevenin equivalent at the windings in every step; `netlist()` for a page,
`spice()` for another program; presets for energy extraction and CLIQ; tested against closed forms with lumped
windings), with an ESC preset, and joined to `StrandDynamics`: the windings' currents are unknowns of the field step
(`RoxieCoil.dynamics(network, sections=...)`; a CLIQ discharge on a cross-section equals the same network on its lumped
inductances to 1e-6, and with interfilament currents the energy book closes to 3 % of the capacitor's energy). All of
it is built by 2026-12-19, the copper windings last (next paragraph). The text below is the design it follows.

`em2d.strands.Circuit` has one loop. It becomes a small network solved with the fields:

- **Winding sections**: sets of turns in series, each with its flux linkage (weights on A_z, as now) and its resistive
  voltage from section 3. The magnet is one section; CLIQ splits it in two; an ESC coil is a section of its own that
  carries no transport current.
- **Elements**: resistor R(t, I, T), inductor, capacitor (a state), voltage source V(t), switch (opens or closes at a time
  or on an event), diode (ideal with a threshold, by an event), crowbar.
- **Loops** are chosen by the user or built by the presets, and the unknowns are loop currents; a section's current is the
  signed sum of the loops through it. Presets:
  - *energy extraction*: source off and dump resistor in at t_switch; a diode or crowbar across the source;
  - *CLIQ*: C charged to U0 across the taps between two sections, closed at t_CLIQ: currents I_mag + I_C and I_mag - I_C;
  - *ESC*: the magnet onto its crowbar, each ESC coil its own loop with capacitor and free-wheel diode, coupled only
    through the field model (the research repository's `sc2d/models/rs1_esc.py` is the reference);
  - *heaters only*: the series loop with the quench resistance.
- **Detection**: the resistive voltage of chosen sections (or their difference, a bridge) against a threshold, held for a
  validation time; the protection actions are timed from the validated detection, as in ROXIE (QUENCHP).
- The inductive voltages need no inductance matrix: they are rates of the linkages, with the yoke, the magnetisation and
  the coupling currents in them. The differential inductance is an output.

## 5. Time stepping

Variable-step BDF2 with the toolkit's error controller (`LTEController`), on B, A, T and the circuit states; restarts at
the events (switches, heater firing, detection). Events that depend on the solution (detection, a diode) are located by
bisection of the step. ROXIE's quench module is explicit (adaptive RK4, 1e-5 to 1e-2 s); the implicit step is what lets
the insulation be resolved without a stability limit.

## 6. Reading ROXIE's input

To add to `roxie.read` (all present in the LHC dipole's quench inputs, all skipped or refused today):

- `.cadata`: STRAND RRR, the TRANSIENT table, the QUENCH table (material sources by integer, helium share of the voids)
  and the `QuenchMat` column of CONDUCTOR (files of VERSION 11 on);
- `.data`: the blocks QUENCHG (where the quench starts, magnetic length), QUENCHEN (diodes, dump, leads), QUENCHTM
  (thermal options and ROXIE's tuning factors), QUENCHP (detection, heaters), QUENCHS (stepping); `BLOCKOPTION`; the
  design variable `RRR`.
- ROXIE's tuning factors on the heat transfer (HETRQC, HETRTR, HETRLO: 0.43, 20 and 2 in the LHC dipole example) are read
  and reported, and applied only on request: they are fits of a lumped model to measurements, not material data.
- Without a QUENCH table: NIST where NIST has a fit, CUDI for Nb-Ti's and MATPRO for Nb3Sn's heat capacity.

## 7. Checks, in order

1. One adiabatic cable at constant current: the hot-spot temperature against the MIITs integral with the same fits.
2. Two cables and a polyimide layer: the delay of the neighbour's quench against a 1D reference with a fine mesh, for
   n_layer = 0, 1, 3, 6.
3. A linear RLC discharge, a CLIQ unit on two coupled inductors, an ESC coil: against the closed forms; energy balance.
4. The LHC dipole with heaters, dump and cold diode (`MB_heaters.data`, with ROXIE's 2014 output beside it: MIITs 29.61,
   hot spot 243.3 K, validation at 10.03 ms), with ROXIE's lumped options and tuning factors, then with ours.
5. Measured discharges at hand in the papers: MQXFS1 energy extraction, HQ with CLIQ. The measured CLIQ discharge of a
   full-size LHC dipole (Ravaioli et al., IEEE TAS 26, 2016) is not at hand.

## 8. Steps 2 and 3, as far as they shape step 1

- Step 2, the extruded model: slices along z with their own T and quench state, conduction along the cable through the
  copper, the front found by the model or imposed with a velocity (ROXIE's way), the 2D field and coupling losses of step 1
  applied to every slice that has not quenched. Adaptivity in z (p or hp) around the fronts.
- Step 3, a closed 3D coil: needs persistent, interfilament and interstrand currents in 3D by a homogenised cable law.
  Not designed here.

## 9. Open for the owner

1. The quenched conductor: the smooth power law as the default, with ROXIE's switch as an option (taken here), or the
   other way round.
2. ROXIE's tuning factors: not applied unless asked (taken here).
3. Whether the two use-case archives of the ROXIE documentation (11 T and 12 T quench inputs) may be downloaded as
   further examples.
4. Bugs read in the current ROXIE source (`docs/dev/CRYO_MATERIALS.md`): if the MATPRO table lookups are broken as they
   read, reference runs of today's ROXIE with MATPRO copper, epoxy or Nb-Ti cannot be used; a build with gfortran would
   settle it.
