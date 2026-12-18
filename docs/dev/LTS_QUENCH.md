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

## 1a. What is built, and what it reuses (2026-12-18)

`em2d.strand_quench.StrandQuench`: the strand model with a network (`em2d.strands`, `circuits`) coupled to the toolkit's
heat model. Reused from the REBCO work, not rewritten: `thermal.fem.HeatModel` (enthalpy form, Newton, tabulated exact
enthalpies of `materials.thermal.Law`), `thermal.interface.edge_edge` and `Interface` with `n_layer` for the insulation
between cables, and the coupling scheme of `em2d.quench` (field step and heat step iterated to agreement in every time
step). New: `CableLaw` (a cable's copper and superconductor as one medium from the fits of `materials.cryo`),
`current_sharing`, and the cables as blocks of two triangles on their bare trapezoids.
A first version had its own network of thermal nodes; the owner asked whether enough was being reused, it was not, and
that version was removed before it was merged (it also stalled where the heat model's tabulated enthalpy does not: at
the 0.4 % jump of Nb-Ti's heat-capacity fit at 51 K).
Two circuit modules existed side by side; since 2026-12-19 they are one, `circuits` (`em2d.circuit` keeps the old names):
resistors, diode strings, the turn ladder of no-insulation coils) and `circuits` (nodes and elements with capacitors and
switches, for the strand model). The first says in its own text that node networks with capacitors were missing.

Checked: one adiabatic cable against the MIITs integral (1 % with 600 implicit Euler steps); the invented coil at 8 kA
quenching on its crowbar: the field's energy is found as enthalpy, crowbar heat and remaining field to 4 % with 120
steps, first order in the step. Not yet: heaters, a bath, helium, the temperature in the persistent currents and in the
interfilament time constant, a second-order heat step (the heat model is implicit Euler), detection.

Also wanted by the owner, after the model is complete: ROXIE's load-line plot per block (one load line through the peak
field of every block against that block's critical-current curve), and the classical MIITs curves as a default graph of
a quench study (hot-spot temperature against the integral of I^2 dt for a number of fields from zero to the peak field,
the number chosen by the reader; in kA^2 s where MA^2 s is too coarse).

## 2. Heat

- **Points.** The same points as the strand model: every strand, or n x m per cable (`RoxieCoil.dynamics(strands=)`).
  A point's heat capacity is the cable's per unit volume times the area it stands for: copper, superconductor, and the
  voids' filling (helium, epoxy or nothing), from `materials.cryo` with the sources the input names.
- **Inside a cable** the points are tied by a conductance from the strands' copper across the cable (default: so large that
  the cable is isothermal within a time step; a number can be given). With one point per cable this is ROXIE's model.
- **Between cables**: the polyimide of both cables and what lies between them, as a `thermal.interface.Interface` with
  `n_layer` nodes through the thickness (default 3) and its own heat capacity. ROXIE and LEDET lump the insulation's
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
inductances to 1e-6, and with interfilament currents the energy book closes to 3 % of the capacitor's energy). Still to
do: normal-conducting windings in the cross-section (ESC coils of copper, as on MQXFS9: the owner's use case is the LHC
dipole with such coils on its outer diameter), the yoke with several windings, detection events, the circuit view in
the pages. The text below is the design it follows.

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
