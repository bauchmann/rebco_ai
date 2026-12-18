# Persistent, interfilament and interstrand currents: proposal (2026-12-17)

**Status: agreed (DECISIONS D61) and built in 2D: `em2d.strands`, `materials.persistent`, `RoxieCoil.dynamics`,
`RoxieMagnet.dynamics`. Not yet: a comparison with a ROXIE run and with a measurement, reading ROXIE's transient tables,
error-controlled steps, 3D. Where this text still says "proposed", read "built as proposed" unless section 4 or 8 says otherwise.** Asked by the owner (2026-12-17): ROXIE's persistent-current
model as the standard; interfilament currents as small LR loops with a time constant of their own, after E. Ravaioli, with
mutual inductances to all others; a proposal for the interstrand currents after a look at Ravaioli, ROXIE and STEAM.

## 1. What exists

| | Persistent | Interfilament | Interstrand |
|---|---|---|---|
| **ROXIE 26.1** (source read) | Filament model, 1D along B, nested current shells with Jc ~ 1/sqrt(B) inside the filament (Aleksa, Russenschuck, Voellinger), or a vector version. Iterated with the field | M = -fill (l/2pi)^2 / rho(B) dB/dt, only the part of dB/dt along B. Computed ONCE per step from transport and iron field; its own field never acts back | Wilson's magnetisation, computed once; or a 3D network per cable with optional inductances, not with nonlinear iron |
| **LEDET** (thesis ch. 4, and the code of 2026-11-30) | Bean-type, from the field of the step before | One LR loop per strand and direction, coupled to the TRANSPORT current only | One LR loop per cable, coupled to the transport current only |
| **STEAM FiQuS** (papers) | ROHM: strand hysteresis fitted to detailed strand models | inside ROHM, with time constants | CATI: the 3D cable reduced to 2D. DISCC: a conductivity tensor of the cable, three fitted scale factors |

Two findings that bear on "fully coupled":
- **LEDET's loops have mutual inductances to the magnet circuit, not to each other.** Read 2026-12-18 in all four sources: the
  Cryogenics paper (80 (2016) 346, section 5.3: the model "neglects the magnetic coupling between individual coupling loops",
  which would need "a radically different mathematical approach"); the IEEE TAS paper (27 (2017) 4000508, section III and
  Fig. 2: "RL dissipative loops mutually coupled with the magnet self-inductance"); the notes Auchmann, Ravaioli, Verweij of
  2013-11-12 (eq. 18 to 24: M'_pb to the circuit currents I_p only); and the code (commit b89f7c2). The mutual inductances the
  owner recalled are these, M_if,b,e: they are what lowers the magnet's differential inductance. Here each loop is coupled to
  the circuit AND to every other loop; LEDET's model is the special case with the loop-to-loop terms set to zero, kept as a switch.
- **ROXIE leaves out magnetised strands closer than one strand diameter** when it adds up their field. In the LHC dipole that
  drops one neighbour per strand on average; the error is 0.16 mu0 M rms against a neighbours' field of 0.27 mu0 M.

## 2. One system for all three

Per strand i the mean field over its cross-section is

    B_i = B_transport,i + B_iron,i + mu0/2 M_i + sum_j G_ij M_j + B_interstrand,i,       M = M_pc + M_if

G is the 2D dipole field. For round strands with uniform M it is exact, not an approximation: such a strand's outside field is
a dipole's, and the mean of a harmonic field over a circle is its value at the centre. mu0/2 M_i is the strand's own.
All three effects act on the same B_i in the same time step, and the iron sees all of them. 2D first.

Size: an LHC dipole quadrant has 1320 strands, 2640 unknowns for M_if and some 120 for the interstrand currents: dense is
enough. Larger coils use the H-matrices that exist.

## 3. Interfilament currents: coupled LR loops

Ravaioli's loop per strand and direction (eqs. 4.19 to 4.21), written with M instead of I = M d: R I + L dI/dt + sum_j M_ij dI_j/dt
+ (transport) = 0 is

    M_if,i = -(2 tau_i / mu0) dB_i/dt                       with the complete B_i of section 2

- **Input is tau:** given directly, or from ROXIE's table: tau = mu0/2 (l/2pi)^2 / (R0 + R1 B), with its filling factor. **tau is the
  time constant of ONE strand ALONE** in a changing field; that is L/R of its own loop, and what a short-sample
  measurement gives.
- **In the coil there is no single tau.** Computed for the LHC dipole coil without iron: the coupled loops have time constants from
  0.06 to 1.94 tau, 78 % of them more than 20 % away from tau. Right after a current step the coupling currents make 6.5 % of
  the bore field, not 4.1 %; the fast part then decays sooner and a slow tail remains (at 4 tau 5.6 times the loss).
- dB/dt is taken as a vector, so a rotating field is right too, which ROXIE's projection on B is not.
- The magnetoresistance makes tau depend on |B_i|: in the Newton iteration.
- Caution: with round strands the positions of a compacted cable overlap slightly (1.065 mm strands, 0.95 mm apart). The system stayed
  positive definite here; the dipole should carry the FILAMENT zone's radius, which is smaller, where it is known.

## 4. Interstrand currents: the strand network of one periodic band

**Decided by the owner (2026-12-18): the network model that is in ROXIE**, after R. De Maria's thesis (Rome 2004): the smallest
periodic unit of the cable, one band of length Lp / N, as a network of superconducting strand segments, cross contacts Rc and
adjacent contacts Ra. In the cross-section the strand currents are line currents; the currents through the contacts, which
flow across the plane, make no field in 2D and are not represented there.

How it enters the coupled system. If the state is the same in every band, a strand that moves on by one position carries what
the strand before it carried there, less what left through the contacts. That leaves **one unknown per strand position, N per
cable**, with zero sum: the strand's line current, at the place where the strand already is for the persistent and
interfilament currents. Per cable

    R I + (Lp / N) d/dt [A_z,total at the strands, less its mean] = 0

R from the contacts by Kirchhoff's laws (symmetric, positive), and A_z of ALL currents and magnetisations of section 2, with
the 2D kernel: no inductance formulas for strand segments, no sparsification, and the iron in it.

**Checked** (`lts_dynamics/iscc_network.py`, Rc = 100 uOhm, Lp = 100 mm, w/h = N/4, one cable alone):

| N | steady magnetisation over Wilson's 1/120 formula | time constant, ms | Verweij's fit, ms |
|---|---|---|---|
| 8 | 0.90 | 0.51 | 0.53 |
| 16 | 1.006 | 2.91 | 3.17 |
| 28 | 1.017 | 10.26 | 11.09 |
| 40 | 1.016 | 22.1 | 23.8 |

- What it has that the magnetisation models have not: a time constant of its own for every mode, the current of every strand, Ra
  in the same network, Rc that varies across the cable or at random, and a field that is not uniform across a wide cable.
- What is new against ROXIE: the inductances of all cables on each other, the iron (ROXIE's network excludes nonlinear iron), and
  the solution in the same Newton step as the persistent and interfilament currents.
- Size: 28 or 36 unknowns per cable, 5280 for the 160 turns of an LHC dipole quadrant, on top of 2640 for the interfilament loops.
- **The first proposal here, a few shape functions per cable, is withdrawn as the model.** It is the same physics in the limit of
  many strands (`lts_dynamics/iscc_shapes.py`: 1/120 exactly, time constants within 2 % of this network for 28 and 40 strands) and
  could serve later to make large models smaller.
- LEDET's single loop per cable and Wilson's magnetisation stay available for comparison with LEDET and ROXIE results.
- Still to be read in the thesis before building: how ROXIE's network places the contacts in a band (the check above took the two
  bottom strands a top strand crosses per band), and its treatment of the edges.

**Not covered by any 2D model:** currents that close over many pitches because dB/dt or Rc varies ALONG the cable (coil ends,
splices), with time constants of minutes to hours. The thesis has them in its 3D chapter; for our 3D stage.

## 5. Persistent currents: ROXIE's model, coupled

**Agreed by the owner (2026-12-18):** ROXIE's model with its full history dependence, solved directly by Newton's method,
simultaneously with the interfilament and interstrand currents, and represented in the cross-section by a dipole moment.
- The 1D filament model as published and as ROXIE runs it: magnetisation along B, filament radii, Jc from the fit, the
  history as a stack of reversal fields per strand. Written from the paper and a description; no Fortran is taken over.
- **The dipole.** ROXIE puts two line currents a quarter of a strand diameter apart, current times distance being the moment, and
  leaves out strands closer than one diameter. Here the dipole itself, the limit of that pair: for a round strand with uniform
  magnetisation it is the exact outside field, so no neighbour needs to be left out. A switch reproduces ROXIE's pair and rule.
- Newton needs dM/dB of the history model, which is not smooth where a reversal layer is wiped out: a semismooth Newton with a
  line search; if that should not converge at a step, the step is halved, not accepted.
- The filaments see the strand's own mean field mu0/2 M, ROXIE omits it. About 9 mT at 0.3 T and 5 mT at 1 T (LHC inner strand,
  1.9 K). Proposed: included, with the same switch.
- Not included, as in ROXIE: the effect of the transport current on the filament magnetisation.

## 6. Time stepping, output, loss

- BDF2 with short steps after corners, as the toolkit does elsewhere; the linear part is factorised once per step size.
- Excitation: a current cycle (ROXIE's time table can be read), later the circuit that `em2d.circuit` has, so that the
  differential inductance and quench-back follow from the same equations.
- Per strand and per cable: M, loss split into hysteresis, interfilament and interstrand. Check at every step: work of the
  supply = change of field energy + the three losses.
- Harmonics over the cycle, each contribution separately, and the viewer with M and loss as further choices.

## 7. Order of work

| Step | Content | Done when |
|---|---|---|
| 1 | Strand-to-strand field operator, iron included | equals a fine sheet model of magnetised strands |
| 2 | Interfilament loops | one strand: exact exp(-t/tau); slab of strands; LEDET numbers with the coupling off; energy balance |
| 3 | Persistent currents | strand by strand ROXIE's M with the switch on; then the difference coupling makes to b3, b5 at injection |
| 4 | Interstrand network | Wilson's formulas, Verweij's time constants, ROXIE's own network without iron; then stacks and the iron |
| 5 | All together, LHC dipole cycle | against ROXIE, and against measured b3 of the LHC dipoles if the owner provides them |
| 6 | Circuit and quench | after 1 to 5 |

## 8. Decisions

Agreed (2026-12-18): persistent currents as in section 5; interstrand currents by the network of section 4; interfilament
currents as LR loops with mutual inductances to all others.

Open:
1. tau as the time constant of a single free strand (section 3)? Proposed: yes.
2. The strand's own field on its filaments by default, ROXIE's way as a switch? Proposed: yes.
3. 2D complete first, then 3D? Proposed: yes.
4. Which transient data of the LHC cable: ROXIE's table TRANS1 has a filament twist pitch of 4 mm, which gives tau = 2 ms at
   zero field. tau goes with the square of the pitch. Is 4 mm meant?

## 8a. Against ROXIE's own transient run (2026-12-18)

ROXIE 26.1 (Docker), LHC main dipole coil without iron, both apertures; all blocks 0 to 11.85 kA at 10 A/s, then 600 s
of flat top; 80 steps; ROXIE's stock transient table (Rc 1 micro-ohm, Ra 0.1 micro-ohm, filament twist pitch 4 mm,
matrix 1.24e-10 + 9e-11 B ohm m, fill 0.5), cable pitches 115 and 100 mm, magnetisation fit FIT1 with 5 % degradation,
1.9 K. Ours: every strand (2640 and their images), the same time grid, BDF2 restarted at the corner. Multipoles about the
aperture's centre at 17 mm, of the effect alone.

| | ROXIE | ours | |
|---|---|---|---|
| Persistent: energy over the run, J/m | 168.63 | 169.08 | +0.27 % |
| Persistent: B3 at 11.85 kA, mT | 0.11103 | 0.11111 | |
| Persistent: B3 at 760 A, mT | 0.5598 | 0.5701 | +1.8 %: the strands' field on each other and on themselves |
| Interfilament: energy, J/m | 0.0836 | 0.0845 | multipoles equal to the digits printed |
| Interstrand network: energy, J/m | 351.51 | 351.92 | +0.12 % |
| Interstrand network: B1 / B3 on the ramp, mT | -4.161 / -0.320 | -4.105 / -0.305 | |
| Interstrand: B1 30 s / 120 s into the flat top, mT | 0 / 0 | -0.613 / +0.012 | ROXIE's network is resistive: no time constant |
| All three: energy, J/m | 520.22 | 521.33 | +0.21 % |
| All three: interstrand B3 at 760 A, mT | -0.320 | -0.345 | the effects act on each other; in ROXIE they add |
| Wall clock per case, s | 65 to 300 | 4 to 36 | 1.8 s with 1 x 5 points per cable |

- ROXIE's Wilson option gives 379.84 J/m, 8 % above its own network; our two-pattern model 341.09 J/m, 3 % below ours.
- What the comparison corrected in our model: two adjacent contacts per strand and band (10 % in the interstrand loss).
- What it showed of ROXIE's: the interfilament and interstrand magnetisation vanish at the first step of a flat top, the
  network's line currents do not enter the iron's source term, and the first time step has no network currents at all.
- With the yoke (the same run in the two-in-one yoke, 12 000 triangles on our side): ROXIE 174.91 + 0.0964 + 446.34 =
  621.35 J/m (persistent, interfilament, interstrand); ours with every strand 175.51 + 0.0974 + 447.17 = 622.78 J/m
  (+0.23 %), with 1 x 5 points per cable 621.98 J/m. Wall clock: ROXIE 1600 s, ours 87 s (1 x 5) and 105 s (every strand) since the
  iron's Jacobian is factorised in the order of its shape (`em2d.iron._BorderedLU`, 0.2 s against 1.2 s per factorisation;
  the iron's 72 fresh solves were nearly all of 410 to 430 s before, with the same figures to every digit printed). B3 of the strands' sources (ours: in free space, the iron's answer to them not included in
  `harmonics`) against ROXIE's difference with and without the effects: 0.103 / 0.110 mT at 760 A, -0.246 / -0.262 mT
  at 11.85 kA.
- Differential inductance of the dipole from the flux linkage: 6.94 mH/m at 0.5 kA, 6.48 at 11.8 kA.
- Not compared: ROXIE's network with inductances (LICCIND: killed in Docker at the second step, exit 137), a measurement.
- Open question to the owner: the stock table's filament twist pitch of 4 mm makes the interfilament loss 2000 times
  smaller than the persistent one; 15 to 18 mm (E. Ravaioli's thesis, table 5.1) gives 14 to 20 times more.

## 9. Quench of LTS coils: plan (not built)

The owner's outline (2026-12-18): what was done for REBCO carries over; the extruded 2D model first (ROXIE's approach, for
when the coil ends are not designed yet), then the full 3D model with ends. New against ROXIE: several nodes through the
polyimide between turns, for the turn-to-turn propagation; later some helium inside the cable.

What exists in the toolkit and is reused, not duplicated:
- `thermal.fem.HeatModel` with `Block`s and `thermal.interface.Interface`: a thin layer between non-matching meshes with
  its conductance k(T) / t, its own heat capacity, or resolved through its thickness (`n_layer`). `edge_edge` pairs the
  faces of two cable blocks in 2D. Enthalpy-exact heating (`heatfem` trap in the parent CLAUDE.md).
- `materials.thermal`: copper (NIST), G10, polyimide, stainless steel, `Layup` for composites; `materials.copper.rho_cu(T, RRR, B)`.
- `em2d.strands`: coupling losses per point and cable as heat sources (quench back), `Circuit` for the discharge with a
  resistance R(t, I), Jc(B, T) in the persistent currents.

What is missing:
1. Heat capacities of Nb-Ti and Nb3Sn, and the cable's other materials. Source, by the owner's decision of 2026-12-18:
   G. Manfreda, "Review of ROXIE's material properties database for quench simulation", CERN TE-MSC Internal Note
   2011-24 (EDMS 1178007), with the formulas taken from ROXIE's `roxieMAT.f90`, because the note has one or two
   misprints that the code does not. Per material the note gives several fits (CUDI, MATPRO, NIST, CryoComp): copper
   cp, k, rho; Nb-Ti and Nb3Sn cp (superconducting and normal, with field); polyimide cp and k; G10 cp and k; epoxy cp;
   helium cp; stainless steel cp. To settle before the port: the two copies of the Fortran at hand differ in substance
   (the ROXIE source tree's against the 2016 copy next to the note: the logic of the superconducting branch, and Nb3Sn
   MATPRO above 400 K reads `234.89 + 0.0425` in the tree and `234.89 + 0.0425 T` in the 2016 copy), so every fit is
   checked against the note, the other copy and continuity at its break points, and each difference is listed.
2. A cable as a composite conductor: copper, superconductor, voids with or without helium, per cable its own block of
   triangles from the turn's four corners; the turn-to-turn and layer-to-layer polyimide as interfaces with n_layer >= 3.
3. The quenched state: current sharing between Tcs(B, I) and Tc(B), Joule heating rho_Cu(T, B) I^2 / A_Cu, and the
   resistive voltage per metre into `Circuit.R`.
4. Along the magnet: in the extruded model either everything quenches at the heater's or CLIQ's time, or a front moves
   with a velocity from the cable's own data (ROXIE's way); in 3D the conduction along the cable is in the model.
5. Protection: heaters as heat sources behind a polyimide layer; CLIQ as a capacitor across part of the turns (the
   circuit then has two currents); energy extraction is `Circuit.R(t)`.

Validation in sight: E. Ravaioli's CLIQ tests. The thesis copy at hand (2015 draft) has only simulations of the 15 m LHC
dipole (section 5.3.1: 98 mH, 11.85 kA, filament twist pitch 15 and 18 mm, RRR 150); the measured discharge is in a
later paper (Ravaioli et al., IEEE Trans. Appl. Supercond. 26 (2016), first CLIQ test on a full-scale LHC dipole), not at hand.

## Sources

E. Ravaioli, "CLIQ. A new quench protection technology for superconducting magnets", thesis, Twente 2015, CERN-THESIS-2015-091, chapter 4.
A.P. Verweij's network model and M.N. Wilson's formulas as quoted there. R. De Maria, "Time transient effects in superconducting
magnets", tesi di laurea, Roma La Sapienza 2003/04 (chapters 7 to 9 read). ROXIE 26.1.0.b3, source read with the owner's permission.
LEDET (GPL-3.0-or-later), gitlab.cern.ch/steam/steam-ledet, commit b89f7c2. J. Dular et al., arXiv 2411.13347 (CATI) and 2510.24618
(DISCC). M. Aleksa, S. Russenschuck, C. Voellinger, "Magnetic field calculations including the impact of persistent currents in
superconducting filaments" (abstract seen, full text still to be read before step 3).
The figures for the LHC coil come from a script on private data and are not a test yet.
