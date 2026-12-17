# Persistent, interfilament and interstrand currents: proposal (2026-12-17)

**Status: a proposal for agreement. Nothing of it is built.** Asked by the owner (2026-12-17): ROXIE's persistent-current
model as the standard; interfilament currents as small LR loops with a time constant of their own, after E. Ravaioli, with
mutual inductances to all others; a proposal for the interstrand currents after a look at Ravaioli, ROXIE and STEAM.

## 1. What exists

| | Persistent | Interfilament | Interstrand |
|---|---|---|---|
| **ROXIE 26.1** (source read) | Filament model, 1D along B, nested current shells with Jc ~ 1/sqrt(B) inside the filament (Aleksa, Russenschuck, Voellinger), or a vector version. Iterated with the field | M = -fill (l/2pi)^2 / rho(B) dB/dt, only the part of dB/dt along B. Computed ONCE per step from transport and iron field; its own field never acts back | Wilson's magnetisation, computed once; or a 3D network per cable with optional inductances, not with nonlinear iron |
| **LEDET** (thesis ch. 4, and the code of 2026-11-30) | Bean-type, from the field of the step before | One LR loop per strand and direction, coupled to the TRANSPORT current only | One LR loop per cable, coupled to the transport current only |
| **STEAM FiQuS** (papers) | ROHM: strand hysteresis fitted to detailed strand models | inside ROHM, with time constants | CATI: the 3D cable reduced to 2D. DISCC: a conductivity tensor of the cable, three fitted scale factors |

Two findings that bear on "fully coupled":
- **LEDET's loops do not see each other.** The thesis says so (p. 96: the coupling between individual loops is neglected), and the
  code has inductances of a loop with itself and with coil sections, no others. Its loop is what we want; the mutual
  inductances between loops are the new part.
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

## 4. Interstrand currents: LR loops with a shape

LEDET's one loop per cable assumes a uniform magnetisation and needs two formulas for L, one for a single cable and one for
a cable in a stack. With mutual inductances between all loops the stack formula would count the neighbours twice.

**Proposed:** the strand current as a function i(u) of the position across the cable, in a few shapes (Legendre polynomials).
A strand moves across at 2w/Lp, passes current to the strands it crosses through N(N-1) contacts Rc per pitch, and closes
at the edges. Along superconducting strands this leaves, per cable,

    (N/(w k)) int i' phi' du  +  (N/w) int phi d/dt [A_total] du = 0,        k = Lp (N - 1) / (Rc w^2)

R from the contacts, L and every mutual inductance from the geometry. **Checked** (`lts_dynamics/iscc_shapes.py`): steady state, three
shapes: Wilson's factor 1/120 exactly. Time constants (Rc = 100 uOhm, Lp = 100 mm, w/h = N/4), ms:

| N | single: LEDET | network (Verweij) | 3 shapes | stack of 15: LEDET | network | 3 shapes |
|---|---|---|---|---|---|---|
| 16 | 2.31 | 3.17 | 3.08 | 10.1 | 10.3 | 10.2 |
| 28 | 8.68 | 11.09 | 10.46 | 55.4 | 52.2 | 48.7 |
| 40 | 19.8 | 23.8 | 22.3 | 163 | 137 | 128 |

The stack comes out of the mutual inductances, without a formula for it. The network columns are Verweij's fits as quoted in
the thesis, so the 1 to 7 % difference may be theirs as much as ours. Below 16 strands the continuous picture is rough (19 % at 8).
- Non-uniform dB/dt across a wide cable is included; Wilson's formulas and LEDET's loop take its mean.
- **Adjacent contacts Ra:** as further loops after Wilson's two formulas (1/6 and 1/8), as ROXIE. Usually small.
- **Reference to check against:** a strand network of one cable, one period, with Rc, Ra and inductances (ROXIE's and
  Verweij's kind), built for tests only. ROXIE's own network can serve as a second one, without iron.
- LEDET's single loop stays available as an option, for comparison with LEDET results.

**Not covered by any 2D model:** currents that close over many pitches because dB/dt or Rc varies ALONG the cable (coil ends,
splices), with time constants of minutes to hours. That is for the 3D stage.

## 5. Persistent currents: ROXIE's model, coupled

- The 1D filament model as published and as ROXIE runs it: magnetisation along B, filament radii, Jc from the fit, the
  history as a stack of reversal fields per strand. Written from the paper and a description; no Fortran is taken over.
- **Coupled by Newton's method** on all B_i together instead of relaxation: near zero field dM/dB is large and plain iteration
  can fail to converge. ROXIE stops at a maximum count in that case and prints a message.
- All neighbours are included, none left out.
- The filaments see the strand's own mean field mu0/2 M, ROXIE omits it. About 9 mT at 0.3 T and 5 mT at 1 T (LHC inner strand, 1.9 K). Proposed: included, with
  a switch that reproduces ROXIE (own field off, near neighbours left out).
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
| 4 | Interstrand shapes | 1/120, the table above, the strand network; LEDET's loop as an option |
| 5 | All together, LHC dipole cycle | against ROXIE, and against measured b3 of the LHC dipoles if the owner provides them |
| 6 | Circuit and quench | after 1 to 5 |

## 8. To be decided by the owner

1. tau as the time constant of a single free strand (section 3)? Proposed: yes.
2. Interstrand currents by shapes, LEDET's loop as the option? Proposed: yes.
3. The strand's own field on its filaments by default, ROXIE's way as a switch? Proposed: yes.
4. 2D complete first, then 3D? Proposed: yes.
5. Which transient data of the LHC cable: ROXIE's table TRANS1 has a filament twist pitch of 4 mm, which gives tau = 2 ms at
   zero field. tau goes with the square of the pitch. Is 4 mm meant?

## Sources

E. Ravaioli, "CLIQ. A new quench protection technology for superconducting magnets", thesis, Twente 2015, CERN-THESIS-2015-091, chapter 4.
A.P. Verweij's network model and M.N. Wilson's formulas as quoted there. ROXIE 26.1.0.b3, source read with the owner's permission.
LEDET (GPL-3.0-or-later), gitlab.cern.ch/steam/steam-ledet, commit b89f7c2. J. Dular et al., arXiv 2411.13347 (CATI) and 2510.24618
(DISCC). M. Aleksa, S. Russenschuck, C. Voellinger, "Magnetic field calculations including the impact of persistent currents in
superconducting filaments" (abstract seen, full text still to be read before step 3).
The figures for the LHC coil come from a script on private data and are not a test yet.
