# A striated tape as an anisotropic sheet with a filament cell: the formulation, for agreement

**Status: a proposal. Nothing is built.** The owner's go-ahead (2026-11-29, relayed by the coordinating session:
"1 and 2 go ahead") was for "yes, with the formulation agreed first". This note is that formulation. Section 9
lists what needs his word; implementation starts after it.

Background: section R2 of `homogenisation_corc_proposal_main.md` (shared notes of the coordinating session) and
`rebco_cable/docs/HOMOGENISATION.md`. Cable definitions and cable studies stay in `rebco_cable` (D24); what is
described here is a sheet law and a region type of `Model3D`, usable for any striated tape.

## 1. Why

A striated tape is filaments of width w_f separated by grooves of width g, period a = w_f + g (0.2 to 0.4 mm).
The resolved model meshes every filament and groove. On the cable project's design S (132 tapes, 5 filaments
each) that is 118 272 triangles, over a quarter of them groove needles 10 um wide, and it is the grooves and the
filament width that set the mesh, not the physics on the scale of the cable. The scale ratio is a over the
length on which the normal field changes along a tape (half a pitch, about 10 mm): 0.02 to 0.04.

## 2. The split

The resolved unknown is the stream function T on the tape, K = n x grad T. Local coordinates: s along the
filaments, y across. In the resolved solution T is nearly constant across a groove (no current flows along a
groove) and changes by the filament's net current I_f across a filament.

    T(s, y) = Tm(s, y) + Tc(s, y)

- **Tm, the macro part:** smooth; at the groove centres it equals T. Its currents are the smeared net current
  of the filaments, Km_s = -dTm/dy = I_f / a, and the current crossing from filament to filament,
  Km_y = dTm/ds. It carries the transport current, its distribution among the filaments, and the coupling
  currents.
- **Tc, the cell part:** zero at the groove centres. It is the redistribution of a filament's current inside its
  width: the filament's magnetisation at fixed net current.

The stream function is the normal magnetic moment per area. The cell mean Mc = <Tc> is therefore the moment
density of the filament magnetisation, and **the macro field sees Tm + Mc**: the field of a periodic row of
zero-net-current patterns decays over a distance a except for its mean moment.

## 3. The macro problem

Unknown: Tm at the nodes of a triangle mesh of the whole tape, with no groove meshed; the same weak form as now
(`Model3D`), with the tape's edges as boundaries as now.

    int (n x grad v) . E dS = - int v d/dt Bn[Tm + Mc] dS        for every test function v

Bn is the normal field of the applied field and of all sheets' Tm + Mc. The law is anisotropic:

    E_s = E0                       from the cell (section 4), a function of the HISTORY of (Km_s, Bm, Km_y)
    E_y = (R_g g / a) Km_y + E_y,fil      the groove in series with the filament

R_g is the groove's sheet resistance (as in the resolved model's Ohmic region). E_y,fil is the filament's own
resistance to a crossing current (section 5, point 3).

Mc enters the flux term only. It is known per element from the cell; it is projected to the nodes (a lumped
average), so that Tm + Mc is again a nodal stream function and the inductance operator, its compression and
the field evaluation for Kc(B) are used as they are. At an edge node of the tape the projected Mc is a line
current along the edge: the correct far field of the outermost filament's magnetisation.

## 4. The cell problem

One filament, -w_f/2 < y < w_f/2, in a periodic row of period a; the variation along s is neglected inside the
cell (that is the scale ratio of section 1). Unknowns: the current density along the filament K(y) at N_c points
(12 to 20) and the uniform E0.

    E(y) = E0 - y dBm_n/dt - d/dt a_c[K - Km_s](y),        E(y) = rho(|K|, B, T) K(y),      int K dy = a Km_s

- Bm_n: the macro normal field at the cell (applied plus all sheets' Tm + Mc), taken uniform over the cell.
- a_c: the vector potential of the periodic row of the cell's fluctuation K - Km_s, kernel
  -(mu0 / 2 pi) ln |2 sin(pi (y - y') / a)|. Its normal field has zero mean over the cell, so nothing is counted
  twice: the mean is the macro's, the fluctuation the cell's.
- rho: the power law of the resolved model, with Kc(|B|, angle) at B = Bm + the cell's own normal field at y.

Returned to the macro model per element and step: E0; the moment density Mc = (1 / a) int y K dy; the
dissipation (1 / a) int E K dy (the cell average of the product, not the product of the averages); and the
derivatives of E0 and Mc with respect to Km_s and Bm_n for Newton.

The cell state K(y) is a history variable of the macro element. It is advanced with the macro step by the same
time integrator, inside the macro Newton iteration, and eliminated element by element (the cells do not couple
to each other except through the macro unknowns).

## 5. Choices I recommend, each of which could be made otherwise

1. **The macro field sees Tm + Mc** (section 2), not Tm alone. Without Mc the filament magnetisation would cost
   loss but screen nothing and give no moment: the field quality would miss it entirely.
2. **The cell is 1D and periodic for the inner filaments; the two edge filaments get a second kind of cell**, a
   row that ends on one side (the same equations with the kernel of a half-infinite row). With 5 filaments per
   tape, as in design S, two in five are edge filaments, so "periodic everywhere" would be wrong for 40 % of
   the conductor. *Alternative:* periodic everywhere and accept the error (R2 estimated 1/10 for 10 filaments).
3. **The crossing current enters the cell's law through |K|^2 = K(y)^2 + Km_y^2**, with Km_y uniform over the
   cell, and the filament adds E_y,fil = (1 / a) int rho dy Km_y. That is the resolved model's isotropic power
   law, kept. It makes a filament that carries a large crossing current lose critical current along itself, as
   it does in the resolved model near the ends of a tape. *Alternative:* neglect it (E_y purely ohmic), which is
   simpler and wrong only where Km_y approaches Kc.
4. **Kc in the cell takes the macro field vector plus the cell's own normal field.** At low field the
   filament's self field is not negligible beside the applied one, and the resolved model has it. D26 (raw or
   self-field-corrected fit) applies unchanged and is asked per run as now.
5. **Nested solution with exact elimination** (section 4): one small implicit solve per macro element per Newton
   iteration, compiled. *Alternative:* cell unknowns in the global vector, which changes nothing in the result
   and makes the preconditioner harder.
6. **Mc is lumped to the nodes.** *Alternative:* piecewise constant per element, whose field is a loop current
   around every element: singular, and it would need a new kernel.

## 6. What the model cannot do, by construction

- **Grooves that conduct well.** As R_g goes to zero the filaments act as one tape and the magnetisation is the
  full width's. The ansatz (Tc zero at every groove) does not contain that state. The model is for coupling time
  constants short against the cycle, or coupling currents small against Kc; the frequency response of section 7
  measures where it stops.
- **Superconducting bridges between filaments** (the SCSC samples with bridges): a bridge is a local
  superconducting path across a groove. Not in the first version.
- **Variation along the filament on the scale of a:** the ends of a tape, a notch, a defect. There the resolved
  model is the tool.
- **Fewer than about 5 filaments:** no separation between the cell and the tape.

## 7. Verification, in this order, against cases that exist

| # | Case | Reference | What it checks | Asked for |
|---|---|---|---|---|
| A | the cell alone: a periodic row of strips in a normal AC field, constant Kc | Mawatari's closed form for an array of strips (Phys. Rev. B 54 (1996) 13215: cited from memory, to be checked against the paper before it is used); for a/w_f large, Brandt's single strip | the cell's kernel and E-J solve | 1 % of the loss per cycle at 0.2 to 2 times the penetration field |
| B | one straight striated tape, 10 filaments, normal field AC and transport current | the resolved `Model3D` of the same tape (as ROADMAP B1, which the 2D solver confirms to 0.2 %) | the split, Mc in the field, edge cells | loss and moment over a cycle within 3 %; per-filament currents within 5 % of Ic |
| C | the SCSC benchmark, one layer of three tapes without bridges (`benchmarks/scsc`) | the resolved model: AC loss 1.3765e-3 J/m per cycle at 50 mT; coupling time constant and geometry factor from `em3d.ac` | the helical geometry and the coupling currents | hysteresis loss within 3 %; time constant within 10 % |
| D | design S, 3 layers, the first ramp of an HTS14 turn | the cable project's resolved run (13.408 J/m; `rebco_cable`, run there, D24) | a cable in a magnet's field, Kc(B, angle), transport current | loss within 5 % |

A and B are unit tests in this repository; C a reference test; D is the cable project's. If B fails its 3 % the
work stops there and the reason is reported before C is tried.

## 8. Cost, as an estimate only

One macro element per filament width across the tape is not needed: Tm is smooth, so 4 to 6 elements across a
tape of 5 to 10 filaments, and no needles. Design S would go from 118 272 triangles to roughly 15 000, each with a
cell of 16 unknowns solved locally. Not measured; the cell solves are the new cost and are local.

## 9. For the owner to agree

1. The split and that the macro field sees Tm + Mc (sections 2 and 3; choice 1).
2. Two kinds of cell, periodic and edge (choice 2), or periodic everywhere.
3. The crossing current inside the cell's law (choice 3), or a purely ohmic E_y.
4. The cell's own field in Kc (choice 4).
5. The limits of section 6 as the stated scope of a first version, bridges left out.
6. The verification cases and thresholds of section 7, and that B decides whether the work goes on.
