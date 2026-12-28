# The conductor interface: a proposal to be agreed before any code (D60 step 4, REORGANISATION step G)

**Status: agreed by the owner on 2026-12-28 (DECISIONS D70), all seven questions, the fourth after an explanation of its wording. Nothing of it is built yet.** It is the one step of the reorganisation that is a
formulation step, so it waits for the owner. Section 4 has the seven questions; each comes with a recommendation,
so "agreed" or a number with a correction is enough of an answer.

("Field" in the first version of this note meant a data member of an object, an unlucky word in this subject; it
is "stored property" now.)

The aim (D60): LTS and HTS conductors side by side, and a model that never asks which superconductor it holds.

## 1. What the models ask of a conductor today

Read from the code at 0.122.9. K: sheet current density (A/m); I: current of a strand or cable (A).

| Asked | Coated-conductor sheet | Round strand, Rutherford cable |
|---|---|---|
| critical current | `law.kc(Bt, Bn, T=None)` -> A/m (`conductors/sheet.py`) | `Conductor.jc(B, T)` -> A/m2, times `area_sc` by the caller (`conductors/rutherford.py`, `materials/lts.py`) |
| margin | none | `jc.tcs(B, J)`, `jc.quench_field(B, J, T)` |
| E(J) and its slope | `law.E(K, kc, aux=None)` -> (E, dE/dK), signed, Ec = 1e-4 V/m | `current_sharing(I, Ic, rho, A_cu, n=None, Ec=1e-5)` -> (E, dE/dI), of abs(I) (`quench/strands.py`) |
| the metal in parallel | `law.aux(Bt, Bn, T)`: a RESISTANCE in `OhmicT`, a CONDUCTANCE in `Stabilised`; or the attribute `g_cu` | `rho(T, rrr, B)` and `area_cu`, put together by each caller |
| magnetisation | resolved: it is the solved K | `FilamentMagnetisation.start / moment / commit`, the history in the caller's state |
| coupling inside the conductor | none (striation: in the mesh or in `StriatedSheet`'s cells) | `tau(B, T)`, a closure built in `coils/coil.py` |
| cable network | contacts of the model (`Model3D(contacts=)`, ohm m2) | `band_conductance(n_strands, twist_pitch, Rc, Ra)`; twist pitch, Rc and Ra are arguments of `Coil.dynamics`, not of the cable |
| heat capacity, conduction | `Layup.cv, h, k, k_perp`, given to the heat model separately from the law | `CableLaw.cv, h, k` (no `k_perp`), built inside `StrandQuench` |
| heat generation | the model forms E K per element | `StrandQuench.joule(I, T, B)` |
| hot spot | `Adiabatic` marches in time | `miits(A_cu, A_sc, B, T, rrr, superconductor=)` |
| temperature | an argument of `kc` and `aux`, per element; `None` is the law's own | an argument of `jc` and `rho`, AND the attributes `sd.T_points`, `sd.pc.T`, which the quench model overwrites in every iteration |

Where a model branches on the type of what it holds (each is a place the interface has to make unnecessary):
`isinstance(law, PowerLaw)` and `hasattr(law, "n")` to find the stiff elements (2D and 3D, with different tests);
`hasattr(law, "aux")`, else `getattr(law, "g_cu", 0.0)`, for the parallel conductance; `field_dependent`, which a law
without the attribute is taken to have in 2D and not to have in 3D; `c.normal` and `c.jc is None` in six places of
`coils/coil.py`; the superconductor's heat capacity chosen by a string (`superconductor="nbti"`), not by the
conductor; `law.f_cu` read from a thermal law by the front tracker.

Three things that are one physical quantity written twice with different numbers or conventions:

1. **The law of a superconductor with metal in parallel.** `PowerLawCu`, `Stabilised` and `current_sharing` solve
   the same equation, E = Ec (I_sc / Ic)^n with I = I_sc + E A / rho. The sheets' is signed and has Ec = 1e-4 V/m,
   the strands' is of abs(I) and has Ec = 1e-5 V/m.
2. **Copper's resistivity.** The sheets use `materials.copper.rho_cu` (NIST), the strands `materials.cryo` (ROXIE's
   database): the same form at zero field, a different magnetoresistance (ALGORITHMS dup. 38).
3. **The average of a composite for heat.** `Layup` (layers by thickness) and `CableLaw` (parts by share), dup. 37.

## 2. Proposal: one object per conductor type, five answers

`conductors/` holds one class per TYPE. A model is given conductors and calls only the methods below.

| Class | Is | Built from |
|---|---|---|
| `Tape` | a coated conductor: width, layers (substrate, REBCO, silver, copper), a Kc fit, n | `sheet.py`'s laws, `Layup` |
| `Strand` | a round composite: diameter, copper ratio, filament diameter, twist pitch, a Jc fit, n, RRR | `rutherford.Conductor`'s strand fields, `FilamentMagnetisation`, the `tau` closure |
| `Rutherford` | strands in a keystoned two-layer cable: `Strand`, number, envelope, Rc, Ra, insulation | `rutherford.Conductor`'s cable fields, `band_conductance` and the other network functions of `em2d/strands.py` |
| `Stack`, `Roebel`, `Helical`, `Meander` | tapes on a 3D path with their contact resistance | the generators of `tape_cables.py`, which stay functions and gain the tape and the contact as arguments |
| `Wire` | a normal conductor (copper wire, a busbar, a shim) | `copper_wire`, `Ohmic`, `OhmicT` |

The five answers, the same for every class. `B` is the field in the conductor's own frame (for a tape: along the
face and normal to it; for a strand only its size matters), `T` an array per element or point, never an attribute.

1. **`critical(B, T)`**: the critical current in the conductor's own measure, A/m of width for a tape and A for a
   strand or a cable, and the n-value there. The measure is the one the model's unknown has, so no model converts.
2. **`electric_field(J, B, T)` -> (E, dE/dJ)**, J in the same measure, signed. ONE implementation of the parallel
   law of point 1 above for all types, with the metal's share taken from the conductor's own layers or copper
   area. `Ec` is a stored property of the conductor object, because it belongs to the definition of the fit's Ic.
   A third return value, the share of the current in the superconductor, is what the two cuts of a Newton update
   need (ALGORITHMS dup. 5), so the models stop asking `isinstance(PowerLaw)`.
3. **`magnetisation()`**: `None` where the model resolves it (a tape's screening currents are the solution), or the
   object with `start / moment / commit` (filaments) and `coupling_time(B, T)` (interfilament currents).
   A striated tape answers with its `FilamentCell`s, which is the same idea one scale up.
4. **`heat()`** -> one composite law with `cv, h, T_of_h, k, k_perp`, made of the conductor's parts: `Layup` and
   `CableLaw` joined (dup. 37), the superconductor's heat capacity from the conductor's own material.
5. **`network()`** (cables only): the conductances between its strands or tapes per metre, from its own Rc, Ra,
   twist pitch or contact resistance.

What is derived from these and so written once for all types: Joule power (E J), current sharing temperature and
field margin (from 1), the adiabatic hot spot and MIITs (from 2 and 4), the self-field check of D26 (one `kind` on
the fit, one function in place of `sheet.self_field_check` and `lts.check_self_field`).

**What stays as it is.** The field models and their residuals: a sheet and a strand are different
discretisations, and section 4 of REORGANISATION keeps them apart on purpose. The fits in `materials/`, none of
which is changed (D26). The existing laws: `Sheet(..., law)` keeps working, a bare law being the smallest
conductor (answers 1 and 2 only), so no user script breaks on the day the interface lands.

## 3. Order of building, once agreed

1. The parallel law once, tested against the three it replaces (signed, both values of Ec). Result: none.
   **Done in 0.122.13:** `conductors.parallel.parallel_law(J, Jc, g, n, Ec)` -> (E, dE/dJ, the superconductor's share);
   `PowerLawCu`, `Stabilised` and `current_sharing` call it. The sheets' numbers are unchanged to the last bit; the
   strands' field moves at 1e-10 (Newton in place of 60 bisections) and is three times faster to evaluate.
2. `Tape` and `Strand` with answers 1, 2 and 4; `Model2D`, `Model3D`, `StrandDynamics` call them; the type
   branches listed in section 1 go one by one, each with its test.
   **0.122.15: `conductors.tape.Tape`** with the five answers; `Sheet` and `Model3D` accept it in place of a law
   (bit-identical). **0.122.16: `conductors.strand.Strand`** with the same answers in amperes, tested against what
   the strand models compute today. **0.122.17:** `StrandQuench` (and through it `QuenchAlong`, `QuenchFronts`) and
   `Coil.dynamics` ask it. (Before 0.122.17:) no model calls it yet. NEXT: `Coil.dynamics` and `StrandQuench` build their
   `FilamentMagnetisation`, `tau`, `Ic`, `rho` and `CableLaw` through `Strand` (each replacement bit-identical, by
   the record of solves), which removes the six `c.normal` / `c.jc is None` and the heat capacity by a string;
   then `Rutherford`. (Written before 0.122.16: `Strand` (from `rutherford.Conductor`'s strand properties, `FilamentMagnetisation`, the
   `tau` closure of `coils/coil.py`, `current_sharing`), then `quench/` asking `conductor.heat()` in place of a
   layup given beside the law.
   **Begun in 0.122.14:** `sheet.depends_on_field` and `sheet.parallel_conductance` replace two of the type
   branches of section 1 (the first with one default in place of two opposite ones). Left of the list: the stiff
   and shunted masks of the two models, the six `c.normal` / `c.jc is None` in `coils/coil.py`, the superconductor's
   heat capacity by a string, `law.f_cu` read by the front tracker; and the `Tape` and `Strand` classes themselves.
3. `Rutherford` and the tape cables with `network()`; twist pitch, Rc, Ra move from `Coil.dynamics` to the cable.
   **0.122.18:** twist pitch, Rc and Ra are stored properties of `rutherford.Conductor` (`Coil.with_cable`,
   `cable_network`); `Coil.dynamics` reads them there and its arguments override. Left: a `Rutherford` class that
   holds a `Strand` (today the row of the conductor table is both), and the tape cables as objects with their
   contact resistance.
   **0.122.21:** `tape_cables.TapeCable` and its types `Stack`, `Roebel`, `T2`, `Helical`, `MeanderPair`: mesh,
   conductors per region, touching pairs and the contact's resistance in one object; `network()` is the
   `contacts=` list, `model()` the `Model3D`. Section 5 says how a further type is added.
   **0.122.22:** `strand_cables.StrandCable` and `Rutherford` (`Rutherford.of(row)`): the strand's answers in the
   cable's measure and `network()`; `Coil.dynamics` and `cable_network` ask it. The table's row stays the coil's
   record per block. Left of step 3: nothing.
   **0.122.23:** the stiff and shunted masks of both sheet models ask `sheet.is_power_law` / `is_shunted` (one test
   where there were two that disagreed on a user's own law); the front tracker asks `CableLaw.k_metal`. What stays,
   on purpose: `conductor.normal` in `coils/coil.py`, which is an answer of the conductor and not a question about
   its type, and `hasattr(law, "aux")` where a model calls a law, which is the law's own call signature.
   Section 1's list is closed.
4. Temperature as an argument everywhere; `sd.T_points` and `pc.T` go.
   **0.122.19:** `StrandDynamics.step(..., T=)` and `FilamentMagnetisation.moment / commit(..., T=)`; the quench
   models pass their temperatures and overwrite nothing. `T_points` and the law's `T` stay as the operating
   temperature of a run without a thermal model (the default of the argument), so they have not gone, but nothing
   mutates them.
5. Then package 5 (one coupling of field and heat, one coupling of a network) on top.

Each is a release with the reference tests; 1 to 3 move no result, 4 none beyond rounding.

## 4. Questions for the owner

1. **One signature for a sheet and a strand, each in its own measure (A/m, A)?** Recommended: yes, as above. The
   alternative, everything in A/m2 with the model multiplying by thickness or area, puts the conversion back into
   every model and loses the tape's width-integrated fits.
2. **`Ec` per conductor (1e-4 V/m for the tape fits, 1e-5 V/m for the strands)?** Recommended: yes, a stored property of the
   conductor, stated in every run report. Making them equal would change what "Ic" means for one family.
3. **Temperature only as an argument, never a mutable attribute?** Recommended: yes.
4. **Twist pitch, Rc, Ra and the contact resistance of tape cables stored in the cable object (as its own properties, not as arguments of a run)?** Recommended:
   yes; `Coil.dynamics(Rc=...)` stays as an override for a study that varies them.
5. **A cable that is both** (tapes in a Rutherford-like or a Roebel cable of striated tapes): described as a cable
   class holding `Tape`s, with `network()` from its contacts and `magnetisation()` from the tape. Recommended: yes,
   and no special class until a study needs one.
6. **Copper's resistivity: which fit does a conductor use?** This is package 6 and is agreed with the session that
   owns `materials/`. Recommended meanwhile: each conductor names its source (`"nist"`, `"roxie"`), the defaults
   stay what each family uses today, so that no result moves by the interface alone.
7. **The n-value of a cable** (cable project, D24): does `critical` of a cable return the cable's n (depressed by
   inhomogeneity and current transfer) or the tape's? Recommended: the constituent's for screening currents and
   drift, the cable's only where the cable is modelled as one conductor, and the object says which it gives. The
   parent repository's notes are clear that cable n must not be used to predict field drift.

## 5. Adding a cable type (owner, 2026-12-28: further types will come, ropes for LTS and VIPER for REBCO are named)

The interface is made so that a new type is an addition beside the others and no model changes for it.

**A cable of tapes resolved in 3D** (VIPER: stacks of tapes twisted in the grooves of a copper core; CORC-like
cables; a cable-in-conduit of stacks) is a `TapeCable`:

1. A generator function in `conductors/tape_cables.py` that returns `(mesh, info)` like the others: one period
   with a seam, `info["period"]`, `tape_of_tri`, `direction` (positive current towards +z). `ribbon_strands` takes
   any centre lines `X(z), Y(z)` of flat ribbons, and `helical_tapes` any helix on a round or oblong core, so most
   paths need only their own centre lines.
2. The role of every mesh region ("tape", "filament", "groove", "edge", or a new word with its conductor).
3. The pairs of tapes that face each other. From the paths where they are flat (`facing_pairs`), by construction
   where the generator knows them (neighbouring layers), or every pair with a reach (`gap=`), which the overlap
   of the meshes then decides.
4. A subclass of a few lines that calls the generator and passes 1 to 3 to `TapeCable.__init__`, and a test of a
   symmetry or of a hand-written case (`tests/unit/test_conductors_tape_cable.py` has one per type, and
   `test_a_new_cable_type_is_a_mesh_and_who_touches_whom` shows the base used directly).

What VIPER needs beyond this and the base does not have yet: the solid copper core and the solder as a volume
conductor in contact with the tapes. `Model3D` has both (`volume=`, a contact with `regions=(k, "volume")`); the
cable object would hold the volume mesh and add those contacts in `network()`. One contact resistance per cable
is what is stored today; a type with several (tape to tape inside a stack, stack to core) gives `network()` its own.

**A cable of round strands** (a rope: strands twisted in stages, several stages deep; a cable-in-conduit) is a
strand cable like `Rutherford`: it holds one `Strand`, the number of strands, its envelope, and answers
`network()` with the conductances between its strands per metre. For a Rutherford cable these are the bands of
adjacent and crossing strands from Rc, Ra and the twist pitch; a rope gives its own from its stages' pitches and
contact resistances. `StrandDynamics` takes the network as numbers, so it does not ask which cable made them.

**A new superconductor** needs no class: a `Strand` or a `Tape` holds a fit (`materials/`), and D26 applies to it.
