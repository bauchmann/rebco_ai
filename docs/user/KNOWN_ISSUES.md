# Known issues

Per version. Each entry says what goes wrong, how to recognise it, the workaround, and the version that
fixed it. Issues of the old code that the new code still has are carried over here when the module is
ported (see `../dev/MIGRATION_MAP.md`); the parent repo's `CLAUDE.md` lists them.

## 0.122.65 (the critical current and the margins of tapes that share their current)

- **New: `CrossSection.tape_margins` and `WindingField.tape_margins`** (`coils.shared`, D90): the critical current of
  a tape or of a cable of tapes with the current free to move, by four definitions (`criterion=`), and the margins
  in current, on the load line, in temperature, in field and in enthalpy, per sharing unit and per line to look at.
- **Below Ic the shared state is not the current distribution of the day.** It is the fully penetrated state, the
  one a ramp ends in at Ic; a coil that stopped below it carries its screening currents, which `em2d` and `em3d`
  compute. The numbers are distances to the criterion Ec, and Ec is not a quench.
- **Every margin but the load line takes the field as it is at the operating point.** The temperature margin of a
  unit raises that unit alone; the field factor multiplies the whole field at the unit, its own part included.
- **In 3D every piece of the path stands for itself.** The tapes are taken to exchange current wherever they
  need to. Tapes that meet only at the terminals share by their voltage over the whole length, so that the
  weakest place of each tape decides its current: not built.
- **The near operator is a choice of accuracy.** Beyond `dense` lines only pairs closer than `reach` (default one
  tape width) move with the current. On the HTS14 cross-section (9120 lines) the weakest turn's load line is
  0.7827 / 0.7811 / 0.7843 for a reach of 6 / 12 / 24 mm: quote such a number to 0.5 %, not better.
- **A fit that refuses fields beyond its range stops the searches.** The load line asks the law at the field
  divided by the fraction in use, and the field factor brackets between 1e-3 and 1e3 times the field: a coil at
  17 T and 75 % of its load line asks at 23 T. Give such a fit its continuation (`extrapolate=True`) and read
  the result as resting on it: the fraction I / Ic and the temperature margin are taken at the operating field
  and do not.
- **Not built:** the axisymmetric plane (`metric="axi"`) in `CrossSection.tape_margins`; cables laid with their
  own mesh (Roebel, CORC) and pancakes in `WindingField`; B, current and enthalpy margins of strands (`margins`
  has their load line and temperature margin); saturating iron on the load line (the iron's field is taken as
  proportional to the current).
- **FIXED: `cos_theta_end` refused a block whose cable touches the mandrel** (the entry under 0.122.62).

## 0.122.64 (the tree by itself for sheets and iron; a tree kept between time steps)

- **CHANGED DEFAULT: `field_derivatives(method="auto")` takes the tree** for 500 points or more on 2000 or more
  triangles and tetrahedra (it took the direct sum). The numbers agree to the tolerance asked, not to the last
  digit: a result that was compared bit for bit with an earlier one differs now. `method="direct"` gives the old
  route. The two thresholds (`TREE_POINTS`, `TREE_ELEMENTS`) come from two geometries, a sphere seen from
  outside and a tube seen from its bore; for another the best choice can be the other one near the threshold.
- **New: `KeptTree`**, the tree reused over the steps of a transient (FIELD_AT_POINTS). It is not used by
  itself anywhere: a caller that evaluates at every step has to hold one and pass it.
- **A kept tree still costs 1.5 s a step on 230 400 triangles** where the evaluation at 1000 points is 0.06 s:
  the moments are passed up the tree again at every step (that part is not kept). And it holds 2.4 kB an
  element.
- **Not looked into: the tree on a dense helix of segments.** There its cost a point grows with the number of
  segments (0.42 ms at 160 000, 1.6 ms at 640 000), which on surfaces it does not (0.04 to 0.06 ms from 3600 to
  230 400 triangles). Order 0 of segments goes by the closed form, so it only matters for derivatives of large
  segment coils.
- **Timings of this release and the last were taken while the machine's speed varied** (the same fresh tree on
  14 400 triangles took 0.26 s in one run and 0.71 s in another, hours apart). Ratios within one run are what
  the statements rest on.

## 0.122.63 (the field of segment coils in closed form, everywhere it is asked for)

- **CHANGED DEFAULT: `em3d.derivatives.field_derivatives(method=)` is "auto"** (was "direct"). For order 0 of
  sources that are segments only it takes the closed form: the same B to the old tolerance (1.4e-11 on the
  test), 136 times faster than the old default on a study's case. `error_bound` there is now the round-off left
  by the cancellation (1e-15) and `sum_abs` the sum of the segments' fields in absolute value, not of their
  potentials' coefficients: a code that read those two for order 0 of a segment coil sees other numbers.
  Everything else (any order above 0, triangles, tetrahedra, bands, `far=`) is "direct" as before.
- **`Coil.B` computes B alone** (it computed A with it): 2 times faster (1.4 to 2.2 over the cases measured),
  the same numbers to 5e-16.
- **New: `kernels.segments.field_on_segments`**: the field at the middle of every segment from all the others,
  for a peak field on a strand drawn as a line. Averaging over points beside the strand at a CORNER between two
  segments is wrong (a study found 80 mT on 3.3 T); the middle of a segment with that segment left out is not.
- **The tree is not the fast way to B of a segment coil**: at order 0 it is 2.5 to 60 times slower than the
  closed form in every case measured, and its cost a point grows with the number of segments (0.42 ms at
  160 000, 1.6 ms at 640 000). Why it does not scale better there is not looked into.

## 0.122.62 (peak field and margins on windings in 3D)

- **FIXED, wrong in 0.122.56 to 0.122.60: `cos_theta_block_end(..., poles=2)` (and 3 to 5) built the end 45
  degrees (60, 67.5, 72) away from its block.** It took the pole's angle off phi and alpha, which
  `cos_theta_end` takes off itself. Recognise it by the second station: the first cable's azimuth went 29.55,
  -14.03, -10.74, ... 45 degrees on the reported case, with no alarm. Dipole ends (`poles=1`) were right, and so
  was `cos_theta_end` called directly with the block's own angles. Anything computed from a multipole block end
  of those versions is wrong. Found by a magnet study using the package.
- **FIXED: `CosThetaTurn` of an end with `poles` > 1 was not a turn.** It mirrored the end in x = 0, a dipole's
  symmetry; it now mirrors in the plane through the axis at the pole's azimuth (45 degrees for a quadrupole).
  A dipole's turn is unchanged. The docstring of `cos_theta_end(section=)` said the section is given in the
  dipole's position; it is given where the block is, as the code always took it.
- **FIXED after 0.122.64: `cos_theta_end` refused a block that fits** with "expected a nonnegative input, got
  -3.5e-13": where the line through a cable's narrow side touches the mandrel, the discriminant of its cut is
  zero and round-off made it negative (three 3.63 mm cables from 40 degrees on a 20 mm mandrel, dipole). It is
  taken as zero within 1e-12 of its two terms; the end is then the neighbour of the ends a hair away (3.2e-13 m
  for 1e-9 degrees). ROXIE's own routine returns NaN there. Releases up to 0.122.64: move phi by a hair.
- **New: `coils.WindingField`**: the field on the conductor of wound paths, its peak, the margins on the load
  line and in temperature, and all of them over the whole winding as a surface to look at (COILS).
- **The peak on a curved conductor depends weakly on the number of pieces.** A line is a filament, and the field
  of its own curved neighbours at a point of it grows as the logarithm of the piece length (the point's own
  piece is left out). Measured on a 36-strand cable through a coil end, a line per strand: 0.617, 0.623, 0.629,
  0.635 T with 100, 200, 400, 800 pieces (1 % a doubling); with 36 x 4 lines 0.667 to 0.672 T (0.25 %); on a
  canted layer 1.886, 1.895, 1.900 T with 36, 72, 144 pieces a turn. Take pieces about as long as the lines are
  apart, where the cut-off is the line's own size; a correction with the strand's radius is not built.
- **It is the design field**: uniform current in the conductor, no screening currents, no iron unless given as
  `extra_field`, which the load line then takes as proportional to the current (saturating iron is not).
- **`"none"` for a tape is not "no field of this tape"**: it takes out the field the tape's lines make at one
  another as if the tape were straight and alone, per piece. The field of the tape's other turns stays, as does
  that of the other tapes of a stack.
- **A stack shares the current equally between its tapes**, a cable between its lines; a keystoned cable has its
  thin edge at -b of the path. ROXIE's "cell" rule, symmetry, pancakes and racetracks, cables with their own
  mesh: not built (COILS, "What is not built").
- **`dT` of a tape is nan** without `T=` in the part, with a law that does not depend on the temperature, where
  the point is over the critical surface already, and where Kc at `T_max` (95 K) is still above K.

## 0.122.61 (the cable's lean in a coil end; `optimise_end` asks for no hard-way bend by default)

- **CHANGED DEFAULT: `optimise_end` weighs the hard way 1 and the twist 0** (was 0.7 and 0.3; the owner's word:
  what every tape and most Rutherford cables take). A call that relied on the default gives another end: pass
  `hard=0.7, twist=0.3` for the one of 0.122.60. For the lay "strip" the default now has nothing to make
  smaller and returns the curve as given (gain 0, one evaluation); give `twist` or `easy` a weight.
- **New: a lean** of the cable about its line (`CylinderCurve(lean=)`, lays "edge" and "flat"), and as a free
  variable of `optimise_end(lean=(start, apex, end))`, for a cross-over between blocks (COILS).
- **The lean's sign is the twist's**: positive turns the width right-handed about the line's direction. Which
  sign takes hard-way bend away depends on the way the end is passed: atan(hard / easy) of `bending()` says.
  The wrong sign makes it much worse (apex at -20 degrees on the example: hard-way integral 93 for 9.5).
- **With no weight on the twist and an apex lean far from the natural one, the free lean oscillates** to its
  bounds (a quarter turn either way): the least hard-way bend is then a cable turned as fast as possible away
  from the apex, and more coefficients only sharpen it (apex at 20 degrees for a natural 8.6: gain 40, 48,
  58 % with 3, 5, 8 a semi-arc). Not a
  failure of the search. A weight on the twist ends it.
- **No twist at the start, the apex and the end is this package's choice** (two equal coefficients there); the
  owner asked for the lean held at the apex. The apex is the highest point in z of the drawn curve, so it
  moves when the shape is free; the two semi-arcs are independent only with the shape and the lift held.
- **`CylinderCurve.info()` did not record a lift**: it listed (u, z) of the control points only. It lists
  (u, z, lift) when there is one, and the lean.

## 0.122.60 (a canted layer from multipoles in tesla; a coil end that leaves the cylinder)

- **New: `cct_amplitudes`** (COILS): the amplitudes of a round canted layer from multipoles in tesla at a
  reference radius, with the current or with a tilt. Round bore, constant geometry; for an elliptic bore
  `elliptic_transfer` gives the field per ampere of one order.
- **A finite layer's dipole is higher than asked**, by its ends, which are cut along the cant: 1.8 % for 80 turns
  of 4 mm on 30 mm, 0.46 % for 160, 0.12 % for 320. Not an error of the amplitudes; correct the ends or count on it.
- **With `tilt`, "the strongest multipole at the line's radius" decides** which one gets radius / (n tan(tilt)).
  A reference radius far inside the line can make a higher order the strongest there though it is the weaker
  one at the reference radius; `weights_normal` and `weights_skew` show it.
- **New: `CylinderCurve` with control points (u, z, lift)**, `bezier_elevate`, and **`optimise_end`**: the end
  of least weighted strain (hard way, twist, easy way), the weights being the user's for the cable in hand.
- **`optimise_end` with the default weights makes a sharp easy-way bend**, because the easy way has no weight:
  its integral rises 2.6-fold on the example end, 7.5-fold without a lift. Give `easy` a weight for a cable that
  comes apart there (0.005 holds the rise to 1.7-fold).
- **It is a local search** from the curve given, by differences, and its result differs in the last digits from
  one machine to another; it does not check the room against neighbouring turns, and it changes the end's length
  (72.1 to 73.7 mm on the example). One segment only (`u_turn`'s smooth head, not the round one).
- **A lift alone, at 0.25 mm, gains little** (2.6 % with the default weights): it is the shape that gives, and
  the lift that makes the shape's price in easy-way bending smaller. A lift that begins where the bend begins
  makes a strip unwindable at the straight part (`onset`).
- **Before, a third column of control points was refused**; a fourth is.

## 0.122.59 (combined-function uni-layers; the side of a canted strip no longer left to round-off)

- **`v0.122.58` is not tagged either: its pipeline failed**, and this time on its own code. What 0.122.57 and
  0.122.58 added is in this release.
- **Fixed (0.122.58's code, never released): the side of a `CCT` strip's width was decided by round-off.** The
  strip's width was pointed "along the radius rather than against it" at the FIRST station, and a canted line
  starts at a midplane crossing, where the strip's width is perpendicular to the radius: the scalar product is
  zero and its last bit chose. On ARM the natural twist at the crossing, the apex and the next crossing came out
  as 90, 20, 90 degrees, on x86_64 as -90, -160, -90: the same surface, the width's direction reversed, so a
  sheet built on it had its two edges exchanged from one machine to the other. `strip_frame(like=)` now also
  takes one direction per station and points the width along it where the two are closest to parallel (the apex);
  `CCT` and `CylinderCurve` use that. Bending, regression and resistance did not depend on the side.
- **New: `uni_layer_angles` takes several orders** (COILS): `order=[1, 2], spacings=[17.5, 2.625]` is a dipole with
  a quadrupole of 0.3 of it at the lines' radius, the ratio m spacings_m / (order spacings). Before, the routine
  made one multipole and its Newton step could only remove the others. Calls with one order give what they gave.
- **Normal harmonics only.** A skew part would be a cosine in the canted line; it is not an argument yet.
- **The ratio is at the lines' radius**, not at a reference radius: multiply by
  (reference radius / lines' radius)^(m - order), as for `harmonics`.
- **`gap` shrinks where the modulations add** (4.8 degrees for the example against 5.2 for the pure dipole):
  check that the conductor fits.

## 0.122.58 (canted windings in general; Bezier ends, uni-layer and serpentine coils on a cylinder)

- **`v0.122.57` is not tagged: its pipeline failed**, on a test of 0.122.56, not on its own code. The cos-theta end
  built from a 2D block was compared with the end built from that block's angles to 1e-15 m; the two derive the
  angles separately, they agree to 1e-14 rad, and on the pipeline's x86_64 the corners then differ by 7.0e-13 m (0.0
  on ARM, and 0.122.56's own pipeline had passed). The bound is 1e-11 m now. What 0.122.57 added is in this release.
- **New: `coils.CCT`, `perpendicular_radius`** (COILS): any normal and skew multipoles, geometry that varies along
  the axis, the lays edge, flat and strip, relief at the apex, and the cone former for tapes with order >= 2.
  `CantedCosTheta` stays as it is (one multipole, constant geometry, closed forms).
- **New: an elliptic bore** for `CCT` (`radius=(A, B)`), `elliptic_amplitudes`, `elliptic_transfer`: Brouwer's
  canted layer that makes circular harmonics of order 1 to 4 inside an elliptic aperture. Orders above 4 and
  combined functions of an elliptic bore by one call are not built. The relation assumes a pitch small against the focal distance.
- **Fixed (was in 0.122.57's code, never released): `strip_frame` built a table of all pairs of stations** to find
  the nearest curved one, 48 000 stations took a minute. It is a search now.
- **New: `coils.CylinderCurve`, `u_turn`, `uni_layer`**: curves drawn in the developed cylinder; the Bezier coil
  end; the uni-layer and, with round ends, the serpentine coil.
- **`CCT`'s frame comes from differences**, because every quantity may be a function: the derivatives are good to
  4e-13, 1e-11 and 1.3e-8 of their sizes (first to third). Exactly where a line has no curvature (a strip on the
  cone former at a midplane crossing) the width is the neighbouring station's.
- **On the cone former the tape's bending has a step at every midplane crossing** (two cones meet there with one
  tangent plane and different curvatures), and the generators come close: `regression(width)` has to be looked at.
  It is not checked for you.
- **Changed: where a strip counts as straight.** `strip_frame` judged it against the station's own second
  derivative; at a point of inflection that vanishes too, and the skew there was noise. It is judged against the
  largest second derivative of all stations given.
- **`relief=True` is not an optimum.** It removes the bending in the plane at the apex and leaves 40 % of the
  radial cable's worst value in between; the MT-25 design's factor of ten came from an optimisation that is not
  here.
- **`uni_layer_angles` nulls harmonics, it does not check that the conductor fits**: look at `gap` (5.2 degrees for
  35 dipole lines nulled to order 14) and, for the wound layer, at `clearance`; nothing refuses ends that cross.
  The number of lines changes by two with `cut`, and the correction can fail for a cut at which two lines are about
  to appear (it says so).

## 0.122.57 (a tape as a developable strip: Bezier base curves, joined paths, the cloverleaf turn)

- **New: `coils.strip_frame`, `BezierStrip`, `bezier_between`** (COILS): a tape on a Bezier base curve laid as the
  developable strip of that curve, free of bending in its plane; adapted from Project-Rat's Darboux frame.
- **New: `coils.Joined`, `Reversed`, `cloverleaf`**: pieces joined end to end, a path backwards or mirrored, and
  one turn of a cloverleaf coil with Project-Rat's ears.
- **A path's sheet may have mesh lines that are not perpendicular to its line** (a fifth array from `_line`, the
  skew). `frame()` still gives a width direction perpendicular to the line, so a cable laid along a strip
  (`coils.cable_path`) is carried by the perpendicular frame, not along the generators.
- **Where the base curve is straight the width direction is the nearest curved station's**, and the generator
  there is perpendicular to the curve. Project-Rat holds it at its smallest angle to the tangent instead and
  overrides the two ends. At a straight end reached with `bezier_between`'s rule the two agree.
- **At a point of inflection with torsion no strip exists** (the skew tau / kappa has a pole). The skew is held
  at 1 / tan(`min_ruling_angle`) and `regression()` shows the spike; nothing is refused.
- **The binormal near a straight end is accurate to about 1e-10**, not to round-off (it is a quotient of two
  quantities that vanish there): a long side of the cloverleaf lies 5e-12 m off its plane.
- **Not built:** see COILS ("Not built" of the strip section). In particular a cloverleaf COIL: the turn is one
  closed loop, and nothing joins a turn to the next.

## 0.122.56 (the end of a cos-theta coil, as ROXIE builds it; bends and twists of a cable)

- **New: `coils.Route`** (COILS): a cable that goes straight, bends the hard way, bends the easy way and twists,
  piece after piece, for layer jumps, leads and interconnects. The bends are circular and the twist is about the
  cable's own line: the motions of ROXIE's block types "hardway bend", "softway bend" and "twist" in that case,
  tested against their closed forms. **Not built:** ROXIE's elliptic bend (two half axes; the cable's section is
  then not perpendicular to its line), its twist about a corner of the block, a bend and a twist in one piece. A
  tape bent the hard way is strained by width / (2 radius) at its edges; nothing in the package refuses or limits
  that, `bending()` reports it.
- **Changed: the sign of `twist` in a path's `bending()`.** It is now positive where the width turns right-handed
  about the path's direction, as `Route`'s twist angle. It was the opposite; no test or example used the sign.
- **New: `coils.cos_theta_end`, `coils.cos_theta_block_end`, `coils.CosThetaTurn`** (COILS). ROXIE's
  differential-geometry coil end (its routine `coil_`), written again in Python with ROXIE's own numerical methods:
  a hyperellipse on the winding mandrel as base line, the cable's wide side in a developable surface along it, the
  block's cables laid one against the other. Against ROXIE's routine itself, on four blocks: every corner within
  1.8e-9 mm, the curvatures within 3.1e-7 1/m.
- **The straight part is the 2D cross-section.** `cos_theta_block_end(block, ...)` takes a block of
  `cos_theta_block` and returns an end whose first section is that block's corners exactly. ROXIE's construction
  alone does not give this for a keystoned cable: its own first section drifts from the 2D block by 10 um per turn
  (27 um over 5 turns of a 15.1 mm cable with 0.33 mm keystone, 274 um over 15), which ROXIE covers by replacing
  the first section with its 2D corners, as `section=` does here. For a cable without keystone the two agree
  without it.
- **One deviation from ROXIE, on purpose:** in `cos_theta_block_end` the BARE corners of the first section are the
  2D block's own. ROXIE strips the insulation there by its 3D rule, which is 1.6 um off its 2D bare cable for the
  keystoned cable above.
- **Not built:** the connection side (ROXIE's shift angle and shift in y), the mirrored coil, the end spacers' own
  surfaces; ROXIE's other end types (this is its differential-geometry end only); reading an end's parameters from
  a ROXIE input; the joint from one turn to the next (a `CosThetaTurn` is one closed turn, cut where it starts);
  the field of the cable as a body. A `CosThetaTurn` in a 3D model with current has not been run.
- **ROXIE's alarm is passed on, not acted on:** `alarm` and `cut` say where the generators of the cable's surface
  meet inside the cable (the end cannot be wound as drawn); the corners there are ROXIE's, straight lines between
  the neighbouring sections.

## 0.122.55 (a 3D step with a network did not know when it was done; two faults of networks in `run_circuit`; the cases built and not run are run; 3D iron with a volume conductor)

- **New in the coil interface (3D):** a joint between two windings of a magnet, and cables whose tapes change places
  along a path (COILS).
  - `Magnet(windings, joints=[dict(between=(a, b), rho=, gap=)])` is a lap joint: the tapes of the two windings that
    face each other within the gap become a contact. Two straight tapes with 20 mm overlap against the line model:
    terminal voltage -2.9e-4 and -4.0e-4. `ends=(end, end)` instead of `gap=` is a piece at one potential over one
    end of each winding, through a layer `rho` each: what a double pancake's inner joint needs, whose turns lie side
    by side and never face. It has no resistance and no place of its own. **Both kinds are the session's choices,
    for the owner to confirm.** Refused: a second joint between coils already joined; a lap whose coils do not face.
  - `Winding(path, Roebel(...) | T2(...) | Helical(...))` on a `Straight` or `Spline` path: the cable's own period
    mapped along the path. On a straight path the mesh is the straight generator's to 5e-18 m. On an arc of 50 mm
    radius the three strands of a Roebel cable are equally long to 3e-16, where a stack's tapes would differ by
    4e-3. Refused: a path that is not a whole number of periods long; a pancake, racetrack or canted path.
  - A helical cable is carried rigidly round a bend, which a cable that bends by its tapes sliding does not do.
- **Fixed: `Model3D.run(network=)` iterated on after it had converged, and rejected steps it had solved.** The
  Newton loop with a network ended on one condition, an update below 1e-8 Kc. With a compressed operator the linear
  solver stops at a floor of the residual, and on a coil with contacts the update from a residual at that floor is
  1e-8 to 4e-8 Kc: every step converged in 2 or 3 iterations and then went on until an update fell below the bound
  by chance, or until 60 iterations rejected the step. The step with a prescribed current never met this, because
  it also ends when its residual is at rounding; the network's loop was written without that test.
  - **How much:** a no-insulation double pancake charged through a network (5214 unknowns, 20 s): 794 steps, 293
    redone, 27 784 Newton iterations, 911 s. Now 50 steps, none redone, 52 Newton iterations, 7 s. Current, voltage
    and field at the end agree to 1e-8, 3e-7 and 3e-6.
  - **Affected:** the run time of 3D runs with a network, a compressed operator and contacts, of 0.122.47 to
    0.122.54, and their step sizes (rejected steps were redone shorter). Their results were right. A compressed
    strip without contacts was not affected (495 against 498 iterations).
  - **The new exit's bound is the plain step's, 1e-10 of each row's own terms**, 4 to 16 times above where the
    solver's floor leaves the rows of this coil. With it a sheet loss of 1e-5 J in 6.7 J of supply work moves by
    1.7e-3 against the old loop (1e-4 at 1e-11, where a smaller case stagnates again). Read tiny losses of such a
    run with that in mind.
  - **`Model3D.net_start` stays off.** The factor of nine measured with it before this fix was the stagnation met
    less often. With the fix it is worth 0 to 20 % of the Newton iterations on dense strips and the pancake, and
    17 to 42 % on compressed strips; never worse by more than 2 iterations in 50 steps. Production size is not read.
  - **Not fixed:** a voltage STEP on a compressed strip from rest still redoes 5 of 110 steps: the bordered loop
    has no line search, and the capped update sends the current over Kc. Ramp the source.

- **New: `Model3D(iron=, volume=)`**, 3D iron with a volume conductor (refused until now). The volume's currents
  magnetise the iron, and the iron's flux reaches the volume's rows as int J . A with the iron's vector potential
  of 0.122.54.
  - A copper plate over an iron block in a field ramp, as tetrahedra and as a sheet: the block adds 21.44 % to the
    ramp's loss in both (ratios 1.214421 and 1.214435). A ring of tetrahedra round a sphere: the iron's added
    inductance within 0.13 % of the same ring as a sheet, and its flux within 3.7e-5 of the flux of the iron's
    field through the current's loops.
  - **Cost:** the iron's potential is summed directly at 8 points of every tetrahedron in every pass of the iron
    iteration (51 ms a pass for 480 tetrahedra beside a block of 288). The plate runs in 2.3 s as a volume against
    0.23 s as a sheet. At production size this will dominate; an operator for it is not built.
  - **Refused:** iron with a volume conductor and images. **Not run:** contacts between sheet and volume with
    iron, a network, a thermal model, a superconducting sheet beside both, production size.

- **Fixed: wrong currents with an inductor or a capacitor in a `LadderNetwork` continued from a state.**
  `net.z_of(I_T=...)` leaves the network's own unknowns at zero, and the time loop took "z is all zero" as its
  sign that the network has no history. The terminal current in z defeated that, so the second BDF2 step combined
  the choke's current (or a capacitor's voltage) with zero.
  - **How much:** a magnet at 50 A behind a 20 uH choke at 50 A into 2e-5 ohm gave 20.8 A after 2 s at 20 ms steps
    and 17.9 A at 10 ms, where 13.4 A is right.
  - **Affected:** `LadderNetwork` (0.122.47 on) with `L` or `C`, started from a state without the network's z,
    `scheme="bdf2"` (the default). No test or example did this. Resistive networks were right; their second step is
    now Euler where it was BDF2 (5e-9).
- **Fixed: the network's energy book on the first step of a run from rest, when the network jumps at the start.**
  0.122.49 books the first step from its end for runs continued from a state. A run from rest kept the trapezoid
  from zero, although a charged capacitor, an inductor with current or a source on at t = 0 makes the network's
  powers jump at 0+.
  - **How much:** at most half the first step times the power at 0+. A 25 F capacitor at 10 mV discharged through
    the contacts lost 7.5 % / 4.0 % / 2.0 % of its energy from `Enet` at steps of 1 / 0.5 / 0.25 ms (first order);
    now 4.1e-3 / 1.0e-3 / 2.4e-4 (second order).
  - **Affected:** `Enet`, balances made with it and the contact heat of a thermal run, for any `run_circuit` from
    rest whose network has unknowns and is not at rest at the start; not only ladders. Currents and voltages were
    never affected.
- **Run now, as built** (each with its test; `tests/unit/test_built_not_run_*.py`):
  - `LadderNetwork` with a thermal model (temperatures to 1.2e-11 of the rise against the ladder's own `extract`;
    dump energy plus enthalpy against the field energy lost 2.7e-5 at 5 ms steps) and with a diode.
  - An insulated coil beside a ladder coil in the Cartesian plane; an edge layer in r-z.
  - 3D iron with electrodes or contacts and a mirror (half against whole: voltage to 2e-10) and with a network on
    the electrodes; a pancake with its image round a core through `coils.Magnet`.
  - `magnet.dynamics(current, source=field)` without a yoke, with a boundary field and a table against line
    currents (B to 4.5e-4 with 64 segments, 5.7e-5 with a table of 0.5 mm cells).
- **Findings that are not changed:**
  - **Turns of unequal length in the plane have no energy balance.** With `turn_length` 0.5 and 0.7 m in one magnet
    the books are 3.0 % off at any step size (0.9 % with 0.60 and 0.66 m): the voltage a turn sees from another is
    the flux per metre times its OWN length, so the mutual terms are not symmetric. `Model2D` says the balance
    holds "when `ell` is uniform". Whether to symmetrise them is the owner's decision.
  - **In 3D `mult` multiplies the network's power book only** (`Magnet3D.network`): a half model with an image
    takes the network of ONE copy. With the whole network on it the current was up to 21 % off.
  - **A field made from B alone has its potential up to a constant**, and a circuit that closes through odd images
    sees the constant: the linkage came out with the wrong sign and an induced current 53 to 161 % off in the
    test. States and losses of closed currents do not see it. `BoundaryField2D(zero_at=(x, y))` is new for it: put
    the zero on the symmetry line; a table has `origin`; or give A. Nothing warns.
  - The edge layer along r takes the circumference of the edge it starts from, not of its middle (gap / 2r:
    1.5e-3 at 30 mm).
- **A correction of the last releases' wording:** the "saturating block" and "saturating disc" of the entries
  0.122.51, 0.122.53 and 0.122.54 carry a saturating CURVE in its linear part (the block of the circulation table
  holds 12 to 14 mT, mu_r about 4800). The 2 to 13 % of the magnetisation's potential were measured there, at high
  permeability, not in saturation. Only the strand model's yoke at 6 T (0.122.53) is saturated.

## 0.122.54 (the 3D iron's vector potential is its boundary elements' own; further winding paths; the axisymmetric boundary field)

- **Changed: the iron's part of a voltage along an open conductor in 3D** (`Model3D(iron=)` with terminals, holes,
  electrodes or contacts). Since 0.122.51 it came from the iron's magnetisation per tetrahedron, whose circulation
  was 2 to 13 % off the flux of the iron's own field (0.122.51 below). `Iron3D.vector_potential_at` now gives a
  potential whose circulation IS that flux:
  - **How much:** round a 3 mm square 2 mm from a saturating block, circulation against flux +1.4e-4 with 432
    tetrahedra and 1e-7 with 3456 (before: +8.9 % and +2.9 %). A strip fed through a terminal and through
    electrodes: the two agree to 0.30 % of what the iron adds (before 1.05 %), and to 0.018 % with the strip's
    mesh four times finer (before 1.3 %, not converging). A ring round a sphere against its series: -0.59 %
    (before -0.93 %).
  - **Affected:** 3D runs with iron and a hole, a terminal, electrodes or contacts, of any version before this one: the iron's
    share of induced voltages and of the flux through holes moves by the percentages above, more on coarse iron
    meshes. Runs of closed screening currents on sheets without holes are unchanged.
  - **How:** the iron's reaction is a double layer (a magnetic shell: a surface current, exact) and a single layer
    (a magnetic charge), and the charge is the field of a divergence-free magnetisation with that normal component,
    found by one sparse solve on the iron's mesh. `source="magnetisation"` gives the old potential.
  - **Falls back to the magnetisation's potential:** a sector whose two cut faces have different triangles.
  - **Not changed:** the iron's flux through a SOURCE COIL in a network (`iron_flux_sources`) still uses the
    tetrahedra's moments and carries the magnetisation's error.
  - At mu_r = 1 the boundary elements have a small spurious field (0.08 % of a ring's inductance on the test's
    sphere), which the new potential shows and the old one hid.
- **New: further paths of a 3D winding** (`coils.Straight`, `Spline`, `FlaredRacetrack`, `CantedCosTheta`; COILS).
  - **`Straight` involves no choice. The other three rest on definitions that are NOT ROXIE's and wait for the owner's
    confirmation** (D80): how a spline carries the tape's width (without twist), how a racetrack's end is flared (an
    arc about the axis across the coil), and how the tape lies on a canted winding. Each is stated in its docstring.
  - **Cos-theta coil ends are not built**: ROXIE's definition of them is not in the repository (D80).
  - The paths state geometry only: a flared racetrack and a canted winding bend a tape the hard way, which a REBCO
    tape does not take. Nothing checks it; `path.bending(n)` gives the curvatures and the twist.
  - No turn-to-turn contact on `Straight`, `Spline` and `CantedCosTheta` (refused); no `section()` for them.
- **New: `em2d.BoundaryFieldAxi`**, the boundary field of 0.122.52 in the axisymmetric metric (SOURCES_AND_IRON). From
  B it needs a curve from the axis to the axis; a curve that does not reach the axis takes A_theta, because the
  flux through its hole is not in B on the curve. Model runs are tested in a uniform axial field only.
- **Fixed: `Model2D` took a field object of the other metric.** A Cartesian table or boundary field in an
  axisymmetric model, or the reverse, was accepted and its A_z read as A_theta. Refused now. **Affected:** a run
  that did so; none is known.
- Recorded: the pancake runs of 0.122.48 and 0.122.49 at their end (ALGORITHMS); the owner's list for after the
  reorganisation (ROADMAP).

## 0.122.53 (the yoke of the strand model answers an applied field)

- **Fixed: in the strand model a yoke did not see an applied field.** `StrandDynamics(source=, iron=)` ran, and the
  yoke of the loop answered the strands' currents and moments only: the applied field passed the yoke as if it
  were air.
  - **How much:** the yoke's whole answer to the applied field. Two strands in a yoke of 80 mm inner radius, in the
    field of line currents at 50 mm: 21 % of the field at the strands with a linear yoke, 15 % with a saturating
    one at 6 T, and the same share of the magnetisation the field's ramp induces.
  - **Affected:** a strand run that gave a `source` and a yoke. None is known: no test, no example, and
    `Coil.dynamics` gives no source of its own.
  - Now a `source` that is a field object (`FieldTable2D`, `BoundaryField2D`, `coils.coil.LineSources`) is
    evaluated at the iron's collocation points as well, and the yoke answers it. Against the static magnet of the
    source wires in the same yoke: the field at the strands to 5.8e-6 (linear) and 8.5e-7 (saturating).
  - **The applied field is the field WITHOUT the yoke**, and it must be defined at the iron: a table has to cover
    the yoke, a boundary to go round it. A field map that already holds the yoke's answer belongs to a model
    without the yoke.
  - **Still refused: a `source` given as a plain function of the time, with a yoke.** It has values at the strands
    only.
- **A boundary field with iron inside it is run now** (not run in 0.122.52), in the 2D and the 3D model: the iron
  answers the boundary's field as it answers any source. A strip beside a saturating iron disc, lines directly
  against a circle of 128 segments round both: loss -7.7e-5. A strip under an iron block, a loop directly against
  a sphere of 800 nodes: loss +1.5e-4.
- An intermediate commit of this version (d4b8683) refused all of this instead; the owner then chose to build the
  yoke's answer (D79).

## 0.122.52 (an applied field from data on a closed boundary)

- **New: `em3d.BoundaryField3D`, `em2d.BoundaryField2D`** (SOURCES_AND_IRON, "A source field from data on a
  boundary"): the current sheet on a closed surface (3D) or curve (2D, Cartesian) whose field has the prescribed
  normal flux density. A source for `Model3D(sources=)`, `Model2D(aext=)` and the strand model.
- **The strand model takes a field object as its `source`** (`em2d.strands.applied_field`): a `FieldTable2D` or a
  `BoundaryField2D`. `StrandDynamics(source=)` has always taken a function t -> (B, A) at the strands; no test
  used it with a field that varies in space, and nothing made one from a field map.
  - **A yoke in the loop does not see an applied field** (`IronCoupling` answers the strands' currents and moments
    only). Fixed in 0.122.53: the yoke answers a field object.
  - With images the applied field must have the images' symmetry itself; it is not checked.
- **Accuracy is set by the boundary's elements, not by the model's**: the field is good from about two elements
  inside the boundary. A box is worse than a sphere near its edges (a loop through a box with 7 mm edges 1 mm from
  a strip's ends: loss +2.3e-3; through a sphere of 800 nodes +2.2e-4).
- **Not built:** the axisymmetric form in 2D; a compressed inductance for boundaries of many thousand nodes; a
  boundary with images (give the whole surface). (A boundary field with iron inside it, and
  `magnet.dynamics(current, source=field)`, are run in 0.122.53.)

## 0.122.51 (3D iron beside sheets with electrodes or turn-to-turn contacts)

- **New: `Model3D(iron=)` takes contacts and electrodes**, and `coils.Magnet(windings, iron=)` windings with
  terminals or turn-to-turn contacts. Both were refused, with the reason that the scalar-potential formulation of
  the iron gives no vector potential. It does: the potential of its magnetisation, which the flux through holes
  has used since the iron was coupled. The part grad psi of a sheet's current, which contacts and electrodes add
  and which is not closed, now takes int grad psi . A with it.
- **How accurate: the iron's part of a voltage along an open conductor is cruder than its flux through closed
  currents.** The two come from two representations of the same discrete iron: the flux that drives screening
  currents from the boundary elements (as before), the potential from the magnetisation per tetrahedron,
  M = (mu_r - 1) H, in which the small first-order H of the iron is multiplied by mu_r. Measured on a saturating
  block: the circulation of A round a 3 mm square 0.4 mm from the block is 12.9 % above the flux of B through it
  with 432 tetrahedra, 3.8 % with 3456, 2.2 % with 11 664 (2 mm away: 8.9, 2.9, 1.4 %). So the iron's addition to
  an inductive voltage carries an error of that size on a coarse iron mesh. **Refine the iron and compare** before
  quoting it. A strip under a block, fed once through a terminal and once through electrodes: the iron adds 31 %
  to the ramp's inductive voltage, the same in both to 1.1 % of the addition.
- (Superseded in 0.122.54 by the boundary elements' potential; this is now `source="magnetisation"`.) **The iron's vector potential is exact near the iron** (`Iron3D.vector_potential_at(state, X, near=)`): a
  tetrahedron within 4 of its longest edges of a point is the surface current M x n on its faces, a further one
  the dipole of its moment (1e-3 of all taken exactly). Before, every tetrahedron was a dipole: 1 to 4 % off
  half an element from the iron, 7 to 16 % at 0.15 of one. This also moves the flux through holes and terminals
  of existing models with iron close to an edge; no test value moved.
- **Cost:** the exact part is about 100 times a dipole per pair (20 000 points under 432 tetrahedra: 0.29 s
  against 0.003 s on the laptop), once per pass of the iron iteration, on three points of every triangle that
  carries psi.
- **Not run:** contacts or electrodes with iron and images (mirror, sector); with iron and a network on the
  electrodes; at production size. **Still refused:** iron with a volume conductor (built in 0.122.55).
- **Tapes and strands in one magnet stay coupled one way** (DECISIONS D77): the tapes see the strands' field. An
  applied field on the strand model is made of strands or, since 0.122.52, given on a boundary (D78), not made of tapes; a true hybrid magnet needs
  one coupled Newton system of both, which is not built.

## 0.122.50 (quench heaters of the strand quench models heated the coil before they fired)

- **Fixed: a quench heater delivered one step of full power too much**, in `StrandQuench` and the models built on
  it (along the magnet, with fronts). A heater was at full power AT its firing time, and the heat step takes its
  source at the step's end, so the step that ENDED at the firing time was heated for its whole length.
  - **How much:** the length of that step times the heater's peak power. With ROXIE's pulse (7e5 W/m2, 38.5 ms)
    and a step of 20 ms before the firing the coil received 38 % more than the pulse holds, with 5 ms 13 %, with
    0.5 ms 2.6 %; and it received it early, by that step.
  - **Affected:** a run in which a heater fires after the start (`t_fire` > the first time, or a heater fired by
    `protect(...)` after detection) and the step before the firing is not short against the heater's time
    constant. The heaters then acted too early and too strongly, so the heater delays of such runs were too short;
    what that did to a hot-spot temperature depends on the case. Rerun them. Not affected: heaters fired at the start of the run, and runs without heaters.
  - Now the step that ends at the firing time is not heated and the next one is; the energy book
    (`E_heaters`) starts from the full power at the firing time. With the same three steps the coil's enthalpy
    is the pulse's energy to 1.3 % (the 60 steps' own error).

## 0.122.49 (a run that goes on from a state: the network's books of its first step; `rows=` without CHOLMOD)

- **`run_circuit(state=...)`: the network's books (`Enet`) and its heat no longer depend on whether the state you
  hand over holds the network's own unknowns.** The first step of such a run is booked from its end. Before, its
  trapezoid started from the powers of the unknowns as handed over, and a state without the nodes' potentials
  (`net.z_of(I_T=...)` alone, or no `z` at all) started from a network at rest: a dump's energy came out half a
  step short (0.72 % on a magnet discharged in a hundred steps). With the potentials given, the result moves by
  half a step times the change of the power within it (9e-5 on the same case). Currents were never affected.
- **Striated sheets with `rows=` on a machine without CHOLMOD: try `ss.pc_potential = "clip"`.** Without CHOLMOD
  the default cannot search for the share that keeps its matrix positive definite and factorises the matrix as it
  is. Measured on generic cables of helical layers: ten layers ramped to 1 T and half their critical current, GMRES
  iterations per Newton system on the plateau 50.4 with the default against 34.9 with "clip" (with CHOLMOD: 41.3
  and 38.7); twenty-one layers ramped to 0.05 T and 0.3 of their critical current on a cluster node without
  CHOLMOD, a first step of 11 s: the default did not converge in 80 Newton iterations, "clip" took 37 and went
  through the run (58.3 per system on the plateau). One case each, so this is a hint and not a new
  default. With CHOLMOD installed (`pip install cholespy`) the default is the measured choice (0.122.46).
## 0.122.48 (the supply's work in 3D was booked across a corner of the current; the rules decided on the pancake)

- **Fixed: `Model3D.run` booked the supply's work (`Wsrctr`, and `Wnettr` with a network) wrongly on the step after
  a breakpoint.** At a corner of the current the terminal voltage jumps (its inductive part goes with the rate),
  and the trapezoid of I V over the next step started from the value before the jump. The error is half that
  step times the jump of I V, made once per corner: on a strip ramped to 70 % of its critical current and held,
  1.6 % of the loss (0.1 % of the stored energy) at `dt_max` = 20 ms, 0.8 % at 10 ms. The same in a run that goes
  on from a state with current (`x0=`), whose first step started the book from zero power.
  - **Affected:** an energy balance made with `Wsrctr` or `Wnettr` across a breakpoint of a run with transport
    current. Not affected: the states, the losses (`Qtr`, `Qctr`, `Qvtr`), `Wexttr`, and every run driven by a
    field alone. `Model2D` has always booked that step from its end; `Model3D` does now.
  - With the fix the balance of that case closes to 5e-4 of the loss (3e-4 at half the steps).
- **`run_circuit` with a thermal model: the heat the network gives the conductor follows its loss book again.**
  0.122.47 booked the network's elements from the step's end after a breakpoint and left the heat source on the
  trapezoid, so on the step after a jump of the terminal current the two were half a step apart (2.2 % of the
  contact heat in a turn cut off from its supply at steps of a fiftieth of its time constant). They are one book
  again. If you ran such a case with 0.122.47 (a day old): rerun it.
- **The solver rules that were still open are decided, and no default has moved** (`docs/dev/ALGORITHMS.md`,
  0.122.48, has the runs): in 3D a preconditioner is still replaced at once and only when its extra iterations
  have cost a new one (a factorisation is worth about 200 iterations at 25 000 unknowns, measured), the Newton
  update is still cut by the 3D model's own rule (`cut_rule="share"` took 25 % more Newton iterations on the
  pancake with a defect), and the heat model still judges a new factorisation. Nothing to do.
## 0.122.47 (a fault in `run_circuit`'s network books at a switch; one Newton loop per model; more coil cases)

- **There is no tag v0.122.46.** Its commit is on `master` and everything in it is in 0.122.47, but its pipeline
  failed on one of the two test runners: a test of 0.122.45 compared the compiled block partition with a Python
  loop on a regular grid, where the last bit of a distance decides whether a block is compressed, and numpy's
  norm rounds that bit differently from one CPU to another. The code was right and the test was not: its
  reference now takes the distance by the compiled loop's own arithmetic. For you: on a regular grid of points
  a few blocks at the margin may be compressed on one machine and stored exactly on another; both are valid, and
  results agree within the compression tolerance.
- **Fixed: `run_circuit` booked the network's elements wrongly on the step after a breakpoint at which the
  network jumps** (a `circuits.Switch(t_open=)` that opens there, a prescribed terminal current that steps).
  `Enet` of that step started from the powers before the jump: a lead behind a switch that had just opened was
  booked half a step of its old power, and the dump lost half a step of its new one. Currents, voltages and the
  sheet loss were never affected. Now that step is booked from its end, as the supply's work is.
  - **How to tell if a result of yours is affected:** a `run_circuit` with `breakpoints=` at a time where the
    network switches or its current steps, and `Enet` (or a balance made with it) quoted across that time. The
    error is at most half a step's energy per element and breakpoint. Switches given as `events=` were right.
  - With `scheme="bdf2"` (the default) the books now close on such a run: 3e-5 of the field energy on a magnet
    discharged into a dump at steps of 20 ms. With `scheme="euler"` quote `Q`, not `Enet` or `Qtr`: their
    trapezoid is high by half a step over the time constant, which the fault used to hide in part.
- **Coils (`COILS.md`).** Verified in runs what 0.122.46 built: a magnet of 3D windings with a mirror image and
  with the compressed operator (2e-7 in the terminal's potential against both coils meshed), the heat book of a
  stack of tapes and of such a magnet in a coupled run, a stack along a racetrack. New: the edge layer of
  `CrossSection.heat(edges=)` holds its heat capacity (results with `edges=` and a law move by what the layer
  stores); a coil with turn-to-turn contacts beside an insulated coil in one magnet; a `circuits.Network` on top
  of coils with contacts (`magnet.network(model)` is then a `circuits.LadderNetwork`: a supply behind a switch
  with a dump across the magnet). To continue such a network from another run give the node potentials too
  (`net.z_of(I_T=..., z=...)`). Built and not run: such a network with a thermal model, or with capacitors,
  inductors or diodes.
- The Newton iterations of `Model3D.step` and `step_net`, and of the strand model with a drive, a series circuit
  and a network, are one loop per model now. Every run of the unit tests gives the same numbers to the last bit.
- **`VolumeModel.run` with `record=` times takes up to 23 % fewer steps** (40 records: 103 against 113 at
  `rtol=1e-3`; 200 records with `scheme="bdf3"`: 438 against 572), at the same error. It lands on a record time as
  the sheet models do, and no longer leaves a sliver of a step before it. Its steps differ from 0.122.46, so
  results move within the tolerance asked for. A run without record times takes the same number of steps.
  `StrandDynamics.run_adaptive` lands the same way: the same number of states on the cases measured.
- **New option for 3D runs with a network: `model.net_start = True`.** A step then starts between the last state
  and the extrapolated one where the residual is smallest, as steps without a network always did. On a strip
  driven through a resistor it saves 12 to 19 % of the Newton iterations (compressed: 23 % of the GMRES
  iterations) for the same result; on a small pancake with heat it changes nothing. Off by default until the
  runs at production size are read.
- **Known, not new: in 3D one large step of a transport current from rest is slow** (28 Newton iterations for a
  step from zero to 30 % of the critical current, where a run with a network needs 3). A ramp in ordinary steps
  is not affected (2.3 iterations a step on the same strip). If a run must start with a jump of the current,
  take the first step short (`dt_start=`), or close the terminal with a network that prescribes the current.

## 0.122.46 (one run loop, one Newton loop in 2D; magnets of several kinds of coil; why `rows=` needs twice the iterations)

**Coils (`COILS.md`), new:**
- **Two coils with turn-to-turn contacts in one magnet.** In series they are one ladder of all turns;
  `Magnet(..., circuit="separate")` gives a ladder per coil on its own terminal (`circuits.Ladders`). Still
  refused: a coil with contacts beside an insulated one, and a `circuits.Network` on top of ladders.
- **Tape coils and round-strand coils in one magnet, one way.** `Magnet.model(sources={supply: t -> A})` is the
  tape coils' model with the strand coils as applied field (in the equations, at the yoke and in Kc(B)).
  The other way is refused: `Magnet.dynamics()` of such a magnet, because the strand model takes no applied field.
- **A magnet of 3D windings**: `Magnet(windings, ...)` returns one `Model3D` with the terminals named
  "coil: terminal". **A yoke round a winding that carries a transport current is refused**: `Model3D(iron=)`
  cannot hold contacts or electrodes. Iron works round windings without terminals, in an applied field.
  Not tested: `images=` and `compress=` passed through such a magnet.
- **A stack of tapes along a winding's path**: `Winding(path, Stack(tape, N, d, contact=), contact=)`. Cables
  whose tapes change places (Roebel, T2, helical) are refused there. A stack along a `Racetrack` is tested for
  its geometry only.
- **Heat across the narrow edges of turns in 2D**: `CrossSection.heat(edges=)`, a conductance between the end
  nodes of the lines that meet. The edge layer's heat capacity is not in it.

**Striated sheets with `rows=`: why GMRES needs twice the iterations, found; nothing changes in a run.** The
preconditioner keeps the gain a row has from its filaments screening each other and leaves out the dense term
that answers that gain between neighbouring tapes; on a cable its matrix is then not positive definite, which
the share of the 2D potential (0.119.1) repairs at the price of the iterations. `ss.pc_potential = "clip"` is an
experimental alternative: 48 against 55 and 44 against 51 GMRES per system on plateaus of six and ten helical
layers, but on the ten layers the first step of the run took 19 Newton iterations against 3. Keep the default
unless your run is mostly plateaus, and compare the counts if you try it.

**Solvers:**

- **The time loops of `Model2D.run`, `run_circuit`, `Model3D.run` and `HeatModel.run` are one loop now.** Every run
  of the unit tests takes the same steps and gives the same numbers as before, to the last bit. Two things differ
  where a run breaks down:
  - `run_circuit` and `Model3D.run` try a failed step once more often before they give up (a step is redone at
    half its length as long as it was longer than `dt_min`; before, they stopped when the half would be shorter).
  - When Newton fails down to `dt_min`, all three raise `rebco_ai.linalg.runloop.Collapsed` (a `RuntimeError`, so
    code that caught that still does) with the last good state in `.state`. `Model2D.run` did so already.
- **Striated sheets with single cells (`FilamentCell`, no `rows=`): results move by about 1e-12**, and the cells
  take 0.1 % more iterations. A cell is now solved by the code that solves a row of filaments; its convergence
  test is up to a factor 1.4 sharper.
- **`VolumeModel`: after a linear solve that fails, GMRES goes on once from where it stopped** (as the other models
  do) before the step is taken as inexact, counted in `stats["gmres_failures"]` and warned about. A run in which
  no solve fails is unchanged. The warning now reads "in 2 x 200 iterations".
- New, for measurements: `Model2D.step_net(kappa_iters=)` and `VolumeInductance(pc_rule=)`. The defaults are what
  the code did before; `pc_rule="pair"` is measurably worse and is there to show it.

## 0.122.45 (solver options from the reorganisation; no result changes)

- **New option: `Model3D.kc_jacobian = True`** puts the dependence of Kc on the conductor's own field into the
  Newton matrix (`MODELS_3D.md`). Use it where `model.stats["kc_fallbacks"]` is not small: on stacked tapes at
  long steps, some steps find no Newton update with Kc following the field and are redone with Kc held.
  - With the option none are redone on the test case (three tapes 0.1 mm apart, 7 of 40 steps without it), and
    the run takes 181 Newton iterations in place of 232.
  - It costs one field evaluation in every Krylov iteration. Off by default until runs of production size say
    where it pays.
  - The loss of that case moves by 0.4 %: with the option Kc is at the new state in every step.
- **A warning the first time a Newton iteration is accepted without having converged** (`StalledWarning`), in the
  strand models and the striated sheet. Both accepted such steps before, counted in `stats["stalled"]`; the strand
  models said nothing. The steps accepted are the same.
- **Start-up: a few seconds more in a process that builds a compressed operator** (3 s for 3D sheets, 2 s in 2D,
  5 s for the iron's boundary elements, once per process). The three compressed operators now share one
  compiled ACA and one block partition; their results are bit for bit what they were.
- `REBCO_AI_ACA_GUARD` and `REBCO_AI_PARTITION_SPLIT` are switches for measurements of the code itself. Do not set
  them for a study: they change which blocks are compressed.
- Error-driven steps (`run(lte=...)`): measured on the first ramp of the 14 T block coil, the default rule and
  `lte=dict(estimate="extrapolation", scale="run")` reach the same accuracy for the same number of steps. The
  second follows its tolerance (error 1.2e-3 at `rtol=1e-3`, 1.8e-4 at 1e-4, of the loss) and rejects fewer
  steps; the default gives 2.5e-4 and 1.5e-4. The default is unchanged.

## 0.122.44 (coils: the heat model of a coil in 2D)

- **New: `CrossSection.heat(model, T0, between=, inside=, shells=)`** (`COILS.md`: The heat model of a coil in
  2D), and `Magnet.heat` for several coils. It gives the heat model coupled to the coil's field model
  (`quench.sheets2d.Conduction`) for `run(..., thermal=)` and `run_circuit`.
  - Every line of sheet is a line of the heat model with its conductor's layup. A line that stands for several
    tapes has their thickness.
  - `between`: what lies between two turns. A thermal law alone takes the thickness of the two turns' insulation
    from their envelopes; `(thickness, law)` or a dict for `thermal.Interface` say it otherwise.
  - `inside`: the same between neighbouring lines of one turn.
  - Cooling and other bodies go in as keywords (`robin`, `links`, `interfaces`, `extra_nodes`, `extra_blocks`).
- **New: `CrossSection.facing_turns(model)`** lists the turns that face each other across their broad faces, with
  the two lines through which they do. Rule: the nearest outer lines are parallel within 25 degrees, overlap
  along their width, and are no further apart than 1.5 times the distance they have when the insulated turns touch.
- **New: `quench.sheets2d.Conduction.on_model(model, shells, T0, pairs=...)`** builds the heat model on any
  `Model2D`'s own lines, as the 3D classmethod of the same name does. Until now a script wrote out the lines, their
  blocks and the pairs.
- A model made by `CrossSection.model()` now records which turn, line and block each sheet is (`model.section`).
- **Not in the heat model:** heat across the narrow edges, from a turn to the one beside it in the next layer; so
  two layers exchange heat only through what you add (`links`, `interfaces`). Turns that are images have the
  temperatures of their originals and are not modelled.
- Compared with the two conduction cases built by hand in `tests/unit/test_em2d_quench.py`: two tapes across
  Kapton, temperatures to 1e-12; a no-insulation pancake in r-z with the heat of its contacts, to 1e-10.

## 0.122.43 (coils: a magnet of several coils, each on its supply or in a network)

- **New: `coils.Magnet` holds several coils** (DECISIONS D76; `COILS.md`: A magnet). `Magnet(coils, iron, laws,
  symmetry=, circuit=)` with one cross-section, a list or {name: cross-section}.
  - `circuit=None`: all coils in series on one supply. `"separate"`: a supply per coil. A `circuits.Network`: its
    windings are the supplies, each the coil of its name (`sections=` puts several coils in one winding).
  - `model()` gives the field model with a circuit per supply, the yoke and the symmetry included; `currents(factor)`
    the supplies' currents for `run`; `network(model)` the network's rows for `run_circuit`; `dynamics()` the strand
    model with the network, its `sections` filled in.
  - `scale_current` takes one factor or {supply: factor}.
- **With a network a sheet model needs the magnet's length**, `model(length=...)` in the plane. The circuit
  voltage, the energy and the loss are then those of that length of all turns, the images included. Without it the
  voltage a network saw would be that of one metre of the modelled part only.
- **Changed: the source model of a `Magnet` is the attribute `static`**, where it was `model`. `model` is now the
  method. Nothing in the package or its tests read the attribute from outside.
- **A magnet without a yoke exists**: `Magnet(coils)`. Its `reaction` is zero and its `dynamics` models the
  symmetric part with the others as images.
- In the strand model with a network of several supplies, an ampere in a winding is an ampere in the blocks that
  carry their own supply's largest input current. One coil with `sections` written out keeps its unit, the largest
  block current of the whole coil.
- Compared with models written out by hand: two coils of tapes on two circuits bit for bit; a network of two
  windings against coupled inductors to 2.4e-5; a CLIQ discharge across one of two strand coils to 1e-9 of the
  current; two coils in a yoke against the one coil in it to 1e-9.
- Not built: a magnet of 3D windings and 3D iron; tapes and round strands in one magnet; two coils with
  turn-to-turn contacts in one magnet; a merged magnet keeps no ROXIE record (`quench_inputs`, the file's
  self-field rule), which stay with each coil.

## 0.122.42 (coils: the benchmarks are built through the coil objects; a winding's heat model; the coils page)

- **New page `docs/user/COILS.md`**: a coil of tapes in the plane, a no-insulation coil in r-z, a 3D winding with
  its heat model, the same coil in 2D and 3D, each with an example that runs as written.
- **New: `Winding.heat(model, T0, between=)`**, the heat model of a winding and its coupling to the field model
  (`quench.sheets3d.Conduction`): every path a shell of its conductor's layup, the layer between two wraps on the
  faces of the turn-to-turn contact. Terminals and other bodies go in as keywords. A winding without `contact`
  has no faces for the layer and is refused.
- **`benchmarks.hts14`, `psi_stack`, `pancake3d` and `racetrack_quench` build their coils through the objects.**
  - The two 3D benchmarks give the same models bit for bit. Their `info` has a new entry, `winding`.
  - HTS14 and the tape stack count the lines of a turn from its other side, so their unknowns come in another
    order and **their results move at round-off** (1e-13 on B1, on the stored energy and on b_n in units). Both
    reference tests pass unchanged. `hts14.cross_section()` gives the coil as an object.
  - In a run report the thermal contact between the wraps is now named `path k turn to turn`.
  - The sheets of a `CrossSection.model()` are tagged `turn k line j`, as HTS14's were, where 0.122.37 gave a tuple.
- The constructions the benchmarks used to write out are kept in the tests, as the reference the objects are
  compared with (`tests/unit/test_coils_cross_section_model.py`, `test_coils_winding.py`).
- Not built: the heat model of a coil in 2D; a magnet of several coils with separate supplies as one object.

## 0.122.41 (coils: the cross-section of a 3D winding)

- **New: `Winding.cross_section()`**, the `CrossSection` that the winding's paths define, so that a 2D and a 3D
  model of one coil come from one description: `w.model()` is the `Model3D`, `w.cross_section().model()` the
  `Model2D`, with the same conductor and the same contact.
  - Pancakes: the r-z plane (`metric="axi"`), every turn a line of the tape at the mean radius of its turn of the
    spiral, each path a block.
  - A racetrack: the plane through the middle of its straights, the return legs as images with the current
    reversed, the turn's length 2 straight + 2 pi rho.
- Checked against hand-built 2D models (inductance to 1e-13), and on the pancake benchmark's geometry the field at
  the centre of uniform turn currents is that of loops at the 3D winding's turns to 1e-4.
- **What the 2D ladder does not have:** in the 3D model the current enters and leaves over a whole turn, so the
  terminal turns carry about half of it; in the ladder every turn is closed by its own contact. Expect the two to
  differ by that near the terminals.
- All paths are taken to carry their current in the same sense. Paths of different kinds, or that do not share a
  plane and a symmetry, have no single cross-section (refused). The reverse does not exist: a cross-section does
  not say how its ends are wound.
- **A bare sheet law is accepted as a block's conductor in `CrossSection`** (one line of it), as everywhere else in
  the package; 0.122.37 refused it. Anything that is neither a conductor nor a law is still a `TypeError`.
- A further path needs one more method for this, `section(height, group)`.

## 0.122.40 (coils: a turn-to-turn contact in a cross-section; the r-z plane)

- **New on `coils.CrossSection`: `contact=`, `turn_length=`, `metric=`, and `network()`.** A no-insulation or
  metal-insulation coil in 2D was a list of groups with `ell` and a `TurnLadder` put together by each script.

  ```python
  outline = CableEnvelope(w, t, t)
  turns = [Turn(outline, z0, r, 0.0) for r in radii]            # "axi": a turn's x is z and its y is r
  coil = CrossSection.symmetric(turns, {0: 1.0}, {0: (1, 1)}, {0: Tape(law, width=w)}, (1, 0),
                                metric="axi", contact=1e-8)     # ohm m2 from turn to turn; the other pancake the mirror image
  model = coil.model(ne=12)                                     # every turn a circuit of its own
  out = model.run_circuit(coil.network(model, I_T=supply, mult=2), t_end)
  ```

- With a contact every turn of the symmetric part is a circuit, in the order of `turns`; without one the coil is
  one circuit as before. `network()` refuses a coil without contact.
- **In the plane the turn's length has to be given** (`turn_length=`: a number, one per turn, or a callable of
  the turn): a cross-section does not know how its ends are wound. In `"axi"` it is 2 pi r. This is the lumped
  length that makes a finite contact resistance possible in 2D at all; a contact between the tapes INSIDE a turn
  still has no equation there and stays refused.
- `mult` of `network()` is the number of identical copies in series that the modelled turns stand for. It is
  given, not derived: the mirror image of a pancake is a copy (2), the return leg of a turn in the plane is not
  (its length is in `turn_length`).
- Both hand-built cases of `tests/unit/test_em2d_circuit.py` built this way are equal bit for bit, a charge
  through the contacts included.
- Not built: the heat model of a coil (`heat()`), and a contact or the r-z plane for the strand model (refused).

## 0.122.39 (coils: a 3D winding from its path, its conductor, its contact and its terminals)

- **New: `coils.Winding`, with the paths `coils.Pancake` and `coils.Racetrack`.** Until now a 3D winding was a mesh
  generator's result, and each case added the law, the contact of the sheet with itself, the electrodes and their
  triangles by hand (`benchmarks/pancake3d.py`, `racetrack_quench.py`).

  ```python
  from rebco_ai.coils import Pancake, Winding
  halves = [Pancake(r_in, pitch, turns, z0=k * (height + gap), ccw=(k == 0)) for k in range(2)]   # a double pancake
  w = Winding(halves, tape, contact=rho_ct, n_along=30, n_across=4,                               # ohm m2 from turn to turn
              terminals=[dict(name="in", end="outer", paths=[0], rho=rho_t), dict(name="mid", end="inner", rho=rho_t),
                         dict(name="out", end="outer", paths=[1], rho=rho_t, ground=True)])
  model = w.model(compress={})                                                                    # Model3D
  ```

  `w.s_tri` is the turn coordinate of every triangle, `w.path_of_tri` its path, `w.info()` the description for a
  run report. The height of the sheet is the tape's width (`Tape(law, width=)`), or `height=`.
- Both benchmarks built this way give the hand-built models bit for bit: mesh, contact quadrature, electrode
  nodes, inductance (`tests/unit/test_coils_winding.py`). The benchmarks keep their own code as the reference.
- **A path is an object of its own** (`sheet()`, `pitch`, `turns`), so that further paths (a straight cable, a
  cable on a spline, flared ends, cos-theta, canted cos-theta) are additions beside these two.
- Not built: a cable of several tapes carried along a path (refused); the heat model of a winding (`heat()`), which
  the benchmarks still assemble; the cross-section of a winding in a plane.
- `coils.Winding` is not `circuits.Winding` (a branch of a circuit network). Import each from its package.

## 0.122.38 (circuit runs: a step no longer fails or not by the last bit)

- **Fixed: `Model2D.run_circuit` could take steps that depended on round-off**, on circuits whose rows are small in
  volts per ampere (a loop of nano-ohms: one turn through a contact, a short sample). How to recognise it in a
  result from before: Newton counts of 4 to 9 per step where 2 would do, steps redone shorter for no visible reason,
  and a result that moves by 1e-3 when an input moves by 1e-13.
- The cause. The circuit step lets its line search act only once the linear rows (group currents, circuit rows) are
  closed. For the circuit rows "closed" was a threshold of 1e-9 of the current scale, amperes, compared with a
  residual in volts. With rows of 1e-9 V/A they counted as closed while the current was still 1e-6 of its scale
  off; the search then judged each step by the field residual, which was at round-off (1e-23), and cut it at
  random. Newton sometimes ran out of iterations, and the step was redone at half its length.
- Now a row is closed when its residual means less than 1e-9 of the current scale through the row's own slope, or
  is at the linear solver's accuracy on the residual the step started from.
- Found because the pipeline of 0.122.35 failed on a test that passed on the laptop
  (`test_a_contact_that_warms_with_its_turn_follows_the_coupled_ode`): the new copper table differs from the old by
  1e-15 between 4 and 300 K, and that was enough. On that case: 218 Newton iterations for 100 steps where there were
  387 to 861, and the current after the run moves by 8e-13 for a table moved by 1e-12 where it moved by 1.6e-3.
- **0.122.35, 0.122.36 and 0.122.37 have no tag**: their commits are on `master`, but the pipeline of 0.122.35
  failed on this, and the two after it were not pushed on their own. `v0.122.38` is the first tested release that
  contains them.
- The 3D circuit step (`Model3D.step_net`) has no line search and no such threshold.

## 0.122.37 (coils: a coil of tapes in the plane from its turns and its conductor)

- **New: `CrossSection.model()`**, the coil as unknown currents in its conductors. For tapes and stacks of tapes it
  is a `Model2D` with every tape a line of sheet across its turn, the symmetric part as unknowns and the rest as
  images; for cables of round strands `model(current=...)` is `dynamics(current)`. Until now a coil of tapes was
  built sheet by sheet in every script (`benchmarks/hts14.py`, `psi_stack.py`). Example: `CONDUCTORS.md`, "In a
  coil's cross-section".
- **New: every conductor answers `in_cross_section()`** (the sixth question, DECISIONS D75): lines of sheet for a
  `Tape` and a `Stack`, points for a strand cable. `CrossSection.symmetric(turns, ...)` writes out the copies of
  the turns under the symmetry.
- **`Stack(tape, N, d)` without a period `L`** is a cross-section only: no mesh, and `model()` says so. With `L` it
  is the 3D cable it was. `L` is no longer a required argument; the order of the arguments is unchanged.
- **One circuit.** The model's current (A) is that of the block with the largest `current`; other blocks carry it
  in the ratio of their `current`. Blocks on separate supplies are not built.
- **A contact resistance between the tapes of a stack is refused in a cross-section** (`NotImplementedError`): per
  unit length it has no equation. Its two limits are `parallel="all"` (the tapes share the turn's current) and
  neither argument (each tape carries its share). Roebel, T2, helical and meander cables have no single
  cross-section and say so.
- `lines=` fewer than the tapes needs the law of the lumped line (`law=`): there is no general way to scale a law
  to several tapes (a Kc fit has `layers=`).
- The two benchmarks still build their sheets by hand; they are the reference of the test and lose that code in
  the last step of the coil interface. Tapes and strands in one coil are refused.

## 0.122.36 (coils: a cross-section needs no ROXIE file)

- **New: `coils.CrossSection`**, the coil in the plane as an object of its own: turns, currents and conductors per
  block, and the symmetry that a yoke may be reduced by. It has `strands`, `harmonics`, `margins`, `cells`,
  `dynamics`, `with_winding`, `with_cable` and `with_iron(mesh, laws)`. First step of the coil interface
  (`docs/dev/COIL_INTERFACE.md`, DECISIONS D75).
- **`coils.Coil` is a `CrossSection` with a ROXIE input's record** (`lself`, `iron_options`, `title`, `quench`,
  `winding`, `not_read`, and the methods that read them: `quench_inputs`, `electrical_order`, `with_iron` from an
  .iron file). Nothing a study does with a coil from `read_coil` changes, and no result moved.
- Two things differ for code that builds a `Coil` itself, which only the reader did: the record's fields are given
  by keyword (`Coil(turns, primary, current, n, conductor, lself=True, ...)`; the sixth positional argument is now
  `symmetry`), and `coil.symmetry` is `(iron_options["mirror_x"], iron_options["mirror_y"])` and follows them.
- `margins(self_field="file")` of a cross-section without a file is `"none"`: there is no LSELF to ask.
- Not yet: a cross-section of tapes (HTS14, a pancake in r-z) is still built by hand as sheets and groups. That is
  the next step.

## 0.122.35 (materials: the copper of a tape has the strands' heat capacity)

- **Results of a tape model move outside 4 to 300 K only** (DECISIONS D74). `thermal.Copper`, and with it every
  layup, cable law and quench model that names no source, takes the heat capacity `NIST` as a strand does: NIST's
  polynomial down to 1 K and cp = 361.5 + 0.093 T J/(kg K) above 300 K. Until now it was linear in T below 4 K and
  held at its 300 K value above (`NIST-CLAMPED`): 1.85 times higher at 1.9 K, 2.3 % lower at 400 K, the same from
  4 to 300 K. The enthalpy from 4 K, which a hot spot integrates, is unchanged at 300 K, 0.12 % higher at 350 K and
  0.39 % at 400 K. `thermal.Copper(RRR, source=dict(cv="NIST-CLAMPED"))` is the copper of before.
- `Copper.T_range` stays 4 to 300 K, so a run report still flags temperatures outside it: the conductivity and the
  other layers of a tape have no source there.
- `cryo.SHEET_CV` is gone; `cryo.DEFAULT["copper", "cv"]` is the one default, and `cryo.copper_sources()` says what
  a `thermal.Copper` takes.
- With this a tape and a strand that name no source stand on the same copper in all three properties.

## 0.122.34 (strands with a yoke: the iron's correction stopped early)

- Small correction to strand models with a yoke (`Coil.dynamics` of a magnet with iron). The iron's correction
  between strand iterations (`em2d.strands.IronCoupling`) treated a residual below 1e-12 of the sources' scale as
  converged. The iron's rows are scaled by its reluctivity, a thousand times smaller than air's, so that floor was
  reached before the potential was converged: on the yoke of the tests (4577 free nodes) the iron's potential was
  2.5e-9 of its largest value away from the iron's own solve, 25 times the Newton tolerance of 1e-10. With the
  floor at 1e-14 (the value found for `Iron.solve` in 0.122.33) it is 6e-13, for one Newton iteration more in 56.
  No shipped result or test tolerance moved; fields and losses of such a run change in the ninth digit.

## 0.122.33 (iron: the Newton steps keep their factorisation)

- A model with a saturating yoke is faster and its results move by round-off only. `Iron.solve` factorised its
  Jacobian at every iteration of its own Newton, and a sheet model calls it at every residual of its Newton: on the
  HTS14 benchmark's first ramp (4560 unknowns, the shipped yoke) that was 7353 factorisations and 42 s of 138.6 s.
  The steps are now solved by GMRES on the true Jacobian, preconditioned by the factorisation that is kept and
  replaced when a step takes more than 12 iterations (`Iron.direction`; the rule of the strand models' iron). Same
  case: 3268 factorisations, the same 7353 Newton iterations, 119.2 s, b3 at the two plateaus to 4e-13 of before.
  Linear iron is factorised once for all solves, and solved directly as before.
- **What a user may notice:** two solves of the same state of a saturating yoke are no longer identical to the last
  bit, since each is preconditioned by what the solve before it left; they agree to the Newton tolerance (1e-10 of
  the potential). `Iron.stale = 0` gives a factorisation at every step again. `Iron.stats` has two new counts,
  `factorisations` and `gmres`.
- The gain is 14 % and not more because a yoke's Jacobian changes much between the first iterates of each solve:
  raising the threshold to 20 or 40 iterations saves factorisations and spends the time in GMRES (118.5 s, 125.8 s);
  solving the steps to 1e-4 instead of 1e-8 is faster (107.6 s) but sends some solves to the damped Newton, and
  was not taken.

## 0.122.32 (materials: one mixture law)

- No result changes. `materials.thermal.Layup` (layers by thickness) and `quench.strands.CableLaw` (shares of a
  cable's cross-section, void allowed, the copper alone conducting) were two classes with the same two sums; both
  are now constructors of `thermal.Mixture(store, conduct, total=None)`, and each gives what it gave to round-off.
  **New for a user:** a conductor that is neither (tapes on a copper former with solder, a rope) is a list of
  parts given to `Mixture`: what stores heat, what conducts along it, and whether the parts fill the medium.
- A `Layup` still takes the intersection of its layers' ranges and still passes a layer's range warning on
  (Hastelloy's conductivity above 200 K); the through-thickness conductivity `k_perp` stays with `Layup`, since it
  needs layers in series.

## 0.122.31 (materials: one copper for every conductor that names none; RESULTS MOVE by up to 2 %)

- **The default copper changed, for tapes and for strands** (owner's decision, D73). A conductor that names no
  source now gets the same copper whether it is a tape or a strand: thermal conductivity from the closed form of
  NIST Monograph 177 (`NIST-CLOSED-FORM`), resistivity with the magnetoresistance continued to zero field
  (`NIST-CONTINUED`). What moves, measured:
  - **Sheet models, thermal conductivity only** (`thermal.Copper`, and so a `Layup` with copper): 0.988 to 1.011
    of the old value at RRR 100 between 4.2 and 300 K, 0.990 to 1.010 at RRR 50, 0.990 to 1.018 at RRR 300. Outside
    RRR 50 to 500 it moves a lot, and for the better: the old fit was held at RRR 50 and 500 (0.122.30 below). Below
    4 K the old value was held at its 4 K value; the new one falls with T, as copper does. The resistivity and
    the heat capacity of the sheets have not moved.
  - **Strand models of a conductor made by hand** (`Strand`, `miits`; not a coil read from a ROXIE file, see below):
    resistivity 0.2 to 0.4 % lower above 77 K at any field; below 0.1 T it is now HIGHER by 0.4 % at RRR 50, 0.6 %
    at RRR 100 and 2 % at RRR 300 (at 0.05 T, up to 20 K), because the magnetoresistance no longer switches off
    there; conductivity the inverse of that. MIITs to 400 K: +0.2 % at 0 and 5 T, +0.06 % at 0.05 T (-0.4 % to
    50 K there). The heat capacity has not moved.
  - No tolerance of a test was changed. The tests and the three benchmarks that compare with the old code or
    with a published result name their copper.
- **A coil read from a ROXIE file keeps ROXIE's fits, and its results do not move.** `read_cadata` / `read_coil`
  now give every conductor the sources that its quench material set selects in the cable database's QUENCH table
  (CuHeatCapa, CuThermCond, CuElecRes, SCHeatCapa: 1 MATPRO, 2 CUDI, 3 NIST), and ROXIE's NIST copper where the
  file has no table or the conductor names no set (`Conductor.sources`). `Strand.of`, `StrandQuench` and
  `Coil.dynamics` take them unless you give `sources=` (`sources={}`: the package's defaults). Until this release
  the QUENCH table's choice of fits was not read at all: a file that selected CUDI or MATPRO was computed with NIST.
  **If your cable database selects CUDI or MATPRO, your strand results change with this release, towards what
  ROXIE computes.** Not read: the insulation and filling options (they choose the material, which
  `StrandQuench` takes from its own arguments).
- **To get the old numbers:** sheets `thermal.Copper(RRR, source=dict(k="NIST-RATIONAL"))`; a strand made by hand
  `Strand(..., sources=cryo.COPPER_ROXIE)`, `miits(..., sources=cryo.COPPER_ROXIE)`.
- `cryo.COPPER_OF_THE_SHEETS`, introduced in 0.122.30, is gone after one release: the sheets' copper is the default
  now. `cryo.copper_sources()` says what a `thermal.Copper` takes.
- **`copper.k_cu_nist` (source `NIST-RATIONAL`) warns outside RRR 50 to 500** (`MaterialRangeWarning`); its values
  are unchanged. The default does not use it and does not warn.
- **The heat capacity (open here, decided in 0.122.35: `NIST` for both).** In this release it is the one property that is still not the same for a tape
  (`NIST-CLAMPED`) and a strand (`NIST`). The two are the same polynomial from 4 to 300 K. Outside, the tape's is
  1.85 times too high at 1.9 K and 2.3 % low at 400 K; a tape model flags temperatures outside 4 to 300 K
  (`in_range`), and `thermal.Copper(RRR, source=dict(cv="NIST"))` takes the strands'.

## 0.122.30 (materials: one copper for a tape and a strand, on request)

- **A tape and a strand of the same copper do not have the same copper unless you ask for it.** The sheet models
  (`thermal.Copper`, `OhmicT.copper`, `Stabilised`) take the fits of `materials/copper.py`; the strand models
  (`Strand`, `StrandQuench`) take the registry's default, `NIST` in ROXIE's form. At RRR 100 the two differ by up
  to 1.2 % in the thermal conductivity (1.8 % at RRR 300), by 0.4 % in the resistivity above 77 K, and in the
  resistivity below 0.1 T in a field (ROXIE's form switches the magnetoresistance off there). The heat capacities
  are the same from 4 to 300 K. This has been so since the strand models exist; what is new is the way to remove it:
  - a strand on the sheets' copper: `Strand(..., sources=cryo.COPPER_OF_THE_SHEETS)`;
  - a sheet on the strands' copper: `thermal.Copper(RRR, source="NIST")`, `OhmicT.copper(t, RRR, T0, source="NIST")`,
    `Stabilised(..., source="NIST")`. Also `"CUDI"`, `"MATPRO"`, or one property: `Copper(RRR, source=dict(k="NIST"))`.
- **`thermal.Copper(RRR)` conducts heat wrongly outside RRR 50 to 500, and says nothing** (found by the fitting
  session on this release; it has always been so). Its conductivity is NIST's rational fit, which exists for RRR 50
  to 500 and is held at the nearest of the two outside, while its resistivity follows the RRR given. At 4 K:
  RRR 20 gives 320 W/(m K) where the resistivity and the closed form of NIST Monograph 177 both give 126 (2.5 times
  too high; 1368 against 595 at 20 K), RRR 1000 gives 3182 where they give 6254 (half). Inside RRR 50 to 500 the
  two fits agree to about 3 %. **Recognise it:** a stabiliser or a matrix with RRR below 50 or above 500 in a
  thermal or quench model of sheets. **Workaround, new in this release:** `thermal.Copper(RRR, source=dict(k="NIST"))`
  takes the closed form, which follows any RRR. Whether a warning is raised, and which fit is the default, is with
  the owner; nothing is changed here.
- The sheets' fits are in the registry as `NIST-CLAMPED` (cv), `NIST-RATIONAL` (k) and `NIST-CONTINUED` (rho). Two
  functions were both called `k_cu_nist` (`copper.k_cu_nist`, `cryo.k_cu_nist`) and are two different fits; both
  names stay importable, and the registry now tells them apart.
- **No default has moved and no result changes**: a conductor that names no source gets what it got before. No
  critical-current fit is touched.

## 0.122.29 (documentation: the usage page is one page per task)

- No code changes. `docs/user/USAGE.md` was one page of 1250 lines ordered by module. Its sections are now seven
  pages by task, with their text and headings unchanged: `MATERIALS.md`, `MODELS_2D.md`, `MODELS_3D.md`,
  `SOURCES_AND_IRON.md`, `FIELD_AT_POINTS.md`, `LARGE_MODELS.md`, `QUENCH.md`. `USAGE.md` keeps the installation,
  the cluster and the run reports, and a table of the pages with the sections each holds. **An entry below, a
  docstring or a note of yours that says "`USAGE.md`, section ..." is found through that table.** The task map of
  `AGENTS.md` names the page with the heading; a test checks that every page and heading the two tables name
  exists.

## 0.122.28 (couplings: the heat step that fails at a quench's onset, measured and kept)

- No code changes. The strand quench model's rule for a heat step that does not converge at the onset of a quench
  (sub-steps with the Joule heat of each sub-step's start) was measured against implicit sub-steps and kept; a test
  now checks that the rule is in fact taken on the heater case. What to know when you use `StrandQuench`:
  **`q.stats["heat_substeps"]` above zero is normal at an onset**, and the hot spot at the end of a 50 ms heater
  quench of the test coil is converged to about 0.15 K at 40 field steps and above (0.6 K low at 20).

## 0.122.27 (documentation: one page for the conductor types)

- New page `docs/user/CONDUCTORS.md`: what a tape, a strand, a Rutherford cable, a cable of tapes and a normal
  conductor are to the models, the five questions each answers, and an example per type. A test runs the examples.
  No code changes.

## 0.122.26 (couplings: one loop for field and heat)

- No result changes: the passes between a field step and a heat step are written once
  (`linalg.fixedpoint.alternate`) and used by `Model2D`, `Model3D` and `StrandQuench`. Checked on the 35 quench
  tests of the three models: 4077 coupled steps, every returned array the same to the last bit.
- **`Model2D` now counts steps whose temperatures did not agree** within `couple_it` passes, in
  `model.stats["thermal_unconverged"]`, as `Model3D` did. Such a step is accepted as it is in both sheet models (the
  step control then limits how far the temperature moves); the strand models raise an error instead. A count that
  is not zero means: lower `dT_max` or raise `couple_it`.
- `QuenchAlong` keeps its own loop: it ends BEFORE the heat step when the fields have not moved and replays the
  lines' own steps, which is another iteration and not this one.

## 0.122.25 (couplings: a network's capacitors and inductors under BDF2, a wrong result until now)

- **WRONG RESULTS up to 0.122.24: a capacitor or an inductor in a `Network` attached to a sheet model
  (`Model2D.run_circuit(net)`, `Model3D.run(network=)`) acted as 1.5 times its value** whenever the run used the
  default scheme (`scheme="bdf2"`, the default since 0.38.0). The sheet models take a BDF2 step as an Euler step of
  length h / a0 from a combination of their last two states, and handed the network that shortened step with its
  LAST state alone: every rate in the network came out a0 = 3/2 too large. Not a discretisation error: no step
  size cured it.
  - **How to recognise it:** the network holds a `C` or an `L` (not only `R`, `V`, `Switch`, `Diode`), the model is
    a sheet model, and `scheme` was not `"euler"`. An LC oscillation was sqrt(1.5) = 1.22 times too slow and its
    current peak 1.22 times too high; an L/R charge through a network inductor was 16 % low after one time constant.
  - **Not affected:** networks of resistors, sources, switches and diodes (dump resistors, crowbars: the usual
    case); `Diagonal` rows and the turn ladders (they hold no rates of their own); every run with `scheme="euler"`;
    the strand models (`Coil.dynamics`, `StrandQuench`), which step their network with the BDF2 coefficients themselves.
  - **Fixed:** the network gets the same combination of its last two states. It is second order in the network now
    (LC ring, error of the peak: 2.1, 0.50, 0.12 % at 50, 100, 200 steps per period; Euler: 9.2, 4.8, 2.4 %).
  - **Workaround for older versions:** `scheme="euler"`.
- The step after a network's start (its unknowns all zero: capacitors and inductors at their initial values) is an
  Euler step as well, since the start is no history to combine. A run with a network therefore begins with two
  Euler steps where it had one.

## 0.122.24 (couplings: the front tracker's hot spot is integrated on the enthalpy)

- **`QuenchFronts`' hot-spot temperature (`T_hot`, and `T_max` where the hot spot sets it) was low on long steps.**
  The adiabatic integral ran on the temperature, dT/dt = p / cv(T), by a midpoint rule in 8 sub-steps, and the
  capacity's rise between 4 and 100 K is what such a rule integrates badly. On a cable of the invented coil at a
  held 9 kA (4.2 K to 174 K in 0.2 s) it was 0.04 K low with steps of 0.5 ms, 0.66 K at 2 ms and 12.9 K at 10 ms.
  It runs on the enthalpy now, with the law's exact T(h), as `quench.sheets2d.Adiabatic` always did: 8e-5, 1.2e-3
  and 0.03 K at the same steps. **Which results move:** a `T_hot` from a run with steps of a millisecond or more
  rises, by the numbers above at most; runs at 0.5 ms and below move by hundredths of a kelvin. Fronts, currents
  and voltages do not depend on `T_hot` and are unchanged.

## 0.122.23 (conductor interface: the last type questions leave the models)

- **A power law of your own is treated alike in 2D and 3D.** A law that is not a subclass of `PowerLaw` but has `n`
  and `Ec` is a power law to both models now (`conductors.sheet.is_power_law`): its elements get the Newton cuts
  and, in 3D, the linearisation through the inverse law. Before, `Model2D` took any law with `n` as one and
  `Model3D` only subclasses of `PowerLaw`, so such a law converged in 2D and was iterated as an ordinary nonlinear
  resistance in 3D. **How to recognise it:** `model.stiff` (3D) or `model.pl_mask` (2D) is False on elements of a
  power law you wrote. No shipped law is affected: for all of them the old and the new test agree.
- A law of your own with `n` and WITHOUT `Ec` is no longer taken as a power law in 2D: give it `Ec` (V/m).
- The front tracker asks the cable's heat law for the copper's conductivity (`CableLaw.k_metal`) where it divided
  the medium's by `law.f_cu`: the same number to rounding.

## 0.122.22 (conductor interface: `Rutherford`, and the base for further strand cables)

- **New: `conductors.strand_cables.Rutherford` and its base `StrandCable`.** `Rutherford.of(coil.conductor[block])`
  holds one `Strand`, the number of strands, the envelope, twist pitch, Rc and Ra, and answers in the cable's
  measure: `critical(B, T)` (A, the strands' sum), `electric_field(I, B, T)` (the current shared equally),
  `magnetisation()`, `heat()`, `network()` (`band_conductance` of its own numbers). `Coil.dynamics` and
  `cable_network` ask it; their results are the same to the last bit.
- The conductor table's row (`conductors.rutherford.Conductor`) stays what a coil keeps per block and what ROXIE's
  files are read into. Nothing a script uses has moved.
- **The n-value a cable reports is its strand's** (`cable.n_of == "strand"`), not a measured cable n: a cable's n is
  lowered by inhomogeneity and current transfer and overestimates field drift (D70, question 7).
- A further strand cable (a rope, a cable in a conduit) is a subclass of `StrandCable` with its own `network()`;
  the base's is `None`, strands insulated from each other. `docs/dev/CONDUCTOR_INTERFACE.md`, section 5.

## 0.122.21 (conductor interface: tape cables as objects with their contact resistance)

- **New: `conductors.tape_cables.Stack`, `Roebel`, `T2`, `Helical`, `MeanderPair`** (and their base `TapeCable`). A cable
  object holds its mesh, the conductor of every mesh region, which tapes face each other and the contact's
  resistance times area (`contact=`, ohm m2; `None`: insulated). `cable.model(images=2)` is the `Model3D` a script
  built by hand from `cable.mesh`, `cable.laws()`, `cable.network()` (the `contacts=` list) and `cable.images(2)`.
  The generators (`stack_cable`, `roebel_cable`, ...) are unchanged and every script that uses them stays valid.
- **A contact joins the tapes.** Endless tapes in contact must share one voltage per period, so a cable object
  given `contact=` and no `parallel=` joins all its tapes at the ends (`parallel="all"`); `currents=` then has one
  entry for the cable. Insulated, each tape keeps its own current as before.
- Roebel and T^2 cables had no written recipe for their contacts. The objects find the touching pairs from the
  strands' paths (`facing_pairs`: levels within 1.5 d and overlapping widths). In a Roebel cable these are the
  neighbours round the loop of slots only; in a T^2 cable of three tapes every pair.
- `Helical(..., contact=)` numbers its mesh regions per LAYER (2 i filaments, 2 i + 1 grooves), also without a
  contact; `helical_layers` keeps its default (`regions="material"`).
- A further cable type (a rope, stacks in a grooved core) needs a mesh generator and the list of touching tapes:
  `TapeCable(mesh, info, tape, roles, touching, contact=, gap=)`. `docs/dev/CONDUCTOR_INTERFACE.md`, section 5.

## 0.122.20 (conductor interface: the sheet quench models take the heat law from the tape)

- **`Adiabatic(model, T0=...)` and `Conduction.on_model(model, T0=...)` need no thermal law** where the sheets or
  regions were given as `Tape(law, layup)`: each tape answers with its layup and the layup's thickness. Given
  beside the model as before (`Adiabatic(model, law, thickness, T0)`, `on_model(model, {region: (law, t)})`) they
  work unchanged, and a thickness given beside a tape overrides its layup's. The same temperatures to the last bit.
- `Adiabatic`'s `T0` has a default now (4.2 K) because `law` and `thickness` became optional before it: **pass `T0`
  by name or check that you pass it**; positional calls with all four arguments are unchanged.

## 0.122.19 (conductor interface: temperature is an argument on the strand side too)

- **`StrandDynamics.step(st, t1, order, T=None)`** takes the points' temperatures (K, one per point), and
  `FilamentMagnetisation.moment`, `magnetisation` and `commit` take `T=None`. The quench models pass their
  temperatures this way. Until 0.122.18 they overwrote `sd.T_points` and `sd.pc.T` before every field step.
- **If a script of yours read `sd.T_points` or `sd.pc.T` after a quench run to get the temperatures: they are the
  conductors' operating temperature now, before and after.** The run's temperatures are in its states (`out[k]["T"]`,
  per cable; `q.cable` maps points to cables). Results of the runs themselves are unchanged.
- A magnetisation law of your own with `moment(B, state)` and `commit(B, state)` keeps working in a run without a
  thermal model; in a quench run it is now called with a third argument, the temperatures.

## 0.122.18 (conductor interface: a cable holds its own twist pitch, Rc and Ra)

- **`coil = coil.with_cable(twist_pitch=0.1, Rc=50e-6, Ra=10e-6)`** (for all blocks, or `blocks=[...]`) stores the
  cable's transposition pitch and contact resistances with its conductor; `coil.dynamics(...)` then needs no such
  arguments. Given as arguments they still work and override the stored values for that call (D70, question 4). The
  states are the same to the last bit either way.
- A coil read from a ROXIE input has none stored (the conductor table does not hold them): as before, no
  interstrand currents unless you give `Rc`.
- `rebco_ai.conductors.rutherford.cable_network(conductor)` gives the cable's strand-to-strand conductances.
- Not done: the contact resistance of TAPE cables (stack, Roebel) as a property of a cable object. The tape-cable
  generators return a mesh and a dictionary, and the contacts are an argument of `Model3D`; that needs the cable
  classes of the interface note's section 2, which are not built.

## 0.122.17 (conductor interface: the strand models ask the `Strand` object)

- **`StrandQuench`, `QuenchAlong` and `QuenchFronts` take the current-sharing field, the copper's resistance and the
  superconductor's heat capacity from one `Strand` per conductor of the input** (`quench.strands`: the attribute
  `strands`), and `Coil.dynamics` takes the filaments' data and the twist pitch from one per block (`sd.strands`).
  Results agree with the assembly they replace to 1e-9 (power law) and 1e-12 (sharp law), tested; no test value
  moved.
- A conductor with superconductor and no critical-current fit now raises a `ValueError` when a quench model is
  built, where it failed inside the first step with a `TypeError`.
- Removed (private): `StrandQuench._jc`, `_Asc_p`, `QuenchAlong._law_of`. `A_cu`, `A_sc`, `rrr_c`, `share` and
  `rho` stay.
- Next: the Rutherford cable as an object with its own Rc, Ra and twist pitch (D70, question 4).

## 0.122.16 (conductor interface: the `Strand` object)

- **`rebco_ai.conductors.strand.Strand(jc, diameter, cu_sc, filament_diameter, filament_twist, rrr, n, Ec, T, ...)`**,
  or `Strand.of(conductor)` from a row of ROXIE's conductor table, is a round composite strand with the same
  answers as `Tape`, in amperes: `critical(B, T)`, `electric_field(I, B, T)` (signed, with the superconductor's
  share), `magnetisation()` (the filaments' hysteresis law), `coupling_time(B, T)`, `heat()`. Each is tested against
  what `StrandQuench` and `Coil.dynamics` compute from the same pieces today.
- **Nothing calls it yet.** `Coil.dynamics`, `StrandDynamics` and the quench models still put the pieces together
  themselves; moving them onto `Strand`, the `Rutherford` cable with its own Rc, Ra and twist pitch, and
  temperature as an argument in place of `sd.T_points` and `pc.T` are the next steps (`docs/dev/CONDUCTOR_INTERFACE.md`).

## 0.122.15 (conductor interface: the `Tape` object)

- **`rebco_ai.conductors.tape.Tape(law, layup=None, width=None, name=)`** is a coated conductor as one object:
  `critical(Bt, Bn, T)`, `electric_field(K, Bt, Bn, T)` (with the share of the current in the superconductor),
  `magnetisation()` (None: the sheet model resolves it) and `heat()` (its layup). `Sheet(..., tape)` and
  `Model3D(mesh, tape)` or `{region: tape}` take it wherever they took a law, and compute with the tape's law: the
  same numbers to the last bit. A bare law stays valid everywhere; no script has to change.
- Not built yet: the `Strand` object and the cables, the heat and quench models asking the conductor for its heat
  law (they are still given the layup separately), and temperature as an argument on the strand side.

## 0.122.14 (conductor interface: two questions the models asked of a law have one answer each)

- **A law you wrote yourself that has no `field_dependent` attribute now gets its self field in `Model3D` too.**
  `Model2D` has always assumed that such a law depends on the field; `Model3D` assumed that it does not and
  evaluated its Kc without the field of the sheet currents, without a word. Every law of the package states the
  attribute, so no result of a packaged law moves. To keep the old 3D behaviour for your law, give it
  `field_dependent = False` or pass `self_field=False`.
- `rebco_ai.conductors.sheet.depends_on_field(law)` and `parallel_conductance(law, aux)` are what both models call.
- The owner's yes to question 4 of the conductor interface is recorded (D70): twist pitch, Rc and Ra will be
  stored in the cable object.

## 0.122.13 (the conductor interface agreed, D70; its first step: one law for a superconductor with metal in parallel)

- **The owner agreed `docs/dev/CONDUCTOR_INTERFACE.md`** (DECISIONS D70). It is built in the order of its section
  3; this release is step 1 and changes no interface a script uses.
- **`rebco_ai.conductors.parallel.parallel_law(J, Jc, g, n, Ec)`** returns the field, its slope and the share of
  the current in the superconductor, for a tape (A/m, S) and a strand (A, S m) alike. `PowerLawCu`, `Stabilised`
  and `quench.strands.current_sharing` are this function now. Sheet results are unchanged to the last bit. The
  strands' current-sharing field changes at the level of 1e-10 (it was found by 60 bisections) and at I = 0 its
  slope is 0, where it was the matrix's resistance per metre; no test of the package moved.
- Still two conventions on purpose: `Ec` is 1e-4 V/m in the tape laws and 1e-5 V/m in `current_sharing`, each
  belonging to its fits' definition of the critical current (D70, question 2).

## 0.122.12 (error-driven steps of the sheet models: a second rule as an option)

- **`run(lte=dict(rtol=..., estimate="extrapolation", scale="run"))`** on `Model2D.run`, `run_circuit` and
  `Model3D.run` steps with the volume conductor's rule. Defaults and results are unchanged. **If you quote a loss
  from an error-driven run with transport current, try it:** on a strip and on a stack of 12 tapes the loss was 10 to
  60 times closer to the converged value for the same number of steps (+0.25 % against +0.93 % at rtol 1e-3 on the
  strip). On a field ramp with a hold the two rules are level. With the default rule the loss of the stack did
  not converge as rtol was tightened (the default `atol` bounds the tolerance): check a loss against a second
  tolerance in either case.

## 0.122.11 (three constants that were held in several places are one number each)

- No change of behaviour or results. `em3d.field.FIELD_GPU_MIN` is `linalg.device.GPU_MIN_POINTS`; a script that
  sets one to move the size above which a GPU is used should set the device's (or pass `gpu_min=`), since the
  field's is read at import.

## 0.122.10 (Newton: one line search; the two cut rules as a switch; the conductor interface proposed)

- **`VolumeModel` without `compress=`: about twice as fast, same results.** Each step's matrix is factorised by
  Cholesky in place of LU: 176 s against 374 s for a ball of 9105 unknowns in a field ramp, 12.9 s against 23.2 s at
  3238, the dissipated energy equal to twelve digits.
- **No result changes.** The seven Newton loops share one backtracking line search
  (`rebco_ai.linalg.linesearch.backtrack`); the record of solves of 259 tests is unchanged.
- **New switch `cut_rule` on `Model2D` and `Model3D`** ("share", the 2D default, or "carried", the 3D default): how a
  Newton update is cut against Kc on a tape with copper in parallel. The two were written at different times for
  the same problem and cost the same on every quench test of the package. If a quench run of yours needs many
  Newton iterations per step, try the other one and report which was faster: that is the case that decides.
- **`docs/dev/CONDUCTOR_INTERFACE.md`** is a proposal, not code: one object per conductor type (tape, strand,
  Rutherford cable, tape cables) with the same five answers, so that a model does not ask which superconductor it
  holds. Nothing in the package has changed for it yet.

## 0.122.9 (stepping: one set of BDF coefficients, one step controller; three results move)

- **`Model2D.run` raises where Newton fails down to `dt_min`.** Until 0.122.8 it took the unconverged state into
  its records without a count or a warning; `run_circuit` and `Model3D.run` have always raised. The exception
  carries the last good state (`.state`: t, x). A run that now stops with "the step collapsed" was wrong before
  from that time on. `dt_min` is 1e-9 s by default, thirty halvings below a step of 1 s.
- **`StriatedSheet(scheme="bdf2")`: second order through a change of step** (the default there is `"euler"`,
  unchanged). `relax`, which doubles its step, was first order at every doubling: the loss of a plateau is now
  0.24 % from the converged value at the default of 8 steps per doubling where it was 0.76 %, and 5.7 % at 2 where it
  was 12.1 % (with the other sign). `relax` starts with an Euler step, because a plateau begins at a corner. A
  `run` on uniform steps is unchanged to rounding.
- **`StrandDynamics.run_adaptive`: about 20 % more steps at the same `rtol`, and 40 % less error.** The tolerance at
  the largest entry of a block was 2 rtol by an accident of how the norm was set up; it is rtol. To get the old
  steps back, double `rtol`.
- **`VolumeModel.run`: unchanged** (the same steps, rejections and errors on 15 runs). Its step rule is now an
  option of the package's one step controller (`linalg.stepctl.LTEController(estimate="extrapolation",
  scale="run")`), which also has a third-order estimate.
- `Model2D._bdf2` is gone (it was private): `rebco_ai.linalg.stepctl.bdf2_as_euler`. `rebco_ai.circuits.bdf` is
  unchanged.

## 0.122.8 (the dense 3D Krylov solve replaces an aged LU before the next system; one frequency-domain solve)

- **`Model3D` above 1500 unknowns without `compress=`: faster, same results.** An aged LU is now replaced before
  the next Newton system, which the new LU solves directly, in place of at once. A strip of 3337 unknowns through a
  field ramp and back: 60 s against 83 s, 83 factorisations against 138, the loss equal to 5e-16
  (`docs/dev/ALGORITHMS.md`, section 10). `stats["gmres"]` and `stats["factorisations"]` of such a run are lower
  than before; nothing to do.
- **`em3d.ac.frequency_response(pre="complex")`**: new argument. "complex" is what it did; "real" is the volume
  conductor's preconditioner, which needs about three times the iterations on a cable and less time per
  factorisation. `VolumeModel.harmonic_pre = "real"` likewise ("complex" there costs twice the time for no fewer
  iterations). Both call `linalg.harmonic.harmonic_solve`. Defaults and results are unchanged.
- **The third-order scheme stays** (`VolumeModel.run(scheme="bdf3")`, DECISIONS D69), for the volume conductor only.
- Measured and left as they are: the volume conductor's rule for its kept factorisation, and the dense 2D
  model's budget of 50 iterations (a ratio rule needs 77 % more inverses for the same iterations).

## 0.122.7 (the last four replacement rules for a kept factorisation in the common object)

- **Nothing to do, and no result changes.** The dense 2D solve, heat conduction, the compressed volume conductor
  and the lines kept their factorisations by four pieces of code of their own. They now use
  `linalg.precond.KeptPreconditioner`, each with its rule as it was (`docs/dev/ALGORITHMS.md`, section 10). The
  sequence of linear solves is the same on 399 tests.
- **Private names that went.** `Model2D._pc`, `_pc_fresh`, `_pc_extra`, `_pc_its0` are `Model2D._kept_dense`
  (`.P` is the inverse with its scaling, `.waste` the iterations it has cost); `HeatModel._fac` is
  `HeatModel._kept.P`; the compressed `VolumeModel._lu` is `VolumeModel._kept.P` (the dense one is unchanged).
  The settings (`krylov["budget"]`, `krylov["k_ok"]`, `VolumeModel.refactor`) and the statistics are unchanged.

## 0.122.6 (old import paths are kept until the end of January 2027; the 3D dense solve's kept LU in the common object)

- **Old import paths: a date, not a release** (DECISIONS D68). The warnings of 0.121.0 to 0.122.5 say that the old
  paths and names (`em2d.quench`, `em3d.cables`, `rebco_ai.roxie`, `rebco_ai.report`, `materials.sheet` and the
  others in the tables of 0.121.0 and 0.122.0) are "removed in 0.123.0" or "0.124.0". That is wrong since the
  owner's decision of 2026-12-26: they are kept until the end of January 2027, and the warning says so from this
  release. Nothing to do before then except, at leisure, to change the imports the warning names.
- **`materials.thermal.Layup` stays where it is** (D68).
- **`Model3D` on the dense path** (`linear="krylov"`, or above 1500 unknowns): the LU kept as GMRES's preconditioner
  goes through `linalg.precond.KeptPreconditioner`, as the compressed paths do since 0.122.3. No rule changed: replaced
  above `krylov["refresh"]` = 10 iterations, a new LU solves its own system directly. The record of solves of the 43
  tests around it is unchanged. For code that read `Model3D._lu`: it is `Model3D._kept_dense.P`.
- **Measured and written down, nothing changed:** replacing an aged preconditioner before the next system (as 2D does)
  against at once (as 3D and the striated sheet do) is equal or 5 to 9 % better on small cases; adopting it waits for
  a run of production size (`../dev/ALGORITHMS.md` section 10).

## 0.122.5 (compressed 2D and 3D: a GMRES that runs out of its basis goes on from its iterate)

**What changed.** In `Model2D(compress=...)` and `Model3D(compress=...)` a linear solve that did not converge with a
kept preconditioner was started again from zero with a new one, and one that did not converge with a NEW
preconditioner was given up at once: the inexact correction went to Newton with the warning "GMRES did not reach
...". Now GMRES goes on from its iterate, once, as `StriatedSheet` has done since 0.119.1.

- **Who is affected:** runs that had `stats["gmres_failures"]` above zero, or kept preconditioners that failed and
  were replaced. Every other run is unchanged, solve for solve.
- **Size** (a 3D ramp with the failures forced; `../dev/ALGORITHMS.md` section 10 has all rows): with a basis of 4
  vectors 545 GMRES iterations, 1 failure and 116 Newton iterations against 750, 53 and 131; with a weak
  preconditioner 1322 and 1 against 1740 and 46. Results agree with the dense run to 1.6e-10 either way.
- **`stats["gmres"]` includes the continuation's iterations**, and the warning now means that the continuation failed
  as well. A basis may be used twice per system: the bound on the iterations of one system is 2 m.
- **Not changed:** what happens after that failure (the inexact correction is returned and warned about), and that a
  2D preconditioner which has never converged is not factorised again.

## 0.122.4 (a preconditioner whose first solve fails no longer escapes the drift rule; 3D and striated sheet)

**What went wrong.** In `Model3D(compress=...)` and `StriatedSheet` on the compressed path, a NEW factorisation whose
first GMRES solve did not converge was given that solve's count, the whole basis, as its baseline. The rule that
retires a factorisation once a solve needs 1.6 times its baseline could then never fire for it; only another failed
solve replaced it. Known since the inventory of 0.122.2 and listed under 0.122.3.

- **Since 0.122.4** the baseline is the count of the first CONVERGED solve, as the compressed 2D model had it.
- **Who is affected:** only runs with `stats["gmres_failures"]` above zero. Where no solve fails the rule is the same,
  solve for solve: the 262 unit tests recorded for 0.122.3 have unchanged sequences of solves, and no result moves.
- **Size where it applies** (a 3D ramp with the Krylov basis cut to 6 vectors to force failures): 644 GMRES iterations
  and 7 failures against 686 and 10; the loss unchanged to 1.6e-10. Not measured on a production run with failures.
- **Workaround for older versions:** none needed where `gmres_failures` is zero; otherwise widen the near field of
  the preconditioner (`compress=dict(pc_factor=...)`), which is what the warning says.

## 0.122.3 (the kept preconditioner of the compressed 2D, 3D and striated solves is one object; no behaviour changes)

**What changed.** The rule that keeps a factorisation across Newton iterations and time steps and replaces it when
it has aged was written out three times with different details. It is `linalg.precond.KeptPreconditioner` now, and
each model sets the options that reproduce its own rule (REORGANISATION package 1; `../dev/ALGORITHMS.md` section
10 has the table; `../dev/PRECONDITIONER_RULES.md` every rule as it stood, with its reasons).

- **Nothing to do for a user, and no result changes.** For 262 unit tests the sequence of all GMRES solves with their
  iteration counts and the number of factorisations were recorded before and after: identical.
- **The settings are where they were**: `Model2D.krylov_compressed` and `Model3D.krylov_compressed` (`refresh`,
  `drift`, `dt_change`, `patience`, `always`) are read at every solve, as before.
- **For code that read the models' private state:** `Model3D._slu`, `_lu_waste`, `_lu_cost`, `_it_cost`,
  `Model2D._lusp`, `_lu_tired`, `_lu_base` and `StriatedSheet._lu` are gone. The factorisation is `model._kept.P`
  (in 2D a dict with `solve`, `dr`, `dc`, `n`), its baseline `model._kept.base`, and `model._kept.built`,
  `.continued` and `.failed` count. `Model2D._hlu_eager` still answers.
- **Not changed yet, and known:** the three rules still differ, as the table shows. In `Model3D` and `StriatedSheet` a
  NEW factorisation whose first solve fails gets a baseline of the full basis, so the drift rule cannot retire it;
  only another failure does. Recognise it by `stats["gmres_failures"]` above zero followed by high iteration counts
  that do not lead to a new factorisation. Workaround: none needed where `gmres_failures` is zero, which every test
  of the package asserts for its runs. The options are measured against each other next.

## 0.122.2 (SuperLU is called in one module; no result changes)

**What changed.** Every sparse factorisation of the package goes through `linalg.factor` (REORGANISATION package 1;
`../dev/ALGORITHMS.md` section 10): `splu`, `splu_symmetric`, `factor_solve`, `PermutedLU`. Four of them had been
set up by hand in the module that needed them, one class existed twice. The calls to SuperLU have the same
arguments as before: iteration counts and results are those of 0.122.1 to the last digit printed, on the cases of
that release's table.

- **Nothing to do for a user.** No option, default or result changed.
- **For code that reached into the modules:** `em3d.model._ScaledLU` and `em3d.volume._ScaledLU` are
  `linalg.factor.ScaledLU`; `thermal.lines._factor_solve` is `linalg.factor.factor_solve`; the modules no longer
  have a name `spla` where they do not use scipy's sparse solvers for anything else (`em3d.iron`, `em3d.ac`).

## 0.122.1 (one GMRES: the package's own in the frequency domain, the 3D iron and the strands' yoke coupling)

**What changed.** The first change of the reorganisation that touches solvers (REORGANISATION package 1; DECISIONS
D59, D67). Seven solves used scipy's restarted GMRES beside the package's `linalg.gmres.fgmres`; all use `fgmres`
now, which takes complex vectors and a start value for it. Where and what was measured: `../dev/ALGORITHMS.md`
section 10.

- **Results move at the level of the solver's tolerance, not beyond.** On the cases measured the losses, powers and
  fields agree with 0.122.0 to 10 to 13 digits. No reference value and no tolerance of a test was changed.
- **Iteration counts: the same or lower.** `VolumeModel.frequency` (compressed) 13, 24, 75, 97 iterations at 50 Hz to
  100 kHz on a plate with a hole became 12, 21, 63, 83; `Iron3D` with a dense boundary 1015 became 811 on a box of
  15 nodes a side; the compressed iron, the sheets' frequency response and the strands' yoke are unchanged.
- **`frequency_response` and `VolumeModel.frequency` warn on GMRES's own flag now.** That flag is the true residual
  against the tolerance asked. Before, the iteration stopped on the preconditioned residual and the warning came
  only where the true one was more than 100 times the tolerance: a solve between 1 and 100 times the tolerance was
  silent and now warns. Recognise it by "GMRES stopped after ... iterations"; the result is as good as before.
- **The frequency solves hold a longer basis**: up to 400 complex vectors within 400 MB (`linalg.gmres.basis_size`),
  where scipy restarted at 100. On a model of a million unknowns that is 400 MB more than before at most.
- **New in `Iron3D.stats`:** `gmres_dense` (iterations of the dense boundary's Schur solve, not counted before) and
  `gmres_setup`. `gmres_near` (a miss at 1e-11 that is within 1e-9 and is taken) was 2 of 17 solves on the box and
  is 0 now, because the iteration stops on the true residual; the rule itself is kept.
- **For code that replaced `scipy.sparse.linalg.gmres` inside these modules** (a test that forces a miss): the name to
  replace is `fgmres_continued` in `em3d.iron`, which returns (solution, iterations, converged, relative residual,
  passes).

## 0.122.0 (the `roxie` folder is dissolved; sheet laws, filament magnetisation and the run report moved; old names warn until the end of January 2027)

**What this release is.** The second set of moves of the reorganisation (DECISIONS D60 step 2, D66, D67). No line of
a solver is changed and no result moves. D66: the name ROXIE stays on the reader of ROXIE's file formats and in
post-processing; what computes has neutral names in the folders of its physics.

| Old | New |
|---|---|
| `rebco_ai.roxie.read_coil`, `read_cadata` | `rebco_ai.io.roxie.read_coil`, `read_cadata` |
| `rebco_ai.roxie.read_iron`, `read_bhdata`, `IronGeometry`; `rebco_ai.roxie.iron` | `rebco_ai.io.roxie` (the same names); `rebco_ai.io.roxie_iron` |
| `rebco_ai.roxie.RoxieCoil`, `RoxieMagnet` | `rebco_ai.coils.Coil`, `rebco_ai.coils.Magnet` (module `coils.coil`) |
| `rebco_ai.roxie.read.Conductor`, `rebco_ai.roxie.copper_wire` | `rebco_ai.conductors.rutherford.Conductor`, `copper_wire` |
| `rebco_ai.roxie.RoxieNotSupported` | `rebco_ai.io.roxie.RoxieNotSupported`, which is `rebco_ai.coils.NotSupported` |
| `rebco_ai.roxie.write_viewer`, `write_transient_viewer`, `write_quench_3d_viewer`; `rebco_ai.roxie.view` | `rebco_ai.post.roxie_view` (the same names) |
| `rebco_ai.report` | `rebco_ai.post.report` |
| `rebco_ai.materials.sheet` | `rebco_ai.conductors.sheet` |
| `rebco_ai.materials.persistent` | `rebco_ai.conductors.strand` |

- **Every old module and name still answers, with a `MovedWarning`** naming the new one, until the end of January 2027 (the entry said "until 0.124.0" until 2026-12-26; DECISIONS D68). A class is
  one class under both names: `roxie.RoxieCoil is coils.Coil`, and an `except RoxieNotSupported` written for 0.120.0
  still catches what the coil and the reader raise.
- **Two classes have a new name**, `Coil` and `Magnet`. Their fields, methods and results are unchanged; a coil is
  filled by `io.roxie.read_coil` as before. What a coil computes (`dynamics`, `margins`, `with_iron`, `harmonics`,
  `quench_inputs`) raises `coils.NotSupported` where it raised `RoxieNotSupported`; that is the same class.
- **The extra is still called `roxie`** (`pip install rebco_ai[roxie]`): it is CERN's `roxie-api`, which only the
  reader of `.data` and `.cadata` needs.
- **A run report records the package's git state as before.** `post/report.py` lies one folder deeper than
  `report.py` did, and the three places where it finds the package's folder, the checkout's `pyproject.toml` and a
  cluster job's `_packed.json` were moved with it. Recognise a miss by a report whose identity section has no commit.
- **`materials.thermal.Layup` stays where it is.** The plan had it move to `conductors/`. A layup is built from the
  laws of `materials.thermal` in one expression in every script that has one (`thermal.Layup([(t, thermal.Copper(..)),
  ..])`), and it is to be joined with the cable average (`quench.strands.CableLaw`) when conductors get their own
  objects: it moves once, then, and not twice.
- **Still where they were:** the functions that describe a Rutherford cable's network in `em2d.strands`
  (`band_conductance`, `reduced_conductance`, `cable_projection`), `CableLaw`, `current_sharing` and `miits` in
  `quench.strands`, and `coils.CableEnvelope`. They move with the conductor interface (REORGANISATION section 5).

## 0.121.0 (modules moved: `quench`, `circuits`, `conductors`, `coils.windings`; old paths warn until the end of January 2027)

**What this release is.** The first file moves of the reorganisation into one code (DECISIONS D60 step 2, D66, D67;
the plan is `../dev/REORGANISATION.md`). No line of a solver is changed and no result moves: the unit and the
reference tests pass with their values and tolerances as they were.

| Old path | New path |
|---|---|
| `rebco_ai.em2d.quench` | `rebco_ai.quench.sheets2d` |
| `rebco_ai.em3d.quench` | `rebco_ai.quench.sheets3d` |
| `rebco_ai.em2d.strand_quench` | `rebco_ai.quench.strands` |
| `rebco_ai.em2d.strand_quench_z` | `rebco_ai.quench.along` |
| `rebco_ai.em2d.strand_quench_r` | `rebco_ai.quench.fronts` |
| `rebco_ai.em2d.circuit` | `rebco_ai.circuits` |
| `rebco_ai.em3d.cables` | `rebco_ai.conductors.tape_cables` |
| `rebco_ai.em3d.windings` | `rebco_ai.coils.windings` |

- **The old paths still import, with a `MovedWarning`** (a `FutureWarning`, shown without any setting) that names the
  new path, until the end of January 2027 (the entry said "until 0.123.0" until 2026-12-26; DECISIONS D68). The module handed out is the new one itself, so a class is the same class under both
  names and `isinstance` holds across them. The warning comes once per process and old path. Workaround for a script
  that must run on 0.120.0 and 0.121.0: keep the old import; it works on both.
- **`rebco_ai.circuits` is a package of three modules** (`network`, `protection`, `ladder`). Every name is imported
  from `rebco_ai.circuits` as before, with no warning. A script that imported the FILE by its path
  (`rebco_ai/circuits.py`) finds a folder.
- **Entries below this one use the paths of their time.** The table above translates them.
- **Not moved in this release:** the sheet laws and the filaments' magnetisation (`materials.sheet`,
  `materials.persistent`), the strand and cable descriptions in `roxie.read`, and the `roxie` folder itself, which
  D66 dissolves. 0.122.0 moves them.

## 0.120.0 (the low-temperature branch is merged: strands, ROXIE input, quench in the cross-section and along the magnet)

**What this release is.** Step 0 of the reorganisation into one code (DECISIONS D60): the low-temperature branch
merged into master as it was, with NO file moved or renamed. New: `em2d.strands`, `em2d.strand_quench`,
`em2d.strand_quench_r`, `em2d.strand_quench_z`, `em2d.outline`, `circuits`, `coils`, `roxie`, `thermal.lines`,
`materials.lts`, `materials.cryo`, `materials.persistent`; the decisions D61 to D64; the entries below this one,
which have no version number because they were written on the branch (all of them are in 0.120.0).

**What the merge changes for a run that worked in 0.119.2.** `em2d.circuit` now re-exports `circuits` (the same
classes under both names); `em2d.iron`, `em2d.quench`, `thermal.fem`, `materials.copper` and `materials.thermal`
gained options. The reference tests of 0.119.2 pass unchanged (see `docs/dev/PERFORMANCE.md`, 0.120.0, for the
timing). The extras `roxie` (roxie-api) and `mesh` (gmsh, held below version 5: gmsh 5 changed its licence to
AGPL-3.0-or-later and nothing here has been run with it; the owner's decision) are new.

**Carried by the merge and NOT verified:**

- No quench model has been compared with a measurement.
- `QuenchFronts`: the front speed needs a calibration per conductor (entry below).
- `QuenchAlong`: `E_heaters` is per metre of magnet while `H` is in joules (entry below).
- The reference tests do not cover the new modules; their tests are unit tests.

**Not a property of the solver, but of the folders:** the layout still has a `roxie` subpackage and separate
low-temperature modules. D60 steps 2 to 6 (moves, duplicates, a common conductor interface, documentation, the
name) are not started. `docs/dev/ALGORITHMS.md` lists what exists twice.

**Removed:** a 144-byte array `J_parts.npy` at the top of the repository, debug output committed by mistake in
0.119.1.

## Quench along the magnet (`em2d.strand_quench_z.QuenchAlong`, `thermal.lines`)

- **The field does not vary along the magnet.** The coil heads are straight cable in the cross-section's field
  with the cross-section's neighbours; a lower field there would slow the quench round the head.
- **Magnetisation and coupling currents see each cable's mean temperature along z**, not the local one.
- **No helium, no heat along the insulation or along the heater strips.** A strip's plated pattern is a heater that
  heats in sections (`pattern`); without it a heater is uniform along z.
- **The strand model must hold every turn** (no symmetry images): a quench that starts in one place has none.
- **A source that jumps at a z that is not a breakpoint is integrated badly** (20 % of its power on the first
  step of a test): Gauss points do not see a jump inside an element, and dyadic cuts only approach it. Put the
  jump on a breakpoint of the starting mesh.
- **First-order elements with a consistent capacity can undershoot** ahead of a steep rise: about 1 % of the
  rise in the tests, where the mesh adapts, but far more on a fixed coarse mesh: beside a heated section at 1.9 K the
  0.1 m segments of `QuenchFronts` fell to -5.7 K. **Changed 2026-12-24**: `Lines(nodal=True)` takes the integrals at the
  nodes and does not undershoot; `QuenchFronts` uses it, with elements no longer than a quarter of a heated section
  by default. If you pass `segments` with a patterned heater, keep to that: with elements as long as the section it
  turns normal 3 to 4 ms late. Results of `QuenchFronts` with patterned heaters from before have an ignition that
  depends on the mesh (up to 3 ms, 15 % in normal length). Below `T_floor`
  the enthalpy goes on along its tangent and the other laws are constant (since 2026-12-23; before, the enthalpy was
  constant too while Newton's matrix kept the capacity, and the time step collapsed to a microsecond).
- **The scheme does not find the mesh with fewest unknowns for a smooth field**: siblings are merged only into
  a parent of their own degree, so early cuts stay (25 unknowns where 13 would do, on the cosine of the tests).
- **Heat is conserved to the quadrature of the enthalpy**, not to round-off: 1e-11 measured with c_v = T^3.

## Strand model with a network (`em2d.strands.StrandDynamics`, `circuits.Network`)

- **FIXED 2026-12-22 (after `23d599d`): two windings in series through a node that nothing else is connected to.**
  The field step's Newton iteration could fail ("Newton did not converge in 30 iterations"). Cause: round-off. The
  network was reduced to its equivalent at the windings' terminals, u = U0 - Z I; the joint is held only by `gmin`
  = 1e-12 S, so Z had entries of 1e12 ohm and Z I carried up to 1 V of round-off at 8 kA, against rows to be met to
  4e-6 V. A step passed when the rounding happened to cancel. The nodes' potentials are now unknowns solved with the
  currents (`Network.solve_with`), as the sheet models always did (`NetworkRows`). `LumpedWindings` had the same
  error silently: 2e-5 of the current and 1 V at the joint on a test discharge. Through an open switch (1e9 ohm: a
  CLIQ tap before the unit fires) the same error is 1000 times smaller: some steps took twice the iterations. The
  "Newton did not converge" seen before firing in one CLIQ run of a large magnet fits it, but that run was not repeated.

## 0.119.2 (`Model2D`: a quenched stabilised sheet advanced by 2 Kc per Newton iteration)

**Reported by a session that uses the package** (2026-12-23, on 0.98.0 and 0.99.0; unchanged up to 0.119.1). A
Newton update of `Model2D` is cut so that no power-law element changes by more than 2 Kc. The cut counted the whole
sheet current of every law that has an `n`, so also of `PowerLawCu` and `Stabilised`. A quenched tape carries its
current in the copper, thousands of Kc and rightly so: the iteration then advanced by 2 Kc at a time, steps failed
and were halved.

The reported case: one stabilised turn (constant Kc, 90 K, 120 um of copper) at 55 kA/m beside a second turn, a
resistor switched in at 1 ms, steps of 0.5 ms up to 6 ms. Newton iterations / steps taken, and the current at 6 ms:

| Kc (A/m) | 0.119.1 | 0.119.2 | I at 6 ms, 0.119.1 | 0.119.2 |
|---|---|---|---|---|
| 30000 | 34 / 12 | 34 / 12 | 324.373 A | 324.373 A |
| 3000 | 34 / 12 | 32 / 12 | 48.2114 | 48.2114 |
| 300 | 69 / 12 | 32 / 12 | 13.1628 | 13.1628 |
| 30 | 424 / 18 | 32 / 12 | 8.893 | 9.610 |
| 3 | 1739 / 37 | 32 / 12 | 10.028 | 9.254 |
| 0.3 | 5642 / 103 | 25 / 12 | 10.769 | 9.2186 |
| copper alone (`OhmicT.copper`) | 30 / 12 | 30 / 12 | 9.2157 | 9.2157 |

**The results differed too, not only the cost**: from Kc = 30 A/m down the old runs end 7 to 17 % away from the new
ones, and do not go to the copper's value as Kc falls. The halved steps are a different step sequence of implicit
Euler, but whether that is all of the difference was not looked into. **A 2D quench run made before 0.119.2 in which
a stabilised sheet's Kc fell below about 1 % of its current, and which took more steps there than it was given
(halved steps) or hundreds of Newton iterations per step (`stats["newton"]`), should be repeated.**

**Changed** (`Model2D._cap_ratio`, used by the step with and without a network): the cut measures the
SUPERCONDUCTOR's share of the update. With g the conductance in parallel and dE/dK the law's slope at the state the
update starts from, the share g dE/dK of an update goes into the copper and 1 - g dE/dK into the superconductor;
only the second is held to 2 Kc. On a law without a parallel conductance the share is 1 and nothing has changed,
to the last digit.

**Checked beyond the report**: a tape of 20 elements (`Stabilised` and `PowerLawCu`, Kc = 30 kA/m) driven in jumps
from 100 A to 300 A, to 720 A (twice its critical current) and back to 150 A: 69 against 71 and 75 against 75
Newton iterations, the same 16 steps, the states equal to 13 digits. Below Kc the share is 1, so a partly
penetrated tape is treated as before.

**Not checked**: Kc(B) together with a quench (the lagged and the Newton treatment of Kc); the 3D solver, which has
its own rule (ROADMAP N9) and was not touched. ROADMAP N9's open point, that the networks' step has the cut and no
primal-dual path, stands: this takes away one reason for it, not the one recorded there.

**Machine**: the full unit suite and the clean-clone test were NOT run when this was written (the Mac was on
battery); the 2D test files that use these laws were.

## 0.119.1 (`StriatedSheet(rows=)` on a cable of many layers: GMRES failed and factorised on every system at the start of a plateau)

**Reported by the cable project** (its request 14, 2026-12-19): a cable of 21 layers with `rows=`, 17 027 unknowns,
0.118.0. Where the step fell from 11 s to 1 s at the start of a plateau, ten steps took 9934 s (single cells: 590 s),
with 72 GMRES failures and 104 factorisations; one first step took 30 Newton iterations and 12 400 GMRES. The ramps
cost what single cells cost.

**Reproduced** on the same cable at half the resolution along the tapes (21 120 triangles, 8579 unknowns, a ramp of
four steps to full field and current, then a plateau, `pc_factor=0.5`, BDF2). GMRES per step on a plateau of steps
of 1 s, old: 88, 152, 279, 491, 644, 1130, 1373, 1591, 2000, 2000, with 5 failures a step at the end and 4 to 5
factorisations a step. Single cells on the same run: 79, 96, 99.

**What was wrong: three things in the sheet's Krylov step, none of which shows while the preconditioner is good.**
- *With `rows=` the preconditioner's matrix was not positive definite where the rows are inductive* (a plateau, and
  there the BDF2 steps above all). It is the near inductance minus the rows' 2D potential, plus the rows' tangent.
  Not definite, it went to SuperLU and was a poor preconditioner: on a plateau whose step doubles every second
  step, 290 to 500 GMRES on each second step where the definite matrix of the step before needed 115 to 160. Now the
  Cholesky factorisation is tried with less and less of the potential taken out (a fifth less each time, from the
  share that held last time plus a fifth) and the first that goes through is kept: a share of 0.8 was enough on
  every such step, 178 to 191 GMRES. `stats["pc_potential_share"]` is the last share (1 where nothing had to give).
  It needs CHOLMOD (`pip install "rebco_ai[cholmod]"`) wherever the matrix is factorised sparse; without it nothing
  can tell, and the matrix goes to SuperLU as before.
- *A factorisation was replaced as soon as GMRES needed more than 60 iterations with it.* On this plateau a new one
  needs more than 60, and each new one was worse than the one before (the point above). So every Newton system paid
  a factorisation and got a poorer preconditioner. Now a factorisation is replaced when GMRES needs more than 60
  iterations AND 1.6 times what it needed when it was new (the rule of the compressed 2D and 3D models).
- *When GMRES ran out of its `krylov["m"]` = 200 iterations it factorised and started again from zero.* The 200
  iterations were thrown away, also where the factorisation was new and nothing could change. Now it goes on once
  for the residual that is left, with a new factorisation only if the old one was not of this state
  (`stats["gmres_restarts"]` counts these; `stats["gmres_failures"]` what is still not solved after it).

Also, with `rows=` the matrix is made symmetric before it is factorised (the rows' tangent and the potential were
symmetric to a few 1e-4 only), so that it can go to CHOLMOD at all: the same GMRES counts as SuperLU gave.

**Measured, new against old** (the coarse cable above, M5 Pro, 8 threads; the loss equal to the ten digits printed in
every pair):

| ten plateau steps | GMRES | factorisations | failures |
|---|---|---|---|
| steps of 1 s | 1971 against 9748 | 2 against 36 | 0 against 18 |
| 1, 1, 2, 2, 4, 4, 8, 8, 16, 16 s | 1540 against 2217 | 10 against 25 | 0 against 0 |

The plateau of steps of 1 s took 127 s against 804 s. On the doubling plateau a BDF2 step took 21 to 23 s against 33
to 48 s; the whole of it was not timed on a quiet machine. On the ramp nothing changes (the same counts).

**What is NOT repaired (the cause was found in 0.122.46, see there): with `rows=` GMRES needs about twice the iterations of single cells on a plateau** (45 per
Newton system against 25 on the coarse cable), and WHY the matrix loses definiteness is not known. What was measured,
on two to six layers of the same cable:
- near inductance minus the rows' 2D potential is negative by itself (-5e-7 against +9e-10 on two layers), and the
  rows' tangent, which holds the rows' own inductance, makes the sum positive. But a single tape stays definite
  even with NO near inductance, so the margin is lost between tapes, not inside one;
- the whole inductance in place of the near one, or `pc_factor=2`, gives the same counts where the matrix is definite;
- the 2D potential left in altogether, or taken out only on the near pattern, is worse where the matrix is definite;
- the scale of the field rows is not it: factors from 0.01 to 1000 move the count by a tenth;
- on the dense Jacobian of a plateau step of three layers, what brings 83 to 101 iterations down to 21 is the term by
  which the rows' MOMENTS answer to the macro currents (through the whole inductance; 3e-4 of the block in norm),
  with the coupling to the cells' field as a triangular block. Neither alone helps, and with the near inductance in
  place of the whole one it is 76. No sparse form of it has been found. That would be a new preconditioner
  (DECISIONS D59), not a setting; it is open.

**For you, with `rows=` on many layers:** install CHOLMOD on the machine that runs the job, and read
`stats["gmres"] / stats["newton"]`, `stats["factorisations"]`, `stats["gmres_restarts"]`, `stats["factor_kind"]`
(`CholmodFactor`) and `stats["pc_potential_share"]` in the report. The full cable at 42 240 triangles has not been
run with this version.

## 0.119.0 (a positive strand current runs towards +z: the sign of every 3D transport current is turned round)

**Decided by the owner** (2026-12-19, D58). Up to 0.118.0 a positive transport current of an endless strand, or of a
strip with open ends, ran AGAINST the strand's direction: towards -y on `rect_mesh(periodic=True)` and
`rect_mesh(open_ends=True)`, towards -z on the helical, stacked, Roebel and transposed cables of `em3d.cables`
(measured on each). It now runs ALONG it: towards +y, towards +z, along `info["direction"]`.

**What changes for you: `currents=I` in 0.119.0 is `currents=-I` in 0.118.0.** That is all of it.
- The current density, the stream function `T` in the records and the field of the transport current change sign.
- `I` in the records, `terminal_currents`, `strand_currents` and `V` keep their meaning: what was asked for, each
  strand's share of it with the same sign, and the voltage whose product with `I` is the power fed in.
- **A loss does not change** where nothing else gives the strand a sense: a current alone, or with a field across the
  cable. Checked: every unit test that pins a loss with transport current passes unchanged, and so do the five
  reference tests of the striated sheet, two of them helical layers with current in a field across.
- **A result does change** where something else has a sense along the strand, because the current is now the other way
  against it: a field ALONG a helical cable (it adds to one layer's own axial field and subtracts from the next), a
  field gradient, a neighbouring conductor or source coil with its own current, an electrode-fed part of the same
  model, a network that puts a strand in series with something else. Those runs are not wrong in 0.118.0, they are of
  the opposite current; rerun them, or turn the sign of what you compared with.
- Electrodes are as they were (current in at the driven electrode, out at the ground). A strip fed through a terminal
  and the same strip fed from an electrode at y = 0 to one at y = L now carry the same current density, sign included
  (a unit test; they were opposite).

**Where the sign lives.** In the mesh, one place: a strand's current I is the stream function T = -I on its second
edge (it was +I). With K = grad T x n a positive current runs along n x a, a pointing across the strand from its rim
to its terminal. For a mesh of your own (`SurfaceMesh(merge=)`): the rim is the boundary loop of largest extent, the
first of equals, and `model.K(x)` shows the direction.

**Against the research code** (`surfT`, `corcN`): its positive current is ours negative. The comparison tests feed
ours the reversed current and still agree to 1e-7.

**A state `x` kept from 0.118.0** with a transport current holds the current in the old sense: do not continue a run
from it with 0.119.0; start again.

## 0.118.0 (layers of opposite hand carried the transport current in opposite directions: joined, the cable had NO net current)

**Found by the cable project** (2026-12-19). `cables.helical_tapes(helicity=-1)`, and with it every second layer of
`helical_layers(alternate=True)`, was the right-handed tape mirrored with its triangles' corners swapped. That kept the
normals outwards and the rim on the same edge, and so reversed the direction a strand current of one sign runs along the
cable. With `parallel="all"` the joined terminal holds the SIGNED sum:

| 1000 A asked for, layers of six tapes 50 um apart, no field | axial current per layer, up to 0.117.2 | 0.118.0 | field at 20 mm (a wire: 10.00 mT) |
|---|---|---|---|
| two layers, same hand | -447 / -553 A | the same | 10.00 mT |
| two layers, alternating | -500 / +500 A | -498 / -502 A | 0.00, now 10.00 mT |
| three layers, alternating | -435 / +500 / -65 A | -3 / -498 / -499 A | 0.00, now 10.00 mT |
| two layers, alternating, not joined, 1000 A a tape | -6000 / +6000 A | -6000 / -6000 A | 0.00, now 119.9 mT |

**Who is affected: every run with transport current in layers of alternating hand, from the first version with
`helical_layers` to 0.117.2**, resolved or as a striated sheet, joined or not. The two share the generator, so their
agreement did not show it. The research code's `corcN.corc_layer_mesh` builds the same mesh (our port reproduced its
joined two-layer case to 1e-7, fault included: that test now builds the old mesh itself and says so). Field-only runs
with JOINED layers are affected too, to a smaller degree: the constraint on the layers' currents was the wrong sum.
One hand, or layers that are not joined and carry no current: not affected.

**The fix.** A left-handed tape's nodes are numbered from the other edge of the tape: the mirror image then has its
normals outwards without the swap, and the rim moves to the other edge, so that a current of one sign runs the same
way in both hands. Nothing else changes; `info["across"]`, `station` and `direction` are as before. A unit test asks
the layers' axial currents, their sum and the field outside for the five cases of the table.

**How much it changes a loss: little where the field makes the loss, unknown where the current does.**
- Two layers of three tapes, field to 5 mu0 Kc with 0.6 Ic (the reference test), resolved: 1.4513e-5 and 3.7922e-5 J
  before, 1.4523e-5 and 3.7923e-5 after (+0.07 %, +0.003 %). The sheet moves alike; its tests' numbers are updated.
- Two layers of two tapes, 1.2 Ic with a field (a unit test's first five steps): 4.2112e-6 to 4.2169e-6 J, +0.13 %.
- Three layers of six, field to 1.07 mu0 Kc with 0.16 Ic, constant Kc, over a down and an up ramp: resolved (four
  elements per filament) 1.93655e-2 to 1.93732e-2 J, +0.04 %; rows 1.86261e-2 to 1.86659e-2, +0.21 %.
- NOT measured: a cable at a low applied field and a high current, where the layers' self field is the largest field
  there is, and anything that adds the cable's own field to another one (a field with a gradient, a neighbouring turn).
  There the old results had the layers' fields cancelling. Rerun them.

**It is not the three-layer gap of 0.117.2.** With the current the right way the sheet with rows is 3.65 % low against the
resolved model on three layers (constant Kc; 3.8 % before). That stays open.

**The sign, unchanged in this version and written down:** a POSITIVE strand current runs towards -z, AGAINST
`info["direction"]` (one hand always did). It matters when the cable's field is added to another. Turned round in
0.119.0, by the owner's decision (D58).

## 0.117.2 (no threaded BLAS inside the striated sheet's parallel loops; what close neighbours do to the sheet; `rim_columns`)

**A crash on a cluster, not reproduced here, its likely cause removed.** Two jobs of the cable project with `rows=`
and 32 elements per filament ended with a segmentation fault in their first step with 8 BLAS threads, on two
different nodes; the same job with one BLAS thread ran all its 1011 steps, and with 16 elements per filament 8 BLAS
threads were no trouble. The cells and the rows solved small dense systems with `np.linalg` inside numba's parallel
loop, where LAPACK is the platform's threaded library (OpenBLAS on Linux). In Linux containers (ARM, and x86
emulated), with the same versions and 8 BLAS threads, neither the rows alone nor a three-layer sheet crashed, so the
faulty call was NOT caught. Since 0.117.2 those loops call no BLAS or LAPACK (`striated._gauss`, compiled), and a unit
test keeps it so for every module with a `prange`. Results are the same to rounding (1e-14). Until a 32-element
job has run on the cluster with 8 BLAS threads, count this as a likely fix. With 0.117.0 and 0.117.1 set
`OPENBLAS_NUM_THREADS=1` (and `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) before numpy is loaded, and
`NUMBA_NUM_THREADS` to the cores.

**A layer close by is not held at the scale of a filament.** The cells, single or in rows, take the field of
everything that is not their own cross-section as ONE number per filament. A layer at a distance d shows the
filaments of the next one with about exp(-2 pi d / a) of their amplitude (a the filaments' period): 0.46 at
50 um and 0.4 mm. What that does (constant Kc, field to mu0 Kc and transport to 0.16 Ic, up / down to a tenth / up):

| two layers | `rows=` against the resolved model | single cells |
|---|---|---|
| straight ENDLESS tapes joined in parallel, filaments aligned, 2 mm apart | -0.3 / -0.8 / -0.8 % | not run |
| the same, 0.2 mm (half a period) | -0.6 / +2.3 / +2.4 % | -0.6 / +8.3 / +14 % |
| the same, 0.1 mm | -0.7 / +17 % / no convergence | -0.8 / +12 / +19 % |
| 0.1 mm, shifted by half a period | -0.1 / +44 / +60 % | -0.2 / +7 / +12 % |
| the same two, 0.05 mm | no convergence | -0.8 / +16 / +24 and +0.2 / +10 / +15 % |
| helical layers of OPPOSITE hand, 1 mm | -0.4 / +0.3 / +0.2 % | not run |
| helical layers of opposite hand, 0.05 mm | +0.1 / +2.0 / +1.8 % | -0.5 / -0.4 / -0.6 % |

More macro columns per filament (3, 4) do not help; with 3 columns at 0.1 mm a run returned a loss of 1e15 times the
reference WITHOUT an error. **Do not use the striated sheet, in either form, for long straight tapes
with parallel filaments closer than half a period; resolve the filaments there.** On a helix, where the filaments are
uncoupled, two layers of the same hand 0.1 mm apart are 2.4 % high (below). Layers of alternating hand cross, and much of the neighbour's pattern
averages out along a filament: two such layers are within 2 %.

**There the resolved reference needs short elements along the helix.** For the last line, over the down and up
ramps (the first ramp moves by 1 % at most), with 24, 48 and 96 stations per 20 mm pitch:
resolved 3.986, 4.046, 4.169e-6 J (still rising: at 0.2 mm the mesh begins to see the neighbour's filaments, 0.4 mm
apart), rows 4.062, 4.066, 4.089e-6 J. Rows against resolved: +1.9, +0.5, -1.9 %. With the layers 1 mm
apart the resolved model moves by 0.8 % from 24 to 48. With Kc(B, angle) of a 20 K fit and 0.87 T instead
of a constant Kc: rows +1.0 %, single cells -1.4 % at 24 stations.

**A full cable layer, and three of them: the sheet is LOW. One reason is found and cured by the mesh, one is not found.** The cable
project's question (their turn 3, 0.87 T and 0.16 Ic at 20 K, full cycle: single cells -7.4 %, rows -3.8 %). Repeated
here as three ramps (up / down to a tenth / up) of 40 implicit Euler steps in both models, 32 stations per pitch,
eight elements per filament in the resolved one, so that neither time steps nor plateaus enter:

| radius 2.8 mm, pitch 20.7 mm | one column per filament | with `rim_columns` |
|---|---|---|
| ONE layer of six tapes 0.23 mm apart, constant Kc, no current | -1.2 / -3.4 / -3.3 % | -0.3 / -1.2 / -1.2 % |
| the same, Kc(B, angle), 0.16 Ic | -2.5 / -3.6 / -3.8 % | -1.7 / -1.2 / -1.4 % |
| one layer of THREE tapes, Kc(B, angle), 0.16 Ic | -1.2 / -1.0 / -1.0 % | not run |
| three layers of six, 50 um apart, alternating hand, Kc(B, angle), 0.16 Ic | -1.8 / -5.1 / -5.9 % | -2.0 / -5.1 / -5.8 % |
| the same, single cells | -3.4 / -8.9 / -9.6 % | |

1. **The rim.** On a helix the filaments are uncoupled and a tape shows its neighbours its cells' moments, which the
   macro mesh carries on its nodes, zero at the tape's rim: with one column per filament the outermost filament's
   moment is too small. `striated.rim_columns(wf, wg, nfil)` gives the columns that cure it, two more per tape: pass
   them as `columns=` to `helical_layers`. On one layer 2, 3 and 5 equal columns per filament do it slower (-2.3, -1.8,
   -1.4 % over the cycle).
2. **Three layers, NOT explained.** One and two layers agree with the resolved model once the rims are right; with the third
   layer the sheet is 5 to 6 % low on the later ramps, and neither rim columns nor twice the stations (+0.5 %) change
   that. Over the down and up ramps together, rows with `rim_columns`, 0.16 Ic:

   | layers of six tapes | rows against resolved |
   |---|---|
   | one, Kc(B, angle) | -1.3 % |
   | two, 50 um, opposite hand, constant Kc | +0.1 % |
   | two, 50 um, opposite hand, Kc(B, angle), four elements per filament in the reference | +1.6 % |
   | two, 0.1 mm, SAME hand (as the first and third of a cable), constant Kc, four elements | +2.4 % |
   | two, 0.4 mm, same hand, constant Kc, four elements | -0.6 % |
   | three, 50 um, alternating hand, Kc(B, angle) | -5.5 % |

   So it is not the neighbouring layer, not the next but one, not the Kc law in two layers, not the time steps. Left to
   look at: currents between three layers joined at the cable's ends, and the mesh of the resolved reference with three
   layers. (All runs of this entry with layers of alternating hand had the fault of 0.118.0; rerun without it, three
   layers with constant Kc are 3.65 % low instead of 3.8 %.) Until this is settled do not quote
   the striated sheet's loss at a field near mu0 Kc for three layers or more. At high field, where the filaments are
   saturated, the cable project finds +0.8 % (13 T, three layers, single cells).

## 0.117.1 (`rows=` with the model's Kc(B, angle) law)

**Asked by the cable project** the day 0.117.0 came out: at a low applied field the self field of the transport
current makes Kc, so a Kc fixed through a cycle is a larger error than the one `rows=` removes. 0.117.0
refused `Kc=None` with rows; `StriatedSheet(model, TapeCell(wf, g, nf), s_dir, rows=...)` now takes the model's
law as the single cells do (one power law with a constant n, Kc held through a step, `kc_passes`).

**What Kc sees.** At every element of every filament: the applied field, the row's own exact 2D field of its
station's cross-section, and the macro field at the triangle's centroid WITHOUT the 2D field of that station's
strips (which the row has).

**Measured** (endless tape of five filaments, a Kim law with a field scale of a fifth of mu0 Kc0, so that Kc
varies by 1.4 to 2 across the tape; up / down to a tenth / up):

| case | reference | single cells with the law | rows with the law | rows, Kc fixed |
|---|---|---|---|---|
| normal field to mu0 Kc0, no current | resolved 16 | +0.4 / -3.2 / +1.0 % | -0.33 / -0.33 / -0.28 % | +74 / -6 / +21 % |
| transport to 0.6 Ic0, no field | resolved 32 | -2.8 / -18.0 / -9.4 % | +1.4 / +0.4 / +2.9 % | 83 to 95 % low |
| transport with a field of 0.3 mu0 Kc0 | resolved 16 | -7.9 / -7.4 / -8.0 % | +4.0 / +4.2 / +4.2 % | 99 % low |

**The resolved reference is not converged with transport current and a strong law**: with 8, 16 and 32
elements per filament the first ramp's loss is -3.0 %, 0 and +1.6 %, the second -10.1 %, 0, +3.8 %, still
rising. The row moves the same way (8, 16, 32 elements: +1.2, +3.0, +3.5 % against resolved 16). The third
line of the table is against 16 elements and its +4 % is of the size of that; it was not run against 32.
More than two Kc passes change nothing (4 and 8 passes: the same to 0.6 %).

**Not measured:** the law on a helix against a resolved model (two helical layers with a law run with rows and
with single cells, without a reference: see docs/dev/ANISOTROPIC_SHEET.md), and a law with an angle dependence
that matters (on a flat sheet's own field there is no parallel component).

## 0.117.0 (the striated sheet with transport current at low field: `rows=`, the filaments of a cross-section solved together; a choice per run)

**What it is for.** With transport current in a field that does not saturate the filaments the striated sheet's
loss is 3 to 25 % off (0.114.2): all of that loss is in the edge filaments, and a cell of one filament takes its
neighbours to be in its own state. `StriatedSheet(model, TapeCell(wf, g, nf), s_dir, Kc,
rows=dict(across=info["across"], width=info["across_width"], station=info["station"]))` solves the nf filaments
of every station together (`em3d.tapecell`, DECISIONS D57). The default, one cell per triangle, is unchanged.

| case, against the resolved model | single cells | `rows=` |
|---|---|---|
| endless tape of five filaments, transport to 0.6 Ic, no field: ramp up / down to a tenth / up | +19.6 / +3.4 / +9.7 % | -0.15 / -0.70 / -0.59 % |
| the same with a normal field of 0.3 mu0 Kc | -0.2 / +6.5 / +15.0 % | -0.34 / -0.58 / -0.59 % |
| the same tape in a normal field to mu0 Kc, no current | -0.25 / +1.7 / +3.0 % | -0.34 / -0.75 / -0.76 % |
| two helical layers of three tapes, 0.6 Ic and a transverse field to 5 mu0 Kc: half and full ramp | -0.02 / +2.10 % | -0.33 / +1.67 % |
| SCSC cable, coupling currents, ten equal columns: time constant, coupling loss | +1.5 %, -7.3 % | +0.9 %, -4.1 % |

**Cost.** Per station a dense system of nf (n - 1) unknowns instead of nf of n - 1. Five filaments: the cells
1.8 times the single cells'; ten filaments: five times. On the runs above the whole run took 0.85 to 1.8 times
the default's (the rows need fewer Newton iterations).

**What it does not do (refused with a sentence, not computed):**
- Macro columns that cross from one filament into the next, which is what `edge_columns` gives in the middle
  of a tape. Use one column per filament (`helical_tapes(cf=nfil)`: its lines lie inside the grooves, which
  counts) or columns that divide every filament.
- The model's Kc(B, angle) law (`Kc=None`): a given Kc only. **Lifted in 0.117.1.**
- `groups=` and `index=`: the rows replace both.

**Not better with rows:** a tape's ENDS. A finite tape one and a half widths long in a normal AC field is 11 %
high with single cells and 13 % with rows.

**Also in this version.** `RowStates.step` returns `(out, sens)` (it returned `out`): the blocks the sheet's
Newton takes. Two notes in USAGE.md had their version overwritten by the release procedure's search and
replace ("Iron in plates or rods" is 0.115.0, "Many points" 0.116.0; both read 0.116.1).

**A nightly run cancelled by a push.** The first scheduled run after 0.116.1 (pipeline 16746880, 2026-12-14
21:33 UTC) was cancelled 12 minutes in by the push of four documentation and kernel commits, before its
reference job started. The test that 0.116.1 repaired passed locally (193 s) before that release; on the
server the reference suite has not yet run with that fix. docs/dev/TESTING.md has the rule now.

## 0.116.1 (the striated sheet with `groups=`: from 0.114.2 to 0.116.0 a grouped filament's current could not change along the tape; coupling loss 34 % low)

**Found by the nightly reference run**, which had failed on this for three nights (pipelines 16719640, 16726529,
16733534) without being read: tags were given on the push pipeline, which runs the unit tests only.

**The defect.** The hold of 0.114.2 (`ss.within`) keeps the macro current of the columns of one filament
uniform. It took one number per group. A group has both triangles of each of its columns, and the two take their
current along the filaments from two different lines across the tape. One number for both tied the filament's
current on one line to its current on the next, and so along the whole tape: a grouped filament could not take
up or give off current along its length, which is the coupling current. The straight, endless tapes on which
0.114.2 was tested are uniform along and cannot show it.

| SCSC cable, 0.15 mT, linear regime (resolved: 13.99 us, 3.493e-5 m^2) | time constant | coupling loss factor |
|---|---|---|
| graded columns, groups, until 0.114.1 (columns free) | 14.16 us, +1.2 % | 3.380e-5, -3.2 % |
| graded columns, groups, 0.114.2 to 0.116.0 | 16.55 us, +18 % | 2.298e-5, -34 % |
| graded columns, groups, 0.116.1 | 14.31 us, +2.3 % | 3.299e-5, -5.6 % |
| the same filaments as one column each, no groups | 14.25 us, +1.9 % | 3.233e-5, -7.4 % |

**The fix.** The current is held uniform per line across the tape (the two halves of a group separately). The
losses of the straight tapes of 0.114.2 are unchanged (their tests pass with the same numbers).
**Every result with `groups=` from 0.114.2 to 0.116.0 on a conductor with coupling or transposition currents
(any twisted or helical tape in a changing field) is affected** and should be rerun. The number quoted in
0.114.2 for two helical tapes is unchanged (1.7760e-5 J at 16 elements per turn, re-measured on 0.116.1). At 8
elements per turn graded columns with groups are twenty times too high (3.46e-4 J), before and after this fix:
use 16 per turn or more with `groups=`.

**What grouping costs.** A grouped edge filament carries a uniform macro current, so for the coupling current
graded columns with groups are a mesh of one column per edge filament: 5.6 % low here, where the same columns
left free were 3.2 % low. The reference test's tolerance on the coupling loss is 7 % now (was 5 %).

**Procedure changed.** The nightly reference pipeline's result is read before a tag is given.

## 0.116.0 (field post-processing clustered: maps and fields at many points no longer cost points x sources)

**Asked for by the owner** (DECISIONS D56). Formulation, accuracy and timings: `docs/dev/CLUSTERED_POSTPROCESSING.md`.

**What changed.** `Model2D.field_at`, `bz_axis`, `psi_at` and the field map evaluated every source at every
point. From 20 000 points and 2e7 pairs (points x elements x images) they now cluster the field points: the
sources far from a box of points are evaluated at a few nodes of the box and interpolated, the near ones are
summed exactly as before. Both metrics, sheets and iron.

| | direct | clustered |
|---|---|---|
| 250 000 points, 20 000 segments (Cartesian) | 30 s | 2.7 s |
| 250 000 points, 20 000 bands (axisymmetric) | 188 s | 16 s |
| a 45 000-point map with axisymmetric iron (596 edges), with its set-up | 7.3 s | 2.1 s |
| 3D iron's reaction at 30 000 points (5414 boundary triangles) | 29 s | 0.2 s |

(4 threads.) Also: the map's search for the triangle holding each grid point is a bucket search (2 ms instead
of 12 s for 120 000 points and 13 110 triangles; it was the larger part of a fine map), and `Iron3D.field_at`
goes through the iron's existing tree for many points.

**What to know.**

- **A default changed, at the level of 1e-8.** Above the threshold the results differ from the direct sum by
  the interpolation error: `model.post_tol` = 1e-8 of the largest value (measured 1e-10 on grids, 3e-9 on
  points in a line). `model.post_tol = None` gives the direct sum always; it is the reference the tests
  compare with. Below the threshold nothing changed, bit for bit. Next to a conductor or the iron's surface
  nothing is lost: near sources are summed by the same kernels as before.
- **3D: `Iron3D.field_at` differs from before by 2e-7 of the largest field above 2e7 pairs** (the tree's
  opening angle 0.05; `method="dense"` is the old path, `theta=` tightens it). `Model3D.field_at` uses it.
- **The sources are not merged.** The cost is linear in the number of sources, about 1.7e4 node evaluations
  each at 1e-8, whatever the number of points. So the gain is about (points) / 1.7e4: nothing for a few
  thousand points, and nothing for few points against very many sources.
- **A lower tolerance is cheaper**: 1e-6 costs about 0.6 of 1e-8.
- **Not clustered:** `field_derivatives` in 2D (sources one by one), the field B of a coil of segments in a 3D
  model's post-processing, the 3D field points themselves, and `Iron.B_points` / `A_points` called directly
  (they form the matrices: the reference).
- **`em3d.field_derivatives` has its own far fields, which this release does not touch** (added 2026-12-14,
  asked by a field-model session): triangles, tetrahedra and coils of segments go through `method="tree"`;
  bands about an axis (`axisymmetric_sources`) are grouped on the POINT side only (points near the axis, and
  clusters of six or more points that share a centre), so a scattered point pays every band. Bands have no
  source-side far field yet. Interpolating B in boxes, as here, cannot give derivatives of order 8.
- **`FieldMap`'s budgets are unchanged**, so default maps are as fine as before; a map asked to be finer
  (`budget=`, `budget_axi_iron=`, `n_max=`) is where the clustering shows.

## 0.115.3 (iron pieces that touch gave a wrong field, silently: now refused, or welded)

**Found by a project that models a detector yoke** (0.115.0): two homogenised blocks side by side, each from
`axi_torus_mesh`, joined with `IronMesh.merge`. The stray field at 15 m was 114 G instead of 30 G and the
current for the central field 4 % high. No error, no warning; Newton converged.

**What was wrong.** `merge` documented that pieces must not touch and did not check. Touching pieces kept the
face they share as boundary of BOTH, two sets of boundary elements on top of each other. Each edge is then
collocated exactly on its twin, where the twin's double layer jumps, and the boundary equations of the two
faces are wrong. **It is not a matter of nonlinear iron**: measured on a barrel cut in two at r = 2 m (field
outside, against the barrel meshed as one with two regions):

| iron in the two halves | touching pieces against one body |
|---|---|
| mu_r = 1000 in both | 3 % low |
| mu_r = 1000 inside, 50 outside | 43 % low |
| one saturating curve in both, saturated | 13 % high |
| two different stacks of plates (`LaminatedBH`, f = 0.7 and 0.93) | 6.7 times too high |

The error grows with the difference between the two sides' reluctivity; with the same linear iron on both it
nearly cancels, which is why a linear check looked right. The same holds for nonlinear iron of one curve: the
two sides differ once they saturate differently.

**Affected:** any 2D result from `IronMesh.merge` (0.92.0 to 0.115.2), or from a hand-built `IronMesh`, in which
two pieces share a face; and any `Iron3D` whose mesh has two bodies touching with separate nodes. Pieces that do
not touch (the documented use) are unaffected.

**Now.**
- `IronMesh` refuses a mesh in which an interface edge lies on another, and says where. So does `merge`.
- `IronMesh.merge(pieces, weld=True)` joins touching pieces into one body: coinciding nodes become one, the
  common edges are dropped. The pieces need the same nodes along the shared face; otherwise it is refused.
  Welded, the barrel above equals the barrel meshed as one to rounding. `regions="piece"` still gives a
  material per piece.
- `Iron3D` refuses a mesh with two boundary triangles on top of each other (bodies that touch must be one
  conforming mesh with a region per material; there is no weld in 3D).
- Not detected in 3D: touching faces whose triangles do NOT match (the check is on coinciding centroids).

## 0.115.2 (a fine field map with axisymmetric iron ran a 16 GB machine out of memory)

**Reported by a project that builds field maps with the package** (0.115.0): `FieldMap` on an axisymmetric model
with iron, 151 200 grid points (107 553 in air) and 876 interface edges, with `budget_axi_iron` lifted. The
process reached 14 GB with swap full and was stopped.

**What was wrong.** For axisymmetric iron the map kept six matrices of (air points x interface edges) for the
iron's reaction (0.75 GB each on that case), and formed as many again as temporaries while building them. The
cap `budget_axi_iron` (3e5 pairs) was the only protection, and with it a map of that model had some 340 points.

**Now** the iron's reaction on the map is the compiled sum that `field_at` and `psi_at` use
(`pointsum2d.iron_axi_field`, `iron_axi_psi`), per frame; nothing of size points x edges is held, and the near
pairs of the double layer go through their routine 100 000 at a time. Measured: 45 000 points on 596 edges,
build 1.6 s, one frame 17 s on 4 threads, peak memory 1.06 GB; the values are those of the matrices to 6e-10
of the largest field and 2e-11 of the largest potential.

- **The default grid of a map with axisymmetric iron is finer**: `budget_axi_iron` is now a time budget, 5e5
  pairs (points x edges x images) per thread, about a second per frame; pass `budget_axi_iron=3e5` for the old
  grid. A report's field map changes resolution accordingly, not values.
- **Cost is per frame now.** The matrices made further frames cheap; the sum costs the same for each. About
  1.5e6 pairs per second on 4 threads, field and potential together.
- Not changed: the search for the triangle that holds each grid point (grid points x triangles, in pieces of
  256 points). On the reporting project's case (151 200 points, 21 860 triangles, 876 edges; measured by that
  project on 0.115.3 with 18 threads) it is now the larger part: set-up 25.6 s, one frame 14.7 s, peak 1.80 GB.

## 0.115.1 (a run report rewrote the letters "NaN" and "Infinity" in text and data; `psi_at` with iron was slow)

**Both reported by a project that builds field maps with the package** (found on 0.102.0).

**Fixed: the report's JSON writer changed text, not only numbers.** To write NaN and the infinities as `null`
it replaced those LETTERS in the finished JSON, in every version up to 0.115.0. So
- a note, an input or a title that mentions "NaN" or "Infinity" came out with "null" in its place
  ("NaNs where refused" became "nulls where refused");
- data stored as text was corrupted wherever the letters occur by chance: a plotly typed array
  (`{"dtype": "f4", "bdata": <base64>}`) of a few hundred thousand values almost surely contains "NaN".
  Typed arrays are what keeps a large figure small, so this hit exactly the large ones (a 3D isosurface).
Numbers that are not finite are now replaced by `null` in the data before it is written, in lists, tuples,
numpy arrays and numpy scalars, and strings are never touched. The package's own figures do not use typed
arrays, so its own reports were affected only in their text. A work-around in a driver (avoiding the letters
in the encoded data) can be removed.

**Faster: `Model2D.psi_at` with iron** (axisymmetric; the flux function whose contours are the field lines). The
iron's part formed the points x interface-edges matrices in Python (`Iron.A_points`); the reporting project
measured 480 s for 42 000 points with 1500 interface edges, against 8 s for `field_at`, whose iron part has
been compiled since 0.98.0. It is now the same kind of compiled sum (`kernels.pointsum2d.iron_axi_psi`): 4000
points on 596 edges in 0.54 s against 4.1 s on 4 threads, the same values to 1.5e-11 of the largest.
`Iron.A_points` is unchanged and is the reference of the test.

## 0.115.0 (anisotropic iron: plates and rods, homogenised, in 2D and 3D)

**Asked for by the detector field-model project** (iron calorimeters), approved by the owner. Formulation and
measurements: `docs/dev/ANISOTROPIC_IRON.md`; DECISIONS D55.

**New.** Iron mixed with something non-magnetic and organised along a direction, as one homogenised law, in
`em2d.iron.Iron` (both metrics) and `em3d.iron.Iron3D`:

- `LaminatedBH(solid, f, normal)`: a stack of plane plates of iron fraction f. Exact for thin plates: series
  across them, parallel along them, and the iron saturating on its own field in between.
- `AnisotropicBH.rods(solid, f, axis)`: parallel rods or tubes; the packed curve along them, a constant
  (Maxwell-Garnett) across.
- `AnisotropicBH(along, across, axis)`: any two curves, separable. `parallel`, `series`, `rods_across` make
  curves from the solid iron's.
- The axis or normal: a vector, a function of position, or `{"from_point": x0}` (towers that point at x0).
- `Iron3D(p, tet, {region: law}, region=...)`: several laws in one 3D iron (new with this).

Both laws are gradients of an energy, so the Newton matrices stay symmetric and the compressed 3D path's
Cholesky factorisation is unaffected. Results without the new laws are unchanged.

**How wrong the isotropic packing factor is where it does not apply** (a 40 mm block of plates, f = 0.78, the
reaction field outside against the plates meshed one by one): 62 % for flux across the plates, 39 % at 53
degrees, 0.8 % along them. The stack's law: 1.3 % against 8 plates and 0.6 % against 16, at every angle and up
to full saturation.

**What to know.**

- **For plates use `LaminatedBH` (or `AnisotropicBH.laminated`, which returns it), not two curves by hand.** The
  separable law with the series and the parallel curve lets each direction saturate by itself: against the
  plates it is 11 % off at 45 degrees with the iron at 3 T and 30 % off in full saturation, and right only at
  low field or for flux purely along or across (`coupled=False` gives it, for comparison).
- **Rods across are a constant.** `rods_across` is the Maxwell-Garnett value: exact for dilute rods, low for
  rods that nearly touch, and an upper limit once the rods saturate (their transverse permeability falls with
  them, which the law does not know).
- **Homogenised means away from the edges.** Within about one pitch of the plates' ends and at corners the
  plates differ from the block; that is the 1/N error above.
- **2D: the axis lies in the model plane**, (x, y) or (z, r). Iron organised along the direction out of the
  plane (rods along z in a Cartesian model, plates stacked along the length of a magnet) is isotropic in the
  plane: a plain `BHCurve`, with `parallel` or `rods_across`. The class refuses a 3-component axis in 2D.
- **The axis is taken at each element's centroid.** With `from_point`, elements near the point need to be
  small against their distance from it.
- **3D, iron that closes round a net current still needs a cut that is not built** (KNOWN_ISSUES 0.44.0). That
  is iron which goes all the way round the coil's cross-section in the (r, z) half-plane: a barrel with
  endcaps AND an inner tube or a pole on the axis. A barrel with endcaps and an open bore does not link the
  coil and is solved as it is: a barrel round a current loop agrees with the axisymmetric 2D solver to 0.4 %,
  solid and laminated (a unit test since this version). Endcaps were not in that test.
- **In 3D with magnets** (`Br=`) the magnets' tetrahedra are on their recoil line whatever law their region
  names, as before.

**Found on the way: a `BHCurve` above its last point is softer than free space, then stiffer.** The curve is
continued through points at 10 and 50 T on the slope of free space, with nu interpolated linearly in B^2 up to
them. For a table that ends at 2.2 T and 1e5 A/m: H = 2.1e5 A/m at 3 T where the slope of free space gives
7.4e5; dB/dH is 2.6 to 4.4 mu0 between 2.2 and 3 T and 0.64 mu0 above 8 T. This is the research code's
convention, unchanged since the port, and it is in every result with iron above its table (2D and 3D). A
packed curve is continued from its own last point, so it is not the mixture of the solid's continuation.
- Recognise it: `BHCurve.info()["B_max_T"]` below the largest |B| in the iron (the report's "Field in the
  iron" plot).
- Workaround: give the table up to the fields of the run (extend it yourself on the slope of free space with
  a few points per tesla).
- Not changed, and it stays: the owner decided on 2026-12-13 to leave the continuation as it is (D55). The
  table must reach the fields of the run.

**Fixed: the B-H curve's figure was never in a 2D run report.** The model added it to the results and then
cleared them. It is now in the material's entry (2D and 3D; an anisotropic law shows both its curves).

## 0.114.2 (the striated sheet with `groups=`: the loss was 7 to 35 % low; and what is still off with transport current at low field)

**Found by the cable project** on a cable at 0.87 T with transport current: the sheet with graded columns and
`groups=` 17 % below the resolved model where five equal columns were 7 % below.

**The defect.** With `groups=` the cells of the columns that stand for one filament are driven by the group's
mean current and answer with one electric field for all of them. The macro current's distribution among those
columns then met no resistance at all: inside every filament the macro model carried a second current
distribution, that of a perfect conductor, which screened the filament. Reproduced on an endless straight tape
of five filaments (eleven graded columns, against the resolved tape with 16 elements per filament):

| | five equal columns | graded, groups, until 0.114.1 | graded, groups, 0.114.2 | graded, no groups |
|---|---|---|---|---|
| field to 5 mu0 Kc, no transport current (up / down / up) | -0.9 / -0.6 / -0.6 % | -7.2 / -7.5 / -7.5 % | -0.3 / -0.4 / -0.4 % | -0.2 / -0.3 / -0.3 % |
| the same with transport current to 0.6 Ic | -1.2 / -0.2 / -1.1 % | -10.8 / -8.2 / -11.7 % | -2.6 / -0.6 / -3.1 % | -0.2 / -0.2 / -0.1 % |
| field to 0.3 mu0 Kc, transport to 0.6 Ic | -0.2 / +6.5 / +15.0 % | -5.5 / -18.1 / -19.8 % | 0.0 / +14.3 / +19.0 % | +0.3 / +13.9 / +17.8 % |
| no field, transport to 0.6 Ic | +19.6 / +3.4 / +9.7 % | -34.6 / -35.5 / -36.3 % | +24.6 / -16.8 / -22.0 % | +26.8 / +45.4 / +70.9 % |

**The fix.** A group's macro current along the filaments is held to the group's uniform current
(`ss.within = 1e3`, in units of mu0 a / dt, as a sheet resistance against the deviation; the loss is the same to
1e-4 from 20 to 2e5; `0` gives the old behaviour). "Uniform" is what the mesh can carry as such (the gradient of
the nodes' coordinate across the tape), so that a faceted helix is not held to something it cannot represent.
**Every result obtained with `groups=` until 0.114.1 is affected**, by 7 to 11 % in a field that saturates the
filaments and more at low field. On two helical tapes in 5 mu0 Kc with transport to 0.8 Ic the effect is small
(1.7741e-5 J before, 1.7760e-5 J now, equal columns 1.7858e-5 J).

**What is NOT fixed: transport current at low field.** The last two rows: where the filaments are not saturated
by the field and carry transport current, every variant of the sheet is 3 to 70 % off on this tape, in either
direction. This is the weakness measured in 0.79.0 (ANISOTROPIC_SHEET.md, sections 15 and 16: the cell takes one
number for the macro field across a filament and assumes its neighbours are in its own state) and it is not
touched here. In a field of 5 mu0 Kc the same transport current is within 3 %. **Do not quote sheet losses for
conductors that carry transport current in a field that does not saturate their filaments.**

**Two statements of 0.113.0 that were wrong.**
- "Columns narrower than a filament without `groups=` converge to a loss 6.6 times too high": that factor was a
  helix of 8 elements per turn on which the filament direction had snapped to the diagonal of 32 thin triangles.
  At 16 per turn the same columns are 0.2 % from the equal ones. Without groups such columns are right in a
  saturating field and 27 to 71 % high with transport current and no field (last column above); the warning
  says so now.
- `filament_direction` warns when two edges of a triangle lie about as near to the given direction (a long,
  thin triangle's diagonal is within width / length of its long edge). Use more elements along the tape.

## 0.114.1 (the striated sheet on 21 layers: 0.114.0 did not make it faster; a step now reports where its time goes)

**What was wrong in the 0.114.0 notes.** They expected the gain of the normal-field operator to be larger on a
full 21-layer cable than on nine layers, and its build to take several minutes. The cable project ran it
(42240 triangles, 17027 unknowns, 8 batch cores): a step took 93.6 s against 94.2 s on 0.113.0, and the build
1783 s and 1.56 GB. Both expectations were wrong.

**Why the products did not get cheaper there.** A product of the operator reads all it stores, and so does the
inductance's: at 1.56 GB the normal field took 0.081 s per product on the Mac (0.009 s on nine layers at
406 MB, ten times the time for 2.4 times the triangles), the inductance 0.077 s. They are bound by memory
throughput, which a batch node shares with other jobs.

**Changed.**
- The operator's build is compiled (`normal_field._block`): 60 s against 578 s on the 21 layers on the Mac, 11 to
  18 s against 82 to 101 s on nine.
- Its inadmissible blocks are stored in float32 where the tolerance is 1e-6 or looser (`near_dtype=`;
  `linalg.hmat.KernelHMatrix(near_dtype=)`): 1.25 GB against 1.56 GB on 21 layers, the same error (1.9e-6 on nine).
- `ss.stats["seconds"]`: the wall time of a run by part: `field` (the cells' normal field, with the operator's
  build), `inductance` (M v), `cells`, `kc` (the Kc passes with their tree field), `precond` (the
  preconditioner's solves), `factor` (its factorisations). A batch run now says itself where its step goes.

**Measured on the Mac** (6 threads, SuperLU as on the cluster, steps 3 and 4 of the ramp, 28 GMRES iterations
per Newton correction): 12 to 14 s a step: field 3.6 s, inductance 3.5 s, preconditioner solves 2.8 s, Kc
passes 1.3 s, cells 1.2 s. The same step takes 94 s on 8 batch cores: a factor of seven between the machines
that these numbers do not explain. The timers are there to find it on the batch node.

**Still open.** GMRES iterations per correction (23 to 28 on 21 layers); the memory the two operators read per
product; whether the batch node's time is the products (memory throughput), SuperLU where CHOLMOD is not
installed, or the thread count.

## 0.114.0 (the striated sheet on many layers: the normal field as a compressed operator)

**What was slow.** On the compressed path the cells' normal field came from the model's field tree: once per
residual at the model's opening (0.1) and once per Krylov product at a coarser one (0.4). On a cable of stacked
helical layers, thin against its length, an opening of 0.1 leaves nearly every pair to the direct sum: 0.93 s per
evaluation on nine layers (17280 triangles, 7 periodic images), quadratic in the number of triangles, and 1.0e-4
off the direct sum all the same. The coarse tree of the products took 0.033 s and was 9.9e-3 off, which costs
Newton iterations.

**Now.** `StriatedSheet` builds an H-matrix operator for the normal field at the centroids per nodal stream
function (`em3d.normal_field.NormalField`; options in `ss.normal_field = dict(tol=1e-5, leaf=32)`, set before the
first step; `None` gives the tree back) and uses it in the residual and in the products alike. It sums the sheet
field's own point sources and keeps its exact near correction, one H-matrix per image. On the nine layers:
1.9e-6 off the direct sum in 0.009 s per product, 406 MB, built in 82 to 101 s. `ss.stats["normal_field_s"]` and
`["normal_field_mb"]` record the build.

**Results move by the tree's error, towards the direct sum.** Three layers of a striated cable, 60 ramp steps:
the loss 8.03483 against 8.03486 J/m (4e-6), 215 Newton iterations against 240 and 2000 GMRES iterations against
2174. The finite test tape: the loss 1.7e-5 from the dense path's, whose field matrix is made with the tree; the
operator at 1e-5 and at 1e-8 agree to 2e-9.

**Cost.** Nine layers, three ramp steps, profiled on 4 threads: 3.9 s a step after the build, against 8.7 s
before. What a step now consists of: the Krylov products 2.0 s (22 GMRES iterations per Newton correction), the
residuals 0.8 s, the filament cells 1.0 s, the two Kc passes' field (all three components, still the tree) 0.7 s.
The full 21-layer cable was not run here; its field evaluations grow with the square of the triangles on the
tree and nearly linearly on the operator, so the gain there should be larger than on nine layers.

**Limits.**
- The build calls a numpy kernel for every row and column of the cross approximation: about 100 s on nine
  layers, growing a little faster than the triangles. It is paid once per model; a compiled kernel is the remedy.
- The inadmissible blocks are stored densely in float64: three quarters of the memory (310 of 406 MB).
- Models with a second potential (psi) or a volume conductor keep the tree (`normal_field.applicable`).
- The dense path (no `compress=`) still makes its field matrix with the tree at 0.1: 1e-4 off.
- GMRES iterations per Newton correction still grow with the number of layers (the cells' field is
  preconditioned by the identity); that is now the largest single item.

## 0.113.0 (the striated sheet with transport current: the step that did not converge)

- **`StriatedSheet.step: no convergence in 80 iterations` with transport current (0.79.0 to 0.112.1) was the start
  of the step, and is fixed.** A step set the new terminal currents on the old state. That puts the whole change
  of the current on the terminals' own paths, above the critical current there (1.5 times on four tapes; far more
  on a cable of 132 tapes with one terminal), and Newton with a power law comes down from an overshoot by 1/e per
  iteration, while the test on the two residuals together refused those steps. Reproduced on two helical layers
  of two tapes (n = 30, to 1.2 Ic in 20 steps): 16, 17, 21, 31, 55 iterations in the first five steps and none
  that converged in the sixth, at 0.36 Ic. This is the stall the cable project met on its full cable at 263 to
  863 s of the first ramp.
- **Now** the step starts from the old state plus its tangent answer to the change of the terminal currents (one
  linear solve, `stats["predictor"]`): 2 to 5 iterations a step through saturation on that case, the losses
  unchanged. On three layers of a cable (5760 triangles, compressed, Kc(B) in two passes, 60 steps to the
  nominal current at twice the rate): 240 Newton iterations where 527 were needed, 4 a step throughout where
  they had risen to 18; 4613 GMRES iterations against 8109; the loss the same to 5 digits. The second Kc pass
  starts from the first pass's state. **Not run here: the full cable** (it needs the cluster).
- **The Jacobian now has the cells' answers to the crossing current** (dE0/dKy, dMc/dKy) **and those of the
  filament's resistance to it** (dRy/dKm, dRy/dBn, dRy/dKy). They were left out; on the cases above they are
  small and were not the cause.
- **Columns narrower than a filament without `groups=` now converge, to a wrong loss, and the sheet warns.**
  Until 0.112.1 such a model stopped in Newton under transport current, which hid the error; with the tangent
  start it runs and gives 6.6 times the loss of the grouped mesh (two helical tapes). `StriatedSheet` warns when
  a triangle is narrower across than 0.75 filament widths and no groups are given.
- **Still open:** the test that accepts a Newton step compares the two residuals together, each on its own
  scale; from a start far above the critical current (a jump of the currents larger than the tangent can follow)
  it can still refuse steps that would converge. `StriatedSheet.trace = []` records every iteration (time,
  residual before and after, fraction of the correction taken, GMRES count) to see it.
- **The linear solves inside Newton are only as exact as the iteration can use** (compressed models;
  `ss.krylov["forcing"] = 0.3`, `eta_max = 1e-2`; forcing 0 is the old rule, every correction to 1e-7). On the
  three layers above 2174 GMRES iterations where 4613 were needed with the tangent start alone and 8109 before,
  with the same 240 Newton iterations and the same loss; on a finite tape 395 against 724, the loss to 5e-9.
- **Cost of the full cable: only the iteration counts are addressed here** (on three layers 3.7 times fewer
  GMRES iterations per step). The cost of one GMRES iteration on 21 layers (the field at the centroids in every
  product, the preconditioner's solve) and the number of iterations per solve there are as they were.

## 0.112.1 (the striated sheet's loss on a plateau: it was the steps)

- **The +11 to +35 % plateau loss of the striated sheet (0.86.0, 0.103.1, below) is the step pattern of the
  plateau, not the model.** With steps that double after every second step, the state lags by a fraction of a
  percent, and the power law makes n times that of it in the power at a step's end, which is what the loss book
  sums. Reproduced on a six-filament endless tape (n = 30, a plateau of 1022 s from steps of 1 s, bdf2; against
  32 equal steps per doubling): 2 per doubling **+12.9 %** in the loss with the moment's drift 2.9 % low and
  the power at the step ends 12.6 % high; 4: +3.4 %; 8: +0.8 %; 16: +0.16 %. The cable project's sheet runs
  used 2 per doubling and were 13 % high with the right currents; its resolved reference (growth 1.3) has the
  same effect at 1.7 %.
- **New: `StriatedSheet.relax(B, t_end, dt0, per_doubling=8)`**: the plateau's steps with that pattern. Use it,
  or at least 8 equal steps per doubling, for any loss quoted from a plateau; 16 for 0.2 %.
- **Do not take the rectangle book instead**: implicit Euler's end-of-step power times the step is 16 % LOW at 2
  per doubling. The same holds for `Model3D.run` on a plateau: quote `Qtr`, with a growth of 1.3 or less.
- **Confirmed on the cable project's cycle (2026-12-10, its runs; one cable, first flat-top):** the sheet with
  2, 4, 8, 16 equal steps per doubling gives 1.7047, 1.6093, 1.5779, 1.5689 J/m, heading for about 1.565. The
  resolved reference had a step error of its own, the other way: with a growth of 1.3, 1.1, 1.05 its trapezoid
  book is 1.5108, 1.5403, 1.5433 J/m (rectangle 1.3555, 1.4754, 1.5056; the balance 1.4852, 1.5283, 1.5328),
  converged at about 1.54. Step-converged on both sides the sheet is about +1.5 %, where +13 % stood.
- **So 8 per doubling is not always 1 %, and `Model3D.run`'s plateau steps carry the same error.** On that cable
  8 per doubling is still 2.5 % above the sheet's own limit (0.8 % on the small tape here); take 16 where the
  plateau's loss matters and check by doubling it. A `Model3D` plateau stepped with the default growth of 1.3
  is about 2 % LOW in the trapezoid book `Qtr` and 10 % low in the rectangle book; a growth of 1.1 brings `Qtr`
  to 0.2 %. The line above that recommended "a growth of 1.3 or less" was too lax.
- Not built: a work book of the supply
  and the applied field for `StriatedSheet`, from which the loss of a step would follow by the energy balance
  and be far less sensitive to the state than the power is.
- Seen in passing, not fixed: on the small test tape a plateau step beyond about 2000 s stops with "no
  convergence" at a residual of 1e-6 (the residual's floor); `tol=1e-5` on those steps gets through.

## 0.112.0 (a mesh that follows a front)

- **New: `em3d.adapt.run_following(build, t_end, run, ...)`**: a run in segments on meshes that are cut along
  the tape where a quantity bends and joined again behind it, with the state and the heat carried at every
  switch. With it `change_per_cell` (the indicator), `new_windows` (the monitor) and, in `Model3D.run`,
  `stop=` (a function that ends the run with a reason) and `dt_start=` (the first step), with `last["dt"]`.
  `benchmarks.travelling_front` is the case and the template: a stabilised tape at 20 K with a margin of 10 K
  on which two normal fronts run at 3.4 m/s.
- **What it gives on that case** (1 m of tape, base cells of 4 mm cut into 8, to 400 K): the front's speed
  3.431 m/s against 3.43 on the mesh cut everywhere, 400 K at the same time to five digits, in 52 s against
  596 s (8000 triangles; the following run never holds more than 2848). The base mesh alone has the front at
  3.82 m/s. On the racetrack yardstick of 0.110.0 the adaptive step gained nothing because nothing moves
  there; this is the case that needs it.
- **The indicator is the BEND of the temperature over a base cell** (h^2 |T''|, in units of `scale`, default
  1 K), taken between base cells. Give `cell` in the stage (the base cell of every station) whenever cells are
  cut: without it the second difference is taken between fine stations and multiplies their scatter by the
  square of the cut, and the windows flicker. `kind="slope"` marks every stretch in which the quantity varies
  and never coarsens behind a front that leaves a gradient.
- **`refine`, `coarsen`, `margin` are yours to set and are not universal.** 2 K and 1 K per 4 mm cell with a
  margin of two cells suit a front of 10 K; for a conductor with a margin of 1 K give `scale` (a number or a
  function of the stage returning one per station). A margin smaller than the distance the front travels in
  `min_steps` steps lets it leave the window before the monitor is asked.
- **`build(windows)` is the user's.** It must return the same chart on every mesh, the stations and their
  coordinate, and cut whole base cells; `benchmarks.travelling_front.stage_builder` shows one for a straight
  tape. There is none yet for the racetrack winding (`refine_at_hot_spots` remains its one-switch form).
- **Books.** The heat book is carried and closes over the switches, with the transfers' heat in
  `thermal.energy["transfer"]`. The books of `Model3D.run` (losses, works) start at zero in every segment and
  are returned per segment (`segments[i]["last"]`); the magnetic energy that the switches change is returned
  as `energy["magnetic_transfer"]`. A record's `x` belongs to its segment's mesh (`record["segment"]`).
- **Switching does not accumulate.** Four trips to a finer mesh and back on a winding change the magnetic
  energy by 1.9e-6 on triangles (each trip less than the one before) and by 1e-13 on quadrilateral cells.
- A switch builds the whole model again (dense: seconds at several thousand triangles); with `compress={}`
  the compressed operator too. Sheets only. Windows along the tape with a constant count across.
- 4.2 K is not a case for this benchmark as it stands: with nothing cooled, the ramp's own loss warms bare
  copper by kelvins there.

## 0.111.0 (quadrilateral cells as an option beside triangles)

- **New: `rect_mesh(..., cells="quad")`**, passed on by `spiral_winding(cells=)`, `racetrack_winding(cells=)` and
  `benchmarks.racetrack_quench.build(cells=)`. The stream function (and psi and the potential of a contact
  model) is bilinear on a cell of four nodes. For the integrals a cell is four flat triangles about its centre,
  and the centre's value is tied to the mean of the corners (`SurfaceMesh(tied=)`, `mesh.tied`,
  `mesh.tied_corners`). The unknowns are exactly those of the triangle mesh on the same nodes. **Triangles
  remain the default; nothing that exists changes.**
- **Where quadrilaterals are WORSE: a saturated current that turns across the cells.** On a square plate in the
  critical state (the current turns on the diagonals) the magnetic moment is 6 to 8 times further from the
  converged value than with triangles on the same nodes: -0.61 % against -0.10 % at 16 cells per side, -0.13 %
  against -0.017 % at 32. Use triangles for plates, wide tapes in a perpendicular field seen end-on, and any
  sheet whose critical-state current does not run along the cells' edges.
- **Where they are better: smooth currents.** The same plate with an ohmic law: -0.74 % against -1.07 % at 16
  cells per side (about 30 % less error).
- **Where they are the same: a long tape with cells along it.** A strip in the critical state, the coordinator's
  and the intended case: cells and triangles agree to 0.20 % at equal unknowns and both are within 2 % of the
  closed form at 16 across. The current is uniform along the tape there, and the two discretisations then span
  the same profiles across the width.
- **On the racetrack quench yardstick the gain is in the hot spot only.** "Held" variant, at equal unknowns
  (converged: 170.5 K, 2.17 V, -35.3 mT at 4.1 s, 252 K at 4.2 s):

  | 12 x 8 x 4 | hottest at 4.1 s | at 4.2 s | V at 4.1 s | B_z at 4.1 s | run |
  |---|---|---|---|---|---|
  | triangles | 111 K | 190 K | 1.74 V | -49.6 mT | 1.00 |
  | quadrilaterals | 155 K | 209 K | 2.34 V | -29.2 mT | 1.28 |

  At 24 x 16 x 4: 165 K, 225 K, 2.32 V, -29.7 mT (triangles: 145 K, 228 K, 2.01 V, -41.4 mT). The hot spot at
  4.1 s is much closer; the voltage and the field are as far off as with triangles, on the other side (+7 %
  and +16 % where triangles have -7 % and -17 %); at 4.2 s there is no gain. Part of the hot spot's gain is the
  heat model's, which gets the cells' centres as nodes of its own. A mesh that is fine along the tape at the
  hot spot (0.109.0) remains the way to the converged quench; quadrilaterals do not replace it.
- **Cost**: the same factorisations (same unknowns), four times the element pairs in the assembly, twice the
  elements for the laws and the field. Measured on the yardstick at 12 x 8 x 4: 1.28 times the triangles' run.
- **Not built on cells**: the cable meshes (`em3d.cables`: `helical_tapes`, `roebel_cable`, `meander_tape` and the others) and
  striated tapes take triangles only. An attribute per triangle (region, law, heater) has four entries per
  cell; `info["tri_per_cell"]` of the windings says which. A heater or a region chosen by the triangles'
  centroids can cut a cell: choose whole cells (as `racetrack_quench.build` does).

## 0.110.0 (quench in 3D: a run that refines its meshes where the hot spots show)

- **New: `em3d.adapt`**: `state_transfer(model, x, new_model, chart, new_chart)` puts the state of a `Model3D`
  on a model of the same sheets with another mesh; `heat_transfer(old, new, {region: (chart, new chart)})`
  does the same for the temperatures of a `quench.Conduction` (by the enthalpy) and carries the heat book;
  `hot_windows` turns an indicator per element into stretches along the tape; `nodal_projection` is the L2
  projection underneath. `racetrack_winding(refine=)` takes a list of windows.
  `benchmarks.racetrack_quench.refine_at_hot_spots` is the worked example: stop a coarse run with `T_stop`,
  refine where the temperature jumps along the tape, go on with `run(x0=, t_start=)`.
- **The chart must be the same on both meshes** (coordinates in which both are flat and lie on each other).
  The length along a polyline is not: it changes with the element count on a curve. `nodal_projection` raises
  when the meshes do not cover each other.
- **The transfer is exact only where the new mesh subdivides the old one triangle by triangle.** A winding cut
  along the tape does not (the cells' diagonals do not nest; the arcs get more corners). On the yardstick the
  magnetic energy changes by 0.09 %, and the terminal voltage shows a transient of 2 mV after the switch.
  The heat that the new mesh holds more or less at the same temperatures is in `thermal.energy["transfer"]`.
- **On the racetrack yardstick it is not faster; that is this case, not the feature** (a hot spot that does not
  move, a cheap history). A front that travels needs a mesh that follows it: in work, `docs/dev/HP_ADAPTIVE.md`.
  The run finds the hot spot (hot spot 0.9 %, voltage 1.5 % from the
  uniform fine mesh) but takes 1.3 times the time of a mesh with the window put by hand: the charge that it
  does on the coarse mesh is a tenth of the run, and the window it marks is wider. Use it where the place is
  not known or the history before the quench is long. `docs/dev/QUENCH_YARDSTICK.md` section 9.
- Sheets only (no volume conductor); the two models need the same terminals and electrode names. The step
  controller's history is not carried: the run restarts with a short step.

## 0.109.0 (a racetrack winding that is fine along the tape at one place; the yardstick's hot spot at a third of the cost)

- **New: `racetrack_winding(..., refine=(u0, u1, k))`**: the elements whose middle lies between the shares u0
  and u1 of a turn are cut into k along the tape, in every turn (`info["u_stretch"]` has the stretches' ends,
  `info["elements_along"]` the count). `benchmarks.racetrack_quench.build(refine=(half width in m, k))` puts
  the window at the heater.
- **What it is for:** a hot spot needs about nine elements along its length (0.107.0), and in a thin winding
  it goes through all turns at one place round the coil. On the yardstick's supply-held variant a mesh of 12
  elements per half circle that is four times finer within 30 mm of the heater has the hot spot and the voltage
  of the uniform fine mesh to 0.3 %, on 7296 triangles in 622 s against 15 360 and 1727 s.
- **You have to know where the hot spot will be.** The window is placed by hand; nothing refines by itself yet.
- A mesh that is coarse everywhere else is not free: with 8 elements per half circle and two across the tape
  the voltage is 5 % high (the winding's bypass through its contacts is a property of the whole coil).
  `docs/dev/QUENCH_YARDSTICK.md` section 8.

## 0.108.0 (quench in 3D: the heat of a sheet on a mesh of its own)

- **New: `Conduction.on_model(..., heat_mesh={region: dict(p=, t=, chart=, chart_em=)})`**: the region's thermal
  shell is a second triangulation of the same surface, with its own nodes, instead of the region's own
  triangles. `chart` and `chart_em` are two coordinates per node of the heat mesh and of the model's mesh in
  which both meshes are flat and lie on each other (on a winding: height and length along the tape).
  Temperatures, dissipation, the contacts' heat and the field cross through `em3d.quench.mesh_transfer`.
  `benchmarks.racetrack_quench.heat(model, info, heat_n=(n_arc, n_straight, n_z))` is the worked case.
- **Without `heat_mesh` nothing changes.** With a heat mesh that IS the region's triangulation the run is the
  element-for-element one (tested to 1e-9), except that the contacts' heat is spread over the heat nodes under
  an electromagnetic node's functions instead of going to one node (on the yardstick's coarsest mesh: 0.1 % in
  the hot spot's temperature, 1.5 % in the early voltage).
- **What it buys, and what it does not, on the yardstick's supply-held variant** (one case, with a hot spot that
  stays; not a verdict on the feature): the run costs what the current
  mesh costs, and a heat mesh four times finer along the tape takes a third to a half off the hot spot's error.
  **It does not make a coarse current mesh right:** the laws see ONE temperature per current triangle, the mean
  over it, so a hot spot narrower than a few current elements is still too cold where it decides the current's
  path (155 K in place of 170 K with five current elements along it). Refine the current mesh at the hot spot
  too. `docs/dev/QUENCH_YARDSTICK.md` section 7, `docs/dev/DECOUPLED_MESHES.md`.
- **The numbering of heat nodes:** a heat mesh of its own is numbered after all other nodes, the extra ones
  included; the model's own nodes of that region have no heat node (`node_of` is -1 there). A heater given on
  heat NODES of the model's mesh does not work for such a region: give it per triangle and use
  `Conduction.triangle_load(p_tri)` (new), which works for both.
- Not built: a heat mesh that changes during a run (adaptivity), and the law at several temperatures inside a
  current triangle.

## 0.107.0 (a racetrack winding, and the quench yardstick `benchmarks.racetrack_quench`; nothing computed changes)

- **New: `em3d.windings.racetrack_winding`**, a spiral racetrack pancake as a sheet (two straights and two half
  circles per turn, the turns one pitch apart all the way round, so the sheet's contact with itself works as for
  `spiral_winding`). Without straights it is `spiral_winding` node for node.
- **New: `benchmarks.racetrack_quench`**, a generic coil (no magnet, no conductor of anyone's: its critical
  current is a Kim law with made-up numbers) that is charged, hit by a local heater and left alone, in three
  variants. It is the yardstick for the solver programme (meshes, elements), NOT a validated quench prediction:
  there is no measurement and no other code behind it. `docs/dev/QUENCH_YARDSTICK.md`.
- **What its runs say about meshes for quench today (first-order triangles, temperature on the same mesh):**
  a hot spot needs about nine elements along its length. With five the hot spot of the supply-held variant is
  15 % low after 0.1 s, with two 35 % low, and the terminal voltage follows (7 % and 14 %). The elements across
  the tape matter little (0 to 6 %). A uniform mesh that is fine enough everywhere costs half an hour on 15 360
  triangles for 3 m of tape.
- **None of the three variants has a normal zone that travels far.** With turn-to-turn contact the current steps
  round a warm patch or leaves the spiral for the contacts; with nearly insulated turns the thinly stabilised
  tape reaches 350 K in 60 ms, before its edges have moved a few centimetres. Do not take a quench velocity from
  this case.
- The run (`docs/dev/profile_3d/racetrack_quench.py`) has no run report yet (DOCUMENTATION_STANDARD): it writes
  a CSV per step and the temperature along the tape at four times.

## 0.106.0 (`em3d.striated`: columns narrower than a filament are driven as one filament; graded columns work with transport current)

- **Fixed: `striated.edge_columns` with transport current** (0.105.0 below; reported by the cable project). A
  column narrower than a filament drove a whole-filament cell with its own local current density. Give
  `StriatedSheet` the groups:
  ```python
  cols = edge_columns(W, wf + g, 3)
  mesh, info = helical_layers(R, pitch, counts, 1, W, 0.0, ns=24, columns=cols, parallel="all")
  cells, index = cells_across(info["across"], info["across_width"], W, wf, g)
  groups = filament_groups(info["across"], info["across_width"], W, wf, g, info["station"])
  ss = StriatedSheet(model, cells, info["direction"], Kc, index=index, groups=groups)
  ```
  The cells of the triangles that stand for one filament then take the filament's mean macro current, crossing
  current, normal field and Kc profile. Two tapes at 0.8 Ic with nine graded columns: without groups the first
  step fails; with them the run converges like equal columns and its loss is within 2.4 % of theirs.
- **`edge_columns` WITHOUT `groups=` is still wrong under transport current** and nothing stops you: the run
  fails to converge after some steps (not always at once: a short probe can pass). Always pass the groups with
  a graded mesh. With one equal column per filament the groups change nothing, to the last digit.
- **What graded columns buy, and what not:** the coupling loss between filaments (0.104.0: 3 % in place of 14 %
  on ten filaments). On a ramp with transport current against the resolved model they are no better than equal
  columns (-1.9 % / +1.8 % against -0.0 % / +2.1 %, within the reference's own 2 %).
- New in the mesh info of `helical_tapes` and `helical_layers`: `station`, a number per tape and row of cells
  along it.
- **The plateau loss of 0.103.1 is NOT this edge error** (added 2026-12-08, the cable project's cycle on 0.106.0,
  its runs): with graded columns and groups the flat tops are +13 / +10 % and injection +34 % against the
  resolved model, as before (+11 to 13 %, +27 %), while the ramps improve to +0.1 to 0.2 %. The reference's own
  flat-top loss moves by 40 % between two and eight elements per filament, so it may be part of the difference.
  `docs/dev/ANISOTROPIC_SHEET.md` sections 26 and 27.

## 0.105.0 (the SCSC benchmark's groove resistance recalibrated on a converged mesh: every number of that benchmark moves)

**Read this if you compare an SCSC number with one computed up to 0.104.0.** Decided by the owner (DECISIONS D47).

- **What changed:** `benchmarks.scsc.GROOVE_SHEET_RESISTANCE` is 2.475e-3 ohm, was 2.585e-3 (-4.3 %). Nothing else.
- **Why:** it is the one calibrated number of the benchmark, set so that the model has the measured coupling time
  constant of 14 us. Up to 0.104.0 it was set on the mesh with 4 elements per filament, which is not converged:
  the time constant falls with the mesh (14.01, 13.73, 13.58 us at 4, 8, 16 per filament; 13.40 us extrapolated),
  so a user who refined the mesh moved away from the measurement. Now the EXTRAPOLATED time constant is 14.00 us
  (14.63, 14.34, 14.18 us at 4, 8, 16 per filament; the time constant goes as the inverse of the resistance, to
  four digits).
- **The default mesh of `scsc.build()` (4 per filament) is now 4.5 % ABOVE the measured time constant**, by
  construction. Say which mesh a time constant of this benchmark was computed on.
- **What moved, on the default mesh (14 112 triangles), old -> new:**

  | | up to 0.104.0 | 0.105.0 | source |
  |---|---|---|---|
  | coupling time constant, 4 per filament | 14.0 us | 14.63 us | 14 us |
  | the same, extrapolated from 4, 8, 16 | 13.40 us | 14.00 us (**calibrated**) | 14 us |
  | geometry factor, 4 per filament / extrapolated | 3.61e-5 / 3.51e-5 m^2 | the same (it does not depend on the resistance) | 3.4e-5 (+3 % extrapolated; not calibrated) |
  | loss at 65.44 Hz, 100 / 50 / 20 mT | 4.05 / 1.38 / 0.241 mJ/m | 4.09 / 1.387 / 0.243 | 4.1 / 1.29 / 0.26 (-0.2 %, +7.5 %, -6.5 %) |
  | loss at 65.44 Hz, 10 / 5 mT | 0.033 / 0.0021 mJ/m | 0.0333 / 0.00218 | 0.060 / 0.012 (-45 %, -82 %) |
  | loss at 50 mT, 13.4 / 26.6 / 112.5 / 200 Hz | 1.13 / 1.21 / 1.56 / 1.89 mJ/m | 1.135 / 1.210 / 1.582 / 1.927 | 1.08 / 1.14 / 1.49 / 1.87 (+5, +6, +6, +3 %) |
  | reference of `tests/reference/test_striated_scsc.py`, 50 mT | 1.3765e-3 J/m | 1.3871e-3 (+0.8 %) | |
  | the sheet on that case (5 columns, BDF2) | 1.3401e-3 (-2.6 %) | 1.3502e-3 (-2.7 %) | |

  The losses move by +0.2 to +2 %: the coupling part of the loss goes as the inverse of the resistance, and it
  is the smaller part at these amplitudes. All of the above were recomputed (Mac, 2026-12-08).
- **NOT recomputed, scaled:** the time constants of the samples with bridges (0.45.0, 2 elements per filament)
  go as the inverse of the resistance too: 17.5 / 15.6 / 20.4 us become 18.3 / 16.3 / 21.3 us for bridges every
  31 / 21 / 11 mm (measured 19 us each). Their geometry factors do not change.
- **NOT recomputed, and stated with the old value where they stand:** the run times and accuracies of the
  far-field studies on this cable (`PERFORMANCE.md`, `MLFMM_FARFIELD.md`: they compare solvers on the same
  model, which the constant does not touch), and the tables of `ANISOTROPIC_SHEET.md` sections 14, 23 and 25
  (ratios of sheet to resolved model: unchanged; time constants there are 4.4 % lower than they are now).
- **`striated.edge_columns` does NOT work with transport current: any column narrower than a filament fails**
  (found by the cable project on 0.104.0, its runs; three layers, five filaments of 0.4 mm period, 13.44 T).
  With the cable at its transport current Newton degrades step by step along a ramp and stops ("no convergence
  in 80 iterations"): with edge columns of a / 8 at 241 s, of a / 4 at 686 s, and of a / 2 (0.20 mm, half a
  filament) at 1275 s, near the top of the first ramp. A short probe passes and proves nothing. Without transport
  current it converges; equal columns of one filament each converge through the whole cycle.
  Probable cause, not yet reproduced here: a column narrower than a filament drives a whole-filament cell with
  its own local current density, which at the edge under transport is several times the filament's average.
  The graded columns of 0.104.0 were validated in the small-signal regime only, where nothing saturates.
  **Fixed in 0.106.0 (`groups=filament_groups(...)`).** On 0.104.0 and 0.105.0: `edge_columns` for small-signal
  coupling loss only; with transport current or near saturation, columns no narrower than a filament.

## 0.104.0 (`em3d.striated`: columns graded towards the tape's edges; the low coupling loss of 0.103.1 explained)

- **New: `striated.edge_columns(tape_width, a, interior)` and `helical_tapes(columns=...)`** (also through
  `helical_layers`): a macro mesh whose columns are a / 8, a / 4, a / 2, a wide at each edge of a tape (a: the
  filaments' period) with `interior` equal ones between.
  ```python
  cols = edge_columns(W, wf + g, 3)
  mesh, info = helical_tapes(R, pitch, ntape, 1, W, 0.0, ns=48, columns=cols)
  cells, index = cells_across(info["across"], info["across_width"], W, wf, g)
  ```
- **Why you want it: with EQUAL columns the sheet's coupling loss between filaments converges only to first
  order,** 14 % low with 5 columns across a tape of ten filaments, 7 % with 10, 4 % with 20 (SCSC cable, 0.15 mT).
  With 11 graded columns it is 2.8 % low, with 13 graded 2.1 %, for half the unknowns of 20 equal ones. The time
  constant is right to 1.5 % either way. The cause is the tape's edge: the current crossing the grooves and the
  field of the filaments' magnetisation both change over a filament or two there.
- **How to recognise that a result has this error:** a `StriatedSheet` on a mesh with equal columns
  (`helical_tapes(cf=...)` without `columns=`), read where coupling currents between filaments matter: small
  amplitudes, high frequencies, short twist pitches. Results where the filaments' own loss dominates are hardly
  touched (the SCSC cable at 50 mT: -2.6 % with five equal columns).
- **Corrected from 0.103.1:** "the coupling loss is 16 % low with five columns and 10 % with ten, not explained."
  Part of that was the reference: the resolved model with four elements per filament is not converged. With 4,
  8, 16 per filament its geometry factor is 3.548e-5, 3.514e-5, 3.493e-5 m^2 and its time constant 13.81, 13.54,
  13.40 us (limit about 3.46e-5 and 13.3 us). The numbers above are against 16 per filament.
- **The SCSC benchmark's groove resistance is calibrated on a mesh that is not converged.**
  `scsc.GROOVE_SHEET_RESISTANCE` gives the measured 14 us with four elements per filament (0.35.0) and 13.3 us
  on a converged mesh: 5 % mesh-dependence of a calibrated constant. It is NOT changed (that would move every
  number of the benchmark); say which mesh a time constant of this benchmark was computed on.
- **Whether the same edge error is behind the plateau loss of 0.103.1 (+11 to 27 %) is not shown.** The cable
  project's sheet has one equal column per filament. The test is its cycle with `columns=edge_columns(...)`.
  `docs/dev/ANISOTROPIC_SHEET.md` section 25.

## 0.103.1 (`em3d.striated`: what it is validated for, and what not; its coupling loss is 10 to 16 % low; nothing computed changes)

**Read this before you take a field, a field error or a decay from a `StriatedSheet`.** Asked by the owner on
2026-12-08, after the cable project's cycle (0.86.0 below): a plateau loss that is 11 to 27 % off is a statement
about the relaxation, and the plateaus are where field quality matters.

- **Validated:** the loss of a ramp. +0.4 to 1.0 % against the resolved model with eight elements per filament on
  three layers with transport current in a field to 13.44 T; -2.6 % on the SCSC cable at 50 mT.
- **NOT validated: the loss on a plateau.** On the plateaus of that cycle the sheet's loss is +11 to 13 % (flat
  tops) and +27 % (injection) against the resolved model. Not explained.
- **The transverse moment on those plateaus and its drift DO agree with the resolved model** (cable project,
  2026-12-08, its runs; one cable): +1.8 % at the start of the injection plateau and +1.2 % in the drift over
  7200 s (28.0 % of the start against 28.1 %); +3 to 4 % at the start of the flat tops, their drift within 1 %.
  That is within the reference's own error (its static moment is not converged at eight elements per filament).
  So the loss error does not carry over to the moment. Take `StriatedSheet.moment(periodic_axis=...)` and
  compare it with the resolved model's `moment_periodic`, never with its record "m" (half of an endless
  filament's moment: 43 to 46 % apparent error).
- **Still NOT shown:** the first minute of a relaxation (the sheet is up to 9 % slow there and has caught up by
  1000 s); the field harmonics beyond the moment (not compared); any other cable.
- **The +13 % on the first flat-top is the sheet's own error, not the reference's** (cable project, 2026-12-10,
  its runs): the resolved model's loss on that plateau is converged in its mesh (1.5009, 1.5108, 1.5116 J/m at
  2, 4, 8 elements per filament), the sheet gives 1.705 to 1.708 J/m on three meshes. On the same plateau the
  sheet's moment at the start, its drift over 2 h (0.3 %) and the drift's time course from 1 to 1000 s agree
  with the resolved model. So the currents and their relaxation are right and the DISSIPATION booked is high.
  **Explained in 0.112.1: the plateau's step pattern (see there).** Written before that: first to be checked
  is whether the sheet's own energy balance closes on the plateau (the work of
  the supply minus the change of the magnetic energy against the loss booked, macro currents and cells
  separately); if it does not, the error is in the cells' loss book and not in the model.
- **"0.6 % of the cycle" is a loss weighting and no reassurance for field quality.** The plateaus carry 0.6 % of
  the cycle's loss; for the field they are where the magnet is used.
- How to recognise that you are outside what is validated: a loss read at constant applied field and constant
  transport current; a harmonic there; a decay within its first minute; a moment or a drift on a cable other
  than three layers of that design, until it has been compared too.
- Workaround: the resolved model (every filament and groove meshed), with eight elements per filament when there
  is transport current.
- **The coupling currents between filaments, measured on the SCSC cable at 0.15 mT (new):** their time constant
  is right, 13.4 us with five macro columns across a tape against 14.0 us of the resolved model (-4 %; -2.5 % with
  one column per filament). **The coupling loss itself is 16 % low with five columns and 10 % low with ten**, at
  every frequency (one Debye curve to 0.3 %). Not the time step, the amplitude or the mesh along the tape.
  **Explained in 0.104.0** (equal columns at the tape's edges, and a reference that was not converged). Where the coupling loss between filaments is what you are after (small amplitudes, high
  frequencies), use the resolved model and `em3d.ac.frequency_response`. At 50 mT and 65 Hz, where the
  filaments' own loss dominates, the sheet is -2.6 %. `tests/reference/test_striated_scsc.py`.
- This does not explain the plateau loss: a time constant that is right to 4 % and too LITTLE coupling current
  cannot make it 11 to 27 % too high. `ANISOTROPIC_SHEET.md` sections 22 to 24.
- The references to the old research code now name its archive (github.com/bauchmann/rebco_ai_archived, private);
  github.com/bauchmann/rebco_ai is a one-way mirror of this repository (AGENTS.md).

## 0.103.0 (field derivatives of axisymmetric models off the axis: points in clusters; the axis expansion to degree 200; D45)

Asked for by a field-model session: 2283 points at order 8 on a solenoid with iron took 209 s, all of it in the
azimuthal quadrature of every band at every point.

- **Results change within the tolerance only.** Against every band by itself the expansions differ by at most
  2e-12 of an order's size on a winding with iron (4572 bands, orders 0 to 8, tol = 1e-8), and by 8e-11 of the sum
  of the terms in the unit test. `axis_expansion=False` is still the reference, and now switches off both routes.
- **More orders are reported as reached than before**, because the expansions work in the scalar potential, whose
  terms cancel less than those of the vector potential that the bands one by one use: on the same winding the
  orders 6 to 8 were reached at 76 to 86 % of the points of a line through the bore, and are at 99 %. The error
  bound is as honest as before: it is the working tolerance times (terms' size over the sum's), with the terms'
  size now taken at the point itself (the rings' and the shift's in absolute value). An order that vanishes by
  symmetry still has an infinite bound.
- **What the clusters do not take.** (1) A point with fewer than 6 neighbours within the reach of a centre: about
  0.36 of the centre's distance from the nearest band at tol = 1e-8, less at a tighter tolerance. Scattered
  points close to a winding go band by band, at the old cost. (2) Points where the nearest band is further away
  than about 0.8 of the point's radius AND the axis series does not reach (beyond about 0.7 of the axis point's
  distance): there the recurrence that makes the expansion from its two seeds per degree loses a factor
  1.2 D / r per degree, and the degree it may use shrinks with it. Inside a single winding there is no such band
  of radii (the axis series reaches 0.7 of the radius, the clusters start at 0.54 of it, at 0.62 at the tightest
  tolerance); between an inner and an outer winding there can be. `info["points_by_cluster_expansion"]` and `["points_by_axis_expansion"]` count point-axis pairs, so
  what is missing from points x axes went band by band.
- **`info["points_by_axis_expansion"]` counts more than before** (degree 200 in place of 64: to about 0.7 of the
  axis point's distance at order 8, was 0.35 to 0.4), and `info["axis_expansions"]` is the number of centres on
  the axis: points share one over a tenth of its distance from the nearest ring. Scripts that asserted the old
  count need the new one.
- **Up to 6 passes** of a relative tolerance in place of 4: a point that goes to another route in a later pass
  meets another cancellation factor and may need one more. `info["passes"]` says how many were used.
- **Not changed:** the guard and the refusals (distances are those of the bands one by one, tested equal);
  triangles, tetrahedra and segments; the tree; `far=`; the Cartesian 2D derivatives.

## 0.102.0 (field derivatives in another frame, and of an axisymmetric model at points anywhere in space)

- **New: `FieldDerivatives.rotated(Q)`.** The same field and derivatives with components and derivative axes
  along the rows of Q, one Q for all points or one per point. Exact (each order's 2 k + 1 numbers are mixed among
  themselves); against the kernels at the turned point 7e-16 (order 0) to 4e-14 (order 8). `error_bound` and
  `sum_abs` are carried over unchanged: they are per order and relative, and a rotation changes them by a factor
  of order one, not computed.
- **New: `Model2D.field_derivatives_3d(x, X, origin=, axis=)`** for the axisymmetric metric: points (n, 3) off the
  meridian plane, about any axis, in the frame of the points. This was already possible with
  `axisymmetric_sources` and `em3d.derivatives.field_derivatives` (USAGE); the method adds the iron's state and
  the uniform applied field, which the recipe left to the caller.
- **Not available:** `rotated` for the Cartesian `FieldDerivatives2D` (its multipoles turn by a phase; not asked
  for). An applied potential `aext` has no derivatives, as before.

## 0.101.1 (no magnet study is named any more; nothing computed changes)

- **Documentation only** (DECISIONS D44). The names of magnet studies that were left in the notes, in two
  docstrings and in the file names quoted from the research code are replaced by neutral descriptions. The shipped
  benchmarks keep their names. `tests/unit/data/make_materials_reference.py` now takes the research module's name
  as its second argument; the reference JSON it made is unchanged.

## 0.101.0 (six far points per triangle are the default of the 3D sheets: every 3D sheet result moves, towards the exact one)

**Read this if you compare a 3D number with one computed up to 0.100.1.** Decided by the owner (DECISIONS D42).

- **What changed:** in `Model3D` a triangle beyond the exact pair integrals is 6 quadrature points and the exact
  part ends at 2 longest edges, in the dense inductance, the compressed inductance and the field for Kc(B). Until
  0.100.1 it was one point at the centroid, exact within 4 edges (as in the research code). The option existed
  since 0.66.0 (field) and 0.73.0 (compressed inductance); the dense operator has it from this version.
- **Why:** the one-point operator is 2.4e-4 to 4.4e-4 from the inductance with every pair integrated, whatever
  `tol` says; the new default is 4e-7 to 6e-7. A strip in a field ramp up and down: the loss was 8.3e-4 HIGH
  and is now 4e-8 from the all-pairs result (dense; -1.2e-6 compressed at its tolerance of 1e-5).
- **How far results move:** up to about 1e-3. On a stack of four tapes with Kc(B) (20 480 triangles, compressed)
  the loss of a ramp moves by -4.9e-4.
- **To reproduce an old number:** `Model3D(..., far_points=1)`. It sets `near_factor` back to 4. The tests that
  compare with the research code do that.
- **It costs less, not more:** on that stack the set-up takes 2.3 s where it took 6.8 s, the operator 142 MB
  where it took 247 MB (146 near pairs per triangle against 637), the field's near part 68 MB against 262 MB,
  the run 36 s against 39 s with 1207 GMRES iterations against 1255. The dense operator of 4608 triangles builds
  in 0.18 s against 0.39 s.
- **Not changed:** models with `volume=` (the mixed operators keep one point), `VolumeModel`, the iron, 2D.
  `operators.laplace_dense` and `SheetField` called directly keep their own defaults (one point).
- Where memory is the limit, `near_factor=1.0` (5e-5 to 1.2e-4, a tenth of the old near pairs) is still better
  than the old default. `field=dict(far_points=1)` keeps four edges for the field alone.
- The needle far field (`compress=dict(needle_far=)`) now has 0.54 of the default's near pairs on the test's
  stack, where it had a third: the default came down to it.

Also in this version (DECISIONS D43): the names of unpublished studies are replaced by neutral descriptions in the
documentation; the cluster section says that every user submits under their own account with their own job box,
and no box is a default in any script (a job learns its box as `$REBCO_JOB_BOX`); `THIRD_PARTY.md` lists the HTS14
benchmark's B-H table and the reference values taken from FiQuS and GetDP runs; `CLAUDE.md` opens by sending
users of the package to `AGENTS.md`.

## 0.100.1 (an entry point for agents, examples that are tests, and what two fresh agents tripped over)

`AGENTS.md` at the root is now the entry point for anyone, person or LLM agent, who uses the package: install,
two examples that run as written (`examples/quickstart_2d.py`, `quickstart_3d.py`), a map from task to page, the
rules that cannot be missed. `llms.txt` is the same index in short form. A test runs the examples, checks that
`AGENTS.md` shows them verbatim, that every import written in the user documentation resolves, and that the
documents name the installed version (`tests/unit/test_docs_examples.py`).

Two agents that had never seen the repository were given a clone and a task each (a tape in an AC field with a
transport current; a pancake with an iron plate, and a piece of tape in 3D). Both finished without an error. What
they tripped over, and what was done:

- **Fixed: a 2D run report said "implicit Euler" for every run**, also for the default BDF2
  (`solver.time_integration`), beside `stepping.scheme = "bdf2"` in the same report. It now names the scheme that ran.
- **A uniform mesh across a tape's width loses a partial-penetration loss in 3D:** 12 uniform cells across a 4 mm
  tape were 25 % low at 21 mT, 24 cells 7 % low; nothing warns. The 3D example and `USAGE.md` now grade the mesh
  across (`graded_nodes(w, w / 64, 1.4) - w / 2`). `rect_mesh` has no `grade` argument of its own.
- **Brandt's strip formula is not a tight check of a power-law result:** n = 25 to 30 gives up to about 10 % more
  loss; the first example's agreement to 0.03 % is particular to its amplitude. Said in `AGENTS.md`.
- **Now documented:** the criterion `Ec = 1e-4 V/m`; the keys of a record (`help(Model2D.run)`, a table in
  `AGENTS.md`); that a field and a transport current can be applied together, with a uniform grid and no `dI_max`
  for AC; that a flat sheet in 3D answers only to the normal field; that `disc_mesh` is Cartesian;
  `IronMesh(p, tri, iface, dir_nodes)` with its real argument names; one report per run.
- **Open: no mesh helper for iron that touches the axis** (a solid plate, a plug). The agent built the arrays by
  hand from `axi_ball_mesh`'s source. `USAGE.md` says what to pass.
- **Open: this file is 3300 lines** and has no index by solver; both agents searched it by word and found little
  that applied to them. With an applied field the energy balance has no trapezoid book of the field's work in 2D
  (`Wext` is the rectangle book): the check there is the magnetisation loop.
- **Open: `Iron.__init__`, `IronMesh.__init__` and `PowerLaw.__init__` have no docstring of their own**; the
  arguments are in the class docstrings, not all of them with units.

## 0.100.0 (the iron's set-up for sheets that are only sources: 13 times shorter on a solenoid in its yoke)

A field-model session (a detector solenoid with iron) measured on 0.98.0 that a source-only model (0.97.0) of its solenoid sets up in 81 s where
the full model took 285 s, with the same results; that the 81 s were all the iron's `attach`; and, of the rest of
its run, 82 s for the iron's solve, 25 s for `field_derivatives` and 24 s for `field_at` at 170 000 points.

- **Fixed:** `Iron.attach` no longer builds the iron's reaction ON the sheet elements (`Rq`, `RA`: the element
  integrals of its potential; `Gq`, `GA`: its field at the element centres) for `Model2D(source_only=True)`.
  They are what the sheets' own equations need of the iron, a source has no equations, and they were 92 % of
  the attach: 40.8 s -> 3.2 s on a mock (8448 sheet elements, 596 interface edges; 37.7 s of the 40.8 were these
  two builds). `iron_state`, `field_at`, `psi_at`, `field_derivatives` and the harmonics never used them and
  return the same numbers bit for bit. `Iron.B_sheets` and `Ar_sheets` build them when first asked.
- A model that solves for its sheet currents is unchanged: it needs the matrices and builds them in `attach` as
  before.
- What is left of the set-up is the boundary-element matrices of the iron on itself (edges x edges) and the
  sheets' potential at the edge midpoints (edges x elements), by numpy on one thread: 3.2 s on the mock.
- Not changed: the iron's nonlinear solve.
- **Two products of one compressed operator are not bit-identical on x86.** `PointHMatrix.apply` called twice on
  the CPU gave two results in the pipeline of this version's first commit; a unit test that had asserted equality
  since 0.55.0 failed there for the first time. It now asserts rounding (1e-12 of the largest value). This is the
  product-level face of the x86 run-to-run spread recorded with 0.99.0 (up to 5.9e-7 on a whole run); its cause,
  the order in which the threads' partial sums are added, is not yet pinned down or fixed.
- The version after 0.99.0 is 0.100.0, not 1.0.0: the minor number counts on, and no 1.0 has been declared.

## 0.99.0 (the field for Kc(B) on the GPU: 10-71x faster alone, the stack run 1.76x faster than 0.93.0's GPU path)

- **With `compress=dict(device="gpu")`, `SheetField.at_centroids` (Kc(B)) now runs on the GPU by default**
  (`em3d.field_gpu`, four fused CUDA kernels). `field=dict(device=None)` keeps it on the CPU, and
  `field=dict(device="gpu")` puts it there without a compressed operator on the GPU.
- Measured on an lxplus H100 NVL node against its 8 cores (`PERFORMANCE.md` "SheetField on the GPU"):
  - the field alone: 18 against 1.7 ms at 5184 triangles of a stack, 1262 against 17.7 ms at 102 400;
  - the stack (`time_stack.py N=8 nu=20 nz=20`, 6400 triangles): 21.0 s against 37.0 s for the 0.93.0 GPU path and
    64.1 s on the CPU, with the same loss and Newton, GMRES and field-evaluation counts.
- **Accuracy.** The GPU's walk makes the CPU walk's decisions, so B agrees to rounding (2e-15 to 6e-15) on the strip
  and on small stacks. Where an opening test sits on its threshold, the GPU and the CPU decide it differently: up to
  1.3e-5 of the largest field on stacks of 9e3 to 1e5 triangles. The CPU field itself moves by 2.4e-5 when θ
  changes by one part in 1e12, so this is the tree's own reproducibility at θ = 0.1, not an error of the GPU.
  Float32 was not tried.
- **Size gate:** below `field.FIELD_GPU_MIN` (4000 triangles) the field stays on the CPU, and the field's
  `device_note` says so. `field=dict(gpu_min=...)` changes it.
- **`at_points` stays on the CPU** (field maps, harmonics, the iron's boundary points).
- **On x86_64 (lxplus, 8 threads) a CPU run is not reproducible to the last digits from one run to the next.** On a
  small Kim run, two runs of the same case in one process differed by up to 5.9e-7 in the loss and by 1 GMRES
  iteration. A GPU run, or the host version of the GPU walk (`device="batched"`, a test path), differs from a CPU run
  by about the same: 7.8e-8 to 5.6e-7. On ARM the CPU and batched runs are the same to the bit. Compare runs to a
  few 1e-7, not closer.
- The CPU path is unchanged.
## 0.98.0 (the axisymmetric iron's reaction in `Model2D.field_at` is compiled: 37 times faster on a map)

A field-model session (a detector solenoid with iron) measured on 0.89.0 that the iron's reaction was 99.9 % of `field_at` in the
axisymmetric metric: 47.9 s for 3478 points beside 1540 interface edges, 13.7 ms per point, on one core.

- **Fixed:** `kernels.pointsum2d.iron_axi_field`, used by `field_at`. The single layer goes through the compiled
  sum the sheets use; the double layer is summed compiled and in threads for every point and edge further apart
  than 2.5 edge lengths, and by the old accurate routine (`ring.dl_linear_axi`) for the pairs that are closer.
  On a mock of a detector magnet's yoke (2606 points, 316 interface edges): 0.17 s against 5.6 to 6.6 s, the
  same field to 6e-10 of its largest value, points on the axis and next to the iron included.
- **The two routes differ by up to 1.4e-9 relative, and the old one is the less exact:** its field moves by
  9e-10 with its own internal difference step. A field map (`FieldMap`, still by the matrices) and `field_at`
  therefore agree to 1e-8 where they agreed to 1e-9; the test that compares them says so.
- **On the model that reported it (that session's numbers):** a field map of 29 763 points in one
  `field_at` call beside 1540 interface edges takes 8.1 s, where it took about 7 minutes on 0.89.0: 0.27 ms per
  point against about 14. The map agrees with 0.89.0 to the last digit it prints (1e-8 T). Of its whole run of
  101 s, 41 s are now the iron's set-up and 22 s four nonlinear solves, neither of which is changed.
- `Iron.B_points` is unchanged (the aperture's harmonics use it), and so is `psi_at`, which still forms its
  matrices.
- Not changed: the iron's set-up (38 s for 1540 interface edges in that session's model) and its nonlinear solve.
- Tried on the way and not kept (0.92.0): the old sum in threads, 2.4 times slower.

## 0.97.0 (`Model2D(source_only=True)`: a coil as a prescribed-current source, without an inductance matrix or a law)

Asked for by two field-model sessions (detector solenoids with iron, on 0.80.0 and 0.89.0): a magnet whose
currents are only prescribed still needed a conductor law that was never evaluated, and its set-up assembled
the inductance matrix, which no field query uses (285 s of a set-up at 10 920 axisymmetric elements even with
`compress=`; the dense path did not finish).

- **New:** `Model2D(sheets, groups, metric=..., iron=..., source_only=True)`, with `Sheet(p1, p2, None, group)`.
  No inductance matrix and no self-field operators are built. `x = model.uniform_state(I_circuits)` is the
  state of uniform current density (a group's current shared equally among its sheets); then `iron_state`,
  `field_at`, `psi_at`, `harmonics`, `field_derivatives` and `FieldMap` as on any model.
- **The same numbers as the full model**, exactly (the two share all code after the constructor; tested with
  `array_equal` in both metrics, with iron).
- `run`, `step`, `run_circuit` and the other steppers raise on such a model. `energy` and `inductance_uniform`
  need the matrix too and fail with a less helpful message (`None` has no product).
- **What is left of the set-up is the iron's:** on a test with 2400 elements beside a small yoke, 2.1 s against
  4.6 s; the iron's attach grows with sheets times interface edges and is not changed.
- `uniform_state` is also the public way to what `benchmarks.hts14.uniform_state` did for that benchmark.
- Not done of the same requests: a thick winding as one object (it is still sheets), the iron's reaction in
  `field_at` by compiled kernels, the field at points inside the iron, a mesh of touching iron rectangles.

## 0.96.0 (the refusal near a source per element: whole conductors are not guarded; D41)

- **A sheet of one element in `Model2D` is no longer guarded**, in both metrics: a winding given turn by turn now
  returns every order near its turns where it returned NaN before. A model that meshes each turn into a single
  element although the turn's current is NOT uniform across it (a coarse mesh of a screening-current problem) gets
  the high orders of that coarse mesh without warning: mesh such a turn into several elements, or pass `guard=`.
- **`near` now ignores unguarded elements**; it is infinite when every source is unguarded. `dmin` is unchanged.
- Just above an unguarded band the high orders are still reported as not reached where they cannot be had (D35).
## 0.95.0 (`em3d.striated` on a large compressed model: a coarser field tree inside GMRES, CHOLMOD for its preconditioner)

The cable project ran the sheet on its full cable (132 tapes in 21 layers, 42 240 triangles, 17 027 unknowns,
toolkit 0.91.0): it fits in 7.8 GB, and one step took 2113 s. Its profile: the field at the centroids, needed
in every GMRES product, 38 %; the preconditioner's triangular solves 29 % and its factorisation 20 %; the
inductance products 12 %.

- **The field inside the Krylov products uses a coarser tree** (`ss.krylov["theta"]`, 0.4; the residual keeps
  the model's 0.1). On a mock of such a model (80 640 triangles) one evaluation takes 0.21 s instead of 3.5 s
  and is 9e-3 off, which is enough for the action of a Jacobian. On the test tape: the same loss to 3e-10, 102
  Newton iterations against 94, 662 GMRES against 603. `ss.krylov["theta"] = None` restores the old behaviour.
- **The preconditioner is factorised by CHOLMOD where it is installed and the matrix is positive definite**
  (`pip install rebco_ai[cholmod]`; SuperLU otherwise, as before). The same results and counts on the test tape;
  `ss.stats["factor_kind"]` says which was used. Not timed on the cable.
- **Not addressed, and the larger part:** the preconditioner's pattern. The layers are 50 um apart and a macro
  triangle is 0.4 by 0.6 mm, so every layer is "near" and its matrix has 1085 entries per row at 21 layers;
  `Model3D(compress=dict(pc_factor=0.5))` shrinks it and has not been tried there. The GMRES count per Newton
  system grows from 18 on 3 layers to 42 on 21.
- **Measured on the cable by the cable project (its numbers; one step of the full cable, 42 240 triangles, 17 027
  unknowns, six threads on a shared laptop):**

  | | 0.91.0 | 0.95.0 | 0.95.0 with `compress=dict(pc_factor=0.5)` |
  |---|---|---|---|
  | the step | 2113 s | 241 s | **116 s** |
  | Newton / GMRES | 8 / 337 | 8 / 350 | 8 / 385 |
  | factorisation | SuperLU, 2 x 206 s | CHOLMOD, 85 s | CHOLMOD, 7.9 s |
  | one solve | 0.90 s | 0.063 s | 0.017 s |
  | one field evaluation | 2.26 s | 0.205 s | 0.182 s |
  | peak footprint | 7.8 GB | 6.7 GB | 3.6 GB |

  The loss after the step is the same in the last two to 3e-15 and within 5e-8 of 0.91.0. **So on a cable use
  `pc_factor=0.5`.** What is left of the 116 s: the field at the centroids, 62 %.

## 0.94.0 (`BHCurve(B, H, pack=)`)

- **The lamination packing factor can be given with a curve from arrays.** Until now only `BHCurve.from_file(fname,
  pack=)` took it: a curve given as arrays had to fold `pack B + (1 - pack) mu0 H` in by hand and set `.pack` itself,
  or the run report said `packing_factor = 1.0` for a packed curve. `docs/user/USAGE.md` already showed
  `BHCurve(B, H, pack=0.985)`, which raised a `TypeError`. Both routes now go through the constructor and give the
  same curve; a packing factor outside (0, 1] is refused.

## 0.93.0 (device="gpu": vectors resident on the GPU, a fused GPU product; SCSC 1.6x faster than the CPU, TEAM 7 2.6x faster than before)

- **`compress=dict(device="gpu")` now keeps the vectors on the GPU** through a whole product and through the flexible
  GMRES: `Model3D` with sheets (Newton-Krylov), `VolumeModel` (time and frequency domain). Until now only the far
  field ran there and each product's vector went there and back. Only the preconditioner's solve runs on the host.
- **The GPU's H-matrix product is two fused CUDA kernels** (`linalg.hmat_gpu`; float32 factors kept). The batched
  product before it cost 15-60 ms per product whatever the size (hundreds of launches), so below about 1e5 points the
  GPU was slower than the CPU: the SCSC cable took 312 s on the GPU against 163 s on the CPU. Now 102 s.
  `compress=dict(gpu_kernel="batched")` restores the old kernel; `resident=False` the old far-field-only path.
- Measured on lxplus GPU nodes, same node per comparison (`PERFORMANCE.md` "Vectors resident on the GPU"):
  - SCSC (14 112 triangles): CPU 163 s, old GPU path 312 s, now 102 s.
  - TEAM 7 h4 (89 886 unknowns), one period: old GPU path 434.9 s, now 170.0 s.
  - Loss, powers and Newton/GMRES counts are identical to every printed digit (10-11).
  - The sums of the fused kernel are atomic: the last bit of a product can differ between runs.
- **Size gate:** below `linalg.device.GPU_MIN_POINTS` (4000 triangles or tetrahedra) `device="gpu"` runs on the CPU
  and does not need cupy; the model's `device_note` says so. `compress=dict(gpu_min=...)` changes the threshold.
- **Not resident (still the old path or the CPU):**
  - the preconditioner's sparse triangular solves: now the largest part, **42 % of TEAM 7's run** (24 % before the
    fused kernel) and 41 % of SCSC's;
  - `MixedCompressed` (sheets with a volume conductor): far field only, as before;
  - the MLFMM far field (`far="mlfmm"`): through the host;
  - `SheetField` (Kc(B)) and the conductor law: CPU (the field moved to the GPU in 0.99.0).
- The CPU path is unchanged.

## 0.92.0 (`IronMesh.merge`; requests from a field-model session recorded)

- New: `em2d.iron.IronMesh.merge([piece, piece, ...], regions=None | "piece")` joins the meshes of yoke pieces
  that do not touch (each from `axi_torus_mesh`, say) into one. Pieces with `cut=` are refused; pieces that share
  nodes or edges are not detected and give a wrong interface.
- **Asked for by a field-model session on 0.80.0 and NOT done yet** (ROADMAP, "Requests of 2026-11-30"):
  a documented prescribed-current source without a conductor law; the iron's reaction in `field_at` by a tree
  and in threads (it measured 7 to 22 ms per point with iron in the axisymmetric metric on 0.80.0; the sheets'
  part of `field_at` is a compiled parallel sum since 0.83.0, the iron's part is as it was); the field at points
  that may lie inside the iron.
- What exists for the first of these today: any law will do for a current that is only prescribed
  (`Ohmic(1e-12)` is what the tests use), and `model.Uinc @ currents` is the state of uniform current per group.

## 0.91.0 (Project-Rat's MLFMM in process: `ext/rat`, the pipe as fallback)

- **What was slow, in every version with `far="mlfmm"`:** each far-field product wrote n_img x M x 3 float64 to a
  pipe to a separate RAT process, after stacking the image copies in Python, and read M x 3 back: 168 MB per
  product at 1e6 points and 7 images. Now the extension `ext/rat` holds RAT in the Python process and makes the
  copies in C++: the product 1.6 to 3.2 times faster at 1e5 to 1e6 points, the same results (PERFORMANCE.md,
  "RAT in process").
- **How to get it:** only on lxplus: `with_rat.py ARCHIVE --ext ext/rat CMD` builds it (about a minute) and sets
  LD_LIBRARY_PATH and PYTHONPATH. Without it nothing changes: `backend="auto"` uses the pipe; `backend="ext"`
  raises; `REBCO_RAT_BACKEND=pipe|ext` overrides `auto`. `info()["backend"]` says which ran.
- **One precision per process.** fp32 and fp64 RAT have the same library name; after one precision has loaded,
  an operator of the other uses the pipe. Mixing them in one process is slower, not wrong.
- **More memory in the process:** RAT's host side, 1.1 GB at 1e6 points, 2.2 GB with 7 images, is now counted in
  the solver's own resident memory instead of a subprocess's.
- **RAT archives up to 2026-11-29 name the build node's path** in Armadillo's CMake config; `build.sh` rewrites it.
  RAT's licence notices are not in those archives (`rat_build.sh` adds them from the next build on).
## 0.90.0 (CHOLMOD for sparse symmetric positive definite factorisations, where installed; D40)

- **Optional:** `pip install rebco_ai[cholmod]` (cholespy, BSD; bundles CHOLMOD, LGPL). Without it nothing changes.
  `REBCO_AI_CHOLMOD=off` switches it off where installed.
- **Where:** `linalg.factor.factorize(..., spd=True, cholmod=True)` on the sparse route (where the dense LAPACK route
  does not apply): the volume conductor's preconditioner (`VolumeModel`, `_spd_factor`), the 3D iron's FEM tangent,
  and the two symmetric factorisations of the heat conduction (`thermal.fem`). Only for a real matrix checked
  symmetric; if CHOLMOD finds it not positive definite, the caller's SuperLU as before.
- **Not** for the 3D sheet model's near preconditioner, whose refactorisation schedule counts the factor's work
  (`factor_work`), which cholespy does not expose: it keeps dense LAPACK or SuperLU.
- **Measured** (lxplus, 8 cores, job `20261130_101025_cholmod_team7_iron_fd761c`, both in one job): TEAM 7 h4 (89 886
  unknowns) frequency solves 63.9 -> 50.8 s at 50 Hz and 88.7 -> 79.3 s at 200 Hz, results identical to 1e-14; the
  3D iron benchmark (`time_iron.py h=8`, 153 000 tets) set-up 98.5 -> 83.0 s, nonlinear solve 153 -> 135 s, the
  same Newton count and residual. A modest gain: the factorisation is a minority of these solves. On a 3D Laplacian
  of 216 000 unknowns (Mac) 52 s against 225 s for the factorisation and 82 ms against 3.7 s per solve.

## 0.89.0 (the volume near field integrated once per pair, by a rule graded by distance: set-up 2.2x faster on TEAM 7)

- **What changed.** `VolumeInductance` and the dense `VolumeModel` integrated each near pair of tetrahedra twice with
  the exact inner potential at 27 points and averaged. Now each pair once (`volume.pair_values`): pairs that touch keep
  that rule (same values to 1e-14); pairs apart are integrated Gauss-Gauss with 64 x 64 points (27 x 27, 14 x 14
  further than about one size). TEAM 7 h4: pair integrals 123 -> 48 s, set-up 225 -> 104 s, run 386 -> 250 s on 8
  cores (`docs/dev/PERFORMANCE.md`, "Volume near field: one evaluation per pair, graded by distance").
- **Accuracy change.** Entries of pairs apart move by up to 4e-4 (rms 3e-6) against the old values, because the old
  27-point rule was itself 1e-5 to 2e-4 off there; the new one is 5-20x nearer the exact integrals (measured against
  216 points). The product L x moves by 2-7e-7 for physical currents (a fiftieth of the far field's tolerance 1e-5),
  1-2e-5 for random vectors. TEAM 7: power, Bz on the lines and |J|max move by at most 9e-8; GMRES counts unchanged.
- **Unchanged:** the touching pairs, which carry the near field's largest error (3e-4 to 7e-4 per entry on TEAM 7, the
  same before and after), and `em3d.mixed`'s volume pairs (still `pair_integrals_image`, both orders).
- **To compare with the old rule:** `VolumeModel(..., near_rule="uniform")` or `compress=dict(near_rule="uniform")`.

## 0.88.0 (2D compressed operators: compiled ACA and one H-matrix for all image terms; set-up 4x faster)

- **2D `compress=` builds M, Bxo and Byo with compiled entries and a compiled, threaded ACA, ONE H-matrix per
  operator holding every image term** (`em2d.hmat2d`; engine "compiled", the default for the Cartesian and
  axisymmetric metrics). On the block coil at 15 200 unknowns (lxplus, 8 CPUs): set-up 84.9 -> 19.6 s, the three
  operators 59 -> 7 s, 4 times fewer H-matrix products, run 69 -> 60 s (`PERFORMANCE.md` "Compiled 2D ACA").
  `compress=dict(engine="python")` restores the old path (one per image term); a metric of one's own takes it.
- **Results move within the compression tolerance, towards the dense result**: Q by 1.2e-6 and b3 by 2e-7 on that
  run, same Newton and GMRES counts. Where the dense path fits (4560 unknowns), the old path was 6e-5 from the dense
  Q, the new one 3e-6: the tolerance now applies to the sum over the images, not to each (cancelling) term.
- **The near part of M changed**: on every pair of clusters near under ANY image it holds the whole sum over the
  images (before, a pair near only in an image lacked its direct term, and vice versa). Its diagonal, which scales
  the Newton system, is now exact; before it missed the image terms of elements far from their mirror (by up to
  45 % on the block coil). `compress=dict(pc="near")` therefore factorises a slightly different (better) matrix.
- **`log2d.seg_seg` (the dense path's closed form) loses (d/L)^2 eps on distant pairs**: 2e-12 relative at 100
  element lengths, 3e-10 at 1000. Harmless to a dense solve; fatal to compressing a sum of odd images, whose
  terms cancel. The compiled entries integrate pairs beyond 2 lengths by Gauss; the dense path still has it.
- `CompressedM.info()` has `images` (the image count); `image_terms` is now the number of H-matrices (1).
- Peak memory of the set-up 5-9 % higher (numba compilation); the HODLR (`pc="hlu"`) compression, 20 s, is now
  most of the set-up, and its axisymmetric blocks still come from the numpy kernels.

## 0.87.0 (H-matrix set-up compiled: 2.9-4.7x faster at 8 threads, the same operator bit for bit)

- **`PointHMatrix` set-up** (3D sheets, volume conductor) no longer does its bookkeeping in Python: the block
  partition is compiled and all blocks are compressed in one `prange` per batch. On an lxplus node at 8 threads:
  1e4 points 1.18 -> 0.25 s, 1e5 12.9 -> 4.5 s, 3e5 52.5 -> 15.2 s; on one thread 1.2-1.4x (ACA itself is the rest).
  The stored operator is identical bit for bit (blocks, ranks, factors), so results do not change at all.
  `PERFORMANCE.md` "H-matrix set-up", job `20261130_095827_hmat_setup_r7_30c681`.
- **Iron BEM** (`Iron3D(bem="hmat")`): the same change, 1.0-1.4x (its kernel dominates); identical operator.
- **Set-up threads now obey `threads=`** for the near blocks too: they were filled on all of numba's threads
  whatever `threads=` said. A run with `threads=1` is now single-threaded throughout.
- The set-up holds a workspace of up to 1 GB (`linalg.hmat.SETUP_WORKSPACE_BYTES`) while it compresses; it no
  longer holds a float64 copy of all factors before the cast to float32, so the peak is lower on large operators.

## 0.86.0 (`em3d.striated`: transport current on helical tapes was wrong by a mesh-direction error; fixed)

- **Wrong in 0.70.0 to 0.85.0, on helical tapes with transport current:** the filaments' direction per triangle
  was taken as given (the helix's tangent at the centroid), half a degree off the mesh line along which a flat
  triangle carries its current. Up to 1 % of the transport current counted as crossing the grooves and paid
  their resistance: the loss with transport was 10 times too large on the cable project's three layers and 650
  times on a small case without field. **Runs without transport current were not affected** (the SCSC cable,
  case D without transport), nor were straight tapes.
- **Fixed:** `StriatedSheet` snaps the direction to the mesh line (`striated.filament_direction`, `snap=True` by
  default). Two helical layers with a field and 0.6 Ic: +2.1 % against the resolved model with eight elements per
  filament (`tests/reference/test_striated_scsc.py`).
- **A warning for references, measured on that case:** a RESOLVED model with two elements per filament has 18 %
  too little loss when there is transport current (1 % without). Check the resolution of a reference before
  judging the sheet against it.
- Still weak: transport current with no field (a tiny loss, 1.7 times the resolved one's; 8 to 25 % high on a
  straight endless tape). `ANISOTROPIC_SHEET.md` sections 16 and 18.
- **Over a whole cycle (added 2026-12-07, runs of the cable project):** three layers with transport current in
  a field to 13.44 T, two ramps up and down: the sheet is within 1.0 % of the resolved model with eight elements
  per filament on every ramp and on the settled cycle. Against TWO per filament it looks 9 to 10 % high on the
  later ramps: that reference is 8.5 to 9.5 % low there. On the plateaus the sheet is 11 to 27 % high: see
  0.103.1 for what that means. `ANISOTROPIC_SHEET.md` section 21.

## 0.85.0 (trees for `at_points`, the volume conductor's field and the iron's field operator; small accuracy changes)

Three paths that were direct sums or a dense map now sum fixed points with a tree (`em3d.field.PointTree`, moments
to third order). Each keeps its old path as the reference. Where the new default applies, results change by the
tree's error, measured as the largest error over the largest field (PERFORMANCE.md, jobs
`20261130_093357_r3-field-trees-o3_29cd60` and `20261130_085523_r3-field-trees_b48816`):

- **`SheetField.at_points`** (`Model3D.field_at`, and `iron_source`, the sheets' field on the iron), default
  `method="auto"`: the tree where points x 7-point sources exceed 2e7, the direct sum below, so small cases are
  unchanged. `points_theta` = 0.05 is 1.4e-8 to 4.3e-8 of the direct sum on the test sheets (images, a close pair,
  periodic), 0.8e-7 to 5e-7 on 16-tape stacks with random currents. `points_theta=0.1`: 5e-6 to 1.4e-5 at 1.7 to 2.8
  times the speed. The direct sum itself is good to 2e-9 of the exact field.
  At points 1e-6 off a sheet both sums cancel a point term 1e12 times the field and are 1.3e-6 to 5e-6 off the
  exact field there (the tree no worse than the direct sum); keep points off the sheets, as the method says.
  Speed: 4 to 5 times the direct sum on 77 000 to 96 000 triangles, 16 to 76 on 5 000 to 20 000; not the 40 of
  `at_centroids`, which works at 2e-4. `method="direct"` gives the old values.
- **The volume conductor's field in `Model3D`** (`volume_field = "auto"`, Kc(B) at the sheets' centroids and
  `field_at`): `TetField` above 1e6 point-tetrahedron pairs, `tet3d.field` (exact) below. 8 points per tetrahedron
  beyond 4 longest edges, exact within, theta 0.05: 1.9e-7 to 3.6e-7. Speed: 21 to 26 times. `volume_field =
  "direct"` gives the old values. `VolumeModel.field_at` is unchanged (still the exact direct sum).
- **`Iron3D.field_operator(method="auto")`, which `Model3D` now takes**: the dense operator up to `max_bytes`
  (8 GB) as before, so every case that ran before runs unchanged; above it, where the operator used to be refused
  with a `MemoryError`, `IronFieldTree` (the dense operator's own 7-point dipoles and charges in a tree, the exact
  single layer within 2 edges, theta 0.05): 2.9e-9 to 1.3e-8 of the float64 dense operator on a ball and on
  half and quarter bricks with mirrors, 2.3e-8 to 1.6e-6 on slabs of 4 000 to 34 000 boundary triangles with points
  1 to 5 mm above, where the float32 dense operator is 6.4e-7 to 1.6e-5 off. Each product costs 7 to 30 dense
  products (21 s at 1e5 points and 8e4 boundary triangles), which is why it is not taken where the dense one fits.
- Not done: the tree is a Barnes-Hut walk per target. At 1e-7 accuracy near a dense stack it opens nearly every
  cell, which is why `at_points` gains only 4 to 5 there; a dual-tree or FMM evaluation would be the next step.
## 0.84.0 (the near-field preconditioners factorise dense where the matrix is dense enough: the 8-tape stack 1.7-2.3x faster)

- **What changed.** Until now every near-field preconditioner (`Model3D(compress=...)`, `VolumeModel`, `em3d.ac`,
  `em3d.striated`, `Model2D(compress=...)`) was factorised by SuperLU, on one thread. Those matrices are often a
  quarter dense (23 % of n^2 on an 8-tape stack, filled to 57 % by SuperLU), where SuperLU is ten times slower than
  LAPACK. `linalg.factor.factorize` now takes the dense route when nnz >= 5 % of n^2 (or n <= 200): Cholesky where
  the matrix is SPD, LU otherwise, and from the fifth solve on its explicit inverse (one threaded matrix-vector product
  per GMRES iteration). On the stack: 0.2 s instead of 1.25 s per factorisation, 0.45 ms instead of 4-5 ms per solve,
  the run 47.5 s instead of 82-110 s on 8 cores (`docs/dev/PERFORMANCE.md`, "Dense factorisation of the near field").
- **Memory: the dense factor holds n^2 doubles.** It is used only up to `DENSE_BYTES` = 1 GB, i.e. **n <= 11 180
  unknowns**; above that SuperLU as before, whatever the density. 3047 unknowns: 74 MB; 8000: 512 MB. While the factor
  is made, a model with a potential (or any non-SPD matrix with `spd=True`) briefly holds a second n^2 copy. Lower it
  with `rebco_ai.linalg.factor.DENSE_BYTES = ...` if memory is short.
- **Iteration counts change a little.** The two routes solve the same system to 2e-12, but the preconditioner's
  refresh model (`krylov_compressed["patience"]`) counts the dense route's BLAS-3 multiply-adds at 1/16
  (`linalg.factor.BLAS3_WEIGHT`), so a run may refactorise at other steps: on the stack 20 factorisations against 23,
  2405 GMRES against 2517, 340 Newton against 346; the loss per cycle moved by 2.6e-4 (a run with Kc(B) fallbacks,
  whose Newton path is not unique). In the unit tests (`-k 'em3d or volume or iron or compress or em2d'`) 208 runs give
  identical counts and 6 differ, all with the same Newton count; GMRES by 1-4 iterations, and once 285 against 298
  with one factorisation more.
- **To compare with the old route:** `REBCO_AI_DENSE_FACTOR=off` (environment); `on` forces the dense route wherever
  it fits in `DENSE_BYTES`.
- **Unchanged:** the FEM matrices (3D and 2D iron, heat conduction; 0.2-2 % dense) and large volume conductors
  (TEAM 7 h4, 89 886 unknowns, 1.6e-4) stay on SuperLU, serial. A supernodal threaded factoriser would speed those up;
  none is a dependency yet.
## 0.83.0 (2D fields at points and field maps: compiled, parallel, no matrix)

- **`FieldMap`, `Model2D.field_at` and `psi_at` are compiled direct sums over numba's threads** (`kernels.pointsum2d`)
  and no longer form a points x elements matrix: 7 to 18x faster on 8 cores than 0.78 (PERFORMANCE.md, "Fields at
  points and field maps in 2D"), results equal to 1e-13 relative. Set the threads with `NUMBA_NUM_THREADS`; on a
  shared machine give it the cores you may use.
- **The map's `budget` scales with the threads**: 3e8 kernel evaluations per thread (Cartesian), 3e7
  (axisymmetric); until 0.78 a fixed 2e8 and 5e6. Maps of large models therefore come out finer than before at
  the same `n_max`; pass `budget=` to keep the old grid. `budget_axi_iron` is unchanged: the axisymmetric iron's
  reaction is still a matrix.
- **`field_at` works in the Cartesian metric** and returns (Bx, By) (until 0.78 it raised `NotImplementedError`).
  `bz_axis` stays axisymmetric only.
- A point exactly on a Gauss node of a band (its midpoint at an odd order) gives NaN in the axisymmetric field,
  as the old matrices did; any value ON a band is the side average at best.
- At 1e5 points x 1e5 elements the direct sum takes minutes; a 2D FMM is not built.
## 0.82.0 (H-matrix products 3-4x faster; threads by default in 2D and up to the physical cores in 3D; float32 far-field factors, D40)

- **The H-matrix product kernel is rewritten for throughput** (`linalg.hmat`; every compressed operator: 3D sheets,
  volume conductor, iron BEM, 2D `compress=`). Same result to 2e-15 relative; timings in `PERFORMANCE.md`
  "H-matrix product kernel": 3.0-4.0x on an lxplus node at 1e4-1e5 points, 1 and 3 columns, 1-8 threads; a 2D
  compressed run at 15 200 unknowns 2.4x faster with the new thread default. Nothing to change in a script.
- **Thread defaults changed.** 3D: the cap of 8 threads is gone; the default is `linalg.threads.default_threads()`,
  numba's thread count capped by the physical performance cores (18 on an M5 Max, the job's CPUs on the cluster,
  where the worker sets `NUMBA_NUM_THREADS`). 2D: `compress=` H-matrices and the `pc="hlu"` compression used 1
  thread by default and now use the same default. Any product below `linalg.hmat.PAR_MIN_ENTRIES` (2e6 stored
  entries times columns) still runs serially, so the 2-vCPU-container trap of 0.14.0 stays closed; on such a
  container `compress=dict(threads=1)` (or `NUMBA_NUM_THREADS=1`) still makes sure. `threads=1` reproduces the
  old 2D behaviour exactly; results do not depend on the thread count beyond rounding (1e-15).
- **The far field's low-rank factors are stored in float32 by default where the tolerance is 1e-5 or looser**
  (DECISIONS D40): the 3D sheets (`Model3D(compress=...)`, default tol 1e-5) and the volume conductor. Summed in
  float64. Measured: the product moves by 2-3e-8 relative against an ACA error of 1e-5 (a 300th of it); the
  operator needs a third less memory. Speed: 10-18 % on an lxplus node at 4-8 threads, nothing on the Mac
  (the kernel there is limited by arithmetic, not memory bandwidth). Results of a run change in the eighth digit.
  `compress=dict(far_dtype="float64")` restores double precision; a tolerance below 1e-5 gets float64 without asking.
- **Not float32 by default:** 2D `compress=` (tol 1e-7: float32's 3e-8 would not sit well inside it; option
  `compress=dict(far_dtype="float32")`) and the 3D iron BEM (tol 1e-6, not measured; no option yet).
- `PointHMatrix.info()["megabytes"]` and the 2D `info()` MB now count the bytes actually held (float32 factors
  count half).
## 0.81.0 (the preconditioner's near matrix of a compressed `Model3D` no longer costs gigabytes to build)

- **What was wrong, in every version with `compress=`:** `CompressedInductance.near_matrix` summed the pairs
  image by image into one matrix, made it symmetric and multiplied it whole by the maps to the unknowns; and in
  0.80.0's first rework it added each block's product to the result one at a time, reallocating the whole
  result about 250 times. On the cable project's 9 layers (48 384 triangles) that stage raised the process's
  memory by 1.67 GB for a matrix of 9.3 M entries (its measurement with 0.80.0's record). On a mock of 30 240
  triangles with 35.5 M kept pairs the process went from 3.7 to 7.0 GB during the call and kept 6.7 GB after it.
- **Now:** the pairs go through the products a block at a time and the products are added a few at a time; the
  symmetric part is taken after the products, in place. The same matrix to rounding (4e-16; tested against the
  old routine on plain, periodic, mirrored and sector images). On that mock the call raises the process by 1.0 GB
  instead of 3.3 GB and takes 2 s instead of 7 s; the whole set-up of the model peaks at 4.4 GB instead of 6.7
  to 7.2 GB and takes 52 s instead of 82 to 93 s.
- **Not addressed, from the cable project's record:** 3.2 GB more after the build, for the preconditioner's
  factorisation and the field evaluation at 16 threads; and the integration of the near pairs itself (1.6 GB at
  its 9 layers), which holds the kept pairs at 24 bytes each.
- Memory numbers here are the process's resident memory on macOS, which counts pages the allocator has freed
  and not yet returned: a rise that is kept after a call need not be in use. The cable project's "peak
  footprint" is the stricter number.

## 0.80.0 (the build of the compressed 3D inductance holds less; `info()["peak_rss_mb"]` says where a peak is)

The set-up of `Model3D(compress=...)` needed several times the memory of the operator it leaves behind (cable
project, request 11d: 7.4 to 8.6 GB at 9 layers for 1.5 to 4.3 GB stored).

- **Fixed in part.** Each kernel's sparse correction is now made symmetric in place (it went through a
  permutation of all entries: 20 bytes per pair beside the 12 that are kept), and the lists of rows are joined
  one piece at a time instead of all at once. On a mock of a striated stack, peak above the start of the process:

  | 21 layers, extruded rule, tol 1e-5 | stored | peak until 0.79.0 | peak now |
  |---|---|---|---|
  | 15 120 triangles, default | 742 MB | 4058 MB | 2396 MB |
  | 30 240 triangles, default | 1922 MB | 4776 MB | 3458 MB |
  | 30 240 triangles, `far_points=6, needle_far=10`, near_factor 1 | 628 MB | 2761 MB | 2693 MB |

  The same operator to the bit (the mean of an entry and its transpose, as before).
- **Not fixed: with far points the peak hardly moves.** There the operator is small and what is left is the far
  field's H-matrix on six points per triangle (670 MB at 30 240 triangles) and the pairs kept for the
  preconditioner (24 bytes each; 35.5 M of them at 2 sizes on that mock, more than the operator). The mock does
  not show the factor of five between peak and operator that the cable project sees on its helical cable.
- **So that a run can say where its peak is:** `model.cop.info()["peak_rss_mb"]` gives the process's memory
  high-water mark (MB) at the start of the build, after the near pairs are integrated, after the corrections and
  the far field are built, after the preconditioner's pairs are joined, and after the near matrix of the
  preconditioner; `info()["preconditioner_pairs"]` their number. A high-water mark never falls: a stage's need is
  the rise across it.
- Smaller ranges of rows in the build do not lower the peak (2.4, 2.2, 2.5 GB at 2 M, 0.6 M, 0.2 M pairs per
  range) and cost time (17, 24, 48 s): not changed.

## 0.79.0 (EXPERIMENTAL `em3d.striated`: several layers, transport current; transport loss is 10 to 25 % high)

- `helical_layers` returns `info["across"]` and `info["across_width"]`, so `cells_across` works on several layers.
- `StriatedSheet.run(..., currents=t -> [I])` carries transport current through the model's terminals.
  **Its loss is not to be trusted yet:** on an endless tape of six filaments at 0.6 and 0.9 of Ic the filaments'
  currents are within 5 % of the resolved tape's, the loss 8 to 25 % high (`ANISOTROPIC_SHEET.md` section 15).
  Magnetisation loss in a field is unaffected (within 3 %, as before).
- **With transport current on helical tapes, use 0.86.0 or later.** On the cable project's three layers (case D,
  0.80.0) the loss with the transport share was 30.65 J/m against 12.51 resolved; the cause was a wrong filament
  direction on helical meshes, fixed in 0.86.0 (see there). Without transport the same run is +0.16 %.
- A step whose residual is small and no longer falls is accepted and counted in `stats["stalled"]`: expect it on
  current plateaus with filaments near saturation. Until 0.78.0 such a step raised "no convergence".
- Not built: an applied field with a gradient (`run` takes a uniform field).

## 0.78.0 (Project-Rat's MLFMM takes sub-points: `far="mlfmm"` with `needle_far` and with far points; MLFMM_FARFIELD F3)

- **`MlfmmPointOperator(sub=...)` works now**; until 0.76.0 it raised `NotImplementedError`, so `far="mlfmm"` could
  not be used with `compress=dict(needle_far=q)` nor with triangles that carry far points. The element's own
  sub-point pairs are subtracted as an exact diagonal at set-up (F3).
- **Where the own pairs dominate, digits are lost.** The subtraction is exact, but RAT's value of those pairs keeps
  its rounding (fp32: about 1e-7), amplified by how much they outweigh the rest of the element's potential. For
  needles and far points the sub-points are as far apart as the neighbours and nothing is lost; a test with
  sub-points 0.3 um apart in elements cm apart lost to 3e-8 in float64.
- **The contract now has a test that runs without RAT**: `tests/unit/fake_rat.py` speaks RAT's protocol with the
  direct sum, so images, scaling, channels and sub-points are checked on every push (to 1e-9). RAT's own accuracy
  still needs a RAT build (the tests marked `needs_rat`, lxplus only).
- `compress=dict(far_points=6, far="mlfmm")` gives the same product as `far="hmat"` to 1e-8 on a periodic stack with the
  stand-in (`test_sheet_operator_with_far_points_through_the_direct_sum`); not yet run with RAT itself on a whole model.
## 0.77.0 (EXPERIMENTAL `em3d.striated`: a coarse macro mesh, helical tapes, the SCSC cable within 3 %)

- `striated.cells_across(across, width, tape_width, wf, g)` gives the cells of a macro mesh whose columns do
  not follow the filaments; `helical_tapes(...)` returns `info["across"]` and `info["across_width"]` for it
  (make the unstriated tape with `nfil=1, wf=tape_width, wg=0, cf=columns`).
- **The SCSC benchmark cable with 1440 triangles instead of 14 112:** AC loss at 50 mT 1.3401e-3 J/m per cycle
  against 1.3765e-3 resolved, -2.6 % (five columns across ten filaments, BDF2); -1.2 % with ten columns.
  `tests/reference/test_striated_scsc.py`.
- **How many columns across a tape:** where the filaments are decoupled, three are as good as ten. Where the
  grooves conduct well (the coupling time constant near or above the cycle), the tape's own screening current
  must be resolved: five columns are 4 % low, three 14 %.
- **Not done:** the coupling time constant from the macro model (no frequency response); `helical_layers` does
  not report `across` yet, so several layers need the caller's own bookkeeping; transport current has never
  been run with a cell; no run report.
- The dense path is slow beyond a thousand unknowns (227 s at 1296): use `Model3D(compress=...)`, not yet
  timed at that size.

## 0.76.0 (EXPERIMENTAL `em3d.striated`: BDF2)

- `StriatedSheet(scheme="bdf2")`: second order at a fixed step; at 100 steps per cycle 1e-5 in loss and 4e-4 in
  moment where implicit Euler has 5e-3 and 2e-2. The default stays `"euler"` so that the numbers of 0.70.0 to
  0.75.0 do not move.
- A step of another size than the last one is taken as an Euler step (no variable-step BDF2 yet). `run` takes
  equal steps; a caller of `step` with changing dt gets first order without a word.
- With BDF2 the loss is the trapezoid sum of the power; with Euler it is dt times the power at the end of the step.

## 0.75.0 (EXPERIMENTAL `em3d.striated`: on compressed models)

- `StriatedSheet` takes a `Model3D(compress=...)`: nothing is a matrix, the Newton systems go to GMRES. The same
  results as the dense path to 3e-9 on the test tape. Until 0.74.0 a compressed model was refused.
- Not measured at a size where it matters (the test has 115 unknowns). The preconditioner is the model's near
  inductance; `pc="hlu"` is not used by it.
- Still implicit Euler at a fixed step, straight tapes, no report.

## 0.74.0 (EXPERIMENTAL `em3d.striated`: Kc(B, angle) at every point of the filaments)

- `StriatedSheet(model, cells, s_dir, R_groove=...)` without `Kc=` takes the model's law: Kc in the applied
  field, the field of all sheets and the cell's own normal field, at every element of every filament. Against
  the resolved model with a Kim law: loss within 3 % (endless and finite tape, three amplitudes), where the same
  model with a constant Kc is off by 8 to 137 % (`docs/dev/ANISOTROPIC_SHEET.md` section 11).
- Kc is corrected in passes (`kc_passes=2`), not inside the Newton iteration. One pass leaves the first quarter
  cycle 3 % high.
- One power law with a constant n for the whole mesh; a critical-current fit of a real tape has not been run.
- All other limits of 0.70.0 stand: dense, implicit Euler, straight tapes, no report.

## 0.73.0 (several far points per triangle in the compressed inductance too: `compress=dict(far_points=6)`)

The compressed inductance of `Model3D` stores every pair of triangles closer than `near_factor` = 4 longest edges
exactly, because beyond that a triangle is one point. On a cable of many close layers that near part, and the
memory of building it, is what a run does not fit in (cable project, request 11d: 4.2 GB stored and a peak of
15 GB at 9 of 21 layers).

- **New, an option:** `compress=dict(far_points=6)` (or 3) makes every ordinary triangle 6 quadrature points in
  the far field, as `field=dict(far_points=6)` does for Kc(B) since 0.66.0; `Model3D(near_factor=1.0)` then ends
  the exact part at one edge. With needles: `pair_rule="extruded"` and `compress=dict(far_points=6, needle_far=10)`.
- **Measured against the dense operator with EVERY pair integrated** (relative error of a product; near pairs per
  triangle in brackets), strips and a stack of four sheets, `tests/unit/test_em3d_compress.py`:

  | far field | near_factor 4 | 2 | 1.5 | 1 | 0.75 |
  |---|---|---|---|---|---|
  | one point (default) | 2.4e-4 to 3.5e-4 (154 to 492) | 2.0e-3 to 2.8e-3 | | 1.8e-2 to 2.2e-2 | |
  | 3 points | | 3.0e-5 to 4.2e-5 | 7.2e-5 to 1.2e-4 | | |
  | 6 points | | **5.7e-7 to 7.2e-7** (42 to 155) | | **1.1e-4 to 1.2e-4** (12 to 42) | 2.0e-4 to 2.1e-4 |

- **What that table also says: the default operator is right to 3e-4, not to its `tol`.** `tol` is the accuracy of
  the compression of the point far field; the point far field itself is 2.4e-4 to 3.5e-4 from the exact
  inductance at 4 edges. That has been so in every version (the research code's too). Six points at 2 edges are
  400 times closer with a third of the near pairs. On a strip in a field ramp the loss moves by -2.8e-4.
  **The default is not changed** (a change of every 3D result needs the owner's word).
- **Recommended where memory is the limit:** 6 points, near_factor 1. Where accuracy is: 6 points, near_factor 2.
- On a mock of a striated cable's stack (21 layers, 7560 triangles, 3 periodic images each way, extruded rule),
  against 6 points at 2 edges: default 7.0e-4 with 3126 pairs per triangle and 325 MB; `needle_far=10` alone 7.3e-4,
  2694, 308 MB; `far_points=6, needle_far=10` at near_factor 1: **5.3e-5, 573, 120 MB**. Products take the same 5 ms.
- **Checked on a cable by the cable project (2026-11-30, toolkit 0.73.0; its numbers, not re-run here).** A
  striated cable, `compress=dict(far_points=6, needle_far=10, tol=1e-5)`, the field with far points too; the
  reference is far points at near_factor 4, the best operator there is:

  | | 3 layers, loss of a whole ramp (140 steps) | stored | 9 layers, loss after 3 steps | stored |
  |---|---|---|---|---|
  | far points, near_factor 4 (reference) | 13.4085895 J/m | 581 MB | 0.29147862 | 4314 MB |
  | far points, near_factor 2 | -7e-9 | 329 MB | +3.3e-6 | 2047 MB |
  | far points, near_factor 1 | -4.6e-7 | 266 MB | +2.5e-4 | 1483 MB |
  | one point, near_factor 4 (the default) | -1.4e-5 | 506 MB | **+7.3e-4** | 3790 MB |

  **So on a cable the setting to use is far points with near_factor 2:** as close as the reference at half its
  storage, and 200 times closer than the default at 9 layers. near_factor 1 is fine on 3 layers and 2.5e-4 off
  on 9. The default's error grows with the number of layers.
- **Not addressed, and measured: the PEAK memory of the set-up does not fall with the pairs.** 7.4 to 8.6 GB at
  9 layers whatever the setting (cable project); on a mock of 21 layers and 15 120 triangles the peak is 4.1 GB
  for 742 MB stored with the default, 5.5 times, and all of it inside the build of the operator: the lists of
  rows per kernel before they are joined, the symmetrisation of each correction, the pairs kept for the
  preconditioner. Not the preconditioner's factorisation and not the field. Open.
- **Not checked:** the preconditioner's iteration count with the option beyond the strip of the test (there: the
  same Newton and GMRES counts as the default; on the cable 3783 to 4114 GMRES against 3526).
- Not with `volume=` (raises).

## 0.72.0 (Project-Rat's MLFMM as the far field of the volume and mixed operators too; D34 point 3)

- **`VolumeModel(compress=dict(far="mlfmm", far_options=...))` and `Model3D(volume=..., compress=dict(far="mlfmm"))`
  now work**; 0.63.0 raised `NotImplementedError` for both. The bulk T-formulation has no images and no needles, so
  the contract is the sheets' (`MLFMM_FARFIELD.md` section 3). The same prototype: it needs a RAT build, RAT runs as
  a separate process, and the tests (`test_linalg_mlfmm.py`, now 10) are skipped without one. They passed 10 of 10 on
  an lxplus GPU node (2026-11-29); nothing checks them on a push.
- **`VolumeModel.frequency(tol=None)` is the default now: 1e-8 as before, but 1e-6 with `far="mlfmm"`.** With RAT's
  products GMRES does not go below a few 1e-7, in fp32 and fp64 alike (the cause is open): on TEAM 7 (h4, 89 886 unknowns) GMRES at 1e-8
  stalled at a relative residual of 3-5e-7 and ran 1519-1608 iterations per frequency with a "not converged"
  warning, though the solution was already within 1e-7 of the H-matrix's. At 1e-6 it took 30 and 51, and the
  solution is the same to 1e-7. **If you pass `tol` below 1e-6 with `far="mlfmm"` you will see that stall.** The
  time domain is not affected (its linear tolerance is rtol / 100, at most 1e-6).
- Measured on TEAM 7 h4, against the H-matrix at tol 1e-8 (`PERFORMANCE.md`, "RAT's MLFMM as the far field of whole
  runs"): fp32 num_exp 8 with `large_ilist=1` gives power, Bz and the largest |J| to 1e-7; fp64 gives the same
  digits. fp32 num_exp 6 (small list) gives 2e-5. Operator memory 284 MB against 2139 MB.
- `tol`, `leaf` and `eta` are still ignored for the far field with `far="mlfmm"`; `VolumeInductance`'s docstring says so.

## 0.71.0 (bands near their axis as one expansion about the axis point; D39)

- **Where it applies is decided per point and per axis** (degree 200 and about 0.7 of the distance since
  0.103.0; the numbers of this entry are those of 0.71.0): where the shift from the axis point meets the working
  tolerance within degree 64, which is up to about 0.35 to 0.4 of the distance from the axis to the nearest ring
  of that axis at order 8 and 0.6 at order 0 (C(9 + j, 9) theta^j has to fall below the working tolerance by j = 55). `info["points_by_axis_expansion"]` counts the point-axis
  pairs it took; the others go band by band at 100 times the cost. A map that straddles that distance has both
  costs in it.
- **"Not reached" near the middle of a long solenoid is expected at high order, and usually not an error.** There
  the high derivatives of the field are small against a single ring's (the rings cancel: by 1e5 and more for order
  8), and the bound, which works with tolerances no lower than 1e-13, says so (154 of 1000 points in order 8 at
  tol = 1e-8 in the timing case). The series on the axis is a recurrence without quadrature error for a ring, so
  the true error is nearer round-off times the cancellation; against a solenoid's closed form on its axis it is
  4e-13 to order 8.
- The expansion holds the bands of ONE axis. Two windings on different axes are two expansions; triangles,
  tetrahedra and segments are not part of it.
## 0.70.0 (EXPERIMENTAL: a striated tape as an anisotropic sheet with a filament cell, `em3d.striated`; D38)

A first build for verifying the formulation (`docs/dev/ANISOTROPIC_SHEET.md`), not for production runs.
- **What it does:** `StriatedSheet(model, cells, s_dir, Kc, n=, R_groove=)` on a dense `Model3D` whose mesh is the
  tape without its grooves. Each macro triangle carries a `FilamentCell`: the current profile across one filament.
  `run(B, t_end, dt)`, `.Q` (loss, J), `.moment()`, `.x` (the macro stream function), `.Mc` (the filaments'
  moment per area).
- **How good:** against the resolved model of the same straight tape, loss within 3 % over a factor of 8 in field
  amplitude, 3 to 10 filaments and groove resistances from 1e-6 to 1e-2 ohm; moment within 3 % where the
  filaments are coupled and up to 3.8 % high where they are not. With a tenth of the unknowns.
- **Limits of this build:** constant Kc (no Kc(B)); dense models only (`compress=` raises); implicit Euler at a
  fixed step; no contacts, no volume; transport current not tested; no run report. The tests use a macro mesh
  with one column of triangles per filament and the two edge columns marked by hand (`index=`).
- **A decoupled tape of finite length is not converged along its length** (+4.0 % in loss with 16 elements along
  6 mm, +2.1 % with 24); cause not established, the ends are the suspect.
- **Take the moment from `StriatedSheet.moment()`,** not from `model.moment`: the latter misses the filaments'
  magnetisation.
- Not for: grooves that conduct so well that the tape acts as one (the ansatz does not contain that state as
  the grooves' resistance goes to zero, although 1e-6 ohm here is still right); superconducting bridges; tapes of
  fewer than about five filaments; anything that varies along a filament on the scale of its width.

## 0.69.0 (the 3D sheet solver's far field at a tolerance of 1e-5 by default; D37)

- **`Model3D(compress={})` now compresses the far field to 1e-5, not 1e-7.** Results move by 2e-6 or less on the
  three cases measured (SCSC cable AC loss: the same to five digits; Pancake3D with heat: V 2.2e-6, Bz0 3e-7;
  a stack of 6 tapes with Kc(B): loss -2e-6), with 15 % less operator memory on Pancake3D.
  **To reproduce a result of 0.68.0 or before to its last digits, pass `compress=dict(tol=1e-7)`.** A script
  that passes `tol` itself is not affected (the SCSC benchmark, the cable project's runs).
- Not looser than that without a measurement: 1e-4 moved the stack's loss by 1.6e-4 and 1e-3 by 1 %.
- `Model2D(compress=)` keeps 1e-7.
- **On a cable, checked by the cable project (toolkit 0.69.0; its numbers):** a striated cable of 3 layers,
  16 128 triangles, the first ramp of an HTS14 turn in 140 steps: loss at 1e-5 against 1e-7 -1.1e-8 relative,
  operator 506 against 586 MB, GMRES 3526 against 3577.
- **No reference test covers this.** The reference suite is 2D; the change rests on the unit tests of the 3D
  compressed solver and on the batch runs in PERFORMANCE.md ("The far field's tolerance for sheets").

## 0.68.0 (the SuperOx and FFJ fits outside their data warn; D36)

- `senatore.SenatoreFit(extrapolate=True)` (and so `senatore.superox(...)`, `senatore.ffj(...)`) gives a
  `MaterialRangeWarning` when it is used outside its data: below the lowest fitted temperature when it is made,
  above `Bmax` at the first such evaluation, once per fit object. It names the fit, the range and the value. The
  run report lists it; `params()` has `extrapolated_in_B` and `B_max_requested`. **Until 0.67.0 the only trace of a
  run above 8 T was the flag `extrapolate=True` among the parameters.**
- No value of any fit changes. Without `extrapolate=True` the fit raises as before.
- The first field named is the one of the first evaluation above the range, not the largest of the run: read
  `B_max_requested` after the run for that (the report's material entry is written before the run and does not
  have it).
- **How wrong the continuation is** (the class text, measured by hiding data): above the range in field 20 to 40 %
  over a factor of 2.7; below it in temperature 4 % over 10 K and 8 % over 15 K on average, always too high.
- `PrachtFit(extrapolate=True)` does not warn yet.
- Expect the warning from runs that touch the edge: a field of 8.03 T is outside.

## 0.67.0 (`pc="hlu"` could damage the process's memory on Apple Silicon (a defect of Apple's Accelerate); its compression is compiled)

- **Every version from 0.58.0 to 0.66.0, on a Mac whose numpy and scipy are built on Accelerate: a run with
  `pc="hlu"` could crash, hang at exit, or go on with damaged memory.** That includes every `Model2D(compress=...)`
  of 10 000 unknowns or more since 0.59.0, where it is the default. Not on Linux (CI, lxplus: OpenBLAS).
  - *What was wrong.* The truncation of a compressed block used `numpy.linalg.qr`, which is LAPACK's `dgeqrf`. In
    Apple's Accelerate (measured on macOS 26.5.2, M5 Pro) `dgeqrf` writes outside its buffers for about one shape
    in four between 600 and 1500 rows: 599 x 348 is one, and a single `numpy.linalg.qr` of a random matrix of that
    shape ends the interpreter. It does so on one thread or many, through the 32-bit and the 64-bit-integer
    interface, and whatever workspace it is given above the unblocked minimum. Fifteen lines of C with nothing
    but Accelerate show it: `docs/dev/accelerate_dgeqrf/dgeqrf_overrun.c`, with the numbers.
  - *How to recognise it.* `Fatal Python error: Segmentation fault` (or `Bus error`) with `Garbage-collecting` in
    the trace, or in an unrelated place (an import, a dictionary); a process that has finished its work and
    spins at full load on exit; a `model._hodlr.info()["ranks_by_level"]` that differs between two identical runs.
    The factors themselves usually came back right: the damage is to what lay behind the buffer. Rates measured
    on 0.59.2: 4 crashes in 16 runs of the stack of 12 tapes (8843 unknowns), 2 in 60 of a stack of 6 (1445), 45 of
    60 processes that built the 6-tape factorisation thirty times each.
  - *Results.* GMRES stops on the true residual, so a preconditioner compressed with other ranks costs iterations
    and not accuracy; but memory damaged at random can reach anything. **A run that ended normally and whose
    numbers were compared with another path is as good as before; a single unchecked `pc="hlu"` run made on a Mac
    with 0.58.0 to 0.66.0 deserves one repetition with this version or with `pc="near"`.**
  - *The fix.* `linalg.hodlr` factorises with the pivoted routine instead (`dgeqp3`, then `dorgqr`): none of 104
    shapes overran under the guarded allocator, and the reproducers that failed every time pass. Until you have
    this version: `compress=dict(..., pc="near")`.
  - *Not fixed, because it is not ours:* any other `numpy.linalg.qr`, `scipy.linalg.qr` (without `pivoting=True`)
    or `numpy.linalg.qr` inside numba on such a machine, in your own scripts as well. The package has no other
    call at these sizes (`em3d/volume.py` solves least-squares problems of a few unknowns). `dgesdd`, `dgetrf`,
    `dgetri`, `dorgqr` and `dgemm` did not overrun on the same shapes; that is forty shapes each, not a proof.
- **How this was found, since it cost a day and looked like something else.** The compiled compression (next
  item) crashed five times in six when its blocks were compressed in threads, and not on one thread or on smaller
  cases: so it was taken for a thread fault and a dozen things were excluded one by one (indices, the random
  generator, BLAS threads, stack size, function pointers, the kernel functions). All of that was beside the
  point. Two of the "clean" controls had been run too few times, and a bigger case simply makes more
  factorisations of the fatal shapes. What settled it: the released version crashed too; the model build without
  `pc="hlu"` never did (76 runs); the factorisation module on a saved matrix, with no compiled code in the
  process, crashed 45 times in 60; its truncation alone on random matrices every time; then one call.
  **A crash that comes and goes with size and load is not thereby a race: count the controls, and reduce the
  case before reasoning about it.**
- **The compression of `pc="hlu"` is compiled** where the entries are (`Model3D`; `Model2D` with the Cartesian
  metric; the axisymmetric metric still goes through Python, one row at a time), and its blocks are compressed
  in threads (`compress["threads"]`, as the H-matrices). The first model of a process pays about 3 s of
  compilation. Numbers: `PERFORMANCE.md`, "The hierarchical factorisation". On a wound coil in 3D it still does
  not pay against the default.
## 0.66.0 (the sheet field for Kc(B) with several far points per triangle: `field=dict(far_points=6, near_factor=1.0)`)

The near part of `em3d.field.SheetField` stores 20 bytes for every pair of triangles closer than `near_factor` = 4
longest edges, because beyond that a triangle is ONE point in the far field. On a cable of striated tapes in 21
layers that is 12 500 to 32 000 pairs per triangle and 27 to 34 GB (cable project, request 11c). The needle far
field of 0.57.0 (`needle_far`) does not help there: it takes the groove triangles (aspect above 10), and the
pairs are the filament triangles', aspect 2 to 5.

- **New, an option:** `far_points=3` or `6` makes every ordinary triangle 3 or 6 quadrature points in the far
  field (degree 2 and 4). The far field is then right much closer to a triangle and `near_factor` can go down:
  `Model3D(..., field=dict(far_points=6, near_factor=1.0))`, with `needle_far=10` as well where there are needles.
- **Measured against the exact field of every pair** (largest error over the largest field; pairs per triangle
  in brackets), `tests/unit/test_em3d_field.py` and a mock of the striated stack (6 layers, 2160 triangles):

  | far_points | near_factor 4 | 2 | 1.5 | 1 | 0.75 | 0.5 |
  |---|---|---|---|---|---|---|
  | 1 (default) | 2.0e-4 (141) | 1.3e-3 (45) | 2.8e-3 (26) | 8.0e-3 (13) | 1.9e-2 (7) | 4.8e-2 (3) |
  | 3 | 1.7e-4 | 1.7e-4 | 1.8e-4 | 3.7e-4 | 1.1e-3 | 4.6e-3 |
  | 6 | 2.1e-4 | 2.1e-4 | 2.1e-4 | 2.1e-4 | 2.6e-4 | 2.4e-3 |

  (a flat sheet; bent, mirrored and periodic sheets are the same to a factor of 1.5). The floor of 2e-4 is the
  tree's opening `theta` = 0.1, not the points. Striated mock: default 2.3e-4 with 868 pairs per triangle;
  `far_points=6, near_factor=1.0, needle_far=10` 1.3e-4 with 115.
- **Recommended:** 6 points with near_factor 1.0, or 3 points with 1.5. Not below: at 0.5 the error is 2e-3 with
  any rule. **The default is unchanged** (one point, 4 edges), and so is every result without the option.
- **The price:** the tree holds 3 or 6 times the sources. On the striated stack of 21 layers (12 474 triangles,
  3 periodic images each way) an evaluation takes 59 ms against 27 ms, for 91 MB against 787 MB (PERFORMANCE.md).
- **Checked on whole cable runs by the cable project (2026-11-29, toolkit 0.67.0; its numbers, not re-run here):**
  the first ramp of an HTS14 turn (0 to 29 kA with the turn's field to 13.4 T in 1334 s, 600 s at the top, 140
  steps, Fleiter Kc at 20 K with the self field, 3 images each way), loss with
  `field=dict(far_points=6, near_factor=1.0)` against the default:

  | Cable | default | far_points=6 | relative |
  |---|---|---|---|
  | striated tapes, 3 layers, 16 128 triangles (4608 in grooves), `pair_rule="extruded"`, with `needle_far=10` | 13.408403 J/m | 13.408406 J/m | +2.4e-7 |
  | plain tapes, 21 helical layers, 8256 triangles | 428.41610 J/m | 428.41876 J/m | +6.2e-6 |

  Wall time 10 to 15 % more with the far points (403 against 367 s, 390 against 341 s; four runs sharing a
  laptop). The default of 0.67.0 gave the loss of 0.56.2 on the same ramp to the last printed digit.
- `near_build="numpy"` (the old build, kept as a reference) refuses `far_points`.

## 0.65.0 (the field's derivatives in 2D, both metrics: `Model2D.field_derivatives`; bands as 3D sources; D35)

- **Cartesian: exact, and the result is another class.** `FieldDerivatives2D` holds the Taylor coefficients of
  B_y + i B_x about each point (closed forms; round-off only, times the cancellation). It has no `tol`.
- **Axisymmetric: just above a band only the low orders can be had.** The high orders of a surface integral
  cancel there by (band length / distance)^order, 4e13 at 0.02 lengths for degree 9, and double precision does not
  hold that. From one band length away every order is reached to `tol`. Closer, with `guard=0`:
  at 0.1 lengths and tol = 1e-9 orders 0 to 2 are reached and orders 4 to 8 are counted in
  `info["tolerance_not_reached"]` with their bound in `error_bound` (measured error 300 tol at order 8). The
  default guard (order k from k lengths) never gives such an order. B itself is exact at any distance. A flat
  triangle of the 3D sources has no such limit (its orders come from its edges).
- **The refusal rule in 2D rests on a uniform mesh.** The artefact of a density that is constant per element
  falls off exponentially with the distance in element lengths when the elements are equal (measured on a
  cos(theta) shell of 60 to 960 segments and on a sphere of 30 and 120 bands, against the dipole;
  `docs/dev/profile_3d/field_derivatives_convergence.py mesh2d`):

  | distance in element lengths | order 1 | 2 | 4 | 8 |
  |---|---|---|---|---|
  | 1 | 2e-3 | 5e-2 to 0.6 | 11 to 3e4 | 8e4 to 8e12 |
  | 2 | 4e-6 to 1e-5 | 2e-4 to 1e-3 | 5e-2 to 56 | 330 to 2e10 |
  | 4 | 2e-11 to 8e-10 | 3e-9 to 2e-8 | 3e-6 to 3e-4 | 2e-2 to 7e4 |
  | 8 | round-off | round-off | 1e-14 to 5e-12 | 4e-9 to 2e-6 |

  (Cartesian; the ranges are 60 to 960 segments: as in 3D, at a fixed number of lengths a finer mesh is WORSE at
  high order.) On the diagonal, order k at k lengths, the error is 3e-3 or better; the axisymmetric sphere of 120
  bands gives 2e-4, 2e-6 and 6e-9 at k = 2, 4, 8. A graded mesh has no such law: there the 3D table (about 1 %) is the guide.
- **Bands are taken one by one** away from their axis (near it: 0.71.0), also with `method="tree"` (the tree holds triangles, tetrahedra and segments):
  about 0.1 ms per band and point at order 8 on a core. For points near the axis of a long winding an expansion
  about the axis would be far cheaper; not built (ROADMAP).
- **`error_bound` is on the safe side by orders of magnitude where the trapezoid rule applies** (the measured
  errors are 1e-3 of it and less): an order reported as not reached at the centre of a solenoid, where the odd
  orders vanish and the high even ones are small against a single band's, is usually good.
- **Found on the way: `kernels.ring.seg_field_axi` loses accuracy close to a band.** Against the band element,
  which does not move from tol = 1e-11 to 1e-13: 8e-10 at 0.3 band lengths with order 16 (7e-6 with order 8, the
  order `field_matrix_axi` uses for near pairs), and 1e-3 at 0.02 lengths at order 16 (3e-5 at order 64). At 2
  lengths it is at round-off. `field_at` and the field for Kc(B) at a neighbouring band's centroid (one length or
  more) are not affected; a field map right next to a winding is. `model.field_derivatives(..., order=0)` is exact
  there. Not changed here.
- An applied potential (`aext`, a table) has no derivatives: an error if `t` is given. The axisymmetric iron's
  double layer goes through its own quadrature in `field_at` (1e-7); here it is exact for the boundary data.

## 0.64.0 (the near part of the sheet field for Kc(B) is built by compiled, parallel passes)

Until 0.63.0 `em3d.field.SheetField.__init__` (built at the first `update_kc` of a `Model3D` with the self field
on) found its near pairs with a k-d tree, evaluated them with numpy on whole arrays and sorted all of them once:
one core, temporaries of gigabytes. On a cable whose layers are closer than a triangle is long (a CORC of 129
tapes in 21 layers: 4 200 to 5 400 near pairs per triangle) that was 673 of the 684 s of a run of two steps
(reported by the cable project, toolkit request 11b).

- **Fixed in 0.64.0:** two compiled passes, parallel over the targets (count, then the kernel written into its
  place). 1.3 microseconds per pair became 12 to 14 ns on 18 threads and 119 ns on one (PERFORMANCE.md).
  The same pairs in the same order, the same values (tested against the old build, which is kept as
  `SheetField(near_build="numpy")`). Nothing to change in a run.
- `kernels.tri3d.potential_gradient` is compiled too (the old one: `potential_gradient_numpy`); values equal to
  1e-12. `SheetField.at_points` gains from it.
- **What is NOT changed: the memory.** 20 bytes per near pair are stored: 3.8 GB for 189 million pairs. On such a
  cable the number of pairs, not the time, is now the limit; `near_factor` and `needle_far` are what lower it.
- **Thread count:** the passes take numba's threads (`NUMBA_NUM_THREADS`). On a batch node set it to the cores
  asked for.

## 0.63.0 (Project-Rat's MLFMM as the far field of the 3D sheet operator: `compress=dict(far="mlfmm")`, a prototype; D34)

An option of `Model3D(compress=...)`, never the default (`far="hmat"`). Read before using it:

- **It needs a build of Project-Rat that the package does not ship or build.** `far_options=dict(rat=".../run_rat.sh")`
  or the environment variable `REBCO_RAT`; without one the model raises at construction. The recipe is for lxplus
  (`docs/dev/RAT_BUILD.md`, `docs/dev/profile_3d/rat_build.sh`, `with_rat.py`); there is no Mac build.
- **Its tests do not run in the pipeline or on the Mac.** `tests/unit/test_linalg_mlfmm.py` is skipped without
  `REBCO_RAT`. It passed 8 of 8 on an lxplus GPU node and on a CPU node (2026-11-29, as reported by the session
  that wrote it); nothing checks it on a push.
- **Sheets only** (volume and mixed since 0.72.0). `Model3D(volume=)` with `far="mlfmm"` raises `NotImplementedError`; so does `needle_far`
  (needle sub-points; since 0.78.0 it does not). `tol`, `leaf` and `eta` are ignored for the far field: its accuracy is set by
  `far_options=dict(num_exp=..., prec=...)` (num_exp 6 in fp32 gives about 1e-4, which the sheet solver was
  measured to need no better than: `MLFMM_FARFIELD.md` section 4).
- **A point on a mirror plane is refused** (a zero distance to an image other than the point itself).
- **RAT runs as a separate process and the vectors cross a pipe**, each image a full copy of the sources. Measured
  with these costs in: the SCSC cable (14 112 triangles) 217 s against 426 s with the H-matrix on a GPU, on
  different node types, the same loss and Newton count. Below about 3e4 points expect no gain. The pipe is to be
  replaced by an extension package (D34, point 4).
- The field for Kc(B) and the iron do NOT use RAT yet (D34, point 6: agreed, not built).

## 0.62.0 (the field and its derivatives to order 8 at points: `field_derivatives`; D33)

`Model3D.field_derivatives`, `VolumeModel.field_derivatives` and `em3d.derivatives` give B and all its spatial
derivatives to a chosen order at arbitrary points. What to know before using the numbers:

- **A high derivative near a meshed conductor is a property of the mesh, not of the magnet.** The sources are
  constant per element, so the current jumps at every mesh edge, and the n-th derivative of the field near an edge
  grows like (jump) (n - 1)! / d^n. The evaluation is exact for that discrete source at any distance; whether it is
  the smooth source's derivative is another matter. Measured on a sphere carrying the current of a uniform
  magnetisation, against the dipole (median error over 40 points, relative to the largest derivative of the order;
  `docs/dev/profile_3d/field_derivatives_convergence.py sphere`):

  | distance in element sizes | mesh (triangles) | order 0 | 1 | 2 | 4 | 6 | 8 |
  |---|---|---|---|---|---|---|---|
  | 1 | 720 / 2880 / 11 520 | 2e-3 / 9e-4 / 3e-4 | 5e-3 / 3e-3 / 1e-3 | 2e-2 / 2e-2 / 2e-2 | 0.5 / 2.7 / 17 | 19 / 390 / 8300 | 550 / 3e4 / 2e6 |
  | 2 | | 6e-4 / 4e-4 / 2e-4 | 2e-3 / 1e-3 / 6e-4 | 5e-3 / 4e-3 / 2e-3 | 3e-2 / 2e-2 / 4e-2 | 0.16 / 1.0 / 11 | 2.5 / 66 / 3300 |
  | 4 | | 1e-4 / 2e-4 / 1e-4 | 4e-4 / 6e-4 / 4e-4 | 1e-3 / 1e-3 / 1e-3 | 6e-3 / 7e-3 / 6e-3 | 2e-2 / 3e-2 / 4e-2 | 6e-2 / 0.12 / 0.43 |
  | 8 | | 1e-5 / 3e-5 / 4e-5 | 4e-5 / 1e-4 / 1e-4 | 1e-4 / 3e-4 / 3e-4 | 7e-4 / 2e-3 / 2e-3 | 2e-3 / 6e-3 / 8e-3 | 6e-3 / 2e-2 / 4e-2 |
  | 12 | | 3e-6 / 1e-5 / 2e-5 | 1e-5 / 4e-5 / 7e-5 | 3e-5 / 1e-4 / 2e-4 | 1e-4 / 5e-4 / 8e-4 | 5e-4 / 2e-3 / 3e-3 | 1e-3 / 5e-3 / 9e-3 |

  Read it two ways. Along a row: each order costs about a factor of 3 in accuracy. Down a column at high order:
  **at a fixed number of element sizes the error GROWS as the mesh is refined**, because the smooth field's
  derivative stays the same while the artefact of an edge at distance d grows like 1 / d^n. What helps is distance
  in units of the conductor's own size, not of the element's: at 12 sizes of the coarsest mesh (2.5 radii away)
  order 8 is good to 1e-3.
- **The default refusal: order k from k element sizes** (longest edge) from every triangle and tetrahedron; closer,
  that order and the higher ones are NaN, with `valid`, `dmin`, `near` in the result and a warning. On the diagonal
  of the table (order k at k sizes) the error is 0.1 to 0.5 % for k = 1 and 0.6 to 3.5 % for k = 8. It is a guard
  against nonsense, not a guarantee: for a derivative you rely on, repeat on a finer mesh. `guard=0` switches it
  off.
- **Segments (coils) have no such guard.** A filament is taken as it is; next to a winding modelled by filaments
  the derivatives are those of the filaments.
- **Inside a conductor or the iron there is nothing to return.** A point inside a tetrahedron of the volume
  conductor is refused. A point inside the IRON is not detected (only its boundary is known to the evaluation) and
  gets numbers that mean nothing: keep the points in the air.
- **`tol` is relative to the largest derivative of each order at the point, and that has a limit.** High
  derivatives near a fine mesh are what is left of contributions that are orders of magnitude larger (on 100 820
  triangles, at the points the default guard gives: a median of 60 and up to 3e6 times for order 7). The second
  pass tightens the work by that factor, down to 1e-13; beyond, and for an order that vanishes at the point, the
  tolerance is not reached and the result says so (`error_bound`, `info["tolerance_not_reached"]`). The size of an
  order is taken as its largest coefficient, all three components of B together: a single derivative that is
  small beside the others of its order has their absolute accuracy, not its own relative one.
- **`method="direct"` is every point against every element**: 1e4 points against 1e5 triangles at order 8 is
  about an hour of one core. `method="tree"` is the same result to the tolerance statement at a cost per point that
  hardly depends on the number of elements (PERFORMANCE.md). It is not the default because below a few thousand
  elements the direct sum is as fast, and because the tree is rebuilt at every call (its moments hold the
  densities): ask for all points of a state at once.
- **`sum_abs` and `cancellation()` from the tree are estimates** (a far cell counts as one charge at its centre,
  raised for its near side): 0.5 to 1.3 times the direct sum's on the test case. The margin of the second pass
  (a factor of 4) covers it.
- **`relative_to="sum"` is the cheaper and weaker statement**: one pass, the error of an order below 2 tol times
  the sum of the contributions in absolute value. Do not use it for high orders without reading `error_bound`.
- **The tree's set-up** (moments of every element to degree 16, then the cells') is about 1.4 s per 1e5
  triangles on 6 cores and 1.4 to 1.7 MB per 1000 triangles at 16 elements per leaf (1e6 triangles: 14 s, 1.4 GB); tetrahedra cost more (729 points each
  for the moments). Lower `p` for a low order or a loose tolerance.
- **Images of the volume conductor's currents are not implemented** (as in `field_at`): an error with images.
- **Found on the way: `Iron3D.field_at` is inaccurate close to the iron.** It integrates the double layer with a
  7-point rule at any distance: 0.35 element sizes from the surface of a sphere it was 2.8 and 7.3 % off, where a
  brute-force sum over 144, 576 and 2304 pieces per triangle converges to the new evaluation at second order
  (9.6e-4, 2.4e-4, 6.1e-5). From some 4 sizes away the two agree to 1e-7 or better.
  `iron_field_derivatives(iron, state, X, order=0).B` is the accurate value near the surface. The coupling of the
  iron to the sheets (`field_operator`) uses the same rule: sheets closer to the iron than its elements are large
  see that error. Not changed here (the iron's module is being reworked in another branch).
## 0.61.0 (a reduced-order interface for `Model3D`: `em3d.reduced.Projection`, `kc_on`, `law_on`)

Asked for by the cable project (its request 10 a and b). `Projection(model, W)` gives the model's linear operators
on a basis W of full states (inductance, flux of a uniform field, element fields, own field at the centroids,
moment), and `model.kc_on(elements, ...)` / `model.law_on(elements, ...)` evaluate Kc and the law on a subset of
the triangles without touching the model. USAGE, "Reduced-order models".

- **`kc_on` evaluates no field of a state.** The sheet currents' field at the sampled triangles is the caller's
  (`Projection.field(q, elements)`, linear in q); with `self_field=None` Kc is that of the applied field, the
  sources and the iron alone, whatever the model's `self_field` setting.
- **`Projection.S` is r fields on all triangles** (r x Ne x 3 numbers, and r field evaluations to make): with
  `field=False` it is left out.
- **The equations are the caller's.** The module gives operators, not a reduced solver: the time scheme, the
  Newton iteration and the choice of sampled elements and weights are those of the study. The test
  `test_a_reduced_step_with_a_complete_basis_is_the_models_step` is a complete small example.
- **Not covered:** contacts and volume conductors (their linear part `Lin` is not projected), circuits, iron
  whose state changes with the reduced state, a thermal coupling. `Projection` does not refuse such a model; it
  projects the sheets' part only.
- No number of an existing run changes: `update_kc` now shares its field logic with `kc_on` (one routine,
  `_kc_of`), and the signed-angle tests pass unchanged.

## Open (found 2026-11-29, in 0.60.0 and every version before): `Model3D.step` over a field reversal

Reported by the cable project (its request 10 c) and reproduced: one helical tape with images, 3264 unknowns,
ramped to 5 T at 10 mT/s in steps of 1 s, then reversed. **The first step after the reversal does not converge**
(`info["ok"]` False after 60 iterations), with the primal iteration and with `model.newton = "pd"`, in 1, 4 or 16
parts. The state it returns is wrong (40 % to 90 % of the moment of the converged step).

- **Why.** Before the reversal every element carries 0.86 to 0.91 Kc one way; after it, nearly as much the other
  way, since 10 mT is many times the field the tape can shield at 5 T (mu0 Kc is 0.4 to 6 mT there). On the way
  every current passes through zero, where a power law has no resistance: the linearised system then rests on
  the inductance alone and asks for updates of several hundred Kc. The primal iteration cuts them to 2 Kc
  (1/250 of the update per iteration) and stands still; the primal-dual one takes them in full and wanders. A
  shorter step does not remove the crossing, it only makes less of the tape cross at once.
- **What `run` does** is no better in kind: it halves until the step converges (1/32 s here), then grows the
  step again, because from the second step on it starts from an extrapolated state that is already on the way.
  It took 892 Newton iterations for the first second after the reversal (12 steps, 5 rejected), and its result
  is the right one (moment 9.93e-4 A m against 9.68e-4 for the single implicit step of 1 s where that was made
  to converge: the difference is the time discretisation).
- **Workaround in a loop of your own:** take the interval with `run`, not with `step`:
  `model.run(B, t1, t_start=t0, x0=x, scheme="euler", dt_max=t1 - t0, record=[t1])[-1]["x"]`. It is the only route
  that is known to get through.
- **Tried and not shipped:** a resistance of the order Ec / Kc added to the matrix (not to the equations) when an
  update is oversized. It gets the single step of 1 s through in 80 to 90 iterations, ten times cheaper than
  `run`'s way, but only for one setting of the cap (1 Kc; with 2 or 4 it does not converge in 300 iterations),
  and the residual norm is flat during the crossing, so that no line search on it can guide the iteration. Not
  robust enough to be a default. What a fix needs is a starting state for the first step after a reversal (the
  later steps show that a good start is all it takes), or a merit function other than the residual norm.

## 0.60.0 (the 3D iron's boundary elements compressed and its solve iterative: `Iron3D(bem="hmat")`; D32)

`Iron3D(..., bem="hmat")` holds the single and double layer on the iron's surface as H-matrices (mirror and sector
images in the kernel) and solves each Newton system by GMRES, preconditioned by a hierarchical factorisation of
the single layer and a sparse LU of the finite-element part. `bem="dense"` stays the default and is unchanged.
Formulation and what had to change: `docs/dev/IRON_BEM_COMPRESSED.md`; numbers: `PERFORMANCE.md`, "The 3D iron
compressed".

- **When to use it:** from about 10 000 boundary triangles, or when the dense path does not fit. On the test yoke
  at 17 712 triangles the nonlinear solve takes 21 s and 2.8 GB against 104 s and 11.6 GB dense; 38 608 triangles
  solve in 9 GB where dense would need about 55 GB. The two paths agree to 1e-7 (5e-7 at the finest mesh compared),
  which is the compression's accuracy (`bem_tol`, 1e-6), not round-off: do not expect the dense path's digits.
- **One geometry stands behind the numbers** (a yoke with a through hole); the closed forms (sphere, Halbach
  cylinder) and six mirror and sector cases are unit tests of the compressed path.
- **Not compressed yet:** the two coupling evaluations with the sheets, iron -> sheets (`field_operator`, a dense
  map, refused above its memory cap) and sheets -> iron (a direct sum). They set the size of a coupled run now.
- **Its memory grows faster than the operators':** the preconditioner's ranks grow like the square root of the
  boundary size (118 to 293 at the root from 4264 to 38 608 triangles). At some size that, not the H-matrices,
  is the limit; where is not measured beyond 38 608 triangles.
- **A linear solve that misses its tolerance is counted and warned** (`stats["gmres_fail"]`), is taken only if
  it still halves Newton's residual, and raises otherwise.
- **Found on the way, and open elsewhere:** the cross approximation stopped early on the double layer of bodies
  with flat faces (it vanishes between coplanar triangles): the compressed operator was wrong by 1.7e-3 to 8e-3
  at any tolerance, and every test on a sphere passed. Guarded in the iron's operators. `linalg.hmat.aca` and
  `hmat_point._aca`, which the sheet solvers use, have the same stopping test without the guard; it has not been
  shown to bite there (their kernels do not vanish on whole sub-blocks), and has not been shown not to.

## 0.59.2 (the compression of `pc="hlu"` no longer stops early; `model.pc_coords`, experimental)

- **`model.pc_coords`: the bisection of `pc="hlu"` on coordinates of your own in 3D** (an array per mesh node,
  set before the first step), for a winding its turn coordinate: cuts then follow the tape. Tried on the
  no-insulation double pancake and **it does not pay as it stands**: at 40 turns the factorisation is 9 times
  cheaper and the memory lower than with plane cuts, and the iterations are the fewest of all (71 against 160
  by default), but the one-off compression takes 342 s where the whole default run takes 49 s
  (`PERFORMANCE.md`). Use it only for runs of several hundred steps, and check `model._hodlr.info()["setup_s"]`.
- **The compression of `pc="hlu"` could stop too early on a block in which few rows carry the coupling**
  (found with the turn-ordered coil: 1.1 % error where 0.1 % was asked). It now also checks the rows that
  carry most of the block. A 3D run with `pc="hlu"` may need fewer iterations than in 0.58.0 (the coil with
  plane cuts: 81 for 96) and a little longer to compress; 2D is unchanged to one iteration.

## 0.59.1 (Hastelloy's thermal conductivity warns above 200 K)

`thermal.k_hastelloy` (and so `thermal.Hastelloy().k` and every `Layup` that contains it) gives a
`materials.MaterialRangeWarning` when it is evaluated above 200 K, where the source has no data and the 200 K
value is held (the owner's decision, D30; the value itself is unchanged). A thermal run in which the substrate
goes above 200 K now prints it, once per place in the code. The run report's plot of the law up to 300 K does not
trigger it. The full paragraph is under 0.57.0, "Hastelloy's thermal conductivity above 200 K".

## 0.59.0 (`pc="hlu"` is the 2D default of `compress=` from 10 000 unknowns, D31; the held n temperature of the Ic fits is recorded)

- **A `Model2D(compress=...)` with 10 000 unknowns or more now takes the hierarchical factorisation as
  preconditioner** unless `pc=` says otherwise; below, the near-field LU as before (`em2d.model.PC_HLU_FROM`).
  The owner's decision on the measurements of 0.58.0. **A run above the threshold gives the same result in
  fewer iterations** (both paths stop on the same true residual; 1e-10 on the block coil), so its iteration
  and factorisation counts are not those of 0.58.0: `stats["sparse_factorisations"]` is then about one per
  Newton system. To have the old behaviour: `compress=dict(pc="near")`.
- **One geometry stands behind the threshold** (the 14 T block coil: slower at 4560 unknowns, 1.8 to 4 times
  faster at 15 200, 19 times at 45 600). A cross-section on which it does not pay would show in
  `stats["hlu_factor_s"]` and in `model._hodlr.info()["setup_s"]` being a large part of the run.
- **`Model3D` is unchanged**: `pc="hlu"` stays an option there (the entry below says why).

## 0.58.0 (the hierarchical factorisation as preconditioner of the compressed solvers, `compress=dict(pc="hlu")`; D29)

`compress=dict(pc="hlu")` in `Model2D` and `Model3D`: the Newton systems of the compressed path preconditioned
by a hierarchical factorisation of the whole operator (`linalg.hodlr`) instead of a sparse LU of its near field.
The default is unchanged. The numbers are in `docs/dev/PERFORMANCE.md`, "The hierarchical factorisation".

- **In 2D it is what to use from about 10 000 unknowns** (where `compress=` itself begins to pay): on the 14 T
  block coil the iterations per Newton system are 2.6 / 3.9 to 5.4 / 8.1 at 4560 / 15 200 / 45 600 unknowns
  where the default preconditioner needs 6.8 / 29 to 45 / 240, and the runs are 4 and 19 times faster at the
  two larger sizes (at 4560 it is slower: 1.6 s against 0.7 s, the compression). (Since made the default from
  10 000 unknowns: the entry above.)
- **What is left of the iterations in 2D is what the preconditioner leaves out:** the Kc(B) term of the
  Jacobian and the iron's low-rank term, as in the default preconditioner. With a constant Kc and no iron a
  new factorisation needs 1 to 2 iterations at any size (`tests/unit/test_hodlr.py`).
- **A new factorisation is made for nearly every Newton system in 2D**, because it costs about as much as one
  iteration (0.04 s at 15 200 unknowns, 0.11 s at 45 600). `stats["sparse_factorisations"]` counts them, and
  `stats["hlu_factor_s"]` is their time. The compression they all start from is done once, at the first Newton
  system of a run (not in the model's set-up time): 4 s at 15 200 unknowns, 14 s at 45 600, 30 s at 91 200,
  single thread, in Python.
- **In 3D it lowers the iterations everywhere and pays in time in one case of three.** A stack of 12 tapes
  that fills a volume (8843 unknowns): 1203 iterations against 1627, 159 s against 233 s, 4.8 GB against
  6.3 GB. The no-insulation double pancake at 31 214 unknowns: 96 against 160, but 102 s against 48 s and
  9.3 GB against 6.7 GB. Twelve tapes of 1.5 m on needle elements: 495 against 784, 14 s against 7 s. Two
  reasons. (1) In these runs the iterations come from the resistive Jacobian changing between Newton steps
  while the preconditioner is kept, not from the far field: with a new preconditioner at every system the
  near-field LU needs 2.2 iterations per system and the hierarchical one 1.2 (stack of 6 tapes). There is
  little for it to win. (2) A factorisation is not cheap there: a plane through a wound coil cuts every turn,
  and what the sparse part (resistive term, contacts) has across a cut enters the block exactly, one column
  per unknown on the cut: rank 388 from the inductance and 665 from the sparse part at the first cut of 10
  turns. On straight tapes the rank is the same at every level (132 for 12 tapes of 1.5 m, whatever their
  length), which is the case the format is made for. It wins on the stack because the sparse LU of a near
  field with hundreds of pairs per triangle is worse still. **Leave the default in 3D**, and try `pc="hlu"`
  where the default's factorisation is what takes the memory.
- **Its cost follows the number of unknowns at a cut, not their total.** Fine for cross-sections, windings and
  cables. A conductor that fills a volume compactly has N^(2/3) unknowns at its cuts: a stack of tapes as thick
  as it is wide had rank 1302 at 8843 unknowns, 600 MB of factors and 2.4 s per factorisation. Beyond some
  10^5 unknowns of that kind the format to build is the one with strong admissibility (D29); `model._hodlr.info()`
  shows the ranks per level.
- **Not with volume conductors:** `Model3D(volume=..., compress=dict(pc="hlu"))` is refused, and `VolumeModel`
  has no such option. The frequency-domain solve (`em3d.ac`) keeps its own preconditioner.
- **With contacts the unknowns of one mesh node are kept in one cluster**, and must be: see D29. This is done
  by the model. Whoever uses `linalg.hodlr.Hodlr` directly on a saddle-point matrix passes `groups=`.
- **`pc_tol` is relative to each block of the operator scaled to a unit diagonal.** 1e-3 is the default; 1e-4
  needed 100 iterations for 179 at 45 600 unknowns, with 151 MB for 91 MB of compressed operator and the same
  run time. Looser than 1e-3 has been tried at 4560 unknowns only (1e-2: 35 iterations for 14).
- **Double precision only**, and the compression runs on one thread; both are a factor of two that has not
  been taken.

## 0.57.0 (raw and self-field-corrected critical-current fits; Kc(B) on needle elements; a source field from a table)

### Critical-current fits: raw and self-field corrected (the branch `kc-fitting`, merged 2026-11-29; D26, D27)

- **Until this version every shipped critical-current fit counted the self field twice in our solvers.** The fits
  are of the measured Ic against the APPLIED field, and `Model2D` (and `Model3D` with `self_field`) add the sheet
  currents' own field before they evaluate Kc. In the measured bridges this puts Ic 5-8 % low at zero field, and
  3-12 % low in the ab peak up to 8 T at 20-40 K (`docs/dev/KC_SELF_FIELD.md`). The raw fits are unchanged and
  stay the default of `senatore.superox/ffj`. The corrected ones are `self_field="corrected"`. **Ask the user**
  which they want. Effect on loss, measured: a 4 mm strip at 77.5 K with 100 A at 50 Hz loses 5.3 % less with the
  corrected fit; a stack of ten tapes at 20 K in 0.2 T at 50 Hz, 4.1 % less (`examples/self_field_fit_loss_report.py`).
- **"High field" is the applied NORMAL component, not |B|.** The correction vanishes where B |sin(angle from the
  tape plane)| is well above the bridge's edge self field: 0.7 T (SuperOx) and 1.1 T (FFJ) at 20 K, a few tens of
  mT at 77 K. At 20 K and 1 T applied 15 deg from the plane, the SuperOx correction is +15 %, in the data as in the
  law.
- **In the ab peak the correction stays at high field.** The self field tilts the local field out of a peak 2-3 deg
  wide, so the corrected peak is sharper and up to 24 % higher (99th percentile of the factors, >= 1 T, <= 70 K).
  It is also where every fit is weakest: 5-6 % rms within 4 deg of the peak at >= 2 T, worst points 16-20 %, raw
  or corrected.
- **Kc at zero LOCAL field is the law's form, not the data's.** No bridge has a region at zero field big enough to
  measure it. The corrected Senatore law lifts Kc at B -> 0 by 1.12-1.20 (FFJ) and 1.32-1.44 (SuperOx); a Kim
  form fitted the same way gives 1.35 at 20 K, as does Pracht's FE (x1.34). Anything that depends on Kc below
  about 0.3 T in a model inherits this.
- **The bridge n is not the local n.** The bridge's n is up to 30 % higher at low field: n ratio median 1.2-1.3 at
  zero field, extremes 0.8-2.2 at a few low-field points. The corrected n fits use the local n (rms 12.5 % in
  ln n, raw 14 %).
- **The correction iteration does not reach its tolerance** (3e-4 relative in the bridge Ic). After 30 iterations
  the bridge Ic still moves by 6e-4 (FFJ) and 1.9e-3 (SuperOx) per iteration at the 99.5th percentile, in the two
  directions above that the data do not fix. The files record `converged: false` and the history.
- **The correction assumes** a thin sheet (the field is the mean of the two faces, as in the solvers), uniform
  across the width, long, at the set temperature and set angle. It is the sheet law of OUR solvers, not the film's
  local Jc.
- **The mismatch warning is not yet raised by the solvers.** `sheet.self_field_check(law, self_field_on)` and
  `sheet.warn_self_field` exist; `Model2D`/`Model3D` do not call them yet (left to the solver work).
- **No corrected EXTENDED fit** (4.2 K, 19 T). `extended=True` with `self_field="corrected"` raises.
- **The Pracht family is ours.** Its kernels, skew and range map are our choices; the talk's 88 numbers do not
  reproduce the data with them and are not shipped. The form is closed in T and has no n. Against the data:
  median 1.8-2.6 %, 95th percentile 7-9 %. That is a worse median than the Senatore fits (0.5-1.5 %) and a better
  tail (Senatore 9-10 %).
- **`Model2D` and `Model3D` warn at construction where the fit and the model do not match**
  (`materials.SelfFieldMismatchWarning`, 0.57.0): a raw fit with the self field on (the default for a
  field-dependent law), or a corrected fit with `field_ops=False` / `self_field=False`. One warning per law;
  silent for a matching pair and for laws that are not built on a measured fit (a Kim law, a table, a constant).
  **Every existing script that uses a shipped raw fit with the self field on now prints this warning**, which is
  the point: choose `self_field="corrected"`, or silence it with
  `warnings.simplefilter("ignore", SelfFieldMismatchWarning)` once the choice is deliberate. No number changes.

### The solvers

- **The field for Kc(B) knows the needle now** (roadmap N4 a; `field.SheetField(needle_far=q)`). The field
  evaluation took a triangle as ONE point in its far field and so had to be exact for every pair within four of
  the source's LONGEST edges: on tapes meshed with long, thin triangles that is half of all pairs, whatever the
  inductance's operator did. A needle (aspect above 10) is now q points along its median, as in the operator's
  far field (0.54.0), and exact only for the centroids within 8 widths of its axis or closer to it than 3/8 of
  its length. `Model3D(pair_rule="extruded", compress=dict(needle_far=10))` gives the field the same q by
  itself; `field=dict(needle_far=0)` keeps the old evaluation. Ordinary triangles are not touched (the same
  numbers to the bit).

  | stack of 4 mm tapes 0.3 mm apart | exact pairs per triangle | field set-up | its memory | peak of the run |
  |---|---|---|---|---|
  | 12 tapes of 1.5 m, 5760 triangles: before | 2021 | 18.5 s | 233 MB | 3.5 GB |
  | after | 562 | 4.6 s | 69 MB | 2.3 GB |
  | 24 tapes of 14 m, 24 192 triangles: before (counted, not run) | 4206 | | 1.8 GB | |
  | after | 1138 | 46 s | 567 MB | 3.5 GB |

  Accuracy against the exact field of every pair (768 needles of aspect 100): 4.6e-5 of the largest field, the
  one-point evaluation 2.7e-5; the loss of a ramp with a Kim law on the 12 tapes the same to 3e-8. One
  evaluation takes 8 ms at 5760 triangles (10 ms before) and 43 ms at 24 192.
- **A source field from a table** (`kernels.tables.FieldTable3D`, `FieldTable2D`; asked for by the owner, decided
  as D28): the field of a magnet computed or measured elsewhere, on a regular grid, in place of coils or of a
  uniform field. 3D: `Model3D(sources=[FieldTable3D(x, y, z, B=...)])` with `run(source_currents=)` as its
  scale against time. 2D: `Model2D(aext=FieldTable2D(u, v, B=..., scale=f))`, Cartesian and axisymmetric.
  - **Give B, A or both.** The equations need the vector potential; from B alone it is integrated in the
    Poincare gauge about `origin`. A uniform field as a table is then the model's own uniform field (runs equal
    to 1e-7); a loop's field tabulated on 1 mm gives the loop's loss to 2e-4.
  - **A table's flux density is in Kc(B)**, in 2D too. The field of an `aext` given as a plain FUNCTION still is
    not (as before, and as in the research code): prefer a table, or give the function a method `B(t, x, y)`.
  - **Outside the grid a table raises** ("outside the table", with its bounds): nothing is extrapolated and
    nothing is held at its edge value. Make the table larger than the model (with iron: than the iron).
  - **A table that is not a magnetic field is refused** when A has to be integrated from it: max |div B| h /
    max |B| above 0.05 (swapped axes or components do that). `check=False` takes it anyway.
  - **What B alone cannot give:** the gradient part of A. It does not matter for currents that close inside the
    model. It does for the voltage along an open conductor and, in 2D, for a conductor whose return is not in
    the model: A = 0 at `origin` then says where the return is. Give A where that matters.
  - Not built: tables that change SHAPE in time other than as a sum of tables with their own scales; grids
    that are not rectangular; a table as the source of a volume conductor in 2D (there is none).
- **Still so:** the whole run on 24 tapes of 14 m with a Kim law takes 231 s to set up the operator and 288 s for
  a ramp of 10 steps (65 Newton iterations), against 54 s for the ramp with a constant Kc: with Kc(B) the
  Newton iteration takes more linear solves, the field evaluation itself is 75 calls of 43 ms. dKc/dx in the
  3D Jacobian (N4 b) is not built: on these stacks no step fell back, so nothing measured here says it pays.
  `SheetField.at_points` (fields off the sheets) is unchanged: a direct sum, exact within four lengths.

### Where a material function returns the value at the edge of its range without saying so (a list; nothing changed)

Asked for by the owner ("I don't know what a silent clamp is"). A *silent clamp* is this: a material law is a fit
or a table that is valid between two limits (4 K and 300 K, say). Asked for a value outside, the function does
not fail and does not warn: it quietly uses the nearest limit instead and returns the value THERE. A run that
leaves the range then goes on with a property that is frozen, and nothing in the output says so. D11 asks that
such places be known. They are, in `rebco_ai.materials` as of this version (`senatore`, `pracht`, `rri`,
`bridge` and the fitters audited separately, after the rest; their rows are the last ones of the table):

| function | valid | outside it | when it matters |
|---|---|---|---|
| `copper.cv_cu` (heat capacity of copper) | 4 to 300 K | the 4 K value below (the `Copper` law then scales it by T / 4, so it does go to zero), the 300 K value above | a quench that heats copper above 300 K: the heat capacity stops rising, the temperature is overestimated (conservative) |
| `copper.k_cu_nist` (thermal conductivity of copper) | 4 to 300 K, RRR 50 to 500 | the edge value in T; a copper of RRR 30 gets the RRR 50 curve, one of RRR 1000 the RRR 500 curve | low-RRR stabiliser (conduction overestimated: optimistic); above 300 K. **Since 0.122.31 it warns outside RRR 50 to 500 and is no longer what `thermal.Copper` takes by default** (the closed form, any RRR); it is the source `NIST-RATIONAL` |
| `copper.rho_cu` (resistivity of copper) | 1 K upwards | below 1 K the 1 K value (harmless: it is flat there) | never in practice |
| `copper.rho_cu`, magnetoresistance | field above about 0.03 rho / 1.55e-8 T | NOT a clamp: continued as B^2 towards zero field, said in the function's text | |
| `thermal.NistPoly.k` (G10, Kapton, stainless steel, ... : NIST fits) | 4 to 300 K | the edge value | insulation above 300 K in a quench: conductivity frozen |
| `thermal.NistPoly` heat capacity | 4 to 300 K | T^3 below 4 K (a continuation, not a clamp); the 300 K value above | above 300 K, as copper |
| `thermal.Hastelloy.k` | measured 4 to 200 K | **above 200 K the 200 K value is held** (below 4 K the paper's own law); a `MaterialRangeWarning` since 0.59.1 | decided in D30, see below |
| `thermal.Hastelloy` heat capacity | tabulated 1 to 400 K | the edge value (said in its text) | above 400 K |
| `thermal.Law.h` (enthalpy, every material) | the table 1 to 1000 K | the edge value: above 1000 K no more enthalpy is stored | a run that reaches 1000 K has other problems |
| `critical_current.KcTable` (Kc from a user's table) | the table's fields | the first and the last field's value are held; said in its text and its source line | a field above the table's last: Kc stops falling (optimistic) |
| `critical_current.KcOfT` (Kc between models at several temperatures) | the lowest to the highest temperature given | the first model below, the last above; said in its text | above the highest temperature the conductor keeps the critical current it had there: put a model that is nearly zero at the top |
| `critical_current.KcLinearT` (linear Ic(T) to Tc) | T0 to Tc | no more than the T0 value below T0; a floor of 1e-4 of it above Tc (so that the solver has no division by zero) | below T0 the gain in Ic on cooling is not counted (conservative) |
| `critical_current.fleiter_jc` | below the irreversibility field | B / B_irr is held at 0.999999: Jc goes to (nearly) zero, which is the physics | |
| `sheet.KcFromFit`, `Bfloor` | fields above `Bfloor` (default 1 mT) | below it the fit is evaluated AT `Bfloor`: measured fits rise steeply towards zero field | every run: the sheet's own low-field regions; it is a stated parameter, in the run report |
| `sheet.PowerLawFitN`, n value | `nmin` to `nmax` (3 to 60) | n is held at the limit; `n_clipped` / `n_seen` count how often | where the count is large the creep rate is the limit's, not the data's |
| `sheet.PowerLaw`, above `xmax` Kc (3 Kc) | | continued as a straight line (not a clamp; for Newton iterates only) | |
| `bh.BHCurve` | the table's B | beyond the last point continued with the last segment's slope (not held) | deep saturation: check the last points of the curve |
| `senatore.SenatoreFit`, Ic below the lowest fitted temperature (15 K SuperOx, 20 K FFJ; 4.2 K for the extended fits) | the fitted nodes | raises unless `extrapolate=True`; then continued with the log-rate of the two lowest nodes (not a clamp), with a `MaterialRangeWarning` since 0.68.0 (D36). `t_extrap="clamp"` holds the lowest node's Ic: opt-in, in `params` | a run below the data: see the measured extrapolation errors in the class text |
| `senatore.SenatoreFit`, **n below the lowest temperature of the n data** | the n data | **the n model's temperature terms are held at that temperature** (n still follows Ic). Said in the source notes of the EXTENDED fits; for every fit since 0.59.0 also in `params()["n_T_held"]` (and so in `info()` and the run report), which was not recorded before | a 4.2 K run on a plain fit: the creep rate uses the 15 K (SuperOx) or 20 K (FFJ) temperature dependence |
| `senatore.SenatoreFit`, above the highest fitted temperature (85 K) | up to 85 K | default `t_high="tc"`: Ic continued to zero at Tc = 88.2 K (not a clamp), n held at its 85 K value up to Tc and 1 above, said in its text. `t_high="hold"` holds Ic at its 85 K value and never reaches zero: opt-in | a quench past 85 K with `t_high="hold"`: the tape never goes normal |
| `senatore.SenatoreFit`, above `Bmax` (8 T; up to 19 T on the extended fits) | 0 to `Bmax` | raises unless `extrapolate=True`; then a power law in B with a minimum slope (not a clamp), with a `MaterialRangeWarning` since 0.68.0 (D36) | a run to 14 T: 20-40 % over a factor 2.7 in field |
| `pracht.PrachtFit`, Ic outside the fitted T or B | the fit's `T_range`, 0 to `B_range` | raises unless `extrapolate=True`; then the closed form's own continuation (not a clamp) | |
| `pracht.PrachtFit`, **n with `extrapolate=True` outside the fitted temperatures** | the fit's `T_range` | **the n fit is evaluated at the nearest end of the range**: at 4.2 K the FFJ fit gives the same n as at 20 K for the same Kc (17.0 at 300 kA/m, checked). Said in its text and in `params()["n_T_held"]` since 0.59.0; before, the text said only "the form's own continuation" | as the `SenatoreFit` row above |
| `senatore.components`, `pracht.ic_per_width`: (1 - B / B_irr) | below the irreversibility field | held at 0: Ic is zero above B_irr, which is the physics (as `fleiter_jc`) | |
| `fitting.correct_self_field`, per-row factors | `clip` = (0.5, 2.5) | factors outside are set to the limit and COUNTED (`clipped` in the file: 0 in both shipped corrections). A row outside the fit's temperatures, or one where the law is zero, keeps factor 1: in the shipped files only the self-field points above 85 K (4 SuperOx, 2 FFJ). Factors are stored to 7 digits, so off the ab peak at high normal field many read exactly 1 | |
| `rri.load`, `bridge.Bridge`, `fit_ic`, `fit_n`, `fit_fleiter`, `fit_pracht` | | no clamp: the fitters fit only the rows they are given; their parameter bounds are fit bounds (`fit_pracht` reports the coefficients `at_bound`) | |

**Hastelloy's thermal conductivity above 200 K: decided (DECISIONS D30).** The source (Lu, Choi and Zhou, J. Appl. Phys. 103, 064908,
2008) measured it from 4 to 200 K, with +-20 % as the authors' own estimate, and could not measure above 200 K
(radiation losses in their set-up). The code holds the 200 K value (10.6 W/(m K)) from there up. By the paper's
own curves that is low by an unknown amount: the measured total and its electronic part are both still rising at
200 K. How low is NOT known here: no second source was looked up for this list (the alloy maker's data sheet
gives room-temperature and higher values, and whether they join the measured curve at 200 K has to be checked,
not assumed). It matters for one kind of run: a quench or a normal zone in which the substrate goes above 200 K and conducts heat along the tape. The
choices, for the owner: (a) leave it and keep it documented (conservative for hot spots: less heat is carried
away); (b) continue it with a stated high-temperature source (the alloy maker's data sheet), marked as a second
source; (c) raise an error or a warning above 200 K. The owner chose (a) with a warning: the 200 K value stays held, no second source is used, and since 0.59.1 `k_hastelloy` (and so `thermal.Hastelloy.k` and every `Layup` with it) gives a `materials.MaterialRangeWarning` when evaluated above 200 K. Python shows it once per place that triggers it; the value is unchanged.

**What is not on this list because it already says so at run time:** nothing does. None of the functions above
warns or counts when it is evaluated outside its range, except `PowerLawFitN` (its counters) and, since 0.59.1, Hastelloy's k (a warning). The Ic fits refuse
instead: `SenatoreFit` and `PrachtFit` raise outside their data unless `extrapolate=True`, and record that flag
in `params`. The held n temperature of the two rows marked above is recorded as `n_T_held` since 0.59.0 (None when T is
inside the n data). A run report
records each law's stated range (`T_range`, the source's validity line), not whether the run stayed inside it.
Recording the temperature and field range a run actually visited, next to each law's stated range, would close
that without touching any function; it is not built.

## 0.56.2 (the T² cable's stations by the slope of the notch edge)

Asked for by the cable project (its request 9, the owner's wish): `t2_paths` put a row 2 um long across every wall
position of every notch, and rows every `dz_fine` over the whole mouth.

- **`t2_cable(..., stations="slope")` / `t2_paths(stations="slope")`**: the rows of a notch by how far the tape's
  edge moves sideways from one row to the next: at most `edge_step` (`t2_cable`: half an element's width;
  `t2_paths`: w / 32), rows no shorter than `dz_min` (default `dz_fine` / 5) and no longer than a twelfth of the
  level change (at least `dz_fine`, at most `dz_coarse`). A wall with a height is ONE row of length `dz_min`; a
  notch that is rounded all the way (`rf` = depth / 2, `lm` >= 4 `rf`) has no such row. The rows are the same
  either side of a crossing; the mouth's edges are stations; crossings, levels and widths are unchanged.
- **The default is still `stations="walls"`**, the research code's rows: its reference mesh is reproduced node for
  node, and results made on it stay reproducible. A new study should say `stations="slope"`.
- **What it buys** (the cable project's `t2_ladder`, 20 mT, the first 40 of 150 steps, toolkit scheme, laptop):

  | notch | stations | triangles (res 0.5) | shortest row | smallest triangle | Newton per step | Kc fallbacks | run |
  |---|---|---|---|---|---|---|---|
  | fillets 0.2 mm, mouth 1 mm | walls | 6912 | 1 um | 1.4e-10 m^2 | 14.7 | 13 | 55 s |
  | | slope | 6336 | 20 um | 2.7e-9 | 7.8 | 3 | 22 s |
  | fillets 1 mm, mouth 4 mm (rounded) | walls | 14 736 | 1 um | 1.9e-10 | 12.8 | 18 | 132 s |
  | | slope | 10 704 | 20 um | 3.6e-9 | 5.2 | 0 | 23 s |

  With the primal-dual iteration: 8.8 -> 5.8 and 8.4 -> 4.2 per step. At resolution 1 the rounded notch has
  31 104 triangles in place of 56 448 and takes 4.8 iterations per step.
- **A notch with a wall stays harder than a round one.** The row across the wall is `dz_min` long whatever the
  rule. At resolution 1 (10 um) the default notch takes 14.9 iterations per step with 12 fallbacks in 40 steps
  on the slope mesh (365 s); on the walls mesh 29.8 per step, 23 fallbacks, 11 steps rejected and 1035 s. So the
  rule halves the work there too, but a round notch at the same resolution takes 4.8 per step and no fallback.
  Shorter rows cost again: `dz_min` = 5 um with half the edge step at resolution 0.5 gives 11.4 per step.
  Whether the cable gets the round notch is the owner's design question, not the generator's.
- **Do not read a loss off these runs.** The loss of those first 40 steps differs between the two station rules by
  4 % (default notch) and 27 % (rounded) at resolution 0.5, and that number is not converged on either mesh: on
  the slope mesh it is 6.24e-6 J at resolution 0.5, 6.33e-6 and 7.10e-6 with rows two and four times as fine, and
  1.04e-5 at resolution 1 (16 elements across in place of 8, in a field far below full penetration). The two
  rules do come together as the mesh is refined: on the default notch 3.6 % apart at resolution 0.5 and 1.1 % at
  resolution 1 (1.0555e-5 and 1.0670e-5 J). Which is closer to the answer at a given resolution is NOT
  established here; it needs a whole period on a mesh converged across the tape, which is the cable project's
  kind of run. (The walls mesh of the rounded notch at resolution 1, 56 448 triangles, was not run.)

## 0.56.1 (the 3D iron's linear solve: a near miss is no longer redone densely)

- **About a third of the iron's linear solves were thrown away and done again the expensive way.** The Newton
  system on the surface unknowns is solved by GMRES to 1e-11. GMRES stops on its own estimate of the residual and
  is then judged on the true one, which at that level is rounding: it came back with 1.1e-11 to 1.9e-11, was
  reported as not converged, and the Schur complement of the interior was formed densely instead (one sparse
  solve per surface unknown): a fallback written for solves that really fail, there since the iron was ported. Now an
  iterate whose true residual is below 1e-9 is taken (the Newton iteration stops at 1e-9 of its own residual and
  corrects the rest); one that is not still goes to the dense solve. Measured: a brick of 23 040 tetrahedra over
  14 source fields, 21 fallbacks in 118 Newton iterations before and none after; a ring of 82 944 tetrahedra,
  solve 91 s -> 30 s; its quarter as a sector 2.7 s -> 1.6 s. Results move by less than 1e-9.
  `fe.stats["gmres_near"]` counts the iterates taken this way, `gmres_fallbacks` the dense solves that remain.

## 0.56.0 (the 3D iron in a sector)

- **`Iron3D(images=sector_images(n, antiperiodic))`, alone or joined with mirrors, is taken now** (it was refused;
  decided in D25, as built in `docs/dev/SECTOR_SYMMETRY.md`). Iron that goes all the way round is meshed as one
  sector. Its two cut faces are found (flat faces of the mesh whose turned image lies in another face of the
  mesh), are not surface, and are tied: the potential on one is s times the L2 projection of the other's turned
  trace, so that **the two faces need not have the same mesh**; the master is the face with fewer nodes.
  `Model3D(..., images=, iron=)` takes such an iron with the same images. One sector against the whole body:
  1e-13 to 2e-10 in the field, linear and saturated, for n = 2, 3, 4, 6, a ring and a solid cylinder, with a
  mirror; sheets with their iron, periodic and antiperiodic: 1e-7. A quarter of a ring (20 736 tetrahedra, 2304
  boundary triangles) sets up in 0.7 s and solves in 2.7 s where the whole ring takes 10.9 s and 91 s.
- **Corrected: a half-turn symmetry (`sector_images(2)`) with iron across the plane was accepted and wrong** in
  0.53.0 to 0.55.3. A rotation by pi is a diagonal map, so it passed the check that refused rotated images, and
  the two halves of the cut plane were left as surface of the iron: a slit of zero width through the yoke, with
  the boundary elements of both sides on top of each other. Found by reading the code while building the tie; no
  test or documented run used it. They are cut faces now, tied like any other.
- **How to recognise that the tie was made:** `fe.ties` (one entry per pair of cut faces: master and slave nodes,
  their counts) and `cut_faces` in the run report; `fe.nt` is the number of surface triangles WITHOUT the cut
  faces. Iron that was meant to go round and shows no tie did not have its end faces exactly in the two planes
  2 pi / n apart (the test is 1e-7 of the body's size), or not flat.
- **Refused, with a message:** cut faces whose areas, or whose overlap after the turn, differ by more than 1e-6
  (not the same face); a slave face whose rim nodes are more than 5 % of an edge off the master's rim; a node on
  more than one pair of cut faces.
- **Where the faces differ, the result is another discretisation, not the same one.** With nodes moved by a tenth
  of the face on one side the reaction field differs by 2.2e-3 from the sector with equal faces, and by 4.7e-4 on
  a mesh twice as fine. A node added at a triangle's centroid changes nothing at all (1e-16: the projection puts
  it on the plane of its triangle).
- **Two choices the proposal had not spelled out**, made here and listed for the owner in `SECTOR_SYMMETRY.md`:
  the source's surface potential is carried from rim to rim by linear interpolation, not by a projection; and
  the constant that it leaves free is found by walking the surface with the ties' signs.
- **Not built:** a period along the axis is not tied (iron that spans a period ends at the period's planes, as
  before); a volume conductor with rotated images; sheets or contacts across the cut; helical symmetry.
- **Seen while timing, older than this version; changed in 0.56.1:** the iron's linear solve (GMRES on the surface
  unknowns, preconditioned by the LU of the surface block) is asked for 1e-11 and sometimes does not get there
  in its 600 iterations; it then forms the Schur complement densely, which costs as much as several solves (on a
  brick of 23 040 tetrahedra a solve of 7 Newton iterations takes 0.93 s without and 1.3 s with two such
  fallbacks; on a ring of 82 944, 4 fallbacks in 11 iterations and 91 s). Which solves fall back changes with
  rounding (0.55.3 and 0.56.0 take them at different fields, equally often: 6 and 5 times in 14 solves).
  `fe.stats["gmres_fallbacks"]` counts them. The tolerance is far tighter than the Newton iteration's 1e-9 needs.

## 0.55.3 (the Newton iteration where Kc falls under the state, and on very small elements)

Reported by the cable project (roadmap N9): its T² cable stopped in step 6 of a loop that sets Kc once per step,
with the primal iteration, the primal-dual one and every halving of the step.

- **A step that starts with elements far above their Kc did not converge, and no shorter step could help.**
  When Kc is lowered under a converged state (a defect switched on, a quench front, a loop of your own that sets
  `model.kc` between steps) an element can start the step at many times its new Kc. From K = x Kc the primal
  iteration comes back by a factor (1 - 1/n) per iteration: n ln(x) of them, 33 from 10 Kc at n = 25 and more
  than the limit of 60 from 100 Kc; the start does not depend on the time step, so `run`'s halving ended in "the
  step collapsed". The primal-dual iteration began such an element at its own E = Ec x^n, a source in the first
  linear system that nothing answers, and with its update cut to 2 Kc of each element it needed about x / 2
  iterations. **Now** `step` takes a step with a bare power-law element above 3 Kc at its start with the
  primal-dual iteration (`model.stats["pd_starts"]`; not while Kc is inside the Newton iteration, where `run`'s
  second attempt with Kc held gets it), and that iteration begins such elements at its threshold, as it treats
  an overshoot. The four most loaded triangles of a strip losing Kc between two steps: to a tenth, 33 -> 9
  iterations; to a hundredth, failed -> 5. The root is the old one (1e-7 of the stream function against the
  primal iteration given 400 iterations).
- **On elements far smaller than their neighbours the primal-dual iteration crawled or wandered.** A triangle
  microns wide (the wall of a T² notch) has no inductance to speak of and, below Kc, no resistance: the
  linearised system sends through it whatever its neighbours cannot carry, tens to thousands of Kc. The update
  was then cut to 2 Kc OF THAT ELEMENT, a few percent of the step for the whole model, and one such element was
  put right per iteration. **Now** an update beyond 10 Kc somewhere is taken in full: every element it overloads
  becomes critical at once (the linearisation point pulled back to the threshold), and the next system has them
  all stiff. That needs the update to be right, and on the compressed path it was not: the linear systems are
  solved to a forcing tolerance that follows the residual, which here is a model residual that jumps as elements
  change sides. Those systems (and only those: for every system it costs 3.8 times the run on the same cable in
  an ordinary field) are solved to 1e-4. Updates below 10 Kc are cut to 2 Kc as before, so runs that never
  meet such an update are unchanged, iteration for iteration (the four cases of
  `tests/unit/test_em3d_newton.py`: 134, 311, 155, 326 before and after).
- **Measured on the cable project's case** (`t2_ladder`, 6912 triangles, 20 mT, its own loop with Kc from an
  emulated point-source field of up to 3.2 T on the notch walls): 0.55.2 fails in step 6; 0.55.3 takes all 188
  steps in 2760 Newton iterations (14.7 per step, at most 51) without repeating or halving one. In small, without the cable project:
  `test_narrow_elements_and_a_kc_that_falls_in_every_step`. Tables in `docs/dev/PERFORMANCE.md`.
- **Not changed, and still so:**
  - the T² cable in the toolkit's own scheme takes 15 Newton iterations per step where stacks take 4 to 8. Two
    causes (PERFORMANCE): a third of its steps fall back from the iteration with Kc inside (no dKc/dx in the
    Jacobian), and the small triangles cost the primal iteration 11 per step with Kc held. `model.newton = "pd"`
    takes 9 there, with Kc held at the extrapolated state and corrected in passes (the loss differs by 4e-4);
  - the step with a circuit network (`run(network=)`) has neither the primal-dual iteration nor these rules: its
    update is cut to 2 Kc of each element and it has no line search. A Kc that falls far under the state will
    stop it as it stopped `step`;
  - the primal iteration itself still cuts its update to 2 Kc of each element before its line search;
  - GMRES can fail to reach 1e-4 in its 200 iterations on such a step (9 of 2800 systems on the case above:
    resistances that differ by twelve orders of magnitude between neighbours, and a preconditioner factorised
    for an earlier state). The warning is printed and counted (`gmres_failures`); the step converged each time.
- `model.pd_overshoot` (3), `model.pd_cap` (2), `model.pd_full` (10), `model.pd_eta` (1e-4): the rules above.
  `pd_overshoot = None` and `pd_full = None` give the iteration of 0.55.2.

## 0.55.2 (the memory of a set-up with needle elements)

- **The set-up of a model on needle elements took a kilobyte of working memory per near pair** where the pair
  itself is stored in 12 bytes: the recognition of translated pairs (which lets one pair of every set of
  translates be integrated) was written as array expressions on copies of every pair's vertex coordinates. It now
  works on the mesh itself, in compiled loops, and the candidates for near pairs are searched a million at a
  time. Peak of the process on 12 tapes of 1.5 m (9216 triangles, operator 0.17 GB): **4.4 GB -> 1.6 GB**, the
  set-up 24 s -> 21 s, the run unchanged iteration for iteration.
- **On 24 tapes of 14 m (24 192 triangles, operator 0.8 GB) the peak is still 5.7 GB** (5.9 before). There it is
  spread: about 2 GB while a range of rows is integrated (two million pairs at a time; smaller ranges save
  0.3 GB and cost twice the set-up time, because fewer translates meet in a range), 1.6 GB for the near part
  held twice while it is assembled and the preconditioner's pairs, 0.6 GB for the preconditioner's matrix,
  0.3 GB for its factorisation. Plan 6 GB per 25 000 needle triangles in a stack this dense.
- `kernels.needles.segment_distance(P0, P1, Q0, Q1, I, J)` takes index arrays.


- **The needle far field (`compress=dict(needle_far=10)`) no longer costs GMRES iterations on long tapes.** With
  it a pair is near by the needles' width, and the preconditioner, which held the near pairs only, had lost the
  needles of the other tapes of the same row: metres long, a millimetre apart, and what a row's current
  distribution is decided by. It now also takes the pairs within its reach that are not near, with the far
  field's value. On 24 tapes of 14 m (10 944 triangles), the same code but for this: **2705 GMRES iterations and
  22 factorisations before, 574 and 4 after; the run 41.8 s -> 9.2 s**, the loss the same to 7 digits. (The 9656
  iterations noted under 0.54.0 were this.)
- **Its default reach is one length (`pc_factor` = 1 with `needle_far`, 2 otherwise).** On 24 tapes of 14 m with
  12 elements across (24 192 triangles):

  | | set-up | operator | GMRES | run |
  |---|---|---|---|---|
  | point far field | 701 s | 3.7 GB | 1424 | 248 s |
  | needle far field, reach 2 | 395 s | 0.8 GB | 1261 | 90 s |
  | needle far field, reach 1 (the default) | 316 s | 0.8 GB | 1511 | 54 s |

  The same loss to 3e-6 in all three. On 12 tapes of 1.5 m: 784 iterations and 6.1 s with reach 1, 797 and 10.6 s
  with reach 2. A reach of half a length is too short (twice the iterations).
- **Long straight tapes should be run this way now**: `Model3D(mesh, law, pair_rule="extruded",
  compress=dict(needle_far=10))` on a mesh from `graded_nodes` (`USAGE.md`).
- **Not solved: the memory of the set-up.** The process peaked at 5.9 GB on that case where the operator is
  0.8 GB. It limits the size before the operator does. (0.55.2 looked into it: see there. The cause given here
  at first, the candidates for near pairs, was a guess and only part of it.)
- **TEAM 7 on a GPU** (48 340 unknowns, five periods in the time domain, cluster): 1714 s on 4 cores and a GPU
  against 4917 s for its CPU twin of the same code and minute, both 511 steps: **2.87**. (The afternoon's run on
  another batch node took 3441 s: batch nodes differ that much.) RAT-EC publishes 8.6 min at 51 989 unknowns:
  five times faster per step than this code with a GPU.

## 0.55.0 (the far field on a GPU)

- **`Model3D(mesh, law, compress=dict(device="gpu"))` and `VolumeModel(mesh, compress=dict(device="gpu"))` run
  the far-field products on a GPU** (cupy; `PointHMatrix.to_device`). The blocks of the H-matrices are copied to
  the device once, grouped by shape; every product sends its vectors there and back.
- **Measured, the product alone:** 80 000 points on a wound strip, 3 GB of blocks, on an lxplus GPU node
  (H100 NVL, through the job box): 33.0 ms against 583.4 ms for the compiled product on the node's 4 cores, a
  factor 17.7, equal to 1.8e-15.
- **Measured, whole runs** (cluster, each beside a CPU twin of the same code; the same steps and iterations in
  both): the sphere of the RAT-EC comparison at 73 877 unknowns **606 s against 1320 s (2.18)**, the SCSC cable's
  loss at 50 mT on 14 112 triangles **426 s against 617 s (1.45)**. With that the sphere takes 120 + 606 s on 8
  cores and a GPU where RAT-EC publishes 264 + 582 s at 79 361 unknowns on 64 cores and a GPU. **A small operator
  gains little**: the cable's is 280 MB, its blocks are small and many, and every product carries a transfer.
  Expect the gain where the operator is gigabytes. On a wound coil the far field is 28 to 32 % of a run (a factor
  1.4 at most; not run). The near field, the preconditioner's solves and the field for Kc(B) stay on the CPU.
- **Without cupy or without a device the option is an error** ("no GPU can be used here"), so that a job asked
  for on a GPU does not run for hours on a CPU unnoticed. `device="batched"` is the same product with numpy on the
  CPU: 3 to 4 times slower than the default, there for the tests (the GPU path differs from it by the array
  library only).
- **Memory on the device**: the blocks of a group are padded to the group's largest rank, so the device holds
  somewhat more than `megabytes` of the operator's report. Not measured per case yet.
- **Not on the GPU:** the 2D operators (`KernelHMatrix`), the iron, the needle rule's near field.
- `cupy-cuda12x` is pinned to 14.2.0 for cluster jobs (`cluster/requirements-gpu.txt`). The box's copy changes
  with the next submission from this version; the runner then builds the GPU environment once more (and removes
  the old archive).

## 0.54.4 (Kc(B) inside the Newton iteration at long steps)

- **A step on which the Newton iteration with Kc inside does not converge cost up to 780 field evaluations before
  the step was redone with Kc held; it costs 2 now.** The Jacobian leaves dKc/dx out. Where the self field's hold
  on Kc is strong and the step long (found on the cable project's stack of three tapes in 50 mT with 32 steps per
  period), the Newton update is then no descent direction of the residual with Kc following: no step length lowers
  it, and the iteration stood still for its 60 iterations, each trying 12 step lengths with a field evaluation for
  each. That was 72 % of the run at 3456 triangles. Two changes: the field of the update is evaluated once per
  iteration and serves every step length (the field is linear in the state), and the first exhausted line search
  ends the iteration. Measured on that case with 864 triangles: 22.5 s -> 2.1 s, the loss the same to 14 digits.
  At 13 824 triangles with 120 steps per period: 616 s -> 317 s. The cable project's T² cable (jump variant, 4320
  triangles, 20 mT): 1021 s -> 140 s, 8351 -> 2814 Newton iterations, the loss the same to 1e-4.
  Runs whose steps converge (150 steps and more on that case) are unchanged, evaluation for evaluation.
- **What is not changed: on such a step Kc is held at the extrapolated state** (second order in the step, as
  before 0.46.0), and `model.stats["kc_fallbacks"]` counts them. On the case above that is 14 of 40 steps at 32
  steps per period and none at 120. If the count is not small beside the number of steps, shorten the steps: the
  time integration itself is 1.7 % off there.
- `Model3D.update_kc(..., self_field=B)` takes the field of the sheet currents where the caller has it.

## 0.54.3 (where the time goes; the volume solver's near-field product)

- **`docs/dev/profile_3d/where.py SCRIPT ARGS`** says where the time of any run goes (far field, near field,
  triangular solves, factorisations, the field for Kc(B), the law, heat, set-up). The table for six benchmark
  cases, and what a GPU could buy at most per case, is in `docs/dev/PERFORMANCE.md`: 1.4 to 1.5 on a wound coil,
  2 to 3.5 on cables, volume conductors and the 2D compressed path, from the far field alone.
- **The volume solver's near-field product was serial** (a third of a time-domain run on TEAM 7). It is threaded
  now, as the sheet operator's has been since 0.47.0. Results are unchanged.

## 0.54.2 (what the cable project found: reports of cluster jobs, regions for contacts, the meander's directions)

Found by the first work package of `rebco_cable` (its `docs/TOOLKIT_REQUESTS.md`, 2026-11-28) and changed here.

- **A run report made on the cluster did not name the code**: `rebco_ai: "not installed"`, no commit, and
  `rebco_ai.__version__` was "0+unknown" in a job (the packed copy has no installed metadata and no git), against
  the documentation standard. Now `cluster.submit` packs the version and the git state of the submitting checkout
  with the code, and the package and its reports read them: the report of a job names the version and the
  commit (and shows the diff if the checkout had uncommitted changes). **Reports of jobs submitted before 0.54.2
  do not carry them; the commit is in the job's `job.json` (`code`).**
- **`rebco_ai.__version__` of an editable install** was the version of the day it was installed. It is now read
  from the checkout's own `pyproject.toml`.
- **Helical cables: no contact between two tapes or two layers could be named**, because a contact is between two
  mesh regions and every tape had the same two. `helical_tapes(regions="tape")` and
  `helical_layers(regions="layer" or "tape")` number the regions per tape or layer (2 k: filaments, 2 k + 1:
  grooves). The default is unchanged.
- **`meander_tape`: `info["direction"]` was the direction along the meander, offered "for signed field angles".
  That was wrong**: a signed field angle refers to the tape's crystal axes, which a laser cut does not turn.
  `direction` is now the tape's axis; the direction along the filament is `filament_direction`. (0.54.1 was out
  for an hour; the cable project's DTM cases have a field-independent Kc and are not affected.) New in `info`:
  `filament_edges` (the node columns of each filament's two edges) and `offset` (the meander's displacement per
  row).
- **A meander filament is `wf` wide ACROSS THE TAPE.** At right angles to itself it is wf cos(angle): 0.79 wf at an
  inclination of 38 degrees. A critical current per filament taken from wf alone is 21 % too high there.
- **`KcFromFit(fit, signed=True)` at exactly zero field** evaluates the angle atan2(0, 0) = 0, the field in the
  tape's plane; a fit whose self-field term keeps an angular shape then gives a value that depends on that
  choice (the SuperOx fit at 77.5 K: 0.33 % below its value for a field along the normal). The research code did
  the same. "Kc at zero field" of such a fit is not one number.
- **The research cable study's regression values (its baselines G1 to G7) are not targets for this code beyond
  what the cable project records per case**: that study took the self field for Kc(B) from point sources
  (`TreeBS`, the trap the research notes describe), on tapes 0.1 mm apart. With this code's field the loss of a
  flat-cable case differs by -8.6 % to +5.0 % from the research value; with a point-source field put in its place
  by 0.01 to 0.71 %. With a constant Kc the research code is reproduced to 0.04 % (`rebco_cable/docs/BASELINES.md`).
- **The interface for stepping a model yourself is now stated** (`USAGE.md`, the 3D section): `Model3D.step`,
  `update_kc`, `report_setup`, `N`, `nt`, `stats` and some others are kept stable.
- **Not looked into yet:** a stack of three tapes at 13 824 triangles (compressed, Kc(B) inside Newton) took 447 s
  where 3456 triangles (dense) took 36 s. The field evaluation for Kc(B) is the suspect; on the wound-coil
  benchmark it is 14 to 18 % of the run (`docs/dev/PERFORMANCE.md`).

## 0.54.1 (meander-striated tapes; held cluster jobs)

- **`em3d.cables.meander_tape` and `meander_pair`**: tapes whose filaments meander (the DTM striation), the mesh
  conforming to the filaments' edges; one tape, or two face to face with the meanders half a pitch apart; one
  pitch of an endless tape or pair (`periodic=True`), the pair joined at the cable's ends (`parallel="all"`) and
  with a contact between the tapes. Nodes and triangles are the research code's (`striation/meander_mesh.py`) to
  rounding. Regions: 0 filaments, 1 grooves, 2 edge strips (+3 for the second tape); the grooves and edge strips
  are conducting sheet like any other region: give them their own law.
- **A contact between the two tapes is nine entries** (`contacts=[dict(regions=(k, 3 + l), ...) for k in range(3)
  for l in range(3)]`): a contact is between two regions, and a tape has three.
- **Only the generator is ported, with a smoke test.** The research code's DTM study (the three cases of its 2D
  study, the decomposition of the coupling currents into loops) is the cable project's (`rebco_cable`, D24), and
  no number of it has been reproduced here.
- **The job box: a job that HTCondor holds** (too much memory, a file it could not reach) is now failed with the
  batch system's reason instead of looking "submitted" for ever, and `status` says whether a submitted job is
  waiting for a machine (`idle`) or running. A job that HTCondor REMOVES for memory still ends as `lost` with no
  reason: ask for the memory the job needs.

## 0.54.0 (long tapes on needle elements: a far field that knows the needle)

- **`Model3D(..., pair_rule="extruded", compress=dict(needle_far=10))`**: the far field takes a needle (a triangle
  of aspect above 10) as 10 points along its length instead of one at its centroid. Then only needles that
  overlap along their length, or lie within 8 widths, are "near"; with the point far field every triangle within
  4 LENGTHS is, which on a stack of long tapes is half of all pairs. On 12 tapes of 1.5 m: set-up 11 s instead
  of 38 s (88 s in 0.50.1), a third of the memory, the loss the same to 1e-6. Against the matrix with every pair
  integrated exactly: 6e-7 in the operator (the point far field: 3e-7).
- **Off by default**, and only with the extruded rule. `near_factor` keeps its meaning for ordinary triangles; for
  a needle it counts twice its width.
- **(Repaired in 0.55.1, see there.) More GMRES iterations than with the point far field**, because the preconditioner can hold near pairs only
  and there are fewer: 15 % more on tapes of 1.5 m, **14 times more on 24 tapes of 14 m** (rows of 2.4 m: 9656
  iterations against 682, and 310 Newton iterations against 90). There the set-up falls from 332 s to 120 s and
  the memory from 1.5 GB to 0.37 GB, the run rises from 40 s to 132 s, and the loss agrees to 1.4e-6. Use it
  where the set-up or the memory is the limit; for needles longer than about a metre the preconditioner needs
  work first (`docs/dev/PERFORMANCE.md`).
- **FiQuS's Pancake3D benchmark at FiQuS's own mesh, on the batch system FiQuS ran on (4 cores): 7755 s against
  FiQuS's 5332 s.** At equal mesh this code is 1.45 times slower. It is ahead only in that a mesh four times
  coarser gives the same voltage, energy and temperatures (about 1000 s on the same cores). The results at 60 x 8:
  field +0.8 %, energy -0.9 %, voltage -2.8 % (without the notch and the terminal tubes), temperatures within 50 mK.
- **A cluster job that needs more memory than it asked for disappears** (the box says `lost`, with no reason: HTCondor
  removed it). CERN gives 2 GB per core; ask for what the job needs (`--memory`).
- **Kc(B) on needles is not helped by this**: the field evaluation (`field.SheetField`) has its own near field by
  the longest edge. With a field-dependent Kc on long needles that part is now the larger cost.
- **`linalg.hmat_point.PointHMatrix(sub=...)`**: a point may stand for an element with extent (weighted
  sub-points). Without `sub` the matrix is what it was.

## 0.53.1 (the volume solver: a third-order scheme; the step tolerance)

- **`VolumeModel.run(scheme="bdf3")`**: third order from the third step on (one first-order and one second-order
  step start it, also after every breakpoint). At rtol 1e-4, against exact solutions of the discrete system: a
  field ramp in 101 steps where "bdf2" takes 207, at half the error; a forced oscillation in 87 steps per period
  against 244, at a fifth of the error. TEAM 7, five periods: 293 s against 687 s. "bdf2" stays the default.
  It is not A-stable (stable for the decaying modes of a diffusion problem, which is what this is); steps grow by
  at most 1.5.
- **The step tolerance is now relative to the largest state of the run so far**, not of the instant. An
  oscillating state passes through zero, and a tolerance relative to it there rejected a quarter of the steps.
  **This changes the steps of every run with an oscillating excitation** (BDF2 on a sinusoid: 244 steps per
  period instead of 311 at rtol 1e-4, the error against the exact state unchanged at 1.4e-4); a monotonic ramp
  changes by a few steps.
- **`rtol` is close to a bound on the error of the state, not a local tolerance** as a variable-order integrator
  uses it (measured on a ramp and on a forced oscillation: the state's error is 0.6 to 1.4 times rtol with "bdf2", 0.2 to 0.5 times with "bdf3"). An rtol of 1e-3 here and of 1e-5 there are not
  the same request.
- **The SCSC cable with bridges: first loss runs** (`benchmarks.scsc.build(sample=21e-3)`, on the cluster): with
  superconducting bridges every 21 mm the magnetisation loss per cycle at 65.44 Hz is 1.83e-3 J/m at 50 mT and
  2.88e-4 J/m at 20 mT. The benchmark's data hold a loss curve of the sample WITHOUT bridges only; against the
  reading of that curve these are +42 % and +11 % (the model of the sample without bridges is within 7 % of it
  from 20 to 100 mT). So the bridges raise the loss, more at the higher field; whether by this much is not
  checked against any measurement. Mesh convergence of the bridged model has not been studied.
- **Timings on lxplus batch nodes are 3.4 times those on the development laptop**, core for core
  (`docs/dev/PERFORMANCE.md`): the figures of this file and that one are the laptop's unless they say otherwise.

## 0.53.0 (mirror symmetry for the 3D iron; the needle set-up)

- **`Iron3D(p, tet, bh, images=mirror_images(...))`**: the iron in 3D can be meshed as the part in the
  fundamental domain, with flat faces in the mirror planes. Give it the same images as the model
  (`Model3D(..., images=imgs, iron=Iron3D(..., images=imgs))`; anything else is refused). The potential has the
  parity of the stream function: with s = -1 (the field crosses the plane at right angles) it is held at zero on
  the plane, with s = +1 (no flux crosses) nothing is to be done. A half, a quarter and an eighth of a brick
  against the whole: 1e-12, linear and at 6 T; strips over a block with a mirror: 1e-6.
- **Until 0.52.0 a model with images and iron ran, with an iron that knew nothing of the images** (the whole of
  the iron had to be in the mesh, and the sheets' images saw it; an iron meshed as a part gave the answer of
  that part alone, without a word). It is now refused unless the iron carries the model's images.
- **The mesh must have its faces IN the mirror planes** (nodes on the plane to 1e-9 of the body's size). A sheet
  that is cut by a mirror plane is still not supported (its stream function is zero on every rim).
- **A sector (rotated images) with iron is refused in 3D** (`docs/dev/SECTOR_SYMMETRY.md` says what it needs). In
  2D it is there (0.52.0).
- **Needle elements: the set-up is 2.2 times faster** on a stack of long tapes (88 s -> 40 s at 16.8 million near
  pairs; `docs/dev/PERFORMANCE.md`). The values are the same; half of all pairs are still "near".

## 0.52.0 (2D iron with a sector symmetry)

- **A yoke that goes all the way round can be meshed as one sector**: `Model2D(sheets, groups,
  images=Images.sector(4), iron=Iron(mesh, bh))` with `IronMesh(p, tri, iface, cut=(nodes of one cut face, nodes of
  the other))`. The two cut faces need not have the same nodes (decision D23): the potential of the second is the
  L2 projection of the first's, times the sector's sign (`docs/dev/SECTOR_SYMMETRY.md` has the formulation).
  `em2d.iron.sector_mesh` makes a structured sector of a ring, with matching or non-matching faces. Against the
  whole ring: 1e-12 static (linear and at 3 T) and 1e-13 in a run with Kc(B); with non-matching faces the error
  is that of the mesh (second order), the tie adding none that can be seen.
- **Half a sector with a mirror** (`Images.sector(n, mirror=+1 or -1)`) has no cut faces: hold the nodes
  (`dir_nodes`) of the straight face on which the potential is odd and leave the other alone. For a quadrupole
  with `mirror=+1` the odd face is the one at 45 degrees, with `mirror=-1` the one on the x axis.
- **Iron and conductors share the model's images** (D23). A piece of iron inside the sector needs no cut.
- **Refused with a message:** iron that reaches the sector's edge without `cut` (and without a mirror among the
  images); cut faces that are not images of each other under one of the model's rotations (a node more than 5 %
  of an edge length off the other face).
- **A cut face is found by its nodes, not by its shape**: any line will do, straight or not, as long as the
  second face is the rotated first. On a curved cut the two polylines differ slightly where the nodes differ.
- **`Model2D.Bext` is not checked against the sector's symmetry** (3D checks it): a uniform field has the
  symmetry of an antiperiodic sector only for a dipole (n = 2). With any other sector it gives the answer of
  another problem.
- **Until 0.51.1 iron with a sector was refused**, so no earlier result is affected. The boundary elements now
  read mirror images as linear maps too: the reference tests against the research code pass unchanged.

## 0.51.1 (the volume solver's time integration: three settings that cost a factor of 3)

- **The compressed `VolumeModel.run` solved every step to 1e-8, whatever the step tolerance.** With the step
  control at 1e-4 half of the GMRES iterations bought nothing. Now `time_tol = None`: a hundredth of `rtol`, at
  most 1e-6 (set `model.time_tol` to override). On RAT-EC's sphere case the dissipated energy moved by 2e-9.
- **The preconditioner was factorised again whenever the step had changed by 1.5**: 19 times on that case. Now
  `model.refactor = 3`: 7 times, for 2 % more iterations (with 10: 4 times and 8 % more, slower).
- **Defaults of the compressed volume operator changed: `tol` 1e-6 -> 1e-5, `pc_factor` 0.5 -> 0.25.** Measured on
  TEAM 7 against `tol = 1e-8`: at 1e-5 the power moves by 2.5e-6, the field on the measurement lines by 4e-6,
  the largest current density by 2e-5. **Results of earlier versions with `compress={}` are reproduced to those
  figures, not to rounding**; pass `compress=dict(tol=1e-6, pc_factor=0.5)` for the old operator. A `pc_factor`
  below about 0.2 leaves a near field that is not positive definite (the factorisation then falls back to the
  general one; at 0.1 it was singular).
- Together with the symmetric factorisation of 0.50.1: the sphere case at 16 664 unknowns in a third of the time
  (`docs/dev/PERFORMANCE.md`). The frequency domain gains the leaner preconditioner only.
- **Against RAT-EC's published cases** (`docs/dev/PERFORMANCE.md`; theirs on 64 cores and a GPU, these on 4 laptop
  threads): the sphere in a field ramp at 74 000 unknowns in the same solve time and a quarter of the assembly.
  **TEAM 7 in the time domain is 5.7 times slower than theirs** at 50 000 unknowns: twice the steps (a second-order
  scheme held to rtol 1e-4 takes 307 steps per period) and 2.9 times per step. For a sinusoidal excitation use
  `frequency`: the same periodic state in 6 s instead of 49 minutes.
- **`Model3D` with a volume conductor is not touched by this** (its operator is `MixedCompressed`, its solver
  the sheet model's).

## 0.51.0 (sector symmetry for the 3D sheets)

- **`linalg.hmat_point.sector_images(n, antiperiodic=True, axis=2)`** with `Model3D(images=...)`: one sector of
  2 pi / n of an arrangement that maps onto itself under the rotation, the current changing sign from sector to
  sector or keeping it. A rotation turns the components of the image current, so besides the kernels per component
  the inductance has one for the pair (x, y), with the weights -s sin(k 2 pi / n); in the compressed operator it
  is a third H-matrix, not symmetric, that serves (y, x) with the other sign. One sector against all sectors
  written out as one mesh: the dense operator to 1e-12 (quadrupole, sextupole, three periodic, with a mirror in z,
  along a period); a quadrupole sector driven by four loops and three periodic patches in an axial field ramp:
  loss, state and field to 1e-10 dense and 1e-7 compressed (H-matrix tolerance 1e-9). The neighbours are worth 8
  to 16 % of the loss in those cases, and the coupling of x and y 0.03 to 1 % of the product.
- **A uniform applied field must have the symmetry itself** (s R B = B for every image): along the axis of a
  periodic sector, across the axis of the antiperiodic sector of a dipole (n = 2), and none for a quadrupole or
  higher. `run` raises otherwise. **With mirrors the same condition holds and was never checked; since 0.51.0
  `run` warns**: a mirror plane with s = +1 (the stream function even) admits the field components in the plane,
  one with s = -1 the component along its normal. A field without the symmetry gives the answer of another
  problem. (A warning, not an error, because the check is newer than the feature; the existing tests satisfy it.)
- **Sources are not imaged**: give `sources=` the whole arrangement of coils with their signs. A source that
  lacks the symmetry gives the answer of a different problem without a word.
- **Not with iron, not with a volume conductor** (both refused with a message), and contacts between sheets are
  found inside the sector only: a contact across the cut between two sectors does not exist for the model. A
  sheet that crosses the cut (a coil around the axis) is not supported: the stream function is not tied across.
- **A triangle whose centroid lies on the axis** is its own image at zero distance: do not mesh across the axis.
- **On a flat sheet the coupling of x and y is identically zero** (the kernel is antisymmetric and the two
  components are proportional), so a test on flat tapes does not test it; the tests use a curved patch.
- **`compress=dict(pc_size="width")` is gone** (it existed in 0.50.0 only): measured on stacks of needle tapes it
  needs 4 to 60 times the iterations of the pattern by edge, with GMRES failures (`docs/dev/PERFORMANCE.md`). For
  a lean preconditioner on needles use `compress=dict(pc_factor=0.5)`.
- **The volume solver against RAT-EC's published times** (`docs/dev/PERFORMANCE.md`): as measured in this
  version it was slower per step; the settings that caused most of it are changed in 0.51.1 above.

## 0.50.1 (a wrong inductance with the extruded rule on stacked needle tapes: fixed)

- **`pair_rule="extruded"` (0.49.0, 0.50.0) on tapes that lie on top of each other with the same mesh gave wrong
  inductances in the compressed path, and could in the dense one. Fixed in 0.50.1.** A needle and its copy in the
  next tape are a pair whose closest approach and whose slice cusp coincide to rounding. The graded panels between
  two such split points have no width, and the Gauss order of a panel of no width was computed with a division
  by it. One pair at a time that raises an error. Inside the parallel loop over the pairs numba ends that
  thread's share of the loop without a word, and the output of the pairs it had not reached was whatever the
  memory held. Measured on six tapes of 4 x 384 mm, 0.3 mm apart, on needles: the compressed product was wrong by
  a factor of 1e7 against the dense matrix, the near matrix indefinite, and **every run collapsed**, with every
  preconditioner. With all rows evaluated in one call (the dense path at this size) the same loop happened to
  come through, which is why 0.49.0's tests, a single tape and a wound coil, passed.
  **How to recognise it in a result of 0.49.0 or 0.50.0:** a stack of flat tapes with the same mesh, the extruded
  rule, `compress=`: the run stops with "the step collapsed", or GMRES fails. A single tape, a wound coil and
  the classic rule are not affected (Pancake3D with the extruded rule was compared with the classic one in
  0.49.0 and agreed).
  **Now:** panels of no width are skipped (they contribute nothing); the loop's output starts as "not computed",
  so a pair the loop does not reach keeps the general rule's value instead of memory contents; the near field by
  ranges of rows is tested against all rows at once (1.7e-12), and the stacked pair against the general rule with
  the outer triangle cut 128 x 128 (2e-10, where the classic rule is 1 % high).
- **The cluster's environment is one archive in the job box** (`env/jobs-<hash>.tgz`), not a directory of files;
  jobs call `python`, never a console script of the environment. `docs/dev/CLUSTER.md`.

## 0.50.0 (sector symmetry in 2D)

- **`kernels.log2d.Images.sector(n, antiperiodic=True, mirror=None)`**: one sector of 2 pi / n of a cross-section
  that maps onto itself under the rotation, the current changing sign from sector to sector (antiperiodic: a
  2m-pole magnet has n = 2m, so a quadrupole is `sector(4)`, a sextupole `sector(6)`) or keeping it. `mirror=+1`
  or `-1`: the sector is itself symmetric about the x axis with that sign of the current, and the model is half a
  sector. Sheets only, Cartesian, dense and compressed. A quadrupole and a sextupole of tapes with Kc(B) on one
  sector against the full cross-section written out: loss 1e-7, energy 1e-8, harmonics 1e-8; the kernels 1e-12.
  Books (loss, energy) are of the full cross-section, as with mirrors.
- **The harmonics a sector lets through** are the orders n / 2, 3 n / 2, 5 n / 2, ... (antiperiodic), whatever the
  conductor does; the others are zero to rounding. Comparing one of those with a measurement is not a comparison
  (the same caution as for mirrors).
- **Not with iron** (refused with a message: the iron's cut faces would have to be tied with the sector's sign; a
  proposal is in `docs/dev/SECTOR_SYMMETRY.md`, to be agreed) **and not in 3D** (the plan is in the same file:
  a rotation turns the current's components, so three operators replace one per component; about a day's work).
  In the axisymmetric metric there is nothing to do.
- **2D at the converged mesh: deflation would not help either (measured, not built).** The idea was to reuse the
  slowly converging modes from one Newton system to the next. The spectrum of the preconditioned inductance,
  inv(M_near) M, on the 14 T block coil: at 4560 unknowns 89 eigenvalues (2.0 %) lie further than 0.5 from 1 (67
  below, some negative, down to -7; 22 above, up to 144); at 9120 unknowns 219 (2.4 %). **The outliers grow with
  the mesh, about N / 45**: at the converged mesh of 45 600 unknowns about a thousand. A recycled space of a few
  dozen vectors removes a few dozen of them and costs a product each per Newton system; a space of a thousand is
  a second solver. This is the research notes' finding seen from the other side (the far field is low rank block
  by block, never as a whole). What remains for 2D at that size: a hierarchical factorisation (H-LU), or a
  faster product (GPU). Neither is a quick lever; the width of the near field was the last one (0.48.0).
  (The hierarchical factorisation is built: `compress=dict(pc="hlu")`, the first entry of this file.)
- **Code that reasons about mirror planes** (the field map's clipping at a mirror, the axisymmetric kernels)
  iterates over the images and is refused with a sector; the field map of a sector model is simply not clipped.

## 0.49.0 (needle elements; GPU jobs; the T^2 cable; the Pancake3D voltage)

- **`kernels.needles`: the extruded pair rule for long, thin triangles**, the method of the htsbem code,
  re-implemented from its authors' description ("Needle elements", 2026-11-06). It is theirs, and "checked
  numerically, not proven", as they put it; so is this implementation: against the description's reference values
  on six kinds of pairs at aspect 10 / 100 / 1000, 5.2e-12 at most; the rule's own values at 10 000 to 1e-15; the
  value independent of vertex and pair order to 2.8e-12. 0.01 ms (end to end) to 3 ms (a common edge) per pair.
- **What it found in the near field as it was.** The general rules (`kernels.tri3d`: the outer 7-point rule, or
  the outer triangle cut 4 x 4, of the exact inner potential), as the solver routes pairs, against the reference:

  | pair | aspect 3 | 10 | 100 | 1000 |
  |---|---|---|---|---|
  | common short edge (neighbours along the tape) | -0.9 % | -2.7 % | -5.6 % | -6.1 % |
  | common vertex | -0.09 % | -0.18 % | -0.33 % | -0.34 % |
  | common long edge (the two of one cell) | -0.02 % | -0.01 % | -0.003 % | -0.002 % |
  | side by side, one column apart | -4e-5 | -1e-6 | +0.04 % | +0.21 % |
  | stacked, half a width apart | +8e-7 | -0.01 % | +0.16 % | +0.20 % |

  **Not a needle problem only**: neighbours across a short edge are 0.7 % off at aspect 2. Every 3D result so far
  has this in its near field. What it does to a result is measured on two cases only (next entries).
- **`Model3D(pair_rule="extruded")`** (default "classic", so that published numbers stand): pairs that share a
  vertex, and pairs with a needle (aspect above 10), are integrated by the extruded rule where the two triangles
  have parallel edges; structured meshes of straight or wound tapes have them, free triangulations do not and keep
  the classic rule. Translated copies of a pair are computed once (every row of a straight is a translate of the
  next), with an exact check of the coordinates before a value is copied: the set-up of 12 288 isotropic triangles
  with the rule takes 1.0 s instead of 26 s.
- **A long tape on needles** (`em3d.mesh.graded_nodes`: rows of a sixteenth of the width at the ends, growing by
  1.6 to whatever the middle allows; `docs/dev/profile_3d/needle_strip.py`), field ramp, against the isotropic mesh:

  | tape | isotropic | needles | largest aspect | loss, classic rule | loss, extruded rule | run |
  |---|---|---|---|---|---|---|
  | 4 x 96 mm | 12 288 triangles | 704 | 69 | +0.38 % | +0.006 % | 9.6 s -> 0.2 s |
  | 4 x 384 mm | 27 648 | 624 | 176 | +0.49 % | -0.010 % | 10.8 s -> 0.2 s |

  The moment is 0.13 % and 0.03 % low on the needles with either rule (the end rows' discretisation). So a straight
  section costs what its two ends cost, whatever its length: this is the route to long magnets.
- **What needles still cost, measured before the rule** (`needles.py` in the same folder): the near field is "centroid
  distance within 4 of the longest edge", so with elements stretched along z every element of the cross-section
  within four element lengths is near. A stack of 10 tapes x 12 elements across: 908 near pairs per triangle at
  aspect 1, 1647 (43 % of all pairs) from aspect 4 on. On a real cross-section that is the whole cross-section
  times nine rows, uncompressed. **Not done** (the description names all three): a preconditioner pattern by the
  triangles' WIDTH instead of their longest edge; a far field that is accurate for needles closer than their
  length (so that the near field can shrink); the block-Toeplitz structure of a uniform straight.
- **Not done either:** the rule's use with a volume conductor; the description's other rules (adaptive bisection for
  a needle next to a short end-row triangle without long parallel edges, graded Gauss or Sauter-Schwab for pairs
  without parallel edges): those pairs keep the classic rule.
- **`em3d.cables.t2_paths`, `t2_cable`**: the T^2 transposed-tape cable, ported by the owner's decision (D22); the
  research code's stations, edges and mesh, node for node. Its construction runs in millimetres inside: in metres
  two of 222 edge values came out on the other side of a notch's mouth.
- **The extruded rule changes nothing on the Pancake3D benchmark**: the ramp on 30 x 4 elements per turn with
  `pair_rule="extruded"` gives the same field, voltage, energy and temperatures to four digits (the sheets' loss
  0.01552 against 0.01553 J). Its elements have aspect 1.5 to 2, and its energy is in the far field.
- **Cluster jobs can ask for a GPU** (`submit(gpus=1)`): HTCondor gets `request_gpus`, and the runner builds a second
  environment with cupy (`requirements-gpu.txt`, not pinned yet) when the first such job waits.
  `docs/dev/profile_3d/gpu_farfield.py` is the test of `PointHMatrix.apply_batched` on a GPU. **None of it has run
  on the cluster yet.**

## 0.48.0 (the SCSC benchmark below 20 mT; the 2D near field; Pancake3D on FiQuS's mesh)

- **`numpy>=1.26` in the package's requirements was wrong**: the package uses `np.trapezoid` (numpy 2) and nothing
  ever tested the bound (CI and the development machine install current versions). It is `numpy>=2.0` now.
  The other lower bounds (scipy 1.11, numba 0.58) are as untested as that one was.
- **Cluster jobs: the box carries its runner and the environment's pinned versions** (`cluster.install`, done by
  every `submit`; `setup/runner.sh` builds and rebuilds the environment on the cluster). Still not run on
  lxplus: `docs/dev/CLUSTER.md`.
- **SCSC below 20 mT: about half of the deficit was the mesh across the filaments, and the rest is not the
  n value.** 0.35.0 found the model 45 % low at 10 mT and 83 % low at 5 mT (65.44 Hz) and left it open.
  - *The mesh.* At 10 mT the flux front is 18 um deep in a filament of 184 um; with 4 elements per filament
    (46 um) the hysteresis loss is not resolved, with 2 it is not there at all (the loss is the coupling
    loss alone). Loss at 65.44 Hz with 4 / 8 / 12 elements per filament: 10 mT 3.27e-5 / 4.80e-5 / 4.95e-5 J/m
    (-45 / -20 / -18 % of the reading); 5 mT 2.1e-6 / 4.86e-6 (-83 / -60 %, not converged: the front is 5 um
    deep); 20 mT 2.41e-4 / 2.44e-4 (-7 / -6 %: converged). **Below 20 mT use 8 or more elements per filament**
    (`scsc.build(cf=8)`); a mesh graded towards the filaments' edges would do it with fewer, and is not there.
  - *The n value.* The source gives 4 to 23 for the tapes; the model has one, 15. With 8 elements per filament,
    n = 15 / 8 / 5 at 65.44 Hz: 10 mT -20 / -12 / -3 %, 5 mT -60 / . / -29 %; but 50 mT +7 / +17 / +30 %, and
    at 10 mT with n = 5 the loss hardly depends on frequency (+34 % at 13.4 Hz, -31 % at 200 Hz), where the
    readings double. No single exponent fits both ends, and a low one gets the frequency dependence wrong.
  - *What the readings themselves say.* Split into a part that does not depend on frequency and a slope, the
    slope at 5 / 10 / 20 / 50 / 100 mT is 2.8 / 2.5 / 2.0 / 1.4 / 1.5 times what the source's own time constant
    and geometry factor (14 us, 3.4e-5 m^2, measured at 0.15 mT) give for the coupling loss. At 50 and 100 mT
    the model has that factor too (a power law's hysteresis loss rises with frequency above penetration) and
    matches the readings' slope within 6 %. At 5 to 20 mT it does not, and what makes the loss rise that fast
    with frequency there is not identified. Not examined: the E-J curve below the criterion (creep), losses
    in the copper and the core's surroundings, and the readings themselves, which at 5 mT are the lowest
    points of a logarithmic plot.
  - The benchmark stands for 20 to 100 mT as before, and at 10 mT within 20 % on 8 elements per filament.
- **Pancake3D on FiQuS's own mesh** (60 x 8 elements per turn: 76 800 triangles, 120 022 unknowns, 46 338 heat
  nodes; near field of one element size), the charge to 130 A with heat, against FiQuS:

  | t (s) | B_z at the centre (mT), FiQuS / here | voltage (mV) | energy (J) | T at turn 10.2 (K) | T max (K) |
  |---|---|---|---|---|---|
  | 10 | -127.71 / -129.18 (+1.2 %) | 0.848 / 0.826 (-2.7 %) | 0.0196 / 0.0194 (-1.4 %) | 4.037 / 4.034 | 4.052 / 4.047 |
  | 25 | -322.96 / -326.10 (+1.0 %) | 1.885 / 1.834 (-2.7 %) | 0.1241 / 0.1233 (-0.7 %) | 4.224 / 4.212 | 4.315 / 4.294 |
  | 50 | -667.71 / -673.73 (+0.9 %) | 3.631 / 3.532 (-2.7 %) | 0.5084 / 0.5043 (-0.8 %) | 4.819 / 4.785 | 5.117 / 5.059 |
  | 60 | -673.56 / -678.99 (+0.8 %) | 3.458 / 3.362 (-2.8 %) | 0.5138 / 0.5092 (-0.9 %) | 4.819 / 4.790 | 5.116 / 5.067 |

  129 steps, 212 Newton iterations, 3696 GMRES, 2 factorisations, none failed or redone; the supply's energy
  balance closes to 1.3e-5; 15.2 GB at the peak. 65 minutes of computing on a machine that ran other jobs
  beside it (88 minutes of wall time, 23 of them paused). Not run on this mesh: the case with the defect.
  **Refining to FiQuS's mesh does not close the differences**: field +0.8 to +1.2 % (30 x 4: +0.7 %), energy
  -0.7 to -1.4 % (-1.6 %), voltage -2.7 % (-2.6 %), temperatures 0.03 to 0.06 K lower. They are differences
  between the two models, not errors of discretisation.
- **The voltage, now run (0.49.0): the notch and the terminal tubes account for 2 of the 2.6 %.** With FiQuS's
  transition notch (`build(notch=NOTCH_TURNS)`: one sixtieth of each terminal's turn at ten times the contact's
  resistivity, from FiQuS's input `transitionNotch.resistivity = 1.12e-3 ohm m`) and the tubes' own copper
  (`observables(tubes=True)`: 0.136 micro-ohm lumped in series, at 4 K without field), on 30 x 4 elements per
  turn the voltage is -0.8 / -0.7 / -0.7 / -0.6 % of FiQuS's at 10 / 25 / 50 / 60 s, where it was -2.6 %. The
  temperatures move closer too (4.803 / 5.084 K against 4.819 / 5.116; before 4.792 / 5.070). What is left is
  within what the lumping leaves open: the copper's magnetoresistance in the coil's field (+0.02 micro-ohm at
  0.7 T), and the notch's true extent and thickness, which are read from FiQuS's mesh count, not from its
  geometry code. Both options are off by default, so that the numbers published since 0.40.0 stand.
- **The voltage, -2.7 % on every mesh: the estimate that preceded the run above.** At the flat top the terminal voltage is the
  current times the resistance of the terminals' contact layers and nothing else (here 0.4369 W / 130 A =
  3.36 mV, 25.9 micro-ohm; FiQuS 26.6). FiQuS therefore has 0.74 micro-ohm more in series. Two things it
  models and this benchmark does not would add resistance there: the copper of the terminal tubes themselves
  (about 0.14 micro-ohm for the three tubes at RRR 100 without field, more in the coil's field), and the
  transition notch (one azimuthal element in sixty at ten times the resistivity: if that element's contact
  conducts a tenth, each terminal's layer is 1.5 % more resistive, 0.39 micro-ohm in all). Together 0.5 to
  0.6 of the 0.74. Neither has been put into the model and run, and how FiQuS's notch enters the contact is
  read from its description, not from its input.
- **2D at the converged mesh: a wider near field buys iterations, not time.** The compressed 2D solve factorises
  the near part of M, which is the H-matrix's inadmissible blocks; larger leaves (or a smaller eta) widen it.
  14 T block coil with its yoke, first steps of the ramp, 4 threads, machine otherwise idle:

  | unknowns | leaf | GMRES per Newton system | near part | run | peak memory |
  |---|---|---|---|---|---|
  | 15 200 (10 steps) | 64 (default) | 44.5 | 94 MB | **83 s** | 2.3 GB |
  | | 128 | 24.8 | 221 MB | 196 s | 4.3 GB |
  | | 256 | 20.8 | 374 MB | 98 s | 5.2 GB |
  | 45 600 (2 steps) | 64 (default) | 209 | 251 MB | 260 s | 5.2 GB |
  | | 128 | 128 | 483 MB | **218 s** | 5.7 GB |
  | | 256 | 85 | 895 MB | 392 s | 9.0 GB |

  (With eta 0.75 or 1.0 at leaf 64 and 128: 24.6, 19.2, 19.8 iterations at 15 200 for 204 to 420 MB; not
  timed on an idle machine.) The iterations fall as the research notes predicted; the sparse factorisations
  and every solve with them grow faster. At 45 600 unknowns leaf 128 is 16 % faster; nowhere is there a
  factor. **The default stays.** A Newton system at 45 600 costs 209 products of about 96 ms: what would help
  is fewer iterations at the same factorisation (a coarse space or deflation, an H-LU) or a faster product.
  Neither is built. (Since built: `compress=dict(pc="hlu")`, the first entry of this file.) Against 0.14.0 on the same case at 15 200 unknowns the iterations per system are the same
  (46 then, 44.5 now) and the Newton iterations fewer (90 then, 65 now); the "91 per system" that 0.14.0
  recorded at 45 600 was with twice the Newton iterations of today, each solved less tightly.

## 0.47.0 (leaner near field; Pancake3D at FiQuS's mesh; stack and Roebel cables; cluster jobs; TEAM 7 at 200 Hz)

- **The compressed operator's near part is built a range of triangles at a time** (`operators.NearField`),
  straight into compressed rows, and the model keeps for the preconditioner only the pairs it uses. On a wound
  stack of 9600 triangles with 7.9 million near pairs: peak memory of the set-up 0.66 GB instead of 1.38 GB
  (66 instead of 157 bytes per pair, of which the operator itself is 27), same time, the same matrix to
  1e-13. `MixedCompressed` (sheets with a volume conductor) still builds its near part at once.
- **Corrected from 0.40.0: FiQuS's mesh count of the Pancake3D benchmark (60 x 8, 76 800 triangles, 120 022
  unknowns) does fit a 24 GB machine**, with a near field of one element size: 14 GB at its peak. 0.40.0 said
  it did not, from an estimate of "16 times as many pairs" that was never counted. Counted: 9 million pairs at
  60 x 8 against 13 million at 30 x 8 (the elements shrink and the turns do not, so a radius of one element
  size holds fewer turns). What takes the memory is the factorisation of the preconditioner, 10 GB (848
  million entries). Results of the run: 0.48.0 above.
- **`em3d.cables`: `stack_cable`, `roebel_paths`, `roebel_cable`, `ribbon_strands`** (flat strands along z, one
  period with a seam; strands whose width varies through `XL`, `XR`). The research code's meshes, node for
  node. `info["direction"]` is the direction ALONG each strand, which is not the cable's axis in a crossover:
  use it for `Model3D(tape_direction=)` and for a critical current. What transposition is for, as a test:
  ohmic strands joined at the ends in a field parallel to their faces carry -+ dB/dt d w / R_s in a stack of
  three (met to 1e-6) and nothing in a Roebel cable of three (1e-18 A).
  **Not ported:** the T^2 cable (`t2_mesh.py`: one cable concept's notches and interleaving; an application,
  D7. `ribbon_strands(XL=, XR=)` is the general part it needs).
- **`rebco_ai.cluster`: jobs through a drop box** (DECISIONS D8): `submit`, `run`, `status`, a worker script,
  HTCondor and local executors. **Tested on one machine only and not deployed**: nothing has touched lxplus,
  HTCondor or EOS, and the design is a proposal (`docs/dev/CLUSTER.md` lists what needs the owner's login and
  what could not be tested).
- **A product of the far field for an array library** (`PointHMatrix.batches`, `apply_batched`): the blocks
  grouped by shape, the product as a few batched matrix products and scattered sums. With numpy it is the
  compiled product to 1e-15, and slower than it (8 to 18 ms against 4 to 9); it exists so that a GPU run,
  which no machine here can do, differs from a tested path by the array library only (`xp=cupy`,
  `scatter_add=cupyx.scatter_add`). **Never run on a GPU.** The near part is a sparse matrix product, which
  an array library has.
- **TEAM 7 at 200 Hz: the quadrature values agree if the measurement's phase is turned by 2.9 degrees.** One
  angle for both lines takes the difference a quarter period later from 39 % and 55 % to 7.6 % and 8.9 % (the
  scatter of the tabulated values themselves) and leaves the in-phase values at 1.4 % and 2.6 %; fitted line
  by line it is -2.4 and -3.2 degrees. At 50 Hz the same fit gives 0.0 degrees (+0.1 and -0.15 by line). The
  quadrature field at 200 Hz is 2 to 5 G on an in-phase field of 50 to 75 G, so 2.9 degrees of phase is all of
  it. This is a statement about consistency, not about its cause: a phase reference of the 200 Hz measurement
  off by that angle would do it, and so would anything else that turns the plate's response by 2.9 degrees at
  200 Hz and not at 50 Hz (which a wrong conductivity does not: it moves the in-phase values too).
  `docs/dev/profile_3d/team7.py` prints the fit. Same on 2640 and on 56 974 tetrahedra.

## 0.46.0 (Kc(B) inside the 3D Newton iteration; heat across a periodic seam; a resolved layer in 3D)

- **Kc is now inside the Newton iteration in 3D (`model.kc_in_newton = True`, the default).** Every residual
  is taken with Kc in the field of its own state, so a converged step has Kc at the new state, not at an
  extrapolated one. **This changes every 3D result with a field-dependent law, towards the converged
  answer.** Measured against Kc converged to 1e-7, loss of a field ramp and hold in 48 steps:

  | scheme | strip, 4608 triangles | stack of 8 tapes, 3200 triangles |
  |---|---|---|
  | until now: one solve, Kc extrapolated | -6.5e-4, 276 Newton, 10.3 s | -6.3e-5, 294 Newton, 12.6 s |
  | `kappa_iters = 2` | -4.1e-5, 427 Newton, 15.1 s | -9.4e-5, 383 Newton, 14.6 s |
  | inside Newton, `kc_newton_tol` 1e-4 (default) | +1.3e-6, 271 Newton, 10.3 s | -5.9e-7, 269 Newton, 13.7 s |
  | inside Newton, 1e-5 | -8e-8, 314 Newton, 11.7 s | +2.2e-7, 302 Newton, 15.2 s |

  So the default costs what the old one did and is some hundred times closer. What it adds is one evaluation
  of the sheets' field per residual (per Newton iteration and per line-search trial).
- **The Jacobian leaves dKc/dx out** (2D has it). The last iterations therefore converge linearly, at the
  rate of the self field's hold on Kc, and the iteration stops at max |dK| / Kc < `kc_newton_tol` (1e-4)
  instead of 1e-8. **The energy identity of a step then closes to about 1e-6, not to rounding**: set
  `model.kc_newton_tol = 1e-9` where a balance is the check (a third more Newton iterations).
- **Where it does not apply:** with a network (`run(network=)`) and with the primal-dual Newton
  (`model.newton = "pd"`) the old scheme runs (Kc at the extrapolated state, `kappa_iters` passes). If the
  iteration with Kc inside fails, the step is redone the old way (`model.stats["kc_fallbacks"]`; none seen
  until 0.54.4, which found them at long steps on stacked tapes, see there). `model.kc_in_newton = False` gives the old scheme everywhere, e.g. to reproduce the research
  code, which lags Kc.
- **Not measured:** a wound stack near its critical current (the Pancake3D ramp stays far below it; there
  the two schemes give the same numbers).
- **Heat across a periodic seam.** `Conduction.on_model` on an endless mesh was refused until now (its
  elements across the seam did not lie on their triangles: the heat node of a seam stands for its image a
  period away). `thermal.Block(coords=)` gives such elements their own corners. A temperature wave along an
  endless strip decays at the endless strip's rate (-1.0 % on 16 cells), and an endless ohmic strip under
  transport current warms uniformly, the heat model storing the loss to 1e-9. Heat needs no images:
  conduction is local.
- **A resolved layer between two surfaces, in 3D** (`Interface(face_face(...), layer=, n_layer=)`): tested now
  as in 2D, two copper shells across 150 um of Kapton, one pulsed: 1.69 / 0.24 / 0.065 K off the line
  reference with 1 / 4 / 8 sub-layers. **Still so:** the Joule heat of an electric contact goes half to each
  face, not into the interior of a resolved layer.
- **Corrected from 0.45.0:** `helical_tapes` refused bridges that leave an odd number of cells along a tape
  (the 31 mm sample of the SCSC benchmark). Such a mesh is valid (two rows of cells with the same diagonals
  at the seam) and is the research code's; it is accepted now.

## 0.45.0 (cables: tapes joined at the ends, several layers, the SCSC samples with bridges)

- **`SurfaceMesh(parallel=)`, `mesh.joined("all" | [[0, 1, 2], ...])`, `helical_layers(..., parallel=)`**: the
  strands of an endless cable joined at both ends. They share the voltage per period and only the sum of
  their currents is given (`run(currents=)` has one entry per group). The current of every strand but the
  last of a group is an ordinary unknown, so there is no extra solve per strand (a network with one circuit
  per strand, `run(network=)`, costs one linear solve per strand and Newton iteration: do not use it for
  this). `model.strand_currents(x)` gives each strand's share. Against the research code's
  `surfT_pc.StrandProblem(connection="parallel")` on the same mesh, field and transport current together, one
  layer and two layers of opposite helicity: stream function 7e-10, strand currents 1e-12, loss 6e-10, voltage
  per period 2e-10.
- **Strands that are NOT joined** carry the currents you give them, one per strand: zero for tapes that are
  insulated from each other and open at the ends, equal shares for tapes in series. That was always so.
- **The flux between joined strands.** The difference of two strands' voltages has the flux between them
  in it, which the surface of neither holds. With joined strands the model takes the applied field through
  int K . A in a gauge that is periodic along the cable (for closed currents this is the flux through the
  basis functions, as before). Two ohmic strips joined, in a field ramp: the circulating current is exact to
  1e-6; with the flux through the surfaces alone it came out as +0.67 mA instead of -6.67 mA. **A strand's
  voltage per period (`record["V"]`) is then referred to the axis through the origin along the period**: only
  the common voltage of a group and differences have a meaning.
- **Endless strands in contact must be joined.** With different voltages per period the potential across a
  contact is not periodic, and the model's periodic potential cannot hold it: `Model3D` now refuses such a
  contact and says to join the strands. (Until 0.45.0 it was accepted and solved something else.) Joined and
  in contact, two stacked strips with a resistive stretch against a resistive ladder: voltage -1.4 / -0.39 /
  -0.10 %, contact loss +4.5 / +1.8 / +0.5 % on 16 / 32 / 64 cells per period.
- **With contacts a strand's "current" is the stream function's part only**: the current also flows as
  grad psi, across the contacts and along the strands, so `strand_currents` is not the current through a
  cross-section there.
- **`helical_layers`**: several layers in one periodic cell, each on its own radius, alternating helicity,
  the first layer's pitch for all (so one period and one image set; the lay angle steepens outwards). The
  layers interact through the full inductance. NOT ported: the research code's shell-coupled model
  (`corcN.CorcShellN`: layers interacting through their z-averaged currents only), an approximation that the
  full coupling makes unnecessary at these sizes.
- **`benchmarks.scsc.build(sample=31e-3 | 21e-3 | 11e-3)`**: the samples with bridges. Their period is 7, 3
  or 5 pitches, so that a whole number of bridge intervals fits (31.2, 20.1, 11.1 mm for the nominal 31, 21,
  11). **Where the bridges of one tape sit against those of the next is not in the source**; the research
  code's choice is kept and is an assumption.
- **Signed field angles in 3D: `Model3D(tape_direction=)`**, the direction along the tape per triangle, for
  laws with a tilted ab peak (`KcFromFit(fit, signed=True)`). The law gets the tangential field with the sign
  of its component across the tape, w = n x direction. Reversing the direction mirrors the angle; which side
  the REBCO is on does not matter. An endless tape in a field at 45 degrees against the 2D solver, both
  orientations: +0.24 % and +0.003 % in the loss (they differ by 1.7 % from each other). **A field along
  the tape**: by default it counts as field in the tape's plane (the angle is that between B and the
  normal); `angle_plane="transverse"` is the research code's convention (the angle of the components
  across the tape and along the normal, with all of |B|), which treats a field along the tape as if it
  stood where the rest stands. They differ on helical cables; neither is measured here.
- **The bridged samples' time constants** (sweep at 0.15 mT, Debye fit, 2 elements per filament, the grooves'
  resistance as calibrated on the sample without bridges; `docs/dev/profile_3d/scsc.py tau cf=2 bridges=...`):

  | bridges every | triangles | tau here | measured | research code | geometry factor here / measured | points off one Debye curve by up to |
  |---|---|---|---|---|---|---|
  | 31 mm (31.2) | 58 638 | 17.5 us (18.3 with the resistance of 0.105.0; the others 16.3 and 21.3) | 19 us | 17.0 us | 3.76e-5 / 3.5e-5 m^2 | 19 % |
  | 21 mm (20.1) | 25 404 | 15.6 us | 19 us | 14.7 us | 3.56e-5 / 3.5e-5 | 7 % |
  | 11 mm (11.1) | 42 456 | 20.4 us | 19 us | 18.2 us | 3.70e-5 / 3.5e-5 | 28 % |

  Within 8 to 18 % of the measured value, and not monotonic in the interval, as in the research code's runs
  (which differ from these by the calibration of the grooves and the radius). **With bridges the response
  is not one Debye curve**: the bridges close loops over several filaments with their own, longer time
  constants, and a single fitted tau depends on the frequencies swept. Sweeps: 144, 180 and 618 s.
- **Not done:** the measured losses of the bridged samples (the plot of slide 22 has not been read for
  them), and no loss run of a bridged sample here; the cable study's regression cases G1 to G7, which need the stack and Roebel generators and the
  field-angle fit (later items of the list).

## 0.44.0 (3D iron and permanent magnets)

- **`em3d.iron.Iron3D(p, tet, bh, Br=)`**: nonlinear iron and permanent magnets as a tetrahedral mesh, total
  scalar potential in the iron, boundary elements for the air (no air mesh). `Model3D(..., iron=fe)` couples
  it to sheets, holes, terminals and source coils. Measured: a permeable sphere in a uniform field, inside
  field -0.38 / -0.16 / -0.11 % with 4 / 6 / 8 shells, the same at mu_r 100 and 5000; its dipole moment -3.1 /
  -1.35 / -0.76 %, which is the volume the polyhedron lacks; a saturating sphere -0.17 %; a magnetised sphere
  -0.08 %; a Halbach cylinder ten radii long -0.7 % from Br ln(ro / ri) (-0.5 % on twice the mesh), with wedges
  and with a recoil permeability against the exact 2D solution.
- **The coupling is iterated, not solved at once.** Every time step solves the sheets with the iron's flux
  frozen, then the iron in the sheets' field, until the flux changes by less than `model.iron_tol` (1e-4) of
  itself; a secant step between passes (`iron_accelerate`). A ring round a sphere of mu_r 1000: 3 passes per
  step, 6 without the secant. Each pass is a full Newton solve of the sheets. **A step whose coupling has not
  converged after `iron_maxit` (12) passes is accepted as it is**; `record["iron"].converged` tells about the
  iron's own Newton iteration only. Watch `model.stats["iron_passes"]` against the step count.
- **The flux through a hole was missing in the research code, and here until this version's tests found
  it.** The iron's flux was taken through the sheet's own surface only. A ring (or any sheet with a hole, a
  terminal, an open end) links flux through the hole as well: without it a ring round an iron sphere LOST
  inductance and the two mutual inductances of a pair of rings disagreed. The boundary term is now there,
  with the iron's vector potential from the dipole moments of its tetrahedra: the ring gains 26 %, the mutual
  inductances agree to 0.4 %, and the gain is within 1.6 to 3.4 % of the multipole series. That vector
  potential was a point-dipole sum until 0.122.51, inaccurate closer to the iron than about one tetrahedron
  size; near tetrahedra are exact now (the 0.122.51 entry at the top says what is still crude in it).
- **A source coil in a network sees the iron**: the iron's flux through the coil enters the coil's voltage
  (`Model3D.iron_flux_sources`: the moments of the iron's tetrahedra against the coil's field, by
  reciprocity). A coil round a sphere of mu_r 1000 charges through a resistor with L1 + dL, every step to
  1e-6; dL within 3 % of the series. The coil's field is taken at the centroids of the tetrahedra: a coil
  closer to the iron than a tetrahedron size is inaccurate.
- **With contacts and electrodes since 0.122.51** (see that entry at the top). **Not with a volume conductor**:
  `Model3D` raises `NotImplementedError`.
- **No cut.** The air's reduced potential is single valued only if no closed path inside the iron encloses a
  net current. A dipole yoke round a coil with its return conductor is fine; a yoke round a solenoid, or a
  closed ring of iron threaded by a current, is not, and nothing checks it.
- **The iron's field at the sheets is a stored operator**, 3 x (triangles) x (boundary nodes + boundary
  triangles) single-precision numbers. If it does not fit in `max_bytes` (8 GB) the model raises `MemoryError`
  at set-up and says so. (The research code fell back silently to a full boundary evaluation per iteration,
  4000 times slower: its `IRON_OP_BYTES` trap.)
- **The boundary elements are dense**: memory and set-up time grow with the square, the factorisation with the
  cube of the number of boundary triangles. 9760 triangles: 6.5 s set-up; 14 600: about 20 s. Above some
  20 000 boundary triangles it needs compression that is not built. Mesh thin shells structurally
  (`em3d.volume.annulus_tets`) rather than freely.
- **Field points must be in the air.** `field_at` inside the iron returns nonsense without complaint; use
  `B_iron(state)` (per tetrahedron) there. B per tetrahedron is first order.
- **mu_r = 1 "iron" is not exactly nothing**: -0.02 % in the field of a source next to it (the collocation's
  error on the surface potential). Negligible, but not round-off.
- **A structured tetrahedral mesh biases the direction of a position-dependent remanence**: the six
  tetrahedra of a cell are not symmetric, and a continuous Halbach pattern taken at their centroids turns the
  bore field by 0.3 degrees on 48 cells round (first order: half that on 96). With wedges (`nseg=`) it is zero.
- **Magnets have no knee** (recoil line only), as in 2D.
- **Not done:** the iron's linearisation in the sheets' Jacobian (what would make one Newton iteration do the
  work of the passes, as in 2D); mirror or periodic images of the iron; a compressed boundary operator; forces.

## 0.43.0 (error-driven steps in 3D; a second-order estimate for BDF2)

- **`Model3D.run(lte=)`**: the steps follow an estimate of the local error instead of `dt_max` with growth, as
  in 2D. The controlled blocks are the stream function, psi, V, the volume's unknowns, a network's currents
  and the temperatures of a thermal coupling, each relative to its own largest entry unless `atol` says
  otherwise. Breakpoints restart the history and the step.
- **The estimate is now the scheme's own.** `linalg.stepctl.LTEController(order=2)` estimates the local error
  of a BDF2 step from the distance of the new state to the quadratic through the last three, with the constant
  of the actual (unequal) steps: 0.92 to 0.99 of the true local error on a test equation. Until now 2D used
  implicit Euler's first-order estimate for both schemes, which is far too large for BDF2 (0.38.0 said so).
  **In 2D this changes runs with `lte=` and BDF2**: on a ring's decay 19 steps instead of 48 at rtol 1e-3
  (and 1.8 % instead of implicit Euler's 4.5 % at the end), 24 instead of 86 at 1e-4.
- **The tolerance is local.** After some tens of steps the state is typically 5 times the tolerance off
  (strip charged from a voltage source, rtol 1e-3: 0.5 % in the current after two time constants).
- **On a uniform ramp it buys nothing.** Superconducting strip, field ramp and hold, loss against 640 fixed
  steps: rtol 1e-2 / 1e-3 / 3e-4 give -1.8 / -0.7 / -0.3 % in 28 / 45 / 62 steps; fixed steps with the default
  short step after the corner give -0.9 / -0.4 / -0.2 % in 29 / 49 / 89. The controller watches the state, not
  the loss, and a ramp at constant rate is what fixed steps are right for. It pays where the time scales
  change during the run: a relaxation, a discharge, a quench.
- **Not done:** the Pancake3D benchmark with error-driven steps (the research code's and FiQuS's control), a
  comparison of their step counts.

## 0.42.0 (3D: circuits and voltage sources)

- **The currents of a 3D model need no longer be prescribed.** `Model3D.run(network=)` closes any of the
  model's circuits with a network: the terminals, the electrodes that carry a current and the source coils,
  in this order (`model.circuit_names`). The networks are those of 2D (`em2d.circuit.Diagonal`: rows
  alpha V + beta I + gamma = 0, so a short, a resistor, a voltage source behind a resistor; anything with the
  same `rows` interface). `Model3D(lumped_inductance=)` puts an inductance matrix in series with the circuits:
  the coils' own (`kernels.segments.inductance_matrix`, `self_inductance`, `mutual_inductance`).
- **How it is solved:** one Newton system for the field, the free currents and the network's unknowns. The
  field equations are bordered by the network's rows and the border is eliminated: one more linear solve per
  free circuit and Newton iteration, to 1e-8, with the factorisation that is there anyway.
- **Checked:**

  | case | result |
  |---|---|
  | ohmic strip on a voltage source behind a resistor | the row holds to 1e-9 at every record; final current V0 / (R_ext + R_strip) to 1e-6; network's work = loss + energy + Dnum to 1e-7; dense = compressed |
  | the same against 320 steps | implicit Euler first order, BDF2 second |
  | coil on a voltage source next to a thin ohmic ring | the exact solution of the two coupled loops (with the model's own M, L2, R2): 5e-4 in the coil's current |
  | tape on a bar, its electrode on a voltage source | V0 / (R_ext + R_joint) to 1e-6, R_joint from the same joint at a prescribed current |
  | superconducting strip at 0.8 Ic closed on a dump resistor | heat in the resistor + loss in the strip = magnetic energy given up, to 2 % (trapezoid books) |

- **No line search with a network.** The step is capped at |dK| <= 2 Kc and taken; the norm of the field
  residual alone does not judge a step whose network rows are still open. On a hard ramp into penetration
  this is less robust than the step without a network: a rejected step is redone shorter, as always.
- **Not there:** networks with their own dynamics under BDF2 (the network's `z_old` is the last state, not a
  BDF2 combination: `Diagonal` has none); switching inside a run (run it in two parts, as the dump test
  does, with `network_state=` and `x0=`); the primal-dual Newton with a network.
- **Not tested:** a source coil in a circuit together with a volume conductor (the coupling is assembled,
  `src_phi` has the volume's part); a network together with the thermal coupling; several free circuits at
  once (the code is written for any number; every test has one).
- **Books:** `Wnet`, `Wnettr` are the network's work on all circuits, sum of I_c V_c dt. For a source coil
  the magnetic energy that balances it includes the coil's: W + x . (src_phi S) + S . L S / 2, of which the
  record's `W` is the first term only.
- **`self_inductance` of a coil of segments** is the thin-wire value with the wire's geometric mean radius: a
  circular loop comes out 0.6 % above mu0 R (ln(8 R / a) - 7/4); mutual inductances are good to 2e-5.

## 0.41.0 (the tape-on-block quench case: what it takes to converge)

- **The numbers given for this case in 0.37.0 were dominated by the time integration, not by the mesh as was
  said there.** `docs/dev/profile_3d/quench_block.py P=20 f=0.9`, on the coarse mesh (1 mm along the tape),
  against the step control `dT_max` (a step that moves a node by more than twice it is redone):

  | dT_max (K) | 5 | 2 | 1 | 0.5 |
  |---|---|---|---|---|
  | time to 200 K, implicit Euler (ms) | 23.99 | 24.26 | 24.54 | 24.72 |
  | time to 200 K, BDF2 (ms) | 24.95 | 24.90 | 24.94 | 24.91 |
  | voltage at 20 ms, implicit Euler (mV) | 86.1 | 79.3 | 73.5 | 70.0 |
  | voltage at 20 ms, BDF2 (mV) | 66.8 | 66.6 | 66.5 | 66.3 |
  | steps | 72 | 102 | 170 | 314 |

  Implicit Euler is 4 % early and 30 % high in voltage at the step control that was used, and converges at
  first order towards what BDF2 gives at once (0.8 % from 71 steps on). The 23.0 ms and 0.56 J quoted in
  0.37.0 were implicit Euler at dT_max = 5 K. A thermal runaway is where a first-order scheme hurts most.
- **Only the mesh along the tape matters** (BDF2, dT_max = 2 K):

  | elements along / across the tape, in the block (mm) | time to 200 K (ms) | voltage at 20 ms (mV) | loss in the tape at 22 ms (J) |
  |---|---|---|---|
  | 1 / 1, 1.5 | 24.90 | 66.6 | 0.258 |
  | 0.5 / 1, 1.5 | 24.14 | 74.1 | 0.285 |
  | 0.25 / 1, 1.5 | 23.95 | 75.9 | 0.292 |
  | 0.5 / 0.5, 1.5 | 24.14 | 74.5 | 0.287 |
  | 0.5 / 1, 1.0 | 24.14 | 74.1 | 0.285 |
  | 0.5 / 1, 0.75 | 24.14 | 74.1 | 0.285 |

  Second order along the tape (differences 0.76 and 0.19 ms: the limit is near 23.88 ms, 76.5 mV, 0.295 J);
  0.6 % from the mesh across the width; nothing from the block's mesh, to five digits (the block stays at
  4.5 K and only passes the current). The script's defaults are now 0.25 mm along, 1 mm across, 1.5 mm in the
  block, dT_max = 2 K, BDF2: within 0.3 % in time and 1 % in voltage and loss of the limit, 136 steps, 63 s.
- **The loss "at the stop" is a poor number to compare**, which is part of why 0.37.0 saw 15 % between two
  meshes: the run ends when the hottest element reaches 200 K, and how much of the tape is normal by then
  depends on when that is. Read results at fixed times.
- **A measured conductor instead of the textbook one**: `conductor=superox` takes Kc(B, angle, T) from the fit
  to the Robinson Research Institute's SuperOx data (`materials.senatore.superox`, 20 to 90 K, linear in T
  between nine temperatures) in the field of the tape's and the block's own currents, with everything at
  20 K. With 1000 A (the fit gives 2300 A for 4 mm at 20 K and 0.1 T) and a heater of 0.2 J the tape is at
  200 K 2.4 ms after the heater starts; 33 s for the run, books closed to 2e-13. A demonstration that the
  pieces work with a measured law, not a study: the n value is a constant 25 (the fit's own n model is not
  used), the tape's copper and Hastelloy thicknesses and the solder are still assumptions.

## 0.40.0 (FiQuS Pancake3D benchmark; terminals over a turn; strips with open ends; wound stacks)

- **`benchmarks.pancake3d`: the no-insulation double pancake of Atalay et al. (2024)**, 2 x 40 turns charged
  to 130 A with heat, against FiQuS's own results (FiQuS run for the research code on lxplus; the paper gives
  figures only). `docs/dev/profile_3d/pancake3d.py` runs it. With 30 elements per turn and 4 across the tape
  (FiQuS: 60 and 8), 19 200 triangles, 31 214 unknowns, 13 090 heat nodes:

  | at 60 s, the ramp (FiQuS job 655) | FiQuS | here | research code, same mesh |
  |---|---|---|---|
  | B_z at the centre | -673.6 mT | -678.5 (+0.7 %) | -681.3 (+1.1 %) |
  | terminal voltage | 3.458 mV | 3.368 (-2.6 %) | 3.368 |
  | magnetic energy | 0.5138 J | 0.5057 (-1.6 %) | 0.5060 |
  | temperature at turn 10.2 / highest | 4.819 / 5.116 K | 4.792 / 5.070 | (with its tubes, steady: 4.814 / 5.110) |

  | with a defect of 0.4 turn from the start (job 654) | FiQuS | here | research code, same mesh |
  |---|---|---|---|
  | B_z at 60 s | -668.5 mT | -671.0 (+0.4 %) | -674.4 |
  | terminal voltage at 60 s | 4.138 mV | 4.027 (-2.7 %) | 4.028 |
  | temperature at the defect / highest, 60 s | 5.098 / 5.311 K | 5.059 / 5.257 | 5.059 / 5.258 |
  | B_z at 79 s (current 6.6 A, falling) | -61.0 mT | -52.2 | -53.4 |
  | remanent B_z at 100 s | -21.9 mT | **-14.9** | -15.9 (at 60 x 8: -22.6) |

  The new code reproduces the research code on the same mesh: voltage to four digits, temperatures to 1 mK,
  the field within 0.5 %. Run times here: 165 s for the ramp (129 steps), 477 s for the 100 s with the
  defect (232 steps); set-up 9 s; 12 GB. The research code needed 1.6 h and 1.45 h for the two on a 2-core
  container (not the same machine), FiQuS 1.5 h and 3.1 h on 4 cores at its own resolution.
- **What differs from FiQuS, and why (as far as known):**
  - the voltage is 2.6 to 2.7 % low at every time and on every mesh (also in the research code at 60 x 8):
    not discretisation. FiQuS's transition notch (one element at each end of a spiral at ten times the
    resistivity) is not modelled; not shown to be the cause;
  - the remanent field after the discharge and the field at low current need 8 elements across the tape:
    4 cannot hold the screening currents near its edges. With 30 x 8 (38 400 triangles,
    60 022 unknowns, a near field of one element size, 12 GB; 663 s for the ramp, 2694 s for the 100 s with the
    defect, part of it with other work on the machine): the remanent field is -22.7 mT (FiQuS -21.9; the
    research code at 60 x 8: -22.6), B_z at 79 s -60.1 mT (-61.0), and the field is within 1.0 % of FiQuS at
    every compared time (10 s: +1.0 %, where 30 x 4 has +2.2 %); the energy within 3 % on the way down;
    voltage and temperatures as on 30 x 4;
  - temperatures are 0.03 to 0.05 K below FiQuS's (a rise of 1.06 against 1.10 K at the defect).
- **FiQuS's own mesh count (60 x 8) has not been run here**, and does not fit this code on a 24 GB machine:
  in a stack wound 0.13 mm apart the near field of a triangle (the pairs integrated exactly) spans dozens of
  turns: 1500 pairs per triangle at 30 x 4 with a radius of 2 element sizes, 250 bytes each during set-up
  (7 GB), and about 16 times as many pairs at 60 x 8. The levers: a near field that knows it is in a stack, a
  leaner set-up, or a cluster run (no cluster flow in this repository yet, DECISIONS D8).
- **`near_factor` in a wound stack.** The default of 4 element sizes does not fit at 40 turns. On 20 turns the
  stored energy moves by -0.03 %, -0.12 %, -0.25 %, about -0.4 % with 3, 2, 1.5, 1 sizes against 4, the field
  by 0.02 % at most, the voltage and the temperatures not at all. The benchmark's runs use 2 (30 x 4) and
  1 (30 x 8); give the same value to `field=dict(near_factor=)`, which is the field in Kc.
- **Terminals that feed a winding over a whole turn**: `electrodes=[dict(name=, sheet_triangles=, rho=)]` is a
  body at one potential that touches those triangles through a layer of resistance times area rho. Checked
  on a strip against the line model (terminal voltage -2e-4, second order); the layer's loss is in `Qc`,
  `record["electrode_power"]` has it per electrode, and a thermal model receives half of it on the sheet's
  nodes and half where `Conduction(electrode_nodes=)` says (a terminal tube), else as `unheated`.
- **`em3d.windings`**: `spiral_winding` (one sheet per pancake, regions by turn), `cylinder`.
- **Wound stacks need the symmetric factorisation of the preconditioner**:
  `model.krylov_compressed["ordering"] = "symmetric"`. The matrix is symmetric and quasi-definite; scaled by
  its diagonal and factorised without pivoting in a fill-reducing symmetric ordering it takes 6.6 s at
  31 214 unknowns, where the general factorisation (COLAMD, the default with contacts) had not finished
  after 8 minutes. A solve with it has a residual of 2e-2: a preconditioner, which GMRES corrects (13
  iterations per Newton system on the benchmark). Not the default: on a few sheets COLAMD is the faster.
- **Finding the near pairs took Python lists of integers** (`query_ball_point`); they are now found as
  arrays: set-up of the 40-turn coil 16 s -> 7 s and 8.6 -> 7.1 GB. The pairs are the same; their order
  is not, so sums differ in the last bits.
- **Strips with open ends**: `rect_mesh(..., open_ends=True)` (or `SurfaceMesh(open_ends=)`) lets the current
  through the two end edges; the long edges are the rim and a terminal, as on an endless strip, and
  `run(currents=)` feeds it. No psi, no V: a quarter of the unknowns of two electrodes. A positive terminal
  current flows towards -y on a sheet with normal +z (T rises from the rim to the terminal; towards +y since
  0.119.0). Against
  electrodes on a superconducting strip: voltage 2e-4, energy 1e-4, loss 0.3 % (the two feeds differ within
  a few elements of the ends). **This closes the gap of 0.37.0 on the normal-zone case**: 723 unknowns
  instead of 3117, 1.5 s instead of 2.7 s (research code 2.0 s), the same front to all digits.
- **A stretch without critical current could not start** (found on the benchmark's defect): the update of
  a shunted element is measured against the larger of its Kc and its current (0.37.0), and with Kc at its
  floor and the current still zero that is nothing: 622 Newton iterations and ten rejected steps before the
  first step of 4 ms was accepted. A shunted element whose Kc is below a thousandth of the model's largest
  is now measured as the ohmic element it is: no rejected step.
- **The heat model's copper sees the field** (correction to 0.37.0, which said it did not): the shells' `B`
  is set from the triangles' field at every step, so that k falls with the magnetoresistance as rho rises.
  `rho_volume` is still a function of T alone.
- **Not in the benchmark:** error-driven steps (the research code's and FiQuS's; here steps of 0.5 s with
  BDF2 and the default short step after each corner), the notch, eddy currents in the terminals.

## 0.39.0 (with BDF2, short steps after every breakpoint by default)

- **`dt_corner=None`, the default, now means: with `scheme="bdf2"` the step after every breakpoint is a
  twentieth of the nominal step** (decision D20), in `Model2D.run` and `Model3D.run`. The nominal step is
  `dt_max`, or in 2D the ramp's step where `dI_max` set it. It grows back by the growth factor of the run or by
  1.3 per step, whichever is larger, so that a run with uniform steps (`growth=1`, `dt_plateau=(dt, 1.0)`)
  returns to them. `dt_corner=False` takes no short step; a number is taken at its word, as before (in 3D it
  is also the first step of the run). **With `scheme="euler"` nothing changes**: no short step unless asked,
  and the reference values stand. `run_circuit` already restarted at `dt0` after every breakpoint and event.
- **What it buys, in 3D** (the strip of 0.38.0, loss of ramp and hold against 640 steps):

  | steps asked for (taken) | 10 (19) | 20 (29) | 40 (49) | 80 (89) |
  |---|---|---|---|---|
  | BDF2, default | -2.3 % | -0.9 % | -0.4 % | -0.2 % |
  | BDF2, `dt_corner=False` | +14 % | +7 % | +3 % | +1.1 % |
  | implicit Euler, default (uniform steps) | -2.4 % | -1.3 % | -0.7 % | -0.4 % |

  The -2.3 % at 10 steps is the ramp's own error with 5 steps (-2.0 %); the hold is right. It costs 9 steps
  per breakpoint in 3D (growth 1.3), 12 to 13 in 2D with the default plateau growth of 1.25.
- **Correction to what was reported with 0.38.0:** the -0.3 % quoted there for 10 steps was measured with an
  explicit `dt_corner`, which in 3D also shortens the first step of the run (28 steps). The default does not
  touch the start of a run: 19 steps and -2.3 %. A short first step of the run is worth having on a coarse
  ramp (the ramp's loss +0.15 % instead of -2.0 % at 5 steps): pass `dt_corner=dt_max / 20` for it.
- **Every breakpoint counts as a corner.** A run driven by a measured record with hundreds of breakpoints
  takes 9 to 13 more steps for each: pass `dt_corner=False` there, or give only the true corners as
  breakpoints and the rest as `record` times.
- **In 2D the lower bound of a plateau's step, `dt_plateau[0]`, is lowered to the corner step** once one has
  been taken (otherwise the plateau would jump straight back to it).
- **Not changed:** error-driven steps (`lte=`), which restart after a breakpoint by their own rule.

## 0.38.0 (BDF2 is the default time integration)

- **`Model2D.run`, `Model2D.run_circuit` and `Model3D.run` now step with `scheme="bdf2"` unless told otherwise**
  (decision D16; `VolumeModel.run` always did). **Every number documented up to 0.37.0 was made with implicit
  Euler**: all tests, examples, benchmark functions and profile scripts now name `scheme="euler"` and give
  what they gave. To reproduce an earlier result of your own, pass `scheme="euler"`.
- **What changes for a run that does not name its scheme:**
  - quote the trapezoid books: `Qtr` (in 3D also `Qctr`, `Qvtr`; with a circuit `Enet`). `Q` is still
    filled, and is the rectangle rule on second-order states: no better than first order;
  - `Dnum` is nan (it is implicit Euler's own book). The check is the balance of the trapezoid books, in 2D
    `Wsrctr - (W - W_start) - Qtr`, in 3D (new in 0.38.0: `Wexttr`, `Wsrctr`)
    `Wexttr + Wsrctr - (W - W_start) - Qtr - Qctr - Qvtr`: not zero, small beside the loss, and it falls
    with the error of the loss;
  - a thermal model receives the trapezoid of the powers over the step;
  - the first step, and the one after every breakpoint (and event), is an implicit Euler step.
- **In 3D, measured** (superconducting strip, n = 25, field ramp of 50 ms and hold of 50 ms; loss against 640
  steps; `tests/unit/test_scheme_default.py`):

  | steps in the run | 10 | 20 | 40 | 80 |
  |---|---|---|---|---|
  | loss of the ramp, BDF2 | -2.0 % | -0.5 % | -0.2 % | -0.05 % |
  | loss of the ramp, implicit Euler | -21 % | -11 % | -6 % | -3 % |
  | loss of ramp and hold, BDF2, uniform steps | **+14 %** | +7 % | +3 % | +1.1 % |
  | the same, implicit Euler | -2.4 % | -1.3 % | -0.7 % | -0.4 % |
  | ramp and hold with `dt_corner` = step / 20, BDF2 (28, 38, 58, 98 steps) | -0.3 % | -0.4 % | -0.4 % | -0.2 % |
  | the same, implicit Euler | -11 % | -8 % | -4 % | -1.7 % |

- **A hold after a ramp needs `dt_corner` in either scheme, and with BDF2 nothing hides it.** The power falls
  steeply right after the corner, and the trapezoid over one long step is far too large (the hold's loss
  +80 % with 10 uniform steps, in both schemes). Implicit Euler's ramp loss is as much too small, and the two
  cancelled: its -2.4 % is not accuracy. BDF2 has the ramp right, so the hold's error shows: +14 %. The
  balance of the trapezoid books gives it away (-14 % of the loss there, 0.2 % with `dt_corner`). `dt_corner`
  was not set by default in 0.38.0; since 0.39.0 it is, with BDF2 (see there, also for a correction of the
  last two rows of the table: they include short steps at the start of the run).
- **On a smooth linear case BDF2 is second order, and worse than implicit Euler when the steps are long:** an
  ohmic strip with a time constant of 2.5 ms in a field pulse of 20 ms: loss +16 %, +5 %, +1.4 %, +0.4 % with
  10, 20, 40, 80 steps (Euler -9 %, -4 %, -1.6 %, -0.7 %). BDF2 does not damp what it does not resolve.
- (Since 0.43.0 the estimate is second order with BDF2.) **Error-driven steps (`lte=`, 2D) use implicit Euler's estimate** (the distance from the linear
  extrapolation) with either scheme: with BDF2 the steps are about those Euler would get and the result is
  closer (tested on one decay, `test_em2d_bdf2.py`); a controller of BDF2's own error would take longer steps.

## 0.37.0 (3D: heat conduction, and a quench with the currents)

- **Heat conduction in 3D.** `rebco_ai.thermal` was 3D already in its elements (lines, shells on triangles,
  tetrahedra, one nodal temperature); what was missing were the interfaces between surfaces. `thermal.face_face`
  (two surfaces across a layer, curved or not, a spiral against its next wrap: the kernel of the electric
  contacts of 0.36.0) and `thermal.edge_face` (the edges of a shell standing on a surface) are ported from the
  research code's `heat_iface`, with its checks (`tests/unit/test_thermal_3d.py`): second-order eigenvalues on
  tetrahedra, with anisotropy, and on a shell on a sphere; overlap integrals exact on non-matching meshes; two
  bodies equilibrating at the exact implicit-Euler rate; the energy book with copper and a G-10 layer; a heated
  shell on a block of tetrahedra with a held bottom against its closed form (1e-6).
- **Quench in 3D: `Model3D.run(thermal=em3d.quench.Conduction(...))`.** The heat model lives on the
  electromagnetic meshes (a sheet is a shell on its own triangles, the volume conductor its own tetrahedra);
  `Conduction.on_model` builds it, with the electric contacts as thermal interfaces if asked. Temperatures go
  into the sheet laws (`Stabilised`, `OhmicT`, `KcLinearT`, `KcOfT`) and, with `rho_volume=`, into the volume's
  resistivity; the loss of every triangle, every tetrahedron and every contact (half to each side) is the heat
  source. One step is the fixed point of the 2D quench (`em2d.quench`); `T_stop` ends the run.
- **Checked:**

  | case | result |
  |---|---|
  | normal zone along a 4 mm tape at 0.9 Ic, against the same laws on a line with the same step | front speed 2.7e-5 (2.62 m/s), front position within 6 um on 500 um elements, peak temperature 3 mK |
  | the same case in the research code (`val_nzpv_tape.py`) | -2.8e-5 against its own line model; front at 3 ms 17.83 mm, here 17.84 (its Hastelloy k is the one replaced in 0.4.0) |
  | tape on a bar through a contact, all heated | heat source = Q + Qc + Qv to 1e-10 (rectangle books with Euler, trapezoid books with BDF2); stored = source to 1e-9 |
  | bar at constant current, rho linear in T | the implicit recursion of the coupled step to 1e-5 K, the voltage to 1e-5 |

- **The target case runs** (`docs/dev/profile_3d/quench_block.py`): a 4 mm tape soldered over 20 mm on a copper
  block with a cold bottom, 720 A (0.9 Ic), a heater of 40 mJ on the free length. The tape passes
  92 K at about 17.5 ms and reaches 200 K at 23.0 ms with 234 mV across the assembly; 0.56 J are dissipated in the
  tape, 0.6 mJ in the solder and 1.2 mJ in the block, which stays at 4.5 K (its bottom is held at 4.2 K and
  takes 11 mJ); the books close to 3e-12. 8310 unknowns and 2025 heat nodes, 67 steps: 72 s. On a mesh twice
  as coarse the same run ends at 23.8 ms with 0.67 J: the case is not mesh-converged to better than a few
  per cent in time, 15 % in the loss.
  **Corrected in 0.41.0: these numbers were dominated by implicit Euler's error, not by the mesh.**
  At 0.8 Ic the same pulse does not quench: the tape reaches 32 K and recovers through the copper into the
  block. This is a demonstration that the pieces work together, with a made-up conductor: nothing in it is
  compared with a measurement.
- **Newton crawled once the tape was above Tc** (found on that case): the update of an element was measured
  against its Kc, and capped at twice it. With Kc at its floor above Tc (1e-6 of its cold value) every Newton
  step was cut to 2e-6 of the current the copper carries: 4348 iterations and 45 redone steps for the run,
  463 and 12 after the fix. Elements with a power law AND a parallel path are now measured against the
  current they carry when that is the larger. Laws without a parallel path are untouched.
- **Dense models above 1500 unknowns keep their factorisation** (`linear = "auto"`, was `"direct"`: an LU at
  every Newton iteration). On the normal-zone case with 3117 unknowns: 19.0 s before, 2.9 s now (one
  factorisation, 158 GMRES iterations for 159 Newton systems); results unchanged to the digits printed.
- **An out-of-date preconditioner is kept until it has cost as much as a new one** (compressed models,
  `krylov_compressed["patience"]`, 1; 0 is the rule up to 0.36.0). With a volume conductor the near field is
  three-dimensional and its sparse factorisation costs as much as 130 GMRES iterations (2 s for 8310 unknowns
  on the quench case; with sheets alone it costs 3 iterations, on a cable 18). It was replaced whenever the
  step changed by 30 % or the iteration count had drifted by 60 %: 12 factorisations in the 22 steps of the
  current ramp, 25 of 31 s. Now 11.5 s. The cost is counted in operations, not timed, so that a run does not
  depend on the load of the machine. Strip and cable benchmarks: unchanged (same counts).
- **Slower than the research code on the normal-zone case: 2.9 s against 2.0 s** (1204 nodes, 150 steps). The
  research code feeds the tape through terminals on its long edges (one unknown per node); here the current
  enters through electrodes, which need psi and V on every node as well (three per node). Terminals on open
  sheets are the lever; the electrodes are what a joint needs.
- **What the coupling does not do:** the contact resistance does not follow the temperature; the copper's
  magnetoresistance is not passed to `rho_volume` (a function of T alone; to the heat model's k it is since
  0.40.0); an electrode is ideal and makes no heat; there is no adiabatic variant in 3D (a
  `Conduction` without interfaces is one per body, with conduction inside it).
- **The fixed point is accepted as it stands after `couple_it` passes** (4), as in 2D. Near a runaway it may
  not have converged to `couple_tol`: `model.stats["thermal_unconverged"]` counts those steps (3 of 69 on the
  quench above). `dT_max` is the only step control from the thermal side.
- (Seams: done in 0.46.0.) **Not tested:** the thermal coupling with Kc(B) in the self field, with coils as sources, with holes.
- **Not ported:** the research code's magnet drivers (applications, D7). The
  FiQuS Pancake3D benchmark needs, besides what is here, the spiral winding mesh (`pancake3d_geom`), the
  SuperPower fit (to be published with that benchmark only) and a supply circuit or terminals for 130 A.

## 0.36.0 (3D: contacts on curved faces, and of a surface with itself)

- **A contact no longer needs a plane or a chart.** `contacts=[dict(regions=(k, l), rho=rho_c, gap=g)]` takes
  the triangles of the two regions that face each other within `g` along their common normal, pair by pair in
  space: each pair is moved to the mid-surface along the vertex normals, projected on its mean tangent plane
  and intersected exactly (`em3d.mortar.face_overlap_matrices`; the research code's `heat_iface.face_face`,
  reproduced to 5e-16 on two cylinders and on a spiral). Because it works in space there is no seam and no
  periodic shift to handle, which the research code's chart mortar needed. The planar form of 0.27.0 stays
  the default; on planar faces the two agree to rounding.
- **A surface in contact with itself**: `regions=(k, k)` with `gap_min` (about half the pitch, so that a wrap
  does not pair with itself) and `oneside=True` (every pair once): a spiral winding against its next wrap.
  The triangles must be oriented consistently.
- **With the volume conductor**: `regions=(k, "volume")` with `gap`. The boundary faces are oriented outward
  (`TetMesh.boundary_faces_outward`) and taken patch by patch between creases (`mortar.smooth_patches`):
  with the vertex normals of a block's top face averaged with those of its sides, the contact form of a tape
  on a bar was 1.6 % off; it is now the planar one to rounding.
- **Checked against one-dimensional models** (terminal voltage, ohmic conductors, current through electrodes):

  | case | error |
  |---|---|
  | two coaxial tubes soldered over 20 mm, non-matching meshes, transfer lengths 5 and 2 mm | +0.62 / +0.52 % with 16 around, +0.14 / +0.13 % with 32 |
  | six-turn spiral against its next wrap, rho_c 1e-6 / 1e-8 / 1e-10 ohm m^2 (current along the strip ... across the turns) | -0.07 / -0.01 / -0.16 % with 48 per turn, -0.02 / -0.002 / -0.04 % with 96 |
  | tube soldered round a copper rod (tetrahedra), transfer length 4 mm | +0.6 % (16-sided rod, its own cross-section in the line model) |

  All of the current crosses the contact (1e-12) and the energy balance closes (1e-8 to 1e-10).
- **The error is the faceting.** The overlap is the mid-surface's area short by the facets' sagitta, at second
  order: -2.0e-3, -5.7e-4, -1.5e-4 with 24, 48, 96 elements around a cylinder; -7e-4 and -1.8e-4 with 48 and
  96 per turn on the spiral. The contact conductance is short by the same.
- **`gap` selects the pairs, and nothing else does.** Between the layer's thickness and the distance to the
  next surface: 1.5 times the layer is the tested value. Larger than the pitch of a winding, a turn pairs
  with its second neighbour as well, without a warning. Pairs whose normals differ by more than
  acos(`cosmin`) (0.7) are left out.
- **Not tested:** superconducting sheets with a curved contact (the laws are the same as with planar
  contacts, the tests above are ohmic), a curved contact together with images, a pancake with transport
  current through its turns (it needs the turn-to-turn contact, which is here, and heat, which is not).
- **Correction to 0.35.0.** It said that the SCSC samples with superconducting bridges need contacts on curved
  faces. They do not: a bridge is a superconducting stretch in a groove of the same sheet, which
  `helical_tapes(bridges=..., npitch=...)` has made since 0.29.0. What those samples need is the mesh of the
  whole bridge period (60 444 triangles in the research code's run) and the run time. Contacts on curved
  faces are what several layers and CORC-like cables need.

## 0.35.0 (SCSC cable benchmark; small-signal frequency response)

- **`benchmarks.scsc`: the one-layer cable of three striated tapes without bridges**, with its data and their
  provenance (N. Amemiya's public HiTAT-2 presentation, decision D19: specifications, critical current, time
  constants and geometry factors are numbers on the slides; the losses are a reading of a logarithmic plot,
  about 10 %). `docs/dev/profile_3d/scsc.py` runs it. On 14 112 triangles (4 elements per filament, 48 along a
  tape per pitch):

  | | model | source |
  |---|---|---|
  | coupling time constant | 14.0 us | 14 us: **calibrated** (groove sheet resistance 2.585 mOhm; **2.475 mOhm since 0.105.0, calibrated on a converged mesh: the numbers of this table are the old ones, the new ones are in 0.105.0**) |
  | geometry factor of the coupling loss | 3.61e-5 m^2 | 3.4e-5 m^2 (+6 %; not calibrated) |
  | loss at 65.44 Hz, 100 / 50 / 20 mT | 4.05 / 1.38 / 0.241 mJ/m | 4.1 / 1.29 / 0.26 (-1 %, +7 %, -7 %) |
  | loss at 65.44 Hz, 10 / 5 mT | 0.033 / 0.0021 mJ/m | 0.060 / 0.012 (**-45 %, -83 %**) |
  | loss at 50 mT, 13.4 / 26.6 / 112.5 / 200 Hz | 1.13 / 1.21 / 1.56 / 1.89 mJ/m | 1.08 / 1.14 / 1.49 / 1.87 (+5, +6, +5, +1 %) |

- **Below 20 mT the model loses far too little**, as the research code did (its notes: "open"). At 5 mT the
  filaments are far from penetrated and the model's hysteresis loss goes with the fourth power of the field,
  while the measured points flatten. Not examined: a field-dependent Kc (the model has Kc constant at the
  self-field value), the loss in the copper itself, the measurement's floor. Until this is understood the
  benchmark is one for 20 to 100 mT.
- **One number is calibrated**: the sheet resistance of the grooves, on the measured time constant. It stands for
  the copper that bridges two filaments and its interface resistances. The time constant goes as its inverse.
  It hardly depends on the mesh (14.2 us on 2784 triangles with the same value).
- **Assumptions that are not the source's:** the radius of the tapes' surface (1.5 mm, from the slides'
  beta = 1.41; the research code had 1.53 mm), n = 15, the widths of the unbridged sample's filaments and
  grooves (184 and 17.23 um, taken over from the research code: that sample's legend is covered on the slide).
  The research code's own result on the same mesh differs by 1.1 % at 50 mT (1.392 mJ/m) with its radius and
  its groove resistance.
- **`em3d.ac`: small-signal frequency response and Debye fit.** Power-law regions become perfect conductors
  (a sheet resistance 1e-9 of the smallest ohmic one), ohmic regions, contacts and a volume stay as they are.
  Checked on a thin ohmic ring against its slowest decay mode (-0.05 %) and the peak pi Phi^2 / (2 L) (+0.08 %).
  It is a linear response: at amplitudes where the filaments' own hysteresis matters it does not apply.
- **Not in the benchmark yet:** the three samples with superconducting bridges (corrected in 0.36.0: they
  need no contacts, only the mesh of a whole bridge period and its run time), several layers, the
  transport-current measurements.
- **Speed** (machine otherwise idle): the 50 mT run takes 86 s against 114 s for the research code on the same
  mesh and steps, a factor 1.3. The cost per GMRES iteration is the same in both (19 and 23 ms): it is the
  far-field product on a cable (278 MB), the lever that has not been pulled. The factor 3.5 measured earlier on
  a generic cable holds on the idle machine too (58 s against 204 s); it came from the research code
  refactorising 76 times there, which it does not do here.

## 0.34.0 (3D: current between a sheet and a volume conductor; electrodes)

- **A sheet can now be in resistive contact with the volume conductor, and current can be fed in and taken
  out through electrodes**: `Model3D(mesh, law, volume=..., contacts=[(region, "volume", rho_c)],
  electrodes=[dict(name=, sheet_nodes= or volume_nodes=, ground=)])` and `run(electrode_currents=)`. This is
  the formulation agreed on 2026-11-27 (DECISIONS D18): the volume's current is J = curl T + grad psi with an
  electric potential V on its nodes, as a sheet's is K = grad T x n + grad psi; the contact is the same exact
  mortar form, between the sheet's triangles and the volume's boundary faces. The research code has nothing
  like it, so the checks are closed forms:
  - a copper bar and an ohmic strip between two electrodes: U = I R to 1e-8, uniform current; during the ramp
    the bar's voltage is inductive (three times I R) and its current crowds to the surface;
  - a lap joint (ohmic tape soldered over 20 mm on a copper bar) against two resistive lines joined by the
    contact's conductance: terminal voltage within 0.03 % for transfer lengths of 5 and 2 mm;
  - the same joint with a superconducting tape at 0.7 Ic: the current stays in the tape and leaves towards its
    end, 37.3 % through the last quarter of the overlap against 36.8 % for a line of zero resistance;
  - all of the fed current crosses the contact (1e-9); implicit Euler's energy identity with the supply's work,
    the losses in tape, contact and bar, to 1e-7 or better; dense and compressed equal to 1e-10.
- **Electrodes are ideal and current-driven.** All nodes of an electrode are at one potential (no contact
  resistance of its own), and its current is prescribed. A voltage source, or a supply circuit, is not there.
  Every set of connected conductors with a fed electrode needs a grounded one or a second fed one (checked at
  set-up; with two fed ones and no ground their currents must add up to zero, which is not checked).
- **Cost in unknowns:** a conductor with a contact or an electrode gets psi and V on every node. For the volume
  that is two per node on top of its edge unknowns (the joint above: 203 for the tape's T, 742 psi, 721 V, 1065
  for the bar's edges).
- **Not tested:** a volume with a hole together with a contact, images together with a volume contact or an
  electrode, a volume of several separate bodies (psi is pinned once for the whole volume: two bodies would
  need two). (Contacts on curved faces of a volume: 0.36.0.)
- **No heat** (until 0.37.0: `em3d.quench`). The Joule heat is there per element (tape, contact, bar: `Q`, `Qc`, `Qv` and the fields behind
  them), the 3D thermal model that would take it is not. A quench of the tape (Kc falling with temperature)
  can therefore not be run yet; what can be seen is where the current goes for a given state of the tape.
- **Newton accepts a step whose residual is at rounding**, separately in the rows that are voltages and those
  that are currents, and tries the full step with its whole residual before any line search. Needed because a
  steady state fed through electrodes starts every step converged, where the line search on the norm of a
  residual that is rounding noise cut the step eleven times and the run collapsed. Side effect on every 3D
  run: the last, confirming iteration of a step is often saved (strip of 12 288 triangles: 134 -> 119 Newton
  iterations on the ramp, 442 -> 407 on AC; same results).

## 0.33.0 (3D: sheets and a volume conductor in one model)

- **`Model3D(mesh, law, volume=TetMesh(...))`**: a volume conductor beside the sheets, in the same Newton and
  the same time stepping. The two are coupled **through the inductance only** (`em3d.mixed`: one operator for
  triangles and tetrahedra, dense or compressed, with images). The research code's mixed operator, reproduced
  to 3e-10.
- **In 0.33.0 no current passes between a sheet and the volume** (that came in 0.34.0): here the volume's
  current is solenoidal with no flux through its surface.
- **Checked:** a superconducting strip 1 mm above a 0.25 mm copper plate in an AC field, the plate as
  tetrahedra against the plate as an ohmic sheet: total loss within 0.9 %, 0.4 %, 0.2 % as the plate's mesh is
  refined (the plate takes two thirds of the loss). Implicit Euler's energy identity with the volume's loss
  (`Qv`, `Qvtr`) to 1e-10. Dense against compressed to 1e-6.
- **Newton and ohmic sheet regions: a slowdown removed.** The size of a Newton update was measured against
  Kc in every triangle, and an ohmic law reports Kc = 1 A/m. In SI units that cut every step to 2 A/m in a
  copper region and asked for convergence to 1e-8 A/m: the strip above an ohmic plate needed 1765 Newton
  iterations where it now needs 418, with steps rejected and halved on the way. Updates in elements without
  a Kc are now measured against the largest Kc of the model. Runs in the research code's units (Kc = 1) were
  not affected, which is why the cable and contact timings did not show it.
- **Not with a volume yet:** its field in Kc(B) when there are images (raises), a temperature-dependent or
  nonlinear resistivity, the volume in the run report's figures, error-driven steps.
- Records carry `Jvol` (per tetrahedron); the state is [T | psi | V | volume | terminals], `model.vol0` the first
  volume unknown.

## 0.32.0 (3D volumes: time stepping)

- **`VolumeModel.run(t_end, B=, source_currents=, ...)`**: variable-step BDF2 (or implicit Euler) for a volume
  conductor, with a uniform field B(t) and/or coil currents. It takes the excitation itself, not its rate: the
  scheme differences the linked flux. Step control on the local error of the state (`rtol`); `breakpoints` at
  the corners of the excitation restart at first order. Against the exact modal solution of the same discrete
  system the error is 6e-4, 7e-5 and 1e-5 of the state for rtol 1e-3, 1e-4, 1e-5; a switched-on sinusoid
  reaches the frequency-domain state to 2e-3.
- **Cost on the compressed path:** about 12 GMRES iterations per step, the preconditioner replaced when the
  step has changed by 1.5. On the dense path the matrix is factorised whenever the step changes, which is
  nearly every step: dense is for small models.
- **`rtol` is relative to the largest unknown**, so small parts of the state (a weakly excited region) are
  resolved to that absolute level only; `atol` adds a floor.
- **Linear only**: constant resistivity. Books: `Q` (dissipated, trapezoid), `W` (magnetic energy of the eddy
  currents alone, without the sources' field), `P`.
- A first version subtracted the source's flux twice when it recovered L x from the step's equation; the run
  then halved its step for ever. Fixed, and a run that exceeds `max_steps` now stops with an error.

## 0.31.0 (3D: eddy currents in volume conductors; TEAM 7 runs)

- **`em3d.volume`**: `TetMesh` (tetrahedra, edge elements, tree-cotree gauge, holes), `VolumeModel` (dense or
  `compress={}`), `frequency(f, B=, source_currents=)` for the steady sinusoidal state, `steady_ramp`, `modes`.
  No air mesh. The research code's `volT` and `volT_fast`, reproduced to 1e-14 on a structured plate.
- **TEAM 7, RMS difference from the measurement over the line's largest measured value** (the research code's
  mesh of 23 174 tetrahedra; structured meshes from 2640 to 37 386 tetrahedra give the same within 1 %):

  | | line A1-B1 | line A2-B2 |
  |---|---|---|
  | 50 Hz, in phase with the coil current | 1.5 % | 2.4 % |
  | 50 Hz, a quarter period later | 2.7 % | 2.4 % |
  | 200 Hz, in phase | 1.3 % | 2.7 % |
  | 200 Hz, a quarter period later | **36 %** | **50 %** |

- **The 200 Hz quadrature values do not agree with the measurement and do not converge towards it** (31 % and
  48 % on the coarsest mesh, 37 % and 53 % on the finest). The research code had the same numbers and its notes
  say the reference paper reports it for converged finite elements too. The model's quadrature field under
  the coil is about 5.5 G where the table has 2 to 4 G. Not understood; pinned in a unit test so that a change
  is noticed. Candidates not examined: the phase reference of the 200 Hz measurement, the plate's
  conductivity, the coil as filaments.
- **The measured current densities (lines A3-B3, A4-B4) are not compared yet.** They need J on the surface;
  the model's current is constant per tetrahedron. A first look at the nearest element suggests the larger
  currents sit on the face towards the coil in the model and on the far face in the table: to be checked with
  a proper evaluation before anything is concluded.
- **Speed: equal to the research code** on the same machine and mesh (set-up 6.4 s against 7.4 s; 50 Hz 3.2 s
  against 3.3 s; 200 Hz 4.6 s against 4.8 s, same GMRES counts): it is the same arithmetic. Memory 344 MB at
  23 174 tetrahedra, 706 MB at 37 386: this is where the GPU and a leaner far field have to come in.
- **No mesh generator for general bodies.** `box_tets` (a block of cells, cells left out for holes) and
  `delaunay_ball` are there; anything else comes as nodes and tetrahedra from a mesher (gmsh is not a
  dependency). A ball from `delaunay_ball` is a polyhedron: its eddy-current power is low by about twice its
  volume deficit (-5.6 % at 1827 tetrahedra).
- **Not ported yet (time stepping came in 0.32.0):** coils in circuits
  (`volT_circuit`), the coupling with sheets and contacts (`ec3d_*`), which is what the tape on a copper block
  needs. Mirror planes (`sym_planes`) are ported and not tested. A temperature-dependent or nonlinear
  resistivity is not there (rho is per tetrahedron and constant).

## 0.30.0 (TEAM 7: geometry, coil and measured values)

- **`benchmarks.team7`** holds the plate, the hole, the coil (`team7.coil()`, for `Model3D(sources=...)` and
  the volume solver to come) and the measured Bz and Jy at 50 and 200 Hz, typed from the scan of the TEAM
  problem description and checked against two other transcriptions. (The solver came in 0.31.0.)
- **The research code compared line A1-B1 at 50 Hz, in phase, with the 200 Hz values** (its table had that row
  twice). Its reported 5.7 % there, which did not fall with the mesh, is not a property of its solver. The
  NGSolve page's table differs from the scan in three digits (listed in the module).

## 0.29.0 (3D: helical cable meshes)

- **`em3d.cables.helical_tapes`**: striated tapes wound on a round or oblong core, one period with a seam;
  regions 0 (filaments, bridges) and 1 (grooves). With `periodic_images(info["period"], K, axis=2)` it is the
  endless cable. The research code's mesh, node for node; an AC run on it reproduces the research solver to
  7e-10 (round and oblong core, dense and compressed).
- **No measured cable is in the repository.** The test uses generic dimensions. The SCSC benchmark waits for
  the citation of its measurements (`docs/dev/REVIEW_2026-11-27.md`, decision 1).
- **Speed:** 12.9 s against 25.4 s for the research code at 3312 triangles (50 steps), 6 + 71 s against
  6 + 252 s at 14 112 triangles, with loss and max T equal to 8 digits (`docs/dev/profile_3d/time_cable.py`).
- **A cable is the expensive geometry for the compressed operator:** long thin triangles make most pairs
  "near" (640 near pairs per triangle at 3312 triangles) and the far field compresses 4 to 7 times only
  (278 MB at 14 112 triangles, 73 MB for a flat strip of the same count). The near product now runs in
  parallel whenever the near matrix is large (it was single-threaded below 4000 triangles: 3.4 ms -> 0.6 ms).
- Not ported yet: several layers (`cable_layers`), the strand model with contacts between tapes (`surfT_pc`),
  the small-signal frequency response for coupling time constants (`ac_tools`).

## 0.28.0 (3D: coils as sources)

- **`Model3D(mesh, law, sources=[coil, ...])` with `run(..., source_currents=lambda t: ...)`**: a source field
  that is not uniform. A source is anything with `A(X)` and `B(X)` per ampere; `kernels.segments` has coils
  of straight segments in closed form (`Coil`, `circular_loop`, `racetrack_rect`: a thick winding as a bundle
  of filaments at Gauss points). The vector potential enters the equations as the flux linked with every
  unknown, the flux density enters Kc(B). Checked: a Helmholtz pair against the same run in a uniform field
  (1e-5), the current induced in a thin ring by a coaxial loop against Maxwell's mutual inductance (1 %, the
  ring's width), with implicit Euler and BDF2.
- **Sources are prescribed currents.** Nothing acts back on them: no voltage on the coil, no circuit. A coil
  in series with the conductor, or one that reacts to it, needs the circuit coupling that 3D does not have yet.
- **`images=` does not mirror the sources.** Images apply to the sheet currents only: give the whole coil, and
  for a periodic cell a source with the same period.
- **The linked flux is a 7-point rule of A on every triangle**: right while the source's field is smooth on the
  scale of a triangle. A filament closer to a sheet than a few triangle sizes is not resolved, and a thick
  winding is a set of filaments: next to it the field is that of the filaments, not of a current density.
- (Internal: `Model3D.step` takes `flux_rate`, the rate of change of any further linked flux.)

## 0.27.0 (3D: resistive contacts between sheets)

- **`Model3D(mesh, laws, contacts=[(region_k, region_l, rho_c), ...])`**: the triangles of two mesh regions face
  each other across a contact of resistance times area rho_c (ohm m^2). On every sheet with a contact the sheet
  current gets a part with a divergence (K = grad T x n + grad psi) and the sheet an electric potential V; the
  contact transfers (V_k - V_l) / rho_c per area through the exact mortar form (`em3d.mortar`), on matching and
  non-matching meshes. The research code's formulation (`surfT_contact`), reproduced to 6e-10 on a copper strip
  under two superconducting filaments, dense and compressed.
- **What a contact needs from the mesh:** the two regions must overlap in the projection along the mean normal
  of the first (or along `normal=`, or in a node chart `chart=` for curved faces), and where more than two
  sheets overlap in that projection `max_gap=` has to keep the wrong pairs out. Planar contacts are tested;
  for curved ones give `gap=` (0.36.0).
- **Not tested with contacts:** transport current through a contact (a joint: terminals on two different
  sheets), holes, periodic cells with a seam, Kc(B) in the self field, mirror images. The equations are in
  place for all of them; the first three are what a cable and a joint need and come with the cable stage.
- **The sparse factorisation of the preconditioner is ordered by COLAMD when there are contacts** (and by
  MMD_AT_PLUS_A without, as before). With the latter the contact system's factors filled in so much that a run
  of 7168 triangles took 115 s instead of 9.9 s; the research code had COLAMD there for the same reason.
- **Books:** `Qc`, `Qctr` are the loss in the contacts, separate from the sheets' `Q`, `Qtr`; implicit Euler's
  identity `Wext + Wsrc = Q + Qc + (W - W_0) + Dnum` closes to rounding. Records carry `psi`, `potential`
  (nodes) and `contact_current` (the integral of |j| over each contact).
- **Internals that changed for everybody:** the state vector is [T | psi | V | terminals]; `model.N` counts all
  unknowns and `model.nT` those of T (the hole currents are `x[mesh.n_int : model.nT]`); the conductor laws
  work on `model.g(x)` and the current density is `model.K(x)`. Without contacts results are unchanged.

## 0.26.0 (3D: Kc in the field of the sheet currents)

- **`Model3D` now adds the field of its own sheet currents to the applied one when a law depends on B**
  (`self_field`, on by default for such laws; `self_field=False` is the behaviour up to 0.25.0, which saw the
  applied field only). Results with a field-dependent Kc change accordingly: on a 4 mm tape with a Kim law
  (B0 = 20 mT) at 0.6 Ic the loss rises by 32 %, and agrees with the 2D solver within 0.2 %.
- **How the field is computed** (`em3d.field.SheetField`): exact field of every triangle within 4 of its sizes,
  with the principal value on the triangle itself; point sources summed by a tree beyond. Largest error over
  the largest field against the exact sum of all triangles: 2e-4 to 3e-4 (flat sheet, two sheets closer than a
  triangle, periodic chain). With the near part within 2 sizes 1.3e-3 to 1.7e-3, with none 33 to 42 %. The
  tree's opening `theta` is 0.1; the research code's 0.4 is 1 to 2 % off in the largest field, which is what
  its Kc(B) had. Options through `Model3D(field=dict(near_factor=, theta=))`.
- **Cost:** 18 bytes per near pair (48 MB at 12 288 triangles, 256 MB at 57 600), set-up 1.1 s and 6 s, one
  evaluation 7 ms and 41 ms (research code: 123 ms and 656 ms at its looser opening).
- (Since 0.46.0 it is, by default, without the Jacobian's term.) **Kc is not inside the Newton iteration in 3D** (it is in 2D). It is evaluated at the state extrapolated to
  the end of the step, and where there is no extrapolation (first step, after a breakpoint) the step is solved
  up to 3 times with Kc updated in between (`kappa_iters_corner`). The error against a Kc converged in every
  step is second order in the step: AC transport current at 0.7 Ic with 62 / 125 / 250 steps per period
  +0.80 / +0.20 / +0.05 % of the loss; AC field -0.29 / -0.10 / -0.03 %. For comparison, the time integration
  itself is -5 % (implicit Euler) and +1 % (BDF2) off at 62 steps. `model.kappa_iters = 2` adds one corrective
  solve to every step (0.02 to 0.06 % left, set by `kappa_tol` = 1e-3) for 1.5 times the Newton iterations.
- **The tangential field enters by its magnitude.** A law that needs the sign of the angle (a tilted ab-plane,
  face-to-face stacks: `KcFromFit(signed=True)`) is not supported in 3D yet: it needs the direction across the
  tape for every triangle, which a general mesh does not carry.
- **`Model3D.field_at(x, X)`** gives the field at points off the sheets by a direct sum over all triangles (7
  points each, exact for triangles nearby): meant for a few thousand points, not for a field map of millions.
- Records carry `Bself` (triangles x 3, tesla) when the self field is on.

## 0.25.0 (2D: the same starting point for Newton)

- **A step of the 2D model starts where the residual is smallest between the last state and its
  extrapolation** (fractions 1, 1/2, 1/4, 0, tried while the residual falls; `Model2D.predictor_fractions`,
  `()` restores the full extrapolation). Same results in all digits printed. On the 14 T benchmark's
  development mesh (3 x 20, ramp and flat top): implicit Euler at 10 s 1244 -> 1001 Newton iterations and
  148 -> 125 s; BDF2 at 20 s 1006 -> 667 iterations and 184 -> 90 s, and the 42 "poor preconditioner" events
  with their 93 direct solves are gone (they came from the overshooting start).
- **Each trial costs a residual**, which with a yoke is a yoke solve: 2 trials on a smooth step, up to 4 at a
  front. That is why the gain in time is smaller than in iterations with implicit Euler.
- **The fraction 1 has to stay in the list.** While everything is below Kc (the start of a ramp) the
  extrapolation is exact and one iteration per step is enough; with (1/2, 1/4, 0) the same steps took 27
  iterations instead of 11. In the penetrated state a fixed half would be slightly better still (936
  iterations against 1001 on the benchmark with Euler); the residual is not a perfect guide.
- **Tried and dropped:** preferring the smaller fraction unless the larger one is better by a factor (1.5,
  2.5): more iterations everywhere (2D 1075, 3D 143 and 452).
- **A unit test's tolerance was wrong, not the result:** the power of a blocking diode (1e-8 W beside 6 W)
  was compared to 1e-5 of itself; it is set by a current below the tolerance of the state and moved by 6 %
  with the path of the iteration. It now has the floor of the state it is computed from.
- **The finest benchmark run (15 x 40, 45 600 unknowns, BDF2) was restarted from its record at 400 s with this
  change**: with the full extrapolation it had slowed from 35 to 106 minutes per 100 s of ramp, with GMRES
  failures at 800 iterations.

## 0.24.0 (3D: where Newton starts, the hybrid primal-dual Newton, a floor for the linear solves)

- **The extrapolated starting point of a step was costing iterations, not saving them.** Extrapolating the last
  two states pushes the elements at a moving front above Kc, where E ~ (K / Kc)^n is far too large, and Newton
  then comes back by a factor 1/e in the residual per iteration (8 of the 14 iterations of a step, measured).
  The step now starts at the fraction (1, 1/2, 1/4, 0) of the extrapolation with the smallest residual
  (`Model3D.predictor_fractions`; `()` restores the full extrapolation). Same solutions; Newton iterations
  on the strip of 12 288 triangles 172 -> 134 (field ramp) and 732 -> 442 (one period of AC), run time
  11.8 -> 9.1 s and 56 -> 34 s (research code: 21.5 s and 91 s). (The 2D model got the same start in 0.25.0.)
- **`Model3D.newton = "pd"`: the research code's hybrid primal-dual Newton**, elements above 1.1 Kc linearised
  through the inverse law. It is an option, not the default. Measured Newton iterations, safeguarded start /
  with "pd": field ramp 141 / 134, AC at 0.8 of full penetration 303 / 311, AC at twice that with coarse steps
  187 / 155, transport current at 0.9 Ic 467 / 326. So: use it for heavy steps and for transport current; it
  gains nothing where no element goes far above Kc. On the compressed path it costs more preconditioner
  factorisations (the tangent of the dual elements moves): 34 s primal against 35 s on the AC strip. The
  research code's own two Newtons on that strip: 91 s primal, 136 s primal-dual.
- **With a transport current the first Newton step still overshoots** (the change of the terminal current is
  not in the starting point); the research code's inductive predictor for that is not ported.
- **The compressed GMRES has an absolute floor now** (`krylov_compressed["floor"]` = 1e-13 of the size of the
  residual's terms). Without it the last Newton iteration of a step asked for a residual below the rounding
  of the products; no failure was seen from it on the primal path, but each cost 5 to 15 iterations for
  nothing, and the primal-dual Newton, which iterates on after the residual is at zero, failed on it.
- **One product with M per Newton iteration, whatever the line search does** (it used one per trial length).

## 0.23.0 (3D: the compressed model)

- **`Model3D(compress={})` is the path for more than a few thousand triangles.** Same equations; the
  inductance is an H-matrix far field plus an exact sparse near field, the Newton systems go through GMRES
  with a sparse factorisation of the near field. On a strip of 12 288 triangles: 105 MB, 1.5 s of set-up,
  0.6 s per time step (8.6 Newton iterations of 8 GMRES iterations each), against 1.2 s per step for the
  research code on the same mesh and steps, with the same result (max T equal to 2e-10).
- **Where the time goes at that size:** 80 % in the operator's product (6 ms each, 8 threads; 26 ms at 57 600
  triangles), of which the far field's low-rank factors are the larger part (397 MB at 57 600 triangles: the
  product is bound by memory traffic). The levers not pulled yet: single-precision factors, nested bases
  (H2) or a fast multipole far field, and the GPU.
- (The Newton count was 172 iterations here against 150 of the research code's hybrid Newton; see 0.24.0.)
- **The preconditioner's near field is cut at 2 triangle sizes with the shifted kernel** (`pc_factor`, `shift`).
  On single sheets both the plain and the shifted cut are positive definite; the research code needed the
  shift for stacks of many tapes, which are not tested here yet.
- **`threads`**: the far field and the near field are applied in parallel on meshes above a few thousand
  triangles (8 threads by default). In a container with two virtual CPUs set `compress=dict(threads=1)`:
  dispatching threads there cost more than the product (parent repository's notes).
- **Not covered by a test on the compressed path:** more than one conductor law region with a normal region
  (the dense path is), sheets stacked closer than their element size.

## 0.22.0 (3D: images, endless strips, transport current; the point-kernel H-matrix)

- **A periodic chain is finite.** `periodic_images(period, K)` is 2K + 1 periods, not an endless conductor.
  Against the 2D solver (a 4 mm tape): loss per length under transport current -8.4 % with a chain of 10 mm,
  -0.9 % with 34 mm, -0.2 % with 122 mm; in a perpendicular field +1.5 %, +0.2 %, +0.08 %. Make the chain many
  conductor widths long, most of all when there is a net current.
- **The voltage per length of an endless strip with a net current is not a number**: it grows with the
  logarithm of the chain's length (no return conductor is in the model). The loss and the current
  distribution converge; `V` is for comparing like with like, or for go-and-return arrangements.
- **A terminal's current is prescribed, a hole's is free.** A loop of the boundary that closes only through a
  periodic seam is a terminal (zero current unless `run(currents=...)` says otherwise): an applied field
  cannot be allowed to drive a net current along an endless strip without a return path. Strands joined at
  their ends, where the field does drive currents between them, come with the cable stage.
- **A mirror plane must not cut a sheet.** Images work for sheets that stay on one side (two tapes, mirrored).
  A sheet that crosses a mirror plane needs its nodes on the plane as unknowns on an edge that is not a
  boundary; the mesh has no such edges yet.
- **The triangles' diagonals alternate**, so a straight strip is not meshed identically at every position
  along it: on an endless strip 1 % of Kc flows across the tape where nothing should.
- **`sub_factor` is 0.5 by default now** (pairs closer than half their size get the subdivided outer rule, the
  research code's compressed setting); its dense solver had none, which `sub_factor=0` reproduces.
- (`linalg.hmat_point.PointHMatrix` came in here; the compressed model that uses it in 0.23.0.)

## 0.21.0 (3D: the dense stream-function model)

- **What exists:** `em3d.Model3D` on a triangulated surface, dense operators, a uniform applied field B(t),
  sheets with holes, sheet laws by region, implicit Euler and BDF2, a run report with the mesh and the current
  density on it. **What does not, yet:** mirror and periodic images, transport current, compressed operators
  (so: a few thousand triangles at most), Kc from the self field, contacts between sheets, iron, heat.
- **Kc sees the applied field only.** The self field of the sheet currents is not in Kc(B) yet (it needs the
  field evaluation that comes with the next stage). For a tape in its own field this is the dominant part.
- **The diagonal of the inductance matrix is exact here and was a quadrature in the research code** (3.8e-4
  high per self term). On the reference strips the nodal T differs by 1e-6 to 2e-3 of its maximum between the
  two; `Model3D(self_term=4)` reproduces the research code to 2.5e-10.
- **The far field is one point per triangle** (product of areas over the distance of the centroids) beyond
  `near_factor` = 4 triangle sizes, as in the research code. Moving that boundary to 6 changes entries of P by
  up to 1 % on a coarse mesh.
- **Stacked sheets closer than their element size need `sub_factor`** (about 1): the 7-point outer rule is
  2e-3 off at a tenth of a triangle size (`kernels.tri3d`). The default 0 is the research code's dense solver.
- **A hole is a rim of a sheet that is not its longest one.** A sheet whose hole is larger than its outer
  rim in extent does not exist; a sheet with two rims of equal extent (a tube) gets one of them as the hole,
  which is right for a closed tube and has not been tested.
- **Speed:** equal to the research code within the noise of a busy machine (strip of 1920 triangles, 100
  steps: 0.2 + 2.5 s against 0.8 + 2.1 s). Dense; not the path for large models.

## 0.20.0 (3D begins: near-field integrals on triangles)

- **Only the kernel exists so far.** `kernels.tri3d` is the first piece of the 3D solvers; there is no 3D
  solver in the package yet.
- **The outer integral of a pair of triangles is a quadrature, and how good it is depends on their distance**
  (the inner one is exact). Measured relative error of the 7-point outer rule: 2e-9 at 5 triangle sizes apart,
  1.4e-6 at 1 size, 1.7e-5 at 0.3 sizes in one plane; stacked above each other 2.4e-5, 1.3e-4 and 2.2e-3 at 1,
  0.3 and 0.1 sizes; 2.4e-3 for two triangles sharing an edge. With the outer triangle cut 4 x 4
  (`pair_integrals_subdivided`) 100 to 10 000 times smaller, and 1.9e-4 for a shared edge. A solver has to
  choose per pair; stacked tapes at a gap far below the element size are the case that needs subdividing.
- **The self term by quadrature converges as 1 / ns^2**: 3.8e-4 high at ns = 4, the research code's setting.
  `self_integral_exact` is the closed form.
- **The research code's values are 4e-10 low** in every pair integral: its quadrature weights had ten digits.

## 0.19.1 (the first step after a corner; the compressed solve on short steps)

- **Up to 0.19.0 `run` could not start a plateau with a short step.** `dt_plateau[0]` is the first step of
  the run and a lower bound afterwards; a plateau that follows a ramp continued with the ramp's step. The
  relaxation behind the corner then carries a large error: the loss of the first second after a ramp was
  +19 % with uniform steps, in either scheme. `dt_corner` (0.19.1) is the step right after every breakpoint:
  with a twentieth of the step, growing by 1.3, BDF2 is at -4.6 %, -2.1 %, -0.7 % (10, 20, 50 steps per
  second), implicit Euler's trapezoid book at -1.4 %, +1.0 %, +1.6 %. The usage text and `PROFILE_2D.md`
  said until 0.19.1 that `dt_plateau` did this; it did not. `hts14.first_ramp` and the benchmark's reference
  values use uniform steps on the flat top, so their flat-top loss carries this error (the comparison with
  GetDP and the research code is like with like).
- **On the benchmark's finest mesh (45 600 unknowns, compressed) the linear solver did not converge on short
  steps taken from a penetrated state.** A run restarted at 100 s of the ramp with steps of 1 to 5 s:
  13 of 51 Newton systems did not reach 1e-6 in 400 GMRES iterations (282 iterations per system on
  average); the same mesh from the virgin state with the same short steps, and with steps of 10 and 20 s,
  had none. The model warns and counts (`gmres_failures`, in the report); Newton goes on with the inexact
  correction, which costs iterations. Cause not investigated. Workarounds taken for the benchmark run:
  uniform steps on the ramp, and a larger Krylov basis (`krylov_compressed["m_max"] = 800`).

## 0.19.0 (signed field angles: tapes that face each other)

- **Which sign belongs to which tape is yours to decide.** `face=+1` evaluates the fit at the angle
  atan2(Bn, Bt) in the sheet's own frame (t from p1 to p2, n to its left), `face=-1` at minus that. Whether a
  given physical tape is +1 or -1 depends on which side carries the REBCO and on the sign convention of the
  measured dataset; the fit files here keep the dataset's angles. If the orientation of the tapes in a
  winding is not known, run both: the difference is the uncertainty (12 % in Kc at 15 K, 1 T, 45° for the
  SuperOx fit; zero in the plane and along the normal).
- **Only fits evaluated through `KcFromFit` can be signed** (`senatore.SenatoreFit`: SuperOx and FFJ).
  `KcFleiter`, `KcKim` and `KcTable` take |Bt| and |Bn|: the Fleiter law has no tilt in it, and a table is
  folded to 0..90 degrees. A Fleiter fit to an asymmetric dataset is a fit to its symmetric part.
- **A sheet that stands for a face-to-face PAIR** (homogenised) still wants the folded law with a fit made
  with `f2f=True`; `signed=True` refuses such a fit. That mean is right when both tapes of the pair see the
  same field, which a homogenised sheet assumes anyway.
- **With `PowerLawFitN` the Kc(B) term of the Newton Jacobian is about half of what it should be**, for either
  face: it treats E as a function of K / Kc alone, and with n taken from the fit n changes with Kc as well.
  Found by the finite-difference test written for the signed angle; it was so before. Newton still converges
  (an inexact Jacobian costs iterations, not accuracy); not measured how many.
- **Not covered by a test:** signed angles in the axisymmetric metric, with iron, and on the compressed path
  (the sign is applied where the laws are called, which those paths share).

## 0.18.0 (permanent magnets in the 2D iron solver)

- **The magnet law is the recoil line only**, B = mu0 mu_r H + Br: no knee, no irreversible demagnetisation,
  no temperature dependence of Br. A magnet that the model drives below its knee keeps its magnetisation
  here. **How to recognise it:** `Iron.magnet_working_point` (and the run report) give mu0 H along the
  magnetisation; in the example Halbach ring its lowest value is -1.18 T at a remanence of 1.1 T, which only
  a high-coercivity grade survives. The minimum is taken over triangles and deepens with mesh refinement at
  corners between segments, where the field is singular; read it with the mean.
- **Magnets are static.** A run starts with their field present and no screening currents from it (a
  conductor cooled in the field). A conductor cooled first and then brought into the field is not what
  `magnet_scale` models: that ramps the remanence, which changes the field everywhere in proportion, while a
  magnet that is moved in changes its shape as well.
- **Energy balances with a magnet close to mesh accuracy only.** The energy of a current in the magnet's
  field, K . A_magnet, enters the energy half through the potential on the sheets and half through H in the
  magnet's elements: two discretisations of one number. Implicit Euler's identity
  (work = loss + energy + Dnum), exact to 1e-9 with linear iron alone, closed to 2.6e-4 of that interaction
  energy on a test mesh and to a quarter of that on one twice as fine. The currents are not affected: a
  static magnet next to linear iron changes nothing in the solution, and the supply's work was equal to
  1e-9 with and without it.
- **No magnet data is shipped** (D11): remanence and recoil permeability belong to a grade, a temperature and
  a data sheet.
- **In axisymmetry the field per triangle near the axis is unreliable**, in magnets as in iron: read volume
  means, or the field in the air.
- **Not covered by a test:** a magnet in contact with nonlinear iron in one connected mesh (tested: adjacent
  magnet segments sharing nodes; a magnet 1 mm from a saturating plate); magnets with mirror images (the
  magnetisation of the image is whatever the symmetry of the potential implies, which is yours to make
  true); magnets on the compressed path; `magnet_scale` with `scheme="bdf2"`.
- **No research-code reference** (its 2D solver had no magnets). Tests: a transversely magnetised rod and an
  axially magnetised sphere against their closed forms (0.04 % and 0.5 % on the test meshes, second order), a
  Halbach cylinder, continuous and in 8 and 16 segments, against Halbach's formula (0.15 %), and a magnet
  beside an iron plate at 2.3 T against the same magnet written as surface currents (0.43 %).

## 0.17.0 (second-order time integration, `scheme="bdf2"`)

- **Implicit Euler stays the default.** The reference values of the benchmarks were computed with it and
  the reference tests compare to 1e-8. `scheme="bdf2"` is asked for explicitly.
- **The benchmark's reference values carry implicit Euler's time error**: on the development mesh the loss of
  the first ramp at steps of 10 s (102 924 J/m) is 0.48 % below the time-converged value (103 417 J/m, BDF2 at
  2.5 s), with the flat top 0.61 % below (118 478 against 119 202); b3 after the flat top -25.837 against
  -25.823. Within the 1 % asked of the comparison with GetDP, whose own time error is not known.
- **With `"bdf2"` the rectangle book `Q` is worthless** (+9 % to +18 % on a ramp where `Qtr` is within
  1.5 %) and `Dnum` is nan. Quote `Qtr`, `Enet`. A driver or a report that prints `Q` prints a wrong number.
- **The relaxation right after a corner is not better than with implicit Euler** unless the plateau starts
  with short steps (`dt_corner` in `run` since 0.19.1, `dt0` in `run_circuit`): +2.8 % after 1 s of hold with 20 uniform steps
  where implicit Euler's books are -0.9 % and -1.2 % (which is a cancellation: its loss of the hold alone is
  -5 % and +12 %).
- **A step more than twice the one before is an Euler step** (BDF2 is not stable for step ratios above 2.4),
  as are the first step and the step after every breakpoint and event. Steps that land on a record and are
  followed by a full step can fall under this; a few Euler steps cost little accuracy, many would.
- **Error-driven steps (`lte`) use implicit Euler's error estimate with `"bdf2"`**: conservative. On an L-R
  decay at `rtol=1e-3` the steps were the same (49 against 48) and the error 33 times smaller; no estimate
  that would let BDF2 take the longer steps it could afford is built.
- **Heat conduction itself is still implicit Euler.** With `"bdf2"` the heat SOURCE is second order (the
  trapezoid of the powers, so that the thermal book equals `Qtr` and `Enet`); the temperature field of the
  conduction variant is integrated at first order as before. The adiabatic variant has no time integration
  of its own.
- **A network with a time derivative of its own unknowns** (none exists in `em2d.circuit`) would get the
  shortened step and the last value, not the BDF2 combination, in its `rows`.
- **Not covered by a test:** `"bdf2"` together with quench AND a yoke; a restart of a run from a saved
  state (it begins with an Euler step, so it differs from the uninterrupted run by more than the Newton
  tolerance, unlike implicit Euler); n = 30 on the full benchmark with every tape resolved.
- **No research-code reference**: its solvers are implicit Euler throughout. Tests: closed forms (L-R decays
  with field and lumped inductance, a band in a field ramped as t squared), convergence against fine steps.

## 0.16.0 (contact resistance that follows the temperature)

- **No contact-resistivity law is shipped** (D11): `TurnLadder(R=...)` takes your R(T), or
  `turn_contact_resistance` with your rho_ct(T). A contact that is a layer of metal of thickness d has
  rho_ct = rho_metal(T) d, which is the case the test uses (copper); a pressed contact between surfaces has
  no law here that we could stand behind.
- **The temperature of a contact is the mean temperature of the conductor it heats** (its own turn by
  default), over the whole turn. A contact layer with a temperature of its own, between two turns at
  different temperatures, is not resolved.
- **Until a thermal model runs, the contact is at `T0`.** A `run_circuit` without `thermal=` uses R(T0).
- **Not covered by a test:** R(T) with the conduction variant, with a dump resistor (extract mode), with iron
  or with compressed operators. Tested: one turn against the coupled ODE (0.2 % at 200 steps), adiabatic.

## 0.15.1 (continuing a run with a yoke in a new model; Newton iterations and the mesh)

- **Newton needs 7 to 15 iterations per step while tapes are being penetrated (n = 30), and no mesh changes
  that.** 1 to 3 iterations as long as no element carries its critical current; then the power law makes
  Newton's first iterations linear (residual / e per iteration), longer for larger n (6, 8, 12 per step at
  n = 15, 30, 60). A coarse mesh needs fewer only because its elements get there later, and its early-ramp
  loss is wrong by an order of magnitude (3.4 J/m with 3 lines per cable against 44 with all 15 tapes, at
  100 s of the 14 T block coil's ramp). Choose the mesh for the result. Table, mechanism and what was tried:
  `../dev/PROFILE_2D.md`, "Newton iterations per step".

- **Up to 0.15.0, a run with a yoke that was continued in a NEW model started with the wrong Kc(B).**
  `run(x0=..., t_start=...)` and `run_circuit(state=...)` evaluated the first Kc(B) before the model had a
  yoke state, so without the yoke's field. With Kc(B) in the Newton Jacobian (the default) the steps
  themselves were right and only the first half step of the trapezoid loss book was wrong; with Kc lagged the
  first pass of the first step used it as well. On the 14 T block coil continued at 18.5 kA the trapezoid
  loss of the continued part was 0.66 % high. Fixed. Continuing on the SAME model object was never affected
  (it still held the yoke's state), which is what every test and example did; found by killing and
  restarting a run of `examples/hts14_first_ramp.py`, whose `restart=1` builds a new model.

## 0.15.0 (Joule heat of turn-to-turn contacts in the thermal models)

- **The heat of a discharge is short of the released field energy by implicit Euler's numerical dissipation.**
  The heat source of a step is dt x (power at the end of the step), for the sheets (since 0.13.0) and for the
  contacts. On a decaying current that is less than what the field gave up; the difference is `Dnum` of the
  run. Measured on a no-insulation pancake opened at full current, contact time constants of milliseconds:
  13 % of the released energy with the default `growth=1.3` from `dt0=5 ms`, 7.5 % from 1 ms, 3.9 % with
  `growth=1.1`, 2.8 % with 1.05, 0.8 % with 1.02 from 0.2 ms; `lte=dict(rtol=1e-3)` 1.8 %, `rtol=1e-4` 1.0 %.
  The turns ended at 27.8 K instead of 28.4 K (from 20 K). **How to recognise it:** compare the change of
  `Dnum` over the discharge with the change of `W`. **Workaround:** `growth` near 1 or `lte` when the
  temperature matters. `Enet` (the trapezoid book of the same contact power) is as far off in the other
  direction (+17 %, +10 %, +3 % where the heat is -13 %, -7.5 %, -2.8 %); an earlier version of this entry
  said it was within 0.2 to 6 %, which was an accident of a terminal current that jumped (next entry but
  one). **Adding `Dnum` to the heat is not the remedy** (examined 2026-11-26,
  `../dev/PROFILE_2D.md`, "Which loss book"): it is exact on a free decay and wrong by factors whenever a
  supply is connected (heat +70 % while charging through contacts, loss x 3.3 on a current ramp), because
  there it is the error of Euler's book of the supply's work, not heat.
- **No loss book is the right one everywhere.** On a superconducting current ramp at 10 steps Euler's own
  book (`Q`) was 2.8 % high and the trapezoid book (`Qtr`) 14.5 % low (0.6 % and 3.2 % at 50 steps); on a
  decay Euler's is 12.7 % low and the trapezoid book 17.3 % high; while charging through contacts both are
  low. The advice "quote `Qtr`" does not hold in general. **How to recognise a step that is too long:** the
  two books differ. On the 14 T block coil with
  every tape resolved they differ by 8 % at 200 s (593 against 549 J/m, steps of 10 s). Quote a loss with
  the difference of the two as its uncertainty, or refine the steps until they agree. Or use
  `scheme="bdf2"` (0.17.0), whose trapezoid book is closer by factors of 2 to 20.
- **A terminal current that jumps must be an event, not a discontinuous function.** With
  `I_T = lambda t: 150.0 if t <= 3.0 else 0.0` the trapezoid books (`Qtr`, `Enet`) take the power just before
  the jump as the start of the first step after it and miss half of that step's heat. `run_circuit(events=
  {3.0: f})` with `f` switching the network (`net.supply(...)` or `net.extract(...)`) restarts the books with
  the power after the switch. The Euler books and the states are not affected.
- **Contact heat is spread uniformly over the surface of the turn that the contact shunts.** Where within
  one turn pitch it belongs is below what a ladder resolves: the ladder has one contact per turn, a winding
  of N turns has N - 1 layers between turns. `contact_heat="split"` (half into each of two neighbours, as
  the first 0.15.0 commit had by default and as the research code's driver did) gives the two end turns a
  half and one and a half contacts' heat: on the example pancake the innermost turn ended at 26 K and the
  outermost at 30 K with 28 K between, a difference made by the model. A contact that heats a co-wound tape
  or anything else that is not a sheet of the model: give `contact_heat` as an array of shares.
- **Up to 0.15.1 the contact resistance did not depend on the temperature**: a contact that warmed kept its
  `R`. Since 0.16.0 `R` may be a function of the temperature.
- **Only `TurnLadder` deposits heat.** The dump resistor and the diodes are outside the winding. A `Diagonal`
  row heats nothing, and its `power` reads the row as a resistor in series with a source, P = (beta/alpha) I^2:
  for a row used as a contact fed by a known terminal current, (1, R, -R I_T), that is not the contact's
  dissipation R (I_T - I)^2. Use `TurnLadder` for windings with contacts.
- **In a Cartesian model with lumped turn lengths the thermal books are per metre of conductor** (J/m), while
  the network's are joules: `energy["network"]` is the sum over the circuits of (contact heat / turn length).
  With one `ell` for all turns it is `Enet["contacts"] / (mult ell)` up to the difference of the two books.
- **Not covered by a test:** contact heat together with iron, with compressed operators, or with a law that
  follows the temperature in a `run_circuit` (the fixed point between currents and temperatures is the one
  of 0.13.0, tested there with prescribed currents and with a shorted ring).
- **No research-code reference.** One of its drivers put contact heat into its finite-volume heat code
  (half into each of the two turns of a contact); nothing was tested there. The tests here are a closed form
  (one turn discharging through its contact) and energy identities per turn.

## 0.14.0 (2D solver: compressed operators for large models)

- **Compression is slower than dense below roughly 10 000 unknowns** (twice at 4560) and faster above
  (15 200: 68 s against 89 s, 2.5 GB against 16.7 GB). Timings: `../dev/PERFORMANCE.md`.
- **Large is still slow.** The 14 T block coil's converged mesh (45 600 unknowns) takes about 110 s per time
  step on 4 threads: hours for a ramp. Run it as a background or batch job, with a report so that a killed
  run leaves its records (`examples/hts14_first_ramp.py lines=15 ne=40` does that for this benchmark: every
  record goes to a CSV file as it is made).
- **The iteration count grows with the mesh.** GMRES iterations per Newton system on the 14 T block coil with
  iron and Kc(B): 14 at 4560 unknowns, 39 at 15 200, 91 at 45 600 (6 to 7 on the dense path). The preconditioner holds the
  near field of M and the far field of the uniform sheet currents; what it lacks is the rest of the far field
  (the magnetisation of one tape acting on distant ones), the Kc(B) term and the iron's term. The remedy that
  scales, an H-matrix LU, is not built. Lever meanwhile: a wider near field (`leaf=128`, or `eta=0.8`): at
  15 200 unknowns it halved the iterations (22 to 12 per system, without iron and with Kc lagged) and made the
  setup and each new preconditioner about three times as expensive, so it pays on long runs only.
- **With one tape per group (insulated tapes with prescribed currents) the sheet-current part of the
  preconditioner has nothing to act on**: the net currents are fixed. Such a stack is limited by the coupling
  of the tapes' magnetisation across a distance of about a tape width; use a `leaf` of several sheets.
- **The sheet-current part needs 8 (N - ns) ns bytes** (N unknowns, ns sheets) and ns sparse solves for every
  new preconditioner. Above `krylov_compressed["sheet_bytes"]` (1.5 GB) the model falls back to the near
  field alone, with about four times the iterations where tapes share groups; the run report says which was used
  (`sheet_modes_in_preconditioner`). A winding of thousands of single-tape turns is in that case, and by the
  previous point loses nothing by it.
- **A new preconditioner is built whenever the time step changes by more than 30 %.** Runs with a fixed step,
  or with `dI_max` on ramps and a slowly growing plateau step, keep one for many steps. Error-driven steps
  (`lte`) on the compressed path have not been measured.
- **`stats["gmres_failures"]` must be zero.** A Newton system that GMRES could not solve to tolerance warns and
  is counted; its inexact correction is still used, and Newton's own convergence test decides the step. The
  research code returned such corrections silently, which cost a factor of 35 on the case where it was found.
- **Threads are off by default, on purpose.** The research code's H-matrix product ran on as many threads as
  numba had, each with its own output array: on a 2-core cloud container that made the product 3 to 6 times
  SLOWER and invalidated every timing taken there. `compress=dict(threads=4)` is for a machine of your own;
  measured gain 1.9 times on the run at 15 200 unknowns on a MacBook (M5 Pro).
- **`tol` bounds the blocks, not the result**: compare a run at a tighter `tol` before quoting more digits than
  about ten times `tol`.
- **A kernel with rounding noise in its far field cannot be compressed below that noise.** The ring kernel's
  was removed in 0.9.0. If you add a kernel, check its distant entries against a second evaluation: the
  symptom is blocks at the rank limit (`M.info()["blocks_at_kmax"]`), and memory, not a wrong number. A block
  that does not reach `tol` within `kmax` is stored exactly if small and refused with an error otherwise.
- **The research code's compressed matrices could be wrong in two ways that are fixed here.** (1) A far block
  that reached the rank limit kept its factors without having met the tolerance. (2) A block whose first six
  sampled rows were exactly zero was stored as zero (the field component along a line of collinear elements
  vanishes exactly, so a cluster that begins with such elements and continues with others qualifies). Neither
  was seen to affect a result; old results have not been re-checked for it.
- **Not ported:** the far-field row-sum lumping of the near part (measured in the research code as 2.5 times
  MORE iterations). **Not covered by a test:** error-driven steps on the compressed path. (Quench on the compressed path: tested since 0.17.1, equal to the dense path to 3e-12 K.)
- **Not available with `compress=`:** `linear = "direct"`, `shielded_state`.

## 0.13.0 (quench in 2D)

- **A 2D quench has no propagation along the conductor.** Every turn is in one state over its whole length:
  the whole turn shares current with its copper at once. The time to the hot-spot limit and the voltage are
  those of a turn quenched everywhere, not of a normal zone that grows from a point.
- **`rho_cu` was wrong at small fields in the research code and in this package up to 0.12.2.** Its
  magnetoresistance polynomial was evaluated below the minimum of its range and returned up to 100 times the
  resistivity at 1 mT and 80 K, 2000 times at 100 K (wherever B < 0.03 rho / 1.553e-8, a few millitesla above
  50 K), with a jump at 1e-6 T. Fixed: quadratic below the fit's minimum, zero at zero field. Affected: any
  computation with warm copper next to a field zero, which is where a tape's self field changes sign. In this
  package it stalled the Newton iteration of the first conduction test at 80 K; that is how it was found.
- **Up to 0.14.0, Joule heat of contacts did not enter the thermal model.** `TurnLadder`'s contact loss was
  booked (`Enet`) but not deposited as heat: a no-insulation coil's contacts stayed cold. Fixed in 0.15.0;
  a `run_circuit` with a `TurnLadder` and `thermal=` gives higher temperatures since then
  (`TurnLadder(contact_heat=None)` restores the old behaviour).
- **`KcLinearT` is a textbook approximation**, exact at T0 and at Tc only; its `Tc` is the temperature at which
  Ic vanishes at the field of interest. For numbers that matter build a `KcOfT` from fits at several
  temperatures. Above Tc a power law needs a parallel normal path (`Stabilised`): alone it is left with a
  floor of 1e-4 of its critical current.
- **A tape is isothermal through its thickness**, and with `Adiabatic(cells="sheet")` also along its width.
- **Not covered by a test:** quench together with iron; quench with error-driven steps (`lte`).
- **No research-code reference exists for this**: its adiabatic update was written into one magnet's driver,
  with the heat capacity lagged a step. The tests here are against ODEs and energy identities.

## 0.12.0 and 0.12.1 (2D solver: nonlinear iron; the 14 T block-coil benchmark)

- **Field maps in the run report (0.12.2) are for looking, not for reading numbers off.** The grid is bounded
  by cost (105 x 105 on the benchmark's quarter, 7 s). Inside the iron the map shows the finite-element field
  per triangle, which is first order. Sheets are infinitely thin: the cells next to one show the jump of the
  field across it. The field of an applied potential (`aext`) is in the field lines but not in |B|. Numbers
  come from `harmonics`, `field_at`, `iron.B_points`, `FieldMap.evaluate`. Switch the maps off with
  `model.report_options["field_map"] = False`; a report with them is 5 to 8 MB larger.
- **No general B-H table is shipped.** A curve belongs to a steel grade; give your own with its source
  (DECISIONS D11). The examples use illustrative points, labelled as such.
- **The 14 T block-coil benchmark (HTS14) is in the package since 0.12.1** (`benchmarks.hts14`, DECISIONS D13).
  What its reference values are worth: the uniform-current field agrees with the GetDP model of the benchmark
  to 0.06 % in B1, 0.35 units in b3 and 0.1 % in stored energy; the screening-current ramp on the development
  mesh (3 lines per cable) agrees with GetDP to 0.1 % in loss and 0.8 units in b3, and that mesh is NOT
  converged: with all 15 tapes resolved GetDP's loss is 7 % higher and b3 at 2 kA 17 % larger. With every
  tape resolved in this code as well (15 lines x 20 elements, 22 800 unknowns, 4 hours, 2026-11-27): ramp
  loss 109.1 kJ/m against GetDP's 109.8, b3 after the flat top -27.93 against -27.5. Twice the elements
  across each tape (15 x 40, 45 600 unknowns, BDF2, finished 2026-11-27 after 8.3 hours of computing): ramp
  loss 109.5 kJ/m, b3 after the flat top -27.80, b5 4.02, b7 2.09, b9 -0.62, B1 -13.801 T. So the mesh across
  the tape moves b3 by 0.13 units and the loss by 0.4 %, and the two codes are 0.3 % and 0.3 units apart.
  (Some linear solves between 100 and 400 s of that run stopped unconverged with a warning, before the Newton
  start was changed; none after.) No measurement exists: the magnet is a design.
- **No iron table other than the benchmark's is shipped.**
- **`solve(...)["A"]` is the TOTAL potential in the iron; `B_points` and `B_sheets` are the REACTION field
  only.** Mixing them cost the research code a 68 % error once. `iron.B_iron(st)` gives the total field per
  iron triangle.
- **The iron's Newton has a damped second attempt; the research code's had none** and ran out of iterations on
  a ring driven to 2.7 T with a B-H curve that has hard kinks (also from a warm start). Here plain Newton is
  tried first (unchanged where it converges); if it has not converged after 12 iterations the solve starts
  again with backtracking on the residual norm. That case, and 5.5 T, then converge. Should a solve still not
  converge, the sheet solver rejects the step and retries shorter; a direct `iron.solve` returns
  `converged=False`. Counters: `iron.stats["damped"]`, `["unconverged"]`.
- **The state's `b2` and `nu` now belong to the returned potential.** The research code returned those of the
  previous Newton iterate (zero field for linear iron solved from a cold start).
- **Reciprocity holds only up to the discretisation.** Collocation boundary elements are not symmetric: the
  iron's contribution to the sheets' inductance was 0.2-0.4 % asymmetric on the coarse test yoke, and the
  energy identity `Wsrc = Q + Wtot + Dnum` closes to that, not to rounding. Refine the iron's boundary.
- **`Dnum` now contains the iron's share** (exact for linear iron), so that the identity can be checked; the
  research code's `Dnum` did not.
- **Kc(B) sees the iron's field, but the Newton Jacobian does not differentiate it** (nor the applied field).
  Convergence is unaffected in the tests (the iron's field changes slowly with the sheet currents).
- **In axisymmetry the field per iron triangle is first order and unreliable on triangles touching the axis**
  (+-35 % on a test ball while psi was right to 1e-3). Read iron fields a few elements off the axis.
- **A field point that is BOTH closer to the axis than 1e-3 of its distance to an iron edge AND closer to that
  edge than half its length is not covered by a test.** That needs iron touching the axis right next to the
  point (the pole of a ball). Everywhere else the iron's field in the air is tested to 3e-7 of its scale.
- **Where the research code's axisymmetric iron was wrong, this code differs from it:** the iron's field next
  to the axis (44 % off at 2.5e-4 edge lengths from it, wrong sign at 1e-5; its on-axis value 1e-4 off); the
  double layer at a point closer to an edge than 3/4 of its length but not on it (7e-4 off at 0.06 lengths);
  the self term on an edge that ends on the axis (1.3e-4 off, which shifted the state of a ball by 1.5e-5).
  Results with a yoke that stays a few edge lengths from the axis and from the conductor agree to 1e-8.
- **A sheet inside the iron is refused.** The research code computed such a model and returned numbers.
- **gmsh is held below 5** (extras `mesh` and `dev`): 5.0 (2026-12-18) is AGPL-3.0-or-later where 4.15 is
  GPL-2.0-or-later, and nothing here has been run with it.
- **`energy_total` is not meaningful with an applied field**, whose sources are outside the model.
- **Circuits with iron** (`run_circuit` with an `iron=` model) are covered by one consistency test only.
- **Speed with iron is the research code's algorithm**: one sparse factorisation of the coupled FEM-BEM matrix
  per iron Newton iteration, with the boundary block stored densely. Not optimised.
- Not in the research code's 2D solver either, so not ported: hysteresis, eddy currents in
  the iron.

## 0.11.0 (heat conduction in 2D)

- **Not coupled to the electromagnetic solver.** There is no time loop that steps `Model2D` and `HeatModel`
  together, so no quench. Each side has its hook (`Model2D.T`, `Block.load`).
- **The research code's axisymmetric interface footprint was wrong, and is not reproduced.** Its `axi_width`
  divided each pair's integral of r by the TOTAL overlap length instead of the pair's own, so every pair's
  footprint, and with it the conductance and the capacity of the layer, was too small by (pair length / total
  length): 16 times on a 16-pair interface. It had no test. Here the footprint is 2 pi r at the centroid of
  each overlap, on the layer's mid-surface, and is tested (annulus area to rounding; cylindrical layer to
  (t/r)^2/12). Anyone holding a result of the research code with an axisymmetric `Interface` should recompute
  it. No such result is recorded in its notes.
- **A tape as a line block is isothermal through its thickness.** Only the insulation between tapes can be
  resolved (`n_layer`).
- **When to resolve an insulation layer.** As a law (`n_layer=1`) the layer conducts as if it had no thermal
  inertia inside and puts half its heat capacity on the hot side at once. On 150 um of Kapton between copper
  sheets pulsed for 2 ms at 4.2 K the heated side was 1.7 K (11 % of its rise) low; 4 sub-layers were within
  0.25 K, 8 within 0.07 K (second order). No conduction ALONG the layer is modelled.
- **The interface is a midpoint rule along the circumference** in axisymmetry: first order in (overlap length
  / radius) entry by entry. Energy conservation is exact regardless.
- **`edge_edge` pairs everything within `gap`.** Too large a gap in a stack pairs a tape with its second
  neighbour as well; too small a gap (below the distance between the edges) gives no pairs, which `Interface`
  refuses.
- **Material laws are held or continued outside their range without an error** (as since 0.1.0). The run
  report states how many nodes of each block ended outside; `HeatModel.in_range(T)` gives the same.
- **Hastelloy's conductivity is not the research code's** (replaced in 0.4.0 by measured data: it was half the
  measured value at 20 K). A heat computation with Hastelloy does not reproduce a research-code result.
- **A step that Newton cannot converge even at `dt_min` is accepted with a warning**, counted in
  `stats["unconverged_steps"]`, its energy defect in `energy["residual"]`. `step()` returns `info["ok"]`;
  check it when you step yourself.
- **SuperLU only.** The research code used CHOLMOD when it was installed; for large 3D meshes that will
  matter, for 2D it does not (23 000 nodes: 2.2 s for 40 steps).
- **Helium is a convective boundary with h(T) you supply**; no boiling curve is shipped, and no radiation.
- **The research code's `Interface.area` was not an area** (the total overlap length times every pair's
  width). Here it is the area per pair.
- **Not ported: face-to-face and edge-to-face interfaces** (3D; with the 3D solvers), and
  `sc2d/thermal2d.py` (a finite-volume code with the heat capacity lagged one step, which does not conserve
  energy; this solver replaces it).

## 0.10.0 (2D solver: circuits with free currents)

- **The turn-level ladder has ONE contact per turn, so one family of time constants.** A measured
  no-insulation discharge with a fast and a slow part cannot be fitted by it: in the research code's comparison
  with a metal-insulated racetrack, one contact resistivity fitted the first 0.2 s within about 10 % and then
  decayed too fast, another fitted the tail and overshot the start by 50 %. Quote such a model for the early
  discharge only.
- **A per-unit-length Cartesian model cannot carry a finite contact resistance.** Each tape's current is a
  constant of that problem; only "insulated" (one group per turn) and "zero resistance" (one group for all)
  exist. Lump the turn length (`ell` in the groups) or use the axisymmetric metric. With lumped lengths that
  differ from turn to turn the inductance matrix `inductance_uniform` is not symmetric and the energy identity
  `Wsrc = Q + W + Dnum` holds only approximately; it is exact for a uniform `ell` and in axisymmetry.
- **`M`, `energy` and `inductance_uniform` do not know about `net.mult`.** The records of `run_circuit` are
  multiplied by it; anything you compute from the model yourself is for the modelled circuits.
- **`run_circuit` does not locate a switching instant inside a step.** Events happen at times you give. A
  diode that starts to conduct in the middle of a step is resolved by Newton at the end of that step, to first
  order in the step.
- **With `jc_newton = False` the critical current lags the field by one step in `run_circuit`** (there is no
  fixed-point loop as in `run`). The default, Kc(B) in the Jacobian, has no lag.
- **Circuit systems are solved to 1e-10, not 1e-6** (`krylov["eta_circuit"]`), which costs 8-12 GMRES
  iterations per Newton system instead of 2-3. At 1e-6 the circuit rows stay open by more than Newton's
  tolerance when contact resistances are micro-ohms, and Newton stalls. Not optimised further.
- **LAPACK's ill-conditioning warning is now counted, not printed** (`stats["ill_conditioned"]`, in the run
  report's counters). It occurs when a system at a Newton iterate far above Kc goes to the direct solve; the
  step is protected by Newton's convergence test. On the example discharge: 0 rejected steps, 248 of 1211
  systems solved directly.
- **Not ported from the research code's plans because it never existed there either:** node-based networks
  with capacitors, switches and varistors; quench (needs the thermal model coupled in).
- **The research code's `TurnLadder` defaulted to `mult=2`; here the default is 1.** Pass it.

## 0.9.0 (2D solver: axisymmetric metric)

- **Axisymmetric results are totals, not per unit length.** With `metric="axi"` a group voltage is the turn
  voltage in V, `M` is in H, and `Q`, `Qtr`, `W`, `Wsrc`, `inductance_uniform` are for the whole magnet in J and
  H. The Cartesian metric is unchanged (V/m, H/m, J/m). Mixing the two up is a factor of a circumference.
- **Still not ported: iron, compression.** (Circuits with free currents, and with them finite turn-to-turn
  contact resistance, discharges and decays: 0.10.0.) A quench cannot be computed yet. Models with more than a
  few thousand unknowns need compression.
- **The field of `aext` does not enter Kc** (as in 0.7.0), and here it matters more: a coil inside the field of
  another coil that is given as a potential sees only its OWN field in Kc(B). A uniform axial background field
  (`Bext`) does enter. Until this is closed, put the other coil into the model as sheets, or use a law whose Kc
  is evaluated at the known background field.
- **`field_at(..., t=...)` does not add the field of `aext` on the axis** (it is formed as (1/r) d(r A)/dr);
  evaluate a small radius away. The field of the sheet currents and of `Bext` is exact on the axis.
- **A group voltage is only as accurate as the linear solve when Newton has nothing to iterate on.** With one
  element per sheet and prescribed currents the state is fixed by the constraint, and the voltage comes from a
  single GMRES solve: 1e-6 of the largest voltage (measured 4e-8 to 9e-8), not 1e-12. Same in the Cartesian
  metric since 0.8.0. `linear = "direct"` gives rounding accuracy.
- **Finely meshed, strongly self-field-limited coils make the linear solver fall back often.** On the test
  double pancake (20 turns at 60 % of the in-field critical current) 0, 4 and 26 % of the Newton systems were
  solved directly with 50, 100 and 200 elements per turn (1000, 2000, 4000 unknowns; elements refined to 6 um
  at the tape edges at the finest), and the Newton iterations per step grew from 6.2 to 8.4 to 11.7. The
  results are unaffected (losses agree with the old code to 1e-14 at every size) but the run at 4000
  unknowns took 350 s where 2000 took 27 s, and the gain over the research code shrank from 5x to 2x. Watch `stats["direct_solves"]`, and do not refine beyond need:
  going from 50 to 100 elements per turn changed the loss by 8e-4, from 100 to 200 by 4e-4.
- **The far-field entries of the ring matrices are not those of the research code**, where they differ by
  more than rounding it is the research code that was off: its mutual inductance lost 16 eps / k^4 of relative
  accuracy for rings far apart compared with their radius (2e-12 at ten radii, 2e-8 at a hundred), its radial
  field twice that. Model results agree with the research code to 1e-13 (the error was never large against the
  near terms). `Axisymmetric(graded=False)` restores its uniform Gauss order, not its rounding.
- **Relative accuracy of the ring kernels: 1e-13 on the elliptic branch (k^2 >= 0.2), 1e-15 on the series.**
  B_z changes sign on a cone around every ring; relative accuracy means nothing there.
- **The graded Gauss order was measured for element lengths of 1e-5 to 1e-2 m and radii from half an element
  length upward** (largest error 5e-14 against order 24). An element closer to the axis than twice its length
  is integrated at the full order. A sheet may end on the axis but may not lie on it; a sheet ending on the
  axis is not covered by a test.
- **The iron's double-layer kernel (`dl_linear_axi`) is not in this release** (it is in 0.12.0, corrected), and the research code's version
  has a defect next to the axis: its field is wrong by 44 % at 2.5e-4 edge lengths from the axis, 1e-4 at
  2.5e-3, right from 2.5e-2 (for an edge about one length from the axis and a point as far from the edge); the
  on-axis value is off by 1e-3, not 1e-6. Anyone using the research code's axisymmetric iron should not read
  the iron's field contribution that close to the axis. Details and the fix: `docs/dev/MIGRATION_MAP.md`.
- **Harmonics and `moment` raise in axisymmetry**; use `bz_axis`, `field_at`, `psi_at`, `moment_z`.

## 0.8.0 (2D solver: Newton-Krylov linear solves)

- **Results changed at the level of the solver tolerance, not beyond.** The Newton systems are now solved by
  GMRES to 1e-6 of their residual instead of by a dense solve. Losses of the PSI stack cases agree with 0.7.0
  to 1e-13 or better and the step sequences are identical, but states are no longer equal bit for bit.
- **Group currents are kept to the solver residual, not exactly.** An iterative update satisfies the current
  constraint to 1e-6 of the residual and the next Newton iteration corrects it. A current that should be zero
  comes out as ~1e-23 A instead of 0; a prescribed 100 A is right to better than 1e-9.
- **`Model2D.krylov["eta"]` must not be loosened.** With 1e-4 or 1e-3 the strained PSI case (E3) rejects
  steps and its loss moves by 4e-5. 1e-6 is the tested value. `budget` (5 to 200 tested) only changes run time.
- **`Model2D.linear = "direct"` is the cross-check, not the fast path**: one dense double-precision solve per
  Newton iteration, 3-5x slower. Use it when a result is in doubt; the two must agree to the Newton tolerance.
- **`Model2D.direct_max` is gone**, and `stats` has new counters: `preconditioners` (single-precision inverses
  built), `direct_solves`, `poor_preconditioners` (inverses rejected because the matrix was too
  ill-conditioned for single precision). `factorisations` is the sum of the O(N^3) operations.
- **Speed above N ~ 1000 is bound by memory traffic** (3.5 N^2 doubles per GMRES iteration); the gain is 3.5-4x
  at N = 2000-4000 against 5.6x at N = 500-1000. Models with iron (HTS14) are not measured: iron is not ported.
- **The first linear solve compiles the assembly kernel** (numba, cached on disk afterwards): 0.4 s, once.
- Fixed from 0.7.0: no speed-up; LAPACK ill-conditioning warnings on case E3 (the new scaling of the Newton
  matrix removes them on both solver paths; a reference test now fails if one appears).

## 0.7.0 (first solver: 2D Cartesian)

- **Only the Cartesian, dense, current-driven core of the 2D solver is ported.** (Axisymmetry: 0.9.0.) Not yet: axisymmetry, iron,
  circuits with free currents (voltage sources, resistors, diodes), H-matrix compression. `Model2D` has no
  such arguments yet.
- **No speed-up yet.** The port is the old algorithm line for line: same results to the last bit, same run
  time. Every Newton iteration assembles and factorises the dense matrix (2400-6800 factorisations per PSI
  stack run). *Fixed in 0.8.0: 3.2-5.7x faster.*
- **Fully penetrated tapes give ill-conditioned Newton matrices.** PSI case E3 (500 A per tape) raises
  LAPACK's ill-conditioning warning (rcond 1e-16 to 1e-18) on some steps and needs 8.5 Newton iterations per
  step against 3 for E1. The result reproduces the old code, and is within 3 % of GetDP, but the warning is
  real. It shows in the run report. *Since 0.8.0 the warning is gone (better scaling). The 8.5 iterations per
  step are not: intermediate iterates still reach condition numbers of 1e9-1e13, and 2-6 % of the systems are
  solved directly for that reason.*
- **Mesh dependence of case E3 is not settled.** The research code's notes quote 1.186 / 1.203 J/m at
  ne = 200; this code and the old one give 1.145 / 1.164 J/m at ne = 100, a 3.5 % change, where case E1
  changes by 0.6 %. Not investigated.
- **The field of `aext` does not enter Kc.** A model driven through an applied potential with a field-dependent
  critical current sees only its self field (and a uniform `Bext`) in Kc.
- **`harmonics` refuses a model with an applied field**, and a mirror symmetry forces some harmonics to zero.
  The research code's notes state the forced zeros of `quarter_odd` "about the magnet axis" as b2, b4, b6, a3,
  a5. Tested here, that set belongs to `half_odd_x`; with `quarter_odd` and the aperture at the centre only
  a2, a4, a6 survive. Whoever compares harmonics of a magnet model should check which symmetry and
  aperture position those models use.

## 0.6.0

- **An editable install reports the version it had when it was installed.** `pip install -e .` is not rerun when
  `pyproject.toml` changes, so `rebco_ai.__version__` can be stale (it said 0.2.0 at 0.5.2). The run report
  reads the source tree's version and says when the two differ; the git commit is the real identity of a run.
- **The run report has no solver-specific content yet** (current distributions, harmonics): there is no solver.
  A report of a 2D cross-section shows it at true aspect ratio, so a thin stack needs zooming.
- **A file larger than 20 MB cannot be embedded** in a report; it is recorded by name, checksum and location.

## 0.5.0

- **`extended=True` is a constrained estimate below 15/20 K and above 8 T, not data of that tape.** The ratios
  come from one full-width tape (FFJ/SuperOx #3155) at five angles, read off a published figure (1-2 %).
  Tested by hiding and rebuilding RRI data: temperature, over 20 K, 5-7 % rms, bias within 6 %, worst point
  18 %; field, 4 to 8 T, 6-11 % rms, bias down to -9 %, worst 24 %. The real steps are 11-16 K and 8 to 19 T.
- **In field the borrowing is no better on average than the fit's own continuation** (it only removes the
  worst outliers). Its value is at 4.2 K, where it halves the error and removes a +10 % bias.
- **At 4.2 K nothing is borrowed below 2 T (15 and 80 degrees), 4 T (90 degrees) or 6-7 T (0 and 7.5 degrees)**:
  the other tape has no data there. Those fields use the dataset's own trend in T, shifted to meet the
  borrowed values. That is the screening-current region; the hidden-data test gives 5-7 % rms there too, but
  over a different temperature interval.
- **Artefact: at 4.2 K in the tape plane the extended fits are not monotonic in field below 6 T**: Ic rises by
  5 % (SuperOx) and 12 % (FFJ) between 1 and 4 T. The zero-field value depends on the angle by +-2 %.
- **The ratio tape is far from the RRI FFJ tape** in level and anisotropy (0.32-0.67 of its lift factor) and
  closer to the SuperOx tape (0.60-1.00). Prefer `superox(T, extended=True)`.
- **n below the dataset's lowest temperature**: the n model's temperature terms are held at that temperature.
- **Above 40 K the extended fits still stop at 8 T**, and they still stop at 4.2 K at the lower end.

## 0.4.0

- **`KcFleiter()` and `KcFleiter.hts14()` are a fit to 20 K data only**, not the original Fleiter-Ballarino fit.
  Up to 0.3.3 the package described them as the note's law with its 4.2-77 K range. Against the dataset they
  were fitted to they are within 8 % at 20 K, 56 % off at 40 K and a factor 3 at 77.5 K. They now warn at any
  other temperature. The note's own parameters are `KcFleiter.fujikura_2014`. Old-code results that used
  `KcFleiter` away from 20 K (its default there was the same set) are affected.
- **The published Fleiter law has no low-field repair.** `fujikura_2014` and fits made with `Beps=0` refuse
  B < 0.5 T. A screening-current model always has such fields, so it needs `Beps > 0` and `cap=True`, which are
  the benchmark's additions, or a different law.
- **The RRI fits now refuse below their lowest temperature (15 K SuperOx, 20 K FFJ) and above 8 T.** Up to
  0.3.3 they extrapolated silently, and 4.2 K values were always too high: measured by hiding nodes, +4 % over
  10 K and +7 to +8 % over 15 K on average, +12 to +14 % in the ab plane. `extrapolate=True` restores the old
  behaviour and is recorded in `info()`. Since 0.5.0 `extended=True` is the supported way to 4.2 K and 19 T.
- **Thermal laws are held or continued outside 4-300 K (Hastelloy k: 4-200 K), without an error.** Use
  `law.in_range(T)` on the solution. A quench that exceeds 300 K runs on held values.
- **Densities of G-10 (1850), 316 steel (7990) and Kapton (1420 kg/m^3) are handbook values without a cited
  source** in this package; G-10 varies by a few percent between products.
- **The copper resistivity fit is cited only as 'as used in CUDI/STEAM'**; its primary publication has not
  been traced.
- **A Fleiter fit over all temperatures of a dataset is poor** (17-18 % rms on both RRI datasets, 37-43 % at
  77.5 K with Tc0 = 93 K left at the note's value). Check `rms_by_T` and `at_bound` of the fit.

## 0.3.2

- **There is no SST tape law.** Versions 0.3.0 and 0.3.1 shipped `materials/sst.py`; it was withdrawn in 0.3.2
  because it does not rest on a coherent dataset (DECISIONS D11 has the reasons). Do not use those two
  versions for SST conductors. For a generic REBCO tape use the RRI fits (`senatore.superox`, `senatore.ffj`),
  scaled with `s_T`; they are not a description of an SST tape.

## 0.1.0 (materials only; no solver yet)

- **Between 85 K and Tc the SuperOx Ic is an extrapolation.** Ic = Ic(85 K) ((88.2 - T)/3.2)^1.64, zero from
  88.2 K. It passes through the dataset's self-field points at 85 and 87.5 K; in field the same factor is an
  assumption (at 85 K Ic is already below 1 A/cm at 1 T). n is held at its 85 K value, and is 1 from Tc up.
  `t_high="hold"` reproduces the old code, where Ic stayed at its 85 K value and never reached zero.
- **Kc is exactly zero from Tc up.** `PowerLaw.E` divides by Kc: a solver must switch such elements to an
  ohmic or copper-parallel law (`PowerLawCu`) before they reach Tc.
- **Between the fit's temperature nodes ln Ic is interpolated linearly**, which is low where Ic(T) falls
  steeply: at 82.5 K and self field the fit gives 202 A/cm against 234 measured (-14 %).
- **Up to 0.18.0 the 2D sheet laws took an unsigned field angle, but a single tape is not mirror symmetric.**
  Its ab peak is tilted, so the two mirror orientations differ: 12 % at 15 K, 1 T, 45° for the SuperOx tape.
  With `f2f=False` one orientation was used for every sheet (the dataset's 180° − θ); `f2f=True` gives the
  mean, right for a sheet that stands for a face-to-face pair in a common field. Inherited from the research
  code, whose 2D solver had the same and whose 3D cable solvers used the signed angle. Since 0.19.0:
  `KcFromFit(fit, signed=True)` with `Sheet(face=+1 or -1)`.
- **Both RRI fits are extrapolations at 4.2 K**: 11 K below the SuperOx data, 16 K below the FFJ data.
- **The FFJ tape is the database's 'best ever' sample** (Ic/w 9190 A/cm at 20 K self field). Scale it.
- **The same fit is weaker at 75-85 K**: rms residual 8-10 % in ln Ic, against 1.4-4 % at 15-70 K.
- **Below 15 K and above 8 T the fit extrapolates** (log-rate in T; power law in B with a minimum slope).
  4.2 K values are an extrapolation over 11 K. Calibrate with `calibrate_sT` against a measured point.
- **The fitted n** comes from one sample and is clipped to [3, 60] in `PowerLawFitN`; check `n_clipped`.
  Use tape n for field drift, never cable n.
- **`KcFleiter` needs its low-field repair** (`Beps = 0.6`, `cap=True`, the defaults). Without it the c-axis
  term diverges below ~1 T.
- **Hastelloy k was an unsourced ramp** (0.1 T W/mK below 30 K), half the measured value at 20 K and 30-45 % low
  up to 200 K. Fixed in 0.3.3: measured values of Lu et al. (2008), 4-200 K, ±20 %. Above 200 K the 200 K value
  is held, because there is no measurement.
- **Copper k is clamped to RRR 50-500 and 4-300 K.** A stabiliser with RRR 30 gets the RRR 50 curve.
- **Densities of G-10, 316 and Kapton are assumed**, not from NIST.
- **Strand models with fewer points than strands were unstable in fast transients; repaired 2026-12-19, with one limit
  left** (`RoxieCoil.dynamics(strands=(n1, n2))`). Found 2026-12-18: with an interfilament time constant of 2 ms on the
  invented test coil, 2 x 6 and 1 x 4 points per cable blew up in a second-order discharge (Newton fails after 25 to 40
  steps), and the LHC dipole's quench with 1 x 5 points failed at its first step. The points' moments stood for many
  strands but acted on each other as point dipoles, closer than the size of what they stand for. Now such a point is a
  uniformly magnetised cell of the cable (`StrandOperators(cells=...)`): cell to cell in closed form for near pairs,
  the cell's demagnetising factors on itself. 2 x 6, 1 x 6, 1 x 4 points then give every strand's interfilament loss
  within 0.5, 0.6 and 1.3 %, 1 x 2 points within 5 %, 1 point per cable within 21 %.
  **What is left:** the points' line currents (transport and interstrand) are still lines at the cells' centres with the
  cell's geometric mean distance for their own potential. With interstrand currents, cells more than three times as
  wide as the cable is thick are therefore still refused (1 x 2 points on the test coil blow up in the fast discharge);
  without interstrand currents any number of points runs. `cells=False` gives the old point kernels.
- **Copper windings beside a coil (`RoxieCoil.with_winding`, `roxie.copper_wire`) are one point per wire**: no skin
  effect inside the wire beyond one eddy-current moment with a single time constant (the mean of the two directions
  of a rectangle), the wire's line current at its centre with the self-inductance of a round wire of the same area.
  A field solve with many touching wires needs many GMRES iterations (144 per Newton iteration on the LHC dipole with
  392 wires): the local preconditioner knows cables, and these points are in none.
- **Inputs with mirror symmetry cannot split a winding between its poles** in a network of several windings
  (`circuits.Network`): the mirrored half is the same model points. Read the whole coil for CLIQ between poles.


## 0.0.1
- Scaffold only. No solver is available yet.

## A magnet at constant current on its crowbar: two faults of the field step (corrected 2026-12-20)

Both stopped the first step of any network model with a yoke whose magnet sits at current before something happens.

- **The circuit rows could not converge.** Their residual was measured against the largest of the winding's
  inductive voltage, its resistive voltage and the network's terms. At a current that hardly changes the inductive
  voltage is the small difference of the flux now and the history over the step, so the measure was nearly zero and
  the row's round-off (1e-10 V) never passed it: "Newton did not converge", the step halved, again, down to
  microseconds. Seen with CLIQ before it fires and with a crowbar; `rtol=1e-6` hid it. The residual is now measured
  against the flux term itself. Results that converged before are unchanged (the measure only became larger).
- **Diodes started blocking.** `Network.start` set every diode off, so the first solve had to drive the magnet's
  current through 1e9 ohm before the diode could be switched on. Without iron that solve is linear and passed
  unnoticed; with a saturating yoke it did not converge. Diodes now start as a DC estimate with the windings'
  starting currents leaves them.

Any earlier run with a diode crowbar and a yoke that did complete is not affected: it had found the same state after
its first step.

## Quench along the magnet: the time step collapsed while heater sections ignite at 1.9 K (corrected 2026-12-23)

`QuenchFronts` with patterned heaters on an LHC-size dipole at 1.9 K took steps of a microsecond for the few
milliseconds in which the covered cables turn normal: Newton's matrix did not belong to the residual on nodes that
had undershot below the temperature floor (`docs/dev/QUENCH_REDUCED_MODEL.md` 6d). Corrected; since 2026-12-24 no node
undershoots in this model.

## Quench fronts: the speed factor is the conductor's, and not a constant (2026-12-24)

`QuenchFronts(speed_factor=)` multiplies an adiabatic formula. On two conductors small runs of `QuenchAlong` gave 0.42
to 0.77, rising with the current and with the temperature ahead of the front; a constant is up to 50 % off at half the
nominal current. Give a function (`docs/dev/QUENCH_REDUCED_MODEL.md` 6e has the form that fitted, with its error) and
calibrate its coefficients on your own conductor. The default of 1 is the bare formula and is too fast.

## Quench: `E_heaters` of the model along the magnet is per metre of magnet (found 2026-12-20, not changed)

`QuenchAlong` books the heaters' energy divided by the field model's `length`, while `H` is in joules. With
`length=1` (every test) the two agree; with another length compare `E_heaters * length` with `H`.

## Quench: 3 elements through the insulation ignite too early (the default is 6 since 2026-12-20)

**Changed 2026-12-20, by the owner's decision: the default is `n_layer=6`.** Six elements are within 2 to 3 % of
twelve in the delay (heater 9.75 against 10.0 ms, turn to turn 10.25 against 10.5 ms, timed on a 0.25 ms grid) for
1.2 to 1.4 times the wall time of three; twelve cost 1.6 to 1.9 times. Results made with the old default, which is
everything before this date that did not pass `n_layer`, carry the early ignition described below.


`StrandQuench(n_layer=3)` (and `QuenchAlong`, which uses its heat model) is not converged through the polyimide:
on the invented coil at 9 kA the delay of a quench heater behind 0.2 mm is 8.40 ms with 3 elements, 9.80 with 6
and 10.25 with 12; from a normal cable to its neighbour through 0.22 mm 8.90, 9.55 and 9.70 ms. The default is
18 % and 8 % early. Found 2026-12-19 while calibrating the reduced model
(`docs/dev/QUENCH_REDUCED_MODEL.md` 3c). Pass `n_layer=12` where a delay through
insulation is the result and 3 % matter; the cost in the cross-section model is about a factor of two. The reduced model along the
magnet has its own discretisation of the insulation, `QuenchFronts(lumps=3)`, which is within 1 % turn to turn
and 7 % under a heater on the same coil (`docs/dev/QUENCH_REDUCED_MODEL.md` 6c); its default, `lumps=None`, is
this heat model with its `n_layer` elements.
