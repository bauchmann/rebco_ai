# Quench fronts without short time steps: three models

2026-12-19. Written before anything is built (D46), for the owner's agreement. Owner's direction of the same
day: implement the moving frame (model 1); offer the tabulated front (model 2) as an alternative the user can
choose; the analytical formula (model 3) may be had as well. Generic for insulated windings: tape, wire, cable.

## 0. The problem

A quench front in a long conductor is a travelling wave: a profile that slides along at a velocity v. At a fixed
z the temperature rises by tens of kelvin while the front passes, which takes its width over its speed: 3 mm at
30 m/s is 0.1 ms. A time step that is accurate at fixed z is a fraction of that. `thermal.lines` takes 40 us
steps for as long as a front runs anywhere (LHC dipole, 2026-12-19: 12 line steps per half millisecond, for the
whole discharge). No solver and no hardware changes that count.

## 1. Model 1: the time derivative along the moving profile (full equations)

### 1.1 The step

Per line, d(z) is the distance by which the profile at z has moved during the step (zero where nothing travels).
The old solution is compared with the new one not at the same z but where it came from:

    X(z) = z - d(z),      J(z) = 1 - d'(z)  > 0,      w(z) = d(z) / dt.

The step's equation, implicit Euler, tested with psi (the terms of `thermal.lines` unchanged otherwise):

    int [ H(T_new(z)) - J(z) H(T_old(X(z))) ] psi dz / dt  +  int w H(T_new) dpsi/dz dz
        + int kappa dT_new/dz dpsi/dz dz  +  couplings  -  int q psi dz  =  0.

- **It is the same equation.** With w the derivative along the moving point is D_t H = dH/dt + w dH/dz; the
  second integral is that advective term, integrated by parts (w = 0 at the ends).
- **Heat is conserved exactly**, as now. With psi = 1 the advective term vanishes and the first is
  int H(T_new) dz - int H(T_old(x)) dx, by the change of variable x = X(z): that is what J is for.
- **A profile that only slides costs no time error.** If T_old(X(z)) = T_new(z), the first term is zero and what
  remains is the equation of the steady travelling wave. The step is then limited by what really changes: the
  current, the neighbours, the profile's own slow growth. That is milliseconds where the fixed frame needs tens
  of microseconds.
- **BDF2**: the solution two steps back is pulled back through both steps' maps, with the product of their J.
- **d = 0 is today's scheme**, term by term.

### 1.2 Where d comes from: no formula, no front detection

The velocity with which the level sets of the solution moved over the last step:

    w(z) = - (dT/dt) (dT/dz) / ((dT/dz)^2 + eps^2),

evaluated on the last two solutions, smoothed over a few elements, and limited so that |d'| <= 1/2 (X stays
one-to-one). It is zero where the profile is flat or does not move, it has the right sign for fronts running
either way, and it goes to zero between two fronts that meet. eps is the tolerance over the element length.
Nothing in it knows what a quench is; it is the same for any structure that travels. An analytical velocity
(model 3) is used only for the very first step of a front, where there is no history, and may be left out.

d need not be exact. What it misses stays in the first term as a genuine change in time, which the implicit
step integrates and the error control sees; a poor d costs step size, not correctness.

### 1.3 What else changes in `thermal.lines`

- The old solutions are evaluated at X(z) with the weight J. For exact integrals (and with them exact
  conservation) the pieces are cut where X maps onto the old meshes' breakpoints; d is piecewise linear on a
  few knots per line, so X is inverted in closed form.
- One more term in residual and Jacobian (the advective one).
- The time step's error estimate takes its divided differences along the map (T_new(z), T_old(X(z)), ...).
- **The mesh must be fine where the profile will be, not where it was.** The refinement pattern is carried
  with d before the step's first solve: where the old mesh was fine at x, the new one starts at least as fine
  at x + d. The reference solution then corrects it as now.
- Coupled lines each have their own d. The couplings are between lines at the same z at the new time and are
  untouched.
- The error estimate in space, the h-p choice and the block solver are unchanged.

### 1.4 Tests that land with it

- The bistable front (exact speed and profile): the same front position and error as now with a tenth of the
  steps or fewer; heat conserved to the present accuracy; two fronts running into each other merge as in the
  fixed frame.
- A front whose speed changes during the run (a source that ramps): the step shrinks and recovers, the result
  agrees with the fixed frame at tight tolerance.
- d forced to zero: the present results to rounding.
- The quench benchmarks of `test_em2d_strand_quench_z.py` against their fixed-frame values.

### 1.5 What could go wrong, said now

- Conservation rests on integrating the pulled-back old solution exactly; a sloppy cut of the pieces would
  lose it silently. It gets its own test.
- With a time step of milliseconds the front crosses many elements per step. The carried mesh must be good
  enough that the first solve converges; if not, the step is halved as now.
- The fields (current, coupling loss) are still exchanged once per outer step. Longer heat steps do not make
  that exchange less frequent than the physics needs.

## 2. Model 2: tracked fronts with a tabulated travelling wave (reduced)

**Superseded the same day by `QUENCH_REDUCED_MODEL.md`**: a coarse heat balance whose few effective parameters
are calibrated on small runs, in place of a table of speeds and delays. What follows is the first form.

A separate, much cheaper model for the user to choose where it serves: studies over many cases, first sizing.

- **Per cable**: a bulk temperature per segment along z (one segment, or one per heated and unheated section of
  a patterned strip), and a list of normal zones [z_a, z_b] with their ages.
- **The table**: for the conductor's laws, the travelling wave is solved once in one dimension with
  `thermal.lines` itself for a grid of (current, field, temperature ahead): its speed v and the temperature
  behind it as a function of time since the front passed. The same laws, no formula.
- **The step**: every front moves by v dt; the temperature behind follows the tabulated history (or the
  adiabatic hot-spot integral with the present current, which is the classical form); the winding's resistance
  is the sum over the normal zones.
- **Heat between cables**: from the bulk temperatures and the normal zones' temperatures through the
  cross-section's conductances, per segment. A neighbour's segment that reaches current sharing over part of
  its length gets a new normal zone there.

**Quench-back in this model.** The coupling losses come from the 2D field model per metre of cable and heat
the BULK temperature of every segment that is still superconducting, as they do in the cross-section model.
Two things follow. The front speed rises as the temperature ahead rises (the table has it as an argument; in
the formula the margin T_s - T_0 shrinks). And when a segment's bulk temperature reaches current sharing, the
whole segment turns normal at once and its fronts end. Quench-back is thus the bulk temperature crossing the
threshold, not a front; it needs no propagation. Heaters act the same way on the segments they cover.

**What it cannot do**: a front that is slowed or sped up by its neighbours other than through the bulk
temperature; the shape of the front; anything shorter than a segment. Its error is measured against model 1.

## 3. Model 3: the analytical velocity

The adiabatic formula v = (J / (gamma C)) sqrt(rho k / (T_s - T_0)) and its relatives, with the laws at the
front's temperature. Offered as (a) the first guess of d in model 1, (b) a check printed beside the computed
speed, (c) the speed of model 2 where no table has been made. Not for numbers: on 2026-12-19 the full model
gave 34 m/s on the LHC dipole's coil alone where the paper measures 15 to 20 m/s, and the formulas are
typically within a factor of two. Quench-back works exactly as in model 2: through the bulk temperature, which
also sits in the formula as T_0.

## 3b. Model 1 as built (2026-12-19) and what it does on a quench

`Lines(moving=True)`; on in `QuenchAlong`. As section 1, with two differences. The old solutions are integrated
in their own coordinate x with the test functions at Y(x), where x now is: no Jacobian is needed, and the step
tested with the constant holds the old heat for any shift. And the velocity is not the pointwise ratio of 1.2:
numerator and denominator are smoothed along the line first (a least-squares velocity over a few elements),
because the ratio of two small numbers in a profile's tails gave wild shifts and, at a tolerance of 1e-4,
collapsed mesh and step.

**Bistable front, t = 0 to 60, tolerance 1e-4**: 32 steps against 111; longest step 6.0 against 0.9; profile to
4.7e-5 against 3.3e-3; front's place to 3e-4 against 0.019. The shift found is the exact speed times the step.

**A quench in a 3 m cable of the invented coil, 30 ms** (normal length in m at 10 / 20 / 30 ms):

| frame | tolerance | | | | line steps | wall |
|---|---|---|---|---|---|---|
| fixed | 0.05 K, 2 % | 0.522 | 2.332 | 5.442 | 328 | 102 s |
| fixed | a quarter of that | 0.492 | 2.195 | 5.124 | 591 | 293 s |
| moving | 0.05 K, 2 % | 0.485 | 2.168 | 5.059 | 219 | 95 s |
| moving | a quarter of that | 0.484 | 2.170 | 5.065 | 351 | 802 s |

The moving frame at the default tolerance has its own tight-tolerance result to three digits. The fixed frame
at the default tolerance is 7 % high and at a quarter of it still 1 % high: its time error is the front's.
At equal accuracy the moving frame takes a third of the steps or fewer. (The 802 s of the tight moving run was
a mesh that could not coarsen behind the front: the fine mesh was carried forward from the mesh the last step
USED, not from the one it left. Changed since.)

**What limits the step now** (logged: where the time error is largest). Not the front. The neighbouring cables
at the place the quench started, at 7 to 9 K, as they reach current sharing and run away (a kelvin per 100 us),
and the insulation lines beside them. An ignition is a transient in time, not a motion; no frame removes it,
and ignitions follow one another as the quench spreads from turn to turn. Typical step 170 us against 94 us.
A predicted front velocity would let a new front lock on sooner; it does nothing for the ignition.

**Next for the step size**: the ignition. The tolerance (0.05 K, 2 %) is applied to a cable going from 7 K to
20 K in a fraction of a millisecond, where the moment matters less than the heat. Not tried.

## 3c. The step through an ignition: controlled by the heat (2026-12-19, owner: "worth trying")

`Lines(T_heat=)`; in `QuenchAlong` T_heat = T0 + 20 K. The time step's error is measured on the ENTHALPY, against
rtol times the heat taken up so far plus the heat it takes to reach T_heat; the temperature's error is only kept
within ten of its tolerances. The owner's doubt, that something with larger temperature errors cannot be as
accurate, was put to the 3 m quench (normal length at 30 ms, hot spot, resistance, heat, line steps):

| step control | | | | | steps |
|---|---|---|---|---|---|
| temperature | 5.059 m | 35.21 K | 0.1444 mohm | 115.4 J | 219 |
| enthalpy, to 24 K | 5.076 m | 35.22 K | 0.1449 mohm | 116.2 J | 109 |
| enthalpy, to 54 K | 5.074 m | 35.22 K | 0.1449 mohm | 116.1 J | 112 |
| enthalpy, to 24 K, cap 30 | 5.072 m | 35.23 K | 0.1447 mohm | 115.6 J | 107 |

Half the steps, everything within 0.7 %, the tight-tolerance reference (5.065 m) between the two, and hardly
any dependence on the scale. A cable that runs away from 7 K has almost no heat capacity: a kelvin of error
there is an error of the heat that is lost in what follows, and the heat fixes the temperature once the
capacity has grown. A first test on one line under a constant power did not show it (BDF2 on the enthalpy is
exact there); the test is on a quench.

**A frame across the turns** (owner: the propagation is two-dimensional and anisotropic). Each line has its own
shift, so the ignition that travels along a neighbouring turn behind the main front is followed. The first
ignition of each new turn is not: across turns the conductor is discrete, the smallest displacement is a whole
turn, and the step is far shorter than the turn-to-turn time. What the transverse direction offers is a
prediction (turn n + 1 does what turn n did, one delay later), for the solver's start and for the step control.
Not built.

## 4. Against the rule "no parallel algorithm"

Model 1 extends `thermal.lines` (a map and one term; d = 0 is the present code). Model 2 is a new, reduced
model: it uses `thermal.lines` to make its table, the cross-section's heat model for the exchange between
cables, and `StrandQuench`'s circuit, laws, heaters and detection; what is new is the bookkeeping of zones. It
is for the situation "many cases, fronts not of interest in themselves", model 1 for "the answer".

## 5. For the owner to agree or change

1. The step of 1.1 and the velocity of 1.2 (level-set velocity from the solution itself, analytical value only
   as a first guess).
2. Model 2 with a computed table rather than a formula as its default, and segments as its resolution along z.
3. The order: model 1 first, with its tests; then model 2 measured against it.
