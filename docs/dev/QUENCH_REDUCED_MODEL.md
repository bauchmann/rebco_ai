# A reduced quench model calibrated on small runs

2026-12-19. Written before anything is built (D46), for the owner's agreement. It replaces section 2 of
`QUENCH_MOVING_FRAME.md` ("model 2") and absorbs its section 3 ("model 3"). The owner's question of the same
day: can a consistent model be pieced together from tens or hundreds of small numerical experiments (a block
under a heater at several excitation levels, a front and its turn-to-turn delay), in a machine-learning sense?

## 1. What it is for, and what it is not

The full model (`QuenchAlong`: every node of the cross-section a line along z, h-p adaptive, moving frame) is
"the answer" and costs minutes per millisecond of quench on a dipole. The reduced model is for what the full
one cannot be used for: the whole discharge of a long magnet, heater patterns with thousands of fronts, scans
over current, heater configuration and failure cases, first sizing. It is not a replacement: it is calibrated
on the full model and reports how far it is from it.

## 2. The model: a coarse heat balance, with fronts tracked

Not a network of learned delays. A cable that is warmed by two neighbours, a heater and the coupling losses at
once is not the sum of four delays; heat adds, delays do not. So the reduced model stays a heat balance, coarse,
and what is learned are the few effective parameters that make the coarse balance reproduce the fine one.

- **Unknowns**: one temperature per cable and per segment along z (a lump). Segments are a few centimetres to
  decimetres, and follow a heater's pattern where there is one. Heater strips are lumps of their own.
- **Between lumps**: conductances. Across the cross-section between neighbouring cables (turn to turn, layer to
  layer, block to block, heater to coil) and along a cable between its segments.
- **In a lump**: the enthalpy of cable and its share of insulation; the coupling losses of the 2D field model
  (as now, per metre of cable: this is how quench-back enters, and it needs nothing special); the Joule heat of
  its normal fraction.
- **Fronts**: a lump is superconducting, normal, or holds a front at a position inside it. A front moves along
  the cable with the speed v(current, field, temperature ahead) and passes into the next segment. A lump
  without a front turns normal as a whole when its temperature reaches current sharing: that is the ignition
  through the insulation, under a heater, and the quench-back.
- **Hot spot**: the place that turned normal first, by the adiabatic integral of its own Joule heat from that
  moment (the MIITs since its ignition), not the lump's mean.
- **Fields and circuit**: unchanged. The 2D strand model, with symmetry and yoke, gets one resistance per
  winding and gives current, field and losses, exactly as for the other two heat models.

This is in essence what ROXIE and the classical quench codes do; the difference is where the parameters come
from and that their error is measured.

## 3. What is learned, from which runs

Each quantity is written as a physical baseline times a correction factor of order one, and only the factor is
learned. The baseline carries the strong dependences (current squared, the margin to current sharing, the
copper's resistivity in field), so the factor is smooth and nearly constant, and few runs pin it down.

| Quantity | Baseline | Learned factor depends on | Small run that gives it | Runs |
|---|---|---|---|---|
| Front speed along a cable | the adiabatic formula (model 3) | current over critical current, field, temperature ahead, heat input | one cable with its neighbours, `QuenchAlong`, 1 m, a few ms | 60 to 100 |
| Conductance cable to cable, per interface kind | one lump through the insulation (3c; first: k over thickness) | temperature, the two cables' state, heat input | cross-section model alone (uniform in z: cheap) | 30 to 50 per kind |
| Share of the cable's and insulation's capacity that takes part before ignition | all of it | current, field, heat input | the same runs | (same) |
| Heater to coil: conductance and delay | strip, sheet and cable as lumps | heater power and time constant, current, field | cross-section model with a strip | 40 to 60 |
| A heated section of finite length (the pattern) | the uniform strip | section length over the minimum propagating length | one period of strip on a few cables, `QuenchAlong` | 30 to 50 |

**The heat input is an input of every factor** (owner, 2026-12-19: it was missing from the first form of this
table). It is the power per metre that a lump receives from outside its own Joule heat: the coupling losses of
the field model, and conduction from a heater or a normal neighbour. It matters apart from the temperature it
has produced so far: a cable that is being heated has a gradient through its insulation and across its strands
that a cable at the same mean temperature at rest has not, and a front runs into material whose temperature is
still rising. In the small runs it is set directly (`QuenchAlong.extra_loss`, W/m per cable).

Some 200 to 300 small runs for one conductor in one magnet's insulation scheme, each seconds to a few minutes,
most of them cross-section runs. They parallelise trivially (the cluster).

**The fit.** The factors are smooth functions of three or four inputs. A Gaussian-process regression (or
monotone splines where a dependence is known to be monotone) rather than a neural network: it needs few points,
it does not oscillate between them, and it returns its own uncertainty.

**The uncertainty is used twice.** To choose the next small run where it reduces the reduced model's error most
(so the count above is an upper estimate, not a plan), and to give every result of the reduced model a band:
the model is run with the factors at their uncertainty's ends.

**The two-step fit.** The conductance and the capacity share are not read off single runs; they are fitted so
that the coarse heat balance reproduces the fine model's ignition time AND the source cable's temperature
history in each small run. A factor that fits one and not the other is a sign that the coarse model lacks
something, and is reported as such.

## 3b. First trial: the front speed (2026-12-19, owner: "let's try it out")

Invented coil, 1 m half-turns, a spot in one cable; 24 small runs of `QuenchAlong` (4 currents from 6 to
10.5 kA, 2 cables at 2.2 and 4.1 T per 10.5 kA, heat input 0, 2 and 6 W/m on the cable), 5 ms each, the front's
place every 0.25 ms: 312 samples of speed, 9.7 to 37.5 m/s. All 24 runs took 87 s.

- **The formula alone is 57 % off** (rms): the speeds are 0.55 to 0.76 of it. But the factor is smooth: it
  rises slowly with the current (0.57 at 6 kA, 0.71 at 10.5 kA), is a little lower at the lower field, and a
  little higher with heat input. The formula carries the factor of four in speed.
- **Predicting runs that were not used** (whole runs left out, speed error rms / worst):

| | constant factor | linear in the inputs | Gaussian process | GP on the speed, no formula |
|---|---|---|---|---|
| leave one run out | 8.5 / 17 % | 4.1 / 11 % | 4.3 / 10 % | 14 / 24 % |
| trained at 6 and 10.5 kA, predicting 7.5 and 9 kA | 4.2 / 9 % | 2.8 / 5 % | 5.2 / 10 % | 15 / 25 % |
| trained at 7.5 and 9 kA, predicting 6 and 10.5 kA | 11 / 17 % | 5.9 / 11 % | 6.2 / 11 % | 24 / 36 % |
| trained on one cable, predicting the other field | 8.7 / 18 % | 6.2 / 12 % | 6.2 / 12 % | 20 / 28 % |
| trained without heat input, predicting with it | 8.3 / 17 % | 424 / 926 % | 4.8 / 14 % | 17 / 35 % |
| trained on FOUR runs | 7.9 / 19 % | 4.9 / 12 % | 5.1 / 12 % | 19 / 34 % |

- **Baseline times a learned factor works**: about 5 % in speed from four runs, where learning the speed
  itself is three to four times worse from all of them.
- **The Gaussian process earns its place where the data do not cover an input**: trained without heat input,
  the linear fit has no information on that input and extrapolates wildly; the process falls back to what it
  knows.
- **Limits of this trial.** The front speed only. The heat input reached 6 W/m, which warmed the cable ahead
  by 0.6 K in 5 ms: its effect beyond the temperature ahead is weak in these data and not separated from it.
  The speeds have about 2 % of sampling noise (the front's place is read on a grid). One coil, one conductor.
  The first Gaussian process tried (short length scales, almost no noise allowed) was worse than a constant
  factor: it fitted the sampling noise.

## 3c. Second trial: turn to turn and under a heater (2026-12-19)

Cross-section model of the invented coil (`StrandQuench`, which now takes `extra_loss` too). **Turn to turn**: one
cable starts normal at 14 K; 4 currents (6 to 10.5 kA), 2 source cables (2.3 and 3.4 T at 10.5 kA), heat input
0, 5 and 15 W/m on every cable; 24 runs, the neighbours' ignition after 3 to 19 ms. **Heater**: a strip on the
narrow face of five cables behind 0.2 mm of polyimide; 4 currents, 30, 70 and 150 W/cm2 (tau 38.5 ms), the same
three heat inputs; 36 runs, ignition after 3 to 16 ms. The coarse balance they are compared with: one temperature
per cable, a strip lump, and m lumps through each insulation layer (m = 0: one conductance k/t, half the layer's
capacity to each side, which is the baseline of section 3 and what the classical codes do).

**What was wrong before: the full model itself.** Its default of 3 elements through the insulation is not
converged. At 9 kA the heater delay is 3.45 / 8.40 / 9.80 / 10.25 ms with 1 / 3 / 6 / 12 elements and the
turn-to-turn delay 5.00 / 8.90 / 9.55 / 9.70 ms: the default ignites 18 % and 8 % too early. Found because the
coarse model with MORE lumps moved away from the "fine" runs. Both sets were rerun with 12 elements (about 2 % from
converged by the sequence); the numbers below are against those. Every run of today with heaters, the LHC ones
included, has this error in its delays (`docs/user/KNOWN_ISSUES.md`).

**Delay error of the coarse balance without any factor** (rms, and range):

| lumps through the insulation | turn to turn (22 runs) | heater (36 runs) |
|---|---|---|
| 0 (one conductance) | 39 %, -57 to -24 % | 58 %, -76 to -35 % |
| 1 | 5.0 %, -10 to +2 % | 25 %, -37 to -13 % |
| 2 | 2.1 %, -4 to +1 % | 13 %, -20 to -6 % |
| 3 | 0.8 %, -2 to +1 % | 7.0 %, -11 to -3 % |

**With one learned factor on the conductance** (the factor that matches each run's delay; predicted for runs not
used by a Gaussian process in current, heat input and field or heater power; delay error rms / worst):

| | factor's range | a third of the runs | outer currents | inner currents | no heat input |
|---|---|---|---|---|---|
| turn to turn, 0 lumps | 0.18 to 0.59 | 2.4 / 5 % | 1.6 / 3 % | 3.4 / 7 % | 7.0 / 15 % |
| turn to turn, 1 lump | 0.65 to 1.02 | 0.8 / 2 % | 0.9 / 2 % | 1.2 / 3 % | 3.8 / 8 % |
| heater, 0 lumps | 0.05 to 0.32 | 4.2 / 11 % | 1.9 / 4 % | 2.5 / 6 % | 8.6 / 15 % |
| heater, 1 lump | 0.36 to 0.78 | 2.3 / 5 % | 1.4 / 2 % | 1.2 / 2 % | 5.7 / 9 % |

A constant factor instead of the process: 8 to 18 % (0 lumps, turn to turn), 15 to 21 % (0 lumps, heater), 3 to
5 % and 8 to 9 % with one lump.

What this says:

- **The baseline of section 3 was the wrong one.** With one conductance the "factor of order one, nearly
  constant" is 0.05 to 0.6 and varies by a factor of three to six with current, power and heat input: the heat
  takes a diffusion time through the sheet that a conductance does not have, and the factor has to stand in for
  it. It can be learned (2 to 4 %), but it is then the model, not a correction. **The baseline becomes one lump
  per insulation layer**; the factor is then 0.65 to 1.0 turn to turn and 0.36 to 0.78 under the heater, smooth,
  and predicts runs not used to 1 to 2 %.
- **Physics before learning**: turn to turn, three lumps with no factor at all are as good (0.8 %) as one lump
  with a learned one. Under the heater they are not (7 %): the strip runs to 100 K and more across 0.2 mm, the
  polyimide's conductivity changes tenfold through the sheet. The choice between lumps and a factor is a cost
  question for the reduced model, and is open until its cost is measured.
- **The heat input is the input the factor extrapolates worst in**: trained without it, 4 to 9 % with it (worst
  8 to 15 %), against 1 to 2 % for the currents. It has to be in the training runs, as the owner said; it is not
  recovered from the temperature it has produced.
- **A two-factor fit (conductance and capacity share, section 3's "two-step fit") is not identifiable** from a
  delay and a temperature history: with one lump it wandered to capacity shares of 2 to 500 with no better fit.
  One factor per interface kind, on the conductance, is what the data support.
- Cost: 60 runs in 10 minutes with the resolved insulation (5 with the default); the coarse balance takes 0.1 s
  per run, the fits seconds.
- **Limits.** One coil, one conductor, one sheet thickness, one heater time constant. Delays only: the
  temperature of the strip is 9 to 18 % off in all coarse variants (not fitted). The Gaussian process's noise and
  length scales were set by hand, not optimised. A finite heated section (the pattern) is not covered yet.

## 4. Why this is consistent where a table of delays is not

- **Superposition**: heat from several sources adds in the lump's balance.
- **Quench-back**: the losses heat every lump; the front speed rises as the temperature ahead rises (its
  argument); a lump that reaches current sharing turns normal whole. No separate mechanism.
- **Energy**: the reduced model has an energy balance of its own, checked as the full model's is.
- **The limit**: with the segments made short and the factors set to one, it is a coarse version of the full
  model's own equations, not a different theory.

## 5. What it cannot do, said now

- The shape of a front, and anything shorter than a segment.
- A front slowed or sped up by its surroundings other than through the temperature ahead of it.
- Conductors whose turns are not insulated from each other: the split "strong along, weak across" is what the
  lumps rest on.
- Extrapolation: outside the range of the small runs the factors fall back to one (the baseline), and the
  uncertainty says so.

## 6. Validation, before it is used for anything

1. The invented coil: a whole quench (spot, detection, heaters, discharge) in the reduced model against
   `QuenchAlong`: resistance and current against time, detection time, hot spot, MIITs, energy balance.
2. The LHC dipole in its yoke: the first tens of milliseconds, which the full model reaches.
3. Outside the toolkit: the measured heater delays (25 ms high field, 35 ms low field at nominal current) and
   quench loads against current of Rodriguez-Mateos et al., EPAC 2000. Neither heat model has been compared with
   a measurement yet; the full model's front speed without helium (34 m/s on the coil alone) is above the 15 to
   20 m/s reported.

## 6b. The assembly against the full model (2026-12-19)

`em2d.strand_quench_r.QuenchFronts` is the first assembly: the fronts are tracked (section 2), the cross-section
is still the full heat model (4 nodes per cable, 3 elements through the insulation), and the speed factor is one
number, 0.65, from section 3b. The learned conductance factor and the lumped insulation of section 3c were NOT in
it yet (they are since 2026-12-20: section 6c). Invented coil of 88 cables, 1 m half-turns joined, 9 kA, a 3 cm spot, 10 segments per line.

Case A, 20 mOhm dump (the dump decides the discharge). Normal length, reduced / full: 0.28 / 0.26 m at 5 ms,
1.08 / 0.83 at 15 ms, 3.69 / 3.50 at 40 ms, 7.65 / 7.49 at 100 ms; 16 cables normal in both; 146 / 142 microohm;
hot spot 33.9 / 32.3 K; 20 s against 115 s. With 5 segments 9.77 m at 100 ms, with 20 segments 6.77 m: the
answer still moves by 10 % with the mesh.

Case B, crowbar of 10 microohm and heaters on turns 40 to 49 fired at 10 ms (70 W/cm2), so the magnet protects
itself. Reduced / full:

| t (ms) | I (A) | R (mOhm) | normal length (m) | normal cables | hottest T (K) | run time (s) |
|---|---|---|---|---|---|---|
| 10 | 8999 / 8999 | 0.0142 / 0.0147 | 0.61 / 0.61 | 3 / 3 | 26.5 / 26.3 | 7 / 9 |
| 20 | 8992 / 8992 | 0.289 / 0.300 | 11.6 / 12.0 | 21 / 31 | 32.3 / 31.7 | 16 / 78 |
| 40 | 8884 / 8891 | 0.974 / 0.934 | 31.4 / 30.2 | 41 / 40 | 40.8 / 39.9 | 44 / 456 |
| 60 | 8668 / 8678 | 1.68 / 1.66 | 44.4 / 44.7 | 50 / 50 | 48.5 / 47.1 | 60 / 1107 |
| 100 | 7889 / 7899 | 3.44 / 3.44 | 55.7 / 56.3 | 58 / 59 | 64.2 / 61.6 | 87 / 1986 |
| 200 | 4400 / 4427 | 9.05 / 8.95 | 71.6 / 67.8 | 79 / 75 | 98.3 / 92.1 | 137 / 2593 |
| 300 | 1669 / 1694 | 11.2 / 11.2 | 83.2 / 78.2 | 88 / 85 | 108.9 / 101.1 | 155 / 2856 |
| 430 | 416 / 425 | 11.6 / 11.5 | 85.6 / 82.1 | 88 / 87 | 110.5 / 102.1 | 158 / 2916 |

Over the whole discharge (to 5 % of the current): current within 27 A (0.3 % of 9 kA), resistance within 5 %,
12.55 against 12.61 MIITs, 18 times faster (158 s against 2916 s; 7876 unknowns against up to 44 000). The
hottest temperature is 8 K high at the end (110.5 against 102.1 K): the reduced model's hot spot is an
adiabatic integral, the full model's conducts along the cable. It is on the safe side and it is the largest
difference found. At 20 ms the reduced model has 21 cables normal against 31 at nearly the same length: under
the heaters it ignites whole segments, the full model a short piece of more cables. Late in the discharge the
reduced model has 4 to 5 m more normal (the last cables). The full model's energy balance closes to 0.1 %
(43 646 J stored and 489 J from the heaters; 43 966 J in the coil, 123 J in the crowbar, 98 J still stored).

The first attempt at this comparison did not finish: the full model fell to steps of 1e-8 s at 73.46 ms.
The cause was in the moving frame (`_limit_shift` did not hold the shift at zero at the end of a line, so a
front running into a joint moved the frame through it), fixed in 9655d78. The table is from the run after the
fix; up to 60 ms it differs from the run before it in the last digit only, and takes half the time.

Both models use 3 elements through the insulation, which ignites 8 to 18 % early (section 3c): the agreement
above says nothing about that.

## 6c. The reduced cross-section in the assembly (2026-12-20)

`QuenchFronts(lumps=m, conductance_factor=...)`: one line per cable, one per piece of heater strip, m lumps
through the insulation of each pair of facing cables and of each cable under a strip (the coarse balance of
section 3c, now on the lines), and a factor on the conductances per interface kind, a number or a function of
the pair's current, field, heat input and heater power. `lumps=None` is the cross-section as before. The
cross-section is one method of `QuenchAlong` now (`_section`); the lines, their solver and their stepping are
untouched. The conductance factor is given by the caller: the Gaussian process that would supply it is not in
the toolkit (section 8, item 3 is still open), so the runs below use numbers.

**Delay through the insulation, uniform along z, 9 kA** (ms on a grid of 0.1 ms; against 12 elements through
the insulation, converged to about 2 %):

| cross-section | lines per cable | turn to turn | under the heater (70 W/cm2) |
|---|---|---|---|
| 4 nodes per cable, 12 elements | 23 | 10.5 | 10.1 |
| 4 nodes per cable, 3 elements (the default) | 7.5 | 9.75 | 8.25 |
| 0 lumps | 1 | 6.0 | 3.75 |
| 1 lump | 1.9 | 10.25 | 7.5 |
| 3 lumps | 3.6 | 10.4 | 9.5 |
| 1 lump, factors 0.95 and 0.68 | 1.9 | 10.4 (interpolated) | 10.1 (interpolated) |

Three lumps are closer to the converged delay than the default's three elements, with half the lines:
a lump holds its slice's capacity at the slice's middle, an element's node at its end.

**Case B again** (section 6b; reduced with the reduced cross-section / reduced with 4 nodes and 3 elements /
full with 3 elements):

| t (ms) | I (A) | R (mOhm) | normal length (m) | normal cables | hottest T (K) |
|---|---|---|---|---|---|
| 20 | 8994 / 8992 / 8992 | 0.260 / 0.289 / 0.300 | 9.8 / 11.6 / 12.0 | 15 / 21 / 31 | 32.3 / 32.3 / 31.7 |
| 30 | 8953 / 8951 / 8954 | 0.662 / 0.630 / 0.578 | 23.2 / 22.1 / 20.1 | 34 / 35 / 34 | 36.8 / 36.8 / 36.0 |
| 60 | 8670 / 8668 / 8678 | 1.67 / 1.68 / 1.66 | 44.1 / 44.4 / 44.7 | 50 / 50 / 50 | 48.5 / 48.5 / 47.1 |
| 100 | 7898 / 7889 / 7899 | 3.43 / 3.44 / 3.44 | 55.2 / 55.7 / 56.3 | 57 / 58 / 59 | 64.3 / 64.2 / 61.6 |
| 200 | 4415 / 4400 / 4427 | 9.00 / 9.05 / 8.95 | 69.0 / 71.6 / 67.8 | 74 / 79 / 75 | 98.6 / 98.3 / 92.1 |
| 300 | 1684 / 1669 / 1694 | 11.2 / 11.2 / 11.2 | 78.7 / 83.2 / 78.2 | 84 / 88 / 85 | 109.3 / 108.9 / 101.1 |
| 430 | 422 / 416 / 425 | 11.5 / 11.6 / 11.5 | 82.6 / 85.6 / 82.1 | 87 / 88 / 87 | 110.9 / 110.5 / 102.1 |

With 3 lumps and no factor: 51 s against 158 s and 2916 s (3916 unknowns against 7876 and up to 44 000),
12.58 MIITs against 12.55 and 12.61. With 1 lump and the factors 0.95 and 0.68: 49 s, 2024 unknowns, 12.45
MIITs, within 1 % of the 3-lump run in current and 3 % in resistance after 30 ms; the run time is no longer the
lines' but the field step's and the bookkeeping's, so one lump buys nothing over three here.

What this does and does not show. The reduced cross-section costs a third and stays within the reduced
model's distance from the full one (current within 12 A now, resistance within 5 % after 60 ms). It ignites
the heated cables later than both others at 20 ms, as it should: its delays are the converged ones, the other
two models' are 18 % early. **That part is not validated by this table**: the full model with 12 elements has
not been run on case B (hours), only the uniform delays above. The hot spot is unchanged (8 K high, adiabatic).
The factors of the 1-lump run were set by hand for this current and heater power, not by a fit.

**The default is 6 elements since 2026-12-20** (owner's decision, `docs/dev/DECISIONS.md`). Everything in this
document called "the default" or "the full model" was run with 3, the default at the time.

## 6d. Heater strips that heat in sections, one period of them, and the page in 3D (2026-12-20)

**The pattern.** `QuenchFronts` ignored a heater's `pattern`: its mesh was uniform and the strip heated over its
whole length. Now the ends of the heated sections are nodes of every line, the plated stretches between them are
cut to at most a half-turn over `segments`, and the strip's lines may jump at the ends as in `QuenchAlong`. A heated
section turns normal as a whole and starts fronts into the plated stretches on both sides.

Invented coil, 9 kA, strip on five cables heating 0.12 m of every 0.52 m, 1.04 m half-turns, 3 lumps, against
`QuenchAlong` (adaptive, 6 elements through the insulation, 175 s to 20 ms):

| | first cable normal (ms) | normal length (m) at 12 / 14 / 16 / 20 ms | R at 20 ms (mohm) | wall time to 40 ms |
|---|---|---|---|---|
| full model | 9.5 to 10 | 1.45 / 2.37 / 3.28 / 5.09 | 0.128 | (175 s to 20 ms) |
| reduced, 4 segments (7 nodes) | 12 to 14 | 0 / 2.31 / 3.10 / 5.14 | 0.130 | 4 s |
| reduced, 8 segments | 10 to 12 | 1.66 / 2.77 / 3.23 / 4.25 | 0.109 | 7 s |
| reduced, 16 segments | below 10 | 2.38 / 3.25 / 4.11 / 4.91 | 0.128 | 11 s |
| reduced, 32 segments | below 10 | 1.54 / 2.43 / 3.28 / 4.94 | 0.127 | 19 s |

Not monotone in the mesh: where the nodes fall relative to a section's ends moves the ignition by up to 3 ms and
the normal length at a given time by up to 15 %. 32 segments (3 cm) follow the full model within 6 % from 12 ms on.
The front speed factor (0.65) was calibrated on this conductor; nothing here calibrates it for another.

**One period (`QuenchAlong(repeat=)`).** What repeats along the magnet can be modelled once: `turn_length` one
period of the pattern, `order=None`, the ends symmetry planes, and `repeat` = half-turn length over period on the
quench resistance, the Joule heat and the energies. Against two periods modelled: heater energy 1e-3, resistance,
normal length and heat 1.9 to 2.5 % at 16 ms (a front meets its mirror plane in place of the front from the next
section). A quench that starts at one place is not in such a model. The owner's reason for it (2026-12-20): along
the magnet only the heating stations need the third dimension; the spot where the quench starts adds a little
resistance and its temperature follows from the current alone.

**What the first magnet-size runs found (LHC dipole in its yoke, 1.9 K, 11.85 kA, all cable eddy currents).**
- Whole half-turns with 29 periods each: 320 half-turns, 144 elements, 279 000 unknowns, and 4 to 8 minutes of
  wall time per 2 ms. Not usable; the one-period model has 5 elements and 9 000 unknowns.
- **The time step of the lines collapses while sections ignite**: about 1500 steps of 1 µs per 1.4 ms, a quarter
  of them rejected, for the 6 ms it takes the covered cables to turn normal (10 minutes of the run); before and
  after, 2 to 50 steps per output step. Loosening the error tolerance tenfold or the cap on the temperature error
  changes nothing, so it is not the error control. **Understood and corrected 2026-12-23.** Of the rejections after
  the first ignition 221 were Newton failures and 1 the error control's; in 213 the node that did not settle was
  below the temperature floor (0.95 K), some below 0 K. The unheated nodes beside a heated section undershoot (0.1 m
  elements, consistent capacity), and below the floor the residual had a constant enthalpy while the matrix kept the
  capacity: the iteration gained 8 % a time and gave up after 12, the step was cut to a quarter, twice doubled, cut
  again. With the enthalpy continued along its tangent (`Lines._heat`): 201 steps and 29 s from 10.6 to 20.6 ms after
  firing. The result moves too, since a node below the floor now holds its deficit of heat: at 12.8 ms 276 m normal
  against 253 m, 5.5 against 5.0 mohm. Heater runs of this model made before are off by that order at ignition.
- **The undershoot itself is still there, and it flatters the model.** With every integral taken at the nodes no node
  falls below the bath, but the covered cables are all normal after 17.1 ms instead of 15.5, and 14.5 ms after firing
  342 m are normal against 521 m with the undershoot and 522 m in the full model. Part of the agreement with the full
  model is this error. To be changed with the calibration at 1.9 K, not alone. **Done 2026-12-24: section 6e.**
- Two faults of the field step were in the way first and are corrected: see `docs/user/KNOWN_ISSUES.md`,
  "A magnet at constant current on its crowbar".

**The page in three dimensions** (`roxie.write_quench_3d_viewer`): every half-turn a bar with the cable's
cross-section, coloured by temperature or normal share along z; the strips on the faces they cover, heated sections
by temperature, plated stretches in copper; time slider and movie, a cut at any z, the length drawn compressed, the
elements, and current, hot spot, resistive voltage, resistance and normal length as curves. Own WebGL, no library.

## 6e. The integrals at the nodes, the mesh that needs, and the calibration at 1.9 K (2026-12-24)

**What was wrong before.** Two errors of the coarse mesh that partly cancelled. With Gauss points the nodes beside a
heated section fell below the bath (to -5.7 K at 1.9 K) and the heated nodes were too warm for it: early. And a section
of 0.12 m beside elements of 0.1 m is not resolved at all: late. The scatter of section 6d ("not monotone in the
mesh", up to 15 %) was these two, not where the nodes fall. Section 6d's conclusion that the undershoot fix "delays
ignition" was right about the 6-node mesh and wrong as a statement about the model.

**Now**: `Lines(nodal=True)`, used by `QuenchFronts`: on first-order elements every integral at the elements' ends (an
extension of `Lines`' quadrature, no new solver). No node falls below the bath. A node at a section's end then warms
half of the cold element beside it as well, so that element must be short: the default mesh has no element longer
than a quarter of the shortest heated section (`segments=None`).

Invented coil, one period of the pattern, against `QuenchAlong` (section 6d; its first cable at 9.5 to 10 ms):

| nodes on 0.52 m | first cable (ms) | normal length (m) at 12 / 14 / 16 / 20 ms |
|---|---|---|
| full model | 9.5 to 10 | 1.45 / 2.37 / 3.28 / 5.09 |
| 6, Gauss points (before) | 11.5 | 1.63 / 2.77 / 3.51 / 5.20 (lowest temperature -1.6 K) |
| 6, at the nodes | 12.5 | 0 / 2.20 / 2.78 / 4.41 |
| 11 | 10.0 | 1.94 / 2.81 / 3.74 / 5.20 |
| 19 | 10.0 | 1.49 / 2.36 / 3.21 / 4.93 |
| 20 (the default) | 10.0 | 1.57 / 2.63 / 3.28 / 4.97 |
| 35 | 10.0 | 1.52 / 2.37 / 3.27 / 4.93 |

A short element on the outside of each end only (5 to 40 mm, the rest coarse) helps the ignition and not what follows
(4 % short to 28 % long at 16 ms): the fronts leave the short element at once and the smear is as long as the longest element.

**Calibration at 1.9 K, on small runs of the full model** (the dipole's coil without its yoke, constant current):

- *The delay under the heater needs no factor.* Uniform along z, 3 lumps against `QuenchAlong` with 6 elements through
  the insulation: 8 covered cables, 11.85 and 6 kA, delays of 10 to 18 ms, all equal to one step of the 0.25 ms grid. (With 12
  elements the full model is 0.25 to 0.5 ms later, with 6 lumps the reduced one is 0.5 to 1 ms later: both are 2 to 4 % early.)
- *The front speed factor is not a constant.* 24 runs (6, 9, 11.85 kA; two cables of each layer, 0.9 to 7.0 T; 0 and 30
  W/m of heat input, which brings the temperature ahead to 3.5 to 5.3 K): 0.42 to 0.77. It rises with the current and
  with the temperature ahead, which the formula does not carry strongly enough. **f = 0.500 - 0.027 T_cs + 0.71 T_ahead / T_s**
  (T_s the mean of current-sharing and critical temperature) fits all to 3.6 % rms, 7 % worst; with a current, a
  cable or the heat input left out of the fit, those runs are predicted to 4.7, 4.1 and 5.2 % rms. A constant: 20 %
  rms, 46 % worst. In the inputs current or field in place of T_cs the fit is as good and does not extrapolate in the heat
  input (19 to 43 %). The coefficients are this conductor's; the inputs are clipped to the range of the runs.

**Against the full model, which the calibration did not see** (the dipole in its yoke, one period, all cable eddy
currents, normal length in m and resistance in mohm at the time after firing):

| ms | full | 6 nodes, Gauss (before) | 6 nodes, at the nodes | 20 nodes, calibrated | 35 nodes, calibrated |
|---|---|---|---|---|---|
| first / all 16 covered cables normal | 9.0 to 9.5 / 12.5 | 11.7 / 15.5 | 12.5 / 16.5 | 9.5 / 13.0 | 9.5 / 12.5 |
| 12.5 | 292, 6.7 | 221, 4.3 | 51, 0.5 | 285, 6.8 | 300, 7.1 |
| 14.5 | 522, 12.4 | 521, 12.4 | 341, 7.3 | 503, 12.1 | 527, 12.7 |
| 17.5 | 814, 19.6 | 837, 20.1 | 686, 16.5 | 811, 19.7 | 822, 19.9 |
| 20.5 | 1014, 25.1 | 1062, 26.5 | 893, 21.8 | 1005, 25.1 | - |
| 23.5 | 1076, 27.8 | 1076, 27.9 | 1069, 27.1 | 1073, 27.8 | - |

Within 4 % from 12.5 ms on. With the constant 0.65 and 19 nodes it was within 6 % (550 m at 14.5 ms).

**The whole discharge** of the same case hardly depends on all this: every cable normal at 173 ms, half the current at
259 ms, 29.6 MIITs (before the change 173 ms, 260 ms, 29.7). What the ignition gains or loses in the first
milliseconds is small against the time the uncovered cables take. The model's own hot spot is the covered cable that
turned normal first: 162 K. It is hotter than a cable of the inner layer at the peak field with the same MIITs (121 K)
because it has less copper: quote the hot spot per conductor, not from the MIITs of the inner one alone.

**Case B of section 6b again** (invented coil, heaters uniform along z, factor 0.65): at the nodes, 10 / 20 / 30 segments: 12.68 / 12.73 /
12.77 MIITs against 12.61 of the full model; the current is within 32 / 56 / 75 A of it, the resistance at 60 ms 1.61 / 1.60 /
1.57 against 1.66 mohm. With the constant factor the fronts are slow where the temperature ahead has risen; not recalibrated.

**Not covered.** Another conductor, or heat input beyond the runs' range; the factor in the late discharge, where the
current is below 6 kA (clipped); fronts under a heater, whose surroundings warm while they run. No measurement yet.

## 7. Against the rule "no parallel algorithm"

- The lumps with conductances between them ARE a `thermal.fem.HeatModel` (nodes, `Links`, a nodal source):
  its Newton, its BDF2 and its step control are used as they are. No new solver, stepper or preconditioner.
- The field and circuit side, the laws, the heaters, the detection and the stepping are `StrandQuench`'s; the
  reduced model is a third heat model under it, beside the cross-section and the lines.
- New: the builder of the lumps, the front bookkeeping, and the calibration (running the small cases, the fit).
- Model 3, the analytical speed, is the baseline of the first row and has no existence of its own.

## 8. For the owner to agree or change

1. A coarse heat balance with calibrated factors, not learned delays.
2. Baseline times a learned factor of order one, the analytical formulas as baselines.
3. Gaussian-process regression. A small one written here in numpy (no new dependency), or scikit-learn as a
   new dependency of the toolkit.
4. Where the calibration data live: they derive from a magnet's conductor and insulation, so for the LHC dipole
   in the private data, for the invented coil in the tests.
5. The order: the invented coil end to end first (small runs, fit, reduced model, validation 1), then the LHC
   dipole.
