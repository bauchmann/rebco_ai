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
| Conductance cable to cable, per interface kind | insulation's k over its thickness | temperature, the two cables' state, heat input | cross-section model alone (uniform in z: cheap) | 30 to 50 per kind |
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
