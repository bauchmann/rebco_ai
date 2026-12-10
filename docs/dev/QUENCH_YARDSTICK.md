# The racetrack quench yardstick

What the solver programme of DECISIONS D46 is measured against: decoupled thermal and electromagnetic meshes,
quadrilateral sheets, adaptivity along the tape, higher order. Each of them has to show its gain as error
against wall time ON THIS CASE, on today's elements first (flat triangles with a first-order stream function,
first-order temperature on the same triangles).

The owner's description (2026-12-08, through the coordinating session): a racetrack coil with a number of turns,
partial insulation between the turns (turn-to-turn contact resistance), open circuit, a local quench started by
an excess temperature in the peak-field zone, and the quench left to progress.

Code: `rebco_ai.benchmarks.racetrack_quench` (the case), `em3d.windings.racetrack_winding` (the mesh),
`docs/dev/profile_3d/racetrack_quench.py` (the run; every step goes to a CSV).

## 1. The case

A generic coil, no magnet and no conductor of anyone's:

- one spiral racetrack pancake, inner radius 20 mm, straights of 60 mm, 12 turns of a tape 4 mm x 100 um with
  10 um between the wraps: 3.0 m of tape;
- 10 um of copper (RRR 50) and 90 um of Hastelloy share the heat; a power law (n = 25) in parallel with the
  copper; the critical current a Kim law in the coil's own field (1000 A without field, halved at 0.2 T),
  linear in temperature from 4.2 K to zero at 85 K. The coil's own critical current is about 410 A. The law has
  the right shape and is NOT a fit of any tape (so the question of DECISIONS D26 does not arise);
- nothing is cooled;
- the current is ramped to 320 A in 3 s and held to 4 s; then 1 J goes into 30 mm of the inner turn, in the
  middle of the half circle at -x (the highest field), within 5 ms.

## 2. Three variants, because the case as described has no front, and what a front needs

**Found while setting it up, and not what I expected.** In open circuit, at a size that is cheap to compute, a
coil with turn-to-turn contact protects itself: the current steps round the warm patch through the neighbouring
turns and the coil discharges through its contacts in a few tenths of a second. The patch neither grows nor
runs away. Tried, on the coarse mesh, each with the hot spot recovering or staying where it was:

| What was varied | Result |
|---|---|
| 20 K start, 4 and 12 turns, 320 to 650 A, heater 0.1 to 0.4 J on 10 mm | 0.09 to 1.2 J stored; the patch cools; above about 410 A the charge itself spills over the contacts |
| 4.2 K start, ramp of 0.2 s | the charge warms the whole coil to 20 K before the opening: the heater is lost in it. Ramp of 3 s: 12 K |
| contact 1e-8, 3e-8, 1e-7, 1e-6 ohm m^2 (open circuit) | discharge in 0.3 s down to 3 ms; never a runaway |
| 40 um of copper, then 10 um | with 40 um the excess current heats too slowly; 10 um kept |
| heater 0.3, 1, 3 J on 30 mm (52 K, 73 K in the patch) | the zone stays 26 mm long for 0.3 s while the coil discharges |

**With the supply held, three more things were learnt from the energy books and the temperature along the tape**
(the run writes both):

- *Contact of 1e-6 ohm m^2, 320 A:* once the patch is normal the supply's current leaves the spiral altogether
  and crosses the winding radially through the twelve contacts (the current along the tape in turn 6 falls from
  200 A to 57 A in 0.1 s on a run at 200 A; 10 J of contact loss). Every turn warms uniformly, 34 / 84 / 121 K at
  0.1 / 0.2 / 0.3 s, and on top sits a stationary hot spot two or three coarse elements wide. No front travels:
  what I first read as "the normal zone reaches 30 mm" was the uniform warming crossing the threshold.
- *320 A is too close to the coil's critical current:* after the charge the coil is at 12 K and current sharing
  begins at 22 K, so any heating takes the whole winding with it, whatever the contact.
- *Nearly insulated turns (1e-4 ohm m^2) at 200 A,* half the critical current, with 5 J: the classical hot spot.
  The patch runs away to 350 K in 60 ms. The winding is 1.3 mm thick and radially isothermal within
  milliseconds, so the hot spot is a wedge through all twelve turns. Its edges move slowly: this conductor burns
  out long before a front has travelled a few centimetres (10 um of copper, 5e9 A/m^2 in it).

So no variant of this coil has a front that travels far, and that is the physics of a thinly stabilised REBCO
tape at low temperature, not a defect of the case. The sharp feature that a mesh has to resolve is a hot spot
with slowly moving edges. The yardstick keeps three variants (`racetrack_quench.VARIANTS`):

| Variant | contact | supply after 4 s | current, heater | what happens |
|---|---|---|---|---|
| "open" (as asked) | 1e-8 ohm m^2 | to zero in 1 ms | 320 A, 1 J | discharge through the contacts in 0.3 s; the patch stays at 44 K |
| "held" | 1e-6 | stays | 320 A, 1 J | the whole winding is bypassed radially and warms uniformly; hot spot 250 K at 0.2 s; 3.3 V |
| "insulated" | 1e-4 | stays | 200 A, 5 J | hot-spot runaway to 350 K in 60 ms; 15 V |

**For the owner:** "held" and "insulated" are mine, not his description. A front that travels (and with it the
case for adaptivity ALONG the tape as "how the quench front progresses") needs a conductor with much more
stabiliser, where the hot spot is slow, and then a heater strong enough to start it; or a much larger coil. On
this coil the place to refine is a hot spot that hardly moves.

## 3. What is compared

"open" and "held", at 0.1 and 0.2 or 0.3 s after the heater's start: the terminal voltage, B_z at the coil's
centre (the current still flowing along the tape), the hottest temperature. "insulated": the hottest
temperature and the voltage 40 ms after the heater's start, and the times at which the hot spot reaches 200
and 300 K.

## 4. Today's elements: error against wall time

Meshes are (elements per half circle) x (per straight) x (across the tape). Mac (ARM), 6 threads, while other
runs shared the machine (the times are good to a factor 1.5); dense operators at 1344 triangles, compressed
beyond.

**"open"** (the values 0.1 s and 0.3 s after the heater's start):

| Mesh | triangles | run | V at 4.1 s | B_z at 4.1 s | hottest at 4.1 s | at 4.3 s |
|---|---|---|---|---|---|---|
| 8 x 6 x 2 | 1344 | 24 s | -15.47 mV | -48.30 mT | 43.23 K | 41.27 K |
| 12 x 8 x 4 | 3840 | 93 s | -15.02 mV | -47.93 mT | 43.90 K | 41.97 K |
| 24 x 16 x 4 | 7680 | 169 s | -15.04 mV | -47.95 mT | 44.12 K | 42.18 K |
| 24 x 16 x 8 | 15 360 | 1062 s | -14.90 mV | -47.88 mT | 44.14 K | 42.20 K |
| 48 x 32 x 4 | 15 360 | 476 s | -15.04 mV | -47.94 mT | 44.63 K | 42.45 K |

Settled on the second mesh: voltage and field move by 0.1 % from there on, by 1 % with the elements across the
tape; the hot spot creeps up by 0.5 K per doubling along. Cheap and nearly converged with today's elements: this
variant will show little gain.

**"held"** (0.1 s and 0.2 s after the heater's start):

| Mesh | triangles | run | V at 4.1 s | B_z at 4.1 s | hottest at 4.1 s | at 4.2 s |
|---|---|---|---|---|---|---|
| 8 x 6 x 2 | 1344 | 93 s | 1.95 V | -44.0 mT | 97 K | 160 K |
| 12 x 8 x 4 | 3840 | 333 s | 1.74 V | -49.5 mT | 111 K | 190 K |
| 24 x 16 x 4 | 7680 | 1052 s | 2.01 V | -41.4 mT | 145 K | 228 K |
| 24 x 16 x 8 | 15 360 | 5541 s | 2.15 V | -36.6 mT | 154 K | 227 K |
| 48 x 32 x 4 | 15 360 | 1727 s | 2.16 V | -35.8 mT | 170.1 K | 250 K |
| 96 x 64 x 4 | 30 720 | 6143 s | 2.17 V | -35.3 mT | 170.5 K | 252 K |

- **The hot spot is what converges slowly, and with the elements ALONG the tape:** 97, 111, 145, 170, 170.5 K at
  0.1 s on 8, 12, 24, 48, 96 elements per half circle. It is settled at 48, where the heated 30 mm are nine
  elements long; with five (24 per half circle) it is 15 % low, with two (12) 35 % low. The elements across
  change it by 6 % at 24 along (145 to 154 K) and not at all 0.1 s later.
- Voltage and central field (the bypass of the winding) follow the hot spot's error: 7 % and 14 % off at 24.
- Cost: half an hour for the first mesh that is right, 15 360 triangles, of which only the few hundred round
  the hot spot needed to be that fine. That ratio is the gain a refined mesh has to show.

**"insulated"** (the run ends when an element reaches 350 K):

| Mesh | triangles | run | hottest at 4.04 s | V at 4.04 s | 200 K at | 300 K at |
|---|---|---|---|---|---|---|
| 12 x 8 x 2 | 1920 | 67 s | 197.7 K | 13.4 V | 40.4 ms | 56.1 ms |
| 24 x 16 x 2 | 3840 | 120 s | 202.0 K | 14.6 V | 39.6 ms | 55.1 ms |
| 24 x 16 x 4 | 7680 | 474 s | 201.6 K | 14.5 V | 39.7 ms | 55.1 ms |
| 48 x 32 x 2 | 7680 | 333 s | 208.1 K | 15.2 V | 38.6 ms | 54.0 ms |

First order along the tape with a small constant (the time to 300 K moves by 2 % per doubling, the voltage by 9
and 4 %); nothing across. The hot spot here is driven by its own Joule heat, which a coarse element still books
correctly in total; in "held" it is driven by the current's choice between the tape and the contacts, which
depends on the temperature AT the patch. That is why "held" is the sensitive one.

## 5. What each item of the programme has to show

On "held": the hot spot at 0.1 s within 2 % of 170.5 K and the voltage within 2 % of 2.17 V, at what wall time.
Today: 1727 s on 15 360 uniform triangles. On "insulated": the time to 300 K within 1 % of its limit (about
53 ms by the trend). "open" is the control that nothing was broken (43.9 to 44.6 K, -15.0 mV, -47.9 mT at 0.1 s).

What the numbers above already say about the programme's items, before any of them is built:
- **A thermal mesh of its own, refined along the tape at the hot spot,** is where the gain is: "held" needs nine
  elements along 30 mm and nothing like that anywhere else.
- **Adaptivity along the tape** has a stationary target here; whether it also has to follow a moving front
  cannot be tested on this coil (section 2).
- **Elements across the tape** matter little in all three variants (0 to 6 %): a constant, small count across
  is supported.
- **Quadrilaterals and higher order** have to be judged on the same two numbers at equal wall time; nothing
  here says yet which way that goes.

## 6. A front that travels: a tape whose stabiliser sits behind a resistive layer (2026-12-08)

The owner's answer to section 2: "we can have a fast front with rebco: place a partial-insulation layer (tunable
resistivity) between the rebco layer and the stabilizer. the heating of the transition from rebco to stabilizer
accelerates the quench propagation. an adequate value would need to be found. the silver layer and few microns
of copper stay with the rebco." Tried first on the cheapest case, one straight tape
(`docs/dev/profile_3d/two_sheet_tape.py`).

**Today's elements carry it with nothing new:** two sheets one above the other in one `Model3D` (the REBCO with
3 um of metal as a power law in parallel with it, carrying the Hastelloy thermally; 40 um of copper as a
temperature-dependent ohmic sheet), a contact between the two regions with a resistance in ohm m^2, the loss of
that contact as heat at the interface, the same interface as the only thermal link (1 um of steel), both sheets
fed at their ends through soldered terminals. Not represented: anything through a layer's thickness.

The case: 4 mm wide, 0.8 m long, 20 K, 300 A of 400 A, a heater of 0.3 J on 10 mm of the REBCO sheet in the
middle, the supply held, run to 300 K. The transfer length is sqrt(interface resistance / the copper's sheet
resistance): 34, 108, 343, 1085 mm for 1e-8 to 1e-5 ohm m^2 at 20 K.

| Interface (ohm m^2) | 300 K after the heater's start | normal zone then (half length) | front between 30 and 200 mm | loss in the interface / in the sheets |
|---|---|---|---|---|
| 1e-12, 1e-11, 1e-10 (0.2 m tape) | 52 ms | 12.7 mm | does not get there | 0.03 to 0.08 J / 2.9 J |
| 1e-9 (0.2 m) | 52 ms | 16.3 mm | does not get there | 0.16 / 3.3 J |
| 1e-8 | 52 ms | 31 mm | (one point; 0.5 m/s on the 0.2 m tape) | 0.39 / 4.4 J |
| 1e-7 | 47 ms | 68 mm | 1.52 m/s | 0.94 / 5.3 J |
| 1e-6 | 36 ms | 122 mm | 6.2 m/s | 1.0 / 5.2 J |
| 1e-5 | 31 ms | 165 mm | about 30 m/s (9 points) | 0.29 / 6.1 J |

- **The mechanism works as he says:** the normal zone at the moment the hot spot reaches 300 K is ten times
  longer at 1e-6 ohm m^2 than with a good interface, and the front runs at metres per second instead of not
  leaving the heater. The price is a hot spot that is itself faster (52 to 31 ms), because more of the current
  stays in the 3 um of metal on the REBCO side for longer.
- **"An adequate value"** by these runs lies between 1e-7 and 1e-6 ohm m^2 for this tape: the zone grows three
  to six times faster than the hot spot's time shrinks; at 1e-5 the interface's own loss falls again (the current
  no longer reaches the copper within the tape's length: the transfer length is longer than the tape) and the
  tape behaves as the REBCO sheet alone. A value has to be judged with the coil it protects; this is one tape.
- **Mesh:** with 200, 800, 1600 elements along (4, 1, 0.5 mm) at 1e-7: front 1.538, 1.525, 1.521 m/s, zone 74.7,
  68.3, 68.2 mm, 300 K after 52.5, 47.2, 47.2 ms; at 1e-6: 5.66, 6.24, 6.22 m/s and 155, 122, 122 mm. Converged at
  1 mm. With 4 mm elements the front's speed is right to 1 to 9 % but the hot spot (a heater of 10 mm on 2.5
  elements) is 10 % late and the zone 9 to 26 % long.
- **What this gives item (4), adaptivity along the tape:** a front that moves at metres per second, but it is
  not sharp. Its width is the transfer length, 0.1 to 1 m here, hundreds of elements; a mesh follows it without
  being refined. The sharp feature is again the hot spot, which stays where the heater was. So even with a
  travelling front the thermal mesh has to be fine at a FIXED place and may be coarse where the front runs;
  a mesh that follows the front is not what these runs ask for. Said plainly because it differs from the
  picture the programme started with.
  (D54, 2026-12-10: true of THESE runs, whose fronts are as wide as the transfer length. A front made sharp, by
  a conductor with a small margin and a good stabiliser contact as in LTS, needs the mesh to follow it:
  `HP_ADAPTIVE.md`.)
- A racetrack variant with this tape (twice the sheets of the yardstick's coil, and the question of how the
  turn-to-turn contact combines with the interface) is not built; whether it is worth a fourth variant is open.

## 7. Item (2) on the yardstick: a heat mesh of its own (0.108.0)

`Conduction.on_model(heat_mesh=)`, `em3d.quench.mesh_transfer` (`DECOUPLED_MESHES.md`). The "held" variant with
the heat on 48 x 32 x 4 and the currents on coarser meshes; the target is the uniform 48 x 32 x 4 (170.1 K and
2.16 V at 4.1 s, 250 K at 4.2 s, 1727 s; 96 per half circle: 170.5 K, 2.17 V, 252 K).

| Currents on | heat on | run | hottest at 4.1 s | at 4.2 s | V at 4.1 s | the same currents with the heat on their own mesh |
|---|---|---|---|---|---|---|
| 8 x 6 x 2 | 48 x 32 x 4 | 90 s | 135 K | 185 K | 2.27 V | 97 K, 160 K, 1.95 V (93 s) |
| 12 x 8 x 4 | 48 x 32 x 4 | 318 s | 138 K | 225 K | 1.98 V | 111 K, 190 K, 1.74 V (333 s) |
| 24 x 16 x 4 | 48 x 32 x 4 | 586 s | 155 K | 246 K | 2.00 V | 145 K, 228 K, 2.01 V (1052 s) |

- **The heat mesh of its own costs nothing and gains a third to a half of the error:** the run time is that of
  the current mesh (the heat solve on 9605 nodes does not show; with 24 per half circle the run is even
  shorter, fewer steps are redone), and the hot spot at 0.1 s moves from 97 / 111 / 145 K to 135 / 138 / 155 K of
  170 K. At 0.2 s the 24-mesh is within 2 % (246 of 250 K) in a third of the uniform mesh's time.
- **It does not close the gap, and the reason is the one the proposal named:** the law sees ONE temperature per
  current triangle, the mean over it. With five current elements along the heated 30 mm the hot spot's peak
  is averaged away where it decides how much current leaves the tape. The current mesh is the limit now.
- What follows, in the order of cost: (a) a current mesh that is graded along the tape at the hot spot (the
  generators take any stations; this is a mesh, not a formulation), with the heat mesh finer still; (b) the law
  evaluated at the heat mesh's temperatures inside a current triangle (the consistent weak form,
  `DECOUPLED_MESHES.md` section 3). (a) first, because it is nearly free and tells how much (b) is worth.

## 8. A mesh that is fine along the tape only at the hot spot (0.109.0)

`racetrack_winding(refine=(u0, u1, k))`, `racetrack_quench.build(refine=(half width, k))`: the elements within a
window about the heater's azimuth are cut into k along the tape, in EVERY turn (the hot spot is a wedge through
the 1.3 mm of winding), currents and heat on the same mesh. The "held" variant:

| Mesh | triangles | run | hottest at 4.1 s | at 4.2 s | V at 4.1 s |
|---|---|---|---|---|---|
| uniform 48 x 32 x 4 | 15 360 | 1727 s | 170.1 K | 250 K | 2.16 V |
| uniform 96 x 64 x 4 | 30 720 | 6143 s | 170.5 K | 252 K | 2.17 V |
| 12 x 8 x 4, four times finer within 30 mm of the heater | 7296 | 622 s | 169.7 K | 249.4 K | 2.163 V |
| 12 x 8 x 4, eight times finer there | 11 904 | 2098 s | 171.2 K | 252.1 K | 2.178 V |
| 8 x 6 x 2, six times finer within 40 mm | 3744 | 174 s | 166.6 K | 232 K | 2.28 V |

- **The local refinement gives the uniform mesh's answer at a third of its cost:** four times finer in the
  window is the uniform 48 to 0.3 % in 622 s against 1727 s; eight times finer is the uniform 96 to 0.4 % in
  2098 s against 6143 s. That is the target the yardstick set in section 5 (2 % of 170.5 K and 2.17 V), reached
  in 622 s.
- **A coarse mesh everywhere else is not free:** with 8 per half circle and two elements across, the hot spot
  at 0.1 s is right to 2 % but the voltage is 5 % high and the hot spot at 0.2 s 7 % low: the bypass of the
  winding through its contacts is a property of the whole coil.
- **Compared with a heat mesh of its own (section 7):** refining BOTH meshes in the window is what works;
  refining the heat alone left the 12-mesh at 138 K. The two belong together: a coarse current mesh with a
  window, and in the window a heat mesh that may be finer still. That combination: section 9.
- **What this is, and is not:** the window was put where the heater is, by hand. It is the static form of
  item (4). An adaptive version has to find the place (the temperature's second difference along the tape, or
  the heat source's concentration, would both point at it within the first milliseconds) and has to do so in
  every turn at once. Nothing here says the window must move: on this coil it does not. Built: section 9.

## 9. The window found by the run itself, and the two meshes combined (0.110.0)

`em3d.adapt` and `racetrack_quench.refine_at_hot_spots` (docs/dev/ADAPTIVE_HOT_SPOT.md): the run starts on
12 x 8 x 4, stops when an element reaches 30 K, marks the stations whose temperature differs from the next
one's by more than 1 K, widens them by 15 mm, cuts both meshes into 4 there in every turn, carries the state
over and goes on. And the combination section 8 left open: the window by hand, currents cut into 2 or 4, the
heat on a mesh of its own cut into 8. The "held" variant:

| Mesh | triangles | hottest at 4.1 s | at 4.2 s | V at 4.1 s | run, relative to the window by hand |
|---|---|---|---|---|---|
| uniform 48 x 32 x 4 (section 8) | 15 360 | 170.1 K | 250 K | 2.16 V | 2.8 |
| window by hand, four times finer (section 8, run again) | 7296 | 169.7 K | 249.4 K | 2.163 V | 1 |
| window by hand: currents x 2, heat x 8 | 4992 | 159.8 K | 253.9 K | 2.005 V | not timed alone |
| window by hand: currents x 4, heat x 8 | 7296 | 171.3 K | 254.0 K | 2.158 V | 1.00 |
| window found by the run, four times finer | 3840, then 7872 | 168.6 K | 251.8 K | 2.128 V | 1.33 |

The times are relative because the machine was not the one of section 8 that day: the window by hand, run
again as a control, gave the same numbers to all digits in 5500 s instead of 622 s (the machine was swapping).
The combination took 5483 s and the adaptive run 7328 s on the same day, one at a time.

- **The run finds the place.** It stops 0.33 ms into the heater's pulse, after 94 s on the coarse mesh, and
  marks 0.21 to 0.53 of a turn; the window by hand is 0.27 to 0.51. Hot spot and voltage at 0.1 s are 0.9 % and
  1.5 % from the uniform mesh, inside the 2 % the yardstick asks for, and a little worse than the window by hand
  (0.3 %).
- **It does not save time here.** After the switch it takes as many steps as the mesh that was fine from the
  start (101 against 105). What it saves is the charge on the coarse mesh, and the charge is a tenth of this run
  (496 of 5483 s). The window it marks is wider (7872 against 7296 triangles), which costs more than that. On
  a case with a long history before the quench, or with a place that is not known, the balance is different;
  on this one the gain of the adaptive step is that nobody has to say where the heater is.
- **The transfer shows.** The cells' diagonals do not nest and the arcs become longer polygons: the magnetic
  energy changes by -0.09 %, the hottest triangle by +0.2 K, 0.34 mJ of 106 J of heat is booked to the
  transfer, and the terminal voltage jumps to 1.9 mV at the switch, where it is still below 0.3 mV on the fine
  mesh, and relaxes. Small beside the 2 V that follow, but it is the price of switching DURING the event; a
  switch earlier (a lower temperature) or meshes that nest would lower it.
- **A heat mesh finer than the currents' in the window:** with the currents cut into 2 it does not help (160 K:
  the current mesh is the limit, as in section 7). With the currents cut into 4 it moves the hot spot from
  169.7 to 171.3 K at no cost in time. Both are within 0.5 % of the two uniform meshes (170.1 and 170.5 K),
  which is the scatter of the references: no gain that this yardstick can show.

**What sections 7 to 9 are not (D54, 2026-12-10).** They measure one coil whose hot spot stays where the heater
is. That the adaptive run is not faster and that the heat's own mesh gains little are numbers of this case. A
front that travels fast and is sharp needs both; the scheme for it is `HP_ADAPTIVE.md`, and its case is a tape
with a travelling front, not this coil.

## 10. Quadrilateral cells on the yardstick (0.111.0)

`cells=quad` in the driver. "Held", at the triangles' unknowns (docs/dev/QUAD_SHEETS.md section 8 has the
table): 12 x 8 x 4 gives 155 K, 2.34 V, -29.2 mT at 4.1 s and 209 K at 4.2 s where triangles give 111 K, 1.74 V,
-49.6 mT and 190 K; 24 x 16 x 4 gives 165 K, 2.32 V, -29.7 mT, 225 K where triangles give 145 K, 2.01 V,
-41.4 mT, 228 K. Converged: 170.5 K, 2.17 V, -35.3 mT, 252 K. So the hot spot at 4.1 s gains a refinement level,
and the voltage and the field change the sign of their error without losing it. Run at 12: 1.28 times the
triangles'. The window of section 8 stays the cheaper way to the converged values.

