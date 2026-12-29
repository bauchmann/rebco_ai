# Conductors: what you give a model, and what it asks

One object per conductor type (`rebco_ai.conductors`, since 0.122.15). A model is given conductors and asks each the
same questions, so that it does not need to know which superconductor it holds. This page has one section per
type, each with an example that runs as written (`tests/unit/test_docs_examples.py` runs them all).

| Type | Class | Its measure | Used by |
|---|---|---|---|
| a coated-conductor tape | `conductors.tape.Tape` | A per metre of width | `em2d.Sheet`, `em3d.Model3D`, `quench.sheets2d`, `quench.sheets3d` |
| a round composite strand | `conductors.strand.Strand` | A | `Coil.dynamics`, `quench.strands` |
| a Rutherford cable | `conductors.strand_cables.Rutherford` | A (the cable's current) | `Coil.dynamics` |
| tapes on a 3D path | `conductors.tape_cables.Stack`, `Roebel`, `T2`, `Helical`, `MeanderPair` | per tape | `em3d.Model3D` |
| a normal conductor | `Tape(Ohmic(...))`, `rutherford.copper_wire` | as the type it stands for | the same models |

The questions, the same for every type:

| Question | Method | Answer |
|---|---|---|
| critical current | `critical(B, T)` | in the conductor's own measure; `n` and `Ec` are properties |
| electric field | `electric_field(J, B, T)` | `(E, dE/dJ, share)`: V/m, its slope, the share of the current in the superconductor |
| magnetisation | `magnetisation()` | `None` where the model resolves it (a tape's screening currents are the solution), or the filaments' law |
| heat | `heat()` | one law with `cv`, `h`, `T_of_h`, `k` for the heat model |
| network (cables) | `network()` | what connects the cable's strands or tapes |
| in a cross-section | `in_cross_section()` | lines of sheet (a tape, a stack) or points (strands): what a coil in the plane builds its model from |

A bare sheet law (`PowerLaw(...)`, `Ohmic(...)`) given where a conductor is expected still works everywhere: it is
the smallest conductor.

**Critical-current fits.** The examples use a constant Kc and a published NbTi set so that they run without data.
For a study, which fit to use, and whether it is raw or self-field corrected, is a decision to put to the person
the study is for (`MATERIALS.md`, "Raw or self-field corrected").

## A tape

`Tape(law, layup=None, width=None)`: the sheet law carries the critical current and the electric field, the layup
the heat capacity and conduction of the layers.

```python
import numpy as np

from rebco_ai.conductors.sheet import Stabilised
from rebco_ai.conductors.tape import Tape
from rebco_ai.materials import thermal
from rebco_ai.materials.critical_current import KcConst

law = Stabilised(KcConst(3.0e4), 30.0, 40e-6, 100.0, 20.0)  # Kc 30 kA/m, n 30, 40 um of copper (RRR 100) at 20 K
tape = Tape(law, thermal.Layup([(40e-6, thermal.Copper(100.0))]), width=4e-3, name="example tape")
Kc = tape.critical(0.0, 0.0)  # A/m; the arguments are the field along the face and normal to it (T)
E, dE, share = tape.electric_field(np.array([0.5, 2.0]) * Kc, 0.0, 0.0)
```

`share` is 1 below Kc and falls as the copper takes over. A model takes the tape where it took a law:
`Sheet(a, b, tape, ...)`, `Model3D(mesh, tape)`, `Model3D(mesh, {region: tape})`; the numbers are the same to the
last bit. The quench models then need no thermal law beside the model: `Adiabatic(model, T0=20.0)`,
`Conduction.on_model(model, T0=20.0)`.

## A strand

`Strand(jc, diameter, cu_sc, filament_diameter, filament_twist, rrr, n, Ec, T)`: currents in A, only the size of
the field matters.

```python
from rebco_ai.conductors.strand import Strand
from rebco_ai.materials.lts import NbTi

jc = NbTi.published("lhc_outer", 2.3e9)  # Jc(5 T, 4.2 K) = 2.3e9 A/m2: a placeholder, the conductor's own in a study
strand = Strand(jc, diameter=0.825e-3, cu_sc=1.95, filament_diameter=6e-6, filament_twist=15e-3, rrr=150.0, n=40.0, T=1.9)
Ic = strand.critical(np.array([5.0, 8.0]))  # A at 5 and 8 T, at the strand's own temperature
E, dE, share = strand.electric_field(1.1 * Ic, np.array([5.0, 8.0]))
tau = strand.coupling_time(5.0)  # s: the interfilament time constant
filaments = strand.magnetisation()  # the hysteresis law (start, moment, commit) the strand model steps
```

`n=None` is the sharp law of ROXIE and LEDET: the superconductor carries up to Ic without a field, the copper the
rest. `Ec` is 1e-5 V/m for strand fits (1e-4 V/m for tapes); it belongs to the definition of the fit's Ic.
`Strand.of(coil.conductor[block])` makes the strand of one row of a ROXIE conductor table.

## A Rutherford cable

`Rutherford(strand, strands, twist_pitch, Rc, Ra)`: the strand's answers for the cable's current, shared equally,
and the network of contacts between the strands.

```python
from rebco_ai.conductors.strand_cables import Rutherford

cable = Rutherford(strand, 36, twist_pitch=0.1, Rc=20e-6, Ra=10e-6)
Ic_cable = cable.critical(np.array([5.0, 8.0]))  # 36 times the strand's
T = cable.network()  # (36, 36), S m: the strand currents driven by dA/dt are -T dA/dt
```

A coil read from a ROXIE file keeps one conductor per block; `coil.with_cable(twist_pitch=0.1, Rc=20e-6, Ra=10e-6)`
stores the cable's own numbers there, and `coil.dynamics(...)` reads them (an argument of `dynamics` overrides).
**The n-value a cable reports is its strand's** (`cable.n_of`): a measured cable n is lower and overestimates field
drift.

## Tapes on a 3D path: stack, Roebel, T^2, helical, meander

Each holds its mesh, the conductor of every mesh region, which tapes touch, and the contact's resistance times area
(`contact=`, ohm m2; `None`: insulated).

```python
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape_cables import Roebel

rebco = Tape(PowerLaw(KcConst(3.0e4), 30.0), width=2e-3)
roebel = Roebel(rebco, N=5, contact=1e-10, nu=4)  # five strands, 1e-10 ohm m2 between strands that touch
model = roebel.model(images=1)  # Model3D with the cable's laws, contacts and one period to either side
pairs = [a + b for a, b in roebel.touching]  # the neighbours round the loop of slots
```

With a contact the tapes are joined at the cable's ends (one voltage per period), so `currents=` has one entry for
the cable; insulated, every tape has its own. The generators (`roebel_cable`, `stack_cable`, `helical_layers`, ...)
return the bare mesh and stay available.

## In a coil's cross-section

A coil in the plane is its turns and a conductor per block (`coils.CrossSection`, since 0.122.36); `model()` asks each
conductor what it is there. A `Stack` without a period is a cross-section only: its tapes are lines across the
turn, each carrying its share, or sharing the turn's current with `parallel="all"`.

```python
import numpy as np
from rebco_ai.coils import CableEnvelope, CrossSection, Turn
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.materials.critical_current import KcConst

wide = Tape(PowerLaw(KcConst(3.0e4), n=30.0), width=4e-3)
stack = Stack(wide, 5, 76e-6)                      # five tapes 76 um apart; no period L: a cross-section only
outline = CableEnvelope(4e-3, 5 * 76e-6, 5 * 76e-6)  # 4 mm along the tapes, 0.38 mm across the stack
turns = [Turn(outline, 10e-3 + k * 1e-3, 1e-3, np.pi / 2) for k in range(3)]  # upright, in x > 0 and y > 0
coil = CrossSection.symmetric(turns, {0: 200.0}, {0: (5, 1)}, {0: stack}, symmetry=(-1, 1))  # a dipole: odd about x = 0
plane = coil.model(ne=10)                          # Model2D: 15 lines of sheet, the other three quarters as images
out = plane.run(lambda t: np.array([2.0 * t]), 50.0, dt_max=10.0, record=[50.0])
print(len(plane.sheets), out[-1]["Q"])             # lines, and the loss per metre of the quarter's turns (J/m)
```

The current of `run` is the coil's (A): one circuit, and a block whose `current` is half the largest carries half.
A contact resistance between the tapes is refused here: per unit length only its two limits exist.

## A normal conductor

A tape without superconductor is `Tape(Ohmic(R))` with R the sheet resistance in ohm; a copper winding beside a coil
is `conductors.rutherford.copper_wire(name, width, thickness)`. Both answer the same questions (`share` is 0,
`critical` is 0).

```python
from rebco_ai.conductors.sheet import Ohmic

shim = Tape(Ohmic(2e-6), width=4e-3)
E, dE, share = shim.electric_field(np.array([1.0e3]), 0.0, 0.0)  # E = R K, nothing in a superconductor
```

## A cable type that is not here

Further types are additions beside these, with no change to a model:

- A cable of tapes resolved in 3D: a mesh generator, the role of each mesh region and the list of tapes that touch,
  given to `TapeCable(mesh, info, tape, roles, touching, contact=, gap=)`.
- A cable of round strands (a rope, a cable in a conduit): a subclass of `StrandCable` with its own `network()`.

`docs/dev/CONDUCTOR_INTERFACE.md`, section 5, has the recipe and what is not built yet.
