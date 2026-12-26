"""AC loss of one REBCO tape in a perpendicular field of 50 mT amplitude at 50 Hz (2D, per metre of tape).

Run it: ``python examples/quickstart_2d.py``. A few seconds. It writes the run report ``runs/quickstart_2d.html``
and prints the loss per cycle beside Brandt's formula for a thin strip in the critical state.
"""

import numpy as np

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.post.report import RunReport

MU0 = 4e-7 * np.pi
w, Ic, n = 4e-3, 400.0, 30.0  # tape width (m), critical current (A), power-law exponent
Ba, f = 0.05, 50.0  # field amplitude (T) and frequency (Hz)

law = PowerLaw(KcConst(Ic / w), n)  # sheet law: critical sheet current density Kc (A/m) and n
tape = Sheet((-w / 2, 0.0), (w / 2, 0.0), law, group=0, ne=80, grade=0.7)  # a line from p1 to p2, 80 elements
model = Model2D([tape], groups=[dict(circuit=0, weight=1.0)])
model.Bext = lambda t: (0.0, Ba * np.sin(2 * np.pi * f * t))  # uniform applied field (Bx, By) in T

T = 1.0 / f
no_current = lambda t: np.array([0.0])  # the transport current per circuit (A): none here
with RunReport("quickstart_2d", purpose="AC loss of one tape, 50 mT at 50 Hz", path="runs/quickstart_2d.html") as rep:
    # two cycles on a uniform grid of 200 steps per cycle; the first cycle starts from a virgin tape, so the loss
    # per cycle is the SECOND cycle's: the difference of the trapezoid book Qtr (J/m) between t = T and t = 2 T
    out = model.run(no_current, t_end=2 * T, record=[T, 2 * T], dt_max=T / 200, dt_plateau=(T / 200, 1.0), dt_corner=False, report=rep)
    Q = out[-1]["Qtr"] - out[-2]["Qtr"]
    rep.add_scalar("loss per cycle", Q, "J/m")

# Brandt and Indenbom's strip in the critical state (n -> infinity), for comparison
Bc = MU0 * Ic / w / np.pi
x = Ba / Bc
Q_brandt = 4 * MU0 * (w / 2) ** 2 * (Ic / w) * (Ba / MU0) * (2 / x * np.log(np.cosh(x)) - np.tanh(x))
print(f"loss per cycle {Q:.4e} J/m (power {Q * f:.3f} W/m); Brandt's critical-state strip {Q_brandt:.4e} J/m")
