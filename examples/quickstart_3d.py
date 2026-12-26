"""A piece of REBCO tape, 4 mm x 12 mm, in a perpendicular field ramped to 50 mT and back (3D thin sheet).

Run it: ``python examples/quickstart_3d.py``. A few seconds. It writes the run report ``runs/quickstart_3d.html``
and prints the loss, the magnetic moment at the peak and the largest sheet current density.
"""

import numpy as np

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.em3d.mesh import graded_nodes
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.post.report import RunReport

w, length, Kc, n = 4e-3, 12e-3, 1e5, 30.0  # width and length (m), critical sheet current density (A/m), exponent
Bp, t_ramp = 0.05, 1.0  # peak field (T) and ramp time (s)

# nodes across the width, graded towards the two edges where the current fronts are (cells from w / 64, growing by
# 1.4 per cell), and uniform along the length. A uniform mesh across loses up to 25 % of a partial-penetration loss.
xe = graded_nodes(w, w / 64, 1.4) - w / 2
mesh = rect_mesh(xe, np.linspace(-length / 2, length / 2, 37))
model = Model3D(mesh, PowerLaw(KcConst(Kc), n))  # the same sheet laws as in 2D
field = lambda t: np.array([0.0, 0.0, Bp * (1.0 - abs(t / t_ramp - 1.0))])  # uniform applied field (Bx, By, Bz) in T

with RunReport("quickstart_3d", purpose="a tape piece in a field ramped up and down", path="runs/quickstart_3d.html") as rep:
    # breakpoints are the corners of the excitation; record times are where a record is returned; steps are dt_max
    out = model.run(field, t_end=2 * t_ramp, breakpoints=[t_ramp], record=[t_ramp, 2 * t_ramp], dt_max=t_ramp / 20, report=rep)
    peak, end = out[-2], out[-1]
    rep.add_scalar("loss of the cycle", end["Qtr"], "J")

print(f"loss {end['Qtr']:.4e} J; moment at the peak {peak['m'][2]:.4e} A m^2; largest |K| at the peak {peak['K'].max():.3e} A/m (Kc {Kc:.0e})")
