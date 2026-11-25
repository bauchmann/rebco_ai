"""Wall time and work counters of the PSI stack benchmark on both linear-solver paths (docs/dev/PERFORMANCE.md).

    python time_psi.py CASE [krylov|direct] [key=value ...]     key: a field of Model2D.krylov

CASE: E1, E2, E3, E3NI (100 elements per tape), E1_200, E1_400 (two cycles), E1_800 (one cycle).
"""

import sys
import time
import warnings

from rebco_ai.benchmarks import psi_stack

CASES = dict(E1=dict(), E2=dict(circuit="NI"), E3=dict(psi_stack.COMSOL), E3NI=dict(psi_stack.COMSOL, circuit="NI"),
             E1_200=dict(ne=200), E1_400=dict(ne=400), E1_800=dict(ne=800, ncycles=1))  # fmt: skip

case = sys.argv[1]
linear = sys.argv[2] if len(sys.argv) > 2 else "krylov"
settings = {k: float(v) for k, v in (a.split("=") for a in sys.argv[3:])}
build0 = psi_stack.build


def build(**over):
    m, p = build0(**over)
    m.linear = linear
    m.krylov.update(settings)
    return m, p


psi_stack.build = build
warnings.simplefilter("ignore")
t0 = time.time()
r = psi_stack.run(**CASES[case])
m = r["model"]
print(f"{case} {linear} {settings or ''}: wall {time.time() - t0:.2f} s, N {m.N}, steps {m.nsteps}, rejected {m.nrej}, "
      f"Q {r['Q']!r}, Qtr {r['Qtr']!r}")  # fmt: skip
print("   ", m.stats)
