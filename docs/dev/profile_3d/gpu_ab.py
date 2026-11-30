"""Several variants of one profile script, one after the other in the same job (the same node), each under ``where.py``:

    python gpu_ab.py scsc.py ac B=0.05 device=gpu -- resident=0 -- resident=1

runs ``where.py scsc.py ac B=0.05 device=gpu resident=0``, then the same with ``resident=1``. An empty variant
(``-- --``) runs the arguments as given. So that an A/B of two paths is not also an A/B of two machines.
"""

import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
cut = [i for i, a in enumerate(args) if a == "--"]
base = args[: cut[0]] if cut else args
variants = [args[a + 1 : b] for a, b in zip(cut, [*cut[1:], len(args)], strict=True)] or [[]]
for var in variants:
    cmd = [sys.executable, os.path.join(here, "where.py"), *base, *var]
    print(f"\n===== {' '.join(base + var)}", flush=True)
    t0 = time.perf_counter()
    rc = subprocess.run(cmd, check=False).returncode
    print(f"===== exit {rc}, {time.perf_counter() - t0:.1f} s", flush=True)
