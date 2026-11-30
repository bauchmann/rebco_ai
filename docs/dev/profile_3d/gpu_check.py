"""The GPU cases of ``tests/unit/test_device_resident.py`` in a GPU job, whose environment has no pytest:

    python gpu_check.py test_device_resident.py

runs every test of that file whose parameter is "gpu" (and the others), with a small stand-in for the parts of
pytest the file uses, and exits non-zero if one fails.
"""

import math
import sys
import traceback
import types


class _Approx:
    def __init__(self, v, rel=1e-6, abs=0.0):
        self.v, self.rel, self.abs = v, rel, abs

    def __eq__(self, o):
        return math.isclose(o, self.v, rel_tol=self.rel, abs_tol=self.abs)


class _Skip(Exception):
    pass


def _skip(msg=""):
    raise _Skip(msg)


class _Mark:
    def __getattr__(self, name):
        if name == "parametrize":
            def par(arg, vals):
                def deco(f):
                    f._params = (arg, vals)
                    return f
                return deco

            return par
        return lambda f=None: f


pt = types.ModuleType("pytest")
pt.approx, pt.skip, pt.mark = _Approx, _skip, _Mark()
pt.param = lambda v, marks=None: v
sys.modules["pytest"] = pt

ns = {"__name__": "gpu_tests"}
exec(compile(open(sys.argv[1]).read(), sys.argv[1], "exec"), ns)  # noqa: S102, SIM115
fails = 0
for name, f in list(ns.items()):
    if not (name.startswith("test_") and callable(f)):
        continue
    arg, vals = getattr(f, "_params", (None, [None]))
    for v in vals:
        label = f"{name}[{v}]" if arg else name
        try:
            f(**({arg: v} if arg else {}))
            print(f"PASS {label}", flush=True)
        except _Skip as e:
            print(f"SKIP {label}: {e}", flush=True)
        except Exception:  # noqa: BLE001
            fails += 1
            print(f"FAIL {label}\n{traceback.format_exc()}", flush=True)
sys.exit(1 if fails else 0)
