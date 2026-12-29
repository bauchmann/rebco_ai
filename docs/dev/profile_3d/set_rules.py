"""Run a profile driver with one rule of the solvers switched from outside, and print the solvers' counters at
the end: the measurements that docs/dev/REORGANISATION.md leaves to production size.

    python set_rules.py "Model3D:_kept.when=lazy;HeatModel:_kept.judge_new=True;Model2D.run:lte={...}" driver.py [its arguments]

Class:path=value sets an attribute on every instance after its construction (value: a Python literal).
Class.method:key=value adds a keyword to every call of the method that does not give it. An empty first argument
changes nothing (the baseline)."""

import ast
import atexit
import importlib
import runpy
import sys
import time

WHERE = dict(Model2D="rebco_ai.em2d.model", Model3D="rebco_ai.em3d.model", HeatModel="rebco_ai.thermal.fem", StriatedSheet="rebco_ai.em3d.striated",
             VolumeModel="rebco_ai.em3d.volume")
made, hmats, t0 = [], [], time.perf_counter()


def literal(v):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def after_init(cls, sets):
    orig = cls.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        made.append(self)
        for path, val in sets:
            obj, *rest = self, *path.split(".")
            for h in rest[:-1]:
                obj = obj[h] if isinstance(obj, dict) else getattr(obj, h)
            if isinstance(obj, dict):
                if rest[-1] not in obj:
                    raise KeyError(f"{cls.__name__}: no key {path}")
                obj[rest[-1]] = val
            else:
                if not hasattr(obj, rest[-1]):
                    raise AttributeError(f"{cls.__name__}: no attribute {path}")
                setattr(obj, rest[-1], val)
            print(f"[set_rules] {cls.__name__}.{path} = {val!r}", flush=True)

    cls.__init__ = init


def with_keywords(cls, name, kws):
    orig = getattr(cls, name)

    def call(self, *a, **k):
        for key, val in kws:
            if key not in k:
                k[key] = val
                print(f"[set_rules] {cls.__name__}.{name}({key}={val!r})", flush=True)
        return orig(self, *a, **k)

    setattr(cls, name, call)


def report():
    for obj in made:
        st = getattr(obj, "stats", None)
        if isinstance(st, dict):
            keep = {k: v for k, v in st.items() if isinstance(v, (int, float))}
            print(f"[set_rules] {type(obj).__name__} stats {keep}", flush=True)
        for nm in ("_kept", "_kept_dense"):
            kp = getattr(obj, nm, None)
            if kp is not None:
                print(f"[set_rules] {type(obj).__name__}.{nm}: built {getattr(kp, 'built', None)} continued {getattr(kp, 'continued', None)} failed {getattr(kp, 'failed', None)} "
                      f"when {kp.when} gate {kp.gate} drift {kp.drift} refresh {kp.refresh} judge_new {kp.judge_new}", flush=True)
        for nm in ("nsteps", "nrej"):
            if hasattr(obj, nm):
                print(f"[set_rules] {type(obj).__name__}.{nm} = {getattr(obj, nm)}", flush=True)
    for h in hmats:
        if not hasattr(h, "nlr"):
            continue
        rk = getattr(h, "ranks", None)
        rk = None if rk is None else __import__("numpy").asarray(rk)
        print(f"[set_rules] {type(h).__name__} N {getattr(h, 'shape', ('?',))[0]} low-rank blocks {h.nlr} stored blocks {getattr(h, 'ndn', None)} "
              f"exact far {getattr(h, 'n_exact_far', None)} mean rank {(float(rk.mean()) if rk is not None and len(rk) else 0.0):.2f} max rank {getattr(h, 'kmax', None)} "
              f"MB {getattr(h, 'nbytes', 0) / 1e6:.1f} setup {getattr(h, 't_setup', float('nan')):.1f} s", flush=True)
    print(f"[set_rules] wall {time.perf_counter() - t0:.1f} s", flush=True)


spec, driver, rest = ("" if sys.argv[1] in ("-", "none") else sys.argv[1]), sys.argv[2], sys.argv[3:]
by_class, by_call = {}, {}
for item in filter(None, (s.strip() for s in spec.split(";"))):
    target, setting = item.split(":", 1)
    key, val = setting.split("=", 1)
    if target == "env":  # env:NAME=value: an environment variable (the switches of linalg.aca and linalg.hmat)
        import os

        os.environ[key] = val
        print(f"[set_rules] env {key} = {val}", flush=True)
        continue
    if "." in target:
        by_call.setdefault(tuple(target.split(".")), []).append((key, literal(val)))
    else:
        by_class.setdefault(target, []).append((key, literal(val)))
for name in set(WHERE) | set(by_class):
    cls = getattr(importlib.import_module(WHERE[name]), name)
    after_init(cls, by_class.get(name, []))
for (name, method), kws in by_call.items():
    with_keywords(getattr(importlib.import_module(WHERE[name]), name), method, kws)
for mod, name in (("rebco_ai.linalg.hmat_point", "PointHMatrix"), ("rebco_ai.linalg.hmat", "KernelHMatrix"), ("rebco_ai.em3d.iron_bem", "BEMHMatrix")):
    cls = getattr(importlib.import_module(mod), name)

    def wrap(cls=cls, orig=cls.__init__):
        def init(self, *a, **k):
            orig(self, *a, **k)
            hmats.append(self)

        cls.__init__ = init

    wrap()
atexit.register(report)
sys.argv = [driver, *rest]
runpy.run_path(driver, run_name="__main__")
