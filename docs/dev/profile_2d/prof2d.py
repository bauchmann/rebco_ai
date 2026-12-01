"""Profile the old sc2d on a reference case. usage: prof2d.py psi|hts14 [key=value ...]"""
import sys, os, time, json, cProfile, pstats, io, resource, platform
ROOT = os.environ["REBCO_RESEARCH_CODE"]  # the checkout of the research code (not public)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "striation"))
import numpy as np
case = sys.argv[1]; p = dict(a.split("=", 1) for a in sys.argv[2:])
out = p.pop("out", f"/private/tmp/claude-501/prof/{case}")
pr = cProfile.Profile()
t0 = time.time()
if case == "psi":
    from sc2d.models import psi_stack
    pr.enable()
    r = psi_stack.run(verbose=False, dt=float(p.get("dt", 1.0)), circuit=p.get("circuit", "INS"), Ipk=500.0,
                      ne=int(p.get("ne", 200)), grade=0.78)
    pr.disable()
    m = r["model"]; res = dict(Q=r["Q"])
else:
    from sc2d.models import hts14
    if "compress" in p:
        import functools
        hts14.Model2D = functools.partial(hts14.Model2D, compress=dict(tol=float(p["compress"])))
    m = hts14.build(n_lines=int(p.get("n_lines", 3)), ne=int(p.get("ne", 20)), grade=0.78,
                    circuit=p.get("circuit", "parallel"), h_hole=4e-3, h_outer=16e-3, verbose=True)
    if p.get("ramp") == "first":
        tr = np.array([[0, 0], [1334.0, 27485.0], [1934.0, 27485.0]]); rec = [1334.0, 1934.0]
    else:
        t_end = float(p.get("t_end", 100.0)); tr = np.array([[0, 0], [t_end, 20.6 * t_end]]); rec = [t_end]
    cur = lambda t: np.array([np.interp(t, tr[:, 0], tr[:, 1])])
    pr.enable()
    o = m.run(cur, tr[-1, 0], breakpoints=list(tr[:, 0]), record=rec, dt_max=10.0, dt_plateau=(10.0, 1.0),
              kappa_iters=3, verbose=False, scheme="euler")
    pr.disable()
    C = o[-1]["C"]; res = dict(Q=[r["Q"] for r in o], B1=C[0].real, b3=1e4 * C[2].real / C[0].real)
wall = time.time() - t0
s = io.StringIO(); st = pstats.Stats(pr, stream=s); st.sort_stats("tottime").print_stats(22)
s2 = io.StringIO(); pstats.Stats(pr, stream=s2).sort_stats("cumulative").print_stats(30)
info = dict(case=case, params=p, wall_s=wall, setup_s=getattr(m, "setup_s", None), N=m.N, Ne=m.Ne,
            n_factor=getattr(m, "n_factor", 0), n_gmres=getattr(m, "n_gmres", 0),
            peak_rss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6), machine=platform.machine(),
            numba_threads=os.environ.get("NUMBA_NUM_THREADS"), veclib_threads=os.environ.get("VECLIB_MAXIMUM_THREADS"), **res)
json.dump(info, open(out + ".json", "w"), indent=1)
open(out + "_tottime.txt", "w").write(s.getvalue()); open(out + "_cum.txt", "w").write(s2.getvalue())
print(json.dumps(info, indent=1)); print(s.getvalue()[:6000])
