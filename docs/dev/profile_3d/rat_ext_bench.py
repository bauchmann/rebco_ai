"""The MLFMM far field's product through the pipe and through the in-process extension (audit R6, D34 point 4).

    python with_rat.py ARCHIVE --ext ext/rat python rat_ext_bench.py [n=1e5,1e6] [img=1,7] [prec=fp32] [device=gpu] [reps=5]

Points on a jittered lattice in a slab (spacing h, jitter 0.3 h, so the closest pair is about 0.4 h and F2's
scale is 1), Q (N, 3) random. img=7: periodic images -3..3 along z (``periodic_images(L, 3)``), the SCSC case.
Per case and backend: set-up, the product as ``apply`` sees it (wall, mean of reps after one warm-up), RAT's own
share of it as each side reports it, and the two backends' difference. Writes rat_ext_bench.json to $REBCO_OUT.
"""

import json
import os
import sys
import time

import numpy as np
import psutil

from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.linalg.mlfmm import MlfmmPointOperator

opt = dict(a.split("=", 1) for a in sys.argv[1:])
NS = [int(float(x)) for x in opt.get("n", "1e5,1e6").split(",")]
IMG = [int(x) for x in opt.get("img", "1,7").split(",")]
PREC, DEVICE, REPS = opt.get("prec", "fp32"), opt.get("device", "gpu"), int(opt.get("reps", 5))


def lattice(n, rng):
    """n points in a slab 4 x 4 x 1 (in lattice spacings h = 1 mm): a jittered grid."""
    k = int(np.ceil((n / 16) ** (1 / 3)))
    g = np.stack(np.meshgrid(np.arange(4 * k), np.arange(4 * k), np.arange(k), indexing="ij"), -1).reshape(-1, 3)[:n]
    return (g + rng.uniform(-0.3, 0.3, g.shape)) * 1e-3


def rss():
    return psutil.Process().memory_info().rss / 2**20


rows = []
for n in NS:
    rng = np.random.default_rng(1)
    X = lattice(n, rng)
    L = 1.2 * (np.ptp(X[:, 2]) + 1e-3)
    Q = rng.standard_normal((n, 3))
    for nimg in IMG:
        imgs = None if nimg == 1 else periodic_images(L, (nimg - 1) // 2, axis=2)
        assert imgs is None or len(imgs) == nimg
        out = {}
        for backend in ("pipe", "ext"):
            r0 = rss()
            t0 = time.perf_counter()
            op = MlfmmPointOperator(X, imgs, device=DEVICE, num_exp=6, prec=PREC, backend=backend)
            t_setup = time.perf_counter() - t0
            Y = op.apply(Q)
            ts = []
            for _ in range(REPS):
                t1 = time.perf_counter()
                Y = op.apply(Q)
                ts.append(time.perf_counter() - t1)
            info = op.info()
            r1 = rss()
            op.close()
            st = info["rat"]
            rat_s = st.get("rat_product_s", st.get("serve_product_s"))
            row = dict(n=n, images=nimg, sources=info["sources"], backend=backend, prec=PREC, device=DEVICE, scale=info["scale"],
                       setup_s=round(t_setup, 3), product_s=round(float(np.mean(ts)), 4), product_min_s=round(float(np.min(ts)), 4),
                       rat_s=None if rat_s is None else round(float(rat_s), 4), python_rss_rise_mb=round(r1 - r0, 1), rat=st)  # fmt: skip
            out[backend] = Y
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "rat"}), flush=True)
        d = float(np.max(np.linalg.norm(out["ext"] - out["pipe"], axis=1)) / np.max(np.linalg.norm(out["pipe"], axis=1)))
        rows[-1]["diff_to_pipe"] = d
        p, e = rows[-2], rows[-1]
        print(f"n={n:.0e} img={nimg}: product pipe {p['product_s']:.4f} s, ext {e['product_s']:.4f} s, x{p['product_s'] / e['product_s']:.2f}; "
              f"set-up {p['setup_s']:.2f} / {e['setup_s']:.2f} s; RAT's own {p['rat_s']} / {e['rat_s']} s; |ext - pipe| / max {d:.1e}", flush=True)  # fmt: skip

if os.environ.get("REBCO_OUT"):
    with open(os.path.join(os.environ["REBCO_OUT"], "rat_ext_bench.json"), "w") as f:
        json.dump(rows, f, indent=1)
