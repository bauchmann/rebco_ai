"""A whole 2D compressed run (``time_compress.py``) with the H-matrix product kernel as it was or as it is, and
the time spent in the products. PERFORMANCE.md "H-matrix product kernel".

    python bench_2d_kernel.py kernel=old|new [threads=N] lines=5 ne=40 T=100 pc=hlu

kernel=old puts the kernel of 31dcda3 (``bench_hmat_kernel._old_*``, which must sit next to this file) in place of
``linalg.hmat._matvec_serial`` / ``_matvec_threads``; ``threads`` is passed on to ``time_compress.py`` (absent:
the new default). Prints the product time and count after the run's own lines.
"""

import os
import runpy
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

from rebco_ai.linalg import hmat

opt = dict(a.split("=", 1) for a in sys.argv[1:])
kernel = opt.pop("kernel", "new")
if kernel == "old":
    import bench_hmat_kernel as bk

    hmat._matvec_serial, hmat._matvec_threads = bk._old_matvec_serial, bk._old_matvec_threads
_product, book = hmat.product, dict(s=0.0, n=0)


def timed_product(args, entries, threads):
    t = time.perf_counter()
    y = _product(args, entries, threads)
    book["s"] += time.perf_counter() - t
    book["n"] += 1
    return y


hmat.product = timed_product
sys.argv = [os.path.join(here, "time_compress.py"), *(f"{k}={v}" for k, v in opt.items())]
runpy.run_path(sys.argv[0], run_name="__main__")
print(f"    kernel {kernel}, threads {opt.get('threads', 'default')}: H-matrix products: {book['n']} in {book['s']:.2f} s", flush=True)
