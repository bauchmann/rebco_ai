"""The equal-accuracy table of rat_vs_hmat.py's results.

    python rvh_table.py RESULTS_DIR [targets=1e-3,1e-5] [jobs=rvh_,rvhrat_]

Reads every rat_vs_hmat_*.jsonl below RESULTS_DIR. For each geometry, size, target accuracy and column (H-matrix
CPU, H-matrix GPU, RAT CPU, RAT GPU fp32, RAT GPU fp64), it picks, among the configurations whose measured e_max
reaches the target, the cheapest: the loosest tolerance for the H-matrix; for RAT the lowest num_exp in each
interaction list, then the faster of the two lists. jobs= restricts the job directories read (by name), so that
one table holds one node type. It prints a Markdown table: setup s / product ms / memory GB, and the e_max
reached. A missing entry means no
configuration reached the target: '--' (none tried) or 'floor e' (the best e_max seen).
"""

import glob
import json
import os
import sys

root = sys.argv[1]
opt = dict(a.split("=", 1) for a in sys.argv[2:])
targets = [float(t) for t in opt.get("targets", "1e-3,1e-5").split(",")]
jobs = opt.get("jobs", "rvh_,rvhrat_").split(",")

rows, info = [], {}
for f in sorted(glob.glob(os.path.join(root, "**", "rat_vs_hmat_*.jsonl"), recursive=True)):
    if not any("_" + j in os.path.basename(os.path.dirname(f)) for j in jobs):
        continue
    with open(f) as fh:
        lines = fh.readlines()
    for ln in lines:
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        r["_file"] = f
        if r.get("kind") == "info":
            info[(r["geom"], r["n"])] = r
        elif "code" in r and "err_max" in r:
            rows.append(r)


def column(r):
    if r["code"] == "hmat":
        return "H-matrix " + r["device"].upper()
    return "RAT CPU" if r["device"] == "cpu" else "RAT GPU " + r["build"]


def mem_gb(r):
    """Peak host RSS on the CPU columns, the GPU's own use (nvidia-smi, polled; it includes the ~0.5 GB CUDA
    context) on the GPU columns. A RAT GPU run shorter than the poll interval shows none: 'n/a'."""
    if r["device"] == "cpu":
        return f"{r['peak_rss_mb'] / 1e3:.2f}"
    g = r.get("gpu_used_mb")
    return f"{g / 1e3:.2f}" if g and g > 100 else "n/a"


def label(r):
    return f"tol {r['tol']:g}" if r["code"] == "hmat" else f"p={r['num_exp']}{' L' if r.get('large_ilist') == 1 else ''}"


cols = ["H-matrix CPU", "H-matrix GPU", "RAT CPU", "RAT GPU fp32", "RAT GPU fp64"]
sizes = sorted({(r["geom"], r["n"]) for r in rows})
# the same size submitted twice (a rerun of one half): keep the newest result of each configuration
seen = {}
for r in rows:
    key = (r["geom"], r["n"], column(r), r.get("tol"), r.get("num_exp"), r.get("large_ilist"))
    seen[key] = r
rows = list(seen.values())

for t in targets:
    print(f"\n### e_max <= {t:g}: setup s / product ms / memory GB (e_max reached, configuration)\n")
    print("| geometry | N | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for g, n in sizes:
        cells = []
        for c in cols:
            cand = [r for r in rows if r["geom"] == g and r["n"] == n and column(r) == c]
            ok = [r for r in cand if r["err_max"] <= t]
            if ok:
                if c.startswith("H-matrix"):
                    b = max(ok, key=lambda r: r["tol"])
                else:
                    first = [min((r for r in ok if r.get("large_ilist") == li), key=lambda r: r["num_exp"]) for li in {r.get("large_ilist") for r in ok}]
                    b = min(first, key=lambda r: r["product_s"])
                cells.append(f"{b['setup_s']:.1f} / {1e3 * b['product_s']:.0f} / {mem_gb(b)} ({b['err_max']:.1e}, {label(b)})")
            elif cand:
                cells.append(f"floor {min(r['err_max'] for r in cand):.1e}")
            else:
                cells.append("--")
        print(f"| {g} | {n} | " + " | ".join(cells) + " |")

print("\nNodes:")
for (g, n), r in sorted(info.items()):
    print(f"- {g} {n}: {r.get('host')} {r.get('cpu_model')} {r.get('cpus')} threads, {r.get('gpu', '')[:40]}")
