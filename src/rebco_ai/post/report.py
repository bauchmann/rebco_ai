"""Run reports: one self-contained HTML file per computation (docs/user/DOCUMENTATION_STANDARD.md, DECISIONS D3).

The aim is that someone who was not there can understand the result and reproduce it from the file alone. The
file therefore carries, besides the plots: every input as it was used, the material laws with their sources and
ranges, the geometry, the code versions and git state, the machine, the run statistics, the input files and the
driver script themselves (embedded, downloadable from the page), and a machine-readable record of all of it.

    from rebco_ai.post.report import RunReport

    with RunReport("stack_ramp", purpose="AC loss of a 5-tape stack, 100 A/s", path="runs/stack_ramp.html") as rep:
        rep.add_inputs(dict(I_max=1000.0, ramp_rate=100.0))        # as USED, after defaults and conversions
        rep.attach_file("stack.geo")                              # embedded: the report does not point outside itself
        rep.add_geometry_2d({"tapes": segments}, params=dict(width=4e-3))
        rep.add_material(fit, role="REBCO critical current")
        rep.add_material(thermal.Copper(100), role="stabiliser", T=(4, 300))
        rep.add_excitation(t, {"I (A)": current})
        rep.add_solver_settings(dict(formulation="T-A thin sheet", rtol=1e-6))
        ...                                                       # the computation; rep.checkpoint() now and then
        rep.add_result("Loss", t, {"Q (J/m)": Q}, xlabel="t (s)")
        rep.add_data_file("runs/stack_ramp.npz")

The report is written when the block ends, ALSO if it ends with an exception (status FAILED, traceback
included), and at every ``checkpoint()``, so a run killed by a queue limit leaves what it had. Sections of the
standard that received nothing are shown as MISSING: an incomplete report says so itself.

``load(path)`` returns the machine-readable record of a report; ``extract_files(path, folder)`` writes the
embedded files back to disk.
"""

import base64
import datetime
import getpass
import hashlib
import html
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

SECTIONS = (
    ("identity", "1. Identity"),
    ("code", "2. Code"),
    ("geometry", "3. Geometry"),
    ("materials", "4. Conductor and materials"),
    ("excitation", "5. Excitation and boundary conditions"),
    ("solver", "6. Solver settings"),
    ("computation", "7. Computation"),
    ("results", "8. Results, first look"),
    ("data", "9. Data files"),
    ("reproduce", "How to reproduce"),
)
ENV_KEYS = ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "_CONDOR_JOB_AD")  # fmt: skip
EMBED_LIMIT = 20 * 1024 * 1024  # bytes per embedded file
COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#7f7f7f")


# ------------------------------------------------------------------------------------------------ capture
def _run(cmd, cwd=None):
    try:
        r = subprocess.run(cmd, check=False, cwd=cwd, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu_model():
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def machine():
    """Where the code runs: host, OS, CPU, memory, GPU, thread settings."""
    import psutil

    d = dict(host=socket.gethostname(), os=platform.platform(), arch=platform.machine(), cpu=_cpu_model(),
             cores_physical=psutil.cpu_count(logical=False), cores_logical=psutil.cpu_count(logical=True),
             memory_GB=round(psutil.virtual_memory().total / 2**30, 1))  # fmt: skip
    gpu = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    d["gpu"] = gpu.splitlines() if gpu else "none detected (nvidia-smi)"
    d["env"] = {k: os.environ[k] for k in ENV_KEYS if k in os.environ}
    try:
        import numba

        d["numba_threads"] = numba.get_num_threads()
        d["numba_threading_layer_default"] = numba.config.THREADING_LAYER
    except (ImportError, RuntimeError, AttributeError) as e:  # pragma: no cover
        d["numba_threads"] = f"unavailable: {e}"
    try:
        blas = np.__config__.show(mode="dicts")["Build Dependencies"]["blas"]
        d["blas"] = f"{blas.get('name')} {blas.get('version', '')}".strip()
    except (KeyError, TypeError, AttributeError):  # pragma: no cover
        d["blas"] = "unknown"
    return d


def git_state(folder, diff_limit=300_000):
    """Commit, branch, remote and dirtiness of the git checkout containing ``folder`` (None if there is none).
    A dirty tree's diff is included, since the commit alone would not reproduce the run."""
    top = _run(["git", "rev-parse", "--show-toplevel"], cwd=folder)
    if not top:
        return None
    status = _run(["git", "status", "--porcelain"], cwd=top)
    d = dict(root=top, commit=_run(["git", "rev-parse", "HEAD"], cwd=top), branch=_run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=top),
             remote=re.sub(r"//[^/@]*@", "//", _run(["git", "config", "--get", "remote.origin.url"], cwd=top)),
             commit_date=_run(["git", "log", "-1", "--format=%cI"], cwd=top), dirty=bool(status))  # fmt: skip
    if status:
        diff = _run(["git", "diff", "HEAD"], cwd=top)
        d["status"] = status.splitlines()
        d["diff"] = diff[:diff_limit] + ("\n... (truncated)" if len(diff) > diff_limit else "")
    return d


def packed_state():
    """What ``cluster.submit`` wrote beside the package it packed for a job (``_packed.json``): the version and the
    git state of the submitting checkout. None for an ordinary install or checkout."""
    f = Path(__file__).resolve().parent.with_name("_packed.json")  # beside the package, not beside this module
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def versions(extra=()):
    from importlib.metadata import PackageNotFoundError, version

    out = dict(python=sys.version.split()[0])
    for pkg in ("rebco_ai", "numpy", "scipy", "numba", "plotly", "psutil", *extra):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not installed"
    # A copy packed for a cluster job has no installed metadata and no git: what was packed says what runs.
    packed = packed_state()
    if packed is not None:
        out["rebco_ai"] = f"{packed.get('version', 'unknown')} (packed for a cluster job from commit {str(packed.get('commit', ''))[:12] or 'unknown'}{', with uncommitted changes' if packed.get('dirty') else ''})"
        return out
    # An editable install keeps the version it had when it was installed. The source tree says what actually ran.
    pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
    if pyproject.is_file():
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(), re.MULTILINE)
        if m and m.group(1) != out["rebco_ai"]:
            out["rebco_ai"] = f"{m.group(1)} (source tree; the installed metadata says {out['rebco_ai']}: editable install not refreshed)"
    return out


def _peak_rss_bytes():
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "to_plotly_json"):
        return o.to_plotly_json()
    return repr(o)


def _finite(o):
    """o with every float that is not finite replaced by None, containers and arrays walked, anything else
    turned into what JSON can hold by ``_jsonable`` and walked in turn. Strings are returned as they are."""
    if isinstance(o, str) or o is None or isinstance(o, (bool, int)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_finite(v) for v in o]
    if isinstance(o, np.ndarray):
        if o.dtype.kind == "f" and not np.isfinite(o).all():
            a = o.astype(object)
            a[~np.isfinite(o)] = None
            return a.tolist()
        return o.tolist() if o.dtype.kind in "fiub" else _finite(o.tolist())
    return _finite(_jsonable(o))


def _dumps(o):
    """JSON with null for NaN and the infinities, which JSON does not have. Until 0.115.0 this replaced the
    LETTERS "NaN" and "Infinity" in the finished text, and with them every note that mentions NaN and any
    base64 data in which the letters occur by chance (a plotly typed array of a few hundred thousand values)."""
    return json.dumps(_finite(o), allow_nan=False)


# ------------------------------------------------------------------------------------------------ the report
class RunReport:
    """Collects everything about one computation and writes it as one HTML file. See the module docstring."""

    def __init__(self, name, purpose, path=None, started_by=None, external_versions=None, script=None):
        self.name, self.purpose = str(name), str(purpose)
        self.path = Path(path) if path else Path(f"{self.name}.html")
        self.status = "RUNNING"
        self._t0, self._c0 = time.time(), time.process_time()
        self.rec = dict(schema="rebco_ai.post.report/1", name=self.name, purpose=self.purpose, status=self.status)
        self.rec["identity"] = dict(started=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                                    started_by=started_by or getpass.getuser(), machine=machine(),
                                    command=sys.argv, cwd=os.getcwd())  # fmt: skip
        pkg = Path(__file__).resolve().parents[1]
        script = Path(script) if script else (Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] and Path(sys.argv[0]).is_file() else None)
        git = git_state(pkg)
        if git is None and packed_state() is not None:  # a cluster job's packed copy: the submitting checkout's state
            ps = packed_state()
            git = {k: ps.get(k) for k in ("root", "commit", "branch", "remote", "commit_date")} | dict(dirty=bool(ps.get("dirty")), status=ps.get("status", []), diff=ps.get("diff", ""))
            git["root"] = f"{git['root']} (packed for a cluster job at {ps.get('packed', '?')}; this is the submitting checkout)"
        self.rec["code"] = dict(versions=versions(), external=dict(external_versions or {}), rebco_ai_git=git,
                                script=str(script) if script else None,
                                script_git=git_state(script.parent) if script else None)  # fmt: skip
        if self.rec["code"]["script_git"] and self.rec["code"]["rebco_ai_git"] and self.rec["code"]["script_git"]["root"] == self.rec["code"]["rebco_ai_git"]["root"]:
            self.rec["code"]["script_git"] = "same checkout as rebco_ai"
        self.rec.update(inputs={}, files=[], geometry=[], materials=[], excitation=[], solver={}, results=[], data=[],
                        counters={}, notes=[], warnings=[], computation={})  # fmt: skip
        self._figs = {}
        if script and script.suffix == ".py":
            self.attach_file(script, role="driver script")

    # ---------------------------------------------------------------- context manager
    def __enter__(self):
        self._old_showwarning = warnings.showwarning

        def show(message, category, filename, lineno, file=None, line=None):
            self.rec["warnings"].append(dict(category=category.__name__, message=str(message), where=f"{filename}:{lineno}"))
            self._old_showwarning(message, category, filename, lineno, file, line)

        warnings.showwarning = show
        return self

    def __exit__(self, etype, exc, tb):
        warnings.showwarning = self._old_showwarning
        if etype is None:
            self.status = "COMPLETED"
        else:
            self.status = "KILLED" if issubclass(etype, KeyboardInterrupt) else "FAILED"
            self.rec["failure"] = "".join(traceback.format_exception(etype, exc, tb))
        self.write()
        return False

    # ---------------------------------------------------------------- content
    def add_inputs(self, inputs, group="inputs"):
        """Inputs as they were USED (after defaults and unit conversion). Nested dicts are fine."""
        self.rec["inputs"].setdefault(group, {}).update(json.loads(_dumps(inputs)))

    def attach_file(self, path, role="input file"):
        """Embed a file in the report (input deck, mesh script, driver, small result file). It can be downloaded
        from the page and recovered with ``extract_files``; its checksum is recorded."""
        path = Path(path)
        size = path.stat().st_size
        if size > EMBED_LIMIT:
            raise ValueError(f"{path} is {size / 2**20:.0f} MB: too large to embed; record it with add_data_file()")
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        self.rec["files"] = [f for f in self.rec["files"] if f["name"] != path.name]
        self.rec["files"].append(dict(name=path.name, role=role, origin=str(path.resolve()), bytes=size, sha256=hashlib.sha256(raw).hexdigest(),
                                      text=text is not None, b64=base64.b64encode(raw).decode("ascii")))  # fmt: skip

    def add_geometry_2d(self, sheets=None, polygons=None, points=None, title="Cross-section", params=None, unit="m"):
        """Interactive view of a 2D model. ``sheets``: {label: array (n, 2, 2) of segments}; ``polygons``:
        {label: [array (m, 2), ...]}; ``points``: {label: array (n, 2)}. ``params``: what generated the geometry."""
        traces, stats, k = [], {}, 0
        for label, seg in (sheets or {}).items():
            seg = np.asarray(seg, float).reshape(-1, 2, 2)
            x = np.column_stack([seg[:, 0, 0], seg[:, 1, 0], np.full(len(seg), np.nan)]).ravel()
            y = np.column_stack([seg[:, 0, 1], seg[:, 1, 1], np.full(len(seg), np.nan)]).ravel()
            traces.append(dict(type="scattergl", mode="lines", x=x, y=y, name=label, line=dict(color=COLORS[k % 8], width=2)))
            L = np.hypot(seg[:, 1, 0] - seg[:, 0, 0], seg[:, 1, 1] - seg[:, 0, 1])
            stats[label] = dict(kind="sheet elements", count=len(seg), length_min=L.min(), length_median=float(np.median(L)), length_max=L.max(),
                                total_length=L.sum())  # fmt: skip
            k += 1
        for label, polys in (polygons or {}).items():
            x, y, n = [], [], 0
            for p in polys:
                p = np.asarray(p, float)
                x += [*p[:, 0], p[0, 0], None]
                y += [*p[:, 1], p[0, 1], None]
                n += 1
            traces.append(dict(type="scatter", mode="lines", fill="toself", x=x, y=y, name=label, line=dict(color=COLORS[k % 8], width=1), opacity=0.6))
            stats[label] = dict(kind="polygons", count=n)
            k += 1
        for label, p in (points or {}).items():
            p = np.asarray(p, float)
            traces.append(dict(type="scattergl", mode="markers", x=p[:, 0], y=p[:, 1], name=label, marker=dict(size=4, color=COLORS[k % 8])))
            stats[label] = dict(kind="points", count=len(p))
            k += 1
        layout = dict(xaxis=dict(title=f"x ({unit})", constrain="domain"), yaxis=dict(title=f"y ({unit})", scaleanchor="x", scaleratio=1, constrain="domain"),
                      height=640, legend=dict(orientation="v", x=1.02, y=1.0), margin=dict(l=70, r=20, t=30, b=55))  # to scale; legend beside, not below
        self.rec["geometry"].append(dict(title=title, params=json.loads(_dumps(params or {})), stats=json.loads(_dumps(stats)), fig=self._fig(traces, layout)))

    def add_mesh_3d(self, nodes, triangles, title="Mesh", params=None, unit="m"):
        """Interactive view of a triangulated surface mesh: nodes (n, 3), triangles (m, 3) of node indices."""
        nodes, tri = np.asarray(nodes, float), np.asarray(triangles, int)
        e = nodes[tri[:, [1, 2, 0]]] - nodes[tri]
        L = np.linalg.norm(e, axis=2)
        area = 0.5 * np.linalg.norm(np.cross(nodes[tri[:, 1]] - nodes[tri[:, 0]], nodes[tri[:, 2]] - nodes[tri[:, 0]]), axis=1)
        tr = [dict(type="mesh3d", x=nodes[:, 0], y=nodes[:, 1], z=nodes[:, 2], i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], color="#9ecae1", opacity=0.9, flatshading=True)]
        stats = dict(nodes=len(nodes), triangles=len(tri), edge_min=L.min(), edge_median=float(np.median(L)), edge_max=L.max(),
                     aspect_max=float((L.max(axis=1) / L.min(axis=1)).max()), area_total=area.sum())  # fmt: skip
        layout = dict(scene=dict(aspectmode="data", xaxis=dict(title=f"x ({unit})"), yaxis=dict(title=f"y ({unit})"), zaxis=dict(title=f"z ({unit})")), height=620)
        self.rec["geometry"].append(dict(title=title, params=json.loads(_dumps(params or {})), stats=json.loads(_dumps({"mesh": stats})), fig=self._fig(tr, layout)))

    def add_material(self, law, role, T=(4.0, 300.0), B=None, angles=(0.0, 15.0, 45.0, 90.0), fields=None, n=200):
        """Record a material law: its ``info()`` (parameters, source, validity) and plots over the range used.

        Critical-current fits (objects with ``ic(B, angle_from_surface)``) are plotted against field at the
        ``angles`` and against angle at the ``fields``, with n if the fit has one; ``B`` = (Bmin, Bmax) defaults
        to the fit's own range. Thermal laws (``k``, ``cv``) are plotted over ``T`` = (Tmin, Tmax), with the part
        outside the law's ``T_range`` marked. Anything else is recorded with its ``info()`` only.
        """
        info = law.info() if hasattr(law, "info") else dict(law=type(law).__name__)
        entry = dict(role=role, info=json.loads(_dumps(info)), figs=[], notes=[])
        if hasattr(law, "ic"):
            Bmax = float(B[1] if B else getattr(law, "Bmax", 8.0))
            Bmin = float(B[0] if B else getattr(law, "B_min", 0.0) if getattr(law, "Beps", 1.0) == 0.0 else 0.0)
            Bg = np.linspace(Bmin, Bmax, n)
            fields = fields or [b for b in (0.0, 0.5, 1.0, 3.0, 8.0, 19.0) if Bmin <= b <= Bmax]
            th = np.linspace(-90.0, 90.0, 361)
            tr = [dict(type="scatter", mode="lines", x=Bg, y=np.asarray(law.ic(Bg, a)), name=f"{a:g}° from the surface") for a in angles]
            entry["figs"].append(self._fig(tr, dict(title=f"Ic per width against field, T = {getattr(law, 'T', '?')} K", xaxis=dict(title="B (T)"),
                                                    yaxis=dict(title="Ic/w (A/cm)", type="log"), height=420)))  # fmt: skip
            tr = [dict(type="scatter", mode="lines", x=th, y=np.asarray(law.ic(np.full(th.shape, b), th)), name=f"{b:g} T") for b in fields]
            entry["figs"].append(self._fig(tr, dict(title="Ic per width against field angle", xaxis=dict(title="angle with the tape surface (deg)"),
                                                    yaxis=dict(title="Ic/w (A/cm)", type="log"), height=420)))  # fmt: skip
            if hasattr(law, "n_value"):
                tr = [dict(type="scatter", mode="lines", x=Bg, y=np.asarray(law.n_value(Bg, 90.0 - a)), name=f"{a:g}° from the surface") for a in angles]
                entry["figs"].append(self._fig(tr, dict(title="n-value against field", xaxis=dict(title="B (T)"), yaxis=dict(title="n"), height=380)))
            else:
                entry["notes"].append("This law has no n-value: n must be stated among the inputs.")
            entry["range_plotted"] = dict(B=[Bmin, Bmax], T=getattr(law, "T", None))
        elif hasattr(law, "cv") and hasattr(law, "k"):
            Tg = np.geomspace(max(T[0], 1.0), T[1], n)
            ok = np.asarray(law.in_range(Tg)) if hasattr(law, "in_range") else np.ones(n, bool)

            def split(y, name, color):
                y = np.asarray(y, float) * np.ones(n)
                return [dict(type="scatter", mode="lines", x=Tg, y=np.where(ok, y, np.nan), name=name, line=dict(color=color)),
                        dict(type="scatter", mode="lines", x=Tg, y=np.where(ok, np.nan, y), name=f"{name}, outside the law's range (held or continued)",
                             line=dict(color=color, dash="dot"))]  # fmt: skip

            from ..materials import MaterialRangeWarning

            for qty, f, unit in (("thermal conductivity k", law.k, "W/(m K)"), ("volumetric heat capacity cv", law.cv, "J/(m³ K)")):
                with warnings.catch_warnings():  # plotting the law over T is not the run using it; the dotted part says so
                    warnings.simplefilter("ignore", MaterialRangeWarning)
                    y = f(Tg)
                entry["figs"].append(self._fig(split(y, qty, COLORS[0]), dict(title=qty, xaxis=dict(title="T (K)", type="log"),
                                                                              yaxis=dict(title=unit, type="log"), height=380)))  # fmt: skip
            if hasattr(law, "rho"):
                entry["figs"].append(self._fig(split(law.rho(Tg), "electrical resistivity", COLORS[1]), dict(title="electrical resistivity", xaxis=dict(title="T (K)", type="log"),
                                                                                                           yaxis=dict(title="Ω m", type="log"), height=380)))  # fmt: skip
            entry["range_plotted"] = dict(T=[float(Tg[0]), float(Tg[-1])], law_T_range=list(getattr(law, "T_range", (None, None))))
            if not ok.all():
                entry["notes"].append(f"The range used ({Tg[0]:g}-{Tg[-1]:g} K) extends beyond the law's own range {getattr(law, 'T_range', '?')}: dotted parts are held or continued, not data.")
        elif hasattr(law, "along") or (getattr(law, "points", None) is not None and hasattr(law, "H_of_B")):
            # a B-H curve, or an anisotropic law's two (until 0.115.0 the 2D model added this figure to the results,
            # which it then cleared: the curve was never in a report)
            for lab, cv in ((" along the axis", law.along), (" across the axis", law.across)) if hasattr(law, "along") else (("", law),):
                if cv.points is not None:
                    Bp = np.linspace(0.0, max(2.5, 1.1 * cv.points[0][-1]), 300)
                    entry["figs"].append(self._fig([dict(type="scatter", mode="lines", x=cv.H_of_B(Bp), y=Bp, name="nu(B^2) interpolant"),
                                                    dict(type="scatter", mode="markers", x=cv.points[1], y=cv.points[0], name="given points")],
                                                   dict(title=f"B-H curve as interpolated{lab}", xaxis=dict(title="H (A/m)", type="log"), yaxis=dict(title="B (T)"), height=420)))  # fmt: skip
        self.rec["materials"].append(entry)

    def add_excitation(self, t, series, title="Excitation", xlabel="t (s)"):
        """Current, applied field, temperature... against time: ``series`` = {label with unit: values}."""
        tr = [dict(type="scatter", mode="lines", x=np.asarray(t), y=np.asarray(v), name=k) for k, v in series.items()]
        self.rec["excitation"].append(dict(title=title, fig=self._fig(tr, dict(title=title, xaxis=dict(title=xlabel), height=380)),
                                           summary={k: dict(min=float(np.nanmin(v)), max=float(np.nanmax(v))) for k, v in series.items()}))  # fmt: skip

    def add_solver_settings(self, settings):
        self.rec["solver"].update(json.loads(_dumps(settings)))

    def add_result(self, title, x, series, xlabel="", ylabel="", logx=False, logy=False, note=""):
        """A first-look result plot: ``series`` = {label: values against x}. The numbers go into the record too."""
        tr = [dict(type="scatter", mode="lines", x=np.asarray(x), y=np.asarray(v), name=k) for k, v in series.items()]
        lay = dict(title=title, xaxis=dict(title=xlabel, type="log" if logx else "linear"), yaxis=dict(title=ylabel, type="log" if logy else "linear"), height=420)
        self.rec["results"].append(dict(title=title, note=note, fig=self._fig(tr, lay)))

    def add_figure(self, title, fig, note=""):
        """Any plotly figure (a ``plotly.graph_objects.Figure`` or its dict) as a result."""
        d = json.loads(_dumps(fig))
        self.rec["results"].append(dict(title=title, note=note, fig=self._fig(d.get("data", []), d.get("layout", {}), d.get("frames"))))

    def add_scalar(self, name, value, unit=""):
        """A headline number of the result (loss per cycle, peak temperature...)."""
        self.rec.setdefault("scalars", []).append(dict(name=name, value=json.loads(_dumps(value)), unit=unit))

    def add_data_file(self, path, where=None, embed=False):
        """An output file the report summarises: name, size and checksum; ``where`` it is archived. Small files
        can be embedded as well (``embed=True``)."""
        path = Path(path)
        self.rec["data"].append(dict(name=path.name, bytes=path.stat().st_size, sha256=_sha256(path), location=where or str(path.resolve()), embedded=bool(embed)))
        if embed:
            self.attach_file(path, role="output data")

    def count(self, **counters):
        """Add to run counters: ``rep.count(steps=1, newton=4, gmres=37)``."""
        for k, v in counters.items():
            self.rec["counters"][k] = self.rec["counters"].get(k, 0) + v

    def note(self, text):
        self.rec["notes"].append(str(text))

    def checkpoint(self):
        """Write the report as it stands (status RUNNING). Call it from a long run so that a kill leaves a report."""
        self.write()

    # ---------------------------------------------------------------- output
    def _fig(self, traces, layout, frames=None):
        fid = f"fig{len(self._figs)}"
        lay = dict(margin=dict(l=70, r=20, t=50, b=55), template="plotly_white", legend=dict(orientation="h", y=-0.2))
        lay.update(layout)
        self._figs[fid] = dict(data=traces, layout=lay)
        if frames:
            self._figs[fid]["frames"] = frames
        return fid

    def _finish_record(self):
        self.rec["status"] = self.status
        wall, cpu = time.time() - self._t0, time.process_time() - self._c0
        self.rec["computation"] = dict(wall_s=round(wall, 3), cpu_s=round(cpu, 3), cpu_over_wall=round(cpu / wall, 2) if wall > 0 else None,
                                       peak_memory_MB=round(_peak_rss_bytes() / 2**20, 1), counters=self.rec["counters"],
                                       written=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))  # fmt: skip
        missing = [title for key, title in SECTIONS if key in ("geometry", "materials", "excitation", "solver", "results", "data") and not self.rec[key]]
        self.rec["missing_sections"] = missing

    def write(self, path=None):
        """Write the HTML file (atomically: a reader never sees half a report). Returns its path."""
        path = Path(path) if path else self.path
        self._finish_record()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(_render(self.rec, self._figs), encoding="utf-8")
        os.replace(tmp, path)
        return path


# ------------------------------------------------------------------------------------------------ reading back
_RECORD = re.compile(r'<script type="application/json" id="run-record">(.*?)</script>', re.DOTALL)


def load(path):
    """The machine-readable record of a report file: inputs, versions, machine, statistics, embedded files."""
    m = _RECORD.search(Path(path).read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"{path} is not a rebco_ai run report")
    return json.loads(m.group(1).replace("<\\/", "</"))


def extract_files(path, folder):
    """Write the files embedded in a report back to ``folder`` and verify their checksums. Returns the paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for f in load(path)["files"]:
        raw = base64.b64decode(f["b64"])
        if hashlib.sha256(raw).hexdigest() != f["sha256"]:
            raise ValueError(f"embedded file {f['name']} does not match its checksum")
        (folder / f["name"]).write_bytes(raw)
        out.append(folder / f["name"])
    return out


# ------------------------------------------------------------------------------------------------ rendering
_CSS = """
:root{--fg:#1b1f24;--mut:#5b6570;--line:#d9dee3;--bg:#fff;--soft:#f5f7f9;--acc:#0b5cad;--bad:#b3261e;--ok:#1a7f37;--warn:#9a6700}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;color:var(--fg);background:var(--bg)}
nav{position:fixed;top:0;left:0;bottom:0;width:250px;overflow:auto;background:var(--soft);border-right:1px solid var(--line);padding:18px 14px}
nav a{display:block;color:var(--fg);text-decoration:none;padding:4px 6px;border-radius:4px;font-size:14px}nav a:hover{background:#e6ebf0}
nav .miss{color:var(--bad)}main{margin-left:250px;padding:26px 38px 80px;max-width:1250px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:44px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--line)}h3{font-size:16px;margin:24px 0 8px}
.purpose{color:var(--mut);font-size:16px;margin:0 0 14px}.badge{display:inline-block;padding:2px 10px;border-radius:12px;color:#fff;font-weight:600;font-size:13px}
.COMPLETED{background:var(--ok)}.FAILED,.KILLED{background:var(--bad)}.RUNNING{background:var(--warn)}
table{border-collapse:collapse;margin:6px 0 14px;font-size:14px}td,th{border:1px solid var(--line);padding:4px 10px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600;white-space:nowrap}td.k{white-space:nowrap;color:var(--mut)}td.v{word-break:break-word;max-width:820px}
pre{background:var(--soft);border:1px solid var(--line);padding:10px;overflow:auto;font-size:12.5px;max-height:420px}
.box{border:1px solid var(--line);border-left:5px solid var(--warn);background:#fff8e6;padding:8px 14px;margin:10px 0}.box.bad{border-left-color:var(--bad);background:#fdecea}
.missing{color:var(--bad);font-weight:600}.src{background:var(--soft);border:1px solid var(--line);padding:8px 14px;margin:8px 0}
.kpi{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}.kpi div{border:1px solid var(--line);border-radius:6px;padding:8px 16px;min-width:150px}
.kpi b{display:block;font-size:20px}.kpi span{color:var(--mut);font-size:13px}details{margin:8px 0}summary{cursor:pointer;color:var(--acc)}
a.dl{color:var(--acc)}@media print{nav{display:none}main{margin:0}}
"""


def _e(x):
    return html.escape(str(x))


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (dict, list)):
        return _e(json.dumps(v))
    return _e(v)


def _table(d, head=None):
    if not d:
        return "<p class='missing'>nothing recorded</p>"
    rows = "".join(f"<tr><td class='k'>{_e(k)}</td><td class='v'>{_table(v) if isinstance(v, dict) and v else _fmt(v)}</td></tr>" for k, v in d.items())
    return f"<table>{f'<tr><th>{_e(head[0])}</th><th>{_e(head[1])}</th></tr>' if head else ''}{rows}</table>"


def _git_html(g, label):
    if g is None:
        return f"<p><b>{label}:</b> <span class='missing'>not a git checkout: the exact source of this run cannot be identified by a commit</span></p>"
    if isinstance(g, str):
        return f"<p><b>{label}:</b> {_e(g)}</p>"
    s = f"<h3>{label}</h3>" + _table({k: g[k] for k in ("remote", "branch", "commit", "commit_date", "root")})
    if g["dirty"]:
        s += "<div class='box bad'><b>The working tree had uncommitted changes.</b> The commit alone does not reproduce this run; the diff is below.</div>"
        s += f"<details><summary>git status ({len(g['status'])} entries) and diff</summary><pre>{_e(chr(10).join(g['status']))}\n\n{_e(g.get('diff', ''))}</pre></details>"
    else:
        s += "<p>Working tree clean: the commit identifies the source exactly.</p>"
    return s


def _div(fid):
    return f"<div class='plot' id='{fid}'></div>"


def _render(rec, figs):
    from plotly.offline import get_plotlyjs

    c, ident, code = rec["computation"], rec["identity"], rec["code"]
    sec = {}
    m = ident["machine"]
    sec["identity"] = _table(dict(name=rec["name"], purpose=rec["purpose"], status=rec["status"], started=ident["started"], written=c["written"],
                                  started_by=ident["started_by"])) + "<h3>Machine</h3>" + _table(m)  # fmt: skip
    sec["code"] = (_table(code["versions"], ("package", "version")) + (("<h3>External codes</h3>" + _table(code["external"])) if code["external"] else "")
                   + _git_html(code["rebco_ai_git"], "rebco_ai source") + (f"<p><b>Driver script:</b> {_e(code['script'])}</p>" + _git_html(code["script_git"], "Driver script source") if code["script"] else
                                                                           "<p><b>Driver script:</b> none (interactive session or module call); the inputs below are then the only record of what was run.</p>"))  # fmt: skip
    sec["geometry"] = "".join(f"<h3>{_e(g['title'])}</h3>{_div(g['fig'])}<h3>Generating parameters</h3>{_table(g['params'])}<h3>Element statistics</h3>{_table(g['stats'])}" for g in rec["geometry"])
    mats = ""
    for mt in rec["materials"]:
        info = mt["info"]
        src = info.get("source") or (info.get("fit") or {}).get("source") or (info.get("kc_model") or {}).get("source")
        mats += f"<h3>{_e(mt['role'])}: {_e(info.get('law', '?'))}</h3>"
        if src:
            mats += (f"<div class='src'><b>Source:</b> {_e(src.get('citation', ''))}<br><b>Valid:</b> {_e(src.get('validity', ''))}"
                     + (f"<br><b>Link:</b> <a href='{_e(src['url'])}'>{_e(src['url'])}</a>" if src.get("url") else "")
                     + (f"<br><b>Notes:</b> {_e(src['notes'])}" if src.get("notes") else "") + "</div>")  # fmt: skip
        else:
            mats += "<div class='box bad'>This law states no source.</div>"
        mats += "".join(f"<div class='box'>{_e(n)}</div>" for n in mt["notes"])
        mats += "".join(_div(f) for f in mt["figs"])
        mats += f"<details><summary>Parameters as used</summary>{_table({k: v for k, v in info.items() if k != 'source'})}</details>"
    sec["materials"] = mats
    sec["excitation"] = "".join(_div(x["fig"]) + _table(x["summary"]) for x in rec["excitation"])
    sec["solver"] = _table(rec["solver"]) if rec["solver"] else ""
    kpi = "".join(f"<div><b>{_e(v)}</b><span>{_e(k)}</span></div>" for k, v in (("wall time (s)", c["wall_s"]), ("CPU time (s)", c["cpu_s"]), ("CPU / wall", c["cpu_over_wall"]),
                                                                                ("peak memory (MB)", c["peak_memory_MB"])))  # fmt: skip
    sec["computation"] = f"<div class='kpi'>{kpi}</div>" + (("<h3>Counters</h3>" + _table(c["counters"])) if c["counters"] else "<p>No iteration counters recorded.</p>")
    sec["computation"] += f"<h3>Warnings raised during the run ({len(rec['warnings'])})</h3>" + ("".join(f"<div class='box'><b>{_e(w['category'])}</b>: {_e(w['message'])}<br><small>{_e(w['where'])}</small></div>" for w in rec["warnings"]) or "<p>None.</p>")
    if rec["notes"]:
        sec["computation"] += "<h3>Notes</h3><ul>" + "".join(f"<li>{_e(n)}</li>" for n in rec["notes"]) + "</ul>"
    res = ""
    if rec.get("scalars"):
        res += "<div class='kpi'>" + "".join(f"<div><b>{_fmt(s['value'])} {_e(s['unit'])}</b><span>{_e(s['name'])}</span></div>" for s in rec["scalars"]) + "</div>"
    res += "".join(f"<h3>{_e(r['title'])}</h3>" + (f"<p>{_e(r['note'])}</p>" if r["note"] else "") + _div(r["fig"]) for r in rec["results"])
    sec["results"] = res
    sec["data"] = ("<table><tr><th>file</th><th>size (bytes)</th><th>SHA-256</th><th>stored at</th><th>embedded</th></tr>" + "".join(
        f"<tr><td>{_e(d['name'])}</td><td>{d['bytes']}</td><td><code>{d['sha256']}</code></td><td class='v'>{_e(d['location'])}</td><td>{'yes' if d['embedded'] else 'no'}</td></tr>" for d in rec["data"]) + "</table>") if rec["data"] else ""  # fmt: skip
    files = "".join(f"<tr><td><a class='dl' href='#' data-file='{i}'>{_e(f['name'])}</a></td><td>{_e(f['role'])}</td><td>{f['bytes']}</td><td><code>{f['sha256']}</code></td><td class='v'>{_e(f['origin'])}</td></tr>"
                    for i, f in enumerate(rec["files"]))  # fmt: skip
    g = code["rebco_ai_git"]
    get = (f"git clone {g['remote']} && git checkout {g['commit']}" if g else f"pip install rebco_ai=={code['versions'].get('rebco_ai')}")
    sec["reproduce"] = (
        "<ol><li>Get the code at the version above: <code>" + _e(get) + "</code>" + (" and apply the diff shown under Code (the tree was dirty)." if g and g["dirty"] else ".") + "</li>"
        "<li>Install the package versions listed under Code (Python " + _e(code["versions"]["python"]) + ").</li>"
        "<li>Download the embedded files below (click a name), or call <code>rebco_ai.post.report.extract_files(report, folder)</code>.</li>"
        "<li>Run: <code>" + _e(" ".join(ident["command"]) or "(no command line: see the inputs)") + "</code> in a folder laid out like <code>" + _e(ident["cwd"]) + "</code>.</li>"
        "<li>Compare with the results and checksums in this report. Thread settings and BLAS are listed under Identity: results agree to solver tolerance across machines, not bit for bit.</li></ol>"
        "<h3>Embedded files</h3>" + (f"<table><tr><th>file (click to download)</th><th>role</th><th>size (bytes)</th><th>SHA-256</th><th>came from</th></tr>{files}</table>" if files else "<p class='missing'>No file embedded: neither a driver script nor an input file.</p>")
        + "<h3>All inputs as used</h3>" + (_table(rec["inputs"]) if rec["inputs"] else "<p class='missing'>No inputs recorded.</p>")
        + "<p>The complete record of this run, including every number plotted, is embedded in this file as JSON; <code>rebco_ai.post.report.load(path)</code> returns it.</p>")  # fmt: skip
    nav, body = "", ""
    for key, title in SECTIONS:
        missing = title in rec["missing_sections"]
        nav += f"<a href='#{key}' class='{'miss' if missing else ''}'>{_e(title)}{' — MISSING' if missing else ''}</a>"
        body += f"<h2 id='{key}'>{_e(title)}</h2>" + (sec[key] or "<p class='missing'>MISSING: nothing was recorded for this section. The documentation standard requires it.</p>")
    banner = ""
    if rec["status"] in ("FAILED", "KILLED"):
        banner = f"<div class='box bad'><b>This run did not complete ({rec['status']}).</b> What follows is what it had.<pre>{_e(rec.get('failure', ''))}</pre></div>"
    elif rec["status"] == "RUNNING":
        banner = "<div class='box'><b>Partial report</b>, written while the run was in progress. If no later version exists, the run was killed.</div>"
    if rec["missing_sections"]:
        banner += "<div class='box bad'><b>Incomplete report.</b> Missing: " + _e(", ".join(rec["missing_sections"])) + ".</div>"
    record = _dumps(rec).replace("</", "<\\/")
    figjson = _dumps(figs).replace("</", "<\\/")
    script = """
const FIGS = JSON.parse(document.getElementById('figures').textContent);
for (const [id, f] of Object.entries(FIGS)) { const el = document.getElementById(id); if (el) Plotly.newPlot(el, f.data, f.layout, {responsive: true, displaylogo: false}).then(() => { if (f.frames) Plotly.addFrames(el, f.frames); }); }
const REC = JSON.parse(document.getElementById('run-record').textContent);
document.querySelectorAll('a.dl').forEach(a => a.addEventListener('click', ev => { ev.preventDefault(); const f = REC.files[+a.dataset.file];
  const bin = atob(f.b64), buf = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  const url = URL.createObjectURL(new Blob([buf])), l = document.createElement('a'); l.href = url; l.download = f.name; l.click(); URL.revokeObjectURL(url); }));
"""
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{_e(rec['name'])} — rebco_ai run report</title><style>{_CSS}</style></head><body><nav><b>{_e(rec['name'])}</b><br>"
            f"<span class='badge {rec['status']}'>{rec['status']}</span><br><br>{nav}</nav><main><h1>{_e(rec['name'])} <span class='badge {rec['status']}'>{rec['status']}</span></h1>"
            f"<p class='purpose'>{_e(rec['purpose'])}</p>{banner}{body}</main>"
            f"<script type=\"application/json\" id=\"run-record\">{record}</script><script type=\"application/json\" id=\"figures\">{figjson}</script>"
            f"<script>{get_plotlyjs()}</script><script>{script}</script></body></html>")  # fmt: skip
