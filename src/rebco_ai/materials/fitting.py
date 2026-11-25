"""Fit the Senatore-type decomposition (``senatore.py``) and the n model to a measured Ic(B, theta, T) dataset.

    data = rri.load("13708690")
    fit = fit_ic(data)            # coefficients per temperature, in the format SenatoreFit reads
    nfit = fit_n(data, Tc=88.2)
    save(fit, "my_fit.json"); save(nfit, "my_n.json")
    SenatoreFit(T=20, fit_file="my_fit.json", n_file="my_n.json")

Method (ported from ``striation/fit_pert.py``, ``fit_pert2.py`` and ``fit_n.py``):
  * one least-squares fit of the full (B, theta) surface per dataset temperature, on ln(Ic + 1 A/cm), so that
    the relative error counts except where Ic is at the noise level;
  * the first temperature is fitted from several random starts; every further temperature starts from the
    previous solution and is tied to it by a penalty ``lam``, so the 25 coefficients form smooth tracks in T
    that can be interpolated;
  * the widths of the three components are confined to ranges that keep their roles apart (sharp ab peak,
    broad ab peak, c-axis), which is what makes the decomposition reproducible.
"""

import json
import time

import numpy as np
from scipy.optimize import least_squares

from .senatore import D2R, NAMES, components, n_model

IX = {n: i for i, n in enumerate(NAMES)}
EPS = 1.0  # A/cm added inside the logarithm
WIDTH_RANGES = ((0.04, 0.4), (0.3, 1.0), (0.05, 1.0))


def _unpack(p):
    return {n: p[i] for i, n in enumerate(NAMES)}


def _initial(Imax):
    P = dict(lBsf=np.log(0.05), th_inf=-2 * D2R, dth=-10 * D2R, lBth=0.0, d2=-5 * D2R, dc=0.0, q=1.5)
    rows = [(0.05, 0.5, 0.5, 100, 0.0, -1.0), (0.8 * np.pi, 0.2, 0.7, 30, 1.0, -1.0), (0.2, 0.2, 0.7, 30, 0.0, 0.0)]
    for k, (fa, b0, al, birr, s0, s1) in enumerate(rows, start=1):
        P.update({f"lA{k}": np.log(fa * Imax), f"lB0{k}": np.log(b0), f"alpha{k}": al, f"lBirr{k}": np.log(birr),
                  f"s0{k}": s0, f"s1{k}": s1})  # fmt: skip
    return np.array([P[n] for n in NAMES])


def _bounds():
    lo = np.full(len(NAMES), -np.inf)
    hi = np.full(len(NAMES), np.inf)
    for n, a, b in [("lBsf", np.log(1e-3), np.log(2)), ("th_inf", -15 * D2R, 15 * D2R), ("dth", -40 * D2R, 40 * D2R),
                    ("lBth", np.log(0.01), np.log(50)), ("d2", -45 * D2R, 45 * D2R), ("dc", -60 * D2R, 60 * D2R),
                    ("q", 0.3, 4)]:  # fmt: skip
        lo[IX[n]], hi[IX[n]] = a, b
    for k in (1, 2, 3):
        for n, a, b in [("lB0", np.log(1e-3), np.log(100)), ("alpha", 0.1, 3), ("lBirr", np.log(3), np.log(1e4)),
                        ("s0", -15, 15), ("s1", -6, 6)]:  # fmt: skip
            lo[IX[f"{n}{k}"]], hi[IX[f"{n}{k}"]] = a, b
    for k in (1, 2):
        lo[IX[f"s1{k}"]], hi[IX[f"s1{k}"]] = -3.0, 0.0  # the ab widths narrow with B, at a bounded rate
    lo[IX["s13"]], hi[IX["s13"]] = -3.0, 3.0
    return lo, hi


def _scales():
    """Parameter scales of the temperature-continuation penalty."""
    sc = np.ones(len(NAMES))
    for n in NAMES:
        if n in ("th_inf", "dth", "d2", "dc"):
            sc[IX[n]] = 3 * D2R
        elif n.startswith("alpha"):
            sc[IX[n]] = 0.2
        elif n == "q" or n.startswith("lBirr"):
            sc[IX[n]] = 3.0  # the irreversibility field only shows near T_irr: weak coupling in T
        elif n.startswith("s"):
            sc[IX[n]] = 1.0
        else:
            sc[IX[n]] = 0.3  # logarithms
    return sc


def select(data, T, noise_floor=0.5, T_noise=75.0):
    """Points of one set temperature: B (T), angle with the tape surface (rad), Ic/w (A/cm).

    From ``T_noise`` up, points below ``noise_floor`` A/cm are dropped: there the sample is at its
    irreversibility line and the recorded Ic is the measurement floor.
    """
    s = data[(data[:, 0] == T) & (data[:, 3] > 0)]
    s = s[~((s[:, 3] < noise_floor) & (s[:, 0] >= T_noise))]
    return s[:, 1], (s[:, 2] - 90) * D2R, s[:, 3]


def temperatures(data, min_points=100):
    """Set temperatures with enough points for a surface fit (single self-field points are left out)."""
    return [float(T) for T in np.unique(data[:, 0]) if (data[:, 0] == T).sum() > min_points]


def _residual(p, B, th, y, GR, c_kind):
    return np.log(sum(components(_unpack(p), B, th, GR, c_kind)) + EPS) - np.log(y + EPS)


def fit_ic(data, lam=0.3, width_ranges=WIDTH_RANGES, c_kind="L", n_starts=6, seed=1, max_nfev=3000, verbose=False,
           dataset="", temps=None, start=None):  # fmt: skip
    """Fit every temperature of ``data`` (array as from ``rri.load``). Returns a dict in the fit-file format.

    temps   restrict to these set temperatures (default: all with enough points)
    start   coefficient vector to start the first temperature from, instead of the random multi-start
    """
    t0 = time.time()
    GR = [tuple(g) for g in width_ranges]
    lo, hi = _bounds()
    SC = _scales()
    Ts = temperatures(data) if temps is None else [float(T) for T in temps]
    rng = np.random.default_rng(seed)
    p0 = _initial(select(data, Ts[0])[2].max())
    starts = [p0] + [p0 + rng.normal(0, 1, len(p0)) * SC * 2 for _ in range(n_starts - 1)]
    if start is not None:
        starts = [np.asarray(start, float)]
    out = dict(names=NAMES, GR=[list(g) for g in GR], c_kind=c_kind, lam=lam, T=[], p=[], rms=[], med=[], npts=[])
    prev = None
    for T in Ts:
        B, th, y = select(data, T)
        def f(p, B=B, th=th, y=y, prev=prev):
            r = _residual(p, B, th, y, GR, c_kind)
            if prev is None:
                return r
            return np.concatenate([r, np.sqrt(len(y)) * lam * 0.01 * (p - prev) / SC])

        best = None
        for s in starts if prev is None else [prev]:
            r = least_squares(f, np.clip(s, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev)
            if best is None or r.cost < best.cost:
                best = r
        e = _residual(best.x, B, th, y, GR, c_kind)
        rms = float(np.sqrt(np.mean(e**2)))
        med = float(np.median([np.sqrt(np.mean(e[B == b] ** 2)) for b in np.unique(B)]))
        prev = best.x
        out["T"].append(T), out["p"].append([float(v) for v in best.x])
        out["rms"].append(rms), out["med"].append(med), out["npts"].append(len(y))
        if verbose:
            print(f"T = {T:5.1f} K: {len(y):5d} points, rms {100 * rms:5.2f} %, median per field {100 * med:5.2f} %", flush=True)
    out["provenance"] = dict(dataset=dataset, seed=seed, n_starts=n_starts, fitted=time.strftime("%Y-%m-%d"),
                             wall_s=round(time.time() - t0, 1), residual="ln(Ic + 1 A/cm)")  # fmt: skip
    return out


def fit_n(data, Tc, T_max=85.0, dataset=""):
    """Fit the n model (``senatore.n_model``) to the dataset's n-values. Tc is the temperature where Ic vanishes."""
    s = data[(data[:, 3] > 1) & np.isfinite(data[:, 4]) & (data[:, 4] > 1.5) & (data[:, 0] <= T_max)]
    T, Ic, n = s[:, 0], s[:, 3], s[:, 4]
    r = least_squares(lambda p: np.log(n_model(p, T, Ic, Tc) - 1) - np.log(n - 1), [3, 0, 0, 0.3, 0, 0])
    e = np.log(n_model(r.x, T, Ic, Tc)) - np.log(n)
    return dict(names=["n0", "n1", "n2", "beta0", "beta1", "beta2"], p=[float(v) for v in r.x], Tc=float(Tc),
                rms=float(np.sqrt(np.mean(e**2))), npts=len(n),
                provenance=dict(dataset=dataset, fitted=time.strftime("%Y-%m-%d"), residual="ln n"))  # fmt: skip


FLEITER_FREE_ALL = ("ac", "aab", "Bi0c", "Bi0ab", "pc", "qc", "pab", "qab", "gc", "gab", "n1", "n2", "a", "g0", "g1",
                    "g2", "g3")  # fmt: skip
FLEITER_FREE_ONE_T = ("ac", "aab", "pc", "qc", "pab", "qab", "g0", "g1", "g2")
_FLEITER_BOUNDS = dict(Bi0c=(20.0, 1000.0), Bi0ab=(20.0, 2000.0), ac=(1e9, 1e16), aab=(1e9, 1e17), a=(1e-4, 10.0),
                       g0=(1e-4, 3.0), g1=(1e-4, 10.0), g2=(1e-4, 10.0), g3=(1e-3, 0.5), Tc0=(80.0, 100.0))  # fmt: skip


def fit_fleiter(data, p0=None, free=None, delta=2e-6, Beps=0.0, cap=False, B_min=0.5, ic_min=1.0, T_range=None,
                dataset="", max_nfev=400):  # fmt: skip
    """Fit the Fleiter-Ballarino law (``critical_current.KcFleiter``) to a measured Ic(B, theta, T) dataset.

    For codes that accept only this law, and for cross-checks against them. ``data`` is an array as from
    ``rri.load``: columns T (K), B (T), angle from the tape normal (deg), Ic per width (A/cm).

    p0       starting parameters (default: the note's Fujikura set); parameters not in ``free`` keep these values
    free     names of the parameters to fit. Default: all field, angle and temperature terms except Tc0, n and nu
             if the data hold three or more temperatures; with fewer, the temperature terms cannot be
             determined and only the field and angle terms are fitted (``FLEITER_FREE_ONE_T``)
    delta    REBCO thickness (m) that turns Jc into Ic per width. Only the products alpha * delta matter
    Beps, cap   the benchmark's low-field repair, applied inside the fit if set. With Beps = 0 points below
             ``B_min`` are left out, as in the note (the law diverges as 1/B)
    ic_min   points with Ic/w below this (A/cm) are left out
    T_range  (Tmin, Tmax) to restrict the fit

    The law is symmetric about the normal and the tape plane, so the angle is folded: a tape whose ab peak is
    tilted is fitted by the mean of its two sides. Returns a dict for ``KcFleiter.from_fit`` and ``save``:
    parameters, rms residual in ln Ic overall and per temperature, and the range of the data used.
    """
    from .critical_current import FLEITER_FUJIKURA_2014, fleiter_jc

    t0 = time.time()
    p0 = dict(FLEITER_FUJIKURA_2014 if p0 is None else p0)
    d = data[(data[:, 3] > ic_min) & (data[:, 1] >= (B_min if Beps == 0.0 else 0.0))]
    if T_range is not None:
        d = d[(d[:, 0] >= T_range[0]) & (d[:, 0] <= T_range[1])]
    if len(d) == 0:
        raise ValueError("fit_fleiter: no data points left after the selection")
    T, B, y = d[:, 0], d[:, 1], d[:, 3]
    th = np.radians(d[:, 2])
    th_c = np.arctan2(np.abs(np.sin(th)), np.abs(np.cos(th)))
    Bm = np.sqrt(B**2 + Beps**2)
    Ts = np.unique(T)
    if free is None:
        free = FLEITER_FREE_ALL if len(Ts) >= 3 else FLEITER_FREE_ONE_T
    free = tuple(free)
    lo = np.log([_FLEITER_BOUNDS.get(k, (0.05, 20.0))[0] for k in free])
    hi = np.log([_FLEITER_BOUNDS.get(k, (0.05, 20.0))[1] for k in free])

    def model(x):
        p = {**p0, **dict(zip(free, np.exp(x)))}
        return 0.01 * delta * fleiter_jc(p, Bm, th_c, T, cap)

    res = lambda x: np.log(np.maximum(model(x), 0.0) + EPS) - np.log(y + EPS)
    x0 = np.clip(np.log([p0[k] for k in free]), lo + 1e-9, hi - 1e-9)
    r = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev)
    e = res(r.x)
    p = {**p0, **{k: float(v) for k, v in zip(free, np.exp(r.x))}}
    return dict(law="Fleiter-Ballarino", p=p, free=list(free), delta=delta, Beps=Beps, cap=cap,
                T_range=[float(Ts[0]), float(Ts[-1])], B_range=[float(B.min()), float(B.max())],
                rms=float(np.sqrt(np.mean(e**2))), npts=len(y),
                rms_by_T={f"{Tk:g}": float(np.sqrt(np.mean(e[T == Tk] ** 2))) for Tk in Ts},
                at_bound=[k for k, v, a, b in zip(free, r.x, lo, hi) if min(v - a, b - v) < 1e-6],
                provenance=dict(dataset=dataset, fitted=time.strftime("%Y-%m-%d"), wall_s=round(time.time() - t0, 1),
                                residual="ln(Ic + 1 A/cm)", converged=bool(r.success)))  # fmt: skip


def save(fit, path):
    with open(path, "w") as fh:
        json.dump(fit, fh, indent=1)
