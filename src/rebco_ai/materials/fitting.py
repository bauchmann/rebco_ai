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
from pathlib import Path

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
           dataset="", temps=None, start=None, init=None, *, self_field=None):  # fmt: skip
    """Fit every temperature of ``data`` (array as from ``rri.load``). Returns a dict in the fit-file format.

    self_field  REQUIRED, no default (DECISIONS D26; ask the user): "raw" fits the measured Ic against the applied
            field; a ``SelfFieldCorrection`` of the same data (``correct_self_field``, ``load_self_field_correction``)
            fits the corrected data, i.e. the local sheet law for models with the self field on. The result
            records which (``"kind"``, and ``"correction"``).
    temps   restrict to these set temperatures (default: all with enough points)
    start   coefficient vector to start the first temperature from, instead of the random multi-start
    init    one start vector per temperature (a previous fit's ``p``): each temperature starts there instead of
            from the previous temperature's solution; the continuation penalty is unchanged
    """
    data, kind = _self_field_data(data, self_field, "fit_ic")
    out = _fit_ic(data, lam, width_ranges, c_kind, n_starts, seed, max_nfev, verbose, dataset, temps, start, init)
    out.update(kind)
    return out


def _fit_ic(data, lam, width_ranges, c_kind, n_starts, seed, max_nfev, verbose, dataset, temps, start, init):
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
    for iT, T in enumerate(Ts):
        B, th, y = select(data, T)
        def f(p, B=B, th=th, y=y, prev=prev):
            r = _residual(p, B, th, y, GR, c_kind)
            if prev is None:
                return r
            return np.concatenate([r, np.sqrt(len(y)) * lam * 0.01 * (p - prev) / SC])

        best = None
        for s in [init[iT]] if init is not None else (starts if prev is None else [prev]):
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


def fit_n(data, Tc, T_max=85.0, dataset="", *, self_field=None):
    """Fit the n model (``senatore.n_model``) to the dataset's n-values. Tc is the temperature where Ic vanishes.
    self_field: REQUIRED, as for ``fit_ic``. Corrected, both the n-values (bridge n -> local n) and the Ic the model
    takes as its argument are corrected."""
    data, kind = _self_field_data(data, self_field, "fit_n")
    s = data[(data[:, 3] > 1) & np.isfinite(data[:, 4]) & (data[:, 4] > 1.5) & (data[:, 0] <= T_max)]
    T, Ic, n = s[:, 0], s[:, 3], s[:, 4]
    r = least_squares(lambda p: np.log(n_model(p, T, Ic, Tc) - 1) - np.log(n - 1), [3, 0, 0, 0.3, 0, 0])
    e = np.log(n_model(r.x, T, Ic, Tc)) - np.log(n)
    return dict(names=["n0", "n1", "n2", "beta0", "beta1", "beta2"], p=[float(v) for v in r.x], Tc=float(Tc),
                rms=float(np.sqrt(np.mean(e**2))), npts=len(n),
                provenance=dict(dataset=dataset, fitted=time.strftime("%Y-%m-%d"), residual="ln n"), **kind)  # fmt: skip


def _ic_model(p, B, th, GR, c_kind):
    return sum(components(_unpack(np.asarray(p, float)), B, th, GR, c_kind))


def fit_node(start, GR, c_kind, data=None, targets=None, tie=None, lam=0.3, w_target=2.0, max_nfev=3000):
    """Least squares for the 25 coefficients of ONE temperature node.

    data     (B, th, y): measured points of that temperature (th: signed angle with the surface, rad), or None
    targets  (B, th, y): further points the node should pass through, weighted ``w_target`` each. These are
             not measurements of this tape; see ``constrain_with_ratios``
    tie      coefficient vector the solution is tied to by the same penalty ``lam`` as the temperature
             continuation of ``fit_ic``. With few targets and no data it is what determines the node
    Returns (coefficients, rms on data or nan, rms on targets or nan).
    """
    lo, hi = _bounds()
    SC = _scales()
    n = (0 if data is None else len(data[2])) + (0 if targets is None else len(targets[2]))

    def f(p):
        r = []
        if data is not None:
            r.append(_residual(p, *data, GR, c_kind))
        if targets is not None:
            r.append(w_target * _residual(p, *targets, GR, c_kind))
        if tie is not None:
            r.append(np.sqrt(n) * lam * 0.01 * (p - tie) / SC)
        return np.concatenate(r)

    r = least_squares(f, np.clip(start, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev)
    rms = lambda d: float(np.sqrt(np.mean(_residual(r.x, *d, GR, c_kind) ** 2))) if d is not None else float("nan")
    return r.x, rms(data), rms(targets)


class RatioData:
    """Ic of ANOTHER tape of the same family at a few fixed angles, used only through ratios.

    ``table`` is {T: {angle from the surface (deg): [[B, Ic, ...], ...]}} as in
    ``data/babouche2026/ffj3155_fig1.json``. Two ratios are formed, in which the other tape's level cancels:
        field(T, ang, B, B_ref)   Ic(B) / Ic(B_ref) at one temperature and angle
        temp(T, T_ref, ang, B)    Ic(B, T) / Ic(B, T_ref) at one field and angle
    Where a marker is missing the ratio is nan.
    """

    def __init__(self, table):
        self.t = {float(T): {float(a): {float(r[0]): float(r[1]) for r in rows} for a, rows in d.items()} for T, d in table.items()}
        self.T = sorted(self.t)
        self.angles = sorted(next(iter(self.t.values())))

    @classmethod
    def babouche_ffj3155(cls):
        from . import DATA_DIR

        return cls(json.loads((DATA_DIR / "babouche2026" / "ffj3155_fig1.json").read_text()))

    @classmethod
    def babouche_sst_yp506(cls):
        """Full-width Ic of tape SST YP-506 (EuBCO, BHO columns), same figure and reading method."""
        from . import DATA_DIR

        return cls(json.loads((DATA_DIR / "babouche2026" / "sst_yp506_fig1.json").read_text()))

    def ic(self, T, ang, B):
        return self.t[T][ang].get(float(B), np.nan)

    def field(self, T, ang, B, B_ref):
        return self.ic(T, ang, B) / self.ic(T, ang, B_ref)

    def temp(self, T, T_ref, ang, B):
        return self.ic(T, ang, B) / self.ic(T_ref, ang, B)

    def field_at(self, T, ang, B, B_ref):
        """field() at a temperature between two of the table's, ln-linear in T; nan outside them."""
        if T in self.t:
            return self.field(T, ang, B, B_ref)
        lo = [x for x in self.T if x < T]
        hi = [x for x in self.T if x > T]
        if not lo or not hi:
            return np.nan
        a, b = lo[-1], hi[0]
        w = (T - a) / (b - a)
        return float(np.exp((1 - w) * np.log(self.field(a, ang, B, B_ref)) + w * np.log(self.field(b, ang, B, B_ref))))


def mem_table_sst_yp506():
    """Maximum-entropy-model parameters of tape SST YP-506 from fig. 8 of Babouche et al. (2026):
    {T (K): {component: [[B, I0 / Ic(77 K, s.f.), Gamma, how I0 was read, how Gamma was read], ...]}}.
    Data of the paper, not a law of this package: see ``data/README.md``."""
    from . import DATA_DIR

    d = json.loads((DATA_DIR / "babouche2026" / "sst_yp506_mem_fig8.json").read_text())["data"]
    return {float(T): comps for T, comps in d.items()}


def mem_curve(table, T, B, th_surf_deg):
    """The paper's model curve Ic / Ic(77 K, s.f.) at one of its measured (T, B) points: Lorentzians centred at
    0 degrees, Gaussians at 90 degrees from the tape surface. Raises if (T, B) is not a point of the table."""
    from .senatore import gaussian, lorentzian

    x = np.radians(np.asarray(th_surf_deg, float))
    out, n = np.zeros_like(x), 0
    for comp, rows in table[float(T)].items():
        for b, I0, G, *_ in rows:
            if b == float(B):
                out = out + (lorentzian(x, I0, G) if comp[0] == "L" else gaussian(x - np.pi / 2, I0, G))
                n += 1
    if n == 0:
        raise ValueError(f"no model parameters at T = {T} K, B = {B} T in this table")
    return out


def _signed(angles):
    """The other tape's angles carry no sign; a single tape is not mirror symmetric. Use both orientations."""
    out = []
    for a in angles:
        out += [a] if a in (0.0, 90.0) else [a, -a]
    return out


def constrain_with_ratios(fit, ratios, B_ref=8.0, B_high=None, T_new=4.2, T_anchor=20.0, T_high_max=40.0, lam=None,
                          w_target=2.0, data=None, verbose=False, low_field_grid=(0.0, 0.1, 0.3, 0.6, 1.0, 1.5, 3.0, 5.0)):  # fmt: skip
    """Extend a fit beyond its dataset with the field and temperature RATIOS of another tape (DECISIONS D12).

    The fitted coefficients stay tuned to the dataset; only what the dataset cannot say is borrowed:
      1. Above the dataset's top field, at every node from the lowest up to ``T_high_max``: the node must pass
         through  Ic_fit(B_ref, th) * ratios.field(T, th, B, B_ref)  for the fields ``B_high`` (default: the
         other tape's fields above B_ref). Between the other tape's temperatures its ratio is interpolated.
      2. A new node at ``T_new``, below the dataset: it must pass through
         Ic_fit(B, th, T_anchor) * ratios.temp(T_new, T_anchor, th, B)  at the other tape's fields and angles,
         and is otherwise tied to the lowest node of the dataset (``lam``, default the fit's own), so angles
         the other tape did not measure keep the shape of the lowest measured temperature. Below the other
         tape's lowest field (2-7 T, depending on the angle) there is nothing to borrow: there the dataset's
         own continuation in T is used, shifted to meet the borrowed values (``low_field_grid``).
    ``data``, if given (array as from ``rri.load``), keeps the dataset's own points in step 1; without it the
    refitted nodes are tied to their original coefficients instead.
    Returns a new fit dict with ``Bmax_by_T``, ``T_data_min`` and a ``constraint`` record with all residuals.
    """
    GR = [tuple(g) for g in fit["GR"]]
    ck = fit.get("c_kind", "L")
    lam = fit.get("lam", 0.3) if lam is None else lam
    Ts = [float(T) for T in fit["T"]]
    P = {T: np.array(p, float) for T, p in zip(Ts, fit["p"])}
    angs = _signed(ratios.angles)
    all_B = sorted({B for T in ratios.T for a in ratios.angles for B in ratios.t[T][a]})
    B_high = [B for B in all_B if B > B_ref] if B_high is None else list(B_high)
    rec = dict(B_ref=B_ref, B_high=B_high, T_new=T_new, T_anchor=T_anchor, T_high_max=T_high_max, w_target=w_target,
               nodes={})  # fmt: skip
    # 1. high field
    for T in [T for T in Ts if T <= T_high_max and B_high]:
        tb, tt, ty = [], [], []
        for a in angs:
            ref = float(_ic_model(P[T], np.array([B_ref]), np.array([a * D2R]), GR, ck)[0])
            for B in B_high:
                r = ratios.field_at(T, abs(a), B, B_ref)
                if np.isfinite(r):
                    tb.append(B), tt.append(a * D2R), ty.append(ref * r)
        if not ty:
            continue
        d = select(data, T) if data is not None else None
        p, rd, rt = fit_node(P[T], GR, ck, data=d, targets=tuple(map(np.array, (tb, tt, ty))),
                             tie=None if data is not None else P[T], lam=lam, w_target=w_target)  # fmt: skip
        P[T] = p
        rec["nodes"][f"{T:g}"] = dict(rms_data=rd, rms_targets=rt, n_targets=len(ty))
        if verbose:
            print(f"T = {T:5.1f} K: {len(ty)} high-field targets, rms data {100 * rd:5.2f} %, targets {100 * rt:5.2f} %", flush=True)
    out = {k: v for k, v in fit.items() if k not in ("T", "p", "rms", "med", "npts")}
    out["constraint"] = rec
    if B_high:
        out["Bmax_by_T"] = [[T_high_max, float(max(B_high))], [1e9, B_ref]]
    if T_new is None:
        out["T"], out["p"] = Ts, [[float(v) for v in P[T]] for T in Ts]
        out.update({k: fit[k] for k in ("rms", "med", "npts") if k in fit})
        return out
    # 2. the new low-temperature node
    mod = lambda p, B, a: _ic_model(p, np.atleast_1d(np.asarray(B, float)), np.atleast_1d(np.asarray(a, float)) * D2R, GR, ck)
    tb, tt, ty = [], [], []
    for a in angs:
        for B in all_B:
            r = ratios.temp(T_new, T_anchor, abs(a), B)
            if np.isfinite(r) and B > 0:
                tb.append(B), tt.append(a), ty.append(float(mod(P[T_anchor], B, a)[0]) * r)
    tb, tt, ty = map(np.array, (tb, tt, ty))
    # Below the other tape's lowest field there is nothing to borrow. There the dataset's own trend is used:
    # ln Ic continued from its two lowest nodes ("rate"), shifted by the correction the borrowed ratio imposes
    # on that same continuation at the lowest borrowed field of the angle. Tested by hiding nodes: see
    # tests/reference/test_ic_constrained_fit.py.
    rate = lambda B, a: np.exp(np.log(mod(P[Ts[0]], B, a)) + (Ts[0] - T_new) * (np.log(mod(P[Ts[0]], B, a)) - np.log(mod(P[Ts[1]], B, a))) / (Ts[1] - Ts[0]))  # fmt: skip
    A = np.array(ratios.angles)
    B_lo = np.array([tb[np.abs(tt) == a].min() for a in A])
    corr = np.array([np.log(ty[(np.abs(tt) == a) & (tb == bl)][0] / float(rate(bl, a)[0])) for a, bl in zip(A, B_lo)])
    gb, ga = (x.ravel() for x in np.meshgrid(low_field_grid, np.arange(-90.0, 90.1, 7.5)))
    keep = gb < np.interp(np.abs(ga), A, B_lo)
    gb, ga = gb[keep], ga[keep]
    # at zero field Ic cannot depend on the angle: the shift goes from one common value at B = 0 (its mean over
    # the angle) linearly to the angle's own value at its lowest borrowed field
    c0 = float(np.mean(np.interp(np.linspace(0.0, 90.0, 91), A, corr)))
    ca, bl = np.interp(np.abs(ga), A, corr), np.interp(np.abs(ga), A, B_lo)
    gy = rate(gb, ga) * np.exp(c0 + (ca - c0) * gb / bl)
    targets = (np.concatenate([tb, gb]), np.concatenate([tt, ga]) * D2R, np.concatenate([ty, gy]))
    p, _, _ = fit_node(P[Ts[0]], GR, ck, targets=targets, tie=P[Ts[0]], lam=lam, w_target=w_target)
    res = lambda B, a, y: float(np.sqrt(np.mean(np.log(mod(p, B, a) / y) ** 2)))
    rec["nodes"][f"{T_new:g}"] = dict(rms_data=None, rms_targets=res(tb, tt, ty), n_targets=len(ty), tied_to=Ts[0],
                                      rms_low_field=res(gb, ga, gy), n_low_field=len(gy),
                                      lowest_borrowed_field={f"{a:g}": float(b) for a, b in zip(A, B_lo)},
                                      rate_correction_ln={f"{a:g}": float(c) for a, c in zip(A, corr)}, rate_correction_B0=c0)  # fmt: skip
    if verbose:
        print(f"T = {T_new:5.1f} K (new): {len(ty)} ratio targets rms {100 * res(tb, tt, ty):5.2f} %, "
              f"{len(gy)} low-field targets rms {100 * res(gb, ga, gy):5.2f} %", flush=True)  # fmt: skip
    out["T"] = [T_new, *Ts]
    out["p"] = [[float(v) for v in p]] + [[float(v) for v in P[T]] for T in Ts]
    for k in ("rms", "med", "npts"):
        if k in fit:
            out[k] = [None, *fit[k]]
    out["T_data_min"] = Ts[0]
    return out


FLEITER_FREE_ALL = ("ac", "aab", "Bi0c", "Bi0ab", "pc", "qc", "pab", "qab", "gc", "gab", "n1", "n2", "a", "g0", "g1",
                    "g2", "g3")  # fmt: skip
FLEITER_FREE_ONE_T = ("ac", "aab", "pc", "qc", "pab", "qab", "g0", "g1", "g2")
_FLEITER_BOUNDS = dict(Bi0c=(20.0, 1000.0), Bi0ab=(20.0, 2000.0), ac=(1e9, 1e16), aab=(1e9, 1e17), a=(1e-4, 10.0),
                       g0=(1e-4, 3.0), g1=(1e-4, 10.0), g2=(1e-4, 10.0), g3=(1e-3, 0.5), Tc0=(80.0, 100.0))  # fmt: skip


def fit_fleiter(data, p0=None, free=None, delta=2e-6, Beps=0.0, cap=False, B_min=0.5, ic_min=1.0, T_range=None,
                dataset="", max_nfev=400, *, self_field=None):  # fmt: skip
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

    data, kind = _self_field_data(data, self_field, "fit_fleiter")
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
                                residual="ln(Ic + 1 A/cm)", converged=bool(r.success)), **kind)  # fmt: skip


def save(fit, path):
    with open(path, "w") as fh:
        json.dump(fit, fh, indent=1)


# ----------------------------------------------------------------------------------- self-field correction (D26)
class SelfFieldCorrection:
    """A dataset corrected for the self field of its measurement: what ``fit_ic``, ``fit_n``, ``fit_fleiter`` and
    ``fit_pracht`` take as ``self_field=`` to fit the local sheet law instead of Ic(applied field).

    raw      the dataset as measured (array as from ``rri.load``)
    factor   per row: Ic_local / Ic_measured, i.e. law(applied field) / Ic of the same law in the bridge, at the
             converged law (1 for rows outside the fitted temperatures)
    n_ratio  per row: n of the bridge / local n (1 where not computed)
    data     the corrected array: Ic/w times ``factor``, n divided by ``n_ratio``
    info     what the correction was: bridge, iterations, factor ranges, round trip; written into every fit made
             from it
    senatore the converged Senatore fit (fit-file dict) the factors were computed with
    """

    def __init__(self, raw, factor, n_ratio, info, senatore=None):
        self.raw = raw
        self.factor = np.asarray(factor, float)
        self.n_ratio = np.asarray(n_ratio, float)
        self.info = info
        self.senatore = senatore
        self.data = raw.copy()
        self.data[:, 3] *= self.factor
        self.data[:, 4] /= self.n_ratio

    def to_json(self, path):
        d = dict(info=self.info, factor=[round(float(v), 7) for v in self.factor],
                 n_ratio=[round(float(v), 7) for v in self.n_ratio], rows=len(self.factor))  # fmt: skip
        with open(path, "w") as fh:
            json.dump(d, fh, separators=(",", ":"))


def _self_field_data(data, self_field, who):
    if self_field is None:
        raise TypeError(
            f"{who}: say which data to fit (DECISIONS D26, ask the user): self_field='raw' fits the measured Ic against "
            "the APPLIED field, which a model with the self field on counts twice at low field; self_field=<a "
            "SelfFieldCorrection> (fitting.correct_self_field or fitting.load_self_field_correction) fits the local "
            "sheet law for models with the self field on."
        )
    if isinstance(self_field, str):
        if self_field == "raw":
            return data, dict(kind="raw")
        raise TypeError(f"{who}: self_field must be 'raw' or a SelfFieldCorrection object, not {self_field!r}. "
                        "For a corrected fit pass the correction itself, so that the data and the fit cannot "
                        "drift apart.")  # fmt: skip
    if isinstance(self_field, SelfFieldCorrection):
        if data is not self_field.raw and not (np.shape(data) == np.shape(self_field.raw) and np.array_equal(data, self_field.raw)):
            raise ValueError(f"{who}: the SelfFieldCorrection was made for a different dataset")
        return self_field.data, dict(kind="self_field_corrected", correction=self_field.info)
    raise TypeError(f"{who}: self_field must be 'raw' or a SelfFieldCorrection, not {type(self_field).__name__}")


_N_PLACEHOLDER = dict(p=[3.0, 0.0, 0.0, 0.3, 0.0, 0.0], Tc=88.2)  # the bridge needs Ic only: any n fit will do


def _bridge_rows(fit, data, bridge, fn, verbose=False):
    """fn(fit_T, rows) per set temperature inside the fit's range: returns {row index array: value array}."""
    from .senatore import SenatoreFit

    T_lo, T_hi = fit["T"][0], fit["T"][-1]
    out = np.full(len(data), np.nan)
    for T in np.unique(data[:, 0]):
        if T < T_lo or T > T_hi:
            continue
        rows = np.nonzero((data[:, 0] == T) & (data[:, 3] > 0))[0]
        if len(rows) == 0:
            continue
        ft = SenatoreFit(T=float(T), fit_file=fit, n_file=dict(_N_PLACEHOLDER, kind=fit.get("kind", "raw")), extrapolate=True)
        out[rows] = fn(ft, data[rows])
        if verbose:
            print(f"   bridge at T = {T:5.1f} K: {len(rows)} rows, {bridge.iterations} fixed-point iterations", flush=True)
    return out


def _factors(fit, data, bridge, clip, verbose=False):
    """Per row: (factor law(applied)/Ic_bridge clipped to ``clip``, Ic of the law in the bridge in A); 1 and nan
    outside the fit's temperatures."""
    from .bridge import kc_of

    def fn(ft, d):
        return bridge.ic(kc_of(ft), d[:, 1], d[:, 2])

    ib = _bridge_rows(fit, data, bridge, fn, verbose)

    def fa(ft, d):
        return 100.0 * bridge.width * ft.ic(d[:, 1], d[:, 2] - 90.0)

    applied = _bridge_rows(fit, data, bridge, fa)
    f = applied / ib
    return np.clip(np.where(np.isfinite(f), f, 1.0), *clip), ib


def correct_self_field(data, bridge, dataset="", tol=3e-4, max_iter=30, clip=(0.5, 2.5), T_conv=70.0, verbose=False,
                       **fit_kw):  # fmt: skip
    """Correct a transport dataset for the self field of its measurement (DECISIONS D26, docs/dev/KC_SELF_FIELD.md).

    data    array as from ``rri.load``: the measurement of a bridge
    bridge  ``materials.bridge.Bridge`` of the measured sample's width (``rri.BRIDGES`` for the RRI datasets)

    Method: the Senatore-type law is fitted to the data; for every row the factor f = law(applied field) / Ic of
    the same law in the bridge model is computed, and the law is refitted to Ic_measured * f, starting each
    temperature from the previous solution. The factor comes from the model alone and multiplies the MEASURED
    value, so the fit's own residual does not accumulate. Repeated until the law's Ic IN THE BRIDGE (the
    observable) changes by less than ``tol`` (relative) at 99.5 % of the rows up to ``T_conv`` (single rows near
    the irreversibility line, where the fit's residual is 8-10 %, keep moving; the largest change is recorded
    too). The factors themselves keep drifting
    slowly where the data are blind: Kc at zero LOCAL field, and the sharpness of the ab peak. A pointwise
    inversion is ill-posed below the self-field scale; the law's smooth form regularises it, so at zero local
    field the corrected law rests on its form (the Senatore law lifts it by ~1.15 at 20 K, a Kim law by ~1.35). Factors are clipped to ``clip``
    (counted in ``info``). Finally the n-values are corrected by the bridge's n ratio (independent of n).
    Cost: one bridge evaluation of every row (about a minute at 60 elements) and one fit per iteration.

    Returns a ``SelfFieldCorrection``; its ``senatore`` is the corrected Senatore fit, its ``data`` the corrected
    data for any other fitter.
    """
    from .bridge import kc_of

    t0 = time.time()
    fit = fit_ic(data, dataset=dataset, self_field="raw", **fit_kw)
    ib_old = None
    history = []
    for k in range(max_iter):
        f, ib = _factors(fit, data, bridge, clip, verbose)
        ok = np.isfinite(ib) & (ib > 0) & (data[:, 0] <= T_conv)
        if ib_old is None:
            change = change_all = np.inf
        else:
            dl = np.abs(np.log(ib[ok] / ib_old[ok]))
            change, change_all = float(np.percentile(dl, 99.5)), float(dl.max())
        history.append(dict(iteration=k + 1, change_bridge_Ic_p995=change, change_bridge_Ic_max=change_all,
                            factor_min=float(f.min()), factor_max=float(f.max())))  # fmt: skip
        if verbose:
            print(f"self-field iteration {k + 1}: factors {f.min():.3f}-{f.max():.3f}, bridge Ic change {change:.2e} "
                  f"(99.5th percentile), {change_all:.2e} (max) "
                  f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
        ib_old = ib
        if change < tol:
            break
        dk = data.copy()
        dk[:, 3] *= f
        fit = _fit_ic(dk, fit_kw.get("lam", 0.3), fit_kw.get("width_ranges", WIDTH_RANGES), fit_kw.get("c_kind", "L"),
                      fit_kw.get("n_starts", 6), fit_kw.get("seed", 1), fit_kw.get("max_nfev", 3000), False, dataset,
                      fit["T"], None, fit["p"])  # fmt: skip
    converged = history[-1]["change_bridge_Ic_p995"] < tol
    # n: the bridge's n over the local n, with the converged law
    has_n = np.isfinite(data[:, 4]) & (data[:, 4] > 1.5)
    rho = _bridge_rows(fit, data, bridge, lambda ft, d: bridge.n_ratio(kc_of(ft), d[:, 1], d[:, 2]))
    rho = np.where(np.isfinite(rho) & has_n, rho, 1.0)
    # round trip: the converged law in the bridge against the MEASURED Ic
    ib = _bridge_rows(fit, data, bridge, lambda ft, d: bridge.ic(kc_of(ft), d[:, 1], d[:, 2]))
    used = np.isfinite(ib)
    sel = used & _selected_rows(data, fit["T"])
    err = np.abs(ib[sel] / (data[sel, 3] * 100.0 * bridge.width) - 1.0)
    info = dict(method="factor iteration on the data (KC_SELF_FIELD.md)", bridge=bridge.info(), dataset=dataset,
                iterations=len(history), converged=bool(converged), tol=tol, history=history,
                factor_range=[float(f.min()), float(f.max())], clipped=int(((f <= clip[0]) | (f >= clip[1])).sum()),
                n_ratio_range=[float(rho.min()), float(rho.max())],
                round_trip=dict(median=float(np.median(err)), p95=float(np.percentile(err, 95)), points=int(sel.sum())),
                angle="set angle", temperature="set temperature", wall_s=round(time.time() - t0, 1),
                fitted=time.strftime("%Y-%m-%d"))  # fmt: skip
    fit["kind"] = "self_field_corrected"
    fit["correction"] = info
    return SelfFieldCorrection(data, f, rho, info, senatore=fit)


def _selected_rows(data, temps, noise_floor=0.5, T_noise=75.0):
    """Rows ``select`` keeps at the given set temperatures."""
    m = np.isin(data[:, 0], temps) & (data[:, 3] > 0)
    return m & ~((data[:, 3] < noise_floor) & (data[:, 0] >= T_noise))


def load_self_field_correction(dataset, data=None, path=None):
    """The shipped correction of an RRI dataset (``data/fits/<dataset>_self_field.json``) as a
    ``SelfFieldCorrection``. ``data``: the dataset as from ``rri.load`` (loaded if not given)."""
    from . import DATA_DIR, rri

    raw = rri.load(dataset) if data is None else data
    d = json.loads(Path(path or DATA_DIR / "fits" / f"rri_{dataset}_self_field.json").read_text())
    if d["rows"] != len(raw):
        raise ValueError(f"the correction has {d['rows']} rows, the dataset {len(raw)}")
    return SelfFieldCorrection(raw, d["factor"], d["n_ratio"], d["info"])


# ----------------------------------------------------------------------------------- the Pracht form (D26)
def fit_pracht(data, temps=None, B_max=None, start=None, max_nfev=400, dataset="", verbose=False, *, self_field=None):
    """Fit the closed-form law of D. Pracht et al. (``materials.pracht``) to a dataset: ONE least squares over all
    temperatures, since the form is closed in T (88 weights and angular numbers, Tc and gamma).

    self_field  REQUIRED, as for ``fit_ic`` (DECISIONS D26; ask the user)
    temps       set temperatures to use (default: all with a surface of data, as ``fit_ic``)
    B_max       leave out points above this applied field (for hold-out tests of the extrapolation)
    start       start vector (default ``pracht.start_from_slide()``)
    Residual: ln(Ic + 1 A/cm), as ``fit_ic``; points are selected as ``select`` does. Returns a dict for
    ``pracht.PrachtFit``: parameters, the median and 95th percentile of the relative error |fit/data - 1| (the
    measures of the talk), rms in ln Ic overall and per temperature, coefficients at their bounds.
    """
    from . import pracht

    data, kind = _self_field_data(data, self_field, "fit_pracht")
    t0 = time.time()
    Ts = temperatures(data) if temps is None else [float(T) for T in temps]
    m = _selected_rows(data, Ts)
    if B_max is not None:
        m &= data[:, 1] <= B_max
    d = data[m]
    T, B, ang, y = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    nw = len(pracht.weight_names())
    lo = np.r_[np.full(nw, -60.0), [2.0, -1.5, 80.0, 5.0, 85.0, 1.0]]
    hi = np.r_[np.full(nw, 60.0), [30.0, 1.5, 100.0, 60.0, 95.0, 10.0]]

    def res(p):
        return np.log(pracht.ic_per_width(pracht.unpack(p), T, B, ang) + EPS) - np.log(y + EPS)

    x0 = np.clip(pracht.start_from_slide() if start is None else np.asarray(start, float), lo + 1e-9, hi - 1e-9)
    r = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev, verbose=2 if verbose else 0)
    e = res(r.x)
    rel = np.abs(pracht.ic_per_width(pracht.unpack(r.x), T, B, ang) / y - 1.0)
    return dict(law="Pracht", names=pracht.NAMES, p=[float(v) for v in r.x], frozen=pracht.FROZEN,
                ranges={k: list(v) for k, v in pracht.RANGES.items()}, T_range=[float(min(Ts)), float(max(Ts))],
                B_range=[float(B.min()), float(B.max())], rms=float(np.sqrt(np.mean(e**2))),
                median=float(np.median(rel)), p95=float(np.percentile(rel, 95)), npts=len(y),
                rms_by_T={f"{Tk:g}": float(np.sqrt(np.mean(e[T == Tk] ** 2))) for Tk in Ts},
                at_bound=[n for n, v, a, b in zip(pracht.NAMES, r.x, lo, hi) if min(v - a, b - v) < 1e-6],
                provenance=dict(dataset=dataset, fitted=time.strftime("%Y-%m-%d"), wall_s=round(time.time() - t0, 1),
                                residual="ln(Ic + 1 A/cm)", converged=bool(r.success), nfev=int(r.nfev),
                                kernels="rebco_ai's choices, see materials/pracht.py"), **kind)  # fmt: skip
