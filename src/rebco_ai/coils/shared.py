"""The critical current and the margins of tapes that share their current: where the current moves.

An LTS strand quenches as a whole, and a transposed cable with it, so its margin is that of its worst point under
a uniform current density. A tape is different: its current moves across the width, and between the tapes of a
cable that are joined, until the electric field is the same everywhere in what shares the current. With the
power law that state is

    K(x) = P Kc(B(x), T),      P = I / Ic,      Ic = integral of Kc(B, T) over what shares,      E = Ec P^n,

one number P per sharing unit (a tape, or the tapes of a cable), and the critical current is where P = 1: the
whole unit at the criterion. This is the fully penetrated state, the one a ramp ends in; the screening currents
of a ramp that stopped below it are not in it, so below Ic the numbers are a distance to the criterion, not the
current distribution of the day.

Four definitions (DECISIONS D90), ``criterion``:

    "self-consistent"  the shared state with the field its own currents make: K = P Kc(B) in every unit and B
                       the field of those K. The model of Zermeno, Sirois and Grilli (Supercond. Sci. Technol.
                       28 (2015) 085004), a fixed point.
    "shared"           the shared state in the DESIGN field, that of uniform currents. One integral per unit.
    "uniform"          as for LTS: a uniform current, and the unit is critical when its worst point is.
    "perpendicular"    "uniform" with the field along the tape's normal alone.

and five margins of every unit, all with the power law's Kc(Bt, Bn, T) as the only thing asked of the conductor
(any fit; every search is a bisection of a quantity that is monotonic):

    fraction, Ic, dI   I / Ic, Ic and Ic - I at this field and temperature
    load_line, margin  the fraction of the load line in use (all currents and the field with them scaled
                       together until the unit is critical) and 1 minus it
    dT, T_cs           the temperature margin and the current-sharing temperature, at this current and field
    B_factor, dB       the factor on the field at this current and temperature, and (factor - 1) times the
                       largest field on the unit
    dh                 the enthalpy between T and T_cs (J/m^3 of tape), where the tape has a layup

Every margin but the load line takes the field of the operating state as given: for "self-consistent" the field
of the shared state at the operating current. The load line of "self-consistent" solves the shared state at
every current on the way, all units together, and reads for each unit where its P passes 1; a unit that passes
first goes on above 1, as the power law allows, which is the load line of a turn that is not the coil's weakest.

What makes it fast: the field is linear in the line currents, so the part that changes when the current moves is
a matrix G kept once (dense up to ``dense`` lines, beyond that only between lines closer than ``reach``; the
field of everything further away is that of the uniform currents: a unit's current stays the same when it
moves, so what is left out falls with the distance as a dipole's field). A fixed-point step is then one product
with G. A cross-section with mirror planes is solved on its symmetric part, the images in G."""

import warnings

import numba as nb
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

__all__ = ["CRITERIA", "SharedCurrent", "line_pairs", "near_operator", "segment_pairs"]

CRITERIA = ("self-consistent", "shared", "uniform", "perpendicular")
KEYS = ("K", "Kc", "use", "fraction", "Ic", "dI", "load_line", "margin", "dT", "T_cs", "B_factor", "dB", "dh")


@nb.njit(parallel=True, cache=True)
def segment_pairs(S0, S1, X, ii, jj):
    """(k, 3): B (T) at X[ii] of 1 A in the straight pieces S0[jj] -> S1[jj], the closed form of
    ``kernels.segments``; zero on a piece's own line."""
    out = np.zeros((len(ii), 3))
    for k in nb.prange(len(ii)):
        i, j = ii[k], jj[k]
        ax, ay, az = S0[j, 0] - X[i, 0], S0[j, 1] - X[i, 1], S0[j, 2] - X[i, 2]
        bx, by, bz = S1[j, 0] - X[i, 0], S1[j, 1] - X[i, 1], S1[j, 2] - X[i, 2]
        na, nb_ = np.sqrt(ax * ax + ay * ay + az * az), np.sqrt(bx * bx + by * by + bz * bz)
        den = na * nb_ * (na * nb_ + ax * bx + ay * by + az * bz)
        if den > 1e-14 * (na * nb_) ** 2:
            f = 1e-7 * (na + nb_) / den
            out[k, 0], out[k, 1], out[k, 2] = f * (ay * bz - az * by), f * (az * bx - ax * bz), f * (ax * by - ay * bx)
    return out


def line_pairs(P, X, ii, jj):
    """(k, 3): B (T) at X[ii] of 1 A along +z in the long lines at P[jj] (points of the plane, z = 0)."""
    d = X[ii, :2] - P[jj, :2]
    r2 = np.sum(d * d, axis=1)
    out = np.zeros((len(ii), 3))
    ok = r2 > 0.0
    out[ok, 0], out[ok, 1] = -2e-7 * d[ok, 1] / r2[ok], 2e-7 * d[ok, 0] / r2[ok]
    return out


class _Near:
    """The field at the lines of the lines' own currents, as far as it is kept: ``apply(c)`` -> (N, 3)."""

    def __init__(self, parts, pairs, dense):
        self.parts, self.pairs, self.dense = parts, pairs, dense

    def apply(self, c):
        return np.stack([g @ c for g in self.parts], axis=1)

    def megabytes(self):
        return sum(g.nbytes if self.dense else g.data.nbytes + g.indices.nbytes + g.indptr.nbytes for g in self.parts) / 1e6


def near_operator(X, terms, reach, dense=3000, corrections=None):
    """G: the field at the lines' points X (N, 3) per ampere in each line. terms: [(P, kernel, own)], the
    lines' places P (N, 3) as sources (the lines themselves, then their mirror images if the cross-section has
    any), kernel(ii, jj) -> (k, 3) the field at X[ii] of the source jj, and own: True where source i is line i
    itself, which makes no field at its own place. All pairs for N <= dense, else the pairs closer than
    ``reach`` (m). corrections: (ii, jj, values (k, 3)) added."""
    N = len(X)
    tree = None if N <= dense else cKDTree(X)
    I, J, V = [], [], []
    for P, kernel, own in terms:
        if N <= dense:
            ii, jj = np.nonzero(~np.eye(N, dtype=bool) if own else np.ones((N, N), bool))
        else:
            near = tree.sparse_distance_matrix(cKDTree(P), float(reach), output_type="coo_matrix")
            keep = near.row != near.col if own else np.ones(near.nnz, bool)
            ii, jj = near.row[keep], near.col[keep]
        ii, jj = np.ascontiguousarray(ii, np.int64), np.ascontiguousarray(jj, np.int64)
        I.append(ii), J.append(jj), V.append(kernel(ii, jj))
    if corrections is not None:
        I.append(corrections[0]), J.append(corrections[1]), V.append(corrections[2])
    ii, jj, v = np.concatenate(I), np.concatenate(J), np.concatenate(V)
    if N <= dense:
        G = np.zeros((3, N, N))
        for a in range(3):
            np.add.at(G[a], (ii, jj), v[:, a])
        return _Near(list(G), len(ii), True)
    return _Near([sparse.csr_matrix((v[:, a], (ii, jj)), shape=(N, N)) for a in range(3)], len(ii), False)


def _bisect(g, lo, hi, log=False, iterations=60):
    """Where g, which FALLS along the interval, passes zero; per entry. nan where it does not change sign."""
    a, b = (np.log(lo), np.log(hi)) if log else (np.array(lo, float), np.array(hi, float))
    val = (lambda m: g(np.exp(m))) if log else g
    ga, gb = val(a), val(b)
    for _ in range(iterations):
        m = 0.5 * (a + b)
        pos = val(m) > 0.0
        a, b = np.where(pos, m, a), np.where(pos, b, m)
    m = 0.5 * (a + b)
    return np.where((ga > 0.0) & (gb <= 0.0), np.exp(m) if log else m, np.nan), ga, gb


class SharedCurrent:
    """The lines of tapes and what they share.

    G: ``near_operator``; B_uniform (N, 3): the field at the lines at the operating point with the currents
    uniform, everything included that counts (other conductors, a background field, the self-field rule);
    normal (N, 3): the tape's normal at each line; dw (N,): the width a line stands for (m); unit (N,): the
    number of the unit a line shares its current in; I_unit (U,): the units' currents (A, >= 0) and sign_unit
    their directions; kc(Bt, Bn, T) -> Kc (A/m) of all N lines, T per line (nan where none was given);
    T_unit (U,): K or nan; enthalpy: None or a function of (U,) temperatures -> J/m^3 (nan where unknown)."""

    def __init__(self, G, B_uniform, normal, dw, unit, I_unit, sign_unit, kc, T_unit, enthalpy=None):
        self.G, self.B_uniform, self.normal, self.dw, self.unit = G, np.asarray(B_uniform, float), normal, np.asarray(dw, float), np.asarray(unit, np.int64)
        self.I, self.sign, self.kc, self.T, self.enthalpy = np.asarray(I_unit, float), np.asarray(sign_unit, float), kc, np.asarray(T_unit, float), enthalpy
        self.U = len(self.I)
        self.W = np.bincount(self.unit, self.dw, self.U)
        self.c_uniform = (self.sign * self.I / self.W)[self.unit] * self.dw
        self.B_fix = self.B_uniform - G.apply(self.c_uniform)
        self.iterations = 0

    def _kc(self, B, T_unit, perpendicular=False):
        Bn = np.sum(B * self.normal, axis=1)
        Bt = np.zeros(len(B)) if perpendicular else np.sqrt(np.maximum(np.sum(B * B, axis=1) - Bn * Bn, 0.0))
        return np.maximum(np.asarray(self.kc(Bt, Bn, T_unit[self.unit]), float) * np.ones(len(B)), 0.0)

    def _capacity(self, kc, how):
        """What a unit can carry (A): the integral of Kc ("sum"), or its width times the least Kc ("min")."""
        if how == "sum":
            return np.bincount(self.unit, kc * self.dw, self.U)
        least = np.full(self.U, np.inf)
        np.minimum.at(least, self.unit, kc)
        return self.W * least

    def state(self, lam=1.0, start=None, tol=1e-10, max_iterations=300, damping=0.7):
        """The shared state with its own field at ``lam`` times all currents: (line currents c (A, signed), P per
        unit, Kc per line, B (N, 3))."""
        c = lam * self.c_uniform if start is None else start
        P_old = None
        for it in range(max_iterations):
            B = lam * self.B_fix + self.G.apply(c)
            kc = self._kc(B, self.T)
            with np.errstate(divide="ignore", invalid="ignore"):
                P = np.where(self.I > 0.0, lam * self.I / self._capacity(kc, "sum"), 0.0)
            target = (self.sign * P)[self.unit] * kc * self.dw
            self.iterations += 1
            if not np.all(np.isfinite(target)):
                return target, P, kc, B  # a unit without any critical current left: P is infinite there
            if P_old is not None and np.max(np.abs(P - P_old)) <= tol * max(np.max(P), 1e-300):
                return target, P, kc, B
            P_old, c = P, c + damping * (target - c)
        warnings.warn(f"SharedCurrent: the shared state did not settle in {max_iterations} steps (last change of P {np.max(np.abs(P - P_old)) / max(np.max(P), 1e-300):.1e})", stacklevel=2)
        return target, P, kc, B

    def _load_line_self_consistent(self, P1, c1, ratio=1.05, max_steps=400):
        """Per unit, the factor on all currents at which its P passes 1 (inf if it never does)."""
        live = self.I > 0.0
        lam = min(1.0, 1.0 / max(np.max(P1[live]), 1e-300)) if np.any(live) else 1.0
        c, P, *_ = self.state(lam, start=lam * c1)
        at = np.full(self.U, np.inf)
        at[live & (P >= 1.0)] = lam
        for _ in range(max_steps):
            if not np.any(live & np.isinf(at)):
                break
            lam_new = lam * ratio
            c, P_new, *_ = self.state(lam_new, start=c * ratio)
            if not np.all(np.isfinite(c)):
                c = lam_new * self.c_uniform
            with np.errstate(divide="ignore", invalid="ignore"):
                crossed = live & np.isinf(at) & (P_new >= 1.0)
                f = -np.log(P) / (np.log(P_new) - np.log(P))
            at[crossed] = lam * ratio ** np.clip(f[crossed], 0.0, 1.0)
            lam, P = lam_new, P_new
        return at

    def margins(self, criterion="self-consistent", T_max=95.0):
        """dict: per line (N,) the entries of ``KEYS``, the unit's value repeated on its lines (K, Kc and
        ``use`` = K / Kc are the line's own), ``B`` (N, 3), the field they were taken in, and ``units``, the same
        per unit."""
        if criterion not in CRITERIA:
            raise ValueError(f"criterion is one of {CRITERIA}, not {criterion!r}")
        perp, how = criterion == "perpendicular", "sum" if criterion in ("self-consistent", "shared") else "min"
        live = self.I > 0.0
        if criterion == "self-consistent":
            c, P, kc, B = self.state(1.0)
        else:
            B = self.B_uniform
            kc = self._kc(B, self.T, perp)
        cap = lambda field, T=self.T: self._capacity(self._kc(field, T, perp), how)
        Ic = cap(B)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(live, self.I / Ic, 0.0)
            K = (frac[self.unit] * kc) if how == "sum" else (self.I / self.W)[self.unit] * np.ones(len(kc))
            use = np.where(kc > 0.0, K / np.where(kc > 0.0, kc, 1.0), np.inf)
            if criterion == "self-consistent":
                load = np.where(live, 1.0 / self._load_line_self_consistent(P, c), 0.0)
            else:  # the field is proportional to the currents: I / s = capacity(B / s)
                s, ga, gb = _bisect(lambda s: self.I - s * cap(B / s[:, None][self.unit]), np.full(self.U, 1e-6), np.full(self.U, 1e6), log=True)
                load = np.where(live, np.where(np.isnan(s), np.where(ga <= 0.0, 0.0, np.inf), s), 0.0)
            # the temperature margin: at this current and field
            known = np.isfinite(self.T) & (float(T_max) > self.T)
            T_lo, T_hi = np.where(known, self.T, 1.0), np.where(known, float(T_max), 2.0)
            T_cs, ga, gb = _bisect(lambda T: cap(B, T) - self.I, T_lo, T_hi)
            moved = cap(B, T_lo + 1e-3 * (T_hi - T_lo)) != Ic
            T_cs = np.where(known & moved & live, T_cs, np.nan)
            # the factor on the field, at this current and temperature
            mu, ga, gb = _bisect(lambda m: cap(m[:, None][self.unit] * B) - self.I, np.full(self.U, 1e-3), np.full(self.U, 1e3), log=True)
            mu = np.where(live, np.where(np.isnan(mu), np.where(gb > 0.0, np.inf, np.nan), mu), np.inf)
        peak = np.zeros(self.U)
        np.maximum.at(peak, self.unit, np.linalg.norm(B, axis=1))
        dh = np.full(self.U, np.nan)
        if self.enthalpy is not None:
            ok = np.isfinite(T_cs)
            if np.any(ok):
                dh[ok] = (np.asarray(self.enthalpy(np.where(ok, T_cs, self.T)), float) - np.asarray(self.enthalpy(self.T), float))[ok]
        units = dict(fraction=frac, Ic=Ic, dI=Ic - self.I, load_line=load, margin=1.0 - load, dT=T_cs - self.T, T_cs=T_cs, B_factor=mu, dB=(mu - 1.0) * peak, dh=dh, I=self.I, T=self.T, B_peak=peak)
        out = {key: units[key][self.unit] for key in KEYS if key in units}
        return dict(out, K=K, Kc=kc, use=use, B=B, units=units, criterion=criterion, iterations=self.iterations)
