"""Critical sheet current density models: ``kc(Bt, Bn, T) -> A/m``.

A sheet element carries a current density K (A/m of width). ``Bt`` is the field component in the sheet plane
(perpendicular to the current) and ``Bn`` the component normal to the sheet, i.e. along the c-axis, both in
tesla. Every model includes ``layers``, the number of REBCO layers one sheet stands for.

Ported from ``sc2d/materials.py`` of the research code; reproduces it to round-off
(``tests/unit/test_materials_ic.py``).
"""

import numpy as np

from .provenance import Documented, Source


class KcConst(Documented):
    """Field-independent Kc."""

    field_dependent = False  # lets a solver skip the dKc/dB Newton term
    source = Source("constant, user input", "any")

    def __init__(self, kc0):
        self.kc0 = float(kc0)

    def __call__(self, Bt, Bn, T=None):
        return np.full(np.shape(Bt), self.kc0)


class KcKim(Documented):
    """Kim-like law, Jc = Jc0 / (1 + sqrt((k B_par)^2 + B_perp^2 + Beps^2) / B0)^alpha; Kc = Jc delta layers."""

    field_dependent = True
    source = Source(
        "PSI, 'FEM modelling benchmark of ReBCO cables for HTS HFM', 25 July 2024",
        "self field of a 5-tape stack at the benchmark temperature; no temperature dependence",
        notes="Benchmark law, not a conductor characterisation.",
    )

    def __init__(self, Jc0=3e11, B0=42.65e-3, alpha=0.7, k=0.29515, delta=2e-6, Beps=2e-3, layers=1.0):
        self.Jc0, self.B0, self.alpha, self.k, self.delta, self.Beps, self.layers = Jc0, B0, alpha, k, delta, Beps, layers

    def __call__(self, Bt, Bn, T=None):
        Bm = np.sqrt((self.k * Bt) ** 2 + Bn**2 + self.Beps**2)
        return self.Jc0 / (1.0 + Bm / self.B0) ** self.alpha * self.delta * self.layers


FLEITER = dict(Tc0=93.0, n=1.0, n1=1.4, n2=4.45, pab=1.0, qab=3.0, Bi0ab=250.0, a=0.1, gab=1.63, aab=1.6e14,
               pc=0.5, qc=2.5, Bi0c=140.0, gc=2.44, ac=7.2e12, g0=0.1, g1=0.25, g2=0.06, g3=0.058, nu=1.85)  # fmt: skip


class KcFleiter(Documented):
    """Fleiter-Ballarino Jc(B, theta, T) with the two low-field repairs of the HTS14 benchmark.

    The original c-axis term goes as 1/B and is 24 times the data at 0.1 T. Screening currents live in
    low-field regions, so the law is used with |B|_eff = sqrt(B^2 + Beps^2) (Beps = 0.6 T) and capped at the
    ab-plane value, Jc <= Jc,ab (``cap``). Kc = Jc delta layers. The temperature is fixed at construction.
    """

    field_dependent = True
    source = Source(
        "Functional form: J. Fleiter, A. Ballarino, 'Parameterization of the critical surface of REBCO conductors "
        "from Fujikura', CERN TE-MSC Internal Note 2014-24, EDMS 1426239. PARAMETERS: NOT the note's. Those of "
        "the HTS14 block-coil benchmark (GetDP model coil_ta.pro), refitted at 20 K to Robinson Research "
        "Institute dataset 23536374, with the benchmark's low-field treatment (Beps, cap)",
        "20 K only, 0-8 T: within 8 % of dataset 23536374 there. At other temperatures the law does NOT follow "
        "that dataset (+56 % at 40 K, up to a factor 3 at 77.5 K)",
        notes="Differs from the note's table 2 in g0 (0.1, note 0.03), qab (3, note 5), ac (7.2e12, note 1.86e12 "
        "A T/m^2), aab (1.6e14, note 6.83e13 A T/m^2) and delta (1.9 um, note 2 um). The note's own fit is to a "
        "Fujikura tape, 0.5-17 T, 4.2-77 K. Without Beps and cap the law diverges below ~1 T. delta is the "
        "effective REBCO thickness: it sets the loss amplitude strongly (1.35 -> 2.7 um nearly halves it).",
    )

    def __init__(self, T=20.0, delta=1.9e-6, Beps=0.6, layers=1.0, p=FLEITER, cap=True):
        self.T, self.delta, self.Beps, self.layers, self.p, self.cap = T, delta, Beps, layers, dict(p), cap

    def jc(self, Bm, th_c):
        """Jc in A/m^2 at |B|_eff = Bm (T) and angle th_c (rad) between B and the c-axis."""
        p = self.p
        t = self.T / p["Tc0"]
        Bic = p["Bi0c"] * (1 - t ** p["n"])
        fab = (1 - t ** p["n1"]) ** p["n2"] + p["a"] * (1 - t ** p["n"])
        Biab = p["Bi0ab"] * fab
        bc = np.minimum(Bm / Bic, 0.999999)
        bab = np.minimum(Bm / Biab, 0.999999)
        Jcc = p["ac"] / Bm * bc ** p["pc"] * (1 - bc) ** p["qc"] * (1 - t ** p["n"]) ** p["gc"]
        Jcab = p["aab"] / Bm * bab ** p["pab"] * (1 - bab) ** p["qab"] * fab ** p["gab"]
        g = p["g0"] + p["g1"] * np.exp(-p["g2"] * np.exp(p["g3"] * self.T) * Bm)
        J = Jcc + (Jcab - Jcc) / (1 + np.abs((th_c - np.pi / 2) / g) ** p["nu"])
        return np.minimum(J, Jcab) if self.cap else J

    def __call__(self, Bt, Bn, T=None):
        Bm = np.sqrt(Bt**2 + Bn**2 + self.Beps**2)
        th_c = np.arctan2(np.abs(Bt), np.abs(Bn) + 1e-12)
        return self.jc(Bm, th_c) * self.delta * self.layers


class KcTable(Documented):
    """Bilinear table of Kc per layer (A/m) against |B| (T) and the angle from the sheet normal (deg, 0..90).

    The angle is folded to [0, 90], which is exact for face-to-face tape pairs and an average otherwise.
    Outside the table's field range the end values are held. Result is scaled by ``layers * s_T``.
    """

    field_dependent = True

    def __init__(self, Bs, ths, tab, layers=1.0, s_T=1.0, source=None):
        self.B = np.asarray(Bs, float)
        self.th = np.asarray(ths, float)
        self.tab = np.asarray(tab, float)
        self.layers, self.s_T = layers, s_T
        self.source = source or Source("user-supplied table", f"|B| {self.B[0]:g}-{self.B[-1]:g} T, held outside")

    def __call__(self, Bt, Bn, T=None):
        Bm = np.hypot(Bt, Bn)
        cos = np.abs(Bn) / np.maximum(Bm, 1e-12)
        th = np.degrees(np.arccos(np.clip(cos, 0, 1)))
        Bc = np.clip(Bm, self.B[0], self.B[-1])
        i = np.clip(np.searchsorted(self.B, Bc) - 1, 0, len(self.B) - 2)
        wB = (Bc - self.B[i]) / (self.B[i + 1] - self.B[i])
        j = np.clip(np.searchsorted(self.th, th) - 1, 0, len(self.th) - 2)
        wt = (th - self.th[j]) / (self.th[j + 1] - self.th[j])
        v = (1 - wB) * ((1 - wt) * self.tab[i, j] + wt * self.tab[i, j + 1]) + wB * (
            (1 - wt) * self.tab[i + 1, j] + wt * self.tab[i + 1, j + 1]
        )
        return self.layers * self.s_T * v
