"""Small-signal frequency response of a 3D sheet model, and coupling time constants from it.

At a small field amplitude the superconducting regions carry their currents without loss and the losses are those
of the normal regions that the coupling currents cross (grooves, copper, contacts). The model is then linear:

    (i omega M + S + C) x = - i omega Phi,        S = sum over triangles of area x rho_e x grad-grad

with rho_e the sheet resistance of the element's law where it is ohmic, and a very small ``rho_sc`` where it is
a power law (a perfect conductor would make S singular on the screening currents of a filament; 1e-9 of the
smallest ohmic sheet resistance by default). C is the model's linear part (contacts, a volume conductor).
Time dependence e^{+i omega t}; the loss per cycle is pi / omega x^H (S + contact form + volume resistance) x.

A single coupling mode gives a Debye curve, Q(f) = Q_p 2 omega tau / (1 + (omega tau)^2), which ``debye_fit``
fits; Q_p is the loss per cycle at the peak, omega tau = 1. The geometry factor of the coupling loss in the
convention of N. Amemiya et al. (Supercond. Sci. Technol. 35 (2022) 025003, eq. for Q_c) is
A_c' = 4 mu0 Q_p / B_m^2 with Q_p per unit length.

Ported from ``striation/ac_tools.py`` of the research code (there for the sheet model with images only).
"""

import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import least_squares

from ..linalg.factor import factorize
from ..linalg.gmres import basis_size, fgmres_continued

__all__ = ["debye_fit", "frequency_response", "small_signal_resistance"]


def small_signal_resistance(model, rho_sc=None):
    """Per triangle: the sheet resistance (ohm) of the linearised model. Ohmic laws as they are; power laws
    rho_sc (default 1e-9 of the smallest ohmic one)."""
    rho = np.full(model.mesh.Ne, np.nan)
    for r, law in model.laws.items():
        el = model.rsel[r]
        if not model.stiff[el[0]]:
            rho[el] = law.E(np.ones(len(el)), model.kc[el], model.aux[el] if hasattr(law, "aux") else None)[1]
    if rho_sc is None:
        if np.all(np.isnan(rho)):
            raise ValueError("no ohmic region in the model: give rho_sc")
        rho_sc = 1e-9 * float(np.nanmin(rho))
    rho[np.isnan(rho)] = rho_sc
    return rho


def frequency_response(model, freqs, B=None, source_currents=None, rho_sc=None, tol=1e-8, verbose=False):
    """The linear response of ``model`` (a ``Model3D``) to a uniform field of amplitude B (3,) tesla and/or source
    currents, at each frequency (Hz). Returns a list of dicts: f, x (complex amplitudes of the state), Q (loss
    per cycle in the model's domain, J), Q_sheets, Q_contacts, Q_volume, m (complex moment per period along the
    model's periodic axis if it has periodic images, else the moment), gmres (iterations; 0 on the dense path)."""
    N, m = model.N, model.mesh
    rho = small_signal_resistance(model, rho_sc)
    S = sum(GT @ sp.diags(m.area * rho) @ G for G, GT in zip(model.Gx, model.GxT, strict=True)).tocsr()
    A0 = (S if model.Lin is None else S + model.Lin)[:N][:, :N].tocsc()
    phi = np.zeros(N + model.nt, complex)
    if B is not None:
        phi = phi + model.b_all @ np.asarray(B)
    if source_currents is not None:
        phi = phi + model.src_phi @ np.asarray(source_currents)
    out = []
    for f in np.atleast_1d(freqs):
        w = 2.0 * np.pi * float(f)
        rhs = -1j * w * phi[:N]
        its = 0
        if not model.compressed:
            x = np.linalg.solve(1j * w * model.M + A0.toarray(), rhs)
        else:
            Aw = (1j * w * model.Mn + A0).tocsc()
            lu = factorize(Aw, lambda Aw=Aw: spla.splu(Aw, permc_spec="COLAMD"))  # dense LAPACK where the near field is dense enough
            pad = np.zeros(N + model.nt)

            def Mv(v, pad=pad):
                pad[:N] = v
                return model.Mv(pad)[:N]

            op = lambda v, w=w: 1j * w * (Mv(np.ascontiguousarray(v.real)) + 1j * Mv(np.ascontiguousarray(v.imag))) + A0 @ v
            # The package's GMRES: right-preconditioned, so the residual it stops on is the true one, and with a basis
            # by memory in place of a restart at 100. Until 0.122.0 scipy's, preconditioned from the left (it stopped on
            # the preconditioned residual and the true one was checked afterwards) and restarted 10 times at most.
            x, its, ok, res, _ = fgmres_continued(op, lu.solve, rhs, eta=tol, m=basis_size(N, itemsize=16), atol=0.0, passes=4)
            if not ok:
                warnings.warn(f"frequency_response: GMRES stopped after {its} iterations with a relative residual of {res:.1e} (asked {tol:g}) "
                              f"at {f:g} Hz; the loss returned for this frequency is not converged.", stacklevel=2)  # fmt: skip
        xf = np.zeros(N + model.nt, complex)
        xf[:N] = x
        quad = lambda Mat, w=w, xf=xf: float(np.pi / w * np.real(np.conj(xf) @ (Mat @ xf)))
        Qs = quad(S)
        Qc = quad(model.Lc) if model.Lc is not None else 0.0
        Qv = quad(model.Rvol) if model.Rvol is not None else 0.0
        mom = model.moment(xf.real) + 1j * model.moment(xf.imag)
        out.append(dict(f=float(f), x=xf, Q=Qs + Qc + Qv, Q_sheets=Qs, Q_contacts=Qc, Q_volume=Qv, m=mom, gmres=its))
        if verbose:
            print(f"  f = {f:.4g} Hz: Q = {Qs + Qc + Qv:.4e} J per cycle, GMRES {its}", flush=True)
    return out


def debye_fit(f, Q):
    """Fit Q(f) = Q_p 2 omega tau / (1 + (omega tau)^2), omega = 2 pi f, in the logarithm. Returns Q_p (the
    loss per cycle at the peak) and tau (s)."""
    f, Q = np.asarray(f, float), np.asarray(Q, float)
    w = 2.0 * np.pi * f
    i = int(np.argmax(Q))

    def res(p):
        Qp, lt = p
        wt = w * np.exp(lt)
        return np.log(Qp * 2.0 * wt / (1.0 + wt**2)) - np.log(Q)

    r = least_squares(res, [Q[i], np.log(1.0 / w[i])], bounds=([1e-300, -np.inf], [np.inf, np.inf]))
    return float(r.x[0]), float(np.exp(r.x[1]))
