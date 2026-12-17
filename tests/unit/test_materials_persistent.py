"""The filament magnetisation with history (``materials.persistent``) and its coupling into the strand system."""

import numpy as np
from scipy.integrate import quad

from rebco_ai.em2d.strands import StrandDynamics, StrandOperators
from rebco_ai.materials.persistent import DEPTH, MU0, FilamentMagnetisation

R = 3e-6


def jc(B, T):
    """An invented surface with the 1 / sqrt(B) the model assumes locally, falling to zero at 12 T."""
    return 4e9 / np.sqrt(B) * np.maximum(1.0 - B / 12.0, 0.0)


def walk(pc, fields):
    st, out = pc.start(1), []
    for b in fields:
        out.append(MU0 * pc.magnetisation(np.array([b]), st)[0])
        st = pc.commit(np.array([[0.0, b]]), st)
    return np.array(out), st


def test_one_layer_is_the_model_integral():
    """A virgin filament in a rising field: mu0 M = -mu0 F r (4 / pi) int_0^q (1 - q')^2 (B^1.5 - c q')^(-1/3) dq' with
    q = min(1, B^1.5 / c), by quadrature (1e-5 asked: adaptive quadrature at the integrable singularity of a partly
    penetrated filament reaches 1e-6; the fully penetrated cases agree to 1e-10)."""
    pc = FilamentMagnetisation(jc, 4.2, R, 1.0)
    for b in (0.003, 0.02, 0.4, 5.0):
        F = jc(b, 4.2) * np.sqrt(b)
        c = 1.5 * MU0 * F * DEPTH * R
        q = min(1.0, b**1.5 / c)
        ref = -MU0 * F * R * 4 / np.pi * quad(lambda x, b=b, c=c: (1 - x) ** 2 * max(b**1.5 - c * x, 0.0) ** (-1 / 3), 0, q, epsabs=0, epsrel=1e-11, limit=200)[0]
        assert abs(walk(pc, [b])[0][0] / ref - 1) < (1e-5 if q < 1 else 1e-9)
        assert (q < 1) == (b < 0.1)  # the first two are partly penetrated, the others fully


def test_the_loop_closes_and_a_minor_loop_is_forgotten():
    """0 -> 8 -> 0.3 -> 8 T: diamagnetic going up, paramagnetic coming down, back on the same value at 8 T. An excursion
    of 1 mT and back (8 -> 7.999 -> 7.9995 -> 7.999 -> 8; at 8 T a reversal takes the whole filament within 2 mT) leaves no trace (return-point memory: rounding), and the stack is back to one entry."""
    pc = FilamentMagnetisation(jc, 4.2, R, 1.0)
    up = np.linspace(0, 8, 401)[1:]
    dn = np.linspace(8, 0.3, 386)[1:]
    path = np.r_[up, dn, dn[::-1][1:], 8.0]
    M, st = walk(pc, path)
    assert M[200] < 0 < M[400 + 300] and abs(M[-1] / M[399] - 1) < 1e-12
    st2 = st
    for b in (7.999, 7.9995, 7.999, 8.0):
        st2 = pc.commit(np.array([[0.0, b]]), st2)
    assert st2["L"][0] == 1 and abs(pc.magnetisation(np.array([8.0]), st2)[0] / pc.magnetisation(np.array([8.0]), st)[0] - 1) < 1e-12
    mid = pc.commit(np.array([[0.0, 7.999]]), st)
    assert mid["L"][0] == 2 and st["L"][0] == 1  # a trial or a commit never changes the state it started from


def test_moment_and_its_derivative():
    """m is along B; dm/dB against a centred difference of m (1e-5 asked: the derivative is itself a difference)."""
    pc = FilamentMagnetisation(jc, 4.2, R, 2e-7)
    st = pc.start(3)
    st = pc.commit(np.array([[0.0, 2.0], [1.0, 1.0], [0.01, 0.0]]), st)
    B = np.array([[0.3, 1.9], [0.5, 0.6], [0.02, 0.01]])
    m, D = pc.moment(B, st)
    assert np.abs(m[:, 0] * B[:, 1] - m[:, 1] * B[:, 0]).max() < 1e-12 * np.abs(m).max() * np.abs(B).max()
    for j in range(2):
        d = np.zeros((3, 2))
        d[:, j] = 1e-6
        fd = (pc.moment(B + d, st)[0] - pc.moment(B - d, st)[0]) / 2e-6
        assert (np.abs(D[:, :, j] - fd).max(axis=1) < 1e-5 * np.abs(D).max(axis=(1, 2))).all()


def test_coupled_with_the_strands_by_newton():
    """Sixty strands in a field cycle with persistent and interfilament currents. The dense Newton and the iterative
    one give the same state (1e-7 asked of the field in the strands), and the field in a strand differs from the
    applied one by its own and its neighbours' magnetisation (tens of mT with this invented surface)."""
    rng = np.random.default_rng(3)
    g = np.array([(i, j) for i in range(10) for j in range(6)], float) * 1.1e-3
    xy = g + rng.uniform(-2e-5, 2e-5, g.shape)
    cyc = lambda t: np.interp(t, [0, 1, 2, 3], [0, 3.0, 0.2, 3.0])
    src = lambda t: (np.c_[np.zeros(60), np.full(60, cyc(t))], -xy[:, 0] * cyc(t))
    res = []
    for dense in (True, False):
        sd = StrandDynamics(StrandOperators(xy, 4e-4), src, tau=0.02, pc=FilamentMagnetisation(jc, 4.2, R, 0.3 * np.pi * 4e-4**2))
        sd.dense_newton = 300 if dense else 0
        res.append(sd.run(np.linspace(0, 3, 61)))
        assert sd.stats["gmres_fail"] == 0 and sd.stats["newton"] < 8 * sd.stats["steps"]
    for k in (5, 20, 40, 60):
        assert np.abs(res[0][k]["B"] - res[1][k]["B"]).max() < 1e-7 * np.abs(res[0][k]["B"]).max()
    s = res[0][40]
    own = np.abs(s["B"][:, 1] - cyc(s["t"])).max()
    assert 1e-3 < own < 0.1
    assert sum(q["P_pc"].sum() for q in res[0][40:]) > 0  # work is done on the filaments over the closed part of the cycle
