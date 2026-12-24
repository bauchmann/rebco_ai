"""Heat on coupled lines with an h-p mesh per line (``thermal.lines``): the space, the competition between cutting
and raising the degree, heat conservation, lines with different meshes."""

import numpy as np
import pytest

from rebco_ai.thermal.lines import LineMesh, Lines, shapes

ONE = lambda T, ln: (T, np.ones_like(T))  # enthalpy of a unit capacity
K1 = lambda T, ln: np.ones_like(T)


def test_the_lobatto_functions_and_a_transfer_that_loses_nothing():
    """The bubbles vanish at the ends and their derivatives are orthonormal (1e-13). A field carried to a mesh that
    holds it (elements cut, degrees raised) is the same function (1e-13); carried back to the parent mesh it is the
    field again, because the parent held it."""
    x, w = np.polynomial.legendre.leggauss(12)
    dN = shapes(x, 8)[1]
    assert np.abs(shapes(np.array([-1.0, 1.0]), 8)[0][2:]).max() < 1e-14
    assert np.abs((dN[2:, None, :] * dN[None, 2:, :] * w).sum(axis=2) - np.eye(7)).max() < 1e-13
    m = LineMesh.uniform(3, 0.0, 2.0, n=2, p=4)
    c = np.random.default_rng(1).normal(size=m.ndof)
    fine = m.refined(cut=[0, 3], dp=np.array([0, 1, 0, 0, 2, 0]))
    z = np.linspace(0.0, 2.0, 41)
    ln = np.repeat(np.arange(3), len(z))
    zz = np.tile(z, 3)
    cf = m.transfer(c, fine)
    assert fine.ndof > m.ndof and np.abs(fine.eval(cf, ln, zz) - m.eval(c, ln, zz)).max() < 1e-13
    back = fine.refined(merge=fine.siblings(), dp=-np.array([0, 0, 1, 0, 0, 0, 2, 0]))
    assert np.array_equal(back.p, m.p) and np.abs(back.eval(fine.transfer(cf, back), ln, zz) - m.eval(c, ln, zz)).max() < 1e-12


def test_a_smooth_field_gets_degree_and_a_kink_gets_cuts():
    """u_t = u_zz + q on (0, 1), adiabatic ends, to its steady shape. With q = cos(pi z) scaled so that u -> cos(pi z)
    the scheme raises the degree: every element has degree 3 or more, 25 unknowns in all, and the error is below the
    tolerance (1e-4 asked of the space; 1.2e-5 found), where h alone needs more than three times the unknowns. (The
    first, short steps cut the two elements twice; a mesh of two elements of degree 6 would do with 13, and the
    scheme does not find it: it merges siblings only into a parent of their own degree.) With a source that jumps at
    z = 0.37 the field's second derivative jumps there: the shortest elements are the ones at the jump, and they are
    at least 8 times shorter than the longest."""
    kw = dict(atol=1e-4, rtol=0.0, p_max=8)
    L = Lines(1, 0.0, 1.0, ONE, K1, source=lambda t, z, T, ln: (np.pi**2 * np.cos(np.pi * z), np.zeros_like(T)), **kw)
    st = L.run(L.start(0.0, n=2), 3.0, 1e-3, order=1, dt_max=0.5)
    m = st["mesh"]
    z = np.linspace(0, 1, 201)
    assert m.p.min() >= 3 and m.ndof <= 25 and np.abs(m.eval(st["coef"], 0, z) - np.cos(np.pi * z)).max() < 1e-4
    L1 = Lines(1, 0.0, 1.0, ONE, K1, source=lambda t, z, T, ln: (np.pi**2 * np.cos(np.pi * z), np.zeros_like(T)), atol=1e-4, rtol=0.0, p_max=1)
    assert L1.run(L1.start(0.0, n=2), 3.0, 1e-3, order=1, dt_max=0.5)["mesh"].ndof > 3 * m.ndof
    jump = lambda t, z, T, ln: (np.where(z < 0.37, 63.0, -37.0), np.zeros_like(T))  # mean zero: a steady state exists
    L = Lines(1, 0.0, 1.0, ONE, K1, source=jump, **kw)
    st = L.run(L.start(0.0, n=2), 3.0, 1e-3, order=1, dt_max=0.5)
    m = st["mesh"]
    h = m.b - m.a
    at = np.flatnonzero((m.a <= 0.37) & (m.b >= 0.37))
    assert h[at].min() == h.min() and h.max() >= 8 * h.min()


def test_a_travelling_front_is_followed():
    """The bistable equation u_t = u_zz + u (1 - u)(u - a) has the front u = 1 / (1 + exp((z - z0 - c t) / sqrt 2))
    with c = (1 - 2a) / sqrt 2. From t = 0 to 60 on (0, 100), a = 1/4, tolerance 1e-4: the front has run 21.2 and
    is found within 0.03 of where it should be (0.02 measured, h-p and h-only alike), and the unknowns stay few:
    with h alone the mesh that was fine where the front started is coarse there at the end, and the shortest
    element lies at the front. h-p needs a seventh of the unknowns of h alone for the same error (49 against 343 at the end)."""
    a = 0.25
    c = (1 - 2 * a) / np.sqrt(2)
    ex = lambda z, t: 1 / (1 + np.exp((z - 20 - c * t) / np.sqrt(2)))
    src = lambda t, z, T, ln: (T * (1 - T) * (T - a), 2 * T - 3 * T * T - a + 2 * a * T)
    n = {}
    for p_max in (1, 6):
        L = Lines(1, 0.0, 100.0, ONE, K1, source=src, atol=1e-4, rtol=0.0, p_max=p_max)
        st = L.fit(L.start(lambda z, ln: ex(z, 0.0), n=4), lambda z, ln: ex(z, 0.0))
        st = L.run(st, 60.0, 0.01)
        m = st["mesh"]
        z = np.linspace(0, 100, 4001)
        u = m.eval(st["coef"], 0, z)
        front = np.interp(0.5, u[::-1], z[::-1])
        assert abs(front - (20 + 60 * c)) < 0.03 and np.abs(u - ex(z, 60.0)).max() < 5e-3
        k = (m.b - m.a).argmin()
        at_start, at_front = m.locate(np.array([0, 0]), np.array([20.0, front]))
        assert p_max > 1 or (m.a[k] - 8 < front < m.b[k] + 8 and (m.b - m.a)[at_start] >= 2 * (m.b - m.a)[at_front])
        n[p_max] = m.ndof
    assert n[6] < 0.2 * n[1] and n[1] < 400


def test_heat_is_conserved_through_every_change_of_mesh():
    """Capacity T^3 (enthalpy T^4 / 4), conductance 1 + T, a hot bump that spreads between adiabatic ends: the mesh
    is refined and coarsened on the way (both happen), and the heat stays what it was to 1e-6 (the quadrature of the
    enthalpy; 2e-8 measured). Two lines with ends linked by a large conductance and a bump on the first: the heat
    crosses the link and the sum is kept alike."""
    enth = lambda T, ln: (0.25 * T**4, T**3)
    bump = lambda z, ln: 2.0 + 6.0 * np.exp(-(((z - 0.85) / 0.03) ** 2)) * (ln == 0)
    for links in ((), [(0, 1, 1, 0, lambda Ta, Tb: 50.0 + 0.0 * Ta)]):
        L = Lines(2 if links else 1, 0.0, 1.0, enth, lambda T, ln: 1.0 + T, links=links, T_ref=2.0, atol=1e-3, rtol=1e-3, p_max=5)
        st = L.fit(L.start(bump, n=4), bump)
        H0, n0, seen = L.heat(st), st["mesh"].ndof, []
        st = L.run(st, 0.02, 1e-6, record=lambda s: seen.append(s["mesh"].ndof))
        assert max(seen) > n0 > 0 and seen[-1] < 0.6 * max(seen)
        assert abs(L.heat(st) / H0 - 1) < 1e-6
        if links:
            m = st["mesh"]
            assert m.eval(st["coef"], 1, 0.02) > 2.05


def test_lines_with_different_meshes_exchange_heat():
    """Three lines coupled in a chain by a conductance that grows with the temperature, a source on a short piece of
    the first. Each line gets the mesh it needs (the first the most unknowns, the third the fewest), and the result
    agrees with the same problem on one fine mesh shared by all (400 elements of degree 2, no adaptivity) to 0.05 K
    of a rise of 10 K (0.024 measured with a tolerance of 2 mK per step in space and time: the steps' errors add up).
    Without the source the coupled lines keep their heat (1e-9)."""
    G = lambda T, j: (0.5 + 0.1 * T.mean(axis=1))[:, None, None] * np.array([[1.0, -1.0], [-1.0, 1.0]]) * 40.0
    src = lambda t, z, T, ln: (np.where((ln == 0) & (np.abs(z - 0.5) < 0.05), 400.0, 0.0), np.zeros_like(T))
    kw = dict(couplings=[(np.array([[0, 1], [1, 2]]), G)], T_ref=1.0)
    L = Lines(3, 0.0, 1.0, ONE, lambda T, ln: 0.02 * np.ones_like(T), source=src, atol=2e-3, rtol=0.0, p_max=6, **kw)
    st = L.run(L.start(1.0, n=2), 0.05, 1e-4)
    m = st["mesh"]
    n = [m.first[k + 1] - m.first[k] + (m.p[m.first[k] : m.first[k + 1]] - 1).sum() for k in range(3)]
    assert n[0] > n[1] > n[2]
    R = Lines(3, 0.0, 1.0, ONE, lambda T, ln: 0.02 * np.ones_like(T), source=src, atol=1e-5, rtol=0.0, **kw)
    ref = R.run(R.start(1.0, n=400, p=2), 0.05, 1e-4, adapt=False)
    z = np.tile(np.linspace(0, 1, 301), 3)
    ln = np.repeat(np.arange(3), 301)
    assert np.abs(m.eval(st["coef"], ln, z) - ref["mesh"].eval(ref["coef"], ln, z)).max() < 0.05
    Q = Lines(3, 0.0, 1.0, ONE, lambda T, ln: 0.02 * np.ones_like(T), atol=2e-3, rtol=0.0, **kw)
    s0 = Q.fit(Q.start(lambda z, ln: 1.0 + (ln == 0) * np.exp(-(((z - 0.5) / 0.05) ** 2)), n=4), lambda z, ln: 1.0 + (ln == 0) * np.exp(-(((z - 0.5) / 0.05) ** 2)))
    s1 = Q.run(s0, 0.02, 1e-4)
    assert abs(Q.heat(s1) / Q.heat(s0) - 1) < 1e-9


def _bistable(**kw):
    a = 0.25
    src = lambda t, z, T, ln: (T * (1 - T) * (T - a), 2 * T - 3 * T * T - a + 2 * a * T)
    return Lines(1, 0.0, 100.0, ONE, K1, source=src, rtol=0.0, p_max=6, **kw), (1 - 2 * a) / np.sqrt(2)


def test_the_moving_frame_takes_long_steps_along_a_front():
    """The bistable front from t = 0 to 60 with the time derivative taken along the solution's own motion
    (``moving``). The shift is found from the level sets' velocity; at the end it is the exact speed times the
    step (3 %). At a tolerance of 1e-4 the run takes 32 steps where the fixed frame takes 111 (under 45 asked), the
    last steps six times longer, and it is more accurate, not less: the profile to 5e-5 against 3e-3 and the
    front's place to 3e-4 against 0.02 (1e-4 and 2e-3 asked), because a profile that only slides has no time
    error in its own frame."""
    ex = lambda z, t, c: 1 / (1 + np.exp((z - 20 - c * t) / np.sqrt(2)))
    res = {}
    for moving in (False, True):
        L, c = _bistable(atol=1e-4, moving=moving)
        st = L.fit(L.start(lambda z, ln: ex(z, 0.0, c), n=4), lambda z, ln: ex(z, 0.0, c))
        ts = []
        st = L.run(st, 60.0, 0.01, record=lambda s: ts.append(s["t"]))
        z = np.linspace(0, 100, 4001)
        u = st["mesh"].eval(st["coef"], 0, z)
        res[moving] = (L.stats["steps"], np.abs(u - ex(z, 60.0, c)).max(), abs(np.interp(0.5, u[::-1], z[::-1]) - (20 + 60 * c)), np.diff(ts).max(), st)
    assert res[True][0] < 45 and res[True][0] < 0.5 * res[False][0] and res[True][3] > 4 * res[False][3]
    assert res[True][1] < 1e-4 and res[True][2] < 2e-3 and res[True][1] < 0.1 * res[False][1]
    t, _, _, sh = res[True][4]["hist"][0]
    assert abs(np.abs(sh).max() / (c * (60.0 - t)) - 1) < 0.03


def test_the_moving_frame_keeps_the_heat_and_lets_fronts_meet():
    """With the shift the old solution is integrated in its own coordinate, so the step tested with the constant
    holds the old heat whatever the shift: the spreading bump of capacity T^3 keeps its heat to 1e-6 with
    ``moving`` as without (its flanks move, and shifts are made). Two bistable fronts that run towards each other
    from 20 and 80 meet at 50: at t = 70, before they meet, the moving frame's profile is the fixed frame's at a
    tolerance a hundred times tighter to 2e-3 (ten times tighter, the fixed frame itself is 3e-3 off), with both fronts shifted in opposite senses; at t = 110 the two have
    merged and the line is at 1 throughout (1e-3), with no shift left."""
    enth = lambda T, ln: (0.25 * T**4, T**3)
    bump = lambda z, ln: 2.0 + 6.0 * np.exp(-(((z - 0.5) / 0.03) ** 2))
    L = Lines(1, 0.0, 1.0, enth, lambda T, ln: 1.0 + T, T_ref=2.0, atol=1e-3, rtol=1e-3, p_max=5, moving=True)
    st = L.fit(L.start(bump, n=4), bump)
    H0 = L.heat(st)
    st = L.run(st, 0.02, 1e-6)
    assert L.stats.get("shift", 0.0) > 0.0 and abs(L.heat(st) / H0 - 1) < 1e-6
    two = lambda z, ln: 1 / (1 + np.exp((z - 20) / np.sqrt(2))) + 1 / (1 + np.exp((80 - z) / np.sqrt(2)))
    z = np.linspace(0, 100, 2001)
    prof = {}
    for moving, tol in ((True, 1e-3), (False, 1e-5)):
        L, c = _bistable(atol=tol, moving=moving)
        st = L.run(L.fit(L.start(two, n=4), two), 70.0, 0.01)
        prof[moving] = st["mesh"].eval(st["coef"], 0, z)
        if moving:
            sh = st["hist"][0][3]
            assert sh.max() > 0.5 * c * (70.0 - st["hist"][0][0]) and sh.min() < -0.5 * c * (70.0 - st["hist"][0][0])
            st = L.run(st, 110.0, 0.5)
            assert np.abs(st["mesh"].eval(st["coef"], 0, z) - 1.0).max() < 1e-3 and st["hist"][0][3] is None
    assert np.abs(prof[True] - prof[False]).max() < 2e-3



def test_the_frame_does_not_move_through_the_end_of_a_line():
    """A shift that is large right up to the end of a line stays zero AT the end, and no steeper than the limit.
    Until 2026-12-20 the last vertex took the shift of the one before it less the limit: a front that ran into a
    joint moved the frame through the end, and a quench of 88 cables stalled at steps of 1e-8 s."""
    from rebco_ai.thermal.lines import _limit_shift

    z = np.r_[np.linspace(0.0, 1.0, 9) ** 0.5, np.linspace(0.0, 1.0, 5)]
    lv = np.r_[np.zeros(9, int), np.ones(5, int)]
    s = np.full(14, 0.2)  # everywhere far above what the elements allow
    _limit_shift(s, z, lv, 0.5)
    for line in (0, 1):
        m = lv == line
        assert s[m][0] == 0.0 and s[m][-1] == 0.0  # exact: the ends are set, not computed
        assert np.all(np.abs(np.diff(s[m])) <= 0.5 * np.diff(z[m]) * (1 + 1e-12))  # the limit, to rounding
    # the short line: the limit from both ends (0.5 x 0.25), the given shift in the middle; arithmetic, so to rounding
    np.testing.assert_allclose(s[lv == 1], [0.0, 0.125, 0.2, 0.125, 0.0], rtol=1e-12, atol=0.0)


def test_newtons_matrix_belongs_to_the_residual_below_the_floor():
    """Lines whose laws all depend on the temperature (capacity T^3, conduction, source, a coupling, a link), at a state
    with nodes and bubbles on both sides of ``T_floor``: the matrix is the residual's derivative by central
    differences, 1e-5 of its largest entry (the laws' own slopes are one-sided differences of 1e-6; 2e-8 measured).
    With the enthalpy held constant below the floor and its capacity left in the matrix, they differed by 7 %."""
    one = np.array([[1.0, -1.0], [-1.0, 1.0]])
    for kind, G in (("mean", lambda Tn, j: Tn.mean(axis=1)[:, None, None] ** 2 * one), ("own", lambda Tn, j: (Tn[:, 0] * Tn[:, 1] ** 2)[:, None, None] * one)):
        L = Lines(2, 0.0, 1.0, lambda T, ln: (0.25 * T**4, T**3), lambda T, ln: 0.1 * T, [(np.array([[0, 1]]), G, *(["mean"] if kind == "mean" else []))],
                  source=lambda t, z, T, ln: (T**2, 2 * T), links=[(np.array([0]), np.array([1]), np.array([1]), np.array([0]), lambda Ta, Tb: 0.3 * Ta * Tb)], T_floor=1.0)  # fmt: skip
        mesh = LineMesh.uniform(2, 0.0, 1.0, n=3, p=2)
        coef = np.random.default_rng(3).uniform(-2.0, 4.0, mesh.ndof)
        olds, alpha, dt = [(mesh, np.full(mesh.ndof, 0.5), [])], (1.0, -1.0), 0.1
        terms = L._terms(mesh, olds, alpha, dt)
        J = L._assemble(mesh, coef, 0.0, dt, alpha, terms)[1].toarray()
        h, D = 1e-6, np.empty_like(J)
        for k in range(mesh.ndof):
            e = h * (np.arange(mesh.ndof) == k)
            D[:, k] = (L._assemble(mesh, coef + e, 0.0, dt, alpha, terms)[0] - L._assemble(mesh, coef - e, 0.0, dt, alpha, terms)[0]) / (2 * h)
        assert (coef[: mesh.nv] < 1.0).any() and (coef[: mesh.nv] > 1.0).any() and np.abs(J - D).max() < 1e-5 * np.abs(D).max()


def test_integrals_at_the_nodes_do_not_undershoot():
    """Two coupled lines at 1.9 K with the capacity of a metal there (T + T^3), first-order elements of 0.1 m, one
    line heated over the middle 0.12 m only (the ends of the source are nodes): 20 steps of implicit Euler.

    - With the integrals at the nodes no node is below 1.9 K at any time (1e-6 K: Newton's tolerance). With Gauss points the nodes beside the
      heated section fall far below it (measured: to -0.43 K): that is what the rule is for, and the test would say
      so if the case stopped showing it.
    - The heat found is the heat put in with either rule (1e-9: the source is constant and jumps at nodes).
    - A mesh that changes, or a moving frame, is refused: the rule does not conserve the heat between meshes."""
    one = np.array([[1.0, -1.0], [-1.0, 1.0]])
    z = np.array([0.0, 0.1, 0.2, 0.32, 0.42, 0.52])
    n = len(z) - 1
    mesh = LineMesh(np.repeat([0, 1], n), np.tile(z[:-1], 2), np.tile(z[1:], 2), np.ones(2 * n, int), np.zeros(2 * n, int), np.zeros(2 * n, int), 2, 0.0, 0.52)
    q = lambda t, z, T, ln: (np.where((ln == 0) & (z > 0.2) & (z < 0.32), 20.0, 0.0), np.zeros(np.shape(T)))
    low = {}
    for nodal in (True, False):
        L = Lines(2, 0.0, 0.52, lambda T, ln: (1e-3 * (T**2 / 2 + T**4 / 4), 1e-3 * (T + T**3)), lambda T, ln: np.full(np.shape(T), 1e-5), [(np.array([[0, 1]]), lambda Tn, j: np.full((len(Tn), 1, 1), 0.02) * one)],
                  source=q, T_ref=1.9, T_floor=0.95, nodal=nodal)  # fmt: skip
        st = L.start(1.9, mesh=mesh)
        H0, low[nodal] = L.heat(st), np.inf
        for k in range(1, 21):
            st = L.step(st, 5e-4 * k, order=1, adapt=False)
            low[nodal] = min(low[nodal], st["coef"].min())
        assert abs((L.heat(st) - H0) / (20.0 * 0.12 * 0.01) - 1) < 1e-9 and st["coef"].max() > 4.0
    assert low[True] > 1.9 - 1e-6 and low[False] < 1.0, low
    L = Lines(2, 0.0, 0.52, lambda T, ln: (T, np.ones(np.shape(T))), lambda T, ln: np.ones(np.shape(T)), nodal=True)
    with pytest.raises(ValueError, match="adapt=False"):
        L.step(L.start(1.9, mesh=mesh), 1e-3)
    with pytest.raises(ValueError, match="moving=False"):
        Lines(1, 0.0, 1.0, lambda T, ln: (T, 1.0), lambda T, ln: 1.0, nodal=True, moving=True)
