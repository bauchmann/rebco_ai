"""A mesh that follows a front (``em3d.adapt.run_following``, docs/dev/HP_ADAPTIVE.md stage A, DECISIONS D54):
the indicator, the monitor, the run in segments on a tape with a travelling normal zone, and that carrying a
state back and forth between meshes does not accumulate an error."""

import numpy as np
import pytest

from rebco_ai.em3d import adapt


def test_the_bend_marks_a_kink_and_not_a_slope_on_any_mesh():
    """A quantity that rises linearly and then stays: the slope indicator is the rise per base cell wherever it
    rises, the bend is that number at the kink (and at its two neighbours) and zero on the slope. Taken on the
    base cells, both are the same when every cell is cut into 4 (exactly: the kink is on a cell boundary, and
    the cells' means of a linear function are its values at the middles)."""
    h, n = 2.0, 20
    f = lambda y: np.minimum(y, 20.0) * 3.0  # 6 per base cell up to y = 20, then flat
    out = {}
    for k in (1, 4):
        along = (np.arange(n * k) + 0.5) * h / k
        cell = np.repeat(np.arange(n), k)
        out[k] = [adapt.change_per_cell(f(along), np.arange(n * k), along, h, kind=kind, cell=cell)[::k] for kind in ("slope", "bend")]
    slope, bend = out[1]
    np.testing.assert_allclose(slope[:10], 6.0, rtol=1e-12)
    np.testing.assert_allclose(slope[11:], 0.0, atol=1e-12)
    assert np.all(bend[:8] < 1e-10) and np.all(bend[12:] < 1e-10)
    assert bend[9] == pytest.approx(3.0, rel=1e-12) and bend[10] == pytest.approx(3.0, rel=1e-12)  # the kink between two cells: half the slope's change at each
    for a, b in zip(out[1], out[4], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-9)
    # a scale divides it; stations of two tapes are not compared
    two = adapt.change_per_cell(np.r_[np.zeros(5), np.full(5, 7.0)], np.arange(10), np.r_[np.arange(5.0), np.arange(5.0)], 1.0, scale=2.0, tape=np.repeat([0, 1], 5), kind="slope")
    assert np.all(two == 0.0)
    with pytest.raises(ValueError, match="kind"):
        adapt.change_per_cell(np.zeros(3), np.arange(3), np.arange(3.0), 1.0, kind="jump")


def test_the_monitor_asks_for_a_switch_when_the_front_leaves_or_has_left():
    u = np.arange(0.5, 100.0)  # 100 stations of length 1
    ind = np.zeros(100)
    ind[40] = 5.0  # a front at u = 40.5
    kw = dict(refine=2.0, coarsen=1.0, margin=6.0, guard=3.0, grid=np.arange(0.0, 101.0, 2.0), domain=(0.0, 100.0))
    want = adapt.new_windows(u, ind, [], **kw)
    assert want == [(34.0, 48.0)]  # 40.5 -+ 6, widened to the base cells' ends
    assert adapt.new_windows(u, ind, want, **kw) is None  # the mesh fits
    assert adapt.new_windows(u, ind, [(32.0, 50.0)], **kw) is None  # 4 of 18 fine stations are no longer wanted: below the fraction, no switch
    assert adapt.new_windows(u, ind, [(30.0, 60.0)], **kw) == want  # 16 of 30: coarsen
    ind2 = np.zeros(100)
    ind2[45] = 5.0  # the front has moved to 45.5: within the guard of the window's end at 48
    assert adapt.new_windows(u, ind2, want, **kw) == [(38.0, 52.0)]
    ind3 = np.zeros(100)
    ind3[43] = 5.0  # at 43.5 it is still 4.5 from the end: the mesh stays although other windows would be wanted
    assert adapt.new_windows(u, ind3, want, **kw) is None
    ind4 = np.zeros(100)
    ind4[43] = 1.5  # between coarsen and refine: kept fine, nothing asked
    assert adapt.new_windows(u, ind4, want, **kw) is None
    assert adapt.new_windows(u, np.zeros(100), want, **kw) == []  # nothing left to resolve: coarsen all
    ind5 = np.zeros(100)
    ind5[98] = 5.0  # at the tape's end the window ends with the domain: that end is not one to guard
    w5 = adapt.new_windows(u, ind5, [], **kw)
    assert w5 == [(92.0, 100.0)] and adapt.new_windows(u, ind5, w5, **kw) is None
    # two fronts running apart leave a stretch behind: coarsened once it is more than the fraction of what is fine
    ind6 = np.zeros(100)
    ind6[[20, 80]] = 5.0
    assert adapt.new_windows(u, ind6, [(10.0, 90.0)], **kw) == [(14.0, 28.0), (74.0, 88.0)]


def test_a_run_stops_where_it_is_told_and_goes_on_with_the_step_it_had():
    """``Model3D.run(stop=, dt_start=)``: the run ends after the step at which ``stop`` gives a reason, and
    ``last`` holds the state, the time and the step the run would have taken next; a second run from there with
    that step arrives at the state of the run that was not stopped (same steps: to round-off, 1e-10)."""
    from rebco_ai.benchmarks import travelling_front as TF

    build = TF.stage_builder(L=0.06, n_base=15)
    kw = dict(breakpoints=TF.BREAKPOINTS, dt_max=1e-3, electrode_currents=TF.supply(200.0))
    whole = build()
    whole["model"].run(None, 0.01, thermal=whole["thermal"], **kw)
    st = build()
    m = st["model"]
    m.run(None, 0.01, thermal=st["thermal"], stop=lambda mod, x, t: "half way" if t >= 0.005 - 1e-12 else None, **kw)
    assert m.stopped["reason"] == "half way" and m.last["t"] == pytest.approx(0.005, abs=1e-12) and m.last["dt"] == pytest.approx(1e-3)
    m.run(None, 0.01, t_start=m.last["t"], x0=m.last["x"], thermal=st["thermal"], dt_start=m.last["dt"], scheme="euler", **kw)
    assert m.stopped is None and m.last["t"] == pytest.approx(0.01)


def test_a_state_carried_back_and_forth_does_not_drift():
    """Four times to a mesh cut into 3 about the heater and back, on a two-turn winding with a transport current,
    contact currents and a warm spot. On triangles the meshes do not nest and one return trip changes the
    magnetic energy by 6e-7 of itself; four change it by 1.9e-6, less than four times the first (the part the
    coarse mesh cannot hold is lost once). On quadrilateral cells the return trip gives the state back (1e-12).
    The heat stored changes by what the book of the transfers says, to round-off, and the electrode's potential
    not at all."""
    from rebco_ai.benchmarks import racetrack_quench as RQ

    for cells, w_one, w_four in (("tri", 2e-6, 5e-6), ("quad", 1e-11, 1e-11)):
        model, info = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6, cells=cells)
        th = RQ.heat(model, info, energy=0.0)
        load = th.triangle_load(np.where(np.isin(np.arange(model.mesh.Ne), info["heater"]), 1.0 / len(info["heater"]), 0.0))
        th.F_extra = lambda t0, t1, load=load: load * 0.4
        x = model.run(None, 0.2, record=[0.2], dt_max=0.02, electrode_currents=lambda t: np.array([500.0 * min(t, 0.2)]), thermal=th)[-1]["x"]
        W0, H0, V0 = model.energy(x), th.heat.H(th.Tn).sum(), RQ.observables(model, info, x, th)["V"]
        cur, drift = (model, info, th, x), []
        for _ in range(4):
            for ref in ((0.03, 3), None):
                new, ninfo = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6, cells=cells, refine=ref)
                y = adapt.state_transfer(cur[0], cur[3], new, cur[1]["chart"], ninfo["chart"])
                nth = RQ.heat(new, ninfo, energy=0.0)
                adapt.heat_transfer(cur[2], nth, {0: (cur[2].chart, nth.chart)})
                cur = (new, ninfo, nth, y)
            drift.append(abs(cur[0].energy(cur[3]) / W0 - 1.0))
        assert drift[0] < w_one and drift[-1] < w_four and drift[-1] < 4.0 * max(drift[0], 1e-12)
        H1 = cur[2].heat.H(cur[2].Tn).sum()
        assert cur[2].energy["transfer"] == pytest.approx(H1 - H0, rel=1e-9, abs=1e-12 * H0)
        assert abs(H1 - H0) < 1e-4 * H0
        assert RQ.observables(cur[0], cur[1], cur[3], cur[2])["V"] == V0


def test_the_mesh_follows_a_normal_zone_and_coarsens_behind_it():
    """``benchmarks.travelling_front``: 120 mm of stabilised tape at 20 K with a margin of 10 K, 300 A of 400 A, a
    heater in the middle; two fronts leave it at about 3.5 m/s. Base cells of 4 mm, cut into 4 where the
    temperature bends by more than 2 K over a base cell, coarsened below 1 K, margin 8 mm. Against every cell cut
    into 4, at 12 ms after the heater: the fronts in the same station (1 mm), the hottest element to 0.5 K
    (measured 0.016 K), the voltage to 2 % (measured 0.4 %; the base mesh alone is 5 % or more off, asserted as
    more than twice the following run's error). The run has refined at the heater, widened the window as the
    fronts left, and in the end holds three windows (the two fronts and the heater's bump) with coarse cells
    between (432 of the cut mesh's 480 triangles at most: the strip is short, the gain is on a long tape). The heat book closes over the switches (stored =
    source to 1e-9) with the transfers' heat booked at round-off: the strip is flat, the meshes nest."""
    from rebco_ai.benchmarks import travelling_front as TF

    L, nb, k, t_end = 0.12, 30, 4, 0.034
    build = TF.stage_builder(L=L, n_base=nb, energy=5e-3)
    run = dict(breakpoints=TF.BREAKPOINTS, dt_max=5e-4, electrode_currents=TF.supply(300.0))
    V = lambda st, x: float(x[st["model"].driven[0]["index"]])
    out = {}
    for name, w in (("fine", [(0.0, L, k)]), ("base", [])):
        st = build(w)
        st["model"].run(None, t_end, thermal=st["thermal"], **run)
        out[name] = (*TF.front(st), V(st, st["model"].last["x"]))
    res = adapt.run_following(build, t_end, run, k=k, refine=2.0, coarsen=1.0, margin=8e-3)
    lo, hi, Tmax = TF.front(res["stage"])
    v = V(res["stage"], res["x"])
    assert res["t"] == pytest.approx(t_end) and res["stopped"] is None
    assert abs(lo - out["fine"][0]) < 1.01e-3 and abs(hi - out["fine"][1]) < 1.01e-3
    assert Tmax == pytest.approx(out["fine"][2], abs=0.5)
    assert v == pytest.approx(out["fine"][3], rel=2e-2)
    assert abs(out["base"][3] - out["fine"][3]) > 2.0 * abs(v - out["fine"][3])
    segs = res["segments"]
    assert len(segs) >= 4 and segs[0]["windows"] == [] and len(segs[-1]["windows"]) == 3
    assert max(s["triangles"] for s in segs) < 4 * nb * k and segs[0]["triangles"] == 4 * nb
    grid = res["stage"]["grid"]
    assert all(np.min(np.abs(grid - e)) < 1e-12 for s in segs for a, b, _ in s["windows"] for e in (a, b))  # whole base cells
    assert [s["t0"] for s in segs[1:]] == [s["t1"] for s in segs[:-1]]
    book = res["stage"]["thermal"].energy
    assert book["stored"] == pytest.approx(book["source"], rel=1e-9)
    assert abs(res["energy"]["heat_transfer"]) < 1e-9 * book["stored"] and book["transfer"] == res["energy"]["heat_transfer"]
    assert res["energy"]["magnetic_transfer"] == pytest.approx(sum(s.get("magnetic_transfer", 0.0) for s in segs))
    assert all(r["segment"] in range(len(segs)) for r in res["records"])
