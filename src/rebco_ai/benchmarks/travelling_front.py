"""A normal zone that runs along a straight stabilised tape, sharp and fast: the case a mesh that follows a front
is for (docs/dev/HP_ADAPTIVE.md, DECISIONS D54). Generic numbers, no conductor of anyone's.

One sheet, 4 mm wide: a superconductor as a power law whose critical current falls linearly from ``Ic`` at
``T0`` to zero at ``Tc``, in parallel with ``t_cu`` of copper, which is also the heat capacity and the
conduction. Fed through soldered terminals over the first and last ``L_END``, the supply held at ``I``; a heater
puts ``energy`` into ``L_HEAT`` in the middle within ``T_HEAT`` after the ramp. Nothing is cooled. With the
defaults (4.2 K, a margin of 5 K, as a low-temperature superconductor has) the two fronts leave the heater at
tens of metres per second and are a few millimetres wide; ``T0`` and ``Tc`` are arguments, and a high-temperature
tape at 20 K gives the slow, hot case instead.

    stage_builder   build(windows) for ``em3d.adapt.run_following``: the strip with cells cut along the tape
    supply          the current against time
    front           where the two fronts are, from the elements' temperatures
"""

import numpy as np

from ..conductors.sheet import Stabilised
from ..em3d import Model3D, rect_mesh
from ..materials import thermal as HM
from ..materials.critical_current import KcConst, KcLinearT
from ..quench.sheets3d import Conduction

WIDTH, L_END, L_HEAT, T_RAMP, T_WAIT, T_HEAT = 4e-3, 10e-3, 8e-3, 2e-2, 2e-3, 2e-4
T_ON = T_RAMP + T_WAIT  # the heater's start (s)
BREAKPOINTS = (T_RAMP, T_ON, T_ON + T_HEAT)


def supply(I):
    """t -> the electrode's current: a ramp to I in ``T_RAMP``, then held."""
    return lambda t: np.array([I * min(t / T_RAMP, 1.0)])


def stage_builder(L=0.2, n_base=50, nx=2, Ic=400.0, T0=20.0, Tc=30.0, n=30.0, t_cu=40e-6, RRR=50.0, energy=2e-3, dT_max=1.0, T_stop=None, cells="tri", **kw):
    """build(windows) -> the stage of ``em3d.adapt.run_following`` for a strip of length L with n_base cells
    along it and nx across. windows: [(y0, y1, k)] in metres along the tape; a base cell whose middle is in
    one is cut into k (the largest k of the windows it is in). energy: the heater's (J). Further arguments go
    to ``Model3D``. The stage's coordinate (``along``, ``u``) is the length along the tape in metres."""
    grid = np.linspace(0.0, L, n_base + 1)
    mid = 0.5 * (grid[1:] + grid[:-1])
    tape = HM.Copper(RRR, source=dict(k="NIST-RATIONAL"))  # the copper the benchmark was confirmed with (the sheets' default until 0.122.31)

    def build(windows=()):
        cut = np.ones(n_base, np.int64)
        for a, b, k in windows:
            cut = np.maximum(cut, np.where((mid >= a) & (mid <= b), int(k), 1))
        ye = np.concatenate([[0.0], *[grid[i] + (grid[i + 1] - grid[i]) * np.arange(1, c + 1) / c for i, c in enumerate(cut)]])
        mesh = rect_mesh(np.linspace(0.0, WIDTH, nx + 1), ye, cells=cells)
        law = Stabilised(KcLinearT(KcConst(Ic / WIDTH), T0, Tc), n, t_cu, RRR, T0)
        model = Model3D(mesh, law, electrodes=[dict(name="in", sheet_triangles=lambda c: c[:, 1] < L_END, rho=1e-12),
                                               dict(name="out", sheet_triangles=lambda c: c[:, 1] > L - L_END, rho=1e-12, ground=True)], **kw)  # fmt: skip
        th = Conduction.on_model(model, {0: (tape, t_cu)}, T0=T0, dT_max=dT_max, T_stop=T_stop)
        m = model.mesh
        station = np.clip(np.searchsorted(ye, m.cent[:, 1]) - 1, 0, len(ye) - 2)
        heated = np.nonzero(np.abs(0.5 * (ye[1:] + ye[:-1]) - 0.5 * L) < 0.5 * L_HEAT)[0]  # whole rows: the same heater on every mesh
        if not len(heated):
            raise ValueError(f"no row of cells has its middle within the heater's {L_HEAT * 1e3:g} mm: more cells along the tape")
        p = np.where(np.isin(station, heated), m.area, 0.0)
        load = th.triangle_load(p / p.sum())

        def heater(t0, t1):
            on = max(0.0, min(t1, T_ON + T_HEAT) - max(t0, T_ON))
            return load * (energy / T_HEAT) * on / max(t1 - t0, 1e-300)

        th.F_extra = heater
        chart = m.p[:, :2].copy()
        return dict(model=model, thermal=th, chart=chart, heat_charts={0: chart}, station=station, along=0.5 * (ye[1:] + ye[:-1]), u=0.5 * (ye[1:] + ye[:-1]),
                    h_base=L / n_base, cell=np.repeat(np.arange(n_base), cut), grid=grid, domain=(0.0, L), L=L, T_front=0.5 * (T0 + Tc))  # fmt: skip

    return build


def front(stage):
    """The two ends (m, from the heater's middle; nan while nothing is) of the stretch whose stations are above
    half-way to the critical temperature, and the hottest element's temperature (K)."""
    th = stage["thermal"]
    T = th.T_elem[: stage["model"].mesh.Ne]
    Ts = np.bincount(stage["station"], weights=T, minlength=len(stage["along"])) / np.bincount(stage["station"], minlength=len(stage["along"]))
    y = stage["along"] - 0.5 * stage["L"]
    hot = Ts > stage["T_front"]
    return (float(y[hot].min()), float(y[hot].max()), float(T.max())) if hot.any() else (np.nan, np.nan, float(T.max()))
