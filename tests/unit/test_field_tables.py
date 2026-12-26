"""A source field from a table on a regular grid (``kernels.tables``): the potential that the equations need,
integrated from the table's flux density where only that is given, and the flux density itself for Kc(B).

References: a uniform field given as a table against the model's own uniform applied field (the interpolation is
then exact, so the two runs are the same run); a circular loop's field tabulated against the loop itself as the
source; the closed forms of the gauge."""

import warnings

import numpy as np
import pytest

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.kernels.segments import circular_loop
from rebco_ai.kernels.tables import FieldTable2D, FieldTable3D
from rebco_ai.materials.critical_current import KcKim

LAW = lambda: PowerLaw(KcKim(2.5e4, 0.02), n=25.0)
G3 = (np.linspace(-6e-3, 6e-3, 7), np.linspace(-8e-3, 8e-3, 9), np.linspace(-2e-3, 3e-3, 5))


def test_a_uniform_field_as_a_table_in_3d_is_the_uniform_applied_field():
    """B alone, uniform: the Poincare gauge gives A = B x r / 2, which the grid holds exactly. A strip with a Kim
    law (so that the table's B is in Kc too) then runs as it does in the model's own uniform field: state and loss
    to 1e-7 (the two runs take the same steps; Newton stops at 1e-8)."""
    Bdir = np.array([0.1, -0.2, 1.0])
    table = FieldTable3D(*G3, B=np.broadcast_to(Bdir, (7, 9, 5, 3)), origin=(0.0, 0.0, 0.0))
    X = np.random.default_rng(0).uniform(-1.9e-3, 1.9e-3, (20, 3))
    np.testing.assert_allclose(table.A(X), 0.5 * np.cross(Bdir, X), atol=1e-15)
    np.testing.assert_allclose(table.B(X), np.tile(Bdir, (20, 1)), atol=1e-15)
    assert table.info()["given"] == "B" and table.div < 1e-12
    mesh = lambda: rect_mesh(np.linspace(-2e-3, 2e-3, 9), np.linspace(-4e-3, 4e-3, 13))
    amp = lambda t: 0.03 * t
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = Model3D(mesh(), LAW()).run(lambda t: amp(t) * Bdir, 1.0, dt_max=0.1, record=[1.0])[-1]
        b = Model3D(mesh(), LAW(), sources=[table]).run(None, 1.0, dt_max=0.1, record=[1.0], source_currents=lambda t: np.array([amp(t)]))[-1]
    assert a["Qtr"] > 0.0 and b["Qtr"] == pytest.approx(a["Qtr"], rel=1e-7)
    assert np.abs(b["x"] - a["x"]).max() < 1e-7 * np.abs(a["x"]).max()


def test_a_loop_tabulated_against_the_loop():
    """The field of a circular loop on a grid of 1 mm against the loop itself as the model's source: a strip 6 mm
    from the loop's plane, a Kim law. With A and B from the table the loss is the loop's to 1 % (measured 4e-5 to 2e-4; B itself to 9e-4:
    linear interpolation on 1 mm of a field that varies over 10 mm); with B alone, A integrated in the Poincare
    gauge, the same (the strip is closed in itself: the gauge drops out); with A alone, B by differences.
    The table's own divergence estimate is small, and a table that is no magnetic field is refused."""
    loop = circular_loop(0.012, center=(0.0, 0.0, -6e-3), axis=2)
    ax = (np.linspace(-5e-3, 5e-3, 11), np.linspace(-7e-3, 7e-3, 15), np.linspace(-2e-3, 2e-3, 5))
    P = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
    A, B = loop.A(P).reshape(11, 15, 5, 3), loop.B(P).reshape(11, 15, 5, 3)
    tables = dict(both=FieldTable3D(*ax, A=A, B=B), B=FieldTable3D(*ax, B=B), A=FieldTable3D(*ax, A=A))
    assert tables["B"].div < 0.05
    X = np.random.default_rng(1).uniform(-1.5e-3, 1.5e-3, (30, 3))
    for t_ in tables.values():
        assert np.abs(t_.B(X) - loop.B(X)).max() < 2e-2 * np.abs(loop.B(X)).max()
    # the gauge of the table from B alone differs from the loop's by a gradient: the same circulation round a closed path
    ring = 3e-3 * np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 201)), 0.6 * np.sin(np.linspace(0, 2 * np.pi, 201)), np.zeros(201)])
    circ = lambda f: float(np.sum(f(0.5 * (ring[1:] + ring[:-1])) * np.diff(ring, axis=0)))
    assert circ(tables["B"].A) == pytest.approx(circ(loop.A), rel=1e-2)
    mesh = lambda: rect_mesh(np.linspace(-2e-3, 2e-3, 9), np.linspace(-4e-3, 4e-3, 13))
    cur = lambda t: np.array([4000.0 * t])
    run = lambda src: Model3D(mesh(), LAW(), sources=[src]).run(None, 1.0, dt_max=0.1, record=[1.0], source_currents=cur)[-1]["Qtr"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = run(loop)
        for t_ in tables.values():
            assert run(t_) == pytest.approx(ref, rel=1e-2)
    with pytest.raises(ValueError, match="outside the table"):
        tables["both"].A(np.array([[0.0, 0.0, 5e-3]]))
    bad = B.copy()
    bad[..., 2] = P[:, 2].reshape(11, 15, 5) * 50.0  # B_z growing along z with nothing to balance it
    with pytest.raises(ValueError, match="not the table of a magnetic field"):
        FieldTable3D(*ax, B=bad)
    with pytest.raises(ValueError, match="needs A or B"):
        FieldTable3D(*ax)


def strip2d(**kw):
    return Model2D([Sheet((-2e-3, 0.0), (2e-3, 0.0), LAW(), group=0, ne=40)], [dict(circuit=0, weight=1.0)], **kw)


def test_a_uniform_field_as_a_table_in_2d_is_the_models_bext():
    """Cartesian: (Bx, By) uniform on a grid, A integrated from it: A = Bx y - By x about the origin, exactly.
    A strip with a Kim law in it runs as in ``Bext``, to 1e-7: the table's flux density is in Kc(B), which the
    field of a plain ``aext`` function is not (that run differs)."""
    Bx, By = 0.01, 0.04
    u, v = np.linspace(-3e-3, 3e-3, 7), np.linspace(-1e-3, 1e-3, 3)
    table = FieldTable2D(u, v, B=np.broadcast_to([Bx, By], (7, 3, 2)), scale=lambda t: t, origin=(0.0, 0.0))
    x, y = np.array([1e-3, -2e-3]), np.array([0.5e-3, -0.2e-3])
    np.testing.assert_allclose(table(0.7, x, y), 0.7 * (Bx * y - By * x), atol=1e-18)
    np.testing.assert_allclose(table.B(0.7, x, y), (np.full(2, 0.7 * Bx), np.full(2, 0.7 * By)), atol=1e-18)
    kw = dict(record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0))
    zero = lambda t: np.array([0.0])
    ref = strip2d()
    ref.Bext = lambda t: (Bx * t, By * t)
    a = ref.run(zero, 1.0, **kw)[-1]
    b = strip2d(aext=table).run(zero, 1.0, **kw)[-1]
    c = strip2d(aext=lambda t, xc, yc: t * (Bx * yc - By * xc)).run(zero, 1.0, **kw)[-1]
    assert a["Qtr"] > 0.0 and b["Qtr"] == pytest.approx(a["Qtr"], rel=1e-7)
    assert np.abs(b["x"] - a["x"]).max() < 1e-7 * np.abs(a["x"]).max()
    assert abs(c["Qtr"] / a["Qtr"] - 1.0) > 1e-3  # without the applied field in Kc


def test_an_axial_field_as_a_table_in_the_axisymmetric_metric():
    """(Bz, Br) = (B, 0) on a grid from the axis: r A_theta = B r^2 / 2, so A_theta = B r / 2, which is linear:
    a band with a Kim law runs as in the model's uniform axial field. A table of B that does not reach the axis
    is refused (the flux inside its smallest radius is not in it); the same grid with A_theta is taken."""
    band = lambda **kw: Model2D([Sheet((-2e-3, 0.03), (2e-3, 0.0302), LAW(), group=0, ne=40)], [dict(circuit=0, weight=0.0)], metric="axi", **kw)
    z, r = np.linspace(-3e-3, 3e-3, 4), np.linspace(0.0, 0.04, 9)
    B = np.zeros((4, 9, 2))
    B[..., 0] = 0.05
    table = FieldTable2D(z, r, B=B, scale=lambda t: t, metric="axi")
    np.testing.assert_allclose(table(1.0, np.array([1e-3, 0.0]), np.array([0.03, 0.011])), 0.5 * 0.05 * np.array([0.03, 0.011]), rtol=1e-12)
    kw = dict(record=[1.0], dt_max=0.05, dt_plateau=(0.05, 1.0))
    zero = lambda t: np.array([0.0])
    ref = band()
    ref.Bext = lambda t: (0.05 * t, 0.0)
    a, m = ref.run(zero, 1.0, **kw)[-1], band(aext=table)
    b = m.run(zero, 1.0, **kw)[-1]
    assert a["Qtr"] > 0.0 and b["Qtr"] == pytest.approx(a["Qtr"], rel=1e-7)
    bz, br = m.field_at(0.0 * b["x"], np.array([0.0]), np.array([0.01]), t=1.0)
    assert bz[0] == pytest.approx(0.05) and abs(br[0]) < 1e-15
    with pytest.raises(ValueError, match="does not reach the axis"):
        FieldTable2D(z, r[2:], B=B[:, 2:], metric="axi")
    R = np.broadcast_to(r[2:], (4, 7))
    off = FieldTable2D(z, r[2:], A=0.5 * 0.05 * R, scale=lambda t: t, metric="axi")
    np.testing.assert_allclose(off.B(1.0, np.array([0.0]), np.array([0.02]))[0], 0.05, rtol=1e-10)
    with pytest.raises(ValueError, match="outside the table"):
        off(1.0, np.array([0.0]), np.array([0.001]))
