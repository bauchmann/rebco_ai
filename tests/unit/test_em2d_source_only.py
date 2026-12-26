"""``Model2D(source_only=True)`` (0.97.0): sheets that are only sources with prescribed currents, for a coil's
field with or without iron. No inductance matrix, no self-field operators, no conductor law. Everything that the
query uses must be the SAME numbers as on the full model built with a law that is never evaluated: the two share
every line of code downstream of the constructor, so the comparisons are exact (array_equal), not to a
tolerance."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.iron import Iron, IronMesh, axi_torus_mesh, disc_mesh
from rebco_ai.materials.bh import BHCurve


def _axi(source_only, ns=12):
    mesh = IronMesh.merge([axi_torus_mesh(0.30, 0.34, -0.3, 0.3, nr=3, nz=12), axi_torus_mesh(0.05, 0.34, 0.32, 0.36, nr=10, nz=3)])
    law = None if source_only else Ohmic(1e-12)
    sheets = [Sheet((-0.25 + 0.5 * k / ns, 0.12 + 0.004 * (k % 2)), (-0.25 + 0.5 * (k + 0.9) / ns, 0.12 + 0.004 * (k % 2)), law, group=k % 3, ne=3) for k in range(ns)]
    groups = [dict(circuit=0, weight=1.0), dict(circuit=0, weight=-0.5), dict(circuit=1, weight=2.0)]
    return Model2D(sheets, groups, metric="axi", field_ops=False, iron=Iron(mesh, BHCurve.linear(300.0), metric="axi"), source_only=source_only)


def test_axisymmetric_source_with_iron_is_the_full_model_without_its_inductance():
    ms, mf = _axi(True), _axi(False)
    assert ms.M is None and ms.source_only and mf.M is not None and not mf.source_only
    Ic = np.array([50.0, -20.0])
    x = ms.uniform_state(Ic)
    assert np.array_equal(x, mf.uniform_state(Ic))
    # the uniform state: every sheet of a group carries an equal share of the group's current
    Ig = ms.group_currents(Ic)
    assert np.array_equal(x, ms.Uinc @ (Ig / ms.group_size)[ms.sheet_group]) and np.array_equal(ms.group_size, [4.0, 4.0, 4.0])
    z, r = np.linspace(-0.2, 0.2, 9), np.full(9, 0.03)
    for a, b in zip(ms.field_at(x, z, r), mf.field_at(x, z, r), strict=True):
        assert np.array_equal(a, b) and np.abs(a).max() > 0.0
    assert np.array_equal(ms.psi_at(x, z, r, iron_state=ms.iron_state(x)), mf.psi_at(x, z, r, iron_state=mf.iron_state(x)))
    ds = ms.field_derivatives(x, np.array([0.0, 0.1]), np.array([0.0, 0.0]), order=4)
    df = mf.field_derivatives(x, np.array([0.0, 0.1]), np.array([0.0, 0.0]), order=4)
    assert np.array_equal(ds.B, df.B)
    # the iron's reaction ON the sheets (element integrals of A_r, B at the centres) is what the sheets' own
    # equations need; a source has none, so the attach does not build those matrices (92 % of its time on a
    # solenoid in a yoke) and nothing above asked for them. Asked for, they are built and are the full model's.
    assert ms.iron._sheet_ops is None and mf.iron._sheet_ops is not None
    st = ms.iron_state(x)
    for a, b in zip(ms.iron.B_sheets(st), mf.iron.B_sheets(mf.iron_state(x)), strict=True):
        assert np.array_equal(a, b) and np.abs(a).max() > 0.0
    assert ms.iron._sheet_ops is not None and np.array_equal(ms.iron.Rq, mf.iron.Rq)
    for what, call in (("run", lambda: ms.run(lambda t: Ic, 1.0)), ("step", lambda: ms.step(x, 0.0, 1.0, Ig))):
        with pytest.raises(RuntimeError, match=f"source_only.*{what} needs"):
            call()


def test_cartesian_source_with_iron_and_harmonics():
    def make(source_only):
        law = None if source_only else Ohmic(1e-12)
        sheets = [Sheet((0.02, -0.005 + 0.01 * s), (0.03, -0.005 + 0.01 * s), law, group=s, ne=6) for s in (0, 1)]
        return Model2D(sheets, [dict(circuit=0, weight=1.0), dict(circuit=0, weight=-1.0)], aperture=dict(x0=0.0, y0=0.0, R_ref=0.01),
                       field_ops=False, iron=Iron(disc_mesh(0.01, nr=4, nt=16, x0=0.06), BHCurve.linear(500.0)), source_only=source_only)  # fmt: skip

    ms, mf = make(True), make(False)
    x = ms.uniform_state([100.0])
    assert ms.M is None and np.array_equal(x, mf.uniform_state([100.0]))
    px, py = np.array([0.0, 0.005, -0.004]), np.array([0.0, 0.002, 0.003])
    for a, b in zip(ms.field_at(x, px, py), mf.field_at(x, px, py), strict=True):
        assert np.array_equal(a, b) and np.abs(a).max() > 0.0
    hs, hf = np.asarray(ms.harmonics(x)), np.asarray(mf.harmonics(x))
    assert np.array_equal(hs, hf) and np.abs(hs).max() > 0.0
