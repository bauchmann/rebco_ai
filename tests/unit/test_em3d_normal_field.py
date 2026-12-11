"""The normal field at the centroids as a compressed operator (``em3d.normal_field``, 0.114.0)."""

import copy

import numpy as np
import pytest
from test_em3d_striated import LAW, _tape

from rebco_ai.em3d import Model3D
from rebco_ai.em3d.normal_field import NormalField, applicable
from rebco_ai.linalg.hmat_point import periodic_images


@pytest.mark.parametrize(
    "images, field",
    [(None, {}), (None, dict(far_points=6, near_factor=1.0)), (periodic_images(7e-3, 2, axis=1), dict(far_points=3, near_factor=2.0))],
    ids=["one point", "six points", "periodic, three points"],
)
def test_operator_is_the_sheet_fields_direct_sum(images, field):
    """A tape of 288 triangles (1.9 x 6 mm), alone and with two periodic images each way a millimetre beyond its
    ends, a random state: the operator against the sheet field's own sum with the tree opened completely
    (theta 1e-6: every pair direct). The same point sources and the same near correction, so the difference is
    the cross approximation's: measured 3e-8 to 6e-8 at tol 1e-5 and 7e-12 to 3e-11 at 1e-8 (asked 1e-6, 1e-9;
    the low-rank factors are float32 and summed in float64). The tree at its default opening of 0.1 is 4e-5 to
    1e-4 off the same sum: what the operator replaces was the less exact of the two."""
    macro = _tape(6, 0.3e-3, 0.02e-3, np.linspace(-3e-3, 3e-3, 25), False, 1e-4)[2]
    model = Model3D(macro, LAW, compress=dict(tol=1e-8), images=images, field=field)
    assert applicable(model)
    x = np.random.default_rng(0).standard_normal(model.Q.shape[1])
    direct = copy.copy(model.field)
    direct.theta = 1e-6
    ref = np.sum(direct.at_centroids(model.K(x)) * macro.n, axis=1)
    scale = np.abs(ref).max()
    for tol, asked in ((1e-5, 1e-6), (1e-8, 1e-9)):
        op = NormalField(model, tol=tol, leaf=16)
        assert op.near_dtype == ("float32" if tol == 1e-5 else "float64")  # 0.114.1: the near blocks follow the tolerance
        assert len(op.H) == (1 if images is None else 5) and sum(h.nlr for h in op.H) > 0  # something is low rank
        assert np.abs(op(x) - ref).max() < asked * scale
    tree = np.sum(model.self_field_at_centroids(x) * macro.n, axis=1)
    assert 1e-5 * scale < np.abs(tree - ref).max() < 1e-3 * scale
