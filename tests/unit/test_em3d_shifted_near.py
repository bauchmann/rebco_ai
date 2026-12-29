"""The shifted near matrix that the sheets, the mixed operator and the volume conductor factorise as a
preconditioner (``em3d.compressed.shifted_near``): one rule, the place of the cut-off an argument."""

import numpy as np
import pytest
import scipy.sparse.linalg as spl

from rebco_ai.em3d.compressed import shifted_near, shifted_self
from rebco_ai.em3d.volume import TetMesh, VolumeInductance, delaunay_ball


def test_the_kept_kernel_vanishes_at_the_cut_off():
    """Point values m m / d of pairs at growing distance: with the cut-off per pair the kept value goes to zero at
    the reach (exactly: the numbers are binary fractions), with one cut-off for the mesh it does so at the reach
    of the largest element only."""
    d = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
    one = np.ones(5)
    ex = 1.0 / d
    keep, v = shifted_near(ex, d, one, one, one, one, 2.0)
    assert keep.tolist() == [True, True, True, False, False]  # d < 2 sizes
    assert np.array_equal(v[keep], 1.0 / d[:3] - 0.5)
    keep, v = shifted_near(ex, d, one, one, one, one, 2.0, shift=False)
    assert np.array_equal(v, ex)
    keep, v = shifted_near(ex, d, one, one, one, one, 2.0, rule="global", dmax=4.0)
    assert keep.tolist() == [True, True, True, True, False]  # the pair AT the reach is kept
    assert v == pytest.approx(ex - 1.0 / 8.0008, rel=1e-15)  # the cut-off of the largest element, times 1.0001
    assert np.array_equal(shifted_self(np.array([3.0]), np.array([2.0]), np.array([0.5]), 2.0), [3.0 - 4.0])
    with pytest.raises(ValueError, match="pair"):
        shifted_near(ex, d, one, one, one, one, 2.0, rule="none")


def test_the_volume_keeps_one_cut_off_for_the_mesh_because_the_other_rule_is_indefinite_there():
    """The measurement behind the volume's rule (0.122.46). Its reach is a quarter of a size, below the distance of
    neighbouring tetrahedra, so with the cut-off per pair the shift is taken off the self terms almost alone and
    the matrix is no longer positive definite: smallest over largest eigenvalue -8.6e-2 on this ball against
    +2.1e-3 with the mesh's cut-off (and 2.7 times the GMRES iterations of a field ramp, 5289 against 1961).
    The bounds leave a factor of 4 to the measured values: the sign is what is tested."""
    mesh = TetMesh(*delaunay_ball(0.02, 3), 1.0 / 5.65e7)
    ratio = {}
    for rule in ("global", "pair"):
        Ln = VolumeInductance(mesh, tol=1e-6, pc_rule=rule).Lnear
        lo, hi = (spl.eigsh(Ln, k=1, which=w, return_eigenvectors=False, tol=1e-8)[0] for w in ("SA", "LA"))
        ratio[rule] = lo / hi
    assert ratio["global"] > 5e-4 and ratio["pair"] < -2e-2
