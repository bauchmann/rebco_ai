"""Sector symmetry for the 3D sheets: rotated images (``linalg.hmat_point.sector_images``). A rotation turns the
components of the image current, so the inductance gets kernels that couple x and y (``em3d.operators``). The test
is always the same: one sector with images against all the sectors written out as one mesh.
"""

import warnings

import numpy as np
import pytest

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em3d import Model3D, operators, rect_mesh
from rebco_ai.em3d.mesh import join_meshes
from rebco_ai.kernels.segments import circular_loop
from rebco_ai.linalg.hmat_point import combine_images, mirror_images, periodic_images, sector_images
from rebco_ai.materials.critical_current import KcConst

LAW = PowerLaw(KcConst(2e4), n=25.0)


def patch(R=None, t=None, nu=6, nv=8):
    """A curved, sheared patch near the z axis (on a flat one the coupling of x and y cancels identically: the
    kernel of the pair is antisymmetric and the two components are proportional), or its image under x -> R x + t.
    The image keeps the node order, so its normal is det(R) R n, and the image current s det(R) R K is the stream
    function s det(R) times the original's on it (``written_out`` returns that factor)."""
    R, t = np.eye(3) if R is None else np.asarray(R, float), np.zeros(3) if t is None else np.asarray(t, float)

    def base(p):
        a = p[:, 0] / 0.006 + 0.2
        r = 0.006 + 0.15 * p[:, 1]
        return np.column_stack([r * np.cos(a), r * np.sin(a), 0.001 + p[:, 1] + 0.3 * p[:, 0]])

    return rect_mesh(np.linspace(-0.0026, 0.0026, nu + 1), np.linspace(0.0, 0.012, nv + 1), transform=lambda p: base(p) @ R.T + t)


def written_out(images, **kw):
    return join_meshes([patch(R, t, **kw) for R, t, _ in images]), np.array([s * np.linalg.det(R) for R, _, s in images])


def test_images_with_rotations():
    img = operators.Images(sector_images(4))
    assert not img.diagonal and img.cross == [(0, 1), (1, 0)] and img.n == 4
    assert np.array_equal(img.s, [1.0, -1.0, 1.0, -1.0])
    # the image of a current: s R K, with exact zeros where the cosine is zero
    assert np.array_equal(img.T[1], [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    assert operators.Images(sector_images(2)).diagonal and operators.Images(mirror_images("xz")).cross == []
    with pytest.raises(ValueError, match="even"):
        sector_images(3)
    assert len(sector_images(3, antiperiodic=False)) == 3
    with pytest.raises(ValueError, match="inverse"):
        operators.Images(sector_images(4)[:2])  # the rotation by 90 degrees without the one by 270
    with pytest.raises(ValueError, match="orthogonal"):
        operators.Images([(np.eye(3), np.zeros(3), 1.0), (2.0 * np.eye(3), np.zeros(3), 1.0)])
    # which uniform fields have the symmetry
    assert operators.Images(sector_images(3, antiperiodic=False)).field_mismatch([0.0, 0.0, 1.0]) == 0.0
    assert operators.Images(sector_images(3, antiperiodic=False)).field_mismatch([1.0, 0.0, 0.0]) > 1.0
    assert operators.Images(sector_images(2)).field_mismatch([0.3, -0.5, 0.0]) < 1e-15  # a dipole: any field across the axis
    assert operators.Images(sector_images(2)).field_mismatch([0.0, 0.0, 1.0]) == 2.0
    assert min(operators.Images(sector_images(4)).field_mismatch(b) for b in np.eye(3)) > 1.0  # a quadrupole: none


@pytest.mark.parametrize("name", ["quadrupole", "three periodic", "sextupole", "quadrupole with a mirror", "three periodic along a period"])
def test_dense_operator_of_a_sector(name):
    """M of one sector with images against the full arrangement: the product with the symmetric state and the
    energy, to rounding. Without the kernels that couple x and y the product is off by 0.03 to 1 %."""
    images = {"quadrupole": sector_images(4), "three periodic": sector_images(3, antiperiodic=False), "sextupole": sector_images(6),
              "quadrupole with a mirror": combine_images(sector_images(4), mirror_images("z", signs=[-1.0])),
              "three periodic along a period": combine_images(sector_images(3, antiperiodic=False), periodic_images(0.02, 1, axis=2))}[name]  # fmt: skip
    one = patch()
    full, sign = written_out(images)
    P = operators.laplace_dense(one, operators.Images(images))
    Ms, Mf = operators.inductance_dense(one, P), operators.inductance_dense(full, operators.laplace_dense(full, None))
    x = np.random.default_rng(1).normal(size=one.N)
    xf = np.concatenate([s * x for s in sign])
    m0 = next(m for m, (R, t, _) in enumerate(images) if np.allclose(R, np.eye(3)) and np.allclose(t, 0.0))
    row = (Mf @ xf)[m0 * one.N : (m0 + 1) * one.N]
    if "period" in name:  # a truncated row of periods is not a group: the copies at the ends lack a neighbour
        assert np.linalg.norm(Ms @ x - row) < 1e-12 * np.linalg.norm(row)
    else:
        assert np.linalg.norm(Ms @ x - row) < 1e-12 * np.linalg.norm(row)
        assert x @ Ms @ x == pytest.approx(xf @ Mf @ xf / len(images), rel=1e-12)
    assert np.abs(Ms - Ms.T).max() < 1e-14 * np.abs(Ms).max()
    Md = operators.inductance_dense(one, {k: v for k, v in P.items() if not isinstance(k, tuple)})
    assert 2e-4 < np.linalg.norm(Md @ x - row) / np.linalg.norm(row) < 5e-2


def test_run_of_a_periodic_sector_in_an_axial_field():
    """Three patches at 120 degrees in a field ramp along the axis: one of them with images loses a third, has the
    same currents and the same field. The neighbours matter: alone the patch would lose 8 % more."""
    images = sector_images(3, antiperiodic=False)
    one = patch(nu=8, nv=12)
    full, _ = written_out(images, nu=8, nv=12)
    field = lambda t: np.array([0.0, 0.0, 0.05 * min(t, 1.0)])
    ms, mf, alone = Model3D(one, LAW, images=images), Model3D(full, LAW), Model3D(one, LAW)
    rs, rf, ra = (m.run(field, 1.0, dt_max=0.1, record=[1.0])[-1] for m in (ms, mf, alone))
    assert 3 * rs["Qtr"] == pytest.approx(rf["Qtr"], rel=1e-10)
    assert abs(ra["Qtr"] / rs["Qtr"] - 1.0) > 0.03
    assert np.linalg.norm(np.tile(rs["x"][: ms.N], 3) - rf["x"][: mf.N]) < 1e-10 * np.linalg.norm(rf["x"][: mf.N])
    Bs, Bf = ms.self_field_at_centroids(rs["x"]), mf.self_field_at_centroids(rf["x"])[: one.Ne]
    assert np.abs(Bs - Bf).max() < 1e-10 * np.abs(Bf).max()
    X = np.array([[0.001, 0.002, 0.004], [0.0, 0.0, 0.006], [0.012, -0.003, 0.001]])
    assert np.abs(ms.field_at(rs["x"], X) - mf.field_at(rf["x"], X)).max() < 1e-10 * np.abs(mf.field_at(rf["x"], X)).max()
    assert np.abs(ms.field_at(rs["x"], X[1:2])[0, :2]).max() < 1e-12 * abs(ms.field_at(rs["x"], X[1:2])[0, 2])  # on the axis: along it


@pytest.mark.parametrize("compress", [None, dict(tol=1e-9)])
def test_run_of_a_quadrupole_sector(compress):
    """Four patches, the current changing sign from one to the next, driven by four loops with the same symmetry
    (a uniform field cannot have it): one patch with images against the four. The compressed operator has one more
    kernel, for the pair (x, y), which is not symmetric and serves (y, x) with the other sign."""
    images = sector_images(4)
    nu, nv = (8, 12) if compress is None else (16, 40)
    one = patch(nu=nu, nv=nv)
    full, sign = written_out(images, nu=nu, nv=nv)
    loops = [circular_loop(0.01, center=(0.03, 0.0, 0.006), axis=0), circular_loop(0.01, center=(0.0, 0.03, 0.006), axis=1),
             circular_loop(0.01, center=(-0.03, 0.0, 0.006), axis=0), circular_loop(0.01, center=(0.0, -0.03, 0.006), axis=1)]  # fmt: skip
    cur = lambda t: 2000.0 * min(t, 1.0) * np.array([1.0, -1.0, -1.0, 1.0])
    kw = {} if compress is None else dict(compress=compress)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms, mf = Model3D(one, LAW, images=images, sources=loops, **kw), Model3D(full, LAW, sources=loops, **kw)
        rs, rf = (m.run(None, 1.0, dt_max=0.1, record=[1.0], source_currents=cur)[-1] for m in (ms, mf))
    tol = 1e-10 if compress is None else 1e-7
    assert rs["Qtr"] > 0.0 and 4 * rs["Qtr"] == pytest.approx(rf["Qtr"], rel=tol)
    xf = rf["x"][: mf.N]
    assert np.linalg.norm(np.concatenate([s * rs["x"][: ms.N] for s in sign]) - xf) < 10 * tol * np.linalg.norm(xf)
    Bs, Bf = ms.self_field_at_centroids(rs["x"]), mf.self_field_at_centroids(rf["x"])[: one.Ne]
    assert np.abs(Bs - Bf).max() < 100 * tol * np.abs(Bf).max()
    if compress is not None:
        kernels = ms.cop.info()["kernels"]
        assert [k.get("components") for k in kernels[:2]] == [[0, 1], [2]] and kernels[2]["component_pairs"] == [[0, 1, 1.0], [1, 0, -1.0]]
        assert kernels[2]["low_rank_blocks"] > 0 and not kernels[2]["symmetric_storage"]
        assert np.abs(ms.Mn - ms.Mn.T).max() < 1e-12 * np.abs(ms.Mn).max()  # the preconditioner's matrix is symmetric


def test_what_a_sector_refuses():
    one = patch()
    quad = Model3D(one, LAW, images=sector_images(4))
    with pytest.raises(ValueError, match="does not have the symmetry"):
        quad.run(lambda t: np.array([0.0, 0.0, 0.01 * t]), 1.0)
    with pytest.raises(NotImplementedError, match="volume conductor"):
        operators.Images(sector_images(4)).require_diagonal("sheets together with a volume conductor")
    operators.Images(mirror_images("z")).require_diagonal("anything")  # mirrors and translations pass


def test_uniform_field_and_mirror_images():
    """The same condition for mirrors, s R B = B, as a warning (the check is newer than the feature): two tapes side
    by side, mirror images in the plane x = 0 with an even stream function, admit a field in that plane (the
    perpendicular field of ``test_two_tapes_by_mirror_image``) and not one along x."""
    one = rect_mesh(np.linspace(1e-3, 5e-3, 5), np.linspace(-4e-3, 4e-3, 7))
    model = Model3D(one, LAW, images=mirror_images("x", signs=[1.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.run(lambda t: np.array([0.0, 0.0, 0.02 * t]), 0.2, dt_max=0.1)
    with pytest.warns(UserWarning, match="does not have the symmetry of the images"):
        model.run(lambda t: np.array([0.02 * t, 0.0, 0.0]), 0.2, dt_max=0.1)
    assert [operators.Images(mirror_images("z", signs=[-1.0])).field_mismatch(b) for b in np.eye(3)] == [2.0, 2.0, 0.0]
