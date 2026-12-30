"""Mirror symmetry of the 3D iron (``Iron3D(images=...)``): the part of the iron in the fundamental domain, with
its flat faces in the mirror planes, against the whole body written out. The scalar potential has the parity of the
sheets' stream function: held at zero on an odd plane, nothing to do on an even one."""

import warnings

import numpy as np
import pytest

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em3d import Model3D, SurfaceMesh, rect_mesh
from rebco_ai.em3d.iron import Iron3D
from rebco_ai.em3d.volume import box_tets
from rebco_ai.linalg.hmat_point import mirror_images, sector_images
from rebco_ai.materials.bh import BHCurve
from rebco_ai.materials.critical_current import KcKim

STEEL = BHCurve(np.array([0.0, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0, 2.4]), np.array([0.0, 60.0, 150.0, 400.0, 1500.0, 8000.0, 30000.0, 3.4e5]))
X = np.array([[0.0, 0.0, 0.03], [0.03, 0.005, 0.004], [0.01, 0.03, 0.012], [0.005, 0.002, 0.0125]])


def written_out(p, t, images):
    """The whole body from its part: a copy per image, coinciding nodes merged. Returns p, t and per copy the sign
    of the potential and the whole mesh's node of every node of the part."""
    P = np.vstack([p @ np.asarray(R).T + tt for R, tt, _ in images])
    _, first, inv = np.unique(np.round(P / 1e-9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    return P[first], inv[np.vstack([t + k * len(p) for k in range(len(images))])], [(sg, inv[k * len(p) : (k + 1) * len(p)]) for k, (_, _, sg) in enumerate(images)]


CASES = {  # the planes, the signs, the part of a brick of 40 x 30 x 20 mm, a uniform source field that has the symmetry
    "odd in z, field along z": ("z", [-1.0], (np.linspace(-0.02, 0.02, 7), np.linspace(-0.015, 0.015, 6), np.linspace(0.0, 0.01, 4)), [0.0, 0.0, 1.0]),
    "even in z, field in the plane": ("z", [1.0], (np.linspace(-0.02, 0.02, 7), np.linspace(-0.015, 0.015, 6), np.linspace(0.0, 0.01, 4)), [1.0, 0.3, 0.0]),
    "a quarter: even in x, odd in z": ("xz", [1.0, -1.0], (np.linspace(0.0, 0.02, 4), np.linspace(-0.015, 0.015, 6), np.linspace(0.0, 0.01, 4)), [0.0, 0.0, 1.0]),
    "an eighth: odd in x, even in y and z": ("xyz", [-1.0, 1.0, 1.0], (np.linspace(0.0, 0.02, 4), np.linspace(0.0, 0.015, 4), np.linspace(0.0, 0.01, 4)), [1.0, 0.0, 0.0]),
}


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("steel", ["linear", "saturating"])
def test_part_of_a_brick_against_the_whole_brick(case, steel):
    """A brick in a uniform source field, meshed as a half, a quarter or an eighth with mirror images, against the
    whole brick: the reaction field in the air, the reduced potential and the vector potential (the boundary
    elements', with its shell ending on the planes and its charge solve held on the odd ones; and the
    magnetisation's) to 1e-9 (measured 1e-12), linear and far into saturation; the potential in the iron up to the
    constant that the whole body leaves free and an odd plane fixes."""
    planes, signs, grid, Hdir = CASES[case]
    images = mirror_images(planes, signs=signs)
    bh, H0 = (BHCurve.linear(500.0), 1e4) if steel == "linear" else (STEEL, 2.5e6)
    p, t = box_tets(*grid)
    pf, tf, copies = written_out(p, t, images)
    Hs = lambda Y: np.tile(H0 * np.array(Hdir), (len(Y), 1))
    part, whole = Iron3D(p, t, bh, images=images), Iron3D(pf, tf, bh)
    sp_, sw = part.solve(Hs), whole.solve(Hs)
    assert sp_.converged and sw.converged and sp_.it == sw.it
    assert part.nt * len(images) == whole.nt  # the faces in the mirror planes are not boundary
    assert (len(part.held) > 0) == (-1.0 in signs)
    if steel == "saturating":
        assert np.linalg.norm(part.B_iron(sp_), axis=1).max() > 3.0
    Bp, Bw = part.field_at(sp_, X), whole.field_at(sw, X)
    assert np.abs(Bp - Bw).max() < 1e-9 * np.abs(Bw).max()
    assert np.abs(part.potential_at(sp_, X) - whole.potential_at(sw, X)).max() < 1e-9 * np.abs(whole.potential_at(sw, X)).max()
    for source in ("boundary", "magnetisation"):
        Ap, Aw = part.vector_potential_at(sp_, 3 * X[:3], source=source), whole.vector_potential_at(sw, 3 * X[:3], source=source)
        assert np.abs(Ap - Aw).max() < 1e-9 * np.abs(Aw).max()
    const = sw.psi[copies[0][1][part.held[0]]] if len(part.held) else np.mean([sw.psi[nodes] - sg * sp_.psi for sg, nodes in copies])
    for sg, nodes in copies:
        assert np.abs(sw.psi[nodes] - const - sg * sp_.psi).max() < 1e-8 * np.abs(sp_.psi).max()
    if len(part.held):
        assert np.all(sp_.psi[part.held] == 0.0) and np.abs(sp_.u[part._bheld]).max() < 1e-10 * np.abs(sp_.u).max()


def test_strips_over_a_block_with_a_mirror():
    """Two superconducting strips side by side over an iron block, in a field ramp: one strip and half the block
    with the mirror plane between them against the two strips and the block. The iron sits across the plane.
    Loss, state and the iron's field: 1e-6 (the coupling of sheets and iron is iterated to a tolerance)."""
    law = lambda: PowerLaw(KcKim(2.5e4, 0.05), n=25.0)
    images = mirror_images("x", signs=[1.0])
    xe, ye = np.linspace(1e-3, 5e-3, 7), np.linspace(-4e-3, 4e-3, 9)
    one = rect_mesh(xe, ye)
    left = rect_mesh(-xe[::-1], ye)
    both = SurfaceMesh(np.vstack([one.p, left.p]), np.vstack([one.t, left.t + one.N]))
    p, t = box_tets(np.linspace(0.0, 6e-3, 4), np.linspace(-5e-3, 5e-3, 5), np.linspace(1.5e-3, 6.5e-3, 4))
    pf, tf, _ = written_out(p, t, images)
    field = lambda t_: np.array([0.0, 0.0, 0.03 * min(t_ / 0.05, 1.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        half = Model3D(one, law(), images=images, iron=Iron3D(p, t, STEEL, images=images))
        full = Model3D(both, law(), iron=Iron3D(pf, tf, STEEL))
        rh, rf = (m.run(field, 0.05, dt_max=0.005, record=[0.05])[-1] for m in (half, full))
        bare = Model3D(one, law(), images=images).run(field, 0.05, dt_max=0.005, record=[0.05])[-1]
    assert rh["iron"].converged and 2.0 * rh["Qtr"] == pytest.approx(rf["Qtr"], rel=1e-6)
    assert np.abs(rh["x"][: half.N] - rf["x"][: half.N]).max() < 1e-6 * np.abs(rf["x"]).max()
    assert np.abs(rh["B_iron"] - rf["B_iron"][: one.Ne]).max() < 1e-6 * np.abs(rf["B_iron"]).max()
    assert abs(bare["Qtr"] / rh["Qtr"] - 1.0) > 0.02  # the block matters
    Xp = np.array([[0.0, 0.0, -5e-3], [3e-3, 1e-3, 9e-3]])
    Bh = half.field_at(rh["x"], Xp, B=field(0.05), iron_state=rh["iron"])
    Bf = full.field_at(rf["x"], Xp, B=field(0.05), iron_state=rf["iron"])
    assert np.abs(Bh - Bf).max() < 1e-6 * np.abs(Bf).max()


def test_iron_and_model_share_their_images():
    p, t = box_tets(np.linspace(0.0, 6e-3, 3), np.linspace(-5e-3, 5e-3, 3), np.linspace(1.5e-3, 6.5e-3, 3))
    one = rect_mesh(np.linspace(1e-3, 5e-3, 5), np.linspace(-4e-3, 4e-3, 5))
    law = PowerLaw(KcKim(2.5e4, 0.05), n=25.0)
    with pytest.raises(ValueError, match="same images"):
        Model3D(one, law, images=mirror_images("x", signs=[1.0]), iron=Iron3D(p, t, STEEL))
    with pytest.raises(ValueError, match="same images"):
        Model3D(one, law, images=mirror_images("x", signs=[1.0]), iron=Iron3D(p, t, STEEL, images=mirror_images("x", signs=[-1.0])))
    with pytest.raises(ValueError, match="same images"):  # rotated images are taken since 0.56.0 (test_em3d_iron_sector.py); the rule stays
        Model3D(one, law, images=mirror_images("x", signs=[1.0]), iron=Iron3D(p, t, STEEL, images=sector_images(4)))
