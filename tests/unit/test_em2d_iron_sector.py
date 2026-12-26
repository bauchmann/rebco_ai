"""Iron with a sector symmetry (decision D23): a yoke that goes all the way round, meshed as one sector. The
boundary elements take the rotated images of the interface; the potential on the two cut faces is tied weakly, so
that the faces need not have the same nodes (``em2d.iron.cut_face_tie``). The test is the full ring written out.
"""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.iron import BHCurve, Iron, IronMesh, cut_face_tie, disc_mesh, sector_mesh
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials.critical_current import KcKim

STEEL = BHCurve(np.array([0.0, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0, 2.4]), np.array([0.0, 60.0, 150.0, 400.0, 1500.0, 8000.0, 30000.0, 3.4e5]))
P1, P2 = np.array([0.020, 0.004]), np.array([0.026, 0.011])  # a strip between 11 and 23 degrees, inside the yoke's bore
PX, PY = np.array([0.004, 0.012, 0.02]), np.array([0.003, 0.009, 0.001])


def written_out(sec, images):
    """The whole yoke from one sector of it: a copy per image, the nodes that coincide merged. Returns the mesh,
    and per copy the sign of the potential and the full mesh's node of every node of the sector."""
    Np = len(sec.p)
    P = np.vstack([sec.p @ np.array([[a, b], [c, d]]).T for a, b, c, d, _ in images.maps])
    _, first, inv = np.unique(np.round(P / 1e-9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    n = len(images.maps)
    mesh = IronMesh(P[first], inv[np.vstack([sec.tri + k * Np for k in range(n)])], inv[np.vstack([sec.iface + k * Np for k in range(n)])], [])
    return mesh, [(sg, inv[k * Np : (k + 1) * Np]) for k, (*_, sg) in enumerate(images.maps)]


def sheets_of(images, law, ne=6, **kw):
    out, groups = [], []
    for a, b, c, d, sg in images.maps:
        M = np.array([[a, b], [c, d]])
        out.append(Sheet(tuple(M @ P1), tuple(M @ P2), law(), group=len(groups), ne=ne, **kw))
        groups.append(dict(circuit=0, weight=sg))
    return out, groups


def test_tie_of_two_cut_faces():
    """With the same nodes on both faces the tie is the identity. With different nodes it is the L2 projection of
    one face's trace onto the other's functions: rows sum to one, a linear function along the face is carried
    over exactly, and the face is found under the right rotation with its sign."""
    maps = [(np.array([[a, b], [c, d]]), sg) for a, b, c, d, sg in Images.sector(4).maps]
    same = sector_mesh(0.03, 0.05, np.pi / 2, nr=6, nt=4)
    ma, sl, P, sg = cut_face_tie(same.p, *same.cut, maps)
    assert sg == -1.0 and np.allclose(P, np.eye(7), atol=1e-13)
    assert np.allclose(np.hypot(*same.p[ma].T), np.hypot(*same.p[sl].T))  # paired by radius
    other = sector_mesh(0.03, 0.05, np.pi / 2, nr=6, nt=4, grade=(0.7, 1.5))
    ma, sl, P, sg = cut_face_tie(other.p, *other.cut, maps)
    ra, rb = np.hypot(*other.p[ma].T), np.hypot(*other.p[sl].T)
    assert not np.allclose(ra, rb) and np.allclose(P.sum(axis=1), 1.0, atol=1e-13) and np.allclose(P @ ra, rb, atol=1e-13)
    assert cut_face_tie(other.p, *other.cut, [(m, 1.0) for m, _ in maps])[3] == 1.0  # the periodic sector
    with pytest.raises(ValueError, match="not images of each other"):
        cut_face_tie(other.p, *other.cut, [(m, s) for m, s in maps if not np.allclose(m, [[0.0, -1.0], [1.0, 0.0]])])  # without the rotation by 90 degrees


@pytest.mark.parametrize("n,anti", [(4, True), (6, True), (3, False)])
@pytest.mark.parametrize("steel", ["linear", "saturating"])
def test_sector_of_a_yoke_against_the_whole_ring(n, anti, steel):
    """One sector of a ring yoke with its images against the ring: the potential in the iron, the reaction field
    in the bore, the reaction potential on the conductor and the linearisation that the sheet solver uses, linear
    and deep in saturation (3 T in the iron): 1e-9 (measured 1e-12; the Newton iterations are the same)."""
    images = Images.sector(n, antiperiodic=anti)
    bh, amp = (BHCurve.linear(500.0), 1e5) if steel == "linear" else (STEEL, 4e6)
    sec = sector_mesh(0.03, 0.05, 2 * np.pi / n, nr=5, nt=6)
    ring, copies = written_out(sec, images)
    ms = Model2D([Sheet(tuple(P1), tuple(P2), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], images=images, iron=Iron(sec, bh))
    mf = Model2D(*sheets_of(images, lambda: Ohmic(1e-9)), iron=Iron(ring, bh))
    K = amp * (1.0 + 0.3 * np.arange(ms.Ne))
    ss, sf = ms.iron.solve(K), mf.iron.solve(np.concatenate([sg * K for sg, _ in copies]))
    assert ss["converged"] and sf["converged"] and ss["its"] == sf["its"]
    if steel == "saturating":
        assert np.sqrt(ss["b2"].max()) > 2.5
    for sg, nodes in copies:  # every copy of the sector carries the sector's potential with its sign
        assert np.abs(sf["A"][nodes] - sg * ss["A"]).max() < 1e-9 * np.abs(ss["A"]).max()
    Bs, Bf = np.array(ms.iron.B_points(ss, PX, PY)), np.array(mf.iron.B_points(sf, PX, PY))
    assert np.abs(Bs - Bf).max() < 1e-9 * np.abs(Bf).max()
    Arf = mf.iron.Ar_sheets(sf)[: ms.Ne]
    assert np.abs(ms.iron.Ar_sheets(ss) - Arf).max() < 1e-9 * np.abs(Arf).max()
    Us, Ws = ms.iron.linearization(ss)
    Uf, Wf = mf.iron.linearization(sf)
    Lf = (Uf @ Wf)[: ms.Ne] @ np.vstack([sg * np.eye(ms.Ne) for sg, _ in copies])
    assert np.abs(Us @ Ws - Lf).max() < 1e-8 * np.abs(Lf).max()


def test_cut_faces_with_different_nodes():
    """The two cut faces graded differently, so that their nodes do not match: against a fine mesh the error is
    that of the mesh with matching faces (the tie adds none that can be seen), and it falls at second order."""
    images = Images.sector(4)

    def solve(nr, nt, grade):
        m = Model2D([Sheet(tuple(P1), tuple(P2), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], images=images,
                    iron=Iron(sector_mesh(0.03, 0.05, np.pi / 2, nr=nr, nt=nt, grade=grade), STEEL))  # fmt: skip
        st = m.iron.solve(1.5e6 * (1.0 + 0.3 * np.arange(m.Ne)))
        assert st["converged"]
        return np.array(m.iron.B_points(st, PX, PY)), m.iron.tie[2]

    ref, _ = solve(20, 25, (1.0, 1.0))
    err = {}
    for nr, nt in ((4, 5), (8, 10)):
        for grade in ((1.0, 1.0), (0.7, 1.5), (1.6, 0.8)):
            B, P = solve(nr, nt, grade)
            assert np.allclose(P, np.eye(len(P))) == (grade == (1.0, 1.0))
            err[nr, grade] = np.abs(B - ref).max() / np.abs(ref).max()
    for grade in ((0.7, 1.5), (1.6, 0.8)):
        assert err[4, grade] < 1.3 * err[4, (1.0, 1.0)] and err[8, grade] < 1.3 * err[8, (1.0, 1.0)]
        assert err[8, grade] < err[4, grade] / 3.0
    assert err[8, (1.0, 1.0)] < 0.03


@pytest.mark.parametrize("mirror", [1.0, -1.0])
def test_half_a_sector_with_a_mirror(mirror):
    """A quadrupole that is also mirror symmetric: the model is half a sector, 45 degrees. Its two straight faces
    are mirror lines, not cut faces: the potential is odd on one (held nodes) and even on the other (nothing to
    do), which of the two depends on the mirror's sign. Against the whole ring: 1e-9."""
    images = Images.sector(4, mirror=mirror)
    sec = sector_mesh(0.03, 0.05, np.pi / 4, nr=5, nt=4, hold="b" if mirror > 0 else "a")
    assert sec.cut is None
    ring, copies = written_out(sec, images)
    ms = Model2D([Sheet(tuple(P1), tuple(P2), Ohmic(1e-9), group=0, ne=6)], [dict(circuit=0, weight=1.0)], images=images, iron=Iron(sec, STEEL))
    mf = Model2D(*sheets_of(images, lambda: Ohmic(1e-9)), iron=Iron(ring, STEEL))
    K = 3e6 * (1.0 + 0.3 * np.arange(ms.Ne))
    ss, sf = ms.iron.solve(K), mf.iron.solve(np.concatenate([sg * K for sg, _ in copies]))
    assert np.sqrt(ss["b2"].max()) > 1.5
    for sg, nodes in copies:
        assert np.abs(sf["A"][nodes] - sg * ss["A"]).max() < 1e-9 * np.abs(ss["A"]).max()
    Bs, Bf = np.array(ms.iron.B_points(ss, PX, PY)), np.array(mf.iron.B_points(sf, PX, PY))
    assert np.abs(Bs - Bf).max() < 1e-9 * np.abs(Bf).max()


def test_run_of_a_quadrupole_with_a_yoke_on_one_sector():
    """Tapes with Kc(B) ramped to 0.7 Ic inside a saturating yoke: one sector (its cut faces with different nodes
    or the same) against the four tapes and the whole ring. With the same nodes loss and energy agree to 1e-6
    (measured 1e-13); with different nodes to the mesh's accuracy; and the yoke is felt (the stored energy)."""
    law = lambda: PowerLaw(KcKim(Jc0=1.25e10, B0=0.05), n=25.0)
    images = Images.sector(4)
    Ic = 2.5e4 * float(np.linalg.norm(P2 - P1))
    cur = lambda t: np.array([0.7 * Ic * min(t, 1.0)])
    kw = dict(breakpoints=[1.0], record=[1.0, 1.3], dt_max=0.1, scheme="euler")
    one = lambda iron: Model2D([Sheet(tuple(P1), tuple(P2), law(), group=0, ne=10, grade=0.5)], [dict(circuit=0, weight=1.0)], images=images, iron=iron)
    sec = sector_mesh(0.03, 0.05, np.pi / 2, nr=5, nt=8)
    ring, _ = written_out(sec, images)
    rs = one(Iron(sec, STEEL)).run(cur, 1.3, **kw)
    rf = Model2D(*sheets_of(images, law, ne=10, grade=0.5), iron=Iron(ring, STEEL)).run(cur, 1.3, **kw)
    for a, b in zip(rs, rf, strict=True):
        assert a["Q"] == pytest.approx(b["Q"], rel=1e-6) and a["W"] == pytest.approx(b["W"], rel=1e-6)
    rn = one(Iron(sector_mesh(0.03, 0.05, np.pi / 2, nr=5, nt=8, grade=(0.7, 1.5)), STEEL)).run(cur, 1.3, **kw)
    assert rn[-1]["Q"] == pytest.approx(rs[-1]["Q"], rel=0.02) and rn[-1]["W"] == pytest.approx(rs[-1]["W"], rel=0.02)
    bare = one(None).run(cur, 1.3, **kw)
    assert abs(bare[-1]["W"] / rs[-1]["W"] - 1.0) > 0.004  # measured 0.7 %: the yoke is far from this small coil, and it is there


def test_what_is_refused_and_what_is_not():
    sh = lambda: Sheet(tuple(P1), tuple(P2), Ohmic(1e-9), group=0, ne=6)
    mk = lambda mesh, images=Images.sector(4): Model2D([sh()], [dict(circuit=0, weight=1.0)], images=images, iron=Iron(mesh, BHCurve.linear(100.0)))  # noqa: B008
    # iron that reaches the sector's edge without saying which faces are cut: it would get an even mirror's condition
    with pytest.raises(ValueError, match="neither interface nor cut face"):
        mk(sector_mesh(0.03, 0.05, np.pi / 2, nr=3, nt=4, cut=False))
    # a piece of iron inside the sector needs no cut
    assert mk(disc_mesh(0.004, 3, 12, x0=0.035, y0=0.02)).iron.tie is None
    # faces that are not a sector of the model's symmetry
    with pytest.raises(ValueError, match="not images of each other"):
        mk(sector_mesh(0.03, 0.05, np.pi / 3, nr=3, nt=4))
    # the mesh goes through a file with its cut
    m = sector_mesh(0.03, 0.05, np.pi / 2, nr=3, nt=4)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        m.save(tmp + "/s.npz")
        back = IronMesh.load(tmp + "/s.npz")
    assert np.array_equal(back.cut[0], m.cut[0]) and np.array_equal(back.cut[1], m.cut[1])
