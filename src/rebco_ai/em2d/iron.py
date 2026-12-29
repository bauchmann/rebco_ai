"""Nonlinear iron for ``Model2D``: P1 finite elements in the iron (total potential, nu(|B|^2)) coupled to a
collocation boundary-element method on the iron-air interface (Johnson-Nedelec coupling). The air (aperture,
coil, the unbounded exterior) is not meshed: the sheet currents enter through their potential A_s at the
collocation points, and the iron acts back through the boundary representation of its reaction potential

    A_r(x) = sum_f [ q_f int_f G(x, y) ds_y  -  sum_k A_k int_f dG/dn_y(x, y) N_k(y) ds_y ]      (x in air)

with A P1 on the interface nodes (shared with the FEM), q = dA/dn P0 per interface edge, n pointing from the
air into the iron, G the free-space kernel with the model's mirror images. Per iron state:

  FEM  (iron nodes, A = 0 on the held nodes):    int_iron nu(B) grad A . grad w  +  nu0 int_Gamma q w ds = 0
  BEM  (collocation at the edge midpoints x_e):  A(x_e)/2 + sum_f int_f A dG/dn  -  sum_f q_f int_f G  =  A_s(x_e)

Newton on the nonlinear nu (sparse LU of the coupled matrix). For the sheet solver the iron provides
``Ar_sheets`` (element integrals of A_r over the sheet elements), ``B_sheets`` / ``B_points`` (its field in the
air) and ``linearization`` (dA_r/dK = U W, rank = number of interface edges).

Two metrics, as in ``Model2D``:
  Cartesian      -laplace A = J,                    G = -ln d / 2 pi,   unknown A_z, per unit length
  axisymmetric   -div((nu / r) grad psi) = J_theta, G = m_ring / 2 pi,  unknown psi = r A_theta, totals
The axisymmetric operator is not the Laplacian, so Green's identity carries 1/r at the boundary point: the BEM
unknown is the CONORMAL flux q = (1/r) dpsi/dn and the double layer is int (1/r_y) dG/dn_y N_k. With that
convention every formula above is unchanged.

Things that are expensive to rediscover (from the research code's notes):
  * ``solve(...)["A"]`` is the TOTAL potential in the iron; ``B_points`` and ``B_sheets`` return the REACTION
    field only. They are not the same quantity. If a coupled answer is badly wrong, check the two BEM
    identities first (double layer of a constant = 1/2; Green's identity for a source harmonic inside the
    iron) and the FEM against a Dirichlet problem, before suspecting either.
  * The applied field must reach the iron (``Model2D`` passes it; a direct ``solve`` needs ``A_ext_coll``).
  * In axisymmetry B = grad psi / r from a P1 psi is only first order, and 1/r amplifies it where the mean
    radius of a triangle is of the order of its size: per-element B on triangles touching the axis is noise
    (+-35 % on a test ball while psi was right to 1e-3). Read iron fields a few elements off the axis.
  * A lamination packing factor folds into the B-H curve (``materials.bh.BHCurve.from_file(pack=...)``).

Anisotropic iron (0.115.0, ``docs/dev/ANISOTROPIC_IRON.md``). A region's law may be a
``materials.bh.AnisotropicBH``: H = h_along(B . e) e + nu_across(B . t) t with a unit axis e per triangle (at
its centroid) and t at right angles to it in the plane. With b_k = (dN_k/dy, -dN_k/dx) (times 1/rbar in the
axisymmetric metric) the field of the shape function N_k, the element's residual is w b_k . H(B) and its
tangent w b_k . (dH/dB) b_l, with w the element's weight; for an isotropic curve that is the expression above.
The tangent is symmetric. The state's ``nu`` holds the secant reluctivity along the axis on such triangles and
``nu_across`` the one across it (equal to ``nu`` on all others).

Permanent magnets (not in the research code). A region of the mesh may be a ``materials.bh.PermanentMagnet``:
H = nu (B - Br) with the remanence vector Br and the recoil reluctivity nu = 1 / (mu0 mu_r). Tangential H is
continuous across the magnet's surface as across iron's, so the weak form gains one known term,

    int nu grad A . grad w  -  int nu (Br_x dw/dy - Br_y dw/dx)  +  nu0 int_Gamma q w ds = 0,

and nothing else changes: the boundary elements see the magnet through A and q on its surface. In the
axisymmetric metric the term is the same expression in (z, r), WITHOUT the 1/r that the stiffness carries
(it comes from int H . B_w r dA with B_w = (dw/dr, -dw/dz) / r). The magnet is static: its field is there
from the start of a run, so a virgin conductor is one that was cooled in that field (no screening currents
from the magnet). ``magnet_scale`` ramps the remanence in time instead, which is a magnet of adjustable
strength, not a magnet that is moved in.

Ported from ``sc2d/iron.py`` of the research code. The magnet-specific yoke meshes are not here; structured
meshes that need no mesh generator are (``disc_mesh``, ``axi_torus_mesh``, ``axi_ball_mesh``), and
``IronMesh.from_gmsh`` reads any gmsh model.
"""

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee

from ..kernels import log2d, ring
from ..linalg.factor import PermutedLU
from ..linalg.gmres import fgmres
from ..linalg.linesearch import backtrack
from ..materials.bh import MU0, NU0, AnisotropicBH, BHCurve, PermanentMagnet

__all__ = ["AnisotropicBH", "BHCurve", "Iron", "IronAxisymmetric", "IronCartesian", "IronMesh", "PermanentMagnet", "axi_ball_mesh", "axi_torus_mesh", "cut_face_tie", "disc_mesh", "sector_mesh"]


def _f4(f1, f2):
    return np.stack([f1[..., 0], f1[..., 1], f2[..., 0], f2[..., 1]], axis=-1)



class _BorderedLU:
    """The factorisation of the iron's Jacobian [[J, Mq], [BA, V]], ordered for its shape: the nodes the boundary
    elements do not touch first, in reverse Cuthill-McKee order (a band), then the boundary's nodes and the boundary
    elements' q, which are dense. SuperLU's own column ordering, as before, spent its time on the fill the dense
    block makes: 1.2 s against 0.2 s on a yoke of 12000 triangles with 422 boundary elements.
    ``order``: the permutation, which depends on the mesh only (``ordering``). ``solve`` as SuperLU's."""

    @staticmethod
    def ordering(J, G):
        inner = np.flatnonzero(~G)
        band = reverse_cuthill_mckee(sp.csr_matrix(J)[inner][:, inner], symmetric_mode=True)
        return np.r_[inner[band], np.flatnonzero(G)]

    def __init__(self, J, Mq, BA, V, order):
        n = J.shape[0] + V.shape[0]
        A = sp.bmat([[J, Mq], [BA, sp.csr_matrix(V)]], format="csr")
        self._f = PermutedLU(A, np.r_[order, np.arange(J.shape[0], n)])  # ``linalg.factor``: SuperLU in the order given
        self.p, self.lu = self._f.p, self._f.lu

    def solve(self, b):
        return self._f.solve(b)


class IronCartesian:
    """Total A_z, per unit length."""

    axisym = False
    name = "cart"
    ar_scale = 1.0

    def fem_weights(self, p, tri):
        """(fw, rs2): fw multiplies the stiffness, rs2 turns |grad u|^2 into |B|^2."""
        n = len(tri)
        return np.ones(n), np.ones(n)

    def vol(self, p, tri, area):
        return area

    def single(self, px, py, f1, f2):
        return log2d.seg_potential(px, py, f1[..., 0], f1[..., 1], f2[..., 0], f2[..., 1])

    def single_field(self, px, py, f1, f2):
        return log2d.seg_field(px, py, f1[..., 0], f1[..., 1], f2[..., 0], f2[..., 1])

    def double(self, px, py, f1, f2, nn):
        return log2d.dl_linear(px, py, f1[..., 0], f1[..., 1], f2[..., 0], f2[..., 1], nn[..., 0], nn[..., 1])[0]

    def double_field(self, px, py, f1, f2, nn):
        """B of a unit P1 nodal value: ((B1x, B1y), (B2x, B2y)) with B = (dD/dy, -dD/dx)."""
        _, ((D1x, D1y), (D2x, D2y)) = log2d.dl_linear(px, py, f1[..., 0], f1[..., 1], f2[..., 0], f2[..., 1], nn[..., 0], nn[..., 1])
        return (D1y, -D1x), (D2y, -D2x)

    def source(self, px, py, E, images):
        return log2d.potential_points(px, py, E, images=images)

    def check_images(self, images):
        pass  # mirrors and rotations (a sector): the boundary elements take the images as linear maps


class IronAxisymmetric:
    """psi = r A_theta, revolved about x = z with y = r; totals. ``order``: Gauss order of the double layer's
    remainder (16 gives a self term good to about 1e-7).

    ``ar_scale`` = 2 pi: the sheet solver's applied-potential term is hw A_theta = 2 pi r h A_theta = 2 pi h psi."""

    axisym = True
    name = "axi"
    ar_scale = 2.0 * np.pi

    def __init__(self, order=16):
        self.order = int(order)

    def fem_weights(self, p, tri):
        """1/rbar on the stiffness and 1/rbar^2 on |grad psi|^2: the one-point centroid rule for int (1/r),
        second order in the element size like the P1 elements themselves. The element matrix stays a positive
        multiple of grad N_i . grad N_j, so a constant psi is annihilated exactly (psi = const means B = 0).
        A triangle with all its vertices on the axis has no centroid radius and is refused; one vertex on the
        axis is allowed, with reduced accuracy there (the exact psi goes like r^2, which P1 cannot follow)."""
        rbar = np.asarray(p, float)[tri, 1].mean(axis=1)
        if np.any(rbar <= 0.0):
            raise ValueError("axisymmetric iron: every triangle needs a positive mean radius (column 1 is r)")
        return 1.0 / rbar, 1.0 / (rbar * rbar)

    def vol(self, p, tri, area):
        return 2.0 * np.pi * np.asarray(p, float)[tri, 1].mean(axis=1) * area

    def single(self, px, py, f1, f2):
        return ring.seg_psi_axi(px, py, _f4(f1, f2))

    def single_field(self, px, py, f1, f2):
        return ring.seg_field_axi(px, py, _f4(f1, f2))

    def double(self, px, py, f1, f2, nn):
        return ring.dl_linear_axi(px, py, _f4(f1, f2), nn[..., 0], nn[..., 1], order=self.order, want_grad=False)[0]

    def double_field(self, px, py, f1, f2, nn):
        return ring.dl_linear_axi(px, py, _f4(f1, f2), nn[..., 0], nn[..., 1], order=self.order)[1]

    def source(self, px, py, E, images):
        return ring.psi_points_axi(px, py, E, images=images)

    def check_images(self, images):
        ring.axi_terms(images)  # refuses a mirror in r


_IRON_METRICS = {"cart": IronCartesian, "axi": IronAxisymmetric}


# ------------------------------------------------------------------------------------------------- mesh
class IronMesh:
    """Triangles of the iron; interface edges (iron to air) with normals from the air into the iron; held
    (Dirichlet, A = 0) nodes, which are the nodes on a symmetry line where the potential is odd.
    The iron may consist of several disconnected pieces. ``region``: an integer per triangle (default 0) that
    ``Iron`` maps to a material: different steels, permanent magnets with their own magnetisation."""

    @classmethod
    def merge(cls, meshes, regions=None, weld=False):
        """One mesh of several pieces (the plates and barrels of a yoke, each from ``axi_torus_mesh`` or a
        generator of one's own): nodes, triangles, interface edges and held nodes joined, the indices shifted.
        regions: None keeps each piece's own region numbers; "piece" numbers the triangles of piece k with k,
        for a material per piece. Pieces with a ``cut`` (a sector of iron that goes all the way round) are
        refused: their two faces belong to one piece, and joining says nothing about them.

        Pieces that TOUCH (two blocks of different material side by side) are one body of iron: the face they
        share is not a boundary. weld=True joins them there: nodes of different pieces that coincide become
        one, and the interface edges that the two pieces both have are dropped; the pieces must have the same
        nodes along the shared face. Without it touching pieces are refused (``IronMesh`` checks): left as two
        boundaries on top of each other they gave a wrong field without any sign of it (until 0.115.2:
        KNOWN_ISSUES 0.115.3)."""
        meshes = list(meshes)
        if not meshes:
            raise ValueError("IronMesh.merge: no mesh given")
        if any(m.cut is not None for m in meshes):
            raise NotImplementedError("IronMesh.merge: a piece with cut= cannot be merged")
        if regions not in (None, "piece"):
            raise ValueError("IronMesh.merge: regions is None or 'piece'")
        off = np.concatenate([[0], np.cumsum([len(m.p) for m in meshes])])
        p, tri = np.vstack([m.p for m in meshes]), np.vstack([m.tri + off[k] for k, m in enumerate(meshes)])
        iface = np.vstack([m.iface + off[k] for k, m in enumerate(meshes)])
        dirn = np.concatenate([m.dir_nodes + off[k] for k, m in enumerate(meshes)]).astype(int)
        region = np.concatenate([np.full(len(m.tri), k) if regions == "piece" else m.region for k, m in enumerate(meshes)])
        if weld and len(meshes) > 1:
            from scipy.spatial import cKDTree

            rep = np.arange(len(p))
            for i, j in sorted(cKDTree(p).query_pairs(1e-9 * float(np.ptp(p, axis=0).max()))):  # i < j: the lowest index stands for all
                rep[j] = rep[i]
            tri, iface, dirn = rep[tri], rep[iface], rep[dirn]
            _, inv, cnt = np.unique(np.sort(iface, axis=1), axis=0, return_inverse=True, return_counts=True)
            iface = iface[cnt[inv.ravel()] == 1]  # an edge that two pieces have is inside the iron
            used = np.unique(tri)
            new = -np.ones(len(p), int)
            new[used] = np.arange(len(used))
            p, tri, iface, dirn = p[used], new[tri], new[iface], new[dirn]
        return cls(p, tri, iface, dir_nodes=dirn, region=region)

    def __init__(self, p, tri, iface, dir_nodes=(), region=None, cut=None):
        self.p = np.asarray(p, float)
        # cut: (nodes on one cut face, nodes on the other) of a sector of iron that goes all the way round: the
        # second face is the image of the first under one of the model's rotations, and the potential on it is
        # that of the first times the rotation's sign. The two faces need not have the same nodes (``Iron``).
        self.cut = None if cut is None else (np.unique(np.asarray(cut[0], int)), np.unique(np.asarray(cut[1], int)))
        self.tri = np.asarray(tri, int)
        self.region = np.zeros(len(self.tri), int) if region is None else np.asarray(region, int).reshape(-1)
        if self.region.shape != (len(self.tri),):
            raise ValueError("region needs one integer per triangle")
        self.iface = np.asarray(iface, int).reshape(-1, 2)
        self.dir_nodes = np.unique(np.asarray(dir_nodes, int))
        e2t = {}
        for a, b, c in self.tri:
            for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
                e2t[(min(i, j), max(i, j))] = k
        P1, P2 = self.p[self.iface[:, 0]], self.p[self.iface[:, 1]]
        t = P2 - P1
        L = np.linalg.norm(t, axis=1)
        t = t / L[:, None]
        n = np.column_stack([-t[:, 1], t[:, 0]])
        try:
            third = np.array([e2t[(min(i, j), max(i, j))] for i, j in self.iface])
        except KeyError as err:
            raise ValueError(f"interface edge {err.args[0]} is not an edge of any triangle") from None
        side = np.einsum("ij,ij->i", self.p[third] - 0.5 * (P1 + P2), n)
        n[side < 0] *= -1.0
        self.n, self.L = n, L
        # No interface edge may lie on another: that is two pieces of iron touching, with their common face
        # given as boundary of both. The boundary elements then collocate each edge ON the other, where its
        # double layer jumps, and the field comes out wrong without a sign (measured: 3 % with equal linear iron
        # on both sides, 43 % with mu_r = 1000 against 50, a factor 6.7 with two different stacks of plates).
        mid, tol = 0.5 * (P1 + P2), 1e-9 * float(np.ptp(self.p, axis=0).max()) if len(self.p) else 0.0
        for i0 in range(0, len(mid), 2048):
            d = mid[i0 : i0 + 2048, None, :] - P1[None, :, :]
            s = np.einsum("ijk,jk->ij", d, t)
            off = np.abs(d[..., 0] * t[None, :, 1] - d[..., 1] * t[None, :, 0])
            on = (off < tol) & (s > tol) & (s < L[None, :] - tol)
            on[np.arange(len(d)), i0 + np.arange(len(d))] = False
            if on.any():
                i, j = np.argwhere(on)[0]
                raise ValueError(f"at least {int(on.any(axis=1).sum())} interface edges lie on other interface edges (one at ({mid[i0 + i, 0]:.6g}, {mid[i0 + i, 1]:.6g}), "
                                 f"edges {i0 + i} and {j}): pieces of iron that touch are one body, and the face they share is not a boundary. Join them with "
                                 "IronMesh.merge(pieces, weld=True) (the same nodes along the shared face), or mesh the body as one with a region per material")  # fmt: skip

    @classmethod
    def from_gmsh(cls, iron_tag, iface_tags, dir_tags):
        """Read the current gmsh model (gmsh must be installed and a model meshed): physical surface
        ``iron_tag`` (or several: each becomes a region with its tag as number), physical curves of the
        interface and of the held boundary."""
        import gmsh

        tags, coords, _ = gmsh.model.mesh.getNodes()
        idx = {int(t): i for i, t in enumerate(tags)}
        p = coords.reshape(-1, 3)[:, :2]

        def elems(dim, tag):
            out = []
            for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
                types, _, nodes = gmsh.model.mesh.getElements(dim, ent)
                for ty, nd in zip(types, nodes, strict=True):
                    out.append(np.array([idx[int(v)] for v in nd]).reshape(-1, {1: 2, 2: 3}[int(ty)]))
            return np.vstack(out) if out else np.zeros((0, dim + 1), int)

        tags_2d = [int(iron_tag)] if np.isscalar(iron_tag) else [int(t) for t in iron_tag]
        parts = [elems(2, t) for t in tags_2d]
        tri = np.vstack(parts)
        region = np.concatenate([np.full(len(pt), t) for pt, t in zip(parts, tags_2d, strict=True)])
        iface = np.vstack([elems(1, t) for t in iface_tags])
        dirn = np.concatenate([elems(1, t).ravel() for t in dir_tags]) if dir_tags else np.zeros(0, int)
        used = np.unique(tri.ravel())
        remap = -np.ones(len(p), int)
        remap[used] = np.arange(len(used))
        return cls(p[used], remap[tri], remap[iface], remap[dirn[np.isin(dirn, used)]], region=region if len(tags_2d) > 1 else None)

    def save(self, fname):
        extra = {} if self.cut is None else dict(cut_a=self.cut[0], cut_b=self.cut[1])
        np.savez(fname, p=self.p, tri=self.tri, iface=self.iface, dir_nodes=self.dir_nodes, region=self.region, **extra)

    @classmethod
    def load(cls, fname):
        d = np.load(fname)
        return cls(d["p"], d["tri"], d["iface"], d["dir_nodes"], region=d["region"] if "region" in d.files else None,
                   cut=(d["cut_a"], d["cut_b"]) if "cut_a" in d.files else None)


def _hat_products(ta, tb):
    """G[i, j] = int N_i^a N_j^b dt for the piecewise-linear hat functions on the nodes ta and tb (sorted, on the
    same interval): exact, by two Gauss points on every piece of the merged partition."""
    G = np.zeros((len(ta), len(tb)))
    cuts = np.unique(np.concatenate([ta, tb]))
    g = 0.5 / np.sqrt(3.0)
    for ic in range(len(cuts) - 1):
        lo, hi = cuts[ic], cuts[ic + 1]
        ia = int(np.clip(np.searchsorted(ta, 0.5 * (lo + hi)) - 1, 0, len(ta) - 2))
        ib = int(np.clip(np.searchsorted(tb, 0.5 * (lo + hi)) - 1, 0, len(tb) - 2))
        for q in (0.5 - g, 0.5 + g):
            t = lo + q * (hi - lo)
            wa = (t - ta[ia]) / (ta[ia + 1] - ta[ia])
            wb = (t - tb[ib]) / (tb[ib + 1] - tb[ib])
            G[np.ix_([ia, ia + 1], [ib, ib + 1])] += 0.5 * (hi - lo) * np.outer([1.0 - wa, wa], [1.0 - wb, wb])
    return G


def cut_face_tie(p, master, slave, maps):
    """The weak tie of the two cut faces of a sector (D23: the faces need not have the same nodes).

    The potential on the second face is the image of the first: A(M x) = s A(x) for the rotation M with sign s
    that takes the first face onto the second. With different nodes on the two that cannot hold point by point;
    it is asked for in the mean against the second face's own shape functions (a mortar condition),

        int_face N_i^b ( A^b - s A^a o M^-1 ) dt = 0      for every node i of the second face,

    which makes the second face's values the L2 projection of the first's: A^b = s P A^a, P = Mbb^-1 Mba. The
    normal flux needs no condition: it is the natural one, as across any interior line of the iron.
    Returns (nodes of the first face in order, nodes of the second in order, P, s). With the same nodes on both
    faces P is the identity. p: node coordinates; maps: [(M (2, 2), sign)] of the model's images."""
    pa = p[master]
    c = pa.mean(axis=0)
    _, _, vt = np.linalg.svd(pa - c)
    oa = np.argsort((pa - c) @ vt[0])
    master, pa = np.asarray(master)[oa], pa[oa]
    seg = np.diff(pa, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    ta = np.concatenate([[0.0], np.cumsum(seglen)])
    best = None
    for M, sg in maps:
        if np.allclose(M, np.eye(2)):
            continue
        y = p[slave] @ M  # M^-1 x for an orthogonal M, row-wise
        # the foot of every back-mapped node on the first face's polyline
        w = np.einsum("ikj,kj->ik", y[:, None, :] - pa[None, :-1, :], seg) / seglen[None, :] ** 2
        w = np.clip(w, 0.0, 1.0)
        foot = pa[None, :-1, :] + w[:, :, None] * seg[None, :, :]
        d = np.linalg.norm(y[:, None, :] - foot, axis=2)
        k = np.argmin(d, axis=1)
        off = float(np.max(d[np.arange(len(y)), k] / seglen[k]))
        if best is None or off < best[0]:
            best = (off, sg, ta[k] + w[np.arange(len(y)), k] * seglen[k])
    if best is None or best[0] > 0.05:
        raise ValueError("the two cut faces of the iron are not images of each other under any rotation of the model's images"
                         + ("" if best is None else f" (the nearest leaves a node {best[0]:.2g} of an edge length off the other face)"))
    _, sg, tb = best
    ob = np.argsort(tb)
    slave, tb = np.asarray(slave)[ob], tb[ob]
    if abs(tb[0] - ta[0]) > 0.05 * seglen[0] or abs(tb[-1] - ta[-1]) > 0.05 * seglen[-1]:
        raise ValueError("the two cut faces of the iron do not have the same length")
    tb[0], tb[-1] = ta[0], ta[-1]
    P = np.linalg.solve(_hat_products(tb, tb), _hat_products(tb, ta))
    P[np.abs(P) < 1e-14] = 0.0
    return master, slave, P, sg


class Iron:
    """FEM-BEM iron coupled to a ``Model2D``: ``Model2D(..., iron=Iron(mesh, bh, metric=...))``.
    mesh: ``IronMesh``; bh: a ``materials.bh.BHCurve``, or {region: law} for a mesh with regions, where a law is
    a ``BHCurve``, an ``AnisotropicBH`` or a ``PermanentMagnet``; images: the images of the iron (default, and what D23 asks for: the
    model's), mirrors or the rotations of a sector (then iron that reaches the sector's edge needs
    ``IronMesh(cut=...)``: ``cut_face_tie``);
    metric: "cart", "axi" or an instance; tol: Newton tolerance on the potential, relative to the source.
    magnet_scale: None, or a callable t -> factor on every remanence (see the module text)."""

    def __init__(self, mesh, bh, images=None, tol=1e-10, verbose=False, metric="cart", magnet_scale=None):
        self.mesh, self.tol, self.verbose = mesh, tol, verbose
        regions = [int(r) for r in np.unique(mesh.region)]
        if isinstance(bh, dict):
            missing = [r for r in regions if r not in bh]
            if missing:
                raise ValueError(f"no material for the mesh regions {missing}")
            self.laws = {r: bh[r] for r in regions}
        elif len(regions) > 1:
            raise ValueError(f"the mesh has the regions {regions}: give a material for each, {{region: law}}")
        else:
            self.laws = {regions[0]: bh}
        self.bh = next(iter(self.laws.values()))  # the only law of a mesh without regions
        self.is_linear = all(law.is_linear for law in self.laws.values())
        self.magnet_regions = [r for r, law in self.laws.items() if isinstance(law, PermanentMagnet)]
        self.magnet_scale = magnet_scale
        if isinstance(metric, str):
            if metric not in _IRON_METRICS:
                raise ValueError(f"iron metric must be 'cart' or 'axi', not {metric!r}")
            metric = _IRON_METRICS[metric]()
        self.metric = metric
        self.images = images
        self.state = None
        self.aniso = []
        self._lin_cache = None
        self._BAf = None
        self._lu = None  # the factorisation the Newton steps are preconditioned with (``direction``)
        self.stale = 12  # GMRES iterations of one Newton step beyond which that factorisation is replaced
        self.eta = 1e-8  # the relative residual of a Newton step
        self.stats = dict(solves=0, newton=0, damped=0, linearizations=0, unconverged=0, factorisations=0, gmres=0)

    # ----------------------------------------------------------------------------- setup
    def attach(self, model):
        tw = time.time()
        self.model = model
        if self.images is None:
            self.images = model.images
        if self.metric.axisym != model.metric.axisym:
            raise ValueError(f"iron metric '{self.metric.name}' does not match the model's '{model.metric.name}'")
        self.metric.check_images(self.images)
        # the images as linear maps y -> M y with the sign of the potential: mirrors, and the rotations of a sector.
        # The image of a boundary segment carries the image of its normal, M n; nothing else changes in the kernels.
        self._maps = [(np.array([[a, b], [c, d]]), float(sg)) for a, b, c, d, sg in self.images.maps]
        m = self.mesh
        p, tri = m.p, m.tri
        Np = len(p)
        X = p[tri]  # (Nt, 3, 2)
        d1 = X[:, 1] - X[:, 0]
        d2 = X[:, 2] - X[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        if np.any(det == 0.0):
            raise ValueError("degenerate triangles in the iron mesh")
        # the boundary representation holds in the air only: no sheet element may lie inside the iron
        ends = np.vstack([model.E[:, :2], model.E[:, 2:], np.column_stack([model.xc, model.yc])])
        for i0 in range(0, len(ends), 512):
            r0 = ends[i0 : i0 + 512, None, :] - X[None, :, 0, :]
            u = (r0[..., 0] * d2[None, :, 1] - r0[..., 1] * d2[None, :, 0]) / det[None, :]
            v = (d1[None, :, 0] * r0[..., 1] - d1[None, :, 1] * r0[..., 0]) / det[None, :]
            inside = (u > 1e-9) & (v > 1e-9) & (u + v < 1.0 - 1e-9)
            if np.any(inside):
                pt = ends[i0 + np.nonzero(inside.any(axis=1))[0][0]]
                raise ValueError(f"a sheet element lies inside the iron (at {pt[0]:.6g}, {pt[1]:.6g}): the iron acts on the sheets through "
                                 "its boundary representation, which holds in the air only")  # fmt: skip
        self.area = 0.5 * np.abs(det)
        inv = np.stack([np.stack([d2[:, 1], -d1[:, 1]], -1), np.stack([-d2[:, 0], d1[:, 0]], -1)], -2) / det[:, None, None]
        gref = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        self.grad = np.einsum("tij,kj->tki", inv, gref)  # (Nt, 3, 2): grad N_k
        self.fw, self.rs2 = self.metric.fem_weights(p, tri)
        self.tvol = self.metric.vol(p, tri, self.area)
        # materials per triangle; the remanence of the magnets and its load vector (for a remanence factor 1)
        self.rsel = {r: np.nonzero(m.region == r)[0] for r in self.laws}
        self.Brem = np.zeros((len(tri), 2))
        cen = X.mean(axis=1)
        for r in self.magnet_regions:
            el = self.rsel[r]
            self.Brem[el] = self.laws[r].remanence(cen[el, 0], cen[el, 1])
        # anisotropic regions: the unit axis per triangle, and the shape functions' fields b_k (Nt, 3, 2)
        self.aniso = []
        for r, law in self.laws.items():
            if isinstance(law, AnisotropicBH):
                el = self.rsel[r]
                s_ = np.sqrt(self.rs2[el])[:, None, None]
                self.aniso.append((law, el, law.axes(cen[el]), s_ * np.stack([self.grad[el][:, :, 1], -self.grad[el][:, :, 0]], axis=-1)))
        self.fpm = np.zeros(Np)
        if self.magnet_regions:
            nu0, _ = self._nu(np.zeros(len(tri)))
            fl = (self.area * nu0)[:, None] * (self.Brem[:, 0, None] * self.grad[:, :, 1] - self.Brem[:, 1, None] * self.grad[:, :, 0])
            np.add.at(self.fpm, tri, fl)
        # unknowns: free nodes (not held), then q per interface edge
        free = np.ones(Np, bool)
        free[m.dir_nodes] = False
        self.tie = None
        if m.cut is not None:
            # A sector of iron that goes all the way round: the values on the second cut face follow from those
            # on the first (``cut_face_tie``) and are not unknowns. A node on both faces (the apex of a sector
            # that reaches the axis) stays with the first.
            ma, sl, P, sg = cut_face_tie(p, m.cut[0], np.setdiff1d(m.cut[1], m.cut[0]), self._maps)
            if sg < 0 and len(np.intersect1d(m.cut[0], m.cut[1])) and not np.all(np.isin(np.intersect1d(m.cut[0], m.cut[1]), m.dir_nodes)):
                raise ValueError("a node on both cut faces of an antiperiodic sector has A = -A: it must be among the held nodes")
            free[sl] = False
            self.tie = (ma, sl, P, sg)
        if not self.images.mirrors_only and all(np.linalg.det(Mi) > 0.0 for Mi, _ in self._maps):
            # A sector without a mirror has no symmetry LINE: every boundary edge of the iron is then interface
            # or cut face. An edge that is neither would silently get the natural condition of an even mirror.
            edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
            uniq, count = np.unique(edges, axis=0, return_counts=True)
            bnd = {tuple(e) for e in uniq[count == 1]} - {tuple(e) for e in np.sort(m.iface, axis=1)}
            on_cut = [set(c.tolist()) for c in (m.cut if m.cut is not None else ())]
            loose = [e for e in bnd if not any(e[0] in c and e[1] in c for c in on_cut)]
            if loose:
                a_, b_ = p[loose[0][0]], p[loose[0][1]]
                raise ValueError(f"{len(loose)} boundary edges of the iron are neither interface nor cut face (one from ({a_[0]:.4g}, {a_[1]:.4g}) to "
                                 f"({b_[0]:.4g}, {b_[1]:.4g})): with a sector symmetry, iron that reaches the sector's edge needs IronMesh(cut=(nodes of "
                                 "one face, nodes of the other))")  # fmt: skip
        self.free = np.nonzero(free)[0]
        self.nf = len(self.free)
        self.fidx = -np.ones(Np, int)
        self.fidx[self.free] = np.arange(self.nf)
        # T (Np, nf): the nodal values from the unknowns. A selection without a cut; with one, the rows of the
        # second face hold s P (the columns of held nodes of the first face drop out: their value is zero).
        rows, cols, vals = [self.free], [np.arange(self.nf)], [np.ones(self.nf)]
        if self.tie is not None:
            ma, sl, P, sg = self.tie
            ii, jj = np.nonzero(P)
            ok = self.fidx[ma[jj]] >= 0
            rows.append(sl[ii[ok]])
            cols.append(self.fidx[ma[jj[ok]]])
            vals.append(sg * P[ii[ok], jj[ok]])
        self.T = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Np, self.nf))
        self.TT = self.T.T.tocsr()
        Nb = len(m.iface)
        self.Nb = Nb
        self.gnodes = np.unique(m.iface.ravel())
        self.NG = len(self.gnodes)
        self.gidx = -np.ones(Np, int)
        self.gidx[self.gnodes] = np.arange(self.NG)
        self._I = np.repeat(tri, 3, axis=1).ravel()
        self._J = np.tile(tri, (1, 3)).ravel()
        self._pattern = None
        # coupling FEM <- q: nu0 int_e N_i ds
        e1, e2 = m.iface[:, 0], m.iface[:, 1]
        self.Mq = sp.csr_matrix((np.concatenate([0.5 * m.L, 0.5 * m.L]) * NU0, (np.concatenate([e1, e2]), np.concatenate([np.arange(Nb)] * 2))), shape=(Np, Nb))
        # BEM matrices at the collocation points (edge midpoints), images included
        xm = 0.5 * (p[e1] + p[e2])
        self.xm = xm
        self.V = np.zeros((Nb, Nb))
        self.KA = np.zeros((Nb, self.NG))
        for Mi, sg in self._maps:
            f1, f2, nn = p[e1] @ Mi.T, p[e2] @ Mi.T, m.n @ Mi.T
            self.V += sg * self.metric.single(xm[:, 0, None], xm[:, 1, None], f1[None], f2[None])
            D1, D2 = self.metric.double(xm[:, 0, None], xm[:, 1, None], f1[None], f2[None], nn[None])
            np.add.at(self.KA.T, self.gidx[e1], (sg * D1).T)
            np.add.at(self.KA.T, self.gidx[e2], (sg * D2).T)
        avg = np.zeros((Nb, self.NG))
        avg[np.arange(Nb), self.gidx[e1]] += 0.5
        avg[np.arange(Nb), self.gidx[e2]] += 0.5
        self.BA = 0.5 * avg + self.KA  # coefficient of A_Gamma in the BEM rows
        # source operator: A_s at the collocation points per unit K of the sheet elements (mu0 included)
        self.S = MU0 * self.metric.source(xm[:, 0], xm[:, 1], model.E, model.images)
        # representation on the sheet elements (element integrals) and at their centres (field): what the sheets'
        # own equations need of the iron. Sheets that are only sources have no equations, and these matrices were
        # 92 % of this function's time on a solenoid in its yoke; they are then built only if something asks.
        self._sheet_ops = None
        if not getattr(model, "source_only", False):
            self._sheet_matrices()
        self._BAf = None
        self._lin_cache = None
        self.setup_s = time.time() - tw
        if self.verbose:
            print(f"Iron: {len(tri)} triangles, {self.nf} free nodes, {Nb} interface edges; setup {self.setup_s:.1f} s")

    def _sheet_matrices(self):
        if self._sheet_ops is None:
            self._sheet_ops = (self._rep_matrices_int(self.model.E), self._rep_matrices_grad(self.model.xc, self.model.yc))
        return self._sheet_ops

    Rq = property(lambda self: self._sheet_matrices()[0][0])
    RA = property(lambda self: self._sheet_matrices()[0][1])
    Gq = property(lambda self: self._sheet_matrices()[1][0])
    GA = property(lambda self: self._sheet_matrices()[1][1])

    def _rep_values(self, px, py):
        """A_r at points: (Rq, RA) with A_r = Rq q + RA A_Gamma."""
        m = self.mesh
        p, e1, e2 = m.p, m.iface[:, 0], m.iface[:, 1]
        Rq = np.zeros((len(px), self.Nb))
        RA = np.zeros((len(px), self.NG))
        for Mi, sg in self._maps:
            f1, f2, nn = p[e1] @ Mi.T, p[e2] @ Mi.T, m.n @ Mi.T
            Rq += sg * self.metric.single(px[:, None], py[:, None], f1[None], f2[None])
            D1, D2 = self.metric.double(px[:, None], py[:, None], f1[None], f2[None], nn[None])
            np.add.at(RA.T, self.gidx[e1], -(sg * D1).T)
            np.add.at(RA.T, self.gidx[e2], -(sg * D2).T)
        return Rq, RA

    def _rep_matrices_int(self, E):
        """Element integrals of A_r over the segments E (2-point Gauss)."""
        g = 0.5 / np.sqrt(3.0)
        h = np.hypot(E[:, 2] - E[:, 0], E[:, 3] - E[:, 1])
        Rq = RA = 0.0
        for s in (0.5 - g, 0.5 + g):
            a, b = self._rep_values(E[:, 0] + s * (E[:, 2] - E[:, 0]), E[:, 1] + s * (E[:, 3] - E[:, 1]))
            Rq = Rq + 0.5 * h[:, None] * a
            RA = RA + 0.5 * h[:, None] * b
        sc = self.metric.ar_scale
        return sc * Rq, sc * RA

    def _rep_matrices_grad(self, px, py):
        """The reaction field at points: (Gq_x, Gq_y), (GA_x, GA_y)."""
        m = self.mesh
        p, e1, e2 = m.p, m.iface[:, 0], m.iface[:, 1]
        px, py = np.asarray(px, float), np.asarray(py, float)
        Gqx = np.zeros((len(px), self.Nb))
        Gqy = np.zeros_like(Gqx)
        GAx = np.zeros((len(px), self.NG))
        GAy = np.zeros_like(GAx)
        for Mi, sg in self._maps:
            f1, f2, nn = p[e1] @ Mi.T, p[e2] @ Mi.T, m.n @ Mi.T
            bx, by = self.metric.single_field(px[:, None], py[:, None], f1[None], f2[None])
            Gqx += sg * bx
            Gqy += sg * by
            (B1x, B1y), (B2x, B2y) = self.metric.double_field(px[:, None], py[:, None], f1[None], f2[None], nn[None])
            # the representation carries -A_k D_k, so its field is -A_k B_k
            np.add.at(GAx.T, self.gidx[e1], -(sg * B1x).T)
            np.add.at(GAy.T, self.gidx[e1], -(sg * B1y).T)
            np.add.at(GAx.T, self.gidx[e2], -(sg * B2x).T)
            np.add.at(GAy.T, self.gidx[e2], -(sg * B2y).T)
        return (Gqx, Gqy), (GAx, GAy)

    # ----------------------------------------------------------------------------- FEM assembly
    def _nu(self, b2):
        """nu and d nu / d(b2) per triangle, each from the law of its region."""
        if len(self.laws) == 1 and not self.aniso:
            return self.bh.nu_of(b2)
        nu, dnu = np.zeros(len(b2)), np.zeros(len(b2))
        for r, law in self.laws.items():
            if not isinstance(law, AnisotropicBH):  # those triangles are filled in by ``_fem``
                nu[self.rsel[r]], dnu[self.rsel[r]] = law.nu_of(b2[self.rsel[r]])
        return nu, dnu

    def _B(self, gA):
        s = np.sqrt(self.rs2)
        return np.column_stack([gA[:, 1] * s, -gA[:, 0] * s])

    def _fem(self, A):
        """Residual contribution and Jacobian (sparse, all nodes), grad A, nu and |B|^2 per triangle. The
        magnets' load is not in it (``solve`` subtracts it, scaled)."""
        At = A[self.mesh.tri]
        gA = np.einsum("tk,tki->ti", At, self.grad)
        b2 = np.sum(gA * gA, axis=1) * self.rs2  # |B|^2; |grad psi|^2 / rbar^2 in axisymmetry
        nu, dnu = self._nu(b2)
        gg = np.einsum("tki,tli->tkl", self.grad, self.grad)
        aN = np.einsum("ti,tki->tk", gA, self.grad)
        aw = (self.area * self.fw)[:, None, None]
        Kloc = aw * (nu[:, None, None] * gg)
        Jloc = Kloc + aw * (2.0 * (dnu * self.rs2)[:, None, None] * aN[:, :, None] * aN[:, None, :])
        self._nu_across = nu
        if self.aniso:
            B = self._B(gA)
            nu, self._nu_across = nu.copy(), nu.copy()
            for law, el, e, bk in self.aniso:
                _, S, D = law.H_of_B(B[el], e)
                w = (self.area[el] * self.fw[el] / self.rs2[el])[:, None, None]
                Kloc[el] = w * np.einsum("tki,tij,tlj->tkl", bk, S, bk)
                Jloc[el] = w * np.einsum("tki,tij,tlj->tkl", bk, D, bk)
                t = np.column_stack([-e[:, 1], e[:, 0]])
                nu[el], self._nu_across[el] = np.einsum("ti,tij,tj->t", e, S, e), np.einsum("ti,tij,tj->t", t, S, t)
        Np = len(self.mesh.p)
        r = np.zeros(Np)
        np.add.at(r, self.mesh.tri, np.einsum("tkl,tl->tk", Kloc, At))
        if self._pattern is None:  # the sparsity of the tangent is the mesh's: found once, then only the values are summed
            uniq, inv = np.unique(self._I.astype(np.int64) * Np + self._J, return_inverse=True)
            self._pattern = (inv.ravel(), (uniq % Np).astype(np.int32), np.searchsorted(uniq // Np, np.arange(Np + 1)).astype(np.int32))
        inv, cols, ptr = self._pattern
        Jm = sp.csr_matrix((np.bincount(inv, weights=Jloc.ravel(), minlength=len(cols)), cols, ptr), shape=(Np, Np))
        return r, Jm, gA, nu, b2

    # ----------------------------------------------------------------------------- solve
    def magnet_factor(self, t):
        """The factor on the remanence at time t: 1 unless ``magnet_scale`` is set."""
        return 1.0 if self.magnet_scale is None or t is None else float(self.magnet_scale(t))

    def solve(self, K, warm=None, A_ext_coll=None, maxit=30, magnet=1.0):
        """Magnetostatic state of the iron for the sheet current densities K (per model element), plus an
        applied potential at the collocation points (``A_ext_coll``: A_z, or psi = r A_theta), plus the
        permanent magnets at ``magnet`` times their remanence. ``warm``: a state to start Newton from. Returns a state: A (TOTAL potential at the iron nodes), q, nu, b2, its,
        converged. Plain Newton, and if that has not converged after 12 iterations, again from the start with
        backtracking on the residual norm (the research code had only the first and failed deep in saturation;
        ``stats["damped"]`` counts the solves that needed the second). If that does not converge in ``maxit``
        iterations either, ``converged`` is False
        (counted in ``stats["unconverged"]``): the sheet solver then rejects its step and retries shorter, from
        a warm start; a direct caller must check the flag."""
        As = self.S @ K
        if A_ext_coll is not None:
            As = As + A_ext_coll
        Np = len(self.mesh.p)
        if warm is not None:
            A, q = warm["A"].copy(), warm["q"].copy()
        else:
            A, q = np.zeros(Np), np.zeros(self.Nb)
        fr, nf, Nb = self.free, self.nf, self.Nb
        fpm = magnet * self.fpm
        # the scale of the potential: the sources', or the magnets' (remanence times the size of the mesh)
        scale = max(np.max(np.abs(As), initial=0.0), abs(magnet) * float(np.max(np.abs(self.Brem), initial=0.0)) * float(np.ptp(self.mesh.p, axis=0).max()), 1e-30)
        tied = self.tie is not None
        floor = 1e-14 * scale * NU0 * np.sqrt(nf + Nb)  # absolute, of the sources: a converged residual has no relative target
        if self._BAf is None:
            if tied:
                self._BAf = sp.csr_matrix(NU0 * (self.BA @ self.T[self.gnodes].toarray()))
                self._Mqf = (self.TT @ self.Mq).tocsr()
            else:
                gfree = self.fidx[self.gnodes]
                ok = gfree >= 0
                r_, c_ = np.nonzero(self.BA[:, ok])
                self._BAf = sp.csr_matrix((NU0 * self.BA[:, ok][r_, c_], (r_, gfree[ok][c_])), shape=(Nb, nf))
                self._Mqf = self.Mq[fr]
            self._Vs = -NU0 * np.asarray(self.V)
            self._order = None
            self._lu = None
        reduce = (lambda v: self.TT @ v) if tied else (lambda v: v[fr])

        def resid(A_, q_):
            r, Jm, _, nu, b2 = self._fem(A_)
            return reduce(r - fpm + self.Mq @ q_), NU0 * (self.BA @ A_[self.gnodes] - self.V @ q_ - As), Jm, (nu, self._nu_across), b2

        # Plain Newton first, as the research code: it converges in a few iterations except deep in saturation,
        # where the kinks of a B-H curve make full steps overshoot for good. If it has not converged after
        # ``plain`` iterations, start again with backtracking on the residual norm.
        A0, q0 = A.copy(), q.copy()
        plain, nit, converged = 12, 0, False
        for damp in (False, True):
            A, q = A0.copy(), q0.copy()
            r1, r2, Jm, nus, b2 = resid(A, q)
            f0 = np.sqrt(r1 @ r1 + r2 @ r2)
            for it in range(maxit if damp else min(plain, maxit)):
                nit += 1
                d, lu = self.direction(Jm, -np.concatenate([r1, r2]), floor)

                def trial(lam):
                    if tied:
                        At = A + self.T @ (lam * d[:nf])  # noqa: B023
                    else:
                        At = A.copy()  # noqa: B023
                        At[fr] += lam * d[:nf]  # noqa: B023
                    qt = q + lam * d[nf : nf + Nb]  # noqa: B023
                    r1, r2, Jm, nus, b2 = resid(At, qt)
                    return At, qt, r1, r2, Jm, nus, b2, np.sqrt(r1 @ r1 + r2 @ r2)

                # plain Newton takes the full step; the damped one asks for a sufficient decrease, ten lengths at most
                lam, (A, q, r1, r2, Jm, nus, b2, f0), _ = backtrack(trial, lambda lam, v: not damp or v[7] <= (1.0 - 1e-4 * lam) * f0, 1.0, 10)  # noqa: B023
                if self.is_linear or (lam * np.max(np.abs(d[:nf]), initial=0.0) < self.tol * scale and it > 0):
                    converged = True  # linear iron: one step is exact
                    break
            if converged:
                break
            self.stats["damped"] += not damp
        it = nit - 1
        self.stats["solves"] += 1
        self.stats["newton"] += it + 1
        self.stats["unconverged"] += not converged
        return dict(A=A, q=q, c=0.0, As=As, nu=nus[0], nu_across=nus[1], b2=b2, lu=lu, its=it + 1, converged=converged, magnet=float(magnet))

    def direction(self, Jm, rhs, floor=0.0):
        """The Newton step d of ``solve``, J d = rhs for the FEM tangent ``Jm``, and the factorisation it was made with.

        The Jacobian is not factorised at every step: GMRES on the true Jacobian, preconditioned by the last
        factorisation (``linalg.fgmres``, from the right, to 1e-8 of the right-hand side or ``floor``), which is
        replaced, at this tangent, when a step took more than ``stale`` iterations or did not converge. The step is
        then the direct solve. So the steps are Newton's, to 1e-8, whatever the age of the factorisation: this is
        the rule of ``em2d.strands.IronCoupling``, where it was measured first. Linear iron is factorised once. ``stale = 0``: a factorisation at every step, as until 0.122.32.
        ``stats["factorisations"]`` and ``stats["gmres"]`` count."""
        if self.is_linear and self._lu is not None:  # the Jacobian of linear iron is the one that was factorised
            return self._lu.solve(rhs), self._lu
        J11 = self._J11(Jm)
        nf = self.nf
        if self._lu is not None and self.stale > 0:

            def op(v):
                return np.concatenate([J11 @ v[:nf] + self._Mqf @ v[nf:], self._BAf @ v[:nf] + self._Vs @ v[nf:]])

            d, its, ok, _ = fgmres(op, self._lu.solve, rhs, eta=self.eta, m=self.stale + 1, atol=floor)
            self.stats["gmres"] += its
            if ok and its <= self.stale:
                return d, self._lu
        self._lu = self._factor(J11)
        return self._lu.solve(rhs), self._lu

    def _J11(self, Jm):
        return (self.TT @ Jm @ self.T) if self.tie is not None else Jm[self.free][:, self.free]

    def _factor(self, J11):
        if self._order is None:  # the unknowns the boundary elements touch go last
            G = np.zeros(self.nf, bool)
            G[np.unique(self._BAf.nonzero()[1])] = True
            G[np.unique(sp.csr_matrix(self._Mqf).nonzero()[0])] = True
            self._order = _BorderedLU.ordering(J11, G)
        self.stats["factorisations"] += 1
        return _BorderedLU(J11, self._Mqf, self._BAf, self._Vs, self._order)

    def factorise(self, Jm):
        """The factorisation of the Jacobian of ``solve`` for the FEM tangent ``Jm`` (of ``_fem``, all nodes): an object
        with ``solve``. For callers that iterate on a state of ``solve`` themselves (``em2d.strands.IronCoupling``)."""
        return self._factor(self._J11(Jm))

    # ----------------------------------------------------------------------------- outputs
    def Ar_sheets(self, st):
        """Element integrals of the reaction potential over the model's sheet elements (weighted as Aext)."""
        if st is None:
            return np.zeros(self.model.Ne)
        return self.Rq @ st["q"] + self.RA @ st["A"][self.gnodes]

    def B_sheets(self, st):
        """Reaction field (Bx, By), or (Bz, Br), at the centres of the model's sheet elements."""
        (Gqx, Gqy), (GAx, GAy) = self.Gq, self.GA
        Ag = st["A"][self.gnodes]
        return Gqx @ st["q"] + GAx @ Ag, Gqy @ st["q"] + GAy @ Ag

    def B_points(self, st, px, py):
        """Reaction field at points in the air. The operators of the last point set are kept."""
        px, py = np.atleast_1d(np.asarray(px, float)), np.atleast_1d(np.asarray(py, float))
        key = (px.tobytes(), py.tobytes())
        if getattr(self, "_pts_key", None) != key:
            self._pts_ops = self._rep_matrices_grad(px, py)
            self._pts_key = key
        (Gqx, Gqy), (GAx, GAy) = self._pts_ops
        Ag = st["A"][self.gnodes]
        return Gqx @ st["q"] + GAx @ Ag, Gqy @ st["q"] + GAy @ Ag

    def A_points(self, st, px, py):
        """Reaction potential (A_z, or psi) at points in the air."""
        Rq, RA = self._rep_values(np.atleast_1d(np.asarray(px, float)), np.atleast_1d(np.asarray(py, float)))
        return Rq @ st["q"] + RA @ st["A"][self.gnodes]

    def B_iron(self, st):
        """Total field per iron triangle, (Bx, By) or (Bz, Br), from the P1 potential. In axisymmetry this is
        first order and unreliable on triangles touching the axis (see the module text)."""
        B = self._B(np.einsum("tk,tki->ti", st["A"][self.mesh.tri], self.grad))
        return B[:, 0], B[:, 1]

    def linearization(self, st, rel_change=0.02):
        """dA_r/dK = U W with W = S (sources at the collocation points) and U = R Z, Z = d[A_Gamma, q]/dA_s.
        Recomputed when nu in the iron has changed by more than ``rel_change`` since the last evaluation."""
        c = self._lin_cache
        nus = np.concatenate([st["nu"], st["nu_across"]]) if self.aniso else st["nu"]
        if c is not None and np.max(np.abs(nus - c[0]) / c[0]) < rel_change:
            return c[1], c[2]
        rhs = np.zeros((self.nf + self.Nb, self.Nb))
        rhs[self.nf : self.nf + self.Nb] = NU0 * np.eye(self.Nb)
        # at the state itself: the factorisation a state carries is the one its last step was preconditioned with
        lu = self._lu = self.factorise(self._fem(st["A"])[1])
        Z = lu.solve(rhs)
        if self.tie is not None:
            dAg = self.T[self.gnodes] @ Z[: self.nf]
        else:
            dAg = np.zeros((self.NG, self.Nb))
            gfree = self.fidx[self.gnodes]
            ok = gfree >= 0
            dAg[ok] = Z[gfree[ok]]
        U = self.Rq @ Z[self.nf : self.nf + self.Nb] + self.RA @ dAg
        self._lin_cache = (nus.copy(), U, self.S)
        self.stats["linearizations"] += 1
        return U, self.S

    def H_iron(self, st):
        """H per triangle (A/m), (Hx, Hy) or (Hz, Hr): nu B in iron, nu (B - Br) in a magnet, the law's own H in
        anisotropic iron."""
        bx, by = self.B_iron(st)
        f = st.get("magnet", 1.0)
        hx, hy = st["nu"] * (bx - f * self.Brem[:, 0]), st["nu"] * (by - f * self.Brem[:, 1])
        for law, el, e, _ in self.aniso:
            H = law.H_of_B(np.column_stack([bx[el], by[el]]), e)[0]
            hx[el], hy[el] = H[:, 0], H[:, 1]
        return hx, hy

    def magnet_working_point(self, st):
        """Where each magnet region works: per region the components of B (T) and mu0 H (T) along the local
        remanence direction, as (minimum, volume mean, maximum) over its triangles. mu0 H is negative in a
        magnet that carries flux against its own demagnetising field; compare its minimum with the knee field
        of the grade at its temperature. The extremes are taken over triangles: at a corner between two pieces
        of different magnetisation the field is singular and the minimum deepens as the mesh is refined, so
        read it together with the mean. In axisymmetry the triangles next to the axis are unreliable."""
        bx, by = self.B_iron(st)
        hx, hy = self.H_iron(st)
        out = {}
        for r in self.magnet_regions:
            el = self.rsel[r]
            br = self.Brem[el]
            e = br / np.maximum(np.linalg.norm(br, axis=1), 1e-300)[:, None]
            w = self.tvol[el] / self.tvol[el].sum()
            bp = bx[el] * e[:, 0] + by[el] * e[:, 1]
            hp = MU0 * (hx[el] * e[:, 0] + hy[el] * e[:, 1])
            out[r] = dict(B_parallel_T=(float(bp.min()), float(w @ bp), float(bp.max())), mu0_H_parallel_T=(float(hp.min()), float(w @ hp), float(hp.max())))
        return out

    def iron_energy_correction(self, st):
        """What 1/2 int A J misses of the magnetic energy: int_iron (w(B) - B.H / 2), zero for linear iron and
        negative for a saturating curve; and for the magnets -1/2 int H . Br (H . B = 2 w + H . Br there,
        with w = nu |B - Br|^2 / 2): the energy of a magnet's own field is this term alone."""
        b2 = st["b2"]
        nu = st["nu"]
        W = 0.0
        for r, law in self.laws.items():
            el = self.rsel[r]
            if not isinstance(law, AnisotropicBH):
                W += float(np.sum(self.tvol[el] * (law.w_of(b2[el]) - 0.5 * nu[el] * b2[el])))
        if self.aniso:
            bx, by = self.B_iron(st)
            for law, el, e, _ in self.aniso:
                B = np.column_stack([bx[el], by[el]])
                W += float(np.sum(self.tvol[el] * (law.w_of(B, e) - 0.5 * np.einsum("ti,ti->t", law.H_of_B(B, e)[0], B))))
        if self.magnet_regions:
            f = st.get("magnet", 1.0)
            hx, hy = self.H_iron(st)
            W += -0.5 * f * float(np.sum(self.tvol * (hx * self.Brem[:, 0] + hy * self.Brem[:, 1])))
        return W


# ------------------------------------------------------------------------------------------------- meshes
def _polar_mesh(pts, n_ring, n_th, closed, fan):
    """triangles of a polar grid: ``fan`` = a centre node 0 joined to the first ring; rings of n_th (+1 if
    not closed) nodes numbered after it."""
    per = n_th if closed else n_th + 1
    off = 1 if fan else 0
    nid = lambda i, j: off + i * per + (j % per if closed else j)
    tri = [[0, nid(0, j), nid(0, j + 1)] for j in range(n_th)] if fan else []
    for i in range(n_ring - 1):
        for j in range(n_th):
            tri.append([nid(i, j), nid(i + 1, j), nid(i, j + 1)])
            tri.append([nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
    return np.array(tri), nid


def disc_mesh(R, nr=12, nt=48, x0=0.0, y0=0.0, R_in=0.0):
    """Cartesian iron disc of radius R about (x0, y0), or a ring R_in < r < R: a structured polar mesh (no mesh
    generator needed), nr rings of nt elements around. No held nodes: the interface is every boundary circle."""
    th = 2.0 * np.pi * np.arange(nt) / nt
    solid = R_in <= 0.0
    rho = np.linspace(0.0, R, nr + 1)[1:] if solid else np.linspace(R_in, R, nr + 1)
    pts = [(x0, y0)] if solid else []
    for rr in rho:
        pts += [(x0 + rr * np.cos(t), y0 + rr * np.sin(t)) for t in th]
    tri, nid = _polar_mesh(pts, len(rho), nt, closed=True, fan=solid)
    last = len(rho) - 1
    iface = [[nid(last, j), nid(last, j + 1)] for j in range(nt)]
    if not solid:
        iface += [[nid(0, j), nid(0, j + 1)] for j in range(nt)]
    return IronMesh(np.array(pts), tri, np.array(iface), [])


def sector_mesh(R_in, R, angle, nr=8, nt=12, theta0=0.0, grade=(1.0, 1.0), cut=True, hold=""):
    """Cartesian iron ring R_in < r < R between the angles theta0 and theta0 + angle: a structured polar mesh of
    nr x nt cells. The interface is the two arcs. cut=True: the two straight faces are the cut faces of a sector
    (``IronMesh.cut``: the face at theta0 first), to be tied by a rotation of the model's images. hold: "a", "b"
    or "ab": the nodes of the face at theta0 (a) and / or at theta0 + angle (b) are held at A = 0 instead (a
    mirror line on which the potential is odd; a face that is neither held nor cut is a mirror line on which it
    is even). grade: the radial spacing goes as (i / nr)^g with g from grade[0] on face a to grade[1] on face b:
    with two different values the two faces do not have the same nodes."""
    pts = []
    for j in range(nt + 1):
        f = j / nt
        u = (np.arange(nr + 1) / nr) ** ((1.0 - f) * grade[0] + f * grade[1])
        rr = R_in + (R - R_in) * u
        th = theta0 + f * angle
        pts.append(np.column_stack([rr * np.cos(th), rr * np.sin(th)]))
    nid = lambda i, j: j * (nr + 1) + i
    tri = []
    for j in range(nt):
        for i in range(nr):
            tri.append([nid(i, j), nid(i + 1, j), nid(i, j + 1)])
            tri.append([nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
    iface = [[nid(0, j), nid(0, j + 1)] for j in range(nt)] + [[nid(nr, j), nid(nr, j + 1)] for j in range(nt)]
    fa, fb = [nid(i, 0) for i in range(nr + 1)], [nid(i, nt) for i in range(nr + 1)]
    held = (fa if "a" in hold else []) + (fb if "b" in hold else [])
    return IronMesh(np.vstack(pts), np.array(tri), np.array(iface), held, cut=(fa, fb) if cut and not hold else None)


def axi_torus_mesh(r0, r1, z0, z1, nr=8, nz=16):
    """Axisymmetric yoke of rectangular cross-section, r0 <= r <= r1, z0 <= z <= z1 (a barrel), coordinates
    (z, r). Its boundary is closed and entirely at r > 0. No held nodes: psi decays at infinity on its own."""
    r = np.linspace(r0, r1, nr + 1)
    z = np.linspace(z0, z1, nz + 1)
    Z, R = np.meshgrid(z, r, indexing="ij")
    p = np.column_stack([Z.ravel(), R.ravel()])
    idx = lambda i, j: i * (nr + 1) + j
    tri = []
    for i in range(nz):
        for j in range(nr):
            tri.append([idx(i, j), idx(i + 1, j), idx(i, j + 1)])
            tri.append([idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)])
    ed = []
    for i in range(nz):
        ed += [[idx(i, 0), idx(i + 1, 0)], [idx(i, nr), idx(i + 1, nr)]]
    for j in range(nr):
        ed += [[idx(0, j), idx(0, j + 1)], [idx(nz, j), idx(nz, j + 1)]]
    return IronMesh(p, np.array(tri), np.array(ed), [])


def axi_ball_mesh(R, nr=12, nt=24, half=False):
    """Solid iron ball of radius R on the axis: the meridional half-disc, (z, r) = (rho sin th, rho cos th),
    fanned at the centre. The ball TOUCHES THE AXIS:
      * psi = r A_theta vanishes on the axis, so the axis nodes are held. The axis segment is not an iron-air
        interface (in 3D it is a diameter inside the ball) and carries no BEM edges; the representation stays
        complete over the arc alone because G and psi both vanish for a source on the axis.
      * per-element B on the triangles touching the axis is noise (see the module text).
    half=True meshes z >= 0 only, for ``Images.half_even_x()``: z = 0 is then a symmetry plane, which is the
    natural (do-nothing) condition for psi and not a held boundary."""
    th = np.linspace(0.0 if half else -0.5 * np.pi, 0.5 * np.pi, nt + 1)
    rho = np.linspace(0.0, R, nr + 1)[1:]
    pts = [(0.0, 0.0)]
    for rr in rho:
        pts += [(rr * np.sin(t), rr * np.cos(t)) for t in th]
    p = np.array(pts)
    tri, nid = _polar_mesh(pts, nr, nt, closed=False, fan=True)
    iface = [[nid(nr - 1, j), nid(nr - 1, j + 1)] for j in range(nt)]
    ax = np.nonzero(np.abs(p[:, 1]) < 1e-13)[0]
    if half:
        ax = ax[p[ax, 0] > 1e-13]  # the centre and the z = 0 face lie on the symmetry plane
    return IronMesh(p, tri, np.array(iface), ax)
