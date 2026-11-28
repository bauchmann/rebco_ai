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
import scipy.sparse.linalg as spla

from ..kernels import log2d, ring
from ..materials.bh import MU0, NU0, BHCurve, PermanentMagnet

__all__ = ["BHCurve", "Iron", "IronAxisymmetric", "IronCartesian", "IronMesh", "PermanentMagnet", "axi_ball_mesh", "axi_torus_mesh", "disc_mesh"]


def _f4(f1, f2):
    return np.stack([f1[..., 0], f1[..., 1], f2[..., 0], f2[..., 1]], axis=-1)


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
        if not getattr(images, "mirrors_only", True):
            raise NotImplementedError("iron with a sector symmetry: the iron's cut faces would have to be tied with the sector's sign, "
                                      "which is not built (docs/dev/SECTOR_SYMMETRY.md)")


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

    def __init__(self, p, tri, iface, dir_nodes=(), region=None):
        self.p = np.asarray(p, float)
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
        np.savez(fname, p=self.p, tri=self.tri, iface=self.iface, dir_nodes=self.dir_nodes, region=self.region)

    @classmethod
    def load(cls, fname):
        d = np.load(fname)
        return cls(d["p"], d["tri"], d["iface"], d["dir_nodes"], region=d["region"] if "region" in d.files else None)


class Iron:
    """FEM-BEM iron coupled to a ``Model2D``: ``Model2D(..., iron=Iron(mesh, bh, metric=...))``.
    mesh: ``IronMesh``; bh: a ``materials.bh.BHCurve``, or {region: law} for a mesh with regions, where a law is
    a ``BHCurve`` or a ``PermanentMagnet``; images: mirror images of the iron (default: the model's);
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
        self._lin_cache = None
        self._BAf = None
        self.stats = dict(solves=0, newton=0, damped=0, linearizations=0, unconverged=0)

    # ----------------------------------------------------------------------------- setup
    def attach(self, model):
        tw = time.time()
        self.model = model
        if self.images is None:
            self.images = model.images
        if self.metric.axisym != model.metric.axisym:
            raise ValueError(f"iron metric '{self.metric.name}' does not match the model's '{model.metric.name}'")
        self.metric.check_images(self.images)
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
        self.fpm = np.zeros(Np)
        if self.magnet_regions:
            nu0, _ = self._nu(np.zeros(len(tri)))
            fl = (self.area * nu0)[:, None] * (self.Brem[:, 0, None] * self.grad[:, :, 1] - self.Brem[:, 1, None] * self.grad[:, :, 0])
            np.add.at(self.fpm, tri, fl)
        # unknowns: free nodes (not held), then q per interface edge
        free = np.ones(Np, bool)
        free[m.dir_nodes] = False
        self.free = np.nonzero(free)[0]
        self.nf = len(self.free)
        self.fidx = -np.ones(Np, int)
        self.fidx[self.free] = np.arange(self.nf)
        Nb = len(m.iface)
        self.Nb = Nb
        self.gnodes = np.unique(m.iface.ravel())
        self.NG = len(self.gnodes)
        self.gidx = -np.ones(Np, int)
        self.gidx[self.gnodes] = np.arange(self.NG)
        self._I = np.repeat(tri, 3, axis=1).ravel()
        self._J = np.tile(tri, (1, 3)).ravel()
        # coupling FEM <- q: nu0 int_e N_i ds
        e1, e2 = m.iface[:, 0], m.iface[:, 1]
        self.Mq = sp.csr_matrix((np.concatenate([0.5 * m.L, 0.5 * m.L]) * NU0, (np.concatenate([e1, e2]), np.concatenate([np.arange(Nb)] * 2))), shape=(Np, Nb))
        # BEM matrices at the collocation points (edge midpoints), images included
        xm = 0.5 * (p[e1] + p[e2])
        self.xm = xm
        self.V = np.zeros((Nb, Nb))
        self.KA = np.zeros((Nb, self.NG))
        for sx, sy, sg in self.images:
            f1, f2, nn = p[e1] * [sx, sy], p[e2] * [sx, sy], m.n * [sx, sy]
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
        # representation on the sheet elements (element integrals) and at their centres (field)
        self.Rq, self.RA = self._rep_matrices_int(model.E)
        self.Gq, self.GA = self._rep_matrices_grad(model.xc, model.yc)
        self._BAf = None
        self._lin_cache = None
        self.setup_s = time.time() - tw
        if self.verbose:
            print(f"Iron: {len(tri)} triangles, {self.nf} free nodes, {Nb} interface edges; setup {self.setup_s:.1f} s")

    def _rep_values(self, px, py):
        """A_r at points: (Rq, RA) with A_r = Rq q + RA A_Gamma."""
        m = self.mesh
        p, e1, e2 = m.p, m.iface[:, 0], m.iface[:, 1]
        Rq = np.zeros((len(px), self.Nb))
        RA = np.zeros((len(px), self.NG))
        for sx, sy, sg in self.images:
            f1, f2, nn = p[e1] * [sx, sy], p[e2] * [sx, sy], m.n * [sx, sy]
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
        for sx, sy, sg in self.images:
            f1, f2, nn = p[e1] * [sx, sy], p[e2] * [sx, sy], m.n * [sx, sy]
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
        if len(self.laws) == 1:
            return self.bh.nu_of(b2)
        nu, dnu = np.empty(len(b2)), np.empty(len(b2))
        for r, law in self.laws.items():
            nu[self.rsel[r]], dnu[self.rsel[r]] = law.nu_of(b2[self.rsel[r]])
        return nu, dnu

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
        Np = len(self.mesh.p)
        r = np.zeros(Np)
        np.add.at(r, self.mesh.tri, np.einsum("tkl,tl->tk", Kloc, At))
        Jm = sp.csr_matrix((Jloc.ravel(), (self._I, self._J)), shape=(Np, Np))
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
        if self._BAf is None:
            gfree = self.fidx[self.gnodes]
            ok = gfree >= 0
            r_, c_ = np.nonzero(self.BA[:, ok])
            self._BAf = sp.csr_matrix((NU0 * self.BA[:, ok][r_, c_], (r_, gfree[ok][c_])), shape=(Nb, nf))
            self._Vs = sp.csr_matrix(-NU0 * self.V)
        def resid(A_, q_):
            r, Jm, _, nu, b2 = self._fem(A_)
            return (r - fpm + self.Mq @ q_)[fr], NU0 * (self.BA @ A_[self.gnodes] - self.V @ q_ - As), Jm, nu, b2

        # Plain Newton first, as the research code: it converges in a few iterations except deep in saturation,
        # where the kinks of a B-H curve make full steps overshoot for good. If it has not converged after
        # ``plain`` iterations, start again with backtracking on the residual norm.
        A0, q0 = A.copy(), q.copy()
        plain, nit, converged = 12, 0, False
        for damp in (False, True):
            A, q = A0.copy(), q0.copy()
            r1, r2, Jm, nu, b2 = resid(A, q)
            f0 = np.sqrt(r1 @ r1 + r2 @ r2)
            for it in range(maxit if damp else min(plain, maxit)):
                nit += 1
                Jt = sp.bmat([[Jm[fr][:, fr], self.Mq[fr]], [self._BAf, self._Vs]], format="csc")
                lu = spla.splu(Jt)
                d = -lu.solve(np.concatenate([r1, r2]))
                lam = 1.0
                for ls in range(10):
                    At = A.copy()
                    At[fr] += lam * d[:nf]
                    qt = q + lam * d[nf : nf + Nb]
                    r1, r2, Jm, nu, b2 = resid(At, qt)
                    ft = np.sqrt(r1 @ r1 + r2 @ r2)
                    if not damp or ft <= (1.0 - 1e-4 * lam) * f0 or ls == 9:
                        break
                    lam *= 0.5
                A, q, f0 = At, qt, ft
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
        return dict(A=A, q=q, c=0.0, As=As, nu=nu, b2=b2, lu=lu, its=it + 1, converged=converged, magnet=float(magnet))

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
        gA = np.einsum("tk,tki->ti", st["A"][self.mesh.tri], self.grad)
        s = np.sqrt(self.rs2)
        return gA[:, 1] * s, -gA[:, 0] * s

    def linearization(self, st, rel_change=0.02):
        """dA_r/dK = U W with W = S (sources at the collocation points) and U = R Z, Z = d[A_Gamma, q]/dA_s.
        Recomputed when nu in the iron has changed by more than ``rel_change`` since the last evaluation."""
        c = self._lin_cache
        if c is not None and np.max(np.abs(st["nu"] - c[0]) / c[0]) < rel_change:
            return c[1], c[2]
        rhs = np.zeros((self.nf + self.Nb, self.Nb))
        rhs[self.nf : self.nf + self.Nb] = NU0 * np.eye(self.Nb)
        Z = st["lu"].solve(rhs)
        dAg = np.zeros((self.NG, self.Nb))
        gfree = self.fidx[self.gnodes]
        ok = gfree >= 0
        dAg[ok] = Z[gfree[ok]]
        U = self.Rq @ Z[self.nf : self.nf + self.Nb] + self.RA @ dAg
        self._lin_cache = (st["nu"].copy(), U, self.S)
        self.stats["linearizations"] += 1
        return U, self.S

    def H_iron(self, st):
        """H per triangle (A/m), (Hx, Hy) or (Hz, Hr): nu B in iron, nu (B - Br) in a magnet."""
        bx, by = self.B_iron(st)
        f = st.get("magnet", 1.0)
        return st["nu"] * (bx - f * self.Brem[:, 0]), st["nu"] * (by - f * self.Brem[:, 1])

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
            W += float(np.sum(self.tvol[el] * (law.w_of(b2[el]) - 0.5 * nu[el] * b2[el])))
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
