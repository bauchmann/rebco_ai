"""Volume conductors for eddy currents in 3D: tetrahedra, the current as the curl of an edge-element vector
potential, no air mesh.

Formulation (after Passarotto, Pitassi and Specogna, Comput. Methods Appl. Mech. Engrg. 392 (2022), and the
RAT-EC paper, arXiv:2610.21315):

    J = curl T,   T = sum_e T_e w_e      (first-order Whitney edge elements)
    Galerkin with curl w_i:    R x + L dx/dt = -b(t)
        R_ij = int rho curl w_i . curl w_j dV
        L_ij = mu0 / (4 pi) int int curl w_i(r) . curl w_j(r') / |r - r'| dV dV'
        b_i  = int curl w_i . dA_s/dt dV          (A_s: the vector potential of the sources)

The electric scalar potential drops out, because curl w is solenoidal with no flux through the boundary.

* curl w_e is constant per tetrahedron, so the current is constant per element: J = W x with one sparse map per
  component. L = mu0 / (4 pi) sum_c W_c^T P W_c with P_ts = int_t int_s 1 / |r - r'|: the structure of the sheet
  model's operator (``em3d.model``), with tetrahedra in place of triangles.
* Gauge: T = 0 on all boundary edges (no current leaves the conductor), and on a spanning tree of the interior
  edges rooted at the boundary. The unknowns are the remaining (cotree) interior edges.
* Holes (a conductor that the current can circulate around): one more unknown per hole, whose basis current is a
  closed chain of unit face fluxes winding once around the hole's axis. Where the cotree unknowns and the given
  holes do not span every admissible current, the missing ones are found algebraically (``auto_topology``).
* Mirror planes of the model (``sym_planes``) are not walls: the current crosses them.

SI units. Ported from ``striation/volT.py`` of the research code (same arithmetic, same numbering).
"""

from collections import deque

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from ..kernels import tet3d
from ..linalg.factor import DenseFactor, factorize, splu, splu_symmetric
from ..linalg.harmonic import harmonic_solve
from ..linalg.precond import KeptPreconditioner
from ..linalg.runloop import RunLoop, Stops
from ..linalg.stepctl import LTEController, bdf2_weights, bdf3_weights
from .compressed import far_operator, near_times, shifted_near

MU0 = 4e-7 * np.pi
_LOC_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
_LOC_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])  # face k opposite to vertex k

__all__ = ["TetMesh", "VolumeInductance", "VolumeModel", "box_tets", "delaunay_ball", "inductance_dense", "laplace_dense", "near_pairs", "near_sparse", "pair_values"]


class TetMesh:
    def __init__(self, p, t, rho, holes=(), sym_planes=(), auto_topology=True, verbose=False, seed=1):
        """p (Nn,3) [m], t (Nt,4) node indices, rho: scalar or (Nt,) [Ohm m];
        holes: list of (point, direction) axes, one per hole the current can circulate around (dual-chain basis);
        sym_planes: list of (axis, value[, s]) mirror planes of the model, s the image sign of surfT_img.mirror_images
            (default +1). The image weight of the normal current component is s, so with s = +1 the current
            crosses the plane (the image continues it): its faces are not walls, their edges keep a free T (natural
            condition). With s = -1 the normal current is odd and vanishes on the plane, which is then a wall.
        auto_topology: complete the current space algebraically when the cotree DOFs (plus the given holes) do not
            span every admissible current (holes, and regions joined only through the symmetry planes). The number
            missing is (independent div-free face-flux fields) - (cotree DOFs); the missing fields are found as the
            parts of random admissible currents that the cotree DOFs cannot represent (least-squares residuals)."""
        p = np.asarray(p, float); t = np.asarray(t, np.int64).copy()
        # positive orientation
        d = p[t[:, 1:]] - p[t[:, [0]]]
        neg = np.einsum("ij,ij->i", d[:, 0], np.cross(d[:, 1], d[:, 2])) < 0
        t[neg] = t[neg][:, [0, 2, 1, 3]]
        self.p, self.t = p, t
        Nt = len(t); self.Nt = Nt
        self.rho = np.broadcast_to(np.asarray(rho, float), (Nt,)).copy()
        D = p[t[:, 1:]] - p[t[:, [0]]]                     # (Nt,3,3) rows x1-x0, x2-x0, x3-x0
        self.vol = np.abs(np.linalg.det(D)) / 6
        self.cent = p[t].mean(1)
        self.diam = np.max(np.linalg.norm(p[t][:, :, None, :] - p[t][:, None, :, :], axis=3), axis=(1, 2))
        G = np.empty((Nt, 4, 3))                           # grad lambda_k
        Dinv = np.linalg.inv(D)                            # lambda_{1..3} = Dinv^T ... -> grad = columns
        G[:, 1:, :] = np.transpose(Dinv, (0, 2, 1))
        G[:, 0, :] = -G[:, 1:, :].sum(1)
        self.G = G
        # edges
        le = t[:, _LOC_EDGES]                              # (Nt,6,2)
        sgn = np.where(le[:, :, 0] < le[:, :, 1], 1.0, -1.0)
        key = np.sort(le, axis=2).reshape(-1, 2)
        self.edges, einv = np.unique(key, axis=0, return_inverse=True)
        self.t2e = einv.reshape(Nt, 6); self.t2e_sgn = sgn
        Ne = len(self.edges); self.Ne = Ne
        # curl of Whitney w_ab (a<b local, oriented low->high global): 2 grad la x grad lb
        cw = 2 * np.cross(G[:, _LOC_EDGES[:, 0]], G[:, _LOC_EDGES[:, 1]]) * sgn[:, :, None]   # (Nt,6,3)
        rows = np.repeat(np.arange(Nt), 6)
        self.C = [sp.csr_matrix((cw[:, :, c].ravel(), (rows, self.t2e.ravel())), shape=(Nt, Ne)) for c in range(3)]
        # faces
        lf = np.sort(t[:, _LOC_FACES], axis=2).reshape(-1, 3)
        self.faces, finv, fcnt = np.unique(lf, axis=0, return_inverse=True, return_counts=True)
        self.t2f = finv.reshape(Nt, 4)
        bface = fcnt == 1
        self.bfaces = self.faces[bface]
        # outward unit normals * area of local faces
        fn = np.empty((Nt, 4, 3))
        for k in range(4):
            fn[:, k] = -G[:, k] * (3 * self.vol)[:, None]   # area * outward normal of face opposite vertex k
        self.fnA = fn
        # boundary edges / nodes
        be = np.sort(np.concatenate([self.bfaces[:, [0, 1]], self.bfaces[:, [0, 2]], self.bfaces[:, [1, 2]]]), axis=1)
        be = np.unique(be, axis=0)
        # vectorised lookup of boundary edge ids
        ekey = self.edges[:, 0] * (len(p) + 1) + self.edges[:, 1]
        bkey = be[:, 0] * (len(p) + 1) + be[:, 1]
        # symmetry faces: all three nodes on one mirror plane
        self.sym_planes = list(sym_planes)
        L0 = float(np.max(np.ptp(p, axis=0)))
        bsym = np.zeros(len(self.bfaces), bool)
        for sp_ in self.sym_planes:
            ax, val = sp_[0], sp_[1]
            if len(sp_) > 2 and sp_[2] < 0:
                continue                 # odd normal current: the plane is a wall (no current crosses it)
            bsym |= np.all(np.abs(p[self.bfaces][:, :, ax] - val) < 1e-9 * L0, axis=1)
        self.bface_sym = bsym
        wf = self.bfaces[~bsym]
        be = np.sort(np.concatenate([wf[:, [0, 1]], wf[:, [0, 2]], wf[:, [1, 2]]]), axis=1)
        be = np.unique(be, axis=0)
        bkey = be[:, 0] * (len(p) + 1) + be[:, 1]
        self.bedge = np.zeros(Ne, bool)
        if len(bkey):
            self.bedge[np.searchsorted(ekey, bkey)] = True
        self.bnode = np.zeros(len(p), bool); self.bnode[np.unique(wf)] = True
        self._gauge()
        self.holes = list(holes)
        self.Jh = [self._hole_current(c, a) for (c, a) in self.holes]
        # face counts for the topology check
        self.n_face_int = int(np.sum(fcnt == 2)); self.n_face_sym = int(bsym.sum())
        self._build_W()
        ncyc = self.n_face_int + self.n_face_sym - Nt if self.n_face_sym else self.n_face_int - Nt + 1
        self.n_missing = int(ncyc - self.ndof)
        self.sv_topo = None
        if self.n_missing > 0 and auto_topology:
            self.Jh += self._complete_topology(self.n_missing, seed)
            self._build_W()
        elif self.n_missing < 0:
            raise RuntimeError(f"more DOFs than admissible currents ({-self.n_missing}): a hole basis is redundant")
        if verbose:
            print(f"  TetMesh: {len(p)} nodes, {Nt} tets, {Ne} edges ({self.bedge.sum()} on walls), "
                  f"{self.n_face_sym} symmetry faces, {self.ndof} DOF ({len(self.Jh)} topological unknowns"
                  + (f", {self.n_missing} found algebraically, sv {np.round(self.sv_topo, 4).tolist()}" if self.sv_topo is not None else "")
                  + ")", flush=True)

    def boundary_faces_outward(self):
        """The boundary triangles (nb, 3) with their nodes ordered so that the normal points out of the conductor
        (``bfaces`` are sorted node triples, with no orientation)."""
        key = lambda f: (f[:, 0] * (len(self.p) + 1) + f[:, 1]) * (len(self.p) + 1) + f[:, 2]
        allf = np.sort(self.t[:, _LOC_FACES], axis=2).reshape(-1, 3)
        owner = np.repeat(np.arange(self.Nt), 4)
        o = np.argsort(key(allf))
        pos = np.searchsorted(key(allf)[o], key(self.bfaces))
        tet = owner[o[pos]]
        f = self.bfaces.copy()
        nrm = np.cross(self.p[f[:, 1]] - self.p[f[:, 0]], self.p[f[:, 2]] - self.p[f[:, 0]])
        inward = np.einsum("ij,ij->i", nrm, self.cent[tet] - self.p[f[:, 0]]) > 0
        f[inward] = f[inward][:, [0, 2, 1]]
        return f

    # ---- tree-cotree gauge
    def _gauge(self):
        Nn = len(self.p)
        root = Nn                                          # super node = all boundary nodes
        node = np.where(self.bnode, root, np.arange(Nn))
        intE = np.where(~self.bedge)[0]
        a = node[self.edges[intE, 0]]; b = node[self.edges[intE, 1]]
        # BFS spanning tree from root over interior edges
        src = np.concatenate([a, b]); dst = np.concatenate([b, a]); eid = np.concatenate([intE, intE])
        o = np.argsort(src, kind="stable"); src, dst, eid = src[o], dst[o], eid[o]
        indptr = np.searchsorted(src, np.arange(Nn + 2))
        seen = np.zeros(Nn + 1, bool); seen[root] = True
        tree = np.zeros(self.Ne, bool)
        dq = deque([root])
        while dq:
            u = dq.popleft()
            for k in range(indptr[u], indptr[u + 1]):
                v = dst[k]
                if not seen[v]:
                    seen[v] = True; tree[eid[k]] = True; dq.append(v)
        if not seen[np.where(~self.bnode)[0]].all():
            raise RuntimeError("interior nodes not connected to the boundary")
        self.tree = tree
        self.dof_edges = np.where(~self.bedge & ~tree)[0]
        self.Pc = sp.csr_matrix((np.ones(len(self.dof_edges)), (self.dof_edges, np.arange(len(self.dof_edges)))),
                                shape=(self.Ne, len(self.dof_edges)))

    # ---- hole basis current: closed dual chain winding once around the axis
    def _hole_current(self, c0, ax):
        c0 = np.asarray(c0, float); ax = np.asarray(ax, float); ax /= np.linalg.norm(ax)
        e1 = np.cross(ax, [1, 0, 0] if abs(ax[0]) < 0.9 else [0, 1, 0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        r = self.cent - c0
        th = np.arctan2(r @ e2, r @ e1)
        # dual graph through interior faces
        Nt = self.Nt
        tf = self.t2f.ravel(); tt = np.repeat(np.arange(Nt), 4); lk = np.tile(np.arange(4), Nt)
        o = np.argsort(tf, kind="stable"); tf, tt, lk = tf[o], tt[o], lk[o]
        pair = np.where(tf[1:] == tf[:-1])[0]
        A, B = tt[pair], tt[pair + 1]; kA, kB = lk[pair], lk[pair + 1]
        dth = th[B] - th[A]
        cross = np.where(dth > np.pi, -1, np.where(dth < -np.pi, 1, 0))     # winding increment A -> B
        nbrs = [[] for _ in range(Nt)]
        for i in range(len(A)):
            nbrs[A[i]].append((B[i], cross[i], kA[i], kB[i]))
            nbrs[B[i]].append((A[i], -cross[i], kB[i], kA[i]))
        # start: tet adjacent to the cut with the largest radius-normalised proximity (any works)
        cand = np.unique(np.concatenate([A[cross != 0], B[cross != 0]]))
        if len(cand) == 0:
            raise RuntimeError("no dual edge crosses the cut: hole axis does not pass through a hole")
        s = cand[0]
        prev = {(s, 0): None}; dq = deque([(s, 0)]); goal = (s, 1)
        while dq and goal not in prev:
            u, k = dq.popleft()
            for (v, c, ku, kv) in nbrs[u]:
                st = (v, k + c)
                if abs(k + c) <= 1 and st not in prev:
                    prev[st] = (u, k, ku, kv); dq.append(st)
        if goal not in prev:
            raise RuntimeError("no winding dual cycle found")
        flux = np.zeros((Nt, 4))                            # outward unit flux per local face
        st = goal
        while prev[st] is not None:
            u, k, ku, kv = prev[st]
            flux[u, ku] += 1.0; flux[st[0], kv] -= 1.0
            st = (u, k)
        # constant J per tet with J . (n_k A_k) = flux_k  (consistent since sum flux = 0)
        J = np.zeros((Nt, 3))
        used = np.where(np.abs(flux).sum(1) > 0)[0]
        for i in used:
            J[i] = np.linalg.lstsq(self.fnA[i], flux[i], rcond=None)[0]
        return J

    def _random_admissible(self, rng):
        """a random div-free current (per-tet J) with zero flux through the walls: random fluxes on the cotree of the
        dual graph (tets + one node for all symmetry faces), tree fluxes from conservation, leaves first"""
        Nt = self.Nt
        tf = self.t2f.ravel(); tt = np.repeat(np.arange(Nt), 4); lk = np.tile(np.arange(4), Nt)
        o = np.argsort(tf, kind="stable"); tf, tt, lk = tf[o], tt[o], lk[o]
        same = np.where(tf[1:] == tf[:-1])[0]
        A, B, kA, kB = tt[same], tt[same + 1], lk[same], lk[same + 1]
        single = np.ones(len(tf), bool); single[same] = False; single[same + 1] = False
        sf = np.where(single)[0]
        # sym faces among the singles
        L0 = float(np.max(np.ptp(self.p, axis=0)))
        fv = self.faces[tf[sf]]
        isym = np.zeros(len(sf), bool)
        for sp_ in self.sym_planes:
            ax, val = sp_[0], sp_[1]
            if len(sp_) > 2 and sp_[2] < 0:
                continue
            isym |= np.all(np.abs(self.p[fv][:, :, ax] - val) < 1e-9 * L0, axis=1)
        St, Sk = tt[sf][isym], lk[sf][isym]
        S = Nt                                              # virtual node
        ea = np.concatenate([A, St]); eb = np.concatenate([B, np.full(len(St), S)])
        ka = np.concatenate([kA, Sk]); kb = np.concatenate([kB, np.full(len(St), -1)])
        ne = len(ea)
        # BFS spanning tree from the root
        root = S if len(St) else 0
        u = np.concatenate([ea, eb]); v = np.concatenate([eb, ea]); eid = np.concatenate([np.arange(ne), np.arange(ne)])
        oo = np.argsort(u, kind="stable"); u, v, eid = u[oo], v[oo], eid[oo]
        ptr = np.searchsorted(u, np.arange(Nt + 2))
        parent_e = -np.ones(Nt + 1, np.int64); seen = np.zeros(Nt + 1, bool); seen[root] = True
        order = [root]; dq = deque([root])
        while dq:
            x = dq.popleft()
            for q in range(ptr[x], ptr[x + 1]):
                y = v[q]
                if not seen[y]:
                    seen[y] = True; parent_e[y] = eid[q]; order.append(y); dq.append(y)
        intree = np.zeros(ne, bool); intree[parent_e[parent_e >= 0]] = True
        flux = np.where(intree, 0.0, rng.standard_normal(ne))       # flux from ea to eb
        net = np.zeros(Nt + 1)                                       # net outflow per node
        np.add.at(net, ea, flux); np.add.at(net, eb, -flux)
        for x in order[::-1]:
            if x == root:
                continue
            e = parent_e[x]
            # make node x conservative by adjusting its tree edge
            if ea[e] == x:
                d = -net[x]; flux[e] += d; net[ea[e]] += d; net[eb[e]] -= d
            else:
                d = net[x]; flux[e] += d; net[ea[e]] += d; net[eb[e]] -= d
        out = np.zeros((Nt, 4))
        np.add.at(out, (ea, ka), flux)
        m = eb < Nt
        np.add.at(out, (eb[m], kb[m]), -flux[m])
        J = np.einsum("tck,tk->tc", np.linalg.pinv(self.fnA), out)
        return J

    def _complete_topology(self, k, seed):
        """k missing admissible currents: residuals of random admissible currents after least-squares projection
        onto span(W) in the vol-weighted L2 metric, orthonormalised (SVD); the k leading ones"""
        rng = np.random.default_rng(seed)
        Wv = [self.C[c] @ self.Pc for c in range(3)]
        if self.Jh:
            Wv = [sp.hstack([Wv[c], sp.csr_matrix(np.column_stack([J[:, c] for J in self.Jh]))]).tocsr() for c in range(3)]
        D = sp.diags(self.vol)
        G = sum(Wc.T @ D @ Wc for Wc in Wv).tocsc()
        lu = splu(G)
        R = []
        for _ in range(k + 3):
            J = self._random_admissible(rng)
            rhs = sum(Wc.T @ (self.vol * J[:, c]) for c, Wc in enumerate(Wv))
            tt = lu.solve(rhs)
            r = J - np.column_stack([Wc @ tt for Wc in Wv])
            R.append(r)
        X = np.stack([np.sqrt(self.vol)[:, None] * r for r in R], axis=0).reshape(len(R), -1)
        _, sv, Vt = np.linalg.svd(X, full_matrices=False)
        self.sv_topo = sv / sv[0]
        out = []
        for i in range(k):
            out.append(Vt[i].reshape(self.Nt, 3) / np.sqrt(self.vol)[:, None])
        return out

    def _build_W(self):
        self.ndof_T = len(self.dof_edges)
        self.W = []
        for c in range(3):
            Wc = self.C[c] @ self.Pc
            if self.Jh:
                Wc = sp.hstack([Wc, sp.csr_matrix(np.column_stack([J[:, c] for J in self.Jh]))]).tocsr()
            self.W.append(Wc.tocsr())
        self.ndof = self.W[0].shape[1]

    # ---- operators
    def R(self):
        Dv = sp.diags(self.rho * self.vol)
        return sum(W.T @ Dv @ W for W in self.W).tocsr()

    def current(self, x):
        """per-tet current density (Nt,3) from the DOF vector"""
        return np.column_stack([W @ x for W in self.W])

    def rhs_uniform(self, dBdt):
        """b = int curl w . dA_s/dt dV for a uniform field rate dB/dt (A_s = 1/2 B x r, linear -> centroid exact)"""
        dA = 0.5 * np.cross(np.asarray(dBdt, float)[None, :], self.cent)
        return sum(W.T @ (self.vol * dA[:, c]) for c, W in enumerate(self.W))

    def rhs_A(self, dA_cent):
        """b from dA_s/dt given per tet (element average, e.g. by quadrature)"""
        return sum(W.T @ (self.vol * dA_cent[:, c]) for c, W in enumerate(self.W))


# ------------------------------------------------------------------------------------------- operators
def near_pairs(mesh, near_factor=2.0):
    """Pairs i < j of tetrahedra whose centroids are closer than near_factor times the larger of their sizes."""
    pr = cKDTree(mesh.cent).query_pairs(near_factor * mesh.diam.max(), output_type="ndarray")
    I, J = pr[:, 0], pr[:, 1]
    d = np.linalg.norm(mesh.cent[I] - mesh.cent[J], axis=1)
    keep = d < near_factor * np.maximum(mesh.diam[I], mesh.diam[J])
    return I[keep], J[keep]


# The rule for the near pairs, by the pair's geometry (``near_rule="graded"``, 0.89.0). Pairs that share a vertex,
# an edge or a face: the exact potential of one tetrahedron at the nq^3 points of the other, both ways, averaged
# (the rule of every pair before). The others by Gauss-Gauss, 1 / |r - r'| between the points of two rules, whose
# order falls with q = (|c_i - c_j| - r_i - r_j) / (2 max(r_i, r_j)), the gap between the spheres that hold the two
# over the larger sphere's diameter. Measured on TEAM 7 (h4), a structured box and a Delaunay ball against the
# exact-inner rule of 216 points (docs/dev/PERFORMANCE.md, "Volume near field: one evaluation per pair, graded"):
# the largest relative error per class is at most that of the 27-point exact-inner rule used before, or below 3e-7.
#     q < 1        64 x 64 points (tet_rule(4))       1e-5 at q < 0, 2e-6 at 0..0.1, 1e-8 at 0.75..1
#     1 <= q < 1.5 27 x 27 (tet_rule(3))               3e-7
#     q >= 1.5     14 x 14 (tet_rule_14, degree 5)     1e-7
_GRADED = ((1.0, 1), (1.5, 0), (np.inf, 2))  # (q below, rule): rule 0 tet_rule(nq), 1 tet_rule(4), 2 tet_rule_14


def pair_values(mesh, I, J, nq=3, rule="graded"):
    """int_i dV int_j dV' / |r - r'| for the pairs (I, J), i = j allowed, with a rule that is symmetric in i and j:
    rule "graded" (the table above) or "uniform" (the exact potential of each at the nq^3 points of the other,
    averaged: the values before 0.89.0, to rounding)."""
    rules = [tet3d.tet_rule(nq), tet3d.tet_rule(4), tet3d.tet_rule_14()]
    B = np.vstack([r[0] for r in rules])
    w = np.concatenate([r[1] for r in rules])
    ptr = np.cumsum([0] + [len(r[1]) for r in rules]).astype(np.int64)
    I, J = np.ascontiguousarray(I, np.int64), np.ascontiguousarray(J, np.int64)
    R = np.full(len(I), -1, np.int64)
    if rule == "graded":
        shared, q = tet3d.pair_geometry(mesh.p, mesh.t, mesh.cent, I, J)
        apart = shared == 0
        lo = -np.inf
        for hi, r in _GRADED:
            R[apart & (q >= lo) & (q < hi)] = r
            lo = hi
    elif rule != "uniform":
        raise ValueError(f"near_rule: 'graded' or 'uniform', not {rule!r}")
    return tet3d.pair_integrals_graded(mesh.p, mesh.t, mesh.vol, I, J, R, B, w, ptr)


def near_values(mesh, near_factor=2.0, nq=3, rule="graded"):
    """II, JJ, the values of P for the near pairs in both orders and the self terms (``pair_values``: one
    evaluation per unordered pair), and the centroid distance (0 for the self terms)."""
    I, J = near_pairs(mesh, near_factor)
    n = len(I)
    ex = pair_values(mesh, np.concatenate([I, np.arange(mesh.Nt)]), np.concatenate([J, np.arange(mesh.Nt)]), nq, rule)
    II = np.concatenate([I, J, np.arange(mesh.Nt)])
    JJ = np.concatenate([J, I, np.arange(mesh.Nt)])
    d = np.linalg.norm(mesh.cent[I] - mesh.cent[J], axis=1)
    return II, JJ, np.concatenate([ex[:n], ex[:n], ex[n:]]), np.concatenate([d, d, np.zeros(mesh.Nt)])


def near_sparse(mesh, near_factor=2.0, nq=3, near_rule="graded"):
    """The sparse correction P_exact - P_point on the near pairs, with the exact self terms on the diagonal."""
    II, JJ, ex, d = near_values(mesh, near_factor, nq, near_rule)
    off = d > 0
    vals = ex.copy()
    vals[off] -= mesh.vol[II[off]] * mesh.vol[JJ[off]] / d[off]
    return sp.csr_matrix((vals, (II, JJ)), shape=(mesh.Nt, mesh.Nt))


def laplace_dense(mesh, near_factor=2.0, nq=3, near_rule="graded"):
    """P (Nt, Nt): point values V_t V_s / |c_t - c_s| everywhere, exact values on the near pairs and the diagonal."""
    c, v = mesh.cent, mesh.vol
    D = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    return v[:, None] * v[None, :] / D + near_sparse(mesh, near_factor, nq, near_rule).toarray()


def inductance_dense(mesh, P=None, **kw):
    """L (ndof, ndof) in henry: 1/2 x^T L x is the magnetic energy of the currents J = W x."""
    P = laplace_dense(mesh, **kw) if P is None else P
    L = np.zeros((mesh.ndof, mesh.ndof))
    for W in mesh.W:
        WT = W.T.tocsr()
        L += WT @ (WT @ P).T
    return MU0 / (4.0 * np.pi) * L


class VolumeInductance:
    """L as an operator for meshes too large for a dense matrix:

        L v = mu0 / (4 pi) sum_c W_c^T P (W_c v),   P = point values (an H-matrix on the centroids) + a sparse
                                                    correction on the near pairs and the diagonal (exact - point)

    and ``Lnear``, a sparse positive definite part of L for a preconditioner: the exact values of the pairs within
    pc_factor sizes with the shifted kernel 1/r - 1/r_c (``shift``), which is what makes the truncated matrix
    positive definite (research code, where the unshifted near field was not).
    near_factor: pairs within this many sizes are exact. nq: points per direction of the outer rule of the pairs
    that touch. near_rule: "graded" (default since 0.89.0) or "uniform" (``pair_values``). tol: of the H-matrix.
    Ported from ``striation/volT_fast.py`` (FastL).

    The defaults since 0.51.1, measured on TEAM 7 (18 730 unknowns) against tol = 1e-8: with tol = 1e-5 the power
    moves by 2.5e-6, the field on the measurement lines by 4e-6, the largest current density by 2e-5 (1e-4: 1e-5,
    2e-5, 4e-4; 1e-6, the default before: 1e-7, 1e-7, 2e-6), for 15 % less memory and time per product than 1e-6.
    pc_factor = 0.25 (0.5 before): a third of the preconditioner's entries for the same GMRES counts (25 and 44
    at 50 and 200 Hz against 25 and 43; on a ball in a field ramp 1494 against 1539). Below about 0.2 the shifted
    near field is no longer positive definite.
    device: "gpu" for the H-matrix product on a GPU (``PointHMatrix.to_device``). far: "hmat" (default) or
    "mlfmm", Project-Rat's MLFMM for the far field with ``far_options`` (``compressed.far_operator``; D34). The
    MLFMM ignores tol: its accuracy is ``far_options``' num_exp, large_ilist and prec."""

    def __init__(self, mesh, near_factor=1.5, nq=3, tol=1e-5, shift=True, pc_factor=0.25, threads=None, leaf=64, eta=1.5, device=None, far="hmat", far_options=None,
                 far_dtype=None, near_rule="graded", gpu_kernel="fused", pc_rule="global"):  # fmt: skip
        self.mesh, Nt = mesh, mesh.Nt
        II, JJ, ex, d = near_values(mesh, near_factor, nq, near_rule)
        off = d > 0
        corr = ex.copy()
        corr[off] -= mesh.vol[II[off]] * mesh.vol[JJ[off]] / d[off]
        self.C = sp.csr_matrix((corr, (II, JJ)), shape=(Nt, Nt))
        # the self terms are among the pairs here (d = 0), so they take the same rule
        keep, pn = shifted_near(ex, d, mesh.vol[II], mesh.vol[JJ], mesh.diam[II], mesh.diam[JJ], pc_factor, shift, pc_rule, mesh.diam.max())
        Pn = sp.csr_matrix((pn[keep], (II[keep], JJ[keep])), shape=(Nt, Nt))
        self.far = far
        self.H = far_operator(far, mesh.cent, None, tol=tol, leaf=leaf, eta=eta, threads=threads, device=device, far_options=far_options, far_dtype=far_dtype,
                              gpu_kernel=gpu_kernel)
        self.W, self.WT = mesh.W, [W.T.tocsr() for W in mesh.W]
        self.Lnear = (MU0 / (4.0 * np.pi) * sum(WT @ Pn @ W for W, WT in zip(self.W, self.WT, strict=True))).tocsr()
        self.n_matvec, self.n_near = 0, len(II)

    def apply(self, x):
        """L x for a real vector x (ndof,) or matrix (ndof, k)."""
        self.n_matvec += 1
        one = x.ndim == 1
        X = x[:, None] if one else x
        k = X.shape[1]
        Q = np.hstack([W @ X for W in self.W])  # (Nt, 3 k): the current densities
        v = self.mesh.vol[:, None]
        # the near part with the threaded product of ``compressed``: scipy's is serial, and on TEAM 7 it was a third
        # of a time-domain run (181 of 502 s on 4 threads, beside 294 s for the far field)
        Qc = np.ascontiguousarray(Q)
        PQ = v * self.H.apply(np.ascontiguousarray(Q * v)) + near_times(self.C, Qc)
        out = MU0 / (4.0 * np.pi) * sum(WT @ PQ[:, c * k : (c + 1) * k] for c, WT in enumerate(self.WT))
        return out[:, 0] if one else out

    def resident(self, backend):
        """The operator's parts on ``backend`` (``linalg.device.Backend``), made once. Returns self."""
        if getattr(self, "_res", None) is not None and self._res["backend"] is backend:
            return self
        from ..linalg.device import resident_far

        self._res = dict(backend=backend, C=backend.csr(self.C), far=resident_far(self.H, backend), vol=backend.to(self.mesh.vol)[:, None],
                         W=[backend.csr(W) for W in self.W], WT=[backend.csr(WT) for WT in self.WT])  # fmt: skip
        return self

    def apply_resident(self, x):
        """``apply`` for x (ndof,) or (ndof, k) on the backend of ``resident``; the result stays there."""
        self.n_matvec += 1
        r = self._res
        xp, v = r["backend"].xp, r["vol"]
        one = x.ndim == 1
        X = x[:, None] if one else x
        k = X.shape[1]
        Q = xp.hstack([W @ X for W in r["W"]])
        PQ = v * r["far"](xp.ascontiguousarray(Q * v)) + r["C"] @ Q
        out = MU0 / (4.0 * np.pi) * sum(WT @ xp.ascontiguousarray(PQ[:, c * k : (c + 1) * k]) for c, WT in enumerate(r["WT"]))
        return out[:, 0] if one else out

    def megabytes(self):
        return self.H.info()["megabytes"] + (self.C.data.nbytes + self.C.indices.nbytes + self.Lnear.data.nbytes + self.Lnear.indices.nbytes) / 1e6


def _spd_factor(A):
    """Factorisation of a symmetric positive definite sparse matrix (R + c L_near: both are), scaled to a unit
    diagonal and without pivoting, with the ordering of the symmetric pattern. On a ball of 18 239 tetrahedra:
    1.35 s and 30 million entries against 3.4 s and 39 million for the general factorisation, the same solves to
    2e-13 (``docs/dev/PERFORMANCE.md``, 2026-11-28)."""
    A = A.tocsc()
    d = A.diagonal()

    def sparse():
        if not np.all(d > 0.0):  # not positive definite after all (a near field cut too short: pc_factor 0.1): the general one
            return splu(A)
        return splu_symmetric(A)  # scaled to a unit diagonal, no pivoting (``linalg.factor``)

    # dense Cholesky (LU if it is not SPD after all) where the near field is dense enough: ``linalg.factor``
    # and CHOLMOD on the sparse route where it is installed (``linalg.factor``, D40)
    return factorize(A, sparse, spd=bool(np.all(d > 0.0)), cholmod=True)


class VolumeModel:
    """Linear eddy currents in a volume conductor: R x + L dx/dt = -dPhi/dt, J = W x per tetrahedron.

    mesh: ``TetMesh``. sources: coils (anything with A(X), B(X) per ampere, ``kernels.segments``). compress:
    None (dense L: a few thousand unknowns) or a dict of ``VolumeInductance`` options. near_rule: the rule of the
    near pairs, "graded" or "uniform" (``pair_values``), for both paths.
    The flux of a source linked with the unknowns is int curl w . A dV with A averaged over each tetrahedron by
    an 8-point rule; that of a uniform field B is exact (A = B x r / 2 is linear)."""

    def __init__(self, mesh, sources=None, compress=None, near_factor=2.0, nq=3, near_rule="graded"):
        self.mesh, self.n = mesh, mesh.ndof
        self.R = mesh.R()
        self.compressed = compress is not None
        self._res, self.device_note = None, None
        if self.compressed:
            from ..linalg.device import choose_device

            opt = dict(compress)
            resident, gpu_min = opt.pop("resident", None), opt.pop("gpu_min", None)
            if opt.get("far", "hmat") == "hmat":  # the MLFMM keeps its own device and has no size gate
                opt["device"], self.device_note = choose_device(opt.get("device"), mesh.Nt, gpu_min)
            self.op = VolumeInductance(mesh, **{"nq": nq, "near_rule": near_rule, **opt})
            dev = opt.get("device") if opt.get("far", "hmat") == "hmat" else None
            if dev in ("gpu", "batched") and (resident if resident is not None else dev == "gpu"):
                self.make_resident(dev)
            self.L = None
        else:
            self.L = inductance_dense(mesh, near_factor=near_factor, nq=nq, near_rule=near_rule)
            self.op = None
        self.sources = list(sources or [])
        self.src_phi = np.zeros((self.n, len(self.sources)))
        if self.sources:
            Bq, wq = tet3d.tet_rule(2)
            X = np.einsum("qa,tac->tqc", Bq, mesh.p[mesh.t])
            for k, src in enumerate(self.sources):
                Abar = np.einsum("q,tqc->tc", wq, src.A(X.reshape(-1, 3)).reshape(mesh.Nt, len(wq), 3))
                self.src_phi[:, k] = mesh.rhs_A(Abar)
        self.phi_uniform = np.column_stack([mesh.rhs_uniform(np.eye(3)[k]) for k in range(3)])  # per tesla along x, y, z
        self.stats = dict(gmres=0, solves=0)
        self._lu = None  # dense: (c, LU), a direct solve, made again when c differs at all
        # compressed: the sparse factorisation of R + c L_near, replaced on the coefficient alone and never on iterations
        # After a failed solve GMRES goes on once from its iterate, with a new factorisation where the kept one is of
        # another coefficient (``on_fail="continue"``, the rule of every other model since 0.122.5; "report" here
        # until 0.122.46: counted, warned, nothing done). What is NOT done is to reject the step: the shorter the
        # step, the larger c = a0 / h, the more the matrix is L and the weaker the near field is as its
        # preconditioner (a ball of 3238 unknowns, a new factorisation each time: 3, 5, 12, 31, 63, 83, 87
        # iterations at h = 1e-1 ... 1e-7 s). A step redone at half its length after a failure would fail harder.
        self._kept = KeptPreconditioner(refresh=np.inf, drift=0.0, key_change=2.0, key_ratio="larger", baseline="converged",
                                        base_floor=0, when="lazy", on_fail="continue")  # fmt: skip
        self.krylov_m = 200  # GMRES iterations of a time step's solve before it counts as failed
        # The linear solves of ``run`` (compressed path), relative to the right-hand side. None: a hundredth of the
        # step control's rtol, at most 1e-6. It was 1e-8 whatever the step tolerance: on RAT-EC's sphere case
        # (rtol 1e-4) half of the 2887 GMRES iterations bought nothing; the dissipated energy moved by 2e-9.
        self.time_tol = None
        # The preconditioner is factorised again when c = a0 / dt has moved by this factor. 1.5 until 0.51.0: 19
        # factorisations on that case against 7 with 3, for 2 % more iterations (10: 4, and 8 % more).
        self.refactor = 3.0
        self.harmonic_pre = "real"  # ``linalg.harmonic``

    def make_resident(self, kind):
        """Keep the vectors on a device ("gpu", or "batched": numpy) through the products and GMRES from now on;
        None: the host again. The far field must be on the same device (``compress=dict(device=kind)``)."""
        if kind is None:
            self._res = None
            return
        from ..linalg.device import Backend

        be = Backend(kind)
        self.op.resident(be)
        self._res = dict(backend=be, R=be.csr(self.R))

    def Lv(self, v):
        if self._res is not None:
            be = self._res["backend"]
            return be.host(self.op.apply_resident(be.to(np.asarray(v, dtype=float))))
        return self.op.apply(v) if self.compressed else self.L @ v

    def linked_flux(self, B=None, source_currents=None):
        """Flux linked with the unknowns (V s) for a uniform field B (3,) and/or source currents; complex allowed."""
        out = np.zeros(self.n, complex)
        if B is not None:
            out = out + self.phi_uniform @ np.asarray(B)
        if source_currents is not None:
            out = out + self.src_phi @ np.asarray(source_currents)
        return out

    def report_setup(self, rep):
        """Mesh (its boundary triangles), conductor and solver settings into a run report."""
        m = self.mesh
        rep.add_mesh_3d(m.p, m.bfaces, title="Surface of the volume conductor, to scale",
                        params=dict(nodes=len(m.p), tetrahedra=m.Nt, unknowns=m.ndof, topological_unknowns=len(m.Jh), volume_m3=float(m.vol.sum()),
                                    resistivity_ohm_m=[float(m.rho.min()), float(m.rho.max())], largest_edge_m=float(m.diam.max())))  # fmt: skip
        rep.add_solver_settings(dict(
            formulation="volume integral equation for eddy currents: J = curl T with first-order edge elements on tetrahedra, tree-cotree gauge, "
            "no air mesh; R x + L dx/dt = -dPhi/dt (" + ("compressed: H-matrix on the centroids, exact sparse near field" if self.compressed else "dense") + "), SI units",
            compression=dict(self.op.H.info(), megabytes_total=round(self.op.megabytes(), 1)) if self.compressed else None,
            sources=[s_.info() if hasattr(s_, "info") else str(s_) for s_ in self.sources] or None,
            linear_solver="restarted GMRES on (R + i omega L), preconditioned by a sparse LU of R + omega L_near (near field with the shifted kernel); "
            "the true residual is checked and a failure warns" if self.compressed else "dense LU of R + i omega L"))  # fmt: skip

    def frequency(self, f, B=None, source_currents=None, tol=None, report=None):
        """Steady sinusoidal state at f (Hz): the complex amplitudes x with (R + i omega L) x = -i omega Phi, for
        the amplitudes B (3,) of a uniform field and/or source_currents. Time dependence e^{+i omega t}: a
        quantity is Re(X) at omega t = 0 (when the source is at its maximum) and -Im(X) a quarter period later.
        report: a ``RunReport``; set-up, excitation and the power go into it (call once per report for the
        set-up: later calls add their scalars).
        tol: GMRES's, relative to the right-hand side (compressed only). None: 1e-8, or 1e-6 with ``far="mlfmm"``,
        with whose products GMRES does not go below a few 1e-7, fp32 or fp64, for a cause not yet found (TEAM 7 h4: it stalled at 3-5e-7 and ran
        1500 iterations per frequency; at 1e-6 it took 30, and the solution is the same to 1e-7)."""
        if tol is None:
            tol = 1e-6 if getattr(self.op, "far", "hmat") == "mlfmm" else 1e-8
        x = self._frequency(f, B, source_currents, tol)
        if report is not None:
            if not getattr(report, "_volume_setup", False):
                self.report_setup(report)
                report._volume_setup = True
            report.add_inputs(dict(frequency_Hz=float(f), uniform_field_amplitude_T=None if B is None else np.asarray(B).tolist(),
                                   source_current_amplitudes_A=None if source_currents is None else np.asarray(source_currents).tolist(), tolerance=tol),
                              group=f"excitation at {f:g} Hz")  # fmt: skip
            report.add_scalar(f"[model] ohmic power at {f:g} Hz, mean over a period", self.power(x), "W")
            report.add_scalar(f"[model] largest current density at {f:g} Hz", float(np.abs(self.current(x)).max()), "A/m^2")
            report.add_scalar(f"[solver] GMRES iterations so far, after {f:g} Hz", float(self.stats["gmres"]), "")
        return x

    def _frequency(self, f, B, source_currents, tol):
        w = 2.0 * np.pi * f
        rhs = -1j * w * self.linked_flux(B, source_currents)
        self.stats["solves"] += 1
        if not self.compressed:
            return np.linalg.solve(self.R.toarray() + 1j * w * self.L, rhs)
        if self._res is not None:  # both parts of v in one product on the device, one transfer each way
            be = self._res["backend"]

            def Lc(v):
                Y = be.host(self.op.apply_resident(be.to(np.column_stack([v.real, v.imag]))))
                return Y[:, 0] + 1j * Y[:, 1]
        else:
            Lc = lambda v: self.op.apply(np.ascontiguousarray(v.real)) + 1j * self.op.apply(np.ascontiguousarray(v.imag))
        # the real, positive definite R + w L_near for both parts: measured against the complex near part (0.122.8)
        x, its, ok, res = harmonic_solve(self.R, self.op.Lnear, Lc, w, rhs, tol=tol, passes=5, pre=self.harmonic_pre, real_factor=_spd_factor)
        self.stats["gmres"] += its
        if not ok:
            import warnings

            warnings.warn(f"VolumeModel.frequency: GMRES stopped after {its} iterations with a relative residual of {res:.1e} "
                          f"(asked {tol:g}) at {f:g} Hz; the result is not converged.", stacklevel=2)  # fmt: skip
        return x

    # ------------------------------------------------------------------------------------------- time domain
    def _solve_real(self, c, rhs, x0):
        """(c L + R) x = rhs for real vectors. Dense: LU, kept while c stays. Compressed: flexible GMRES from x0,
        preconditioned by a sparse LU of R + c L_near that is replaced when c has moved by more than a factor
        ``refactor`` (3) either way (``linalg.precond``; there is no rule on iterations; after ``krylov_m``
        iterations GMRES goes on once from its iterate, and a second failure is counted and warned of)."""
        if not self.compressed:
            if self._lu is None or self._lu[0] != c:
                # c L + R is symmetric positive definite: Cholesky, half the work of the LU it was until 0.122.10
                # (``DenseFactor`` falls back to LU where the factorisation finds it is not)
                self._lu = (c, DenseFactor(c * self.L + self.R.toarray(), spd=True))
                self.stats["factorisations"] += 1
            return self._lu[1].solve(rhs)
        from ..linalg.gmres import fgmres

        def build():
            self.stats["factorisations"] += 1
            return _spd_factor(self.R + c * self.op.Lnear), 0.0, 0.0

        scale = float(np.linalg.norm(rhs)) + 1e-300
        if self._res is not None:  # the Krylov vectors and the products on the device; the preconditioner's solve on the host
            be = self._res["backend"]
            xp, Rd = be.xp, self._res["R"]
            A = lambda v: c * self.op.apply_resident(v) + Rd @ v
            r0 = be.to(rhs) - A(be.to(x0))

            def run(P, y0):
                dx, its, ok, _r = fgmres(A, be.wrap_host(P.solve), r0, self._lin_tol * scale / max(float(xp.linalg.norm(r0)), 1e-300), self.krylov_m, atol=1e-14 * scale, xp=xp,
                                         x0=None if y0 is None else be.to(y0))  # fmt: skip
                return be.host(dx), its, ok
        else:
            A = lambda v: c * self.op.apply(v) + self.R @ v
            r0 = rhs - A(x0)  # solve for the correction to the predictor: its right-hand side is small

            def run(P, y0):
                dx, its, ok, _r = fgmres(A, P.solve, r0, self._lin_tol * scale / max(float(np.linalg.norm(r0)), 1e-300), self.krylov_m, atol=1e-14 * scale, x0=y0)
                return dx, its, ok

        self._kept.key_change = self.refactor - 1.0
        dx, its, ok = self._kept.solve(c, build, run, self.krylov_m)
        self.stats["gmres"] += its
        if not ok:
            self.stats["gmres_failures"] += 1
            import warnings

            warnings.warn(f"VolumeModel.run: GMRES did not converge in 2 x {self.krylov_m} iterations; the step is inexact.", stacklevel=3)
        return x0 + dx

    def run(self, t_end, B=None, source_currents=None, t_start=0.0, x0=None, dt0=None, dt_max=np.inf, rtol=1e-4, atol=0.0,
            breakpoints=(), record=None, record_all=False, scheme="bdf2", report=None, max_steps=200_000):  # fmt: skip
        """Time integration of  d/dt (L x + Phi(t)) + R x = 0  from t_start to t_end.

        B: t -> uniform field (3,) in tesla; source_currents: t -> the currents of the sources (A). Only their
        values are needed, not their rates: the linked flux Phi(t) is differenced by the scheme itself.
        scheme: "bdf2" (variable-step BDF2; a first-order step at the start and after every breakpoint), "bdf3"
        (third order from the third step on: fewer steps than "bdf2" on a smooth excitation at the same error; not
        A-stable, which diffusion does not ask for) or "euler". Step control on the local error of the state, estimated from the difference between the
        solution and its linear extrapolation: rtol relative to the largest unknown, plus atol. dt0: the first
        step and the one after a breakpoint (default: 1e-3 of the interval to the next breakpoint).
        With ``compress=`` every step is a GMRES solve to ``self.time_tol`` relative to its right-hand side
        (default: rtol / 100, at most 1e-6), preconditioned by a factorisation that is renewed when the step has
        changed by ``self.refactor`` (3).
        breakpoints: corners of the excitation. record: times at which a record is made (steps land on them);
        record_all: every step. Records: t, x, P (ohmic power, W), W (magnetic energy of the eddy currents, J),
        Q (dissipated energy since t_start, trapezoid book, J). Returns the list of records."""
        if scheme not in ("bdf2", "bdf3", "euler"):
            raise ValueError("scheme must be 'bdf2', 'bdf3' or 'euler'")
        import time as _time

        tw = _time.time()
        ns = len(self.sources)
        Bf = (lambda t_: None) if B is None else (lambda t_: np.asarray(B(t_), float))
        Sf = (lambda t_: None) if source_currents is None else (lambda t_: np.asarray(source_currents(t_), float).reshape(ns))
        phi = lambda t_: np.real(self.linked_flux(Bf(t_), Sf(t_)))
        stops = Stops(t_start, t_end, breakpoints, record, digits=12)
        x = np.zeros(self.n) if x0 is None else np.asarray(x0, float).copy()
        t, self._lu = t_start, None
        self._kept.reset()
        self._lin_tol = float(self.time_tol) if self.time_tol is not None else min(1e-6, 1e-2 * rtol)
        self.stats.setdefault("factorisations", 0)
        self.stats.setdefault("gmres_failures", 0)
        self.stats.update(steps=0, rejected=0)
        psi = self.Lv(x) + phi(t)  # L x + Phi: the flux linked with every unknown
        Lx = psi - phi(t)
        P = self.power(x)
        Q = 0.0
        out, trace = [], dict(t=[t], P=[P], W=[0.5 * float(x @ Lx)], Q=[0.0])
        mk = lambda: dict(t=t, x=x.copy(), P=P, W=0.5 * float(x @ Lx), Q=Q)
        if record is None or record_all or stops.is_record(t):
            out.append(mk())
        xm = psim = dtm = None
        xmm = psimm = dtmm = None  # one step further back, for the third-order scheme
        # the volume's own rule (``estimate="extrapolation"``: the text and the numbers are in ``linalg.stepctl``)
        ctl = LTEController(rtol=rtol, atol=dict(x=atol), order=dict(euler=1, bdf2=2, bdf3=3)[scheme], scale="run", estimate="extrapolation", fmin=0.2, fmin_accept=0.5,
                            fmax=1.5 if scheme == "bdf3" else 2.0, ratio_max=np.inf, dt_min=0.0, dt_max=np.inf)  # fmt: skip
        ctl.start(dict(x=x))
        first_dt = lambda t_next: dt0 if dt0 is not None else 1e-3 * (t_next - t)
        dt = first_dt(stops.next)
        # The loop is ``linalg.runloop``'s (0.122.47). This model's own: no step fails (the problem is linear, and a
        # linear solve that fails is answered in ``_solve_real``, not by a shorter step, which would be a harder
        # system), and a step is not redone below 1e-9 of the run.
        loop = RunLoop(stops, 1e-9 * (t_end - t_start), "VolumeModel.run")

        def propose(t, tb):
            if self.stats["steps"] + self.stats["rejected"] > max_steps:
                raise RuntimeError(f"VolumeModel.run: more than {max_steps} steps at t = {t:.6g} s (the step is {dt:.3g} s)")
            return min(dt, dt_max)

        def attempt(t, tn, h, land):
            ph = phi(tn)
            third = scheme == "bdf3" and xmm is not None
            if xm is None or scheme == "euler":
                c, hist = 1.0 / h, -psi / h
                xp = x if xm is None else x + (h / dtm) * (x - xm)
            elif third:
                # BDF3 on the steps as they are: the derivative at the new time of the cubic through the new value
                # and the last three, and as predictor the quadratic through the last three
                al, lag = bdf3_weights(h, dtm, dtmm)
                c, hist = al[0], al[1] * psi + al[2] * psim + al[3] * psimm
                xp = lag[0] * x + lag[1] * xm + lag[2] * xmm
            else:
                w = h / dtm
                a0, a1, a2 = bdf2_weights(w)
                c, hist = a0 / h, (a1 * psi + a2 * psim) / h
                xp = x + w * (x - xm)
            rhs = -c * ph - hist
            return True, (self._solve_real(c, rhs, xp), rhs, c, ph)

        def retry(h, err):
            nonlocal dt
            self.stats["rejected"] += 1
            dt = ctl.retry_dt(h, err)

        def commit(res, t0, tn, h, land, wanted, err):
            nonlocal x, psi, Lx, P, t, Q, xm, psim, dtm, xmm, psimm, dtmm, dt
            xn, rhs, c, ph = res
            Lxn = (rhs - self.R @ xn) / c  # (c L + R) x = rhs: L x from the step's own equation, no further product with L
            Pn = self.power(xn)
            Q += 0.5 * h * (P + Pn)
            xmm, psimm, dtmm = xm, psim, dtm
            xm, psim, dtm = x, psi, h
            x, psi, Lx, P, t = xn, Lxn + ph, Lxn, Pn, tn
            self.stats["steps"] += 1
            for k, v in (("t", t), ("P", P), ("W", 0.5 * float(x @ Lx)), ("Q", Q)):
                trace[k].append(v)
            if record_all or stops.is_record(t):
                out.append(mk())
            ctl.accept(dict(x=x), h)
            # the third-order formula is stable on steps that grow by less than about 1.5 (the controller's fmax).
            # The first step has no error estimate: grow, the next one is checked
            dt = (h if land else 2.0 * h) if err is None else ctl.next_dt(h, err)
            if land and stops.is_corner(t) and not stops.done:
                xm = psim = dtm = None  # the excitation has a corner here: start again at first order
                xmm = psimm = dtmm = None
                dt = first_dt(stops.next)
                ctl.reset(dict(x=x))

        loop.run(t, propose, attempt, commit, judge=lambda res, h: ctl.ratio(dict(x=res[0]), h), retry=retry)
        if report is not None:
            if not getattr(report, "_volume_setup", False):
                self.report_setup(report)
                report._volume_setup = True
            report.add_inputs(dict(t_start=t_start, t_end=t_end, scheme=scheme, rtol=rtol, atol=atol, dt0=dt0, dt_max=None if not np.isfinite(dt_max) else dt_max,
                                   breakpoints=list(breakpoints), record=None if record is None else list(record)), group="time integration")  # fmt: skip
            tt = np.array(trace["t"])
            if B is not None:
                report.add_excitation(tt, {f"B{c_} (T)": np.array([Bf(q)[k] for q in tt]) for k, c_ in enumerate("xyz")}, title="Applied uniform field")
            if source_currents is not None:
                report.add_excitation(tt, {f"source {k} (A)": np.array([Sf(q)[k] for q in tt]) for k in range(ns)}, title="Source currents")
            report.add_result("Ohmic power in the conductor", tt, {"P": trace["P"]}, xlabel="t (s)", ylabel="W")
            report.add_result("Energy", tt, {"dissipated (trapezoid book)": trace["Q"], "magnetic energy of the eddy currents": trace["W"]}, xlabel="t (s)", ylabel="J")
            report.add_scalar("[model] dissipated energy", Q, "J")
            report.add_scalar("[solver] steps", float(self.stats["steps"]), "")
            report.add_scalar("[solver] rejected steps", float(self.stats["rejected"]), "")
            report.add_scalar("[solver] wall time of the run", _time.time() - tw, "s")
        self.trace = {k: np.array(v) for k, v in trace.items()}
        return out

    def current(self, x):
        """Current density per tetrahedron (Nt, 3), A/m^2 (complex for complex x)."""
        return self.mesh.current(x)

    def power(self, x):
        """Ohmic power (W): for complex amplitudes the average over a period, 1/2 x^H R x."""
        return float(0.5 * np.real(np.conj(x) @ (self.R @ x))) if np.iscomplexobj(x) else float(x @ (self.R @ x))

    def field_at(self, x, X, B=None, source_currents=None):
        """B (n, 3) at the points X from the conductor's currents (exact for the element-wise constant J, also
        inside the conductor), plus the uniform field and the sources if given. Complex for complex x."""
        X = np.ascontiguousarray(X, float)
        J = self.current(x)
        if np.iscomplexobj(J):
            out = tet3d.field(self.mesh.p, self.mesh.t, np.ascontiguousarray(J.real), X) + 1j * tet3d.field(self.mesh.p, self.mesh.t, np.ascontiguousarray(J.imag), X)
        else:
            out = tet3d.field(self.mesh.p, self.mesh.t, np.ascontiguousarray(J), X)
        if source_currents is not None:
            for src, cur in zip(self.sources, np.asarray(source_currents), strict=True):
                out = out + cur * src.B(X)
        return out if B is None else out + np.asarray(B)[None, :]

    def field_derivatives(self, x, X, order=8, tol=1e-8, B=None, source_currents=None, **kw):
        """B and all its spatial derivatives to ``order`` at the points X OUTSIDE the conductor, of what
        ``field_at`` sums: an ``em3d.derivatives.FieldDerivatives``. A point inside or too near the conductor
        for an order is refused (NaN, with a mask); complex for complex x."""
        from .derivatives import coil_sources, field_derivatives, volume_sources

        src = volume_sources(self.mesh, self.current(x))
        if source_currents is not None:
            for s_, cur in zip(self.sources, np.asarray(source_currents), strict=True):
                src = src + coil_sources(s_, cur)
        return field_derivatives(src if B is None else src.add_uniform(B), X, order=order, tol=tol, **kw)

    def modes(self, k=None):
        """Decay times (s, longest first) and modes V (columns, V^T L V = 1) of the free system; dense only."""
        import scipy.linalg as sl

        if self.compressed:
            raise NotImplementedError("modes need the dense matrices")
        lam, V = sl.eigh(self.R.toarray(), self.L)
        return (1.0 / lam, V) if k is None else (1.0 / lam[:k], V[:, :k])

    def steady_ramp(self, dBdt=None, source_rates=None):
        """The state long after a field (or source current) started rising at a constant rate: R x = -dPhi/dt."""
        rhs = -np.real(self.linked_flux(dBdt, source_rates))
        return spla.spsolve(self.R.tocsc(), rhs)


# ------------------------------------------------------------------------------------------- meshes
def box_tets(xe, ye, ze, keep=None):
    """A box [xe] x [ye] x [ze] cut into cells by the given node coordinates, every cell into 6 tetrahedra along
    its main diagonal (a conforming mesh). keep: a function of the cell centres (n, 3) -> bool (n,), the cells
    to keep (a hole: a block of cells left out). Returns nodes (only those in use) and tetrahedra."""
    xe, ye, ze = (np.asarray(v, float) for v in (xe, ye, ze))
    nx, ny, nz = len(xe) - 1, len(ye) - 1, len(ze) - 1
    X, Y, Z = np.meshgrid(xe, ye, ze, indexing="ij")
    p = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    idx = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    I, J, K = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))
    if keep is not None:
        cen = np.column_stack([0.5 * (xe[I] + xe[I + 1]), 0.5 * (ye[J] + ye[J + 1]), 0.5 * (ze[K] + ze[K + 1])])
        m = np.asarray(keep(cen), bool)
        I, J, K = I[m], J[m], K[m]
    c = [idx(I + a, J + b, K + d) for a, b, d in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1))]
    # the six tetrahedra around the diagonal from corner 0 to corner 7 (Kuhn's triangulation)
    paths = ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6))
    t = np.vstack([np.column_stack([c[0], c[a], c[b], c[7]]) for a, b in paths])
    used = np.unique(t)
    remap = np.full(len(p), -1)
    remap[used] = np.arange(len(used))
    return p[used], remap[t]


def annulus_tets(ri, ro, length, n_az=48, n_rad=1, n_z=30, z0=0.0, z_layers=None):
    """An annular cylinder ri < r < ro, z0 < z < z0 + length as a structured grid of n_rad x n_az x n_z cells,
    each cut into the six tetrahedra of the Freudenthal subdivision (conforming across every face and across
    the seam, since the cut is fixed in the local order of the indices). For thin long walls (a Halbach
    cylinder), where a free mesh of that aspect ratio runs to far too many boundary triangles.
    z_layers: [(fraction of the length, number of layers), ...] grades the extrusion. Returns nodes and
    tetrahedra. Ported from ``striation/halbach.py`` (``ring_mesh``)."""
    r = np.linspace(ri, ro, int(n_rad) + 1)
    th = np.arange(int(n_az)) * (2.0 * np.pi / int(n_az))
    if z_layers:
        fr = np.cumsum([a for a, _ in z_layers], dtype=float)
        zb = np.concatenate([[0.0], fr / fr[-1]]) * length
        z = np.unique(np.concatenate([np.linspace(zb[i], zb[i + 1], int(n) + 1) for i, (_, n) in enumerate(z_layers)]))
    else:
        z = np.linspace(0.0, length, int(n_z) + 1)
    nr, na, nz = len(r), len(th), len(z)
    Rg, TH, Z = np.meshgrid(r, th, z, indexing="ij")
    p = np.stack([Rg * np.cos(TH), Rg * np.sin(TH), z0 + Z], axis=-1).reshape(-1, 3)
    idx = np.arange(nr * na * nz).reshape(nr, na, nz)
    i, j, k = np.meshgrid(np.arange(nr - 1), np.arange(na), np.arange(nz - 1), indexing="ij")
    jp = (j + 1) % na
    v = [a.ravel() for a in (idx[i, j, k], idx[i, j, k + 1], idx[i, jp, k], idx[i, jp, k + 1], idx[i + 1, j, k], idx[i + 1, j, k + 1], idx[i + 1, jp, k], idx[i + 1, jp, k + 1])]
    kuhn = ((0, 1, 3, 7), (0, 1, 7, 5), (0, 5, 7, 4), (0, 3, 2, 7), (0, 6, 7, 2), (0, 4, 7, 6))
    return p, np.concatenate([np.stack([v[a], v[b], v[c], v[d]], axis=1) for a, b, c, d in kuhn])


def delaunay_ball(radius, n_shells=4, center=(0.0, 0.0, 0.0)):
    """A ball as the Delaunay tetrahedra of points on n_shells concentric spheres (and the centre): a polyhedron
    inscribed in the sphere, whose volume is low by an amount that falls with the square of the point spacing.
    Slivers (flat tetrahedra) that Delaunay leaves on the surface are dropped. Returns nodes and tetrahedra."""
    from scipy.spatial import Delaunay

    pts = [np.zeros((1, 3))]
    for s in range(1, n_shells + 1):
        r = radius * s / n_shells
        n = max(12, round(4.4 * np.pi * s**2))  # spacing about radius / n_shells
        k = np.arange(n) + 0.5
        ph, th = np.arccos(1.0 - 2.0 * k / n), np.pi * (1.0 + 5.0**0.5) * k
        pts.append(r * np.column_stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]))
    p = np.vstack(pts)
    t = Delaunay(p).simplices
    d = p[t[:, 1:]] - p[t[:, [0]]]
    vol = np.abs(np.linalg.det(d)) / 6.0
    edge = np.max(np.linalg.norm(p[t][:, :, None, :] - p[t][:, None, :, :], axis=3), axis=(1, 2))
    t = t[vol > 1e-3 * edge**3]
    return p + np.asarray(center, float), t
