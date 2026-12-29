"""Triangulated surfaces for the 3D stream-function solver.

A sheet carries the surface current density K = grad_s T x n (A/m), with T (A) a nodal stream function, linear on
each triangle. div K = 0 by construction; no current crosses a boundary edge if T is constant along it.

    boundary loops   every closed chain of boundary edges is one loop. T is constant on a loop: zero on the
                     first loop of each connected sheet (its rim) and ONE value on every further loop, the net
                     current that flows between the rim and that loop. A further loop is either
                       a hole      closed in space: its value is an unknown (the current circulating around
                                   the hole, driven by the flux through it), or
                       a terminal  closed only through a periodic seam (the second edge of an endless
                                   strip): the transport current I, which is prescribed, is T = -I on it.
                                   A POSITIVE current then runs along n x a, a pointing across the strip
                                   from the rim to the terminal: +y on ``rect_mesh``, towards +z along
                                   every strand of ``conductors.tape_cables`` (0.119.0, D58; T = +I and the other way
                                   up to 0.118.0).
    joined strands   ``parallel`` lists groups of terminals whose strands are joined at both ends of an
                     endless cable: they share the voltage per period, and only the sum of their currents is
                     prescribed. All but the last strand of a group get their current as an unknown (-T on
                     their second edge, with the opposite value added on the last strand's), and the last
                     strand's loop stays the terminal that carries the group's total. Nothing else changes:
                     the equation of such an unknown is the difference of two strands' voltages. (The research
                     code's ``surfT_pc.StrandProblem(connection="parallel")``.)
    periodic seams   ``merge`` identifies pairs of nodes (the two ends of one period): they share their value
                     of T, and the edges between them are interior. The images that make the period are the
                     model's business (``linalg.hmat_point.periodic_images``).
    open ends        ``open_ends`` marks boundary nodes where T is left free: current crosses the edge there
                     (the two ends of a strip that is fed from end to end), and the edge is an equipotential.
                     What remains of the rim falls into arcs: T is zero on the first and the others are
                     terminals, the current that passes between that arc and the first (T = -I, as above).
    regions          an integer per triangle, mapped to a sheet law by the model.

Ported from ``striation/surfT.py`` (``SurfaceMesh``, ``rect_mesh``); holes and terminals as loops with one
value each are new (the research code listed fixed nodes by hand).
"""

import numpy as np
import scipy.sparse as sp

__all__ = ["SurfaceMesh", "annulus_mesh", "graded_nodes", "rect_mesh"]


class SurfaceMesh:
    """nodes (N, 3) in metres, tris (M, 3). The orientation of each triangle defines its normal; neighbouring
    triangles of one sheet should be oriented alike (the generators here do that), or the sign of T means
    different things on the two sides of an edge."""

    def __init__(self, nodes, tris, region=None, merge=None, open_ends=None, parallel=None, tied=None):
        self.parallel = parallel
        # quadrilateral cells (docs/dev/QUAD_SHEETS.md): tied = (centres (k,), corners (k, 4)): node centres[i] is
        # no unknown, its value is the mean of its four corners' (the bilinear function's value at the cell's centre)
        if tied is None:
            self.tied, self.tied_corners = np.zeros(0, int), np.zeros((0, 4), int)
        else:
            self.tied, self.tied_corners = np.asarray(tied[0], int).reshape(-1), np.asarray(tied[1], int).reshape(-1, 4)
            if len(self.tied) != len(self.tied_corners) or np.isin(self.tied_corners, self.tied).any():
                raise ValueError("tied: one row of four corners per centre, and no centre among the corners")
        self.p = np.asarray(nodes, float)
        self.t = np.asarray(tris, int)
        self.merge = np.zeros((0, 2), int) if merge is None else np.asarray(merge, int).reshape(-1, 2)
        if callable(open_ends):
            open_ends = open_ends(self.p)
        self.open_ends = None if open_ends is None else np.asarray(open_ends, bool).reshape(-1)
        if self.p.ndim != 2 or self.p.shape[1] != 3 or self.t.ndim != 2 or self.t.shape[1] != 3:
            raise ValueError("SurfaceMesh needs nodes (N, 3) and triangles (M, 3)")
        P, T = self.p, self.t
        self.N, self.Ne = len(P), len(T)
        v0, v1, v2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        cr = np.cross(v1 - v0, v2 - v0)
        A2 = np.linalg.norm(cr, axis=1)
        if np.any(A2 <= 0.0):
            raise ValueError("degenerate triangles in the surface mesh")
        self.area = 0.5 * A2
        self.n = cr / A2[:, None]
        self.cent = (v0 + v1 + v2) / 3.0
        self.diam = np.max([np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1), np.linalg.norm(v0 - v2, axis=1)], axis=0)
        self.region = np.zeros(self.Ne, int) if region is None else np.asarray(region, int).reshape(-1)
        if self.region.shape != (self.Ne,):
            raise ValueError("region needs one integer per triangle")
        # grad phi_k = n x (opposite edge) / (2 A); basis currents w_k = grad phi_k x n
        G = np.zeros((self.Ne, 3, 3))
        for k, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
            G[:, k, :] = np.cross(self.n, P[T[:, b]] - P[T[:, a]]) / A2[:, None]
        self.G = G
        W = np.cross(G, self.n[:, None, :])
        rows = np.repeat(np.arange(self.Ne), 3)
        self.Gc = [sp.csr_matrix((G[:, :, c].ravel(), (rows, T.ravel())), shape=(self.Ne, self.N)) for c in range(3)]
        self.Wc = [sp.csr_matrix((W[:, :, c].ravel(), (rows, T.ravel())), shape=(self.Ne, self.N)) for c in range(3)]
        self._boundary()

    def _boundary(self):
        """Boundary edges (used by one triangle), their loops, and the map from unknowns to nodal values."""
        rep = np.arange(self.N)  # the node that stands for each node: itself, or its master across a seam
        for slave, master in self.merge:
            rep[slave] = master
        for _ in range(8):
            rep = rep[rep]
        self.rep = rep
        T = rep[self.t]
        Eo = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])  # oriented as in their triangles
        Go = np.vstack([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]])  # the same edges by their own nodes
        E = np.sort(Eo, axis=1)
        Eu, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
        if np.any(cnt > 2):
            raise ValueError("an edge belongs to more than two triangles: sheets that meet in a line are not one surface")
        on_b = cnt[inv.ravel()] == 1
        bedges = Eu[cnt == 1]
        self.bedges = bedges
        self.bedges_oriented = Go[on_b]  # geometric nodes, the sheet on the left
        self._bedges_rep = Eo[on_b]
        self.bnodes = np.nonzero(np.isin(rep, np.unique(bedges)))[0]
        # loops: connected components of the boundary-edge graph
        nb_of = {}
        for a, b in bedges:
            nb_of.setdefault(int(a), []).append(int(b))
            nb_of.setdefault(int(b), []).append(int(a))
        seen, loops = set(), []
        for start in sorted(nb_of):
            if start in seen:
                continue
            comp, stack = [], [start]
            seen.add(start)
            while stack:
                u = stack.pop()
                comp.append(u)
                for w in nb_of[u]:
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
            loops.append(np.array(sorted(comp)))
        # sheets: connected components of the triangles (through shared nodes, seams included)
        parent = np.arange(self.N)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b, c in T:
            ra, rb, rc = find(a), find(b), find(c)
            parent[rb] = ra
            parent[rc] = ra
        root = np.array([find(i) for i in rep])
        _, self.sheet_of_node = np.unique(root, return_inverse=True)
        self.n_sheets = int(self.sheet_of_node.max()) + 1 if self.N else 0
        # a loop that does not close in space closes through a seam: sum its edge vectors
        loop_of = {}
        for k, lp in enumerate(loops):
            for i in lp:
                loop_of[int(i)] = k
        gap = np.zeros((len(loops), 3))
        for (a, b), (ra, _) in zip(self.bedges_oriented, self._bedges_rep, strict=True):
            gap[loop_of[int(ra)]] += self.p[b] - self.p[a]
        scale = float(np.ptp(self.p, axis=0).max())
        open_loop = np.linalg.norm(gap, axis=1) > 1e-9 * scale
        # the rim of each sheet: its boundary loop of largest extent (the first of equals); then holes and terminals
        by_sheet = {}
        for k, lp in enumerate(loops):
            by_sheet.setdefault(int(self.sheet_of_node[lp[0]]), []).append(k)
        self.rims, self.holes, self.terminals, self._rim_open = [], [], [], []
        freed = np.zeros(0, int)
        for s in sorted(by_sheet):
            ks = sorted(by_sheet[s], key=lambda k: (-round(float(np.ptp(self.p[np.isin(rep, loops[k])], axis=0).max()) / scale, 9), int(loops[k][0])))
            rim = loops[ks[0]]
            arcs = [rim]
            if self.open_ends is not None and np.any(self.open_ends[rim]):
                # nodes of an open end, less its two corners (a node with a closed neighbour along the rim keeps
                # the value of that side); the closed rest of the rim falls into arcs
                # (an edge of the rim is open if both its nodes are marked)
                inside = np.array([i for i in rim if self.open_ends[i] and all(self.open_ends[w] for w in nb_of[int(i)])], int)
                closed = {int(i) for i in rim} - {int(i) for i in inside}
                seen_a, arcs = set(), []
                for start in sorted(closed):
                    if start in seen_a:
                        continue
                    comp, stack = [], [start]
                    seen_a.add(start)
                    while stack:
                        u = stack.pop()
                        comp.append(u)
                        for w in nb_of[u]:
                            if w in closed and w not in seen_a and not (self.open_ends[u] and self.open_ends[w]):
                                seen_a.add(w)
                                stack.append(w)
                    arcs.append(np.array(sorted(comp)))
                if len(arcs) < 2:
                    raise ValueError("open_ends: the rim of a sheet must fall into at least two arcs (one end alone lets no current through)")
                freed = np.concatenate([freed, inside])
            self.rims.append(arcs[0])
            self._rim_open.append(bool(open_loop[ks[0]]) or len(arcs) > 1)
            self.terminals += arcs[1:]
            for k in ks[1:]:
                (self.terminals if open_loop[k] else self.holes).append(loops[k])
        self.open_nodes = freed  # boundary nodes whose T is an unknown
        interior = np.union1d(np.setdiff1d(np.unique(rep), np.unique(bedges)), freed)
        if len(self.tied):
            if np.isin(self.tied, np.unique(bedges)).any() or np.any(rep[self.tied] != self.tied):
                raise ValueError("tied: a cell's centre lies on the boundary or on a seam")
            interior = np.setdiff1d(interior, self.tied)
        self.interior = interior
        # strands: every loop that carries a net current. Joined ones (``parallel``) share a voltage: the current
        # of each but the last of a group is an unknown, the last one's loop is the group's terminal
        self.strands = list(self.terminals)
        # the period of an endless mesh: the vector a loop that closes through a seam fails to close by (all alike, or None)
        gp = gap[open_loop]
        self.period = None if not len(gp) or np.any(np.linalg.norm(np.cross(gp, gp[0]), axis=1) > 1e-9 * scale * np.linalg.norm(gp[0])) else gp[0] * np.sign(gp[0][np.argmax(np.abs(gp[0]))])
        groups = self._parallel_groups(len(self.strands))
        last_of = {k: g[-1] for g in groups for k in g[:-1]}
        self.shared = sorted(last_of)  # the strands whose current is an unknown
        kept = [k for k in range(len(self.strands)) if k not in last_of]
        self.terminal_strands = [next((list(g) for g in groups if g[-1] == k), [k]) for k in kept]  # the strands each terminal's current is shared between
        self.terminals = [self.strands[k] for k in kept]
        self.n_int, self.n_holes, self.n_shared, self.n_terminals = len(interior), len(self.holes), len(self.shared), len(kept)
        self.nfree = self.n_int + self.n_holes + self.n_shared  # the unknowns
        self.ndof = self.nfree + self.n_terminals  # with the prescribed terminal values behind them
        rr, cc, vv = [interior], [np.arange(self.n_int)], [np.ones(self.n_int)]
        for k, lp in enumerate(self.holes):
            rr, cc, vv = [*rr, lp], [*cc, np.full(len(lp), self.n_int + k)], [*vv, np.ones(len(lp))]
        for j, k in enumerate(self.shared):
            lp, last = self.strands[k], self.strands[last_of[k]]
            c = self.n_int + self.n_holes + j
            rr, cc, vv = [*rr, lp, last], [*cc, np.full(len(lp), c), np.full(len(last), c)], [*vv, -np.ones(len(lp)), np.ones(len(last))]
        # A strand's current I is T = -I on its loop (0.119.0, D58): with K = grad T x n a POSITIVE current then runs
        # along n x a, a pointing across the strand from its rim to its loop, which is +y on ``rect_mesh`` and along
        # ``direction`` (towards +z) on every cable of ``conductors.tape_cables``. Until 0.118.0 T = +I: the other way.
        for j, lp in enumerate(self.terminals):
            rr, cc, vv = [*rr, lp], [*cc, np.full(len(lp), self.nfree + j)], [*vv, -np.ones(len(lp))]
        Qrep = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr).astype(int), np.concatenate(cc).astype(int))), shape=(self.N, self.ndof))
        self.Q = self.tie_rows(Qrep[rep].tocsr())  # T_nodes = Q x
        self.Qstrand = -Qrep[[int(lp[0]) for lp in self.strands]].tocsr() if self.strands else sp.csr_matrix((0, self.ndof))  # strand currents = Qstrand x

    def tie_rows(self, A):
        """A map from unknowns to nodal values (rows: the mesh's nodes first) with the rows of the tied centres
        replaced by the mean of their corners' rows."""
        if not len(self.tied):
            return A
        k, N = len(self.tied), A.shape[0]
        S = sp.csr_matrix((np.full(4 * k, 0.25), (np.repeat(self.tied, 4), self.tied_corners.ravel())), shape=(N, N))
        keep = np.ones(N)
        keep[self.tied] = 0.0
        return (sp.diags(keep) @ A + S @ A).tocsr()

    def _parallel_groups(self, n):
        par = self.parallel
        if par is None or n == 0:
            return []
        groups = [list(range(n))] if isinstance(par, str) and par == "all" else [[int(k) for k in g] for g in par]
        flat = [k for g in groups for k in g]
        if len(set(flat)) != len(flat) or any(k < 0 or k >= n for k in flat):
            raise ValueError(f"parallel: groups of distinct terminal numbers below {n} (the strands in the order of mesh.strands)")
        return [g for g in groups if len(g) > 1]

    def joined(self, parallel="all"):
        """The same mesh with strands joined at the ends of the cable: ``parallel`` = "all", or groups of
        strand numbers [[0, 1, 2], [3, 4]] (in the order of ``strands``, which is the order of ``terminals`` of
        the mesh without joints)."""
        return SurfaceMesh(self.p, self.t, self.region, merge=self.merge, open_ends=self.open_ends, parallel=parallel)

    def grad(self, T):
        """grad_s T per triangle (Ne, 3); |grad T| = |K|."""
        return np.stack([Gc @ T for Gc in self.Gc], axis=1)

    def current_density(self, T):
        """K = grad_s T x n per triangle (A/m)."""
        return np.cross(self.grad(T), self.n)

    def info(self):
        return dict(nodes=self.N, triangles=self.Ne, sheets=self.n_sheets, holes=self.n_holes, terminals=self.n_terminals, unknowns=self.nfree,
                    strands=len(self.strands), strands_joined=[list(g) for g in self.terminal_strands if len(g) > 1],
                    seam_node_pairs=len(self.merge), area_m2=float(self.area.sum()),
                    edge_min_m=float(np.min(self.diam)), edge_max_m=float(np.max(self.diam)), regions=[int(r) for r in np.unique(self.region)])  # fmt: skip


def rect_mesh(xe, ye, transform=None, region=None, periodic=False, open_ends=False, cells="tri"):
    """Structured triangulation of the rectangle with node coordinates xe (across) and ye (along) in the plane
    z = 0, diagonals alternating so that the mesh has no preferred direction. ``region``: per x-column (len(xe)-1)
    or per cell (len(ye)-1, len(xe)-1). ``transform``: a function (N, 3) -> (N, 3) applied to the nodes (bending
    the sheet). Nodes are numbered j * len(xe) + i.
    periodic=True: one period of an endless strip along y. The nodes at the last y are identified with those at
    the first (a seam), so the two long edges are separate loops: x = xe[0] is the rim, x = xe[-1] the terminal
    of the transport current, positive towards +y. The number of cells along y must be even (the diagonals alternate).
    open_ends=True: a strip fed from end to end. The edges at the first and the last y let the current through
    (T is free there and each is an equipotential); x = xe[0] is the rim and x = xe[-1] the terminal, as on the
    endless strip, with no psi and no V needed: a third of the unknowns of two electrodes.
    cells="quad": quadrilateral cells (docs/dev/QUAD_SHEETS.md): the stream function is bilinear on each cell.
    For the integrals a cell is four triangles about its centre (the centres are nodes after all others, no
    unknowns: ``SurfaceMesh(tied=)``), so the mesh has four triangles per cell, in the cells' order. Same
    unknowns as "tri". Better where the current is smooth, worse where it turns sharply inside a cell
    (KNOWN_ISSUES 0.111.0)."""
    if cells not in ("tri", "quad"):
        raise ValueError('rect_mesh: cells is "tri" or "quad"')
    xe, ye = np.asarray(xe, float), np.asarray(ye, float)
    Nx, Ny = len(xe) - 1, len(ye) - 1
    X, Y = np.meshgrid(xe, ye)
    nodes = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    idx = lambda i, j: j * (Nx + 1) + i
    reg = None if region is None else np.asarray(region, int)
    tris, mat, centres, corners = [], [], [], []
    for j in range(Ny):
        for i in range(Nx):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            if cells == "quad":
                m_ = len(nodes) + len(centres)
                centres.append(m_)
                corners.append((a, b, c, d))
                tris += [(a, b, m_), (b, c, m_), (c, d, m_), (d, a, m_)]
            else:
                tris += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
            if reg is not None:
                mat += [reg[j, i] if reg.ndim == 2 else reg[i]] * (4 if cells == "quad" else 2)
    if transform is not None:
        nodes = transform(nodes)
    tied = None
    if cells == "quad":  # the centres after the transform: the mean of the corners in space
        tied = (np.array(centres), np.array(corners))
        nodes = np.vstack([nodes, nodes[tied[1]].mean(axis=1)])
    merge = None
    if periodic:
        if Ny % 2:
            raise ValueError("a periodic strip needs an even number of cells along y")
        merge = np.array([[idx(i, Ny), idx(i, 0)] for i in range(Nx + 1)])
    ends = None
    if open_ends:
        if periodic:
            raise ValueError("a strip is periodic or has open ends, not both")
        ends = np.zeros(len(nodes), bool)
        ends[[idx(i, j) for j in (0, Ny) for i in range(Nx + 1)]] = True
    if ends is not None and cells == "quad":
        ends = np.concatenate([ends, np.zeros(len(centres), bool)])
    return SurfaceMesh(nodes, np.array(tris), None if reg is None else np.array(mat), merge=merge, open_ends=ends, tied=tied)


def graded_nodes(length, h_end, ratio=1.6, h_max=None):
    """Node positions from 0 to ``length`` for a tape meshed with long elements: cells of h_end at both ends (where
    the current turns round: a tape's width over 16, say), growing by ``ratio`` per cell towards the middle up to
    h_max (default: no limit), the middle filled with equal cells no longer than the largest graded one allows.
    An even number of cells. The elements in the middle may be hundreds of times longer than wide: give the model
    ``pair_rule="extruded"`` then."""
    steps, h, used = [], float(h_end), 0.0
    cap = float("inf") if h_max is None else float(h_max)
    while used + h < 0.5 * length and h <= cap * (1 + 1e-12):
        steps.append(h)
        used += h
        h *= ratio
    rest = length - 2.0 * used
    top = min(cap, steps[-1] * ratio if steps else rest)
    n_mid = max(2, int(np.ceil(rest / top - 1e-9)))
    n_mid += n_mid % 2
    left = np.concatenate([[0.0], np.cumsum(steps)])
    mid = left[-1] + rest * np.arange(1, n_mid) / n_mid
    return np.concatenate([left, mid, (length - left)[::-1]])


def join_meshes(parts, regions=None):
    """One mesh from several: the nodes and triangles of ``parts`` (SurfaceMesh) one after the other, seams
    kept, nothing merged between the parts (they stay separate sheets; coupling between them is by the
    inductance and by ``contacts``). regions: None keeps each part's own region numbers; "part" gives the
    triangles of part k the region k; "offset" keeps each part's regions apart (its own numbers, counted on from
    the largest of the parts before); or a list with one region number per part."""
    off = np.cumsum([0] + [m.N for m in parts])
    if regions is None:
        reg = np.concatenate([m.region for m in parts])
    elif isinstance(regions, str) and regions == "offset":
        start = np.cumsum([0] + [int(m.region.max()) + 1 for m in parts])
        reg = np.concatenate([m.region + o for m, o in zip(parts, start, strict=False)])
    else:
        ids = range(len(parts)) if isinstance(regions, str) and regions == "part" else regions
        reg = np.concatenate([np.full(m.Ne, int(r)) for m, r in zip(parts, ids, strict=True)])
    merge = [m.merge + o for m, o in zip(parts, off, strict=False) if len(m.merge)]
    ends = np.concatenate([np.zeros(m.N, bool) if m.open_ends is None else m.open_ends for m in parts]) if any(m.open_ends is not None for m in parts) else None
    tied = None
    if any(len(m.tied) for m in parts):
        tied = (np.concatenate([m.tied + o for m, o in zip(parts, off, strict=False)]), np.vstack([m.tied_corners + o for m, o in zip(parts, off, strict=False)]))
    return SurfaceMesh(np.vstack([m.p for m in parts]), np.vstack([m.t + o for m, o in zip(parts, off, strict=False)]), reg,
                       merge=np.vstack(merge) if merge else None, open_ends=ends, tied=tied)  # fmt: skip


def annulus_mesh(r_in, r_out, nr=8, nt=48, grade=0.0):
    """Flat ring r_in <= r <= r_out in the plane z = 0, normal +z: nr rings of elements, nt around. ``grade``
    in [0, 1) refines towards both rims, as ``em2d.Sheet`` does. Its inner rim is a hole."""
    s = np.linspace(-1.0, 1.0, nr + 1)
    u = 0.5 * ((1.0 - grade) * s + grade * np.sin(0.5 * np.pi * s) + 1.0)
    r = r_in + u * (r_out - r_in)
    th = 2.0 * np.pi * np.arange(nt) / nt
    nodes = np.array([[rr * np.cos(a), rr * np.sin(a), 0.0] for rr in r for a in th])
    idx = lambda i, j: i * nt + (j % nt)
    tris = []
    for i in range(nr):
        for j in range(nt):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    return SurfaceMesh(nodes, np.array(tris))
