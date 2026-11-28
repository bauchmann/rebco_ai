"""Meshes of cables for the 3D sheet model: tapes wound helically on a round or oblong core, striated into
filaments, one period of the cable with a seam.

Tape k is the isometric wrapping of a flat strip (s along the tape, u across) onto a cylinder whose cross-section
is a circle of radius R or a stadium (two half circles joined by flats of length ``flat``):

    unrolled   xi = xi_k + s sin(alpha) + u cos(alpha),   z = s cos(alpha) - u sin(alpha),   tan(alpha) = perimeter / pitch
    3D         (x, y)(xi) on the perimeter, z

After S_p = sqrt(pitch^2 + perimeter^2) along the tape it is back at the same place on the perimeter, one pitch
further along z. The mesh covers ``npitch`` pitches; its nodes at the end are identified with those at the start
(a seam), so that with ``linalg.hmat_point.periodic_images(info["period"], K, axis=2)`` the model is the endless
cable. Each tape is then a sheet with two edges: one is its rim (T = 0), the other a terminal whose value is the
tape's transport current (zero unless driven).

Across a tape: filaments and grooves, each with its own node lines. Regions: 0 the filaments, 1 the grooves (give
the grooves an ohmic law for a copper-plated striated tape, or the filaments' law for a tape that is not
striated). Bridges: stretches along the tape where the groove triangles belong to region 0.

Several layers in one cell: ``helical_layers``. Tapes joined at the cable's ends (one voltage per period, the
current shared between them): ``parallel=`` there, or ``mesh.joined(...)``.

Ported from ``striation/cable_mesh.py`` of the research code (same node and triangle numbering); the layers from
``cable_layers.py`` and the mesh part of ``corcN.py``.
"""

import numpy as np

from .mesh import SurfaceMesh, join_meshes

__all__ = ["crossover_length", "helical_layers", "helical_tapes", "ribbon_strands", "roebel_cable", "roebel_paths", "stack_cable", "stadium"]


def stadium(xi, R, flat):
    """Perimeter coordinate xi -> points (n, 2) and unit tangents (n, 2) on a stadium (flat = 0: a circle,
    xi = R x angle). Starts at (flat / 2 + R, 0) and runs counter-clockwise."""
    Pm = 2 * np.pi * R + 2 * flat
    q = np.mod(xi, Pm)
    a, h = 0.5 * np.pi * R, flat / 2
    xy, tg = np.zeros((len(q), 2)), np.zeros((len(q), 2))
    pieces = [(0.0, a, "arc", (h, 0.0), 0.0), (a, a + flat, "lin", (h, R), (-1.0, 0.0)),
              (a + flat, 3 * a + flat, "arc", (-h, 0.0), 0.5 * np.pi), (3 * a + flat, 3 * a + 2 * flat, "lin", (-h, -R), (1.0, 0.0)),
              (3 * a + 2 * flat, Pm + 1e-12, "arc", (h, 0.0), 1.5 * np.pi)]  # fmt: skip
    for s0, s1, kind, c, d in pieces:
        m = (q >= s0) & (q < s1)
        if kind == "arc":
            ang = d + (q[m] - s0) / R
            xy[m] = np.column_stack([c[0] + R * np.cos(ang), c[1] + R * np.sin(ang)])
            tg[m] = np.column_stack([-np.sin(ang), np.cos(ang)])
        else:
            xy[m] = np.column_stack([c[0] + d[0] * (q[m] - s0), c[1] + d[1] * (q[m] - s0)])
            tg[m] = d
    return xy, tg


def _sgrid(S, ns, extra=(), snap=0.3):
    """ns equal cells along the tape, with the ends of the bridges as nodes (a base node closer to one than
    ``snap`` of a cell gives way to it)."""
    base = np.linspace(0.0, S, ns + 1)
    if len(extra) == 0:
        return base
    pts = np.sort(np.concatenate([base, np.asarray(extra, float) % S, [0.0, S]]))
    ds = S / ns
    keep = [pts[0]]
    for x in pts[1:]:
        if x - keep[-1] > snap * ds:
            keep.append(x)
        elif any(abs(x - e % S) < 1e-12 for e in extra):
            keep[-1] = x
    keep[-1], keep[0] = S, 0.0
    return np.array(keep)


def helical_tapes(R, pitch, ntape, nfil, wf, wg, cf=6, cg=1, ns=48, npitch=1, bridges=None, phase0=0.0, flat=0.0, helicity=1):
    """ntape tapes on a core of radius R (lengths in metres), one turn per ``pitch`` along z. Each tape: nfil
    filaments of width wf separated by grooves of width wg, cf and cg elements across each; ns elements along
    the tape per pitch. bridges: None, or per tape a list of (s_start, length) along the tape. helicity -1:
    the mirror image (y -> -y) with the triangles turned over, so that the normals still point outwards.
    Returns the mesh (regions 0: filaments and bridges, 1: grooves) and info: period (along z), tape_of_tri,
    direction (unit vector along the tape per triangle), alpha_deg, tape_width, strand_length (per pitch)."""
    Pm = 2 * np.pi * R + 2 * flat
    Sp = float(np.hypot(pitch, Pm))
    sa, ca = Pm / Sp, pitch / Sp
    W = nfil * wf + (nfil - 1) * wg
    us, mats, u0 = [], [], -W / 2
    for m in range(nfil):
        us.append(np.linspace(u0, u0 + wf, cf + 1)[:-1])
        mats += [0] * cf
        u0 += wf
        if m < nfil - 1:
            us.append(np.linspace(u0, u0 + wg, cg + 1)[:-1])
            mats += [1] * cg
            u0 += wg
    un, colmat = np.concatenate([*us, [W / 2]]), np.array(mats)
    Nu, S = len(un), npitch * Sp
    nodes, tris, region, tape_of_tri, xis, merge = [], [], [], [], [], []
    ng = 0
    for k in range(ntape):
        br = [] if bridges is None else bridges[k]
        se = _sgrid(S, ns * npitch, [e for s0, ln in br for e in (s0, s0 + ln)])
        Ns = len(se) - 1
        if Ns % 2 and not br:
            # (with bridges the count is what their ends make it; an odd one leaves two rows of cells with the same
            # diagonals at the seam, which is a valid mesh: the research code's, and 0.45.0 refused it)
            raise ValueError("an odd number of cells along a tape: the alternating diagonals do not close at the seam")
        Sg, Ug = np.meshgrid(se, un, indexing="ij")
        xi = phase0 * R + Pm * k / ntape + Sg * sa + Ug * ca
        z = Sg * ca - Ug * sa
        xy, _ = stadium(xi.ravel(), R, flat)
        nodes.append(np.column_stack([xy, z.ravel()]))
        xis.append(xi.ravel())
        idx = lambda i, j, ng=ng: ng + j * Nu + i
        smid = 0.5 * (se[1:] + se[:-1])
        inbr = np.zeros(Ns, bool)
        for s0, ln in br:
            a0 = s0 % S
            inbr |= ((smid >= a0) & (smid <= a0 + ln)) | ((smid + S >= a0) & (smid + S <= a0 + ln))
        for j in range(Ns):
            for i in range(Nu - 1):
                a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
                tris += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
                region += [0 if inbr[j] else int(colmat[i])] * 2
                tape_of_tri += [k, k]
        merge += [[idx(i, Ns), idx(i, 0)] for i in range(Nu)]
        ng += (Ns + 1) * Nu
    nodes, tris = np.vstack(nodes), np.array(tris)
    _, tp = stadium(np.concatenate(xis)[tris].mean(axis=1), R, flat)
    direction = np.column_stack([tp * sa, np.full(len(tp), ca)])
    if helicity < 0:
        nodes[:, 1] *= -1.0
        tris = tris[:, [0, 2, 1]]
        direction[:, 1] *= -1.0
    mesh = SurfaceMesh(nodes, tris, np.array(region), merge=np.array(merge))
    info = dict(period=npitch * pitch, tape_of_tri=np.array(tape_of_tri), direction=direction, helicity=1 if helicity >= 0 else -1,
                alpha_deg=float(np.degrees(np.arctan2(sa, ca))), tape_width=W, strand_length=Sp, perimeter=Pm, nodes_across=Nu)  # fmt: skip
    return mesh, info


def helical_layers(R, pitch, counts, nfil, wf, wg, dr=1e-4, phase=0.37, alternate=True, parallel=None, **kw):
    """Several layers of helical tapes in ONE periodic cell: layer i has counts[i] tapes on the radius
    R + i dr (an oblong core's half circles grow, its flats keep their length), wound with the first layer's
    pitch, so that all share the period and the image set; the lay angle steepens outwards. alternate: the
    helicity changes sign from layer to layer. phase: the angle (rad) by which each layer is turned against
    the one below. The layers interact through the full inductance of the model (no shell approximation).
    parallel: as ``SurfaceMesh`` ("all": every tape joined to every other at the cable's ends; or groups of
    tape numbers). kw: cf, cg, ns, npitch, flat as ``helical_tapes``.
    Returns the mesh and info: period, tape_of_tri (tapes numbered layer by layer, inside out), layer_of_tri,
    direction, layers (per layer its radius, tapes, helicity, alpha_deg, triangles).
    The research code's ``cable_layers.build_layers`` without its cable's dimensions."""
    parts, tape, layer, direction, layers = [], [], [], [], []
    ntape = 0
    for i, n in enumerate(counts):
        h = -1 if alternate and i % 2 else 1
        m, inf = helical_tapes(R + i * dr, pitch, int(n), nfil, wf, wg, phase0=phase * i, helicity=h, **kw)
        parts.append(m)
        tape.append(inf["tape_of_tri"] + ntape)
        layer.append(np.full(m.Ne, i))
        direction.append(inf["direction"])
        layers.append(dict(R=R + i * dr, tapes=int(n), helicity=h, alpha_deg=inf["alpha_deg"], triangles=m.Ne))
        ntape += int(n)
    mesh = join_meshes(parts)
    if parallel is not None:
        mesh = mesh.joined(parallel)
    return mesh, dict(period=inf["period"], tape_of_tri=np.concatenate(tape), layer_of_tri=np.concatenate(layer), direction=np.vstack(direction),
                      layers=layers, tape_width=inf["tape_width"], nodes_across=inf["nodes_across"])  # fmt: skip


# ------------------------------------------------------------------------------------------- flat strands
def ribbon_strands(z, X, Y, w, nu=12, XL=None, XR=None, parallel=None):
    """N flat strands (ribbons) that run along z, one period with a seam. z (nz + 1,): the stations along the
    cable, the last one the period. X, Y (N, nz + 1): each strand's centre line across the width (x) and along
    the stacking direction (y, the strands' normal); w: width; nu: elements across. XL, XR (N, nz + 1): the
    strands' left and right edges instead of X and w (strands whose width varies: cut-outs).
    Returns the mesh (region = strand number; every strand a rim and a terminal) and info: period, tape_of_tri,
    direction (unit vector ALONG each strand per triangle: not z where a strand moves sideways, which is what
    a critical current or a signed field angle must use), nodes_across.
    parallel: as ``SurfaceMesh`` ("all": the strands joined at the cable's ends).
    Ported from ``striation/roebel_mesh.py`` (``ribbon_strands``, ``ribbon_strands_var``, ``ribbon_tdir``; the
    same nodes and triangles)."""
    z = np.asarray(z, float)
    Y = np.atleast_2d(np.asarray(Y, float))
    if XL is None:
        X = np.atleast_2d(np.asarray(X, float))
        XL, XR = X - 0.5 * w, X + 0.5 * w
    XL, XR = np.atleast_2d(np.asarray(XL, float)), np.atleast_2d(np.asarray(XR, float))
    N, nzp = XL.shape
    nz, Nu = nzp - 1, nu + 1
    if nz % 2:
        raise ValueError("an odd number of cells along the strands: the alternating diagonals do not close at the seam")
    u = np.linspace(0.0, 1.0, Nu)
    nodes, tris, merge = [], [], []
    for k in range(N):
        ng = k * nzp * Nu
        Xk = XL[k][:, None] + (XR[k] - XL[k])[:, None] * u[None, :]
        nodes.append(np.stack([Xk, np.repeat(Y[k][:, None], Nu, 1), np.repeat(z[:, None], Nu, 1)], -1).reshape(-1, 3))
        j, i = np.meshgrid(np.arange(nz), np.arange(nu), indexing="ij")
        a, b, c, d = (ng + j * Nu + i).ravel(), (ng + j * Nu + i + 1).ravel(), (ng + (j + 1) * Nu + i + 1).ravel(), (ng + (j + 1) * Nu + i).ravel()
        even = ((i + j) % 2 == 0).ravel()
        t1 = np.where(even[:, None], np.column_stack([a, b, c]), np.column_stack([a, b, d]))
        t2 = np.where(even[:, None], np.column_stack([a, c, d]), np.column_stack([b, c, d]))
        tris.append(np.stack([t1, t2], axis=1).reshape(-1, 3))
        merge += [[ng + nz * Nu + q, ng + q] for q in range(Nu)]
    nodes, tris = np.vstack(nodes), np.vstack(tris)
    tape = np.repeat(np.arange(N), 2 * nz * nu)
    mesh = SurfaceMesh(nodes, tris, tape, merge=np.array(merge), parallel=parallel)
    # the direction along each strand: dP/dj at fixed i (central differences, wrapped by one period at the ends)
    L = float(z[-1] - z[0])
    P = nodes.reshape(N, nzp, Nu, 3)
    T = np.empty_like(P)
    T[:, 1:nz] = P[:, 2:nzp] - P[:, 0 : nz - 1]
    T[:, 0] = P[:, 1] - P[:, nz - 1] + L * np.array([0.0, 0.0, 1.0])
    T[:, nz] = T[:, 0]
    Tt = T.reshape(-1, 3)[tris].mean(axis=1)
    Tt -= np.einsum("ek,ek->e", Tt, mesh.n)[:, None] * mesh.n
    return mesh, dict(period=L, tape_of_tri=tape, direction=Tt / np.linalg.norm(Tt, axis=1)[:, None], nodes_across=Nu)


def stack_cable(N, w, d, L, nz=48, nu=12, parallel=None):
    """N straight tapes of width w stacked d apart (along y), one period L of the endless stack."""
    z = np.linspace(0.0, L, nz + 1)
    return ribbon_strands(z, np.zeros((N, nz + 1)), np.array([np.full(nz + 1, k * d) for k in range(N)]), w, nu, parallel=parallel)


def _smooth(t):  # 0..1 -> 0..1 with zero slope at both ends
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0.0, 1.0))


def crossover_length(w, g, r):
    """Length of the S-bend of two arcs of radius r that shifts a strand sideways by w + g."""
    D = w + g
    return 2.0 * float(np.sqrt(max(r * D - D * D / 4.0, 0.0)))


def roebel_paths(N=3, w=1.9, g=0.2, d=0.1, r=5.0, Lv=1.0, gap=0.5, ns_per_move=8):
    """Centre lines of the N strands of a Roebel cable: two columns of strands (centres at -+(w + g) / 2, levels
    d apart), each strand moving round the loop left column top -> bottom -> right column bottom -> top -> back.
    Odd N: one slot is empty, and one strand at a time moves into it; a move between the columns is a
    crossover (an S-bend of length ``crossover_length(w, g, r)``), a move within a column a settling step of
    length Lv; each crossover is followed by a clearance ``gap``. Even N: no slot is empty and every crossover
    event moves ALL strands one slot on: the bottom left strand drops a level below the cable and the top right
    one rises a level above it, the two cross, and the columns settle (2 Lv + crossover + gap per event).
    Returns z (stations), X, Y (N, nz + 1), the transposition length L, the moves (strand, from slot, to slot)
    and the loop of slots (column, level).
    Ported from ``striation/roebel_mesh.py`` (``roebel_paths``)."""
    Lc = crossover_length(w, g, r)
    H = N // 2 if N % 2 == 0 else (N + 1) // 2
    loop = [(0, lv) for lv in range(H - 1, -1, -1)] + [(1, lv) for lv in range(H)]
    xcol = lambda col: (-1 if col == 0 else 1) * (w + g) / 2
    if N % 2 == 0:
        Lstep = 2 * Lv + Lc + gap
        L = N * Lstep
        z = np.linspace(0.0, L, N * ns_per_move + 1)
        X, Y = np.zeros((N, len(z))), np.zeros((N, len(z)))
        moves = []
        for k in range(N):
            X[k], Y[k] = xcol(loop[k][0]), loop[k][1] * d
            for e in range(N):
                sl, nx = (k + e) % N, (k + e + 1) % N
                (c0, l0), (c1, l1) = loop[sl], loop[nx]
                za = e * Lstep + gap / 2
                zb, zc = za + Lv, za + Lv + Lc
                fa, fb, fc = _smooth((z - za) / Lv), _smooth((z - zb) / Lc), _smooth((z - zc) / Lv)
                y0, y1 = l0 * d, l1 * d
                if c0 != c1:  # across: at the bottom from left to right, at the top from right to left
                    yo = -d if c0 == 0 else H * d
                    Yk = np.where(z >= za, y0 + (yo - y0) * fa, Y[k])
                    Y[k] = np.where(z >= zc, yo + (y1 - yo) * fc, Yk)
                    X[k] = np.where(z >= zb, xcol(c0) + (xcol(c1) - xcol(c0)) * fb, X[k])
                    moves.append((k, sl, nx))
                else:  # settling within the column
                    Y[k] = np.where(z >= zc, y0 + (y1 - y0) * fc, Y[k])
        return z, X, Y, L, moves, loop
    S = len(loop)
    occ = list(range(N)) + [None] * (S - N)
    start = occ[:]
    moves = []
    while True:
        v = occ.index(None)
        src = (v - 1) % S  # the strand behind the empty slot moves into it
        moves.append((occ[src], src, v))
        occ[v], occ[src] = occ[src], None
        if occ == start or len(moves) > 200:
            break
    events, pend = [], []
    for mv in moves:
        if loop[mv[1]][0] != loop[mv[2]][0]:
            events.append((pend, mv))
            pend = []
        else:
            pend.append(mv)
    if pend:
        events[0] = (pend + events[0][0], events[0][1])
    Lstep = Lv + Lc + gap
    L = len(events) * Lstep
    pos = lambda sl: (xcol(loop[sl][0]), loop[sl][1] * d)
    z = np.linspace(0.0, L, len(events) * ns_per_move + 1)
    X, Y = np.zeros((N, len(z))), np.zeros((N, len(z)))
    seg = []
    for e, (verts, (k, a, b)) in enumerate(events):
        z0 = e * Lstep + gap / 2
        seg += [(kv, z0, z0 + Lv, pos(av), pos(bv)) for kv, av, bv in verts]
        seg.append((k, z0 + Lv, z0 + Lv + Lc, pos(a), pos(b)))
    for k in range(N):
        X[k], Y[k] = pos(start.index(k))
        for kk, z0, z1, p0, p1 in seg:
            if kk == k:
                f = _smooth((z - z0) / (z1 - z0))
                X[k] = np.where(z >= z0, p0[0] + (p1[0] - p0[0]) * f, X[k])
                Y[k] = np.where(z >= z0, p0[1] + (p1[1] - p0[1]) * f, Y[k])
    return z, X, Y, L, moves, loop


def roebel_cable(N=3, w=1.9, g=0.2, d=0.1, r=5.0, Lv=1.0, gap=0.5, ns_per_move=8, nu=12, parallel=None):
    """One transposition length of a Roebel cable of N strands (``roebel_paths``) as flat ribbons: the projected
    width of a strand stays w through a crossover. Lengths in metres. Returns the mesh and info as
    ``ribbon_strands``, with the paths (z, X, Y), the moves and the loop of slots."""
    z, X, Y, _, moves, loop = roebel_paths(N, w, g, d, r, Lv, gap, ns_per_move)
    mesh, info = ribbon_strands(z, X, Y, w, nu, parallel=parallel)
    info.update(z=z, X=X, Y=Y, moves=moves, loop=loop)
    return mesh, info
