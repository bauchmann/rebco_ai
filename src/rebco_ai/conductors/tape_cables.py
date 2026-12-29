"""Meshes of cables for the 3D sheet model: tapes wound helically on a round or oblong core, striated into
filaments, one period of the cable with a seam.

Tape k is the isometric wrapping of a flat strip (s along the tape, u across) onto a cylinder whose cross-section
is a circle of radius R or a stadium (two half circles joined by flats of length ``flat``):

    unrolled   xi = xi_k + s sin(alpha) + u cos(alpha),   z = s cos(alpha) - u sin(alpha),   tan(alpha) = perimeter / pitch
    3D         (x, y)(xi) on the perimeter, z

After S_p = sqrt(pitch^2 + perimeter^2) along the tape it is back at the same place on the perimeter, one pitch
further along z. The mesh covers ``npitch`` pitches; its nodes at the end are identified with those at the start
(a seam), so that with ``linalg.hmat_point.periodic_images(info["period"], K, axis=2)`` the model is the endless
cable. Each tape is then a sheet with two edges: one is its rim (T = 0), the other the terminal of the tape's
transport current (zero unless driven; positive towards +z in every generator of this module, 0.119.0).

Across a tape: filaments and grooves, each with its own node lines. Regions: 0 the filaments, 1 the grooves (give
the grooves an ohmic law for a copper-plated striated tape, or the filaments' law for a tape that is not
striated). Bridges: stretches along the tape where the groove triangles belong to region 0.

Several layers in one cell: ``helical_layers``. Tapes joined at the cable's ends (one voltage per period, the
current shared between them): ``parallel=`` there, or ``mesh.joined(...)``.

Ported from ``striation/cable_mesh.py`` of the research code (same node and triangle numbering); the layers from
``cable_layers.py`` and the mesh part of ``corcN.py``.
"""

import numpy as np

from ..em3d.mesh import SurfaceMesh, join_meshes

__all__ = ["T2", "Helical", "MeanderPair", "Roebel", "Stack", "TapeCable", "crossover_length", "facing_pairs", "helical_layers", "helical_tapes", "meander_pair",
           "meander_tape", "ribbon_strands", "roebel_cable", "roebel_paths", "stack_cable", "stadium", "t2_cable", "t2_paths"]  # fmt: skip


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


def helical_tapes(R, pitch, ntape, nfil, wf, wg, cf=6, cg=1, ns=48, npitch=1, bridges=None, phase0=0.0, flat=0.0, helicity=1, regions="material", columns=None):
    """ntape tapes on a core of radius R (lengths in metres), one turn per ``pitch`` along z. Each tape: nfil
    filaments of width wf separated by grooves of width wg, cf and cg elements across each; ns elements along
    the tape per pitch. bridges: None, or per tape a list of (s_start, length) along the tape. helicity -1:
    the mirror image (y -> -y), its nodes numbered from the other edge of the tape so that the normals still point
    outwards and a strand current of one sign runs the same way along z in both hands (0.118.0). The sign: a POSITIVE
    strand current runs ALONG ``direction``, towards +z (0.119.0, D58; the other way up to 0.118.0 and in the research code).
    regions: "material" (0: filaments and bridges, 1: grooves, the same for every tape) or "tape" (tape k has the
    regions 2 k and 2 k + 1): a contact is between two REGIONS, so a contact between two tapes needs the second
    (``contacts=[dict(regions=(2 * i + a, 2 * j + b), ...) for a in (0, 1) for b in (0, 1)]``), and every region its law.
    Returns the mesh (regions 0: filaments and bridges, 1: grooves) and info: period (along z), tape_of_tri,
    direction (unit vector along the tape per triangle), alpha_deg, tape_width, strand_length (per pitch), and per
    triangle where it sits across its tape: across (the middle of its column, from -W / 2 to W / 2),
    across_width (the column's width) and station (a number per tape and row of cells along it: the triangles
    with one station lie side by side across one tape).
    columns: for a tape of ONE material (nfil=1, the macro mesh of ``em3d.striated``), the boundaries of its
    columns across, increasing from -wf / 2 to wf / 2, in place of cf equal ones: for columns that are narrow at
    the tape's edges (``striated.edge_columns``)."""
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
    if columns is not None:
        un = np.asarray(columns, float)
        if nfil != 1 or un.ndim != 1 or len(un) < 2 or np.any(np.diff(un) <= 0.0) or abs(un[0] + W / 2) > 1e-9 * W or abs(un[-1] - W / 2) > 1e-9 * W:
            raise ValueError("helical_tapes: columns= needs nfil=1 and increasing boundaries from -wf / 2 to wf / 2")
        colmat = np.zeros(len(un) - 1, int)
    if helicity < 0:
        # The mirror image turns the triangles over. Numbering the nodes across the tape from the OTHER edge turns
        # them back, so that the normals point outwards, and it moves the rim (the edge where T = 0: the loop with
        # the lowest node number) to the other edge with them: a positive strand current then runs the same way
        # along z in both hands. Up to 0.117.2 the triangles' corners were swapped instead, which kept the rim and
        # reversed the current: joined layers of opposite hand carried no net current (KNOWN_ISSUES 0.118.0).
        un, colmat = un[::-1], colmat[::-1]
    Nu, S = len(un), npitch * Sp
    nodes, tris, region, tape_of_tri, xis, merge = [], [], [], [], [], []
    across, across_width, station = [], [], []
    ng, nst = 0, 0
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
        across.append(np.tile(np.repeat(0.5 * (un[1:] + un[:-1]), 2), Ns))
        across_width.append(np.tile(np.repeat(np.abs(np.diff(un)), 2), Ns))
        station.append(nst + np.repeat(np.arange(Ns), 2 * (Nu - 1)))
        nst += Ns
        ng += (Ns + 1) * Nu
    nodes, tris = np.vstack(nodes), np.array(tris)
    _, tp = stadium(np.concatenate(xis)[tris].mean(axis=1), R, flat)
    direction = np.column_stack([tp * sa, np.full(len(tp), ca)])
    if helicity < 0:
        nodes[:, 1] *= -1.0
        direction[:, 1] *= -1.0
    if regions not in ("material", "tape"):
        raise ValueError("helical_tapes: regions is \"material\" or \"tape\"")
    region = np.array(region) + (2 * np.array(tape_of_tri) if regions == "tape" else 0)
    mesh = SurfaceMesh(nodes, tris, region, merge=np.array(merge))
    info = dict(period=npitch * pitch, tape_of_tri=np.array(tape_of_tri), direction=direction, helicity=1 if helicity >= 0 else -1,
                alpha_deg=float(np.degrees(np.arctan2(sa, ca))), tape_width=W, strand_length=Sp, perimeter=Pm, nodes_across=Nu,
                across=np.concatenate(across), across_width=np.concatenate(across_width), station=np.concatenate(station))  # fmt: skip
    return mesh, info


def helical_layers(R, pitch, counts, nfil, wf, wg, dr=1e-4, phase=0.37, alternate=True, parallel=None, regions="material", **kw):
    """Several layers of helical tapes in ONE periodic cell: layer i has counts[i] tapes on the radius
    R + i dr (an oblong core's half circles grow, its flats keep their length), wound with the first layer's
    pitch, so that all share the period and the image set; the lay angle steepens outwards. alternate: the
    helicity changes sign from layer to layer. phase: the angle (rad) by which each layer is turned against
    the one below. The layers interact through the full inductance of the model (no shell approximation).
    parallel: as ``SurfaceMesh`` ("all": every tape joined to every other at the cable's ends; or groups of
    tape numbers). kw: cf, cg, ns, npitch, flat, columns as ``helical_tapes``.
    regions: "material" (0 filaments, 1 grooves everywhere), "layer" (layer i: 2 i and 2 i + 1) or "tape" (tape k,
    numbered through the layers: 2 k and 2 k + 1), for contacts between layers or between tapes.
    Returns the mesh and info: period, tape_of_tri (tapes numbered layer by layer, inside out), layer_of_tri,
    direction, layers (per layer its radius, tapes, helicity, alpha_deg, triangles), across and across_width (per
    triangle the middle and the width of its column across its tape, as ``helical_tapes``).
    The research code's ``cable_layers.build_layers`` without its cable's dimensions."""
    if regions not in ("material", "layer", "tape"):
        raise ValueError("helical_layers: regions is \"material\", \"layer\" or \"tape\"")
    parts, tape, layer, direction, layers, across, across_width, station = [], [], [], [], [], [], [], []
    ntape, nst = 0, 0
    for i, n in enumerate(counts):
        h = -1 if alternate and i % 2 else 1
        m, inf = helical_tapes(R + i * dr, pitch, int(n), nfil, wf, wg, phase0=phase * i, helicity=h, **kw)
        if regions != "material":
            m.region = m.region + 2 * (i if regions == "layer" else inf["tape_of_tri"] + ntape)
        parts.append(m)
        tape.append(inf["tape_of_tri"] + ntape)
        layer.append(np.full(m.Ne, i))
        direction.append(inf["direction"])
        across.append(inf["across"])
        across_width.append(inf["across_width"])
        station.append(inf["station"] + nst)
        nst += int(inf["station"].max()) + 1
        layers.append(dict(R=R + i * dr, tapes=int(n), helicity=h, alpha_deg=inf["alpha_deg"], triangles=m.Ne))
        ntape += int(n)
    mesh = join_meshes(parts)
    if parallel is not None:
        mesh = mesh.joined(parallel)
    return mesh, dict(period=inf["period"], tape_of_tri=np.concatenate(tape), layer_of_tri=np.concatenate(layer), direction=np.vstack(direction),
                      layers=layers, tape_width=inf["tape_width"], nodes_across=inf["nodes_across"], across=np.concatenate(across),
                      across_width=np.concatenate(across_width), station=np.concatenate(station))  # fmt: skip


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
    varying = XL is not None
    if XL is None:
        X = np.atleast_2d(np.asarray(X, float))
        XL, XR = X - 0.5 * w, X + 0.5 * w
    XL, XR = np.atleast_2d(np.asarray(XL, float)), np.atleast_2d(np.asarray(XR, float))
    N, nzp = XL.shape
    nz, Nu = nzp - 1, nu + 1
    if nz % 2 and varying is False:
        # (strands of varying width take the stations their notches need; an odd count leaves two rows of cells with
        # the same diagonals at the seam, which is a valid mesh)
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


# ------------------------------------------------------------------------------------------- the T^2 cable
def _notch_depth(s, D, rf):
    """Depth of a notch from the tape's edge against the distance s from the edge of its mouth: vertical walls with
    fillets of radius rf at the mouth (convex) and at the bottom (concave), a flat bottom at the depth D."""
    s = np.asarray(s, float)
    out = np.full(s.shape, float(D))
    m1 = s <= rf
    out[m1] = rf - np.sqrt(np.maximum(rf * rf - s[m1] ** 2, 0.0))
    m2 = (s > rf) & (s < 2 * rf)
    out[m2] = D - rf + np.sqrt(np.maximum(rf * rf - (2 * rf - s[m2]) ** 2, 0.0))
    return out


def _notch_rows(a, D, rf, step, dz_min, dz_max):
    """The rows of half a notch for ``t2_paths(stations="slope")``: distances s from the edge of the mouth, from 0
    to the notch's centre a, so spaced that the tape's edge (``_notch_depth``) moves sideways by at most ``step``
    from one row to the next, no closer than dz_min and no further apart than dz_max. Where the notch has a wall
    with a height (D > 2 rf) the depth jumps at s = rf, and one row of length dz_min takes the jump: its two
    stations are dz_min / 2 either side of the wall. Without a wall there is no such pair; the edge is vertical
    at one point only, which the rows of length dz_min next to it resolve as far as they can."""
    fine = np.linspace(0.0, a, int(np.ceil(a / (0.02 * dz_min))) + 1)
    dep = _notch_depth(fine, D, rf)

    def march(s0, s1):  # stations after s0 up to and including s1
        out, cur = [], s0
        while s1 - cur > 1.5 * dz_min:
            i = int(np.searchsorted(fine, cur, side="right")) - 1
            j = min(int(np.searchsorted(dep, dep[i] + step, side="right")) - 1, int(np.searchsorted(fine, cur + dz_max + 1e-12, side="right")) - 1)
            nxt = max(float(fine[max(j, i)]), cur + dz_min)
            if s1 - nxt < 0.5 * dz_min:
                break
            out.append(nxt)
            cur = nxt
        return [*out, s1]

    if D - 2.0 * rf > 1e-9 and rf - 0.5 * dz_min > 0.0:
        return np.array([0.0, *march(0.0, rf - 0.5 * dz_min), rf + 0.5 * dz_min, *march(rf + 0.5 * dz_min, a)])
    return np.array([0.0, *march(0.0, a)])


def _t2_schedule(N, scheme):
    """The stacking order (bottom to top) in every segment between two crossings, and the swaps."""
    order, orders, swaps = list(range(N)), [list(range(N))], []
    if scheme == "jump":  # at every crossing the bottom tape climbs over all the others; N crossings
        for _ in range(N):
            order = order[1:] + order[:1]
            swaps.append([(0, N - 1)])
            orders.append(order[:])
        return swaps, orders[:-1]
    if scheme != "step":
        raise ValueError("scheme is \"step\" or \"jump\"")
    c = 0
    while True:  # odd-even ladder: neighbouring pairs swap, (0,1),(2,3).. then (1,2),(3,4)..; 2 N crossings for N = 3
        pairs = [(i, i + 1) for i in range(c % 2, N - 1, 2)]
        c += 1
        if not pairs:
            continue
        for i, j in pairs:
            order[i], order[j] = order[j], order[i]
        swaps.append(pairs)
        orders.append(order[:])
        if order == list(range(N)):
            return swaps, orders[:-1]


def t2_paths(N=3, w=4e-3, d=1e-4, L=45.8e-3, lm=1e-3, rf=0.2e-3, dz_fine=0.05e-3, dz_coarse=0.6e-3, scheme="step", zcut=None, stations="walls",
             edge_step=None, dz_min=None):  # fmt: skip
    """The T^2 (transposed-tape) cable: N full-width tapes stacked face to face (levels d apart) and transposed by
    changing levels through interlocking notches. Lengths in metres.
    scheme "step": at each crossing neighbouring pairs of tapes swap levels, so every tape moves one level at a
    time (2 N crossings per transposition length L for N = 3); "jump": the bottom tape climbs over all the others
    at every crossing (N crossings, every tape notched at each).
    The two tapes of a swap interlock through opposite notches (the one moving up keeps one side, the one moving
    down the other; the side alternates from crossing to crossing): depth w / 2, mouth lm along z, vertical walls
    with fillets rf at the mouth and at the bottom (lm >= 4 rf). The level change happens over the flat bottom and
    the bottom fillets. z stations: dz_fine in the notches, dz_coarse between them. zcut: only z in [0, zcut].
    stations: where the rows of the mesh are put in a notch.
    "walls" (default: the research code's, and what its reference results were made on): every dz_fine over the
    whole mouth, and a row 2 um long across every wall position, whether the notch has a wall there or not. Those
    rows are triangles 2 um long beside triangles of a quarter millimetre: they have no inductance to speak of,
    and the Newton iteration pays for them (KNOWN_ISSUES 0.55.3, 0.56.2).
    "slope": by the edge's own slope. From row to row the tape's edge moves sideways by at most ``edge_step``
    (default w / 32; ``t2_cable`` gives half an element's width), with rows no shorter than ``dz_min`` (default
    dz_fine / 5) and no longer than a twelfth of the level change (at least dz_fine, at most dz_coarse). A wall
    with a height (depth > 2 rf) is one row of length dz_min; a notch that is rounded all the way (rf = depth / 2,
    lm >= 4 rf) has no such row at all.
    Returns z (stations), XL, XR (N, nz + 1: each tape's two edges), Y (levels), info: for ``ribbon_strands``.
    The concept is that of the "T^2 cable" slides (assembled by T. Kramer); ported from ``striation/t2_mesh.py``
    by the owner's decision (DECISIONS D22)."""
    # The construction runs in millimetres, as the research code's does: stations sit exactly on the notches' mouths and
    # walls, where the depth is discontinuous or steep, and a change of unit moves them by a rounding error across it.
    w, d, L, lm, rf, dz_fine, dz_coarse = (1e3 * v for v in (w, d, L, lm, rf, dz_fine, dz_coarse))
    D, a = w / 2.0, lm / 2.0
    b = a - 2 * rf
    if b < 0:
        raise ValueError("the notch's mouth must be at least 4 rf long")
    swaps, order = _t2_schedule(N, scheme)
    nc = len(swaps)
    Ls = L / nc
    zc = (np.arange(nc) + 0.5) * Ls
    zend = L if zcut is None else 1e3 * float(zcut)
    if stations not in ("walls", "slope"):
        raise ValueError("stations is \"walls\" or \"slope\"")
    pts = [0.0, zend]
    if stations == "slope":
        gmin = 0.2 * dz_fine if dz_min is None else 1e3 * float(dz_min)
        rows = _notch_rows(a, D, rf, w / 32.0 if edge_step is None else 1e3 * float(edge_step), gmin, float(np.clip((a - rf) / 6.0, dz_fine, dz_coarse)))
    for c in zc[zc < zend]:
        if stations == "slope":
            lead = np.arange(a, a + 0.2 + 1e-9, dz_fine)  # the approach to the mouth, as before
            pts += [*(c - lead), *(c + lead), *(c - a + rows), *(c + a - rows)]
            continue
        pts += list(np.arange(c - a - 0.2, c + a + 0.2 + 1e-9, dz_fine))
        pts += [c - a + rf - 1e-3, c - a + rf + 1e-3, c + a - rf - 1e-3, c + a - rf + 1e-3]  # the walls
    pts = np.unique(np.round(np.array(pts), 9))
    z = [pts[0]]
    for p in pts[1:]:
        gap = p - z[-1]
        z += list(np.linspace(z[-1], p, int(np.ceil(gap / dz_coarse)) + 1)[1:]) if gap > dz_coarse else [p]
    z = np.array(z)
    z = z[(z >= 0) & (z <= zend + 1e-9)]
    level = np.zeros((N, nc + 1))
    for s_, o in enumerate([*order, list(range(N))]):
        for lev, k in enumerate(o):
            level[k, s_] = lev
    nzp = len(z)
    XL, XR, Y = np.full((N, nzp), -w / 2), np.full((N, nzp), w / 2), np.zeros((N, nzp))
    rh = b + rf  # half the length of the level change
    for k in range(N):
        y = np.full(nzp, level[k, 0] * d)
        for c in range(nc):
            y0, y1 = level[k, c] * d, level[k, c + 1] * d
            if y1 != y0:  # tape k takes part in this crossing
                sigma = 1 if c % 2 == 0 else -1
                keep = sigma if y1 > y0 else -sigma
                zeta = np.abs(z - zc[c])
                m = zeta < a
                Dz = np.zeros(nzp)
                Dz[m] = _notch_depth(a - zeta[m], D, rf)
                if keep > 0:
                    XL[k] = np.maximum(XL[k], -w / 2 + Dz)
                else:
                    XR[k] = np.minimum(XR[k], w / 2 - Dz)
            sel = z >= zc[c] - rh
            y[sel] = y0 + (y1 - y0) * _smooth((z[sel] - zc[c] + rh) / (2 * rh))
        Y[k] = y
    return 1e-3 * z, 1e-3 * XL, 1e-3 * XR, 1e-3 * Y, dict(period=1e-3 * L, station_spacing=1e-3 * Ls, stations=1e-3 * zc, order=order, swaps=swaps, level=level, scheme=scheme)


def t2_cable(N=3, w=4e-3, d=1e-4, L=45.8e-3, nu=12, parallel=None, **kw):
    """One transposition length of a T^2 cable (``t2_paths``; kw: lm, rf, dz_fine, dz_coarse, scheme, zcut, stations,
    edge_step, dz_min; with stations="slope" the edge moves by half an element's width per row unless told) as flat
    ribbons whose width follows the notches. Returns the mesh and info as ``ribbon_strands``, with the paths."""
    if kw.get("stations") == "slope":
        kw.setdefault("edge_step", 0.5 * w / nu)
    z, XL, XR, Y, t2 = t2_paths(N, w, d, L, **kw)
    mesh, info = ribbon_strands(z, None, Y, w, nu, XL=XL, XR=XR, parallel=parallel)
    info.update(z=z, XL=XL, XR=XR, Y=Y, **{k: v for k, v in t2.items() if k != "period"})
    return mesh, info


# ------------------------------------------------------------------------------------------- meander striation
def meander_tape(width, length, centres, wf, amp, pitch, phase=0.0, cf=8, cg=2, cs=4, ns=32, z=0.0, ye=None, periodic=False):
    """A flat tape whose filaments meander: centre lines x = c_m + amp sin(2 pi y / pitch + phase), each filament wf
    wide (measured along x), the tape from x = -width / 2 to width / 2 and y = -length / 2 to length / 2 in the
    plane z. Lengths in metres (or any one unit). The mesh conforms to the striation: every row of nodes is cut
    into [edge strip][filament][groove][filament]...[edge strip] with cs, cf and cg cells, so that the edges of
    filaments and grooves are node lines (no staircases) and every triangle is one material.
    ns: rows of cells per pitch (or give the row coordinates ``ye``). periodic=True: one period of an endless tape
    (``length`` a whole number of pitches, an even number of rows): the last row of nodes is the first, a seam.
    Returns the mesh (regions 0: filaments, 1: grooves, 2: the two edge strips) and info: period (if periodic),
    filament_of_tri (-1 off the filaments); direction: the TAPE's axis per triangle (y), which is what a signed
    field angle refers to (``Model3D(tape_direction=)``: the crystal axes do not turn with a laser cut);
    filament_direction: the unit vector along the meander per triangle (for a filament's own critical current:
    its width at right angles to itself is wf cos(angle), not wf); filament_edges (n, 2): the node columns of each
    filament's two edges (node j * rows + column on row j: the difference of the stream function between the two
    is the filament's net current at that station); offset: the meander's displacement per row; rows (nodes per
    row), ye.
    Ported from ``striation/meander_mesh.py`` (``meander_tape``: the same nodes and triangles for width = 2)."""
    centres = np.sort(np.asarray(centres, float))
    if ye is None:
        ye = np.linspace(-0.5 * length, 0.5 * length, round(length / pitch * ns) + 1)
    ye = np.asarray(ye, float)
    half = 0.5 * width
    rows, mats, fil = [], None, None
    for y in ye:
        off = amp * np.sin(2 * np.pi * y / pitch + phase)
        left, right = centres[0] - wf / 2 + off, centres[-1] + wf / 2 + off
        if left <= -half * (1 - 1e-9) or right >= half * (1 - 1e-9):
            raise ValueError("meander_tape: the filaments leave the tape (centres, wf and amp against the width)")
        edges = [(-half, left, cs, 2, -1)]
        for m, c in enumerate(centres):
            a, b = c - wf / 2 + off, c + wf / 2 + off
            edges.append((a, b, cf, 0, m))
            if m < len(centres) - 1:
                edges.append((b, centres[m + 1] - wf / 2 + off, cg, 1, -1))
        edges.append((right, half, cs, 2, -1))
        rows.append(np.concatenate([np.linspace(a, b, k + 1)[:-1] for a, b, k, _, _ in edges] + [np.array([half])]))
        if mats is None:
            mats = np.concatenate([[mt] * k for _, _, k, mt, _ in edges])
            fil = np.concatenate([[f] * k for _, _, k, _, f in edges])
    X = np.array(rows)
    Ny, Nxn = X.shape
    nodes = np.column_stack([X.ravel(), np.repeat(ye, Nxn), np.full(X.size, float(z))])
    idx = lambda i, j: j * Nxn + i
    tris, reg, fot = [], [], []
    for j in range(Ny - 1):
        for i in range(Nxn - 1):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
            reg += [mats[i]] * 2
            fot += [fil[i]] * 2
    merge = None
    if periodic:
        if (Ny - 1) % 2 or abs(length / pitch - round(length / pitch)) > 1e-9 or np.abs(X[-1] - X[0]).max() > 1e-9 * width:
            raise ValueError("a periodic meander tape needs a whole number of pitches and an even number of rows of cells")
        merge = np.array([[idx(i, Ny - 1), idx(i, 0)] for i in range(Nxn)])
    mesh = SurfaceMesh(nodes, np.array(tris), np.array(reg), merge=merge)
    slope = amp * 2 * np.pi / pitch * np.cos(2 * np.pi * mesh.cent[:, 1] / pitch + phase)  # dx / dy of the centre lines
    along = np.column_stack([slope, np.ones(mesh.Ne), np.zeros(mesh.Ne)]) / np.sqrt(1.0 + slope**2)[:, None]
    # per filament the node columns of its two edges (node j * rows + column is on row j), and the meander's offset per row
    col0 = np.concatenate([[0], np.cumsum([cs] + [v for _ in centres for v in (cf, cg)])])[1::2][: len(centres)]
    edges = np.column_stack([col0, col0 + cf])
    return mesh, dict(period=float(ye[-1] - ye[0]) if periodic else None, filament_of_tri=np.array(fot), direction=np.tile([0.0, 1.0, 0.0], (mesh.Ne, 1)),
                      filament_direction=along, filament_edges=edges, offset=amp * np.sin(2 * np.pi * ye / pitch + phase), rows=Nxn, ye=ye)  # fmt: skip


def meander_pair(width, length, centres, wf, amp, pitch, gap, phase=(0.0, np.pi), parallel=None, **kw):
    """Two meander tapes face to face, ``gap`` apart, the second one's meander shifted (by default half a pitch: a
    filament of one tape crosses the filaments of the other, which is what transposes the pair). One mesh; the
    regions of tape k are 3 k + (0: filaments, 1: grooves, 2: edge strips), so that a contact between the tapes
    is ``contacts=[dict(regions=(k, 3 + l), rho=..., gap=...) for k in range(3) for l in range(3)]`` (every region of
    one tape against every region of the other) and each tape's materials are given by region. parallel (with
    periodic=True): "all" joins the two endless tapes at the cable's ends, which a contact between them needs
    (``SurfaceMesh.joined``). kw as ``meander_tape``.
    Returns the mesh and info: tape_of_tri, filament_of_tri, direction (the tapes' axis), filament_direction,
    filament_edges (node columns, per tape add k nodes_per_tape), offset (per tape and row), period, rows, ye.
    The research code's ``meander_mesh.dtm_pair`` without its three cases' dimensions."""
    parts = [meander_tape(width, length, centres, wf, amp, pitch, phase=ph, z=k * gap, **kw) for k, ph in enumerate(phase)]
    for k, (m, _) in enumerate(parts):
        m.region = m.region + 3 * k
    mesh = join_meshes([m for m, _ in parts])
    if parallel is not None:
        mesh = mesh.joined(parallel)
    info = dict(tape_of_tri=np.concatenate([np.full(m.Ne, k) for k, (m, _) in enumerate(parts)]), filament_of_tri=np.concatenate([i["filament_of_tri"] for _, i in parts]),
                direction=np.vstack([i["direction"] for _, i in parts]), filament_direction=np.vstack([i["filament_direction"] for _, i in parts]),
                filament_edges=parts[0][1]["filament_edges"], offset=np.array([i["offset"] for _, i in parts]), nodes_per_tape=parts[0][0].N,
                period=parts[0][1]["period"], rows=parts[0][1]["rows"], ye=parts[0][1]["ye"])  # fmt: skip
    return mesh, info



# ------------------------------------------------------------------------------------------- cables as objects
class TapeCable:
    """Tapes on a 3D path with their contact resistance: the cable object of the conductor interface
    (``docs/dev/CONDUCTOR_INTERFACE.md``, DECISIONS D70, question 4). It holds what a run of ``Model3D`` needs from a
    cable and what used to be put together by each script: the mesh, the conductor of every mesh region, which
    tapes face each other, and the resistance of the contact between them. It computes nothing new: ``laws()``
    and ``network()`` are the ``law`` and ``contacts=`` arguments a script wrote by hand.

    Made by ``Stack``, ``Roebel``, ``T2``, ``Helical`` or ``MeanderPair``, or directly from a generator's result:

    mesh, info: as a generator of this module returns them.
    tape: the conductor of the superconducting regions, a ``Tape`` or a bare sheet law; or a dict from role to
        conductor. The roles are "tape" (a ribbon of one material), "filament", "groove" and "edge" (the edge strips
        of a meander tape). A role without a conductor of its own takes the tape's: a groove with the filaments' law
        is a tape that is not striated.
    roles: {mesh region: role}.
    touching: [(regions of one tape, regions of the other), ...]: the pairs of tapes that face each other.
    contact: the resistance times area of the contact between two tapes that touch (ohm m^2), or None for
        insulated tapes. One number for the cable; it is a stored property of the cable, as twist pitch, Rc and
        Ra are of a Rutherford cable.
    gap: the largest distance (m) between two faces that still counts as a contact (curved faces, taken pair by
        pair on the mid-surface); None for flat faces taken in the projection along their normal.
    axis: the axis of the cable's period (2: z; 1 for a meander tape, which runs along y).

    An endless cable with a contact needs its tapes joined at the ends (the potential across a contact is periodic
    only if both tapes have the same voltage per period); the constructors join them (parallel="all") when a
    contact is given and nothing else was asked."""

    kind = "tape cable"

    def __init__(self, mesh, info, tape, roles, touching=(), contact=None, gap=None, axis=2, name=None):
        self.mesh, self.info_mesh, self.contact, self.gap, self.axis = mesh, info, contact, gap, axis
        self.roles, self.touching, self.name = dict(roles), [(tuple(a), tuple(b)) for a, b in touching], name or self.kind
        self.conductors = dict(tape) if isinstance(tape, dict) else {"tape": tape, "filament": tape}
        main = self.conductors.get("filament", self.conductors.get("tape"))
        if main is None:
            raise ValueError(f"{self.name}: give the conductor of the role \"tape\" or \"filament\"")
        for role in set(self.roles.values()):
            self.conductors.setdefault(role, main)
        missing = sorted(set(np.unique(mesh.region).tolist()) - set(self.roles))
        if missing:
            raise ValueError(f"{self.name}: the mesh regions {missing} have no role")
        if contact is not None and not float(contact) > 0.0:
            raise ValueError(f"{self.name}: the contact resistance times area is positive (ohm m^2), or None for insulated tapes")

    @property
    def period(self):
        return self.info_mesh.get("period")

    @property
    def direction(self):
        """Unit vector along each triangle's tape, for a signed field angle (``Model3D(tape_direction=)``)."""
        return self.info_mesh["direction"]

    @property
    def tapes(self):
        return int(np.max(self.info_mesh["tape_of_tri"])) + 1 if "tape_of_tri" in self.info_mesh else 1

    def laws(self):
        """{mesh region: conductor}: the ``law`` argument of ``Model3D``."""
        return {r: self.conductors[role] for r, role in self.roles.items()}

    def network(self):
        """The contacts between the cable's tapes, as ``Model3D(contacts=)`` takes them: one per pair of regions of
        two tapes that touch. Empty for insulated tapes."""
        if self.contact is None:
            return []
        extra = {} if self.gap is None else dict(gap=float(self.gap))
        return [dict(regions=(a, b), rho=float(self.contact), **extra) for ra, rb in self.touching for a in ra for b in rb]

    def images(self, n=2):
        """The periodic images of the endless cable, n periods to either side ([] for a cable that is not periodic)."""
        if self.period is None:
            return []
        from ..linalg.hmat_point import periodic_images

        return periodic_images(self.period, n, axis=self.axis)

    def model(self, images=2, **kw):
        """``Model3D`` of this cable: its mesh, its conductors, its contacts and ``images`` periods to either side
        (or a list of images). kw goes to ``Model3D``; a ``contacts=`` there is added to the cable's own."""
        from ..em3d.model import Model3D

        con = self.network() + list(kw.pop("contacts", None) or [])
        return Model3D(self.mesh, self.laws(), images=self.images(images) if np.isscalar(images) else images, contacts=con or None, **kw)

    def in_cross_section(self):
        """What the cable is in a cross-section (D75). A cable whose tapes change places along its length (Roebel,
        T2, helical, meander) has no one cross-section; a ``Stack`` has."""
        raise NotImplementedError(f"{self.name}: a {self.kind} has no single cross-section (its tapes change places along the cable); a Stack has one")

    def info(self):
        cond = {role: (c.info() if hasattr(c, "info") else type(c).__name__) for role, c in self.conductors.items() if role in set(self.roles.values())}
        return dict(type=type(self).__name__, name=self.name, tapes=self.tapes, period_m=self.period, triangles=int(self.mesh.Ne), conductors=cond,
                    contact_ohm_m2=self.contact, contact_reach_m=self.gap, touching_pairs=len(self.touching))  # fmt: skip


def _width(tape, w, what):
    w = getattr(tape, "width", None) if w is None else w
    if w is None:
        raise ValueError(f"{what}: give the tape's width (w=, or Tape(law, width=))")
    return float(w)


def _joined(parallel, contact):
    return "all" if parallel is None and contact is not None else parallel


def facing_pairs(XL, XR, Y, reach):
    """The pairs (k, l), k < l, of flat ribbons that face each other somewhere along the cable: at some station
    their levels Y (N, nz + 1) are no more than ``reach`` apart and their widths, from XL to XR, overlap."""
    N = len(Y)
    out = []
    for k in range(N):
        for l_ in range(k + 1, N):
            dy = np.abs(Y[k] - Y[l_])
            over = np.minimum(XR[k], XR[l_]) - np.maximum(XL[k], XL[l_])
            if np.any((dy > 0.0) & (dy <= reach) & (over > 1e-9 * np.max(XR[k] - XL[k]))):
                out.append((k, l_))
    return out


class Stack(TapeCable):
    """N straight tapes stacked d apart, one period L of the endless stack (``stack_cable``). Neighbours touch.

    Without L the stack is its cross-section only: it has no mesh and no 3D model, and answers a coil in the plane
    (``in_cross_section``; ``coils.CrossSection``)."""

    kind = "stack"

    def __init__(self, tape, N, d, L=None, w=None, contact=None, nz=48, nu=12, parallel=None, name=None):
        self.N, self.d, self.joined = int(N), float(d), _joined(parallel, contact) is not None
        if L is None:
            if contact is not None and not float(contact) > 0.0:
                raise ValueError("the contact resistance times area is positive (ohm m^2), or None for insulated tapes")
            self.mesh, self.info_mesh, self.contact, self.gap, self.axis = None, {}, contact, None, 2
            self.roles, self.touching, self.name = {k: "tape" for k in range(self.N)}, [((k,), (k + 1,)) for k in range(self.N - 1)], name or self.kind
            self.conductors = {"tape": tape, "filament": tape}
            return
        mesh, info = stack_cable(N, _width(tape, w, "Stack"), d, L, nz=nz, nu=nu, parallel=_joined(parallel, contact))
        super().__init__(mesh, info, tape, {k: "tape" for k in range(N)}, [((k,), (k + 1,)) for k in range(N - 1)], contact, None, 2, name)

    @property
    def tapes(self):
        return self.N

    def in_cross_section(self):
        """N lines of the tape across the turn: sharing the turn's current if the tapes are joined at their ends
        (``parallel="all"``), each with its equal share otherwise. A contact resistance between the tapes is refused:
        per unit length it has no equation, and only its two limits exist in a cross-section."""
        from .section import SheetLines

        if self.contact is not None:
            raise NotImplementedError(f"{self.name}: a contact resistance between the tapes has no equation in a cross-section per unit length. "
                                      "Its limits are Stack(..., parallel=\"all\") (the tapes share the current) and neither argument (each tape its share)")  # fmt: skip
        return SheetLines(self.conductors["tape"], self.N, self.joined)

    def model(self, images=2, **kw):
        if self.mesh is None:
            raise ValueError(f"{self.name}: a stack without a period L is a cross-section only; give L for a 3D model")
        return super().model(images, **kw)

    def info(self):
        if self.mesh is not None:
            return super().info()
        c = self.conductors["tape"]
        return dict(type="Stack", name=self.name, tapes=self.N, pitch_m=self.d, joined=self.joined, conductors={"tape": c.info() if hasattr(c, "info") else type(c).__name__})


class Roebel(TapeCable):
    """One transposition length of a Roebel cable of N strands (``roebel_cable``; lengths in metres). Two strands
    touch where one lies on the other in its column, within 1.5 d (``facing_pairs`` on the strands' paths)."""

    kind = "Roebel cable"

    def __init__(self, tape, N=3, g=0.2e-3, d=0.1e-3, r=5e-3, Lv=1e-3, gap=0.5e-3, w=None, contact=None, ns_per_move=8, nu=12, parallel=None, name=None):
        w = _width(tape, w, "Roebel")
        mesh, info = roebel_cable(N, w, g, d, r, Lv, gap, ns_per_move, nu, parallel=_joined(parallel, contact))
        pairs = facing_pairs(info["X"] - 0.5 * w, info["X"] + 0.5 * w, info["Y"], 1.5 * d)
        super().__init__(mesh, info, tape, {k: "tape" for k in range(N)}, [((k,), (l_,)) for k, l_ in pairs], contact, 1.5 * d, 2, name)


class T2(TapeCable):
    """One transposition length of a T^2 cable (``t2_cable``; kw: lm, rf, dz_fine, dz_coarse, scheme, zcut, stations,
    edge_step, dz_min). Two tapes touch where they lie face to face within 1.5 d (``facing_pairs``)."""

    kind = "T2 cable"

    def __init__(self, tape, N=3, d=1e-4, L=45.8e-3, w=None, contact=None, nu=12, parallel=None, name=None, **kw):
        mesh, info = t2_cable(N, _width(tape, w, "T2"), d, L, nu=nu, parallel=_joined(parallel, contact), **kw)
        pairs = facing_pairs(info["XL"], info["XR"], info["Y"], 1.5 * d)
        super().__init__(mesh, info, tape, {k: "tape" for k in range(N)}, [((k,), (l_,)) for k, l_ in pairs], contact, 1.5 * d, 2, name)


class Helical(TapeCable):
    """Layers of helical tapes on a round or oblong core (``helical_layers``: counts[i] tapes in layer i, the
    layers dr apart; kw as there). Each tape: nfil filaments of width wf and grooves of width wg; ``groove=`` is the
    grooves' conductor (an ohmic law for a copper-plated striated tape; default: the tape's, not striated).
    A layer touches the next one, within 1.5 dr. With a contact the mesh regions are numbered per layer."""

    kind = "helical cable"

    def __init__(self, tape, R, pitch, counts, nfil=1, wf=None, wg=0.0, dr=1e-4, groove=None, contact=None, parallel=None, name=None, **kw):
        wf = _width(tape, wf, "Helical")
        nl = len(counts)
        mesh, info = helical_layers(R, pitch, counts, nfil, wf, wg, dr=dr, parallel=_joined(parallel, contact), regions="layer", **kw)
        roles = {r: ("filament", "groove")[r % 2] for r in np.unique(mesh.region).tolist()}
        present = lambda i: tuple(r for r in (2 * i, 2 * i + 1) if r in roles)
        cond = {"filament": tape} if groove is None else {"filament": tape, "groove": groove}
        super().__init__(mesh, info, cond, roles, [(present(i), present(i + 1)) for i in range(nl - 1)], contact, 1.5 * dr, 2, name)


class MeanderPair(TapeCable):
    """Two meander-striated tapes face to face, ``gap`` apart (``meander_pair``; kw as there, periodic=True for the
    endless pair). ``groove=`` and ``edge=``: the conductors of the grooves and of the two edge strips (default: the
    tape's). Every region of one tape faces every region of the other, within 1.5 gap."""

    kind = "meander pair"

    def __init__(self, tape, length, centres, wf, amp, pitch, gap, width=None, groove=None, edge=None, contact=None, parallel=None, name=None, **kw):
        periodic = bool(kw.get("periodic", False))
        mesh, info = meander_pair(_width(tape, width, "MeanderPair"), length, centres, wf, amp, pitch, gap, parallel=_joined(parallel, contact) if periodic else parallel, **kw)
        roles = {r: ("filament", "groove", "edge")[r % 3] for r in np.unique(mesh.region).tolist()}
        present = lambda k: tuple(r for r in range(3 * k, 3 * k + 3) if r in roles)
        cond = {"filament": tape, **({} if groove is None else {"groove": groove}), **({} if edge is None else {"edge": edge})}
        super().__init__(mesh, info, cond, roles, [(present(0), present(1))], contact, 1.5 * gap, 1, name)
