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

__all__ = ["helical_layers", "helical_tapes", "stadium"]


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
