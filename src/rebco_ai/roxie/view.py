"""A cross-section as ROXIE draws it, to look at and to zoom into: one HTML file that needs nothing else.

Yoke and coil each show one quantity, chosen in the page, in ROXIE's nineteen colours; black arrows give the field. What
is drawn is computed here, once, at the magnet's working point; the page only displays it.
"""

import base64
import datetime
import json
from pathlib import Path

import numpy as np

from ..coils import line_field
from ..em2d.fieldmap import locate
from ..materials.bh import MU0

__all__ = ["write_viewer"]


def _pack(a, kind):
    return base64.b64encode(np.ascontiguousarray(a, dtype=kind).tobytes()).decode()


def _yoke(m, px, py):
    """Triangles with node values. The field of linear elements is constant in each: it is averaged onto the nodes,
    weighted by area and separately in every material, and mu_r is the material's at the averaged field."""
    mesh, st, fe = m.iron.mesh, m.state, m.iron
    key = mesh.region[:, None] * len(mesh.p) + mesh.tri
    uniq, tri = np.unique(key, return_inverse=True)
    tri = tri.reshape(-1, 3)
    node, region = uniq % len(mesh.p), uniq // len(mesh.p)
    B = np.column_stack(fe.B_iron(st))
    Bn, w = np.zeros((len(uniq), 2)), np.zeros(len(uniq))
    for k in range(3):
        np.add.at(Bn, tri[:, k], fe.area[:, None] * B)
        np.add.at(w, tri[:, k], fe.area)
    Bn /= w[:, None]
    for c, parity in enumerate((px, py)):  # on a symmetry line the other half would cancel one component
        if parity:
            Bn[mesh.p[node, c] == 0.0, c if parity < 0 else 1 - c] = 0.0
    b2 = (Bn**2).sum(axis=1)
    mur = np.ones(len(uniq))
    for r, law in fe.laws.items():
        s = region == r
        if hasattr(law, "nu_of"):
            mur[s] = 1.0 / (MU0 * law.nu_of(b2[s])[0])
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    return dict(p=mesh.p[node], tri=tri, A=st["A"][node], B=np.sqrt(b2), mu=mur, edge=edges[count == 1], Bxy=Bn)


def _field(m, coil, x, y, yoke, own):
    """(Bx, By) at points: in the air of the strands and the iron's reaction, in the iron that of its nodes."""
    at = np.column_stack([x, y])
    p, cur, _ = coil.strands()
    B = np.column_stack(line_field(at, p, cur, own=own))
    if yoke is not None:
        t, bary = locate(x, y, yoke["p"], yoke["tri"])
        air = t < 0
        B[air] += np.column_stack(m.reaction(at[air]))
        B[~air] = np.einsum("ij,ijk->ik", bary[~air], yoke["Bxy"][yoke["tri"][t[~air]]])
    return B


def write_viewer(magnet, path, self_field="file", title=None, points=14000):
    """Write the page for a ``RoxieMagnet`` or, without iron, a ``RoxieCoil``. Returns the path.
    self_field: as ``RoxieCoil.margins``, for the coil's field and margins; title: default the input's;
    points: of the field matrix, over the cross-section and once more, finer, over the coil."""
    from .. import __version__

    with_iron = hasattr(magnet, "coil")
    coil = magnet._scaled() if with_iron else magnet
    g = magnet.margins(self_field, every=True)
    _, cur, blk = coil.strands()
    cells = coil.cells()
    d1, d2 = cells[:, 2] - cells[:, 0], cells[:, 3] - cells[:, 1]
    area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    turn = np.concatenate([np.full(int(np.prod(coil.n[t.group])), k) for k, t in enumerate(coil.turns)])
    px, py = (magnet.coil.iron_options["mirror_x"], magnet.coil.iron_options["mirror_y"]) if with_iron else (0, 0)
    yoke = _yoke(magnet, px, py) if with_iron else None

    def matrix(lo, hi):
        """A regular matrix over a box, from the symmetry lines on where there are any: the bore is inside."""
        lo = np.where([px, py], 0.0, lo)
        h = np.sqrt(np.prod(hi - lo) / points)
        n = np.maximum(((hi - lo) / h).astype(int) + 1, 2)
        x, y = np.meshgrid(lo[0] + h * np.arange(n[0]), lo[1] + h * np.arange(n[1]))
        B = _field(magnet, coil, x.ravel(), y.ravel(), yoke, 0.5 * np.sqrt(area.min()))
        return dict(x0=1e3 * lo[0], y0=1e3 * lo[1], h=1e3 * h, nx=int(n[0]), ny=int(n[1]), B=_pack(B, "<f4"))

    box = lambda q, f: (q.min(axis=0) - f * np.ptp(q, axis=0).max(), q.max(axis=0) + f * np.ptp(q, axis=0).max())
    c = cells.reshape(-1, 2)
    inside = c[((c[:, 0] >= 0) | (px == 0)) & ((c[:, 1] >= 0) | (py == 0))]
    grids = [matrix(*box(np.vstack([inside, yoke["p"]]) if with_iron else inside, 0.06)), matrix(*box(inside, 0.03))]
    data = dict(
        title=title if title is not None else coil.title, date=datetime.datetime.now().strftime("%y/%m/%d  %H:%M"),
        note=f"rebco_ai {__version__}, strands' self field: {g['self_field']}" + (f", {len(magnet.iron.mesh.tri)} triangles" if with_iron else ", no iron"),
        mirror=[int(px), int(py)], grids=grids,
        coil=dict(cells=_pack(1e3 * cells, "<f4"), n=len(cells), turn=_pack(turn, "<i4"), block=_pack(blk, "<i4"),
                  outline=_pack(1e3 * np.array([t.corners() for t in coil.turns]), "<f4"),
                  B=_pack(g["B"], "<f4"), J=_pack(1e-6 * cur / area, "<f4"), Jsc=_pack(1e-6 * np.sign(cur) * g["J"], "<f4"),
                  margin=_pack(100.0 * g["margin"], "<f4"), dT=_pack(g["dT"], "<f4")),
    )  # fmt: skip
    if with_iron:
        data["yoke"] = dict(p=_pack(1e3 * yoke["p"], "<f4"), tri=_pack(yoke["tri"], "<u4"), edge=_pack(yoke["edge"], "<u4"),
                            A=_pack(yoke["A"], "<f4"), B=_pack(yoke["B"], "<f4"), mu=_pack(yoke["mu"], "<f4"))  # fmt: skip
    page = Path(__file__).with_name("viewer.html").read_text()
    path = Path(path)
    path.write_text(page.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))
    return path
