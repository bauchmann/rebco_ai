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

__all__ = ["write_quench_3d_viewer", "write_transient_viewer", "write_viewer"]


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


def _aperture(magnet, corners, px, R_ref, nr=40, nphi=180, nmax=15):
    """The good-field-region plot: a disc inside the coil with 1e4 |B - B_main| / |B_main| at its nodes. The page shows
    the part of it where that is below a limit the reader sets: the good-field region in its actual shape."""
    x0 = 0.5 * (corners[:, 0].min() + corners[:, 0].max()) if px else 0.0
    r_in = np.hypot(corners[:, 0] - x0, corners[:, 1]).min()
    R = R_ref or 2.0 * r_in / 3.0
    C = np.asarray(magnet.harmonics(R, x0, 0.0, nmax))
    N = int(np.abs(C).argmax())
    r, ph = np.meshgrid(0.97 * r_in * np.arange(nr + 1) / nr, 2 * np.pi * np.arange(nphi) / nphi, indexing="ij")
    z = (r * np.exp(1j * ph)).ravel() / R
    powers = z[:, None] ** np.arange(nmax)[None, :]
    main = np.abs(C[N] * powers[:, N])
    err = 1e4 * np.abs(powers @ C - C[N] * powers[:, N]) / np.maximum(main, 1e-3 * abs(C[N]))
    k = lambda i, j: i * nphi + j % nphi
    tri = [(k(i, j), k(i + 1, j), k(i + 1, j + 1)) for i in range(nr) for j in range(nphi)] + [(k(i, j), k(i + 1, j + 1), k(i, j + 1)) for i in range(1, nr) for j in range(nphi)]
    p = np.column_stack([x0 + R * z.real, R * z.imag])
    return dict(p=_pack(1e3 * p, "<f4"), tri=_pack(np.array(tri), "<u4"), err=_pack(err, "<f4"), R_ref=float(1e3 * R), x0=float(1e3 * x0), main=N + 1,
                cap=float(err[np.abs(z) <= 1.0 + 1e-9].max()))  # the largest value inside the reference radius


def _load_lines(coil, B, blk, n=60):
    """ROXIE's load-line plot: per block the straight line from the origin through its peak field at its current, and
    the critical current of its cable against the field at the block's temperature. Curves with the field as abscissa."""
    out = []
    for g in sorted(set(blk.tolist())):
        c, I, Bp = coil.conductor[g], abs(coil.current[g]), float(B[blk == g].max())
        if c.jc is None or I == 0.0 or Bp <= 0.0:
            continue
        x = np.linspace(0.5 * Bp, 2.0 * Bp, n)  # around the working point: towards zero field the fits rise without bound
        Ic = np.maximum(np.asarray(c.jc(x, c.T), float), 0.0) * c.area_sc
        k = int(np.argmax(Ic < I * x / Bp)) or n - 1  # the first field at which the load line is above the critical current
        out.append(dict(id=f"ic{g}", group="Load lines", name=f"Ic block {g}", unit="I (A)", xunit="B (T)", x=[float(v) for v in x], y=[float(v) for v in Ic]))
        out.append(dict(id=f"ll{g}", group="Load lines", name=f"Load line block {g}", unit="I (A)", xunit="B (T)", x=[0.0, Bp, float(x[k])], y=[0.0, I, float(I * x[k] / Bp)]))
    return out


def write_viewer(magnet, path, self_field="file", title=None, points=14000, R_ref=None):
    """Write the page for a ``RoxieMagnet`` or, without iron, a ``RoxieCoil``. Returns the path.
    self_field: as ``RoxieCoil.margins``, for the coil's field and margins; title: default the input's;
    points: of the field matrix, over the cross-section and once more, finer, over the coil.
    R_ref: the reference radius of the field-quality plot of the aperture (default two thirds of the coil's inner
    radius): the relative deviation of the field from its main multipole, in units of 1e-4, from the harmonics about
    the aperture's centre (the middle of the coil's extent in x where x = 0 is a symmetry line between two apertures)."""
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
                  outline=_pack(1e3 * np.array([t.corners() for t in coil.turns]), "<f4")),
    )  # fmt: skip
    # the field's direction in the strands from the same sources as the arrows, its modulus that of the margins
    centre = cells.mean(axis=1)
    d = _field(magnet, coil, centre[:, 0], centre[:, 1], yoke, 0.5 * np.sqrt(area.min()))
    d = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-30)[:, None]
    Bx, By = g["B"] * d[:, 0], g["B"] * d[:, 1]
    place = np.empty(len(coil.turns))  # where the current passes each conductor: 1 first (``RoxieCoil.electrical_order``)
    place[coil.electrical_order()[0]] = 1.0 + np.arange(len(coil.turns))
    fields = [("B", "Flux density |B|", "|B|  (T)", g["B"]), ("Bx", "Flux density Bx", "Bx  (T)", Bx), ("By", "Flux density By", "By  (T)", By),
              ("J", "Current density J", "J (A/mm\u00b2)", 1e-6 * cur / area), ("Jsc", "J in superconductor", "J-Sc (A/mm\u00b2)", 1e-6 * np.sign(cur) * g["J"]),
              ("margin", "Load-line margin", "Margin to quench (%)", 100.0 * g["margin"]), ("dT", "Temperature margin", "Temperature margin (K)", g["dT"]),
              ("Fx", "Force Fx per strand", "Fx (N/m)", -cur * By), ("Fy", "Force Fy per strand", "Fy (N/m)", cur * Bx),
              ("F", "Force |F| per strand", "|F| (N/m)", np.abs(cur) * g["B"]), ("I", "Current per strand", "I (A)", cur),
              ("blockno", "Block number", "Block number", np.asarray(blk, float)), ("turnno", "Conductor number", "Conductor number", turn + 1.0),
              ("order", "Electrical order", "Position in series", place[turn])]  # fmt: skip
    data["coil"]["fields"] = [[k, name, label] for k, name, label, _ in fields]
    data["coil"].update({k: _pack(v, "<f4") for k, _, _, v in fields})
    data["aper"] = _aperture(magnet, inside, px, R_ref)
    data["curves"] = _load_lines(coil, g["B"], np.asarray(blk))
    if with_iron:
        yf = [("A", "Vector potential A", "A (Tm)", yoke["A"]), ("B", "Flux density |B|", "|B| flux density (T)", yoke["B"]),
              ("Bx", "Flux density Bx", "Bx (T)", yoke["Bxy"][:, 0]), ("By", "Flux density By", "By (T)", yoke["Bxy"][:, 1]),
              ("mu", "Permeability \u03bcr", "MUEr", yoke["mu"]), ("H", "Field strength |H|", "|H| (A/m)", yoke["B"] / (MU0 * yoke["mu"]))]  # fmt: skip
        data["yoke"] = dict(p=_pack(1e3 * yoke["p"], "<f4"), tri=_pack(yoke["tri"], "<u4"), edge=_pack(yoke["edge"], "<u4"),
                            fields=[[k, name, label] for k, name, label, _ in yf], **{k: _pack(v, "<f4") for k, _, _, v in yf})  # fmt: skip
    page = Path(__file__).with_name("viewer.html").read_text()
    path = Path(path)
    path.write_text(page.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))
    return path


def _ground(quench, states, order=None):
    """(V per cable and state, {winding: peak per state}): the potential to ground along every winding of a quench
    model's network. A winding starts at its first node's potential and loses each cable's voltage
    (``StrandQuench.turn_voltages``) in the order the current passes them: ``order[name]`` (modelled cables), else
    the coil's ``electrical_order`` where it covers the winding, else the cables' own order. A cable's value is the
    mean of its two ends; where images stand for several cables, the copy furthest from ground. The peak is over
    every cable end of the winding."""
    sd, net = quench.sd, quench.sd.net
    wc = quench.winding[np.unique(quench.cable, return_index=True)[1]]
    cen = np.array([t.corners().mean(axis=0) for t in sd.turns])
    seq = {}
    for k, w in enumerate(net.windings):
        mine = np.flatnonzero(wc == k)
        if order is not None and w.name in order:
            seq[k] = np.asarray(order[w.name], int)
            continue
        got = []
        if hasattr(sd.coil, "electrical_order"):  # the coil's turns, copies included, each found among the modelled cables' images
            from scipy.spatial import cKDTree

            img = np.concatenate([cen @ np.array([[a, b], [c, d]]).T for a, b, c, d, _ in sd.ops.images.maps])
            tree = cKDTree(img)
            for kt in sd.coil.electrical_order()[0]:
                d, j = tree.query(sd.coil.turns[kt].corners().mean(axis=0))
                if d < 1e-6 and wc[j % len(cen)] == k:
                    got.append(j % len(cen))
        seq[k] = np.array(got if len(got) >= len(mine) else mine, int)
    V, peak = np.zeros((len(states), quench.nc)), {w.name: np.zeros(len(states)) for w in net.windings}
    for s in range(1, len(states)):
        u, rec = quench.turn_voltages(states[s - 1], states[s]), states[s].get("circuit")
        for k, w in enumerate(net.windings):
            v0 = 0.0 if rec is None else float(rec["V"].get(w.n1, 0.0))
            ends = v0 - np.r_[0.0, np.cumsum(u[seq[k]])]
            mid = 0.5 * (ends[1:] + ends[:-1])
            for j in np.argsort(np.abs(mid)):  # the copy furthest from ground is written last
                V[s, seq[k][j]] = mid[j]
            peak[w.name][s] = np.abs(ends).max()
    return V, peak


def write_transient_viewer(model, states, path, title=None, R_ref=0.017, origin=(0.0, 0.0), max_frames=160, shares=(1, 3, 5), miits_fields=5, order=None):
    """Write the page for a transient: ``model`` of ``RoxieCoil.dynamics`` or ``RoxieMagnet.dynamics`` and the states
    it stepped through, or an ``em2d.strand_quench.StrandQuench`` and its states. Returns the path.
    With a ``circuits.Network`` the page also has the circuit that ran (every element with its current, every node with
    its potential, the switches' and diodes' states, at the time shown) and their curves; with a quench model the
    cables' temperatures and Joule heat on the cross-section and the hot spot, the quench resistance and voltage, the
    MIITs and the heaters' temperatures as curves, and the classical MIITs curves of every conductor (temperature
    against the integral of I^2 dt) at ``miits_fields`` fields from none to the peak field of the run.
    The cross-section shows, per point of the model and per time, the magnetisation of the persistent, interfilament
    and interstrand currents and their sum (mu0 M in mT over the strands' area: modulus, components, or along the
    field), the field in the strands, the field of everything but the transport current, the interstrand currents and
    the interfilament loss; a slider and a movie run through the times. The graphs show, against time or current and
    several at once on axes of their own per unit, the multipoles B_n of each effect at R_ref about ``origin`` (mT),
    the losses, the energies, the differential inductance and the flux linkage; without iron also the main field and
    the relative multipoles b_n, a_n in units of 1e-4 of it (transport current and magnetisation together).
    shares: for these n, what each point (with its images) adds to B_n through its magnetisation and interstrand
    current, as a quantity on the cross-section: which strands make a multipole.
    max_frames: more states than this are thinned evenly.
    order: for a quench model with a network, {winding name: its modelled cables in the order the current passes
    them}, for the voltage to ground on the cross-section and its peak as a curve (``_ground`` says what is taken
    where it is not given)."""
    from dataclasses import replace

    from .. import __version__

    quench = model if hasattr(model, "sd") else None  # an ``em2d.strand_quench.StrandQuench``: its strand model, and more to show
    ground = _ground(quench, states, order) if quench is not None and getattr(quench.sd, "net", None) is not None else None  # needs every step
    if len(states) > max_frames:
        keep = np.unique(np.linspace(0, len(states) - 1, max_frames).round().astype(int))
        states = [states[k] for k in keep]
        if ground is not None:
            ground = ground[0][keep], {k: v[keep] for k, v in ground[1].items()}
    sd = model.sd if quench is not None else model
    coil, net = sd.coil, getattr(sd, "net", None)
    part = replace(coil, turns=sd.turns, primary=len(sd.turns), n={**coil.n, **sd.points})
    cells = part.cells()
    if len(cells) != sd.N:
        raise ValueError("the model's points are not the cells of its turns")
    maps = sd.ops.images.maps
    px = next((int(sg) for a, b, c, d, sg in maps if a < 0 and d > 0), 0)
    py = next((int(sg) for a, b, c, d, sg in maps if a > 0 and d < 0), 0)
    nim, t = len(maps), np.array([s["t"] for s in states])
    cur = np.array([s["I"] for s in states])
    mu0M = lambda m: 1e3 * MU0 * m / sd.area[:, None]

    def vector(name, label, a):
        a = np.asarray(a)
        sc = max(float(np.abs(a).max()), 1e-30) / 32767.0
        return dict(name=name, label=label, scale=sc, x=_pack(np.round(a[:, :, 0] / sc), "<i2"), y=_pack(np.round(a[:, :, 1] / sc), "<i2"))

    def scalar(name, label, a, signed):
        a = np.asarray(a)
        sc = max(float(np.abs(a).max()), 1e-30) / 32767.0
        return dict(name=name, label=label, scale=sc, signed=signed, v=_pack(np.round(a / sc), "<i2"))

    q = dict(
        pc=vector("Persistent currents: magnetisation", "\u03bc0 M-PC (mT)", [mu0M(s["m_pc"]) for s in states]),
        ifc=vector("Interfilament currents: magnetisation", "\u03bc0 M-IFCC (mT)", [mu0M(s["m_if"]) for s in states]),
        isc=vector("Interstrand currents: magnetisation", "\u03bc0 M-ISCC (mT)", [mu0M(s["m_is"]) for s in states]),
        all=vector("All magnetisation", "\u03bc0 M (mT)", [mu0M(s["m_pc"] + s["m_if"] + s["m_is"]) for s in states]),
        B=vector("Field in the strands", "B (T)", [s["B"] for s in states]),
        dB=vector("Field without the transport current's", "B - B-transport (mT)", [1e3 * (s["B"] - s["Bs"]) for s in states]),
        i=scalar("Interstrand current", "I-ISCC (A)", [s["i"] / sd.per_point for s in states], True),
        p=scalar("Interfilament loss", "P-IFCC (mW/m per strand)", [1e3 * s["P_if"] / sd.per_point for s in states], False),
    )  # fmt: skip
    if quench is not None:
        Tp = np.array([s["T"][quench.cable] for s in states])
        q = dict(T=scalar("Temperature", "T (K)", Tp, False), **q)
        q["pj"] = scalar("Joule heat", "P-Joule (W/m per cable)", [s["P_joule"][quench.cable] for s in states], False)
        if ground is not None:
            q["vg"] = scalar("Voltage to ground", "U-ground (V)", ground[0][:, quench.cable], True)
    if shares:
        hp = [sd.harmonics(s, R_ref, max(shares), origin, per_point=True) for s in states]
        for n in shares:
            q[f"s{n}"] = scalar(f"Share of B{n}", f"B{n} per strand (\u03bcT)", [1e6 * sum(x[k][:, n - 1].real for k in x) / sd.per_point for x in hp], True)
    h = [sd.harmonics(s, R_ref, 7, origin) for s in states]
    curves, data_profiles = [], []
    num = lambda a: [float(v) if np.isfinite(v) else None for v in a]

    def curve(group, name, unit, y):
        curves.append(dict(id=f"c{len(curves)}", group=group, name=name, unit=unit, y=num(y)))

    for n in range(1, 8):
        for part_, tag in ((np.real, "B"), (np.imag, "A")):
            ys = [np.array([part_(1e3 * x[k][n - 1]) for x in h]) for k in ("pc", "if", "is")]
            if max(np.abs(y).max() for y in ys) > 1e-9:
                for nm, y in zip(("persistent", "interfilament", "interstrand", "sum"), [*ys, sum(ys)], strict=True):
                    curve(f"{tag}{n} of the magnetisation", f"{tag}{n} {nm}", f"mT at {1e3 * R_ref:g} mm", y)
    if sd.iron is None and (net is None or len(net.windings) == 1):  # the transport current's multipoles are the coil's, in proportion: relative multipoles as ROXIE's
        C0 = np.asarray(coil.harmonics(R_ref, origin[0], origin[1], 7))
        tot = np.array([C0 * s["I"] / sd.I0 + sum(x.values()) for s, x in zip(states, h, strict=True)])
        N = int(np.abs(C0).argmax())
        main = tot[:, N].real
        ok = np.abs(main) > 1e-6 * np.abs(C0[N])
        curve("Main field", f"B{N + 1}", "T", main)
        for n in range(1, 8):
            for part_, tag in ((np.real, "b"), (np.imag, "a")):
                y = np.where(ok, 1e4 * part_(tot[:, n - 1]) / np.where(ok, main, 1.0), np.nan)
                if n != N + 1 and np.nanmax(np.abs(y), initial=0.0) > 1e-6:
                    curve("Relative multipoles", f"{tag}{n}", f"units of 1e-4 at {1e3 * R_ref:g} mm", y)
    # the coil's dynamic losses: per metre for a prescribed current, of the whole magnet where a network gives it a length
    Lm, per = (float(sd.length), "") if net is not None else (1.0, "/m")
    P = {nm: Lm * nim * np.array([s[k].sum() for s in states]) for nm, k in (("interfilament", "P_if"), ("interstrand", "P_is"))}
    E = {nm: Lm * nim * np.array([s[k] for s in states]) for nm, k in (("interfilament", "E_if"), ("interstrand", "E_is"), ("persistent (work)", "E_pc"))}
    if quench is not None:
        P["Joule"] = Lm * quench.nim * np.array([s["P_joule"].sum() for s in states])
        E["Joule"] = np.r_[0.0, np.cumsum(0.5 * np.diff(t) * (P["Joule"][1:] + P["Joule"][:-1]))]  # trapezoid over the states shown
    for nm, y in P.items():
        curve("Coil losses", f"P {nm}", "W" + per, y)
    curve("Coil losses", "P coupling currents" if quench is not None else "P total", "W" + per, P["interfilament"] + P["interstrand"])
    if quench is not None:
        curve("Coil losses", "P total", "W" + per, sum(P.values()))
    for nm, y in E.items():
        curve("Coil loss energies", f"E {nm}", "J" + per, y)
    curve("Coil loss energies", "E total", "J" + per, sum(E.values()))
    psi = np.array([sd.linkage(s) for s in states])
    circuit = None
    if net is None:
        dI = np.diff(cur)
        Ld = np.where(np.abs(dI) > 1e-9 * max(np.abs(cur).max(), 1e-30), 1e3 * np.diff(psi) / np.where(dI == 0, 1.0, dI), np.nan)
        curve("Circuit", "Differential inductance", "mH/m", np.r_[Ld[:1], Ld])  # no value where the current stands
        curve("Circuit", "Flux linkage", "Wb/m", psi)
        curve("Circuit", "Current", "A", cur)
    else:  # the network: its windings' currents and fluxes, every element's current, every node's potential
        rec = [s.get("circuit") for s in states]
        of = lambda key, name: [float("nan") if r is None else float(r[key].get(name, np.nan)) for r in rec]
        for k, w in enumerate(net.windings):  # the coil's parts first: one current with heaters or a dump, several with CLIQ or ESC
            curve("Branch currents", f"I {w.name} (coil)", "A", [s["Iw"][k] for s in states])
        for k, w in enumerate(net.windings):
            curve("Circuit", f"Flux linkage {w.name}", "Wb/m", psi[:, k])
            curve("Circuit", f"Inductive voltage {w.name}", "V", [np.atleast_1d(s["U"])[k] for s in states])
        rows = net.netlist()
        wn = {w.name: k for k, w in enumerate(net.windings)}
        cur_of = {r["name"]: ([float(s["Iw"][wn[r["name"]]]) for s in states] if r["name"] in wn else of("I", r["name"])) for r in rows}
        for r in rows:
            if r["kind"] != "Winding":
                curve("Branch currents", f"I {r['name']}", "A", cur_of[r["name"]])
            if r["kind"] in ("R", "Switch", "Diode"):
                curve("Circuit energies", f"E {r['name']}", "J", [float("nan") if x is None else float(x["energy"].get(r["name"], 0.0)) for x in rec])
        for n in net.nodes:
            curve("Node potentials", f"V {n}", "V", of("V", n))
        by = {e.name: e for e in net.elements}
        state = {r["name"]: ([bool(by[r["name"]].is_closed(v)) for v in t] if r["kind"] == "Switch" else
                             [bool(x is not None and x["on"].get(r["name"], False)) for x in rec] if r["kind"] == "Diode" else None) for r in rows}  # fmt: skip
        circuit = dict(elements=rows, nodes=["0", *net.nodes], I={k: num(v) for k, v in cur_of.items()}, V={n: num(of("V", n)) for n in net.nodes},
                       state={k: v for k, v in state.items() if v is not None})  # fmt: skip
    if quench is not None:
        curve("Quench", "Hot spot", "K", [s["T_max"] for s in states])
        for k, w in enumerate(net.windings):
            curve("Quench", f"R quench {w.name}", "ohm", [s["R_quench"][k] for s in states])
            curve("Quench", f"Resistive voltage {w.name}", "V", [s["R_quench"][k] * s["Iw"][k] for s in states])
        for nm, y in (ground[1] if ground is not None else {}).items():
            curve("Voltage to ground", f"Peak voltage to ground {nm}", "V", y)
        curve("Quench energies", "Enthalpy of coil and insulation", "J", [s["H"] for s in states])
        miits = np.r_[0.0, np.cumsum(0.5 * np.diff(t) * (np.array([s["Iw"][0] for s in states])[1:] ** 2 + np.array([s["Iw"][0] for s in states])[:-1] ** 2))]
        curve("Quench", "MIITs", "MA\u00b2s", 1e-6 * miits)
        for k in range(len(quench.heaters)):
            curve("Quench", f"Heater {k + 1} temperature", "K", [s["T_heaters"][k] for s in states])
        if quench.heaters:
            curve("Quench energies", "Heaters", "J", [sd.length * s.get("E_heaters", 0.0) for s in states])
        # the energy balance: what the field and the circuit's stores hold, what the circuit's elements have dissipated,
        # and the coil's heat less what the heaters brought and plus what left to the bath; their sum should stay
        from ..circuits import C as _C
        from ..circuits import L as _L

        rec = [s.get("circuit") for s in states]
        bal = {"Field of the coil": 0.5 * sd.length * np.array([float(np.asarray(s["Iw"], float) @ np.atleast_1d(sd.linkage(s))) for s in states])}
        for e in net.elements:
            if isinstance(e, _L):
                bal[f"Inductor {e.name}"] = 0.5 * e.value * np.array([e.i0 if r is None else r["I"].get(e.name, np.nan) for r in rec]) ** 2
            elif isinstance(e, _C):
                v = lambda r, n: 0.0 if n == "0" else r["V"].get(n, np.nan)
                bal[f"Capacitor {e.name}"] = 0.5 * e.value * np.array([e.v0 if r is None else v(r, e.n1) - v(r, e.n2) for r in rec]) ** 2
        diss = np.array([0.0 if r is None else float(sum(r["energy"].values())) for r in rec])
        bal["Dissipated in the circuit"] = diss
        heat = np.array([s["H"] for s in states]) - states[0]["H"]
        gone = np.array([s.get("E_bath", 0.0) for s in states])
        fed = sd.length * np.array([s.get("E_heaters", 0.0) for s in states])
        bal["Heat in the coil"] = heat
        if np.any(gone):
            bal["Heat to the bath"] = gone
        if np.any(fed):
            bal["Brought by the heaters"] = -fed
        for nm, y in bal.items():
            curve("Energy balance", nm, "J", y)
        tot = sum(bal.values())
        curve("Energy balance", "Sum (should stay)", "J", tot)
        if "normal_length" in states[0]:  # a quench along the magnet: how far it has run, on how many unknowns, and the hottest cable's profile
            curve("Quench along the magnet", "Normal zone, all cables", "m", [s["normal_length"] for s in states])
            curve("Quench along the magnet", "Unknowns of the heat model", "", [s["unknowns"] for s in states])
            c = int(np.argmax(states[-1].get("T_all", states[-1]["T"])))  # among all cables of the heat model
            zz = np.linspace(0.0, quench.turn_length, 1201)
            pick = np.unique(np.linspace(0, len(states) - 1, 9).round().astype(int))[1:]
            for k in pick:
                ls = states[k]["lines"]
                data_profiles.append(dict(group="Temperature along the hottest cable", name=f"t = {1e3 * states[k]['t']:.1f} ms", unit="T (K)", xunit="z (m)",
                                          x=[float(v) for v in zz], y=[float(v) for v in ls["mesh"].eval(ls["coef"], np.full(len(zz), 4 * c), zz)]))  # fmt: skip
    data = dict(
        title=title if title is not None else coil.title, date=datetime.datetime.now().strftime("%y/%m/%d  %H:%M"),
        note=f"rebco_ai {__version__}, {sd.N} points and {nim - 1} images, {len(states)} times" + (", in the yoke" if sd.iron is not None else ", no iron"),
        mirror=[px, py],
        coil=dict(cells=_pack(1e3 * cells, "<f4"), n=len(cells), turn=_pack(sd.turn, "<i4"), block=_pack(sd.block, "<i4"),
                  outline=_pack(1e3 * np.array([t_.corners() for t_ in sd.turns]), "<f4")),
        frames=dict(t=[float(v) for v in t], I=[float(v) for v in cur], q=q, curves=curves),
    )  # fmt: skip
    for c in data_profiles:
        data["frames"]["curves"].append(dict(id=f"c{len(data['frames']['curves'])}", **c))
    if circuit is not None:
        data["circuit"] = circuit
    if quench is not None:  # the classical hot-spot curves: temperature against the MIITs, from no field to the peak field
        from ..em2d.strand_quench import miits

        Tm = np.geomspace(quench.T0, 400.0, 80)
        Bpk = max(float(np.hypot(s["B"][:, 0], s["B"][:, 1]).max()) for s in states)
        for nm in sorted({coil.conductor[t_.group].name for t_ in sd.turns}):
            k = next(j for j, t_ in enumerate(sd.turns) if coil.conductor[t_.group].name == nm)
            for Bv in np.linspace(0.0, Bpk, miits_fields):
                mi = miits(quench.A_cu[k], quench.A_sc[k], Bv, Tm, quench.rrr)
                data["frames"]["curves"].append(dict(id=f"c{len(data['frames']['curves'])}", group="MIITs curves", name=f"{nm} at {Bv:.1f} T", unit="T (K)",
                                                     xunit="MIITs (MA\u00b2s)", x=[float(v) for v in 1e-6 * mi], y=[float(v) for v in Tm]))  # fmt: skip
    page = Path(__file__).with_name("viewer.html").read_text()
    path = Path(path)
    path.write_text(page.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))
    return path


def write_quench_3d_viewer(model, states, path, title=None, max_frames=120, points=200):
    """Write the page that shows a quench model along the magnet in three dimensions: ``model`` an
    ``em2d.strand_quench_z.QuenchAlong`` or its reduced form ``QuenchFronts``, and the states it stepped through.
    Returns the path.

    Every half-turn of the heat model is a bar with the cable's cross-section, coloured by its temperature along z
    (the mean over the cable's lines; in the reduced model the mean of a segment, which is below the hot spot) or, for
    ``QuenchFronts``, by the share that is normal; the heater strips lie on the faces they cover, their heated
    sections coloured by the strip's temperature and what is copper-plated between them in copper. The page has the
    time slider and a movie, a cut through the magnet at any z, the length drawn compressed (a magnet is some hundred
    times longer than wide), the elements along z, and the current, the resistive voltage, the quench resistance,
    the hot spot and the normal length as curves with the detection marked.
    The temperatures are read at the nodes of the reduced model's mesh, or for the adaptive model at ``points``
    places along z and the ends of the heated sections. max_frames: more states than this are thinned evenly."""
    import base64

    from .. import __version__

    q = model
    if len(states) > max_frames:
        states = [states[k] for k in np.unique(np.linspace(0, len(states) - 1, max_frames).round().astype(int))]
    L, nc = q.turn_length, q.nc
    fronts = "fronts" in states[0]
    if hasattr(q, "_zn"):
        z = np.asarray(q._zn, float)
    else:
        z = [np.linspace(0.0, L, points + 1)]
        for pat in q._pattern:
            if pat is not None:
                k = np.arange(np.floor(-pat[2] / pat[1]) - 1, np.ceil((L - pat[2]) / pat[1]) + 1)
                z.append(np.r_[pat[2] + k * pat[1], pat[2] + k * pat[1] + pat[0]])
        z = np.unique(np.concatenate(z))
        z = z[(z >= 0.0) & (z <= L)]
        z = z[np.r_[True, np.diff(z) > 1e-9 * L]]
    nz, eps = len(z), 1e-7 * L
    ln, sh = q._cable_lines, q._share_line  # (cables, k)
    k = ln.shape[1]
    lines = np.broadcast_to(ln[:, None, :], (nc, nz, k)).ravel()
    zz = np.broadcast_to(z[None, :, None], (nc, nz, k)).ravel()
    T = np.empty((len(states), nc, nz))
    for f, s in enumerate(states):
        m, c = s["lines"]["mesh"], s["lines"]["coef"]
        T[f] = (m.eval(c, lines, zz).reshape(nc, nz, k) * sh[ln][:, None, :]).sum(axis=2)
    pack = lambda a, kind: base64.b64encode(np.ascontiguousarray(a, kind).tobytes()).decode()
    quant = lambda a, step: np.clip(np.round(np.asarray(a) / step), 0, 65535)
    Tmax = float(max(np.nanmax(np.r_[s["T_max"], T[f].max()]) for f, s in enumerate(states)))
    qty = [dict(label="Temperature", unit="K", bits=16, step=0.02, offset=0.0, lo=round(float(q.T0), 2), hi=float(np.ceil(max(Tmax, q.T0 + 1.0))), log=True, data=pack(quant(T, 0.02), "<u2"))]
    if fronts:
        cc, zc = np.repeat(np.arange(nc), nz), np.tile(z, nc)
        w = np.array([q._shares(s["fronts"]["tab"], 0.0, cc, zc)[0].reshape(nc, nz) for s in states])
        qty.append(dict(label="Normal share", unit="", bits=8, step=1.0 / 255.0, offset=0.0, lo=0.0, hi=1.0, log=False, data=pack(np.round(255.0 * np.clip(w, 0.0, 1.0)), "u1")))
    P = np.asarray(q.heat.p)[:, :2]
    heaters = []
    for h, hl, pat in zip(q.heaters, q._heater_lines, q._pattern, strict=True):
        nodes = np.asarray(h["nodes"])
        hl = np.asarray(hl).reshape(len(nodes), -1)
        ends = P[nodes]  # (pieces, 2, 2)
        cen = P[: 4 * nc].reshape(nc, 4, 2).mean(axis=1)
        mid = cen[np.argmin(np.linalg.norm(0.5 * (ends[:, 0] + ends[:, 1])[:, None, :] - cen[None, :, :], axis=2), axis=1)]  # the cable under each piece
        t = ends[:, 1] - ends[:, 0]
        n = np.column_stack([t[:, 1], -t[:, 0]]) / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-30)[:, None]
        n *= np.sign(((0.5 * (ends[:, 0] + ends[:, 1]) - mid) * n).sum(axis=1))[:, None]
        ze = np.column_stack([z[:-1] + eps, z[1:] - eps])  # both ends of every element: a strip's lines may jump at a node
        li = np.broadcast_to(hl[:, None, None, :], (len(nodes), nz - 1, 2, hl.shape[1])).ravel()
        zi = np.broadcast_to(ze[None, :, :, None], (len(nodes), nz - 1, 2, hl.shape[1])).ravel()
        Th = np.array([s["lines"]["mesh"].eval(s["lines"]["coef"], li, zi).reshape(len(nodes), nz - 1, 2, -1).mean(axis=3) for s in states])
        heaters.append(dict(pieces=np.round(np.column_stack([ends[:, 0], ends[:, 1], 4e-4 * n]), 6).tolist(), pattern=None if pat is None else [float(x) for x in pat], data=pack(quant(Th, 0.02), "<u2")))
        qty[0]["hi"] = float(np.ceil(max(qty[0]["hi"], Th.max())))
    t = np.array([s["t"] for s in states])
    Iw = np.array([np.atleast_1d(s["Iw"])[0] for s in states])
    Rq = np.array([np.atleast_1d(s["R_quench"])[0] for s in states])
    hot = np.array([np.nanmax(np.r_[s["T_max"], np.nan if "T_hot" not in s else np.nanmax(np.r_[s["T_hot"], -np.inf])]) for s in states])
    num = lambda a: [None if not np.isfinite(v) else float(v) for v in np.asarray(a, float)]
    curves = [dict(label="Current", short="I", unit="A", y=num(Iw)), dict(label="Hot spot", short="hot spot", unit="K", y=num(hot)),
              dict(label="Resistive voltage", unit="V", y=num(Rq * Iw)), dict(label="Quench resistance", unit="mohm", y=num(1e3 * Rq)),
              dict(label="Normal length, all half-turns", unit="m", y=num([s["normal_length"] for s in states]))]  # fmt: skip
    if len(q.heaters):
        curves.append(dict(label="Heater strips, hottest", unit="K", y=num([np.max(s["T_heaters"]) for s in states])))
    events, d = [], getattr(q, "detection", None)
    if d is not None:
        events += [dict(t=float(d[key]), label=lab) for key, lab in (("t_detect", "detected"), ("t_valid", "validated")) if d.get(key) is not None]
    events += [dict(t=float(h["t_fire"]), label="heaters fire") for h in q.heaters[:1] if np.isfinite(h["t_fire"]) and t[0] < h["t_fire"] <= t[-1]]
    notes = [f"{nc} half-turns of {L:g} m, {nz - 1} places along each; {len(states)} times.",
             "The reduced model: a segment's temperature is its mean; the hot spot is followed separately (curve)." if fronts else "The adaptive model, read at fixed places along z.",
             "Drag: turn. Shift and drag: move. Wheel: zoom.", f"rebco_ai {__version__}"]  # fmt: skip
    data = dict(title=title or "quench along the magnet", z=np.round(z, 6).tolist(), cables=[np.round(tn.corners(), 6).ravel().tolist() for tn in q._full], t=t.tolist(), quantities=qty, heaters=heaters,
                curves=curves, events=events, notes=notes)  # fmt: skip
    page = (Path(__file__).parent / "viewer3d.html").read_text(encoding="utf-8").replace("/*DATA*/", json.dumps(data).replace("</", "<\\/"))
    path = Path(path)
    path.write_text(page, encoding="utf-8")
    return path
