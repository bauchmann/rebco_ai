"""A coil in 3D as an object: a path, the conductor wound along it, the contact from turn to turn and the terminals
(``docs/dev/COIL_INTERFACE.md`` step 3, DECISIONS D75).

    Pancake, Racetrack   paths: where the turns lie (``windings.spiral_winding``, ``racetrack_winding``)
    coils.paths          further paths: ``Straight``, ``Spline``, ``FlaredRacetrack``, ``CantedCosTheta``
    Winding              a conductor on one path or several, with its contacts and terminals; its ``model()`` is
                         the ``Model3D`` that ``benchmarks.pancake3d`` and ``racetrack_quench`` put together by hand

A path is an object of its own that a winding is given, and no model asks which kind it is: a further path (the
ends of a cos-theta coil) is a further class with ``sheet()``, ``pitch`` and ``turns``. A path may say two more
things, which the pancakes answer by default: ``wraps`` (True: a turn lies against the next, so a turn-to-turn
contact has faces) and ``terminal_turns`` (1: the part of the turn coordinate under a terminal at each end). A winding is a ``conductors.tape_cables.TapeCable``, the mesh, the
conductors and the contacts of a cable, in which a sheet touches ITSELF one turn further on."""

import numpy as np

from ..conductors.tape_cables import TapeCable, _width
from ..em3d.mesh import join_meshes
from .windings import racetrack_winding, spiral_winding

__all__ = ["Pancake", "Racetrack", "Winding"]


class Pancake:
    """A spiral pancake: ``turns`` turns outwards from the radius r_in, ``pitch`` from one turn to the next (the
    tape and what lies between two wraps), the tape's lower edge at z0. ccw: the sense in which the radius grows
    (the two halves of a double pancake wind in opposite senses); theta0: the angle of the inner end."""

    def __init__(self, r_in, pitch, turns, z0=0.0, ccw=True, theta0=0.0):
        self.r_in, self.pitch, self.turns, self.z0, self.ccw, self.theta0 = float(r_in), float(pitch), turns, float(z0), bool(ccw), float(theta0)

    def sheet(self, height, n_along, n_across, **kw):
        """(mesh, info) of the tape's mid-surface: n_along elements per turn, n_across over the tape's height.
        kw: ``region``, ``cells``, ``offset`` of ``spiral_winding``."""
        return spiral_winding(self.r_in, self.pitch, self.turns, height, int(n_along), n_across, z0=self.z0, ccw=self.ccw, theta0=self.theta0, **kw)

    def section(self, height, group, thickness=None):
        """The path in its natural plane, for ``Winding.cross_section``: the turns (``coils.Turn``) with their
        block number ``group``, the metric, the symmetry and the turns' lengths (None where the metric gives them).
        A pancake: the r-z plane, every turn a line along z at the mean radius of the spiral's turn.
        thickness: of the bare conductor (m) where it is a cable of several tapes, whose lines then lie as far
        apart as its tapes; the rest of the pitch is the turn's insulation."""
        from .cross_section import Turn

        outline = _outline(height, self.pitch, thickness)
        r = self.r_in + self.pitch * (np.arange(round(self.turns)) + 1.0)
        return [Turn(outline, self.z0, float(rk), 0.0, group) for rk in r], "axi", (0, 0), None

    def info(self):
        return dict(type="Pancake", r_in=self.r_in, pitch=self.pitch, turns=self.turns, z0=self.z0, ccw=self.ccw)


class Racetrack:
    """A spiral racetrack pancake: per turn two straights of length ``straight`` along x and two half circles,
    outwards from r_in by ``pitch`` per turn (``racetrack_winding``)."""

    def __init__(self, r_in, straight, pitch, turns, z0=0.0, ccw=True):
        self.r_in, self.straight, self.pitch, self.turns, self.z0, self.ccw = float(r_in), float(straight), float(pitch), turns, float(z0), bool(ccw)

    def sheet(self, height, n_along, n_across, **kw):
        """(mesh, info): n_along = (elements per half circle, elements per straight), n_across over the tape's
        height. kw: ``region``, ``refine``, ``cells``, ``offset`` of ``racetrack_winding``."""
        n_arc, n_straight = n_along
        return racetrack_winding(self.r_in, self.straight, self.pitch, self.turns, height, n_arc, n_straight, n_across, z0=self.z0, ccw=self.ccw, **kw)

    def section(self, height, group, thickness=None):
        """As ``Pancake.section``. A racetrack: the plane through the middle of its straights, with the plane's x
        the winding's y and the plane's y its z. The turns at +x are given; the return legs at -x are their images
        with the current reversed (symmetry (-1, 0)), and a turn's length is 2 straight + 2 pi rho of both legs
        and both ends."""
        from .cross_section import Turn

        outline = _outline(height, self.pitch, thickness)
        rho = self.r_in + self.pitch * (np.arange(round(self.turns)) + 1.0)
        return [Turn(outline, float(rk), self.z0, 0.5 * np.pi, group) for rk in rho], "cartesian", (-1, 0), list(2.0 * self.straight + 2.0 * np.pi * rho)

    def info(self):
        return dict(type="Racetrack", r_in=self.r_in, straight=self.straight, pitch=self.pitch, turns=self.turns, z0=self.z0, ccw=self.ccw)


def _outline(height, pitch, thickness):
    from .cross_section import CableEnvelope

    if thickness is None:
        return CableEnvelope(height, pitch, pitch)
    return CableEnvelope(height, thickness, thickness, 0.0, 0.5 * (pitch - thickness))


def _wound(c):
    """(tapes, distance between them, the tape, the contact between them) of what is wound along a path."""
    if getattr(c, "N", None) is not None and hasattr(c, "d") and getattr(c, "kind", None) == "stack":
        if c.mesh is not None:
            raise ValueError("a Stack with a period (L=) is a straight cable with its own mesh: wind Stack(tape, N, d), which is its cross-section only")
        return c.N, c.d, c.conductors["tape"], c.contact
    if hasattr(c, "touching") and hasattr(c, "roles"):  # a cable with its own mesh of one period: laid along the path as it is
        return c.tapes, None, c.conductors.get("filament", c.conductors.get("tape")), c.contact
    return 1, 0.0, c, None


class Winding(TapeCable):
    """path: a path (``Pancake``, ``Racetrack``, those of ``coils.paths``) or a list of them, one sheet each (a double
        pancake is two).
    conductor: what is wound, a ``Tape`` or a sheet law, one for all paths or a list with one per path; the tape's
        width is the sheet's height (``height=`` where the conductor does not say). Or a cable of several tapes,
        ``conductors.tape_cables.Stack(tape, N, d, contact=)`` without a period: every tape a sheet of its own, d
        apart and centred on the path's line, all of them under the terminals. The stack's ``contact`` is between
        its tapes within a turn; the winding's ``contact`` is then between the outermost tape of a turn and the
        innermost of the next, which are pitch - (N - 1) d apart.
        Or a cable whose tapes change places, with its mesh of one period: ``Roebel``, ``T2`` or ``Helical`` of
        ``conductors.tape_cables``, laid along an open path (``Straight``, ``Spline``) whose length is a whole
        number of the cable's periods (``coils.cable_path``): the cable's own mesh, regions, conductors and
        contacts (``n_along``, ``n_across`` and ``height`` are then the cable's, not the winding's), every tape
        under the terminals at the path's two ends. ``direction`` is the unit vector along each triangle's tape.
    contact: the resistance times area between a turn and the next (ohm m^2), None for insulated turns. It is a
        property of how the coil was wound, as a cable's contact is of the cable. Refused on a path whose turns do
        not lie against each other (``path.wraps`` False: a straight cable, a spline, a canted winding).
    terminals: where the current enters and leaves, a list of dict(name, end="inner" or "outer", paths=None (all) or
        the indices of the paths, rho (ohm m^2, the terminal's contact layer), ground=False): the innermost or
        outermost turn of those paths under one electrode. On an open path (``Straight``, ``Spline``) "inner" is its
        start and "outer" its end, "start" and "end" say the same, and the electrode covers the length the path
        gives (``terminal=`` there).
    n_along, n_across: elements along a turn (as the path counts them) and over the tape's height; further keywords
        go to the path's ``sheet``.

    ``model()`` is the ``Model3D`` with the conductors, the turn-to-turn contacts and the electrodes; ``s_tri`` is
    the turn coordinate of every triangle (0 at the inner end) and ``path_of_tri`` its path; ``sheets`` are the
    paths' own records (``windings``)."""

    kind = "winding"

    def __init__(self, path, conductor, contact=None, terminals=(), height=None, n_along=30, n_across=4, name=None, **mesh):
        self.paths = list(path) if isinstance(path, (list, tuple)) else [path]
        each = list(conductor) if isinstance(conductor, (list, tuple)) else [conductor] * len(self.paths)
        if len(each) != len(self.paths):
            raise ValueError(f"{len(self.paths)} paths and {len(each)} conductors: give one conductor, or one per path")
        self.wound = each
        self.cables = [_wound(c) for c in each]  # per path: (tapes, their distance, the tape, the contact between them)
        self.carried = [c if d is None else None for c, (_, d, _, _) in zip(each, self.cables, strict=True)]  # per path: the cable laid along it as it is
        for p, (N, d, _, _) in zip(self.paths, self.cables, strict=True):
            if d is not None and N > 1 and not p.pitch > (N - 1) * d:
                raise ValueError(f"a cable of {N} tapes {d:g} m apart does not fit in a pitch of {p.pitch:g} m")
            if contact is not None and not getattr(p, "wraps", True):
                raise ValueError(f"a turn-to-turn contact on a {type(p).__name__}: its turns do not lie against each other, so the contact has no faces (contact=None)")
        h = height if height is not None and all(c is not None for c in self.carried) else _width(self.cables[0][2], height, "Winding")
        built, of_path, role_of = [], [], {}  # the meshes one after the other, each with the path it lies on
        records, rec_path = [], []  # a record per mesh region: a tape's sheet, or a region of a cable laid as it is
        for k, (p, (N, d, _, _)) in enumerate(zip(self.paths, self.cables, strict=True)):
            if self.carried[k] is not None:
                from .cable_path import cable_along

                cm, ci = cable_along(p, self.carried[k])
                ci.setdefault("tape_of_tri", np.zeros(cm.Ne, int))
                built.append((cm, ci))
                of_path.append(k)
                for r in ci["regions"]:  # the cable's own region numbers, in the order of the winding's
                    role_of[len(records)] = self.carried[k].roles[r]
                    records.append(dict(ci, cable_region=r))
                    rec_path.append(k)
                continue
            for j in range(N):  # a tape alone lies on the path's line; the tapes of a cable d apart about it
                sm, si = p.sheet(h, n_along, n_across, **(mesh if N == 1 else dict(mesh, offset=(j - 0.5 * (N - 1)) * d)))
                built.append((sm, dict(si, tape_of_tri=np.full(sm.Ne, j))))
                of_path.append(k)
                records.append(si)
                rec_path.append(k)
        m = built[0][0] if len(built) == 1 else join_meshes([b[0] for b in built], regions="offset" if role_of else "part")
        self.sheets, self.height = records, h
        self.s_tri = np.concatenate([b[1]["s_tri"] for b in built])
        self.path_of_tri = np.concatenate([np.full(b[0].Ne, k) for k, b in zip(of_path, built, strict=True)])
        self.tape_of_tri = np.concatenate([b[1]["tape_of_tri"] for b in built])
        self.regions_of_path = [[r for r, q in enumerate(rec_path) if q == k] for k in range(len(self.paths))]  # a path's tapes from the inside out; a cable's regions
        self.terminals = [dict(t) for t in terminals]
        for t in self.terminals:
            if t.get("end") not in ("inner", "outer", "start", "end") or "name" not in t or "rho" not in t:
                raise ValueError("a terminal is dict(name=, end='inner' or 'outer', rho=, paths=None, ground=False)")
        tape = {"tape": self.cables[0][2], **{f"path {k}": c[2] for k, c in enumerate(self.cables)}}
        roles = {r: f"path {k}" for r, k in enumerate(rec_path)}
        for r, role in role_of.items():  # a cable's regions keep their conductors (filaments, grooves)
            roles[r] = f"path {rec_path[r]} {role}"
            tape[roles[r]] = self.carried[rec_path[r]].conductors[role]
        along = {"direction": np.vstack([b[1]["direction"] for b in built])} if all("direction" in b[1] for b in built) else {}
        super().__init__(m, along, tape, roles, [(tuple(rs), tuple(rs)) for rs in self.regions_of_path], contact, None, 2, name)

    def _contacts(self):
        """[(kind, path, the contact as ``Model3D(contacts=)`` takes it)], kind "cable" (two tapes of a turn) or
        "turn" (a turn and the next), in the order of ``network()``."""
        out = []
        for k, (p, (N, d, _, inside)) in enumerate(zip(self.paths, self.cables, strict=True)):
            rs = self.regions_of_path[k]
            if self.carried[k] is not None:  # the cable's own pairs of tapes that touch, on its regions here
                here = {self.sheets[r]["cable_region"]: r for r in rs}
                out += [("cable", k, dict(c, regions=tuple(here[r] for r in c["regions"]))) for c in self.carried[k].network()]
                continue
            inward = bool(getattr(p, "ccw", True))  # the sheets' normal points inwards on a path wound counter-clockwise
            if inside is not None:  # tape j against tape j + 1, d outside it: the pair seen from the tape whose normal points at the other
                for j in range(N - 1):
                    a, b = (rs[j + 1], rs[j]) if inward else (rs[j], rs[j + 1])
                    out.append(("cable", k, dict(regions=(a, b), rho=float(inside), gap=1.5 * d, gap_min=0.5 * d, oneside=True)))
            if self.contact is not None:  # the outermost tape of a turn against the innermost of the next
                D = p.pitch - (N - 1) * d
                a, b = (rs[0], rs[-1]) if inward else (rs[-1], rs[0])
                out.append(("turn", k, dict(regions=(a, b), rho=float(self.contact), gap=1.5 * D, gap_min=0.5 * D, oneside=True)))
        return out

    def network(self):
        """The contacts as ``Model3D(contacts=)`` takes them. Of a tape alone: the sheet with itself one turn further
        on, faces between half a pitch and one and a half pitches apart, each pair once. Of a cable: its tapes
        with their neighbours in the turn (the cable's contact), and the outermost tape of a turn with the
        innermost of the next (the winding's). Empty where both are insulated."""
        return [c for _, _, c in self._contacts()]

    def end_triangles(self, end, paths=None):
        """The triangles under a terminal at ``end`` ("inner" or "outer"; "start" or "end") of the paths ``paths``
        (None: all): the part of the turn coordinate that each path gives a terminal (``terminal_turns``)."""
        on = np.zeros(len(self.s_tri), bool)
        for k in range(len(self.paths)) if paths is None else paths:
            here = self.path_of_tri == k
            under = getattr(self.paths[k], "terminal_turns", 1)  # of the turn coordinate, at each end
            on |= here & ((self.s_tri < under) if end in ("inner", "start") else (self.s_tri > self.paths[k].turns - under))
        return np.nonzero(on)[0]

    def electrodes(self):
        """The terminals as ``Model3D(electrodes=)`` takes them."""
        out = []
        for t in self.terminals:
            el = dict(name=t["name"], sheet_triangles=self.end_triangles(t["end"], t.get("paths")), rho=float(t["rho"]))
            if t.get("ground"):
                el["ground"] = True
            out.append(el)
        return out

    def cross_section(self):
        """The winding in the plane its paths define, a ``coils.CrossSection``: r-z for pancakes, the plane through
        the straights for racetracks. Each path is a block (its number the path's index) of its conductor, every
        turn a line of the tape, and the winding's contact is the cross-section's, so that a 2D and a 3D model of
        one coil come from one description. All paths carry their current in the same sense. The reverse does not
        exist: a cross-section does not say how its ends are wound."""
        from .coil import CrossSection

        if any(c is not None for c in self.carried):
            raise NotImplementedError("a cable whose tapes change places along it has no single cross-section; a Stack has one")
        parts = [p.section(self.height, k, **({} if N == 1 else {"thickness": N * d})) for k, (p, (N, d, _, _)) in enumerate(zip(self.paths, self.cables, strict=True))]
        metric, symmetry = parts[0][1], parts[0][2]
        if any((m, s) != (metric, symmetry) for _, m, s, _ in parts):
            raise NotImplementedError("the paths of this winding do not share one plane and symmetry: no single cross-section")
        turns = [t for part in parts for t in part[0]]
        lengths = None if parts[0][3] is None else [v for part in parts for v in part[3]]
        cond = dict(enumerate(self.wound))
        return CrossSection.symmetric(turns, dict.fromkeys(cond, 1.0), {k: (N, 1) for k, (N, _, _, _) in enumerate(self.cables)}, cond, symmetry, metric=metric, contact=self.contact, turn_length=lengths)

    def model(self, **kw):
        """``Model3D`` of the winding. kw goes to ``Model3D``; ``contacts=`` and ``electrodes=`` there are added to
        the winding's own."""
        from ..em3d.model import Model3D

        con = self.network() + list(kw.pop("contacts", None) or [])
        el = self.electrodes() + list(kw.pop("electrodes", None) or [])
        return Model3D(self.mesh, self.laws(), contacts=con or None, electrodes=el or None, **kw)

    def heat(self, model, T0, between=None, shells=None, inside=None, **kw):
        """The heat model of the winding and its coupling to ``model`` (this winding's ``model()``),
        ``quench.sheets3d.Conduction``: every path a shell of its conductor's layup, and the turns exchanging heat
        through what lies between two wraps.

        T0: the start temperature (K). between: (thickness in m, thermal law) of the layer between two wraps, e.g.
        (10e-6, thermal.SS316()); None: the turns exchange no heat. It is made on the faces of the turn-to-turn
        contact, so a winding without ``contact`` has none to offer and is refused. inside: the same between the
        tapes of a cable within a turn, on the faces of the cable's own contact. shells: {path: (thermal law,
        thickness)} where the conductors do not bring their layup (``Tape(law, layup)`` does, D70). Further
        keywords go to ``Conduction.on_model``: terminals and other bodies (``interfaces``, ``extra_nodes``,
        ``extra_blocks``, ``fixed``), a heat mesh of its own, ``dT_max``, ``T_stop``."""
        from ..quench.sheets3d import Conduction

        contacts = dict(kw.pop("contacts", None) or {})
        for i, spec in self._heat_contacts(between, inside).items():
            contacts.setdefault(i, spec)
        if shells is not None:  # a path's shell is that of each of its tapes
            shells = {r: v for k, v in shells.items() for r in self.regions_of_path[k]}
        return Conduction.on_model(model, shells, T0=T0, contacts=contacts or None, **kw)

    def _heat_contacts(self, between, inside):
        """{index of the winding's contact in ``network()``: the thermal layer on its faces}."""
        if between is not None and self.contact is None:
            raise NotImplementedError("heat between the turns is made on the faces of the turn-to-turn contact: a winding without contact has none")
        if inside is not None and not any(c[3] is not None for c in self.cables):
            raise NotImplementedError("heat between the tapes of a cable is made on the faces of the cable's own contact: Stack(tape, N, d, contact=)")
        out = {}
        for i, (kind, k, _) in enumerate(self._contacts()):
            layer = between if kind == "turn" else inside
            if layer is not None:
                out[i] = dict(layer=layer, name=f"path {k} turn to turn" if kind == "turn" else f"path {k} contact {i} in the cable")
        return out

    def info(self):
        cond = {role: (c.info() if hasattr(c, "info") else type(c).__name__) for role, c in self.conductors.items() if role in set(self.roles.values())}
        return dict(type="Winding", name=self.name, paths=[p.info() for p in self.paths], tapes_per_turn=[c[0] for c in self.cables], tape_distance_m=[c[1] for c in self.cables],
                    cable_contact_ohm_m2=[c[3] for c in self.cables], height_m=self.height, triangles=int(self.mesh.Ne), conductors=cond,
                    contact_ohm_m2=self.contact, terminals=[dict(name=t["name"], end=t["end"], paths=t.get("paths"), rho_ohm_m2=float(t["rho"]), ground=bool(t.get("ground", False))) for t in self.terminals])  # fmt: skip
