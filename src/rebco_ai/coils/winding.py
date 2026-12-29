"""A coil in 3D as an object: a path, the conductor wound along it, the contact from turn to turn and the terminals
(``docs/dev/COIL_INTERFACE.md`` step 3, DECISIONS D75).

    Pancake, Racetrack   paths: where the turns lie (``windings.spiral_winding``, ``racetrack_winding``)
    Winding              a conductor on one path or several, with its contacts and terminals; its ``model()`` is
                         the ``Model3D`` that ``benchmarks.pancake3d`` and ``racetrack_quench`` put together by hand

A path is an object of its own that a winding is given, and no model asks which kind it is: a further path (a
straight cable, a cable on a spline, a flared end, a cos-theta or canted winding) is a further class with
``sheet()``, ``pitch`` and ``turns``. A winding is a ``conductors.tape_cables.TapeCable``, the mesh, the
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
        kw: ``region``, ``cells`` of ``spiral_winding``."""
        return spiral_winding(self.r_in, self.pitch, self.turns, height, int(n_along), n_across, z0=self.z0, ccw=self.ccw, theta0=self.theta0, **kw)

    def section(self, height, group):
        """The path in its natural plane, for ``Winding.cross_section``: the turns (``coils.Turn``) with their
        block number ``group``, the metric, the symmetry and the turns' lengths (None where the metric gives them).
        A pancake: the r-z plane, every turn a line along z at the mean radius of the spiral's turn."""
        from .cross_section import CableEnvelope, Turn

        outline = CableEnvelope(height, self.pitch, self.pitch)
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
        height. kw: ``region``, ``refine``, ``cells`` of ``racetrack_winding``."""
        n_arc, n_straight = n_along
        return racetrack_winding(self.r_in, self.straight, self.pitch, self.turns, height, n_arc, n_straight, n_across, z0=self.z0, ccw=self.ccw, **kw)

    def section(self, height, group):
        """As ``Pancake.section``. A racetrack: the plane through the middle of its straights, with the plane's x
        the winding's y and the plane's y its z. The turns at +x are given; the return legs at -x are their images
        with the current reversed (symmetry (-1, 0)), and a turn's length is 2 straight + 2 pi rho of both legs
        and both ends."""
        from .cross_section import CableEnvelope, Turn

        outline = CableEnvelope(height, self.pitch, self.pitch)
        rho = self.r_in + self.pitch * (np.arange(round(self.turns)) + 1.0)
        return [Turn(outline, float(rk), self.z0, 0.5 * np.pi, group) for rk in rho], "cartesian", (-1, 0), list(2.0 * self.straight + 2.0 * np.pi * rho)

    def info(self):
        return dict(type="Racetrack", r_in=self.r_in, straight=self.straight, pitch=self.pitch, turns=self.turns, z0=self.z0, ccw=self.ccw)


class Winding(TapeCable):
    """path: a path (``Pancake``, ``Racetrack``) or a list of them, one sheet each (a double pancake is two).
    conductor: what is wound, a ``Tape`` or a sheet law, one for all paths or a list with one per path; the tape's
        width is the sheet's height (``height=`` where the conductor does not say).
    contact: the resistance times area between a turn and the next (ohm m^2), None for insulated turns. It is a
        property of how the coil was wound, as a cable's contact is of the cable.
    terminals: where the current enters and leaves, a list of dict(name, end="inner" or "outer", paths=None (all) or
        the indices of the paths, rho (ohm m^2, the terminal's contact layer), ground=False): the innermost or
        outermost turn of those paths under one electrode.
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
        for c in each:
            answer = getattr(c, "in_cross_section", None)  # a bare sheet law is the smallest conductor: one sheet
            if answer is not None and answer().count != 1:
                raise NotImplementedError("a cable of several tapes carried along a winding's path is not built: one tape per path")
        h = _width(each[0], height, "Winding")
        built = [p.sheet(h, n_along, n_across, **mesh) for p in self.paths]
        m = built[0][0] if len(built) == 1 else join_meshes([b[0] for b in built], regions="part")
        self.sheets, self.height = [b[1] for b in built], h
        self.s_tri = np.concatenate([b[1]["s_tri"] for b in built])
        self.path_of_tri = np.concatenate([np.full(b[0].Ne, k) for k, b in enumerate(built)])
        self.terminals = [dict(t) for t in terminals]
        for t in self.terminals:
            if t.get("end") not in ("inner", "outer") or "name" not in t or "rho" not in t:
                raise ValueError("a terminal is dict(name=, end='inner' or 'outer', rho=, paths=None, ground=False)")
        tape = {"tape": each[0], **{f"path {k}": c for k, c in enumerate(each)}}
        super().__init__(m, {}, tape, {k: f"path {k}" for k in range(len(built))}, [((k,), (k,)) for k in range(len(built))], contact, None, 2, name)

    def network(self):
        """The contact of every sheet with itself one turn further on, as ``Model3D(contacts=)`` takes it: faces
        between half a pitch and one and a half pitches apart, each pair once. Empty for insulated turns."""
        if self.contact is None:
            return []
        return [dict(regions=(k, k), rho=float(self.contact), gap=1.5 * p.pitch, gap_min=0.5 * p.pitch, oneside=True) for k, p in enumerate(self.paths)]

    def electrodes(self):
        """The terminals as ``Model3D(electrodes=)`` takes them."""
        out = []
        for t in self.terminals:
            on = np.zeros(len(self.s_tri), bool)
            for k in range(len(self.paths)) if t.get("paths") is None else t["paths"]:
                here = self.path_of_tri == k
                on |= here & ((self.s_tri < 1) if t["end"] == "inner" else (self.s_tri > self.paths[k].turns - 1))
            el = dict(name=t["name"], sheet_triangles=np.nonzero(on)[0], rho=float(t["rho"]))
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

        parts = [p.section(self.height, k) for k, p in enumerate(self.paths)]
        metric, symmetry = parts[0][1], parts[0][2]
        if any((m, s) != (metric, symmetry) for _, m, s, _ in parts):
            raise NotImplementedError("the paths of this winding do not share one plane and symmetry: no single cross-section")
        turns = [t for part in parts for t in part[0]]
        lengths = None if parts[0][3] is None else [v for part in parts for v in part[3]]
        cond = {k: self.conductors[f"path {k}"] for k in range(len(self.paths))}
        return CrossSection.symmetric(turns, dict.fromkeys(cond, 1.0), dict.fromkeys(cond, (1, 1)), cond, symmetry, metric=metric, contact=self.contact, turn_length=lengths)

    def model(self, **kw):
        """``Model3D`` of the winding. kw goes to ``Model3D``; ``contacts=`` and ``electrodes=`` there are added to
        the winding's own."""
        from ..em3d.model import Model3D

        con = self.network() + list(kw.pop("contacts", None) or [])
        el = self.electrodes() + list(kw.pop("electrodes", None) or [])
        return Model3D(self.mesh, self.laws(), contacts=con or None, electrodes=el or None, **kw)

    def heat(self, model, T0, between=None, shells=None, **kw):
        """The heat model of the winding and its coupling to ``model`` (this winding's ``model()``),
        ``quench.sheets3d.Conduction``: every path a shell of its conductor's layup, and the turns exchanging heat
        through what lies between two wraps.

        T0: the start temperature (K). between: (thickness in m, thermal law) of the layer between two wraps, e.g.
        (10e-6, thermal.SS316()); None: the turns exchange no heat. It is made on the faces of the turn-to-turn
        contact, so a winding without ``contact`` has none to offer and is refused. shells: {path: (thermal law,
        thickness)} where the conductors do not bring their layup (``Tape(law, layup)`` does, D70). Further
        keywords go to ``Conduction.on_model``: terminals and other bodies (``interfaces``, ``extra_nodes``,
        ``extra_blocks``, ``fixed``), a heat mesh of its own, ``dT_max``, ``T_stop``."""
        from ..quench.sheets3d import Conduction

        contacts = dict(kw.pop("contacts", None) or {})
        if between is not None:
            if self.contact is None:
                raise NotImplementedError("heat between the turns is made on the faces of the turn-to-turn contact: a winding without contact has none")
            for k in range(len(self.paths)):
                contacts.setdefault(k, dict(layer=between, name=f"path {k} turn to turn"))
        return Conduction.on_model(model, shells, T0=T0, contacts=contacts or None, **kw)

    def info(self):
        cond = {role: (c.info() if hasattr(c, "info") else type(c).__name__) for role, c in self.conductors.items() if role in set(self.roles.values())}
        return dict(type="Winding", name=self.name, paths=[p.info() for p in self.paths], height_m=self.height, triangles=int(self.mesh.Ne), conductors=cond,
                    contact_ohm_m2=self.contact, terminals=[dict(name=t["name"], end=t["end"], paths=t.get("paths"), rho_ohm_m2=float(t["rho"]), ground=bool(t.get("ground", False))) for t in self.terminals])  # fmt: skip
