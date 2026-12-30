"""A magnet of 3D windings: several ``coils.Winding`` in one ``Model3D``, with their yoke (``em3d.iron.Iron3D``), their
images and their circuit (``docs/dev/COIL_INTERFACE.md`` step 5, DECISIONS D75 and D76). ``coils.Magnet(windings, ...)``
returns this object."""

import numpy as np

from ..em3d import mortar
from ..em3d.mesh import join_meshes
from .coil import NotSupported, _named_any
from .winding import Winding

__all__ = ["Magnet3D"]


class Magnet3D:
    """coils: one ``coils.Winding``, a list of them or {name: winding}; a list is named "coil1", "coil2", ...
    iron: an ``em3d.iron.Iron3D`` (the yoke as it is given to ``Model3D(iron=)``), None for none. Windings with
        terminals or turn-to-turn contacts take it too (0.122.51; since 0.122.54 with the iron's vector potential from
        its boundary data, consistent with its flux through closed currents).
    images: the model's images, [(R, t, s)] of ``linalg.hmat_point`` (mirror planes, sectors); the windings are then
        the fundamental domain, and a yoke brings the same images itself.
    circuit: how the coils are supplied, as in 2D (D76).
        None         all coils in series on one supply, "magnet"
        "separate"   a supply per coil, of the coil's name
        a ``circuits.Network``   its windings are the supplies, each the coil of its name

    The windings stay what they are (their paths, conductors, contacts and terminals); the magnet puts them into one
    mesh (``mesh``; ``coil_of_tri``, ``path_of_tri``, ``s_tri`` per triangle; ``regions_of`` = {coil: its mesh
    regions, one per tape of every path}) and names their terminals "coil: terminal". The coils are coupled through the field
    and the yoke, and through their joints.
    joints: resistive joints between two coils, through which the current of one passes into the other, a list of
        dict(between=(coil, coil), rho=, name=None) with either
        gap=    a lap joint: the tapes of the two coils lie face to face ``gap`` (m) apart, and wherever they do
                (between half and one and a half times ``gap``, along their normal) the current crosses a contact
                of resistance times area rho (ohm m^2). The windings are placed so that they face; no connecting
                piece is made, and a joint whose coils do not face anywhere (over less than a triangle of theirs)
                is refused. Its area is in ``joints``: compare it with the area meant.
        ends=   (end of the first, end of the second), "inner" or "outer" as a terminal's: a piece at one
                potential that touches both ends through a layer of rho each, over the part of the turn coordinate
                a terminal covers there. It is an electrode that carries no current, named "joint: name"; the
                piece itself has no resistance and no place in space (the two pancakes of a double pancake, whose
                inner turns lie side by side and do not face). paths=(of the first, of the second), each None
                (all) or the indices of the paths.
        Coils that are joined are supplied as one: ``groups`` are the sets of them, and under "separate" or a
        network a group of several is one supply, named "a+b" after its coils.

    How a coil takes its supply's current: through its terminals. The first terminal that is not grounded of a
    coil, or of a group of joined coils, is where the supply's current enters, and the coil or the group needs a
    grounded terminal for it to leave. Further terminals that are not grounded are taps at no current (the "mid" of
    a double pancake). ``currents(I)`` is that as ``Model3D.run(electrode_currents=)`` takes it; with a network,
    ``run(network=magnet.network(model))``."""

    def __init__(self, coils, iron=None, circuit=None, images=None, joints=None):
        from ..circuits import Network

        self.coils = _named_any(coils, Winding, "a coils.Winding, a list of them or {name: winding}")
        self.iron, self.images, self.circuit = iron, images, circuit
        names, ws = list(self.coils), list(self.coils.values())
        self.mesh = ws[0].mesh if len(ws) == 1 else join_meshes([w.mesh for w in ws], regions="offset")
        r0 = np.cumsum([0] + [len(w.sheets) for w in ws])
        p0 = np.cumsum([0] + [len(w.paths) for w in ws])
        t0 = np.cumsum([0] + [w.mesh.Ne for w in ws])
        self.regions_of = {n: list(range(r0[k], r0[k + 1])) for k, n in enumerate(names)}
        self.coil_of_tri = np.concatenate([np.full(w.mesh.Ne, k) for k, w in enumerate(ws)])
        self.path_of_tri = np.concatenate([w.path_of_tri + p0[k] for k, w in enumerate(ws)])
        self.s_tri = np.concatenate([w.s_tri for w in ws])
        self._laws, self._contacts, self._electrodes, self.inlet = {}, [], [], {}
        self._tri0 = dict(zip(names, t0[:-1], strict=True))
        joints = [dict(j) for j in joints or []]
        group = {n: n for n in names}  # joined coils are supplied as one: each coil's group is named by its first coil
        for i, j in enumerate(joints):
            j.setdefault("name", f"joint{i + 1}")
            if len(j.get("between", ())) != 2 or "rho" not in j or ("gap" in j) == ("ends" in j):
                raise ValueError("a joint is dict(between=(coil, coil), rho=, name=None) with gap= (a lap: the tapes face each other that far apart) or ends=(end, end) (a piece at one potential over both ends)")
            a, b = j["between"]
            if a not in self.coils or b not in self.coils or a == b:
                raise ValueError(f"joint {j['name']!r}: between two different coils of {names}, not {tuple(j['between'])}")
            ga, gb = group[a], group[b]
            if ga == gb:
                raise NotSupported(f"joint {j['name']!r}: the coils {a!r} and {b!r} are joined already. A second way for the current between two coils shares it by the model's own equations, but which terminal then takes the supply's current is not defined here")
            keep, drop = (ga, gb) if names.index(ga) < names.index(gb) else (gb, ga)
            group = {n: (keep if g == drop else g) for n, g in group.items()}
        self.groups = [[n for n in names if group[n] == g] for g in names if g in group.values()]
        fed = set()
        for k, (n, w) in enumerate(self.coils.items()):
            self._laws.update({r + r0[k]: law for r, law in w.laws().items()})
            self._contacts += [dict(c, regions=tuple(r + r0[k] for r in c["regions"])) for c in w.network()]
            for el in w.electrodes():
                self._electrodes.append(dict(el, name=f"{n}: {el['name']}", sheet_triangles=el["sheet_triangles"] + t0[k]))
                if not el.get("ground") and group[n] not in fed:
                    self.inlet[n] = self._electrodes[-1]["name"]
                    fed.add(group[n])
        self.joints = [self._joint(j) for j in joints]
        each = {"+".join(g): g for g in self.groups}
        if circuit is None:
            self.supplies = {"magnet": names}
        elif isinstance(circuit, str):
            if circuit != "separate":
                raise ValueError(f"circuit is None (in series), 'separate' or a circuits.Network, not {circuit!r}")
            self.supplies = each
        elif isinstance(circuit, Network):
            w = [e.name for e in circuit.windings]
            if sorted(w) != sorted(each):
                raise ValueError(f"the network's windings {w} are not the coils {list(each)}: name every winding as its coil, or as 'a+b' the coils that a joint makes one (two coils in one winding of a network are otherwise not built in 3D)")
            self.supplies = {n: each[n] for n in w}
        else:
            raise TypeError(f"circuit is None, 'separate' or a circuits.Network, not {type(circuit).__name__}")

    def _joint(self, j):
        """The joint j as its record in ``joints``; its contacts or its electrode are added to the model's."""
        a, b = j["between"]
        rho = float(j["rho"])
        if not rho > 0.0:
            raise ValueError(f"joint {j['name']!r}: rho is the resistance times area of the joint's layer (ohm m^2), > 0")
        if "ends" in j:
            ends, paths = tuple(j["ends"]), tuple(j.get("paths") or (None, None))
            if len(ends) != 2 or len(paths) != 2:
                raise ValueError(f"joint {j['name']!r}: ends=(end of {a!r}, end of {b!r}), and paths=(paths of {a!r}, paths of {b!r}) where not all")
            tris = []
            for n, end, ps in zip((a, b), ends, paths, strict=True):
                if end not in ("inner", "outer", "start", "end"):
                    raise ValueError(f"joint {j['name']!r}: an end is 'inner' or 'outer' ('start' or 'end' on an open path), not {end!r}")
                tris.append(self.coils[n].end_triangles(end, ps) + self._tri0[n])  # the triangles a terminal has there
            self._electrodes.append(dict(name=f"joint: {j['name']}", sheet_triangles=np.concatenate(tris), rho=rho))
            area = [float(_area(self.mesh, t).sum()) for t in tris]
            return dict(name=j["name"], between=(a, b), kind="piece", ends=ends, rho=rho, area=area, electrode=f"joint: {j['name']}")
        gap = float(j["gap"])
        if not gap > 0.0:
            raise ValueError(f"joint {j['name']!r}: gap is the distance (m) between the tapes that face each other, > 0")
        m, pairs, area = self.mesh, [], 0.0
        for ra in self.regions_of[a]:
            for rb in self.regions_of[b]:
                ta, tb = np.nonzero(m.region == ra)[0], np.nonzero(m.region == rb)[0]
                quad = mortar.face_overlap_matrices(m.p, m.t[ta], m.t[tb], 1.5 * gap, gap_min=0.5 * gap)[3]
                # less than one triangle: two edges that pass each other (the ends of two spirals), not two faces
                if quad["w"].sum() > min(_area(m, ta).min(), _area(m, tb).min()):
                    pairs.append((ra, rb))
                    area += float(quad["w"].sum())
                    self._contacts.append(dict(regions=(ra, rb), rho=rho, gap=1.5 * gap, gap_min=0.5 * gap))
        if not pairs:
            raise ValueError(f"joint {j['name']!r}: no tape of {a!r} faces one of {b!r} between {0.5 * gap:g} and {1.5 * gap:g} m apart. A lap joint is where the windings are placed face to face; "
                             "no connecting piece is made (ends= is a piece at one potential over two ends that do not face)")  # fmt: skip
        return dict(name=j["name"], between=(a, b), kind="lap", gap=gap, rho=rho, area=area, regions=pairs)

    def _driven(self):
        """The names of the electrodes that carry a current, in the model's order."""
        return [el["name"] for el in self._electrodes if not el.get("ground")]

    def _check_terminals(self):
        for g in self.groups:
            if not any(n in self.inlet for n in g) or not any(t.get("ground") for n in g for t in self.coils[n].terminals):
                what = f"coil {g[0]!r}" if len(g) == 1 else f"the joined coils {g}"
                raise ValueError(f"{what} cannot take a supply's current: it needs a terminal for the current to enter and a grounded one for it to leave")

    def model(self, **kw):
        """``Model3D`` of all windings: their sheets, their turn-to-turn contacts, their terminals as electrodes, the
        yoke and the images. kw goes to ``Model3D`` (``compress={}`` for large windings; ``contacts=`` and
        ``electrodes=`` there are added to the windings' own)."""
        from ..em3d.model import Model3D

        if "iron" in kw or "images" in kw:
            raise ValueError("the yoke and the images are the magnet's: Magnet(windings, iron=..., images=...)")
        con = self._contacts + list(kw.pop("contacts", None) or [])
        el = self._electrodes + list(kw.pop("electrodes", None) or [])
        return Model3D(self.mesh, dict(self._laws), contacts=con or None, electrodes=el or None, iron=self.iron, images=self.images, **kw)

    def currents(self, current):
        """t -> the current into every electrode that carries one, what ``Model3D.run(electrode_currents=)`` takes.
        current: t -> the supplies' currents (A), one number for all or one per supply in the order of ``supplies``.
        Each coil's first terminal that is not grounded takes its supply's current; its other terminals none, and
        of coils that are joined the first such terminal of them all (a joint's piece carries none either)."""
        self._check_terminals()
        of = {c: k for k, members in enumerate(self.supplies.values()) for c in members}
        take = np.array([of[name.split(": ")[0]] if name in self.inlet.values() else -1 for name in self._driven()])
        ns = len(self.supplies)

        def at(t):
            I = np.broadcast_to(np.asarray(current(t), float), (ns,))
            return np.where(take >= 0, I[np.maximum(take, 0)], 0.0)

        return at

    def network(self, model, mult=1):
        """The magnet's network for ``model.run(network=)``: every winding of the network on the circuit of its
        coil's inlet. The taps and anything else keep the currents that ``run`` is given (default zero).
        mult multiplies the network's power book only: the winding's row is the voltage of the MODELLED copy. A half
        model with an image therefore takes the network of one copy (half the source, half the lead), not the whole
        circuit with mult=2 (measured: the current up to 21 % off the series circuit)."""
        from ..circuits import Network

        if not isinstance(self.circuit, Network):
            raise NotSupported("the magnet has no network: its supplies' currents are prescribed, model.run(None, ..., electrode_currents=magnet.currents(I))")
        self._check_terminals()
        return self.circuit.rows_for({s: model.circuit_names.index(next(self.inlet[n] for n in g if n in self.inlet)) for s, g in self.supplies.items()}, model.nc, mult)

    def heat(self, model, T0, between=None, shells=None, inside=None, **kw):
        """The heat model of the windings and its coupling to ``model`` (this magnet's ``model()``), as
        ``Winding.heat``: every path a shell of its conductor's layup, ``between`` = (thickness in m, thermal
        law) on the faces of every turn-to-turn contact, ``inside`` on those between the tapes of a cable. shells: {coil: {path: (thermal law, thickness)}} where a
        conductor does not bring its layup. The coils exchange heat only through what ``kw`` adds
        (``quench.sheets3d.Conduction.on_model``)."""
        from ..quench.sheets3d import Conduction

        contacts, c0 = dict(kw.pop("contacts", None) or {}), 0
        for n, w in self.coils.items():
            for i, spec in w._heat_contacts(between, inside if any(c[3] is not None for c in w.cables) else None).items():
                contacts.setdefault(c0 + i, dict(spec, name=f"{n}: {spec['name']}"))
            c0 += len(w.network())
        each = None
        if shells:
            each = {self.regions_of[n][0] + r: v for n, per in shells.items() for p, v in per.items() for r in self.coils[n].regions_of_path[p]}
        return Conduction.on_model(model, each, T0=T0, contacts=contacts or None, **kw)

    def info(self):
        joints = [dict(name=j["name"], between=list(j["between"]), kind=j["kind"], rho_ohm_m2=j["rho"], area_m2=j["area"], **({"gap_m": j["gap"]} if j["kind"] == "lap" else {"ends": list(j["ends"])})) for j in self.joints]
        return dict(type="Magnet3D", coils={n: w.info() for n, w in self.coils.items()}, supplies=dict(self.supplies), joints=joints, triangles=int(self.mesh.Ne),
                    iron=None if self.iron is None else type(self.iron).__name__, images=0 if self.images is None else len(self.images))  # fmt: skip


def _area(mesh, tris):
    p = mesh.p[mesh.t[tris]]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
