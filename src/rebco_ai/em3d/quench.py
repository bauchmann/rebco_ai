"""Quench in 3D: heat conduction (``rebco_ai.thermal``) coupled to the 3D current model.

The thermal model lives on the electromagnetic meshes: a sheet is a thermal shell on its own triangles
(isothermal through its thickness, which the shell's block carries as its weight), the volume conductor is its
own tetrahedra. Bodies that only conduct heat, thin layers between non-matching meshes (``thermal.face_face``,
``edge_face``), cooling and held temperatures are the heat model's own business. Give a ``Conduction`` to
``Model3D.run`` as ``thermal=``. What couples:

    heat -> currents   the triangles' temperatures into the sheet laws, Kc(B, T) and the copper's rho(T, B)
                       (``materials.sheet.Stabilised``, ``OhmicT``; ``critical_current.KcLinearT``, ``KcOfT``);
                       the tetrahedra's into the volume's resistivity, if ``rho_volume`` is given
    currents -> heat   the dissipation over the step: of every triangle (equal thirds to its nodes), of every
                       tetrahedron (equal quarters), and of the contacts, int (V_k - V_l)^2 / rho_c, half to
                       each side at the nodes that the integrand belongs to

One step is the fixed point of ``em2d.quench`` (the research code's coupled 3D drivers): predict the
temperatures by linear extrapolation; then, at most ``couple_it`` times: the electromagnetic step with the
materials at the predicted temperatures, the heat step from the OLD temperatures with that step's dissipation;
stop when no element temperature changed by more than ``couple_tol``. The step is redone shorter if a node moved
by more than 2 ``dT_max``. With implicit Euler the loss books of a step (Q, Qc, Qv) are exactly the heat source
of the same step, so the two energy balances chain; with ``scheme="bdf2"`` the source is the trapezoid of the
powers at the two ends of the step, which belongs to the trapezoid books.

Ported from the scheme of the research code's 3D heat drivers (among them ``pancake3d_heat.py``) (docs/THERMAL3D.md, section 7,
in the research repository).
"""

import numpy as np

from ..em2d.quench import _Thermal
from ..thermal import Block, HeatModel, Interface
from . import mortar


class Conduction(_Thermal):
    """model: the ``Model3D``. heat: a ``thermal.HeatModel``.
    shells: {mesh region: its ``thermal.Block``}: the triangles of the region as a shell in the heat model,
    element for element in the same order, weight = the thickness that shares the heat. Regions without a
    block stay at T0 and their dissipation goes nowhere (booked as ``unheated``).
    volume: the ``Block`` of the volume conductor's tetrahedra, in their order (None: not heated).
    rho_volume: T -> resistivity (ohm m) of the volume conductor, per tetrahedron (None: it stays as given).
    T0: start temperature (K), a number or one per node of the heat model.
    fixed, T_fixed, qfun: passed to ``HeatModel.step`` (held nodes, their temperatures as a number or a function
    of time, a temperature-dependent source). F_extra(t0, t1): a further nodal load (W), e.g. a heater.
    T_stop: the run ends when an element reaches this temperature.
    electrode_nodes: {name of an electrode on triangles: (heat nodes, weights that sum to one)}: where the
    electrode's half of its layer's loss goes (a terminal tube in the heat model); without an entry it is
    booked as ``unheated``.
    The copper in the shells sees the field of the current model (its k falls with |B|): the blocks' ``B`` is
    set from the triangles' field at every step.

    ``Conduction.on_model`` builds the heat model on the electromagnetic meshes for the common case."""

    def __init__(self, model, heat, shells, volume=None, T0=4.2, rho_volume=None, dT_max=2.0, couple_tol=0.05, couple_it=4, fixed=None,
                 T_fixed=None, qfun=None, F_extra=None, T_stop=None, electrode_nodes=None):  # fmt: skip
        m, vol = model.mesh, model.vol
        self.electrode_nodes = dict(electrode_nodes or {})
        self._layered = [el["name"] for el in model.electrodes if "triangles" in el]
        self.heat, self.shells, self.volume, self.rho_volume = heat, dict(shells), volume, rho_volume
        Nn = m.N
        # heat node of every electromagnetic node (sheets, then volume): for the contacts' Joule heat
        self.node_of = -np.ones(Nn + (0 if vol is None else len(vol.p)), np.int64)
        self.elems = {}
        scale = float(np.ptp(m.p, axis=0).max())
        for r, b in self.shells.items():
            el = np.nonzero(m.region == r)[0]
            if b.ne != len(el) or b.m != 3:
                raise ValueError(f"region {r} has {len(el)} triangles, its heat block {b.ne} elements of {b.m} nodes")
            if np.max(np.abs(m.cent[el] - b.corners(heat.p).mean(axis=1))) > 1e-6 * scale:
                raise ValueError(f"the heat block of region {r} does not lie on its triangles, element for element")
            self.elems[r] = el
            self.node_of[m.rep[m.t[el]].ravel()] = b.el.ravel()
            self.node_of[m.t[el].ravel()] = b.el.ravel()
        if volume is not None:
            if vol is None:
                raise ValueError("a heat block for the volume, but the model has no volume conductor")
            if volume.ne != vol.Nt or np.max(np.abs(vol.p[vol.t].mean(axis=1) - heat.p[volume.el].mean(axis=1))) > 1e-6 * float(np.ptp(vol.p, axis=0).max()):
                raise ValueError("the heat block of the volume is not its tetrahedra, element for element")
            self.node_of[Nn + vol.t.ravel()] = volume.el.ravel()
        if rho_volume is not None and volume is None:
            raise ValueError("rho_volume needs the heat block of the volume")
        self.Ne, self.Nt = m.Ne, 0 if vol is None else vol.Nt
        self.Tn = np.broadcast_to(np.asarray(T0, float), (heat.N,)).copy()
        self.T0_elem = np.full(self.Ne + self.Nt, float(np.mean(T0)))
        self.fixed, self.T_fixed, self.qfun, self.F_extra = fixed, T_fixed, qfun, F_extra
        self.dT_max, self.couple_tol, self.couple_it, self.T_stop = float(dT_max), float(couple_tol), int(couple_it), T_stop
        self.energy = dict(stored=0.0, source=0.0, unheated=0.0, robin=0.0, dirichlet=0.0, residual=0.0)
        self._prev = self._pending = None
        self.snaps = []

    # ------------------------------------------------------------------------------------------- set-up
    @classmethod
    def on_model(cls, model, shells, volume=None, T0=4.2, contacts=None, interfaces=(), robin=(), links=(), extra_nodes=None, extra_blocks=(), **kw):
        """The heat model on the electromagnetic meshes, and its coupling.

        shells: {mesh region: (thermal law, thickness in m)} (``materials.thermal``: a ``Layup`` for a tape).
        volume: the thermal law of the volume conductor.
        contacts: {index of an electric contact of the model: dict(h= or layer=(t, law), gap=, R_extra=, n_layer=,
        cap=)}: the same two surfaces as a thermal interface (``thermal.Interface``). ``gap`` as for a contact on
        curved faces; it defaults to the electric contact's own and must be given for a planar one.
        interfaces, robin, links: further ones, on the heat model's nodes, or a function (p, node_of) -> list
        for the interfaces. extra_nodes (n, 3), extra_blocks: bodies that only conduct heat; their blocks
        number the extra nodes from ``Conduction.n_model_nodes(model)`` on.
        Node numbers: the sheets' nodes as in the mesh, then the volume's, then the extra ones (``node_of`` maps
        them if the mesh has seams, whose slave nodes the heat model does not have).
        Further arguments go to ``Conduction``."""
        m, vol = model.mesh, model.vol
        Nn = m.N
        used = np.unique(m.rep[m.t[np.isin(m.region, list(shells))]])
        node_of = -np.ones(Nn + (0 if vol is None else len(vol.p)), np.int64)
        seam = bool(np.any(m.rep != np.arange(Nn)))
        if seam or len(used) < Nn:  # compact numbering: only the nodes that carry a shell
            node_of[used] = np.arange(len(used))
            node_of[:Nn] = node_of[m.rep]
            parts, n0 = [m.p[used]], len(used)
        else:
            node_of[:Nn] = np.arange(Nn)
            parts, n0 = [m.p], Nn
        blocks, sh = [], {}
        for r, (law, thickness) in shells.items():
            # across a periodic seam an element has a node that stands for its image: the element keeps its own corners
            sh[r] = Block(node_of[m.t[m.region == r]], law, weight=thickness, name=f"region {r}", coords=m.p[m.t[m.region == r]] if seam else None)
            blocks.append(sh[r])
        vb = None
        if volume is not None:
            if vol is None:
                raise ValueError("a thermal law for the volume, but the model has no volume conductor")
            node_of[Nn:] = n0 + np.arange(len(vol.p))
            vb = Block(node_of[Nn + vol.t], volume, name="volume")
            blocks.append(vb)
            parts.append(vol.p)
            n0 += len(vol.p)
        if extra_nodes is not None:
            parts.append(np.asarray(extra_nodes, float))
        p = np.vstack(parts)
        ifs = list(interfaces(p, node_of) if callable(interfaces) else interfaces)
        p_em = m.p if vol is None else np.vstack([m.p, vol.p])
        for i, spec in (contacts or {}).items():
            spec = dict(spec)
            c = model.contacts[i]
            gap = spec.pop("gap", c.get("gap"))
            if gap is None:
                raise ValueError(f"thermal contact {i}: give gap (the electric contact is a planar one and has none)")
            pr = mortar.face_pairs(p_em, c["tk"], c["tl"], float(gap), cosmin=c.get("cosmin", 0.7), gap_min=c.get("gap_min", 0.0), oneside=c.get("oneside", False))
            if np.any(node_of[pr["na"]] < 0) or np.any(node_of[pr["nb"]] < 0):
                raise ValueError(f"thermal contact {i}: one of its two sides has no heat block")
            pr["na"], pr["nb"] = node_of[pr["na"]], node_of[pr["nb"]]
            ifs.append(Interface(pr, name=spec.pop("name", f"contact {i}"), **spec))
        heat = HeatModel(p, [*blocks, *extra_blocks], links=links, robin=robin, interfaces=ifs)
        return cls(model, heat, sh, volume=vb, T0=T0, **kw)  # electrode_nodes= etc. pass through

    @staticmethod
    def n_model_nodes(model):
        """Number of heat nodes that ``on_model`` gives the model's own conductors when all regions have a shell
        and the mesh has no seam: extra nodes are numbered from here."""
        return model.mesh.N + (0 if model.vol is None else len(model.vol.p))

    # ------------------------------------------------------------------------------------------- the coupling
    def begin(self, model):
        self.model = model
        model.volume_rho = self.rho_volume
        model.set_temperature(self.T_elem)

    def _elem(self, Tn):
        T = self.T0_elem.copy()
        for r, b in self.shells.items():
            T[self.elems[r]] = b.T_elem(Tn)
        if self.volume is not None:
            T[self.Ne :] = self.volume.T_elem(Tn)
        return T

    @property
    def T_elem(self):
        """Temperature per triangle, then per tetrahedron of the volume conductor."""
        return self._elem(self.Tn)

    def try_step(self, t, dt, p_tri, p_tet=None, p_node=None, p_el=None):
        """Temperatures after a step with the powers (W) per triangle, per tetrahedron, per electromagnetic
        node (the contacts' heat) and per electrode on triangles (its own half of its layer's loss), not
        committed. Returns the element temperatures and the largest change of a node."""
        N = self.heat.N
        F = np.zeros(N)
        lost = 0.0
        heated = np.zeros(self.Ne, bool)
        B = getattr(self.model, "B_elem", None)
        for r, b in self.shells.items():
            F += b.load(p_tri[self.elems[r]], N)
            heated[self.elems[r]] = True
            if B is not None:
                b.B = B[self.elems[r]]
        if p_el is not None:
            for name, P_ in zip(self._layered, p_el, strict=True):
                if name in self.electrode_nodes:
                    nodes, w = self.electrode_nodes[name]
                    np.add.at(F, nodes, P_ * np.asarray(w, float))
                else:
                    lost += float(P_)
        lost += float(p_tri[~heated].sum())
        if p_tet is not None:
            if self.volume is not None:
                F += self.volume.load(p_tet, N)
            else:
                lost += float(p_tet.sum())
        if p_node is not None:
            on = self.node_of >= 0
            F += np.bincount(self.node_of[on], weights=p_node[on], minlength=N)
            lost += float(p_node[~on].sum())
        if self.F_extra is not None:
            F = F + self.F_extra(t, t + dt)
        Tf = self.T_fixed(t + dt) if callable(self.T_fixed) else self.T_fixed
        Tn, info = self.heat.step(self.Tn, dt, F=F, qfun=self.qfun, fixed=self.fixed, T_fixed=Tf, commit=False)
        self._pending = (Tn, dt, info["book"], dt * lost, t + dt)
        move = float(np.max(np.abs(Tn - self.Tn))) if info["ok"] else np.inf
        return self._elem(Tn), move

    def commit(self):
        Tn, dt, book, lost, t1 = self._pending
        self._prev = (self.T_elem.copy(), dt)
        self.Tn = Tn
        self.heat.commit(book)
        self.heat.stats["steps"] += 1
        for k in ("stored", "source", "robin", "dirichlet", "residual"):
            self.energy[k] += book[k]
        self.energy["unheated"] += lost
        self.snaps.append((t1, Tn.copy()))
        if len(self.snaps) > 400:
            self.snaps = self.snaps[::2]

    def info(self):
        return dict(super().info(), heat_nodes=self.heat.N, coupled_regions=list(self.shells), volume_heated=self.volume is not None,
                    volume_resistivity_follows_T=self.rho_volume is not None, heat_blocks=[b.name for b in self.heat.blocks][:40],
                    interfaces=[f.name for f in self.heat.ifaces][:40])  # fmt: skip
