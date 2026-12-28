"""Quench in 3D: heat conduction (``rebco_ai.thermal``) coupled to the 3D current model.

The thermal model lives on the electromagnetic meshes: a sheet is a thermal shell on its own triangles
(isothermal through its thickness, which the shell's block carries as its weight), the volume conductor is its
own tetrahedra. Bodies that only conduct heat, thin layers between non-matching meshes (``thermal.face_face``,
``edge_face``), cooling and held temperatures are the heat model's own business. Give a ``Conduction`` to
``Model3D.run`` as ``thermal=``. What couples:

    heat -> currents   the triangles' temperatures into the sheet laws, Kc(B, T) and the copper's rho(T, B)
                       (``conductors.sheet.Stabilised``, ``OhmicT``; ``critical_current.KcLinearT``, ``KcOfT``);
                       the tetrahedra's into the volume's resistivity, if ``rho_volume`` is given
    currents -> heat   the dissipation over the step: of every triangle (equal thirds to its nodes), of every
                       tetrahedron (equal quarters), and of the contacts, int (V_k - V_l)^2 / rho_c, half to
                       each side at the nodes that the integrand belongs to

One step is the fixed point of ``quench.sheets2d`` (the research code's coupled 3D drivers): predict the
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

from ..conductors.tape import heat_of
from ..em3d import mortar
from ..thermal import Block, HeatModel, Interface
from .sheets2d import _Thermal


def mesh_transfer(chart_em, t_em, chart_heat, t_heat, tol=1e-6):
    """What crosses between the electromagnetic triangles of a surface and a heat mesh of its own on the SAME
    surface (docs/dev/DECOUPLED_MESHES.md), from the overlap of the two triangulations in a chart they share
    (``mortar.overlap_matrices``; chart_em (n_em, 2), chart_heat (n_heat, 2): coordinates of the nodes in which
    both meshes are flat, e.g. height and length along a winding).

        W  (ne_em, n_heat)   the mean of the heat mesh's nodal functions over each electromagnetic triangle. The
                             triangle's temperature is W T; its dissipation P loads the heat nodes with W^T P,
                             which is int q N_j dS for the uniform density, conserves the energy (the rows sum to
                             one) and is the adjoint of the temperature's transfer.
        Wn (n_em, n_heat)    for powers given at the electromagnetic NODES (the contacts' loss): node i's share of
                             heat node j is int N_i N_j over the overlaps, normalised; rows sum to one.
        Wb (ne_heat, ne_em)  the area mean over each heat element of a quantity per electromagnetic triangle
                             (the field that the copper's conductivity follows).

    Raises if an electromagnetic triangle is not covered by the heat mesh to ``tol`` of its chart area."""
    import scipy.sparse as sp

    t_em, t_heat = np.asarray(t_em, np.int64), np.asarray(t_heat, np.int64)
    n_em, n_heat = len(chart_em), len(chart_heat)
    _, Mkl, _, q = mortar.overlap_matrices(n_em + n_heat, t_em, t_heat + n_em, np.asarray(chart_em, float)[t_em], np.asarray(chart_heat, float)[t_heat])
    w, tk, tl = q["w"], q["tk"], q["tl"]
    X = np.asarray(chart_em, float)[t_em]
    area = 0.5 * np.abs((X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1]) - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1]))
    cover = np.bincount(tk, weights=w, minlength=len(t_em))
    if len(t_em) and np.max(np.abs(cover / area - 1.0)) > tol:
        raise ValueError(f"mesh_transfer: the heat mesh covers {np.min(cover / area):.6f} to {np.max(cover / area):.6f} of an electromagnetic triangle's chart area: the two "
                         "meshes are not on the same surface in this chart")  # fmt: skip
    El = q["El"][:, n_em:]
    S = sp.csr_matrix((w / cover[tk], (tk, np.arange(len(w)))), shape=(len(t_em), len(w)))
    W = (S @ El).tocsr()
    Mn = Mkl[:n_em, n_em:].tocsr()
    rs = np.asarray(Mn.sum(axis=1)).ravel()
    Wn = (sp.diags(np.where(rs > 0.0, 1.0 / np.where(rs > 0.0, rs, 1.0), 0.0)) @ Mn).tocsr()
    ch = np.bincount(tl, weights=w, minlength=len(t_heat))
    Wb = sp.csr_matrix((w / np.where(ch[tl] > 0.0, ch[tl], 1.0), (tl, tk)), shape=(len(t_heat), len(t_em)))
    Wb.sum_duplicates()
    return dict(W=W, Wn=Wn, Wb=Wb)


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

    transfer: {mesh region: dict(W=, Wn=, Wb=)} for regions whose shell is NOT their own triangles but a heat
    mesh of its own on the same surface (``mesh_transfer``; W and Wn with one column per heat node of the model,
    Wn with one row per node of the electromagnetic mesh): temperatures, dissipation and the field then cross
    through these matrices (docs/dev/DECOUPLED_MESHES.md). The law sees ONE temperature per electromagnetic
    triangle, the mean over it.

    ``Conduction.on_model`` builds the heat model on the electromagnetic meshes for the common case."""

    def __init__(self, model, heat, shells, volume=None, T0=4.2, rho_volume=None, dT_max=2.0, couple_tol=0.05, couple_it=4, fixed=None,
                 T_fixed=None, qfun=None, F_extra=None, T_stop=None, electrode_nodes=None, transfer=None):  # fmt: skip
        m, vol = model.mesh, model.vol
        self.electrode_nodes = dict(electrode_nodes or {})
        self._layered = [el["name"] for el in model.electrodes if "triangles" in el]
        self.heat, self.shells, self.volume, self.rho_volume = heat, dict(shells), volume, rho_volume
        Nn = m.N
        # heat node of every electromagnetic node (sheets, then volume): for the contacts' Joule heat
        self.node_of = -np.ones(Nn + (0 if vol is None else len(vol.p)), np.int64)
        self.elems = {}
        self.transfer = dict(transfer or {})
        scale = float(np.ptp(m.p, axis=0).max())
        for r, b in self.shells.items():
            el = np.nonzero(m.region == r)[0]
            if r in self.transfer:  # a heat mesh of its own: nothing is element for element
                tr = self.transfer[r]
                if tr["W"].shape != (len(el), heat.N) or tr["Wn"].shape != (Nn, heat.N) or tr["Wb"].shape != (b.ne, len(el)):
                    raise ValueError(f"region {r}: its transfer does not have the shapes of its {len(el)} triangles, the mesh's {Nn} nodes, its {b.ne} heat elements and the {heat.N} heat nodes")
                self.elems[r] = el
                continue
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
    def on_model(cls, model, shells=None, volume=None, T0=4.2, contacts=None, interfaces=(), robin=(), links=(), extra_nodes=None, extra_blocks=(), heat_mesh=None, **kw):
        """The heat model on the electromagnetic meshes, and its coupling.

        shells: {mesh region: (thermal law, thickness in m)} (``materials.thermal``: a ``Layup`` for a tape). None
        (0.122.20): every region's own, where the model was given ``conductors.tape.Tape`` with a layup (D70).
        volume: the thermal law of the volume conductor.
        contacts: {index of an electric contact of the model: dict(h= or layer=(t, law), gap=, R_extra=, n_layer=,
        cap=)}: the same two surfaces as a thermal interface (``thermal.Interface``). ``gap`` as for a contact on
        curved faces; it defaults to the electric contact's own and must be given for a planar one.
        interfaces, robin, links: further ones, on the heat model's nodes, or a function (p, node_of) -> list
        for the interfaces. extra_nodes (n, 3), extra_blocks: bodies that only conduct heat; their blocks
        number the extra nodes from ``Conduction.n_model_nodes(model)`` on.
        Node numbers: the sheets' nodes as in the mesh, then the volume's, then the extra ones (``node_of`` maps
        them if the mesh has seams, whose slave nodes the heat model does not have).
        heat_mesh: {mesh region: dict(p=(n, 3) nodes, t=(k, 3) triangles, chart=(n, 2), chart_em=(mesh nodes, 2))}:
        the region's shell is this triangulation of the same surface instead of its own triangles
        (docs/dev/DECOUPLED_MESHES.md). The two charts are coordinates in which both meshes are flat and lie on
        each other (``mesh_transfer``). Its nodes are numbered after all others (the extra ones included), in
        the order of the regions given. A thermal contact of the model (``contacts``) that touches such a region
        is made on the heat mesh.
        Further arguments go to ``Conduction``."""
        m, vol = model.mesh, model.vol
        Nn = m.N
        heat_mesh = dict(heat_mesh or {})
        if shells is None:  # every region's conductor answers for its heat
            given = model.conductors if isinstance(model.conductors, dict) else {r: model.conductors for r in model.laws}
            shells = {r: heat_of(given[r], f"region {r}") for r in model.laws}
        if any(r not in shells for r in heat_mesh):
            raise ValueError("heat_mesh: a region without a shell")
        used = np.unique(m.rep[m.t[np.isin(m.region, [r for r in shells if r not in heat_mesh])]])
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
            if r in heat_mesh:
                continue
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
        own, off = {}, sum(len(q) for q in parts)
        for r, hm in heat_mesh.items():  # the heat meshes of their own, after everything else
            hp, ht = np.asarray(hm["p"], float), np.asarray(hm["t"], np.int64)
            own[r] = (off, ht + off)
            sh[r] = Block(ht + off, shells[r][0], weight=shells[r][1], name=f"region {r}, heat mesh of its own")
            blocks.append(sh[r])
            parts.append(hp)
            off += len(hp)
        p = np.vstack(parts)
        transfer = {}
        for r, hm in heat_mesh.items():
            import scipy.sparse as sp

            el = np.nonzero(m.region == r)[0]
            tr = mesh_transfer(hm["chart_em"], m.t[el], hm["chart"], np.asarray(hm["t"], np.int64))
            o, nh = own[r][0], len(hm["p"])
            wide = lambda A, o=o, nh=nh: sp.hstack([sp.csr_matrix((A.shape[0], o)), A, sp.csr_matrix((A.shape[0], len(p) - o - nh))]).tocsr()
            transfer[r] = dict(W=wide(tr["W"]), Wn=wide(tr["Wn"]), Wb=tr["Wb"])
        ifs = list(interfaces(p, node_of) if callable(interfaces) else interfaces)
        p_em = m.p if vol is None else np.vstack([m.p, vol.p])
        for i, spec in (contacts or {}).items():
            spec = dict(spec)
            c = model.contacts[i]
            gap = spec.pop("gap", c.get("gap"))
            if gap is None:
                raise ValueError(f"thermal contact {i}: give gap (the electric contact is a planar one and has none)")
            rk, rl = c.get("regions", (None, None))
            if rk in own or rl in own:  # on the heat meshes: a side without one keeps its own triangles
                if rl == "volume" or not all(np.all(node_of[m.t[m.region == q]] >= 0) for q in (rk, rl) if q not in own):
                    raise ValueError(f"thermal contact {i}: with a heat mesh of its own on one side, the other must be a sheet region with a shell")
                side = lambda q: own[q][1] if q in own else node_of[m.t[m.region == q]]
                ta = side(rk)
                pr = mortar.face_pairs(p, ta, ta if rl == rk else side(rl), float(gap), cosmin=c.get("cosmin", 0.7), gap_min=c.get("gap_min", 0.0), oneside=c.get("oneside", False))
                ifs.append(Interface(pr, name=spec.pop("name", f"contact {i}"), **spec))
                continue
            pr = mortar.face_pairs(p_em, c["tk"], c["tl"], float(gap), cosmin=c.get("cosmin", 0.7), gap_min=c.get("gap_min", 0.0), oneside=c.get("oneside", False))
            if np.any(node_of[pr["na"]] < 0) or np.any(node_of[pr["nb"]] < 0):
                raise ValueError(f"thermal contact {i}: one of its two sides has no heat block")
            pr["na"], pr["nb"] = node_of[pr["na"]], node_of[pr["nb"]]
            ifs.append(Interface(pr, name=spec.pop("name", f"contact {i}"), **spec))
        heat = HeatModel(p, [*blocks, *extra_blocks], links=links, robin=robin, interfaces=ifs)
        return cls(model, heat, sh, volume=vb, T0=T0, transfer=transfer, **kw)  # electrode_nodes= etc. pass through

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
            T[self.elems[r]] = self.transfer[r]["W"] @ Tn if r in self.transfer else b.T_elem(Tn)
        if self.volume is not None:
            T[self.Ne :] = self.volume.T_elem(Tn)
        return T

    @property
    def T_elem(self):
        """Temperature per triangle, then per tetrahedron of the volume conductor."""
        return self._elem(self.Tn)

    def triangle_load(self, p_tri):
        """The heat model's nodal load (W) of a power per electromagnetic triangle (W), spread uniformly over each:
        the dissipation of a step, or a heater given on triangles. Triangles of regions without a shell give
        nothing."""
        N = self.heat.N
        F = np.zeros(N)
        for r, b in self.shells.items():
            F += self.transfer[r]["W"].T @ p_tri[self.elems[r]] if r in self.transfer else b.load(p_tri[self.elems[r]], N)
        return F

    def try_step(self, t, dt, p_tri, p_tet=None, p_node=None, p_el=None):
        """Temperatures after a step with the powers (W) per triangle, per tetrahedron, per electromagnetic
        node (the contacts' heat) and per electrode on triangles (its own half of its layer's loss), not
        committed. Returns the element temperatures and the largest change of a node."""
        N = self.heat.N
        F = np.zeros(N)
        lost = 0.0
        heated = np.zeros(self.Ne, bool)
        B = getattr(self.model, "B_elem", None)
        F += self.triangle_load(p_tri)
        for r, b in self.shells.items():
            heated[self.elems[r]] = True
            if B is not None:
                b.B = self.transfer[r]["Wb"] @ B[self.elems[r]] if r in self.transfer else B[self.elems[r]]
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
            for tr in self.transfer.values():  # nodes of a region with a heat mesh of its own
                rows = np.nonzero(np.diff(tr["Wn"].indptr) > 0)[0]
                rows = rows[~on[rows]]
                F += tr["Wn"][rows].T @ p_node[: tr["Wn"].shape[0]][rows]
                on = on.copy()
                on[rows] = True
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
