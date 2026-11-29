# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 CERN
"""The operators of a ``Model3D`` projected on a basis: what a reduced-order model of it is built from.

A reduced model writes the state as x = W q, with the columns of W full states of the model (its unknowns, then
its terminal currents): snapshots' principal directions, a transport pattern, a unit terminal current. Everything
linear in the state is then a small matrix, made once, and the equations of the model,

    W^T [ M (x - x_old) / dt + F(x) + b . (B - B_old) / dt ] = 0,

need the full model only for the conductor law, which ``Model3D.kc_on`` and ``Model3D.law_on`` evaluate on any
subset of the triangles (the sampled elements of a hyper-reduction).

This module is a documented interface (USAGE, "Reduced-order models"): its names and the layout of its arrays are
kept stable. It builds nothing that the model does not already compute; with a compressed model the inductance is
projected by r products with the operator, and never formed.
"""

import numpy as np


class Projection:
    """W: (model.N + model.nt, r), or (model.N, r) for columns without terminal currents (padded with zeros).

    L        (r, r)        W^T M W, symmetric: the magnetic energy of x = W q is 1/2 q L q (J, per period)
    b        (r, 3)        W^T b: the flux of a uniform field B through the columns is b @ B (V s)
    G        (3, Ne, r)    the element fields of the columns: g = G q is ``model.g(W q)``, (Ne, 3) after moveaxis;
                           use ``g(q, elements)``
    S        (r, Ne, 3)    the columns' own flux density at the triangle centroids (T); None with field=False
    m        (r, 3)        the columns' magnetic moment (A m^2): ``model.moment``, or with ``periodic_axis`` the
                           transverse moment per period, ``model.moment_periodic``
    area     (Ne,)         the triangles' areas: the weights of the law's contribution, ``forces``
    """

    def __init__(self, model, W, field=True, periodic_axis=None):
        W = np.asarray(W, float)
        if W.ndim != 2 or W.shape[0] not in (model.N, model.N + model.nt):
            raise ValueError(f"W has {W.shape[0] if W.ndim == 2 else W.shape} rows; the model has {model.N} unknowns and {model.nt} terminal(s)")
        if W.shape[0] == model.N:
            W = np.vstack([W, np.zeros((model.nt, W.shape[1]))])
        self.model, self.W, self.r = model, W, W.shape[1]
        MW = np.column_stack([model.Mv(W[:, j]) for j in range(self.r)])
        L = W.T @ MW
        self.L = 0.5 * (L + L.T)
        self.b = W.T @ model.b_all
        self.G = np.array([np.asarray(G @ W) for G in model.Gx])
        self.S = np.array([model.self_field_at_centroids(W[:, j]) for j in range(self.r)]) if field else None
        mom = (lambda v: model.moment(v)) if periodic_axis is None else (lambda v: model.moment_periodic(v, axis=periodic_axis))
        self.m = np.array([mom(W[:, j]) for j in range(self.r)])
        self.area = model.mesh.area.copy()

    def state(self, q):
        """The full state W q (unknowns, then terminal currents)."""
        return self.W @ q

    def g(self, q, elements=None):
        """The element fields of W q, (n, 3), on all triangles or on ``elements``: the argument of the law."""
        G = self.G if elements is None else self.G[:, elements]
        return (G @ q).T

    def field(self, q, elements=None):
        """The flux density of the currents of W q at the centroids of all triangles or of ``elements`` (n, 3):
        the ``self_field`` of ``Model3D.kc_on`` and ``update_kc``."""
        if self.S is None:
            raise ValueError("this projection was made with field=False")
        S = self.S if elements is None else self.S[:, elements]
        return np.einsum("j,jec->ec", q, S)

    def forces(self, E, elements=None, weights=None, tangent=None):
        """W^T F for the electric field E (n, 3) on all triangles or on ``elements``: sum_e w_e A_e G_e^T E_e, with
        the weights w of a hyper-reduction (default 1). tangent=(a, b, e) of the law (dE/dg = a I + b e e^T): also
        the (r, r) Jacobian of the forces with respect to q."""
        G = self.G if elements is None else self.G[:, elements]
        aw = self.area if elements is None else self.area[elements]
        if weights is not None:
            aw = aw * weights
        F = np.einsum("cer,e,ec->r", G, aw, E)
        if tangent is None:
            return F
        a, b, e = tangent
        Ge = np.einsum("cer,ec->er", G, e)
        J = np.einsum("cer,e,ces->rs", G, aw * a, G) + (Ge * (aw * b)[:, None]).T @ Ge
        return F, J

    def info(self):
        return dict(columns=self.r, unknowns=self.model.N, terminals=self.model.nt, triangles=self.model.mesh.Ne, field=self.S is not None)
