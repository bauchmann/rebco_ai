"""A source field given as a table on a regular grid: the field of a magnet computed elsewhere (ROXIE, Opera, a
measured map), prescribed in a model in place of coils or of a uniform field.

What a model needs of a source is its VECTOR POTENTIAL (the equations are Faraday's law: d/dt of the flux, a
line integral of A) and its flux density B (for Kc(B), for the iron, for field maps). A table can give either
or both:

- A and B given: both are interpolated (linearly in every direction) as they are.
- A alone: B = curl A, by central differences at the nodes, then interpolated.
- B alone: A is integrated from B in the Poincare gauge about ``origin`` (default: the centre of the grid),

      3D          A(x) = -(x - o) x int_0^1 s B(o + s (x - o)) ds
      2D          A_z(x, y) = int_0^1 [Bx (y - yo) - By (x - xo)] ds          (Bx = dA/dy, By = -dA/dx)
      axisym.     r A_theta(z, r) = int_0^1 rho [Bz (r - ro) - Br (z - zo)] ds,   the origin on the axis

  along the straight line from the origin, at the grid's nodes (Gauss-Legendre points on every line, twice as
  many as the line crosses cells), then interpolated. That is exact for a field without divergence and wrong for
  any other: ``divergence`` reports max |div B| h / max |B| of the table, and a table above 0.05 is refused
  unless told (``check=False``).

**What B alone cannot say.** A is fixed by B up to a gradient, and the gradient is physics the table does not
hold: d/dt of it is an electric field with no flux behind it. For currents that close inside the model (a sheet,
a ring, a tape between two terminals of one circuit closed by the model's own return) it drops out. It does not
for a voltage read along an open conductor, nor in 2D for a conductor whose return is outside the model: there
the choice A = 0 at ``origin`` says where the return is taken to be. Give A itself where that matters.

**Outside the grid there is no field to return**: a point outside raises, with the grid's bounds. Nothing is
extrapolated and nothing is held at its edge value.

Time: a table is a field per unit of its scale. In 3D it is a source of ``Model3D(sources=[...])`` and
``run(source_currents=)`` gives the scale against time, one entry per source, so a field whose SHAPE changes in
time is a sum of tables. In 2D the table is the model's ``aext`` and carries its own ``scale`` (a function of t).
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

__all__ = ["FieldTable2D", "FieldTable3D"]


def _axes(axes, shape):
    axes = [np.asarray(a, float) for a in axes]
    for k, a in enumerate(axes):
        if a.ndim != 1 or len(a) < 2 or np.any(np.diff(a) <= 0.0):
            raise ValueError(f"axis {k} of the table must be increasing, with at least two values")
    if tuple(len(a) for a in axes) != tuple(shape):
        raise ValueError(f"the table's values have the shape {tuple(shape)}, its axes the lengths {tuple(len(a) for a in axes)}")
    return axes


class _Grid:
    """Linear interpolation of nodal values (..., ncomp) on a regular grid; a point outside is an error."""

    def __init__(self, axes, what):
        self.axes, self.what = axes, what
        self.lo, self.hi = np.array([a[0] for a in axes]), np.array([a[-1] for a in axes])

    def interp(self, V, X):
        X = np.asarray(X, float).reshape(-1, len(self.axes))
        span = self.hi - self.lo
        out = np.any((X < self.lo - 1e-12 * span) | (X > self.hi + 1e-12 * span), axis=1)
        if out.any():
            bad = X[np.argmax(out)]
            raise ValueError(f"{self.what}: {int(out.sum())} of {len(X)} points lie outside the table (for instance {bad.tolist()}; the table covers "
                             f"{self.lo.tolist()} to {self.hi.tolist()}). A table is not extrapolated: make it larger than the model.")  # fmt: skip
        return RegularGridInterpolator(self.axes, V, method="linear", bounds_error=False, fill_value=None)(np.clip(X, self.lo, self.hi))

    def nodes(self):
        return np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1)

    def rays(self, origin):
        """Gauss-Legendre points s on [0, 1] and weights for the lines from the origin to every node: twice as
        many as the longest line crosses cells (the interpolant has a kink at every cell face)."""
        cells = sum(len(a) - 1 for a in self.axes)
        s, w = np.polynomial.legendre.leggauss(int(max(8, 2 * cells)))
        return 0.5 * (s + 1.0), 0.5 * w


class FieldTable3D:
    """x, y, z: the grid's axes (m). B (nx, ny, nz, 3): flux density (T) per unit scale; A (nx, ny, nz, 3): vector
    potential (T m) per unit scale; at least one of the two (module text). A source for
    ``Model3D(sources=[table])``; ``run(source_currents=lambda t: [scale(t)])``.
    origin: where the Poincare gauge has A = 0 when A is integrated from B (default: the grid's centre).
    ``A(X)``, ``B(X)``: at points (n, 3) inside the grid."""

    def __init__(self, x, y, z, B=None, A=None, origin=None, name="table", check=True):
        if A is None and B is None:
            raise ValueError("a field table needs A or B")
        first = np.asarray(B if B is not None else A, float)
        if first.ndim != 4 or first.shape[3] != 3:
            raise ValueError("A and B are (nx, ny, nz, 3)")
        self.grid = _Grid(_axes((x, y, z), first.shape[:3]), f"field table '{name}'")
        self.name, self.given = name, "A and B" if A is not None and B is not None else ("A" if A is not None else "B")
        self.origin = 0.5 * (self.grid.lo + self.grid.hi) if origin is None else np.asarray(origin, float)
        ax = self.grid.axes
        if B is None:
            A = np.asarray(A, float)
            d = lambda c, k: np.gradient(A[..., c], ax[k], axis=k, edge_order=2)
            B = np.stack([d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)], axis=-1)
        self.Bn = np.asarray(B, float)
        self.div = None
        if self.given != "A":
            div = sum(np.gradient(self.Bn[..., k], ax[k], axis=k, edge_order=2) for k in range(3))
            h = max(float(np.diff(a).max()) for a in ax)
            self.div = float(np.abs(div).max() * h / max(np.abs(self.Bn).max(), 1e-300))
        if A is None:
            if check and self.div > 0.05:
                raise ValueError(f"field table '{name}': max |div B| h / max |B| = {self.div:.2g}: not the table of a magnetic field (a vector potential "
                                 "cannot be integrated from it). Check the order of the axes and of the components; check=False takes it as it is.")  # fmt: skip
            P = self.grid.nodes()
            r = P - self.origin
            s, w = self.grid.rays(self.origin)
            acc = np.zeros_like(r)
            for sk, wk in zip(s, w, strict=True):
                acc += wk * sk * self.grid.interp(self.Bn, (self.origin + sk * r).reshape(-1, 3)).reshape(r.shape)
            A = -np.cross(r, acc)
        self.An = np.asarray(A, float)

    def A(self, X):
        return self.grid.interp(self.An, X)

    def B(self, X):
        return self.grid.interp(self.Bn, X)

    def info(self):
        return dict(name=self.name, kind="field table on a regular grid", given=self.given, nodes=[len(a) for a in self.grid.axes],
                    bounds_m=[self.grid.lo.tolist(), self.grid.hi.tolist()], gauge_origin_m=None if self.given != "B" else self.origin.tolist(),
                    relative_divergence=self.div, max_B_per_unit_T=float(np.abs(self.Bn).max()))  # fmt: skip


class FieldTable2D:
    """A source field in a cross-section, for ``Model2D(..., aext=table)``.

    u, v: the grid's axes: x, y (m) in the Cartesian metric; z, r (m) in the axisymmetric one (``metric="axi"``),
    in the order of the model's coordinates. B (nu, nv, 2): (Bx, By), or (Bz, Br), in T per unit scale;
    A (nu, nv): A_z, or A_theta, in T m per unit scale. At least one of the two (module text).
    scale: a function of the time, the factor on the table (default 1: a static field induces nothing).
    origin (u, v): where A = 0 when it is integrated from B (default: the grid's centre; axisymmetric: on the
    axis at the grid's mid height, and the grid must then reach the axis, r = 0, because the flux inside the
    smallest radius of a grid that does not is not in the table).
    The model calls ``table(t, u, v)`` for the potential and ``table.B(t, u, v)`` for the flux density, which it
    adds to the field that Kc(B) sees and to ``field_at`` (a plain function given as ``aext`` has no B: its field
    is not in Kc)."""

    def __init__(self, u, v, B=None, A=None, scale=None, metric="cart", origin=None, name="table", check=True):
        if metric not in ("cart", "axi"):
            raise ValueError("metric is \"cart\" or \"axi\"")
        if A is None and B is None:
            raise ValueError("a field table needs A or B")
        shape = np.shape(B)[:2] if B is not None else np.shape(A)
        self.grid = _Grid(_axes((u, v), shape), f"field table '{name}'")
        self.name, self.metric, self.scale = name, metric, (lambda t: 1.0) if scale is None else scale
        self.given = "A and B" if A is not None and B is not None else ("A" if A is not None else "B")
        ax, axi = self.grid.axes, metric == "axi"
        U, V = np.meshgrid(*ax, indexing="ij")
        if B is None:
            A = np.asarray(A, float)
            if axi:  # B_z = (1/r) d(r A)/dr, B_r = -dA/dz; on the axis B_z = 2 dA/dr
                psi = V * A
                with np.errstate(divide="ignore", invalid="ignore"):
                    Bz = np.where(V > 0.0, np.gradient(psi, ax[1], axis=1, edge_order=2) / V, 2.0 * np.gradient(A, ax[1], axis=1, edge_order=2))
                B = np.stack([Bz, -np.gradient(A, ax[0], axis=0, edge_order=2)], axis=-1)
            else:  # Bx = dA/dy, By = -dA/dx
                B = np.stack([np.gradient(A, ax[1], axis=1, edge_order=2), -np.gradient(A, ax[0], axis=0, edge_order=2)], axis=-1)
        self.Bn = np.asarray(B, float)
        if self.Bn.shape != (*shape, 2):
            raise ValueError("B is (nu, nv, 2)")
        self.div = None
        if self.given != "A":
            if axi:
                with np.errstate(divide="ignore", invalid="ignore"):
                    div = np.gradient(self.Bn[..., 0], ax[0], axis=0, edge_order=2) + np.where(V > 0.0, np.gradient(V * self.Bn[..., 1], ax[1], axis=1, edge_order=2) / V, 2.0 * np.gradient(self.Bn[..., 1], ax[1], axis=1, edge_order=2))
            else:
                div = np.gradient(self.Bn[..., 0], ax[0], axis=0, edge_order=2) + np.gradient(self.Bn[..., 1], ax[1], axis=1, edge_order=2)
            h = max(float(np.diff(a).max()) for a in ax)
            self.div = float(np.abs(div).max() * h / max(np.abs(self.Bn).max(), 1e-300))
        self.origin = None
        if A is None:
            if check and self.div > 0.05:
                raise ValueError(f"field table '{name}': max |div B| h / max |B| = {self.div:.2g}: not the table of a magnetic field (a vector potential "
                                 "cannot be integrated from it). Check the order of the axes and of the components; check=False takes it as it is.")  # fmt: skip
            if axi and ax[1][0] > 1e-12 * ax[1][-1]:
                raise ValueError(f"field table '{name}': an axisymmetric table of B that does not reach the axis (r from {ax[1][0]:g} m) does not hold the "
                                 "flux inside its smallest radius: give A_theta, or a table from r = 0")  # fmt: skip
            self.origin = np.array([0.5 * (ax[0][0] + ax[0][-1]), 0.0 if axi else 0.5 * (ax[1][0] + ax[1][-1])]) if origin is None else np.asarray(origin, float)
            if axi and self.origin[1] != 0.0:
                raise ValueError("the origin of an axisymmetric table is on the axis")
            P = np.stack([U, V], axis=-1)
            r = P - self.origin
            s, w = self.grid.rays(self.origin)
            acc = np.zeros(U.shape)
            for sk, wk in zip(s, w, strict=True):
                Q = self.origin + sk * r
                b = self.grid.interp(self.Bn, Q.reshape(-1, 2)).reshape(*U.shape, 2)
                acc += wk * ((Q[..., 1] * (b[..., 0] * r[..., 1] - b[..., 1] * r[..., 0])) if axi else (b[..., 0] * r[..., 1] - b[..., 1] * r[..., 0]))
            if axi:  # acc is psi = r A; on the axis A = 0
                with np.errstate(divide="ignore", invalid="ignore"):
                    A = np.where(V > 0.0, acc / V, 0.0)
            else:
                A = acc
        self.An = np.asarray(A, float)

    def __call__(self, t, u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        return float(self.scale(t)) * self.grid.interp(self.An, np.column_stack([u.ravel(), v.ravel()])).reshape(u.shape)

    def B(self, t, u, v):
        """(Bx, By), or (Bz, Br), at the time t."""
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        b = float(self.scale(t)) * self.grid.interp(self.Bn, np.column_stack([u.ravel(), v.ravel()]))
        return b[:, 0].reshape(u.shape), b[:, 1].reshape(u.shape)

    def info(self):
        return dict(name=self.name, kind="field table on a regular grid", metric=self.metric, given=self.given, nodes=[len(a) for a in self.grid.axes],
                    bounds_m=[self.grid.lo.tolist(), self.grid.hi.tolist()], gauge_origin_m=None if self.origin is None else self.origin.tolist(),
                    relative_divergence=self.div, max_B_per_unit_T=float(np.abs(self.Bn).max()))  # fmt: skip
