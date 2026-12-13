"""Field maps of a ``Model2D`` for looking at: |B| and the field lines on a regular grid across conductor and
iron, to scale. Used by the run report (a frame per record, with a slider); ``FieldMap(model).evaluate(x)``
gives the arrays.

In the air the field is that of the sheet currents, of the iron's reaction and of the uniform applied field;
inside the iron it is the finite-element field of the triangle (first order, see ``em2d.iron``). The field
lines are the contours of the total potential: A_z in the Cartesian metric, psi = r A_theta in the
axisymmetric one. The field of an applied potential ``aext`` is NOT in |B| (it is in the field lines).
Sheets are infinitely thin: right at a sheet the map shows the mean of the two sides, and the grid points next
to it the full jump.

The sheets' field and potential, and the Cartesian iron's reaction, are compiled parallel direct sums over the
elements (``kernels.pointsum2d``): nothing of size points x elements is formed, and the cost is spread over
numba's threads. The axisymmetric iron's reaction is such a sum too since 0.115.2 (``iron_axi_field``,
``iron_axi_psi``), per frame. Before, the map kept six matrices of (air points x interface edges) and formed as
many again while building them: 107 553 points and 876 edges took a 16 GB machine into swap.
"""

import numba as nb
import numpy as np

from ..kernels import pointsum2d

MU0 = 4e-7 * np.pi


class FieldMap:
    def __init__(self, model, bounds=None, n_max=150, margin=0.2, budget=None, budget_axi_iron=None):
        """bounds: (x0, x1, y0, y1) of the map; default the box around sheets and iron (fundamental domain)
        with a margin. The grid has square cells, at most ``n_max`` along the longer side, and fewer if the
        kernel evaluations (grid points x sheet elements x images) would exceed ``budget``. Its default is a few
        seconds of wall time: 3e8 per numba thread in the Cartesian metric, 3e7 per thread in the axisymmetric
        one, whose kernels cost about ten times more (until 0.83.0: 2e8 and 5e6 in all, because the map formed
        the points x elements matrices with numpy on one thread). ``budget_axi_iron`` caps grid points x iron
        boundary edges (times images) in axisymmetry: default 5e5 per thread, about a second per frame (3e5 in all until
        0.115.1, when the reaction was a matrix; its cost is now time only, no memory that grows with it).
        All frames are evaluated in one pass (``evaluate_frames``)."""
        m = self.model = model
        fe = m.iron
        pts = [m.E[:, :2], m.E[:, 2:]] + ([fe.mesh.p] if fe is not None else [])
        P = np.vstack(pts)
        if bounds is None:
            lo, hi = P.min(axis=0), P.max(axis=0)
            pad = margin * max(hi - lo)
            x0, x1, y0, y1 = lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad
            sym = {(sx, sy) for sx, sy, _ in m.images} if m.images.mirrors_only else set()  # do not draw beyond a mirror plane or the axis
            if any(sx < 0 for sx, _ in sym):
                x0 = max(x0, 0.0)
            if any(sy < 0 for _, sy in sym):
                y0 = max(y0, 0.0)
            if m.metric.axisym:
                y0 = 0.0  # down to the axis: the bore is what one looks at
        else:
            x0, x1, y0, y1 = bounds
        if budget is None:
            budget = (3.0e7 if m.metric.axisym else 3.0e8) * nb.get_num_threads() / len(m.images)
        ng = min(n_max * n_max, budget / max(m.Ne, 1))
        if fe is not None and m.metric.axisym:
            ng = min(ng, (5.0e5 * nb.get_num_threads() if budget_axi_iron is None else budget_axi_iron) / max(fe.Nb * len(fe._maps), 1))
        cell = max(np.sqrt((x1 - x0) * (y1 - y0) / ng), max(x1 - x0, y1 - y0) / n_max)
        self.nx, self.ny = max(round((x1 - x0) / cell), 2), max(round((y1 - y0) / cell), 2)
        self.x = x0 + (np.arange(self.nx) + 0.5) * (x1 - x0) / self.nx
        self.y = y0 + (np.arange(self.ny) + 0.5) * (y1 - y0) / self.ny
        X, Y = np.meshgrid(self.x, self.y)
        px, py = X.ravel(), Y.ravel()
        self.px, self.py = px, py
        n = len(px)
        # iron: which triangle holds each grid point (-1: air), and the reaction operators at the air points
        self.tri = np.full(n, -1)
        if fe is not None:
            p, tri = fe.mesh.p, fe.mesh.tri
            X0 = p[tri]
            d1, d2 = X0[:, 1] - X0[:, 0], X0[:, 2] - X0[:, 0]
            det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            self.bary = np.zeros((n, 3))
            for i0 in range(0, n, 256):
                r0 = np.column_stack([px[i0 : i0 + 256], py[i0 : i0 + 256]])[:, None, :] - X0[None, :, 0, :]
                u = (r0[..., 0] * d2[None, :, 1] - r0[..., 1] * d2[None, :, 0]) / det[None, :]
                v = (d1[None, :, 0] * r0[..., 1] - d1[None, :, 1] * r0[..., 0]) / det[None, :]
                inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
                hit = inside.any(axis=1)
                k = inside.argmax(axis=1)
                rows = np.nonzero(hit)[0]
                self.tri[i0 + rows] = k[rows]
                self.bary[i0 + rows] = np.column_stack([1.0 - u[rows, k[rows]] - v[rows, k[rows]], u[rows, k[rows]], v[rows, k[rows]]])
            self.air = np.nonzero(self.tri < 0)[0]

    def evaluate(self, x, t=None, iron_state=None):
        """Bx, By, |B| (T) and the potential (A_z in T m, or psi in T m^2), each (ny, nx), at time t (for the
        applied field) and the iron state for x (computed if not given)."""
        return self.evaluate_frames([(t, x)], [iron_state])[0]

    def evaluate_frames(self, states, iron_states=None):
        """The same for several states [(t, x), ...] in one pass over the kernels: a list of dicts."""
        m = self.model
        px, py = self.px, self.py
        K = np.column_stack([m.Dx @ x for _, x in states])  # (Ne, frames)
        bx, by, A = (MU0 * f for f in m.metric.B_sum(px, py, m.E, m.images, K, potential=True))
        out = []
        fe = m.iron
        sh = (self.ny, self.nx)
        if fe is not None:
            sts = [iron_states[k] if iron_states is not None and iron_states[k] is not None else m.iron_state(x, 0.0 if t is None else t) for k, (t, x) in enumerate(states)]
            if not m.metric.axisym:
                ix, iy, ia = pointsum2d.iron_cart_field(fe, sts, px[self.air], py[self.air], potential=True)
        for k, (t, x) in enumerate(states):
            tt = 0.0 if t is None else t
            fx, fy, fa = bx[:, k], by[:, k], A[:, k]
            if m.Bext is not None:
                B1, B2 = m.Bext(tt)
                fx, fy = fx + B1, fy + B2
                fa = fa + m.metric.bem_pot(m.metric.A_uniform(B1, B2, px, py), py)
            if m.aext is not None:
                fa = fa + m.metric.bem_pot(np.asarray(m.aext(tt, px, py), float), py)
            if fe is not None:
                st = sts[k]
                if m.metric.axisym:
                    gz, gr = pointsum2d.iron_axi_field(fe, st, px[self.air], py[self.air])
                    fx[self.air] += gz
                    fy[self.air] += gr
                    fa[self.air] += pointsum2d.iron_axi_psi(fe, st, px[self.air], py[self.air])
                else:
                    fx[self.air] += ix[:, k]
                    fy[self.air] += iy[:, k]
                    fa[self.air] += ia[:, k]
                ins = np.nonzero(self.tri >= 0)[0]
                bix, biy = fe.B_iron(st)
                fx[ins], fy[ins] = bix[self.tri[ins]], biy[self.tri[ins]]  # total field: replaces, not adds
                fa[ins] = np.einsum("ij,ij->i", self.bary[ins], st["A"][fe.mesh.tri[self.tri[ins]]])
            out.append(dict(Bx=fx.reshape(sh).copy(), By=fy.reshape(sh).copy(), absB=np.hypot(fx, fy).reshape(sh), A=fa.reshape(sh).copy()))
        return out

    def figure(self, frames, unit_scale=1e3):
        """A plotly figure (dict) of |B| with field lines, the conductor and the iron's outline, to scale.
        frames: [(label, result of ``evaluate``)]; more than one gives a slider and a play button."""
        m = self.model
        axi = m.metric.axisym
        s = unit_scale
        zmax = float(max(np.percentile(f["absB"], 99.5) for _, f in frames)) or 1.0
        amax = float(max(np.max(np.abs(f["A"])) for _, f in frames)) or 1.0
        levels = dict(start=-amax, end=amax, size=2 * amax / 40, coloring="none")

        def pair(f):
            return [dict(type="heatmap", x=self.x * s, y=self.y * s, z=np.round(np.minimum(f["absB"], zmax), 5).astype(np.float32), zmin=0.0, zmax=zmax,
                         colorscale="Viridis", colorbar=dict(title="|B| (T)"), zsmooth="best", hovertemplate="%{x:.2f}, %{y:.2f} mm: %{z:.4f} T<extra></extra>"),
                    dict(type="contour", x=self.x * s, y=self.y * s, z=(f["A"] / amax * 1e4).round().astype(np.int32) * (amax / 1e4), contours=levels,
                         line=dict(color="rgba(255,255,255,0.75)", width=1), showscale=False, hoverinfo="skip", name="field lines")]  # fmt: skip

        seg = m.E.reshape(-1, 2, 2)
        sx = np.column_stack([seg[:, 0, 0], seg[:, 1, 0], np.full(len(seg), np.nan)]).ravel() * s
        sy = np.column_stack([seg[:, 0, 1], seg[:, 1, 1], np.full(len(seg), np.nan)]).ravel() * s
        static = [dict(type="scattergl", mode="lines", x=sx, y=sy, line=dict(color="#ff5a36", width=1.5), name="conductor", hoverinfo="skip")]
        if m.iron is not None:
            e = m.iron.mesh.p[m.iron.mesh.iface]
            static.append(dict(type="scattergl", mode="lines", x=np.column_stack([e[:, 0, 0], e[:, 1, 0], np.full(len(e), np.nan)]).ravel() * s,
                               y=np.column_stack([e[:, 0, 1], e[:, 1, 1], np.full(len(e), np.nan)]).ravel() * s,
                               line=dict(color="#ffffff", width=2), name="iron surface", hoverinfo="skip"))  # fmt: skip
        ratio = (self.y[-1] - self.y[0]) / max(self.x[-1] - self.x[0], 1e-30)
        hx, hy = 0.5 * (self.x[1] - self.x[0]) * s, 0.5 * (self.y[1] - self.y[0]) * s
        layout = dict(xaxis=dict(title="z (mm)" if axi else "x (mm)", constrain="domain", range=[self.x[0] * s - hx, self.x[-1] * s + hx]),
                      yaxis=dict(title="r (mm)" if axi else "y (mm)", scaleanchor="x", scaleratio=1, constrain="domain", range=[self.y[0] * s - hy, self.y[-1] * s + hy]),
                      height=int(np.clip(700 * ratio, 420, 900)) + (90 if len(frames) > 1 else 0), legend=dict(orientation="h", y=1.08), margin=dict(l=70, r=20, t=40, b=55))  # fmt: skip
        fig = dict(data=pair(frames[-1][1]) + static, layout=layout)
        if len(frames) > 1:
            fig["frames"] = [dict(name=lab, data=pair(f), traces=[0, 1]) for lab, f in frames]
            step = lambda lab: dict(label=lab, method="animate", args=[[lab], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
            layout["sliders"] = [dict(active=len(frames) - 1, steps=[step(lab) for lab, _ in frames], currentvalue=dict(prefix="t = "), pad=dict(t=45))]
            layout["updatemenus"] = [dict(type="buttons", showactive=False, x=0.0, y=-0.12, xanchor="left", buttons=[
                dict(label="play", method="animate", args=[None, dict(frame=dict(duration=500, redraw=True), fromcurrent=False, transition=dict(duration=0))])])]  # fmt: skip
        return fig
