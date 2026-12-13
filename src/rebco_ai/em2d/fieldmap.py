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

MU0 = 4e-7 * np.pi


@nb.njit(cache=True)
def _bucket(lo, hi, x0, y0, cw, nx, ny):
    """Triangles by the cells of a grid that their bounding boxes touch: (ptr, idx), in rising triangle order."""
    nt = len(lo)
    cnt = np.zeros(nx * ny + 1, np.int64)
    for pas in range(2):
        if pas == 1:
            for c in range(nx * ny):
                cnt[c + 1] += cnt[c]
            idx = np.empty(cnt[nx * ny], np.int64)
            fill = cnt[:-1].copy()
        for t in range(nt):
            i0, i1 = max(int((lo[t, 0] - x0) / cw), 0), min(int((hi[t, 0] - x0) / cw), nx - 1)
            j0, j1 = max(int((lo[t, 1] - y0) / cw), 0), min(int((hi[t, 1] - y0) / cw), ny - 1)
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    if pas == 0:
                        cnt[i * ny + j + 1] += 1
                    else:
                        idx[fill[i * ny + j]] = t
                        fill[i * ny + j] += 1
    return cnt, idx


@nb.njit(parallel=True, cache=True)
def _locate(px, py, X0, d1, d2, det, ptr, idx, x0, y0, cw, nx, ny, tri, bary):
    for n in nb.prange(len(px)):
        i, j = int((px[n] - x0) / cw), int((py[n] - y0) / cw)
        if i < 0 or j < 0 or i >= nx or j >= ny:
            continue
        for q in range(ptr[i * ny + j], ptr[i * ny + j + 1]):
            t = idx[q]
            rx, ry = px[n] - X0[t, 0], py[n] - X0[t, 1]
            u = (rx * d2[t, 1] - ry * d2[t, 0]) / det[t]
            v = (d1[t, 0] * ry - d1[t, 1] * rx) / det[t]
            if u >= -1e-9 and v >= -1e-9 and u + v <= 1.0 + 1e-9:
                tri[n] = t  # the lowest index that holds the point, as the search over all triangles gave
                bary[n, 0], bary[n, 1], bary[n, 2] = 1.0 - u - v, u, v
                break


def locate(px, py, p, tri):
    """The triangle that holds each point (-1: none) and the point's barycentric coordinates in it, through a
    grid of buckets: compiled, in threads, linear in points plus triangles. Until 0.115.3 this was points x
    triangles in numpy, 25.6 s for 151 200 points and 21 860 triangles, more than the field itself."""
    px, py = np.ascontiguousarray(px, float), np.ascontiguousarray(py, float)
    X = np.asarray(p, float)[np.asarray(tri)]
    d1, d2 = np.ascontiguousarray(X[:, 1] - X[:, 0]), np.ascontiguousarray(X[:, 2] - X[:, 0])
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    lo, hi = X.min(axis=1), X.max(axis=1)
    pad = 1e-6 * float((hi - lo).max())
    lo, hi = lo - pad, hi + pad
    x0, y0 = lo.min(axis=0)
    span = hi.max(axis=0) - lo.min(axis=0)
    cw = max(float(np.sqrt(span[0] * span[1] / max(len(tri), 1))), 1e-300)  # about one triangle per cell
    nx, ny = int(span[0] / cw) + 1, int(span[1] / cw) + 1
    ptr, idx = _bucket(lo, hi, x0, y0, cw, nx, ny)
    out, bary = np.full(len(px), -1), np.zeros((len(px), 3))
    _locate(px, py, np.ascontiguousarray(X[:, 0]), d1, d2, det, ptr, idx, x0, y0, cw, nx, ny, out, bary)
    return out, bary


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
            self.tri, self.bary = locate(px, py, fe.mesh.p, fe.mesh.tri)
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
        bx, by, A = (MU0 * f for f in m.metric.B_sum(px, py, m.E, m.images, K, potential=True, tol=m.post_tol))
        out = []
        fe = m.iron
        sh = (self.ny, self.nx)
        if fe is not None:
            sts = [iron_states[k] if iron_states is not None and iron_states[k] is not None else m.iron_state(x, 0.0 if t is None else t) for k, (t, x) in enumerate(states)]
            ix, iy, ia = m.iron_at_points(sts, px[self.air], py[self.air])  # direct, or clustered on a large map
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
