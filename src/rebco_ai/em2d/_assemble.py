"""The dense Newton matrix of Model2D, scaled, in one pass and in the precision asked for.

    out[i, j] = d[i] ( M[i, j] / dt + [Dx^T diag(hd) Dx][i, j] + [Dx^T (diag(cx) Bx + diag(cy) By) Dx][i, j] ) d[j]

Written as loops because the numpy form of the same expression makes five temporaries of the size of the matrix
and three sparse-dense products: 29 % of a run at 1000 unknowns (docs/dev/PROFILE_2D.md, finding 3).

Serial on purpose. The matrix is built a few hundred times per run, not once per solver iteration, and a
parallel loop in numba has cost 3-6x on small machines in the research code (thread dispatch per call).
"""

import numba as nb


@nb.njit(cache=True)
def newton_matrix(out, M, inv_dt, hd, d, ip, ix, dv, has_r, cx, cy, Bx, By, g, gD):
    """Fill out[:N, :N]. ip, ix, dv: Dx in CSR form (rows: elements, columns: unknowns). g (Ne), gD (N): work
    space. ``out`` may be float32 or float64; the sums are formed in float64 and rounded on storage."""
    N = M.shape[0]
    Ne = hd.shape[0]
    for i in range(N):
        s = d[i] * inv_dt
        for j in range(N):
            out[i, j] = s * M[i, j] * d[j]
    for e in range(Ne):
        for a in range(ip[e], ip[e + 1]):
            wa = d[ix[a]] * dv[a] * hd[e]
            for b in range(ip[e], ip[e + 1]):
                out[ix[a], ix[b]] += wa * dv[b] * d[ix[b]]
        if not has_r:
            continue
        ce, se = cx[e], cy[e]
        if ce == 0.0 and se == 0.0:
            continue
        for q in range(Ne):  # row e of diag(cx) Bx + diag(cy) By ...
            g[q] = ce * Bx[e, q] + se * By[e, q]
        for j in range(N):
            gD[j] = 0.0
        for q in range(Ne):  # ... times Dx ...
            for b in range(ip[q], ip[q + 1]):
                gD[ix[b]] += g[q] * dv[b]
        for j in range(N):
            gD[j] *= d[j]
        for a in range(ip[e], ip[e + 1]):  # ... and Dx^T from the left: into the rows of the nodes of e
            ia = ix[a]
            wa = d[ia] * dv[a]
            for j in range(N):
                out[ia, j] += wa * gD[j]
