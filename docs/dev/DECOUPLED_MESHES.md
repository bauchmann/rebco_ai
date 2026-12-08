# A thermal mesh of its own on the conductor: the proposal

Item (2) of the solver programme (DECISIONS D46). Written before it was built, as D46 asks; **built in 0.108.0**
(sections 2, 4 and 5; section 3's limitation stands and was measured: `QUENCH_YARDSTICK.md` section 7).

## 1. What is fixed today, and what it costs

`em3d.quench.Conduction` puts the heat model on the electromagnetic mesh: a sheet is a thermal shell on its own
triangles, element for element. The yardstick's supply-held variant needs about nine elements along a hot spot
of 30 mm for its temperature to be right (170 K; 145 K with five, 111 K with two), and nothing like that
anywhere else on 3 m of tape. A uniform mesh that fine has 15 360 triangles and takes 1727 s, nearly all of it
in the electromagnetic solves; the heat solve is small beside them.

## 2. What changes

The heat model's shell lives on a second triangulation of the SAME surface (same winding map), with its own
nodes. Everything else of the heat model (thin layers between the wraps, cooling, held nodes, bodies that only
conduct) is built on that second mesh by the tools that exist (`thermal.face_face` and friends).

Two fields cross between the meshes, and ONE sparse matrix carries both:

    W[e, j] = (1 / A_e) int over the electromagnetic triangle e of N_j dS        N_j: the heat mesh's nodal functions

- heat -> currents: the temperature the laws see on triangle e is T_e = sum_j W[e, j] T_j, the mean of the heat
  model's temperature over the triangle (rows of W sum to one);
- currents -> heat: a triangle's dissipation P_e, uniform over it as the current is, loads the heat nodes with
  F = W^T P. That is exactly int q N_j dS, it conserves the energy (sum F = sum P, because the N_j sum to one),
  and it is the adjoint of the temperature's transfer, so the coupled step keeps its form.

W is assembled from the overlap of the two triangulations, which `em3d.mortar.face_overlap_matrices` already
computes for two surfaces that face each other across a thin layer (clipped overlaps, exact for flat pairs,
with a gap tolerance well below the winding's pitch so that a triangle only meets its own turn).

Quantities that live on the electromagnetic NODES (the contacts' loss, half to each side at the nodes of the
contact's quadrature) cross with the interpolation matrix Wn[i, j] = N_j(x_i), whose rows also sum to one.
The field for the copper's k(B) goes to the heat elements as the area mean of the triangles' field (W again,
the other way round, normalised by the heat element's area).

## 3. What is NOT in the first build, and how it will show

**The law is evaluated at ONE temperature per electromagnetic triangle,** the mean. Where the temperature varies
strongly inside a triangle (a hot spot narrower than the triangle, which is the whole point of a finer heat
mesh), the triangle's resistance is that of the mean temperature, not the mean of the resistance. With a
power law and Kc(T) that is not a small error in principle. It is left out first because it touches the laws'
interface (`Model3D` gives every law one temperature per triangle); the yardstick decides whether it is needed:
"held" with the heat mesh at 48 per half circle and the electromagnetic mesh at 24, 12 and 8 against the
uniform 48. If the coarse electromagnetic mesh is the limit, the next step is the law at the overlap's
quadrature points with the element's mean field strength, which is the consistent weak form.

**No adaptivity:** the heat mesh is fixed for a run. Item (4) moves it along the tape, which needs the transfer
of the nodal temperature from one heat mesh to the next (an enthalpy-conserving projection) and a rebuild of W.

## 4. Interfaces

- `Conduction.on_model(model, shells, ..., heat_mesh={region: dict(p=, t=, chart=, chart_em=)})` (as built: the
  overlap is taken in a chart that both meshes share, not in space, because on a winding the next turn is closer
  than the facets of two different triangulations are to each other): a region with an entry gets
  its shell on those triangles; without, as today. `Conduction` holds W per region and uses it in the two
  places where it now indexes element for element; with W the identity-like matrix of a matching mesh the
  numbers are today's.
- `em3d.windings.racetrack_winding` and `spiral_winding` already make the surface for any element counts, so a
  finer heat mesh of the same winding is one more call; a helper that refines along the tape near a given
  station (graded, a constant count across) belongs to item (4) but its static form is needed here.

## 5. Tests that land with it

- The transfer: rows sum to one, W^T conserves a random load to round-off, a linear temperature on the surface
  is transferred exactly, a matching mesh gives today's coupling to round-off.
- A strip with a hot spot, heat mesh four times finer along than the electromagnetic one, against the uniform
  fine mesh: temperature and voltage within a stated tolerance, energy books closed.
- The yardstick's table with the new column, in `QUENCH_YARDSTICK.md` and `PERFORMANCE.md`.

## 6. Expected gain, as an estimate only

If the electromagnetic mesh can stay at 12 per half circle (333 s today) with the heat mesh at 48, "held" would
be right in a fifth of today's 1727 s; if it has to be 24 (1052 s), in three fifths. The second number is the
one to beat, and section 3's limitation is what stands between them.
