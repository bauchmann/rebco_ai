# Source fields, coils, iron and permanent magnets

The field of prescribed currents, a coil from a cross-section or a ROXIE file, a field from a table, and iron and magnets in 2D and 3D. The index of the pages is `USAGE.md`.

## A coil as a source: the field of prescribed currents, with or without iron (2D, 0.97.0)

For a field map, harmonics or field derivatives of a magnet whose currents are given (no screening currents, no
time stepping), build the model as a source only: no conductor law, no inductance matrix.

```python
from rebco_ai.em2d import Model2D, Sheet

sheets = [Sheet((z0, r), (z1, r), None, group=0, ne=200) for r in radii]            # the winding as current sheets
model = Model2D(sheets, [dict(circuit=0, weight=1.0)], metric="axi", iron=iron, source_only=True)
x = model.uniform_state([I])                    # uniform current density; the group's current shared by its sheets
st = model.iron_state(x)                         # the iron's nonlinear solve, once
Bz, Br = model.field_at(x, z, r, iron_state=st)  # points in the air
d = model.field_derivatives(x, z_axis, 0 * z_axis, order=8, iron_state=st)
```

The numbers are those of the full model. `run` and `step` raise on it. What the set-up still costs is the iron's
(KNOWN_ISSUES 0.97.0). Several yoke pieces: `IronMesh.merge` (0.92.0); pieces that TOUCH are one body and need `merge(..., weld=True)` (0.115.3; without it they are refused, and before that they gave a wrong field silently).

## Iron (nonlinear, both metrics)

```python
from rebco_ai.em2d.iron import Iron, IronMesh, axi_torus_mesh, disc_mesh
from rebco_ai.materials.bh import BHCurve

bh = BHCurve.from_file("my_steel.txt", pack=0.985, source="supplier data sheet ...")   # two columns: B (T), H (A/m)
bh = BHCurve(B, H, pack=0.985, source="supplier data sheet ...")   # the same from arrays (pack= since 0.94.0)
mesh = IronMesh(p, tri, iface, dir_nodes)                           # or IronMesh.from_gmsh(...), or a structured mesh
model = Model2D(sheets, groups, images=Images.quarter_odd(), iron=Iron(mesh, bh), aperture=dict(...))
out = model.run(current, t_end, ...)                                 # unchanged
out[-1]["C"]                         # harmonics now include the iron's field
out[-1]["Wtot"]                      # magnetic energy including the iron (J/m; J in axisymmetry)
st = model.iron_state(out[-1]["x"])  # the iron's state for any recorded x: it has no memory
np.sqrt(st["b2"])                    # |B| per iron triangle; model.iron.B_points(st, px, py): its field in the air
```

A magnet with a sector symmetry (a quadrupole: `Images.sector(4)`, a sextupole: `Images.sector(6)`) with its yoke
as one sector:

```python
from rebco_ai.em2d.iron import IronMesh, sector_mesh
mesh = IronMesh(p, tri, iface, cut=(nodes_on_one_cut_face, nodes_on_the_other))    # from any mesher; the faces need not match
mesh = sector_mesh(R_in, R, np.pi / 2, nr=8, nt=12)                                # or a structured sector of a ring
model = Model2D(sheets, groups, images=Images.sector(4), iron=Iron(mesh, bh), aperture=dict(...))
```

With `Images.sector(4, mirror=+1)` the model is half a sector and its straight faces are mirror lines: hold the
nodes of the one on which the potential is odd (`dir_nodes`), no `cut` (`KNOWN_ISSUES.md`, 0.52.0).

- **What is meshed.** Only the iron (triangles). The air is not: the iron couples to the sheets through boundary
  elements on its surface. `interface_edges` are the edges of the iron's boundary that face air, `held_nodes` the
  nodes where the potential is zero by symmetry (on a mirror line across which the current changes sign). A
  mirror line across which the current keeps its sign needs nothing: no interface edges, no held nodes.
- **Axisymmetric:** `Iron(mesh, bh, metric="axi")` with the mesh in (z, r). Nodes on the axis are held (psi = 0
  there); `axi_ball_mesh` does it for you. `bz_axis`, `field_at` and `psi_at` include the iron.
- **Meshes without a mesh generator:** `disc_mesh` (CARTESIAN: a disc or a ring in the x-y plane), `axi_torus_mesh`
  (AXISYMMETRIC: a ring of rectangular section, entirely at r > 0), `axi_ball_mesh` (axisymmetric: a ball on the
  axis); several pieces: `IronMesh.merge` (touching pieces of different material: `weld=True`, the same nodes along the shared face). Anything else: build it with gmsh and call `IronMesh.from_gmsh(surface_tag,
  interface_curve_tags, held_curve_tags)`, or pass arrays: `IronMesh(p, tri, iface, dir_nodes)` with the nodes `p`
  (N, 2), in the axisymmetric metric as (z, r); the triangles `tri` (Nt, 3); the boundary edges towards the air
  `iface` (Nb, 2) as node pairs in any orientation; the held nodes `dir_nodes`.
- **Iron that touches the axis** (a solid plate, a plug): there is no helper for it yet. In your own arrays the
  nodes on the axis are passed as `dir_nodes`, and the edges ON the axis are not interface edges; `axi_ball_mesh`
  is the worked case to copy from.
- **The B-H curve is yours.** None is shipped. `BHCurve(B, H, source=...)`, `BHCurve.from_file(...)`,
  `BHCurve.linear(mu_r)`. `pack` folds a lamination packing factor into the curve. Give the table up to the
  fields of the run: above its last point the curve is not on the slope of free space (KNOWN_ISSUES 0.115.0).
- **Iron in plates or rods, with the flux not along them** (0.115.0): the packing factor is right only ALONG
  the iron. Use a homogenised law, in `Iron` and in `Iron3D` alike:

  ```python
  from rebco_ai.materials.bh import AnisotropicBH, BHCurve, LaminatedBH
  solid = BHCurve(B, H, source="...")                                   # the SOLID iron: no pack=
  plates = LaminatedBH(solid, 0.78, normal=(0, 0, 1))                   # plates stacked along z, 78 % iron
  towers = AnisotropicBH.rods(solid, 0.5, axis={"from_point": (0, 0, 0)})   # rods that point at the origin
  iron = Iron3D(p, tet, {0: plates, 1: towers, 2: solid}, region=region)    # a law per region
  ```

  The axis or normal is a vector, a function `X (n, d) -> (n, d)`, or `{"from_point": x0}`, in the model's
  coordinates; in 2D it lies in the model plane, (x, y) or (z, r), so plates stacked along the axis of an
  axisymmetric model are `normal=(1, 0)`. Iron organised along the direction out of a 2D model's plane is
  isotropic in the plane: a plain `BHCurve` with `pack=`. What the laws leave out, and how far the isotropic
  packing factor is off across plates (62 %): KNOWN_ISSUES 0.115.0.
- **The applied field reaches the iron** (`Bext`, `aext`). With one, `field_at` needs the time `t`.
- **Many points** (0.116.0): `field_at`, `psi_at` and field maps cluster the points from 20 000 points and 2e7
  pairs up, to `model.post_tol` = 1e-8 of the largest value; `model.post_tol = None` forces the direct sum,
  `1e-6` is faster. A finer map than the default: `FieldMap(model, n_max=..., budget=1e15, budget_axi_iron=1e15)`.
- **No sheet may lie inside the iron**; the model refuses it.
- **Cost.** The iron is solved to convergence at every residual evaluation of the sheet solver. On the 14 T
  block-coil benchmark (4560 unknowns, 1200 iron nodes) that is included in the timings of `PERFORMANCE.md`.
- **A complete model with iron to start from:** `rebco_ai.benchmarks.hts14` (the 14 T block coil):
  `hts14.build(n_lines=3, ne=20)`, `hts14.geometric(model, 27485.0)` for the field of uniform turn currents,
  `hts14.first_ramp(report=rep)` for the screening-current ramp.
- Example with its report: `examples/pancake_in_iron_report.py`.

## Permanent magnets

```python
from rebco_ai.em2d.iron import Iron, IronMesh, PermanentMagnet

mesh = IronMesh(nodes, triangles, interface_edges, held_nodes, region=region_per_triangle)   # or from_gmsh([tag1, tag2, ...], ...)
iron = Iron(mesh, {0: bh_of_the_yoke,                                           # a BHCurve
                   1: PermanentMagnet((0.0, 1.2), mu_r=1.05, source="data sheet ..."),   # Br = (Bx, By) in T; (Bz, Br) in axisymmetry
                   2: PermanentMagnet(lambda x, y: ..., mu_r=1.05)})            # or a direction that varies over the piece
model = Model2D(sheets, groups, iron=iron)
st = model.iron_state(x)
iron.B_points(st, px, py)             # field in the air (magnets and iron; add the sheets' own field)
iron.B_iron(st), iron.H_iron(st)      # B and H per triangle; H = nu (B - Br) in a magnet
iron.magnet_working_point(st)         # per magnet region: B and mu0 H along the magnetisation (min, mean, max)
```

- **A magnet is a region of the iron mesh** with the law `PermanentMagnet`: the recoil line
  B = mu0 mu_r H + Br. Magnets, iron and both together are solved by the same finite elements and boundary
  elements; a mesh of magnets alone needs no iron. Regions are integers per triangle.
- **Check where the magnets work.** The law has no knee: a magnet driven below the knee of its demagnetisation
  curve loses magnetisation in reality and keeps it here. `magnet_working_point` gives mu0 H along the
  magnetisation; compare its lowest value with the knee field of your grade at your temperature. The run
  report prints it.
- **The magnets are static**: their field is there when a run starts, so a conductor without current starts
  without screening currents, as if cooled in the field, and its critical current sees the field from the
  first step. `Iron(..., magnet_scale=lambda t: ...)` ramps every remanence in time instead; that is a magnet
  of adjustable strength, not a magnet that is moved towards the conductor.
- **Energy**: `energy_total` and `Wtot` include the magnets' field energy. The energy of a current in a
  magnet's field is represented half on the sheets and half in the magnet's elements, so energy balances
  with a magnet close to the mesh's accuracy, not to the solver's (`KNOWN_ISSUES.md`, 0.18.0).
- No remanence data is shipped: Br and mu_r are yours, with their source.
- Example with its report: `examples/halbach_tape_report.py` (a tape in a 16-segment Halbach ring).

## A cos-theta coil cross-section

The generator places cable envelopes; what is inside is a choice (2 layers for a Rutherford cable, N for a stack of
tapes). The numbers below are invented.

```python
import numpy as np
from rebco_ai.coils import CableEnvelope, cos_theta_block, sheets_of
from rebco_ai.em2d.model import Model2D
from rebco_ai.kernels.log2d import Images

cable = CableEnvelope(15e-3, 1.7e-3, 2.1e-3, ins_width=0.15e-3, ins_thick=0.12e-3)
turns = cos_theta_block(cable, 9, radius=28e-3, phi=0.005, alpha=0.0)
turns += cos_theta_block(cable, 5, radius=28e-3, phi=np.radians(48.0), alpha=np.radians(50.0))
sheets, groups = sheets_of(turns, n_layers=2)
m = Model2D(sheets, groups, images=Images.sector(2, mirror=1),
            aperture=dict(x0=0.0, y0=0.0, R_ref=17e-3, npts=64), source_only=True)
C = m.harmonics(m.uniform_state(11e3))
print("B1 (T), b3 (units):", C[0].real, 1e4 * C[2].real / C[0].real)
```

`Images.sector(2, mirror=1)` completes the first quadrant to a dipole, `sector(4, mirror=1)` the first eighth to a
quadrupole. Positive current in the first quadrant gives a NEGATIVE B1. For a yoke pass `iron=` as for any model.
The blocks are not checked against each other for overlap.

## A coil from a ROXIE file

`pip install "rebco_ai[roxie] @ ..."`. The cable database is given explicitly: the path written in the .data file is
another machine's.

```python
from rebco_ai.io.roxie import read_coil

coil = read_coil("magnet.data", "roxie.cadata", jc_data="raw")
print(coil.not_read)                      # what the file asks for and this does not do: iron, quench, ...
C = coil.harmonics(R_ref=17e-3)
m = coil.margins(self_field="none")
print(m["B"].max(), 100 * m["load_line"].max(), m["dT"].min())
```

**Ask whether the critical-current data were corrected for the strand's self field, and say it** (`jc_data`,
`correction`; DECISIONS D62). Raw data go with `self_field="none"`, which is also ROXIE's default. Corrected data need the
self field put back by the same rule: "strand" (at the strand's radius), a radius in m, or "cell" (ROXIE with LSELF=T).
A pair that does not match warns. The load line is straight: with saturating iron it is not.

### Its yoke, from the .iron file

Needs gmsh too (extra `mesh`; also in `dev`). Files included with `include()` are looked for beside the file that names them.

```python
magnet = coil.with_iron("magnet.iron", "roxie.bhdata", h=5e-3, per_element=4)
C = magnet.harmonics(R_ref=17e-3, x0=97e-3)        # about the centre of one aperture
m = magnet.margins(self_field="none")              # the load line is straight through this working point
magnet.scale_current(0.1).harmonics(R_ref=17e-3, x0=97e-3)
```

- **Giving up a symmetry line:** `coil.with_iron(..., unfold="y")` (or `"x"`, `"xy"`) mirrors the yoke across that line and
  makes the turns on both sides the model's own. For what the symmetry forbids: the two poles of a dipole as two
  windings of a network (a CLIQ unit from pole to pole), given to `dynamics` as `sections`. The static field is unchanged;
  the cost is that of twice the turns and iron per line.
- **Mesh:** `per_element` edges per element where the file has `Lmesh` (ROXIE's are quadratic, these linear: 2 at least),
  at most `h` elsewhere. Halve both and compare. An LHC dipole at 6.8 kA: b2 moved by 0.3 units and b3 by 0.02 from h = 10 to 5 mm.
- **An arc whose two points lie on a diameter** can be either half circle, and in ROXIE the choice hangs on rounding. Say it:
  `half_circles="in"` (a notch cut into the area that uses the line), `"out"`, or per line `{"ln4a": "in"}`, and with the area
  where two share the line, `{"ln4a": ("in", "arinsert")}`. The default does what ROXIE does, and warns or raises. In the file
  a third keypoint instead of the radius settles it for both programs.
- `read_iron(path).outline("aryoke", h)` gives an area's polygon, to plot before meshing.
- Where a strand is beyond the critical surface the temperature margin is negative; ROXIE writes zero.

### To look at it

```python
from rebco_ai.post.roxie_view import write_viewer

write_viewer(magnet, "magnet.html")                # or the coil alone: write_viewer(coil, "coil.html")
```

One file that opens in any browser, without a network. Menus choose what yoke and coil show, the overlay (field
arrows, peak field) and the view: the quadrant or half that is modelled, cut at its symmetry lines, or the full magnet; wheel or pinch zooms, dragging moves, a
double click shows everything again, and the pointer reads values. The field of the linear triangles is averaged onto
the nodes of each material for the plot: right at a sharp corner of the yoke the largest |B| is lower than ROXIE's (2.1 against 2.4 T in
an LHC dipole) and depends on the mesh, as the corner's field itself does.

## A source field from a table

The field of a magnet computed or measured elsewhere, on a regular grid, as the source of a model
(`KNOWN_ISSUES.md`, 0.57.0, says what a table can and cannot hold; DECISIONS D28).

```python
from rebco_ai.kernels.tables import FieldTable2D, FieldTable3D

# 3D: x, y, z the grid's axes (m); B (nx, ny, nz, 3) in tesla per unit of the scale
table = FieldTable3D(x, y, z, B=B)                         # or A=..., or both; origin=(...) for the gauge
model = Model3D(mesh, law, sources=[table])
out = model.run(None, t_end, dt_max=..., source_currents=lambda t: np.array([ramp(t)]))   # the scale against time

# 2D: u, v = x, y (Cartesian) or z, r (metric="axi"); B (nu, nv, 2) = (Bx, By) or (Bz, Br)
table = FieldTable2D(u, v, B=B, scale=ramp)                # scale: a function of t
model = Model2D(sheets, groups, aext=table)
```

- The grid must cover everything that asks for the field: every sheet, and the iron's surface if there is iron.
  A point outside is an error, not an extrapolation.
- The table's flux density is part of the field in Kc(B), with the sheets' own.
- Several fields with different time courses: several tables (3D: several sources, one scale each).
- From B alone the vector potential is fixed up to a gradient. For a tape between terminals whose circuit does
  not close in the model, or a 2D conductor with its return elsewhere, give `A` as well.

## A source field from data on a boundary (0.122.52)

When a field is known on a closed surface round the conductors (from another code, a measurement, a formula), it
need not be tabulated in the volume or rebuilt from strands. The model finds the current sheet on that surface whose
field has the prescribed NORMAL flux density; inside, that is the prescribed field, with its vector potential.

```python
from rebco_ai.em3d import BoundaryField3D, box_surface, sphere_surface
src = BoundaryField3D(*sphere_surface((0, 0, 0), 0.05, 800), B)     # B: a function X (k, 3) -> (k, 3), or values at the centroids
Model3D(mesh, law, sources=[src]).run(None, t_end, source_currents=lambda t: np.array([ramp(t)]))

from rebco_ai.em2d import BoundaryField2D, circle_curve
field = BoundaryField2D(circle_curve((0, 0), 0.05, 128), B=B2, scale=ramp)   # B2: (x, y) -> (Bx, By); or A=(x, y) -> A_z
Model2D(sheets, groups, aext=field)
StrandDynamics(ops, field, ...)        # the strand model takes the same object, or a FieldTable2D; coil.dynamics(current, source=field)
```

- **Only the normal component is used.** Giving both the normal and the tangential field would be redundant, and a
  pair that does not match puts sources inside.
- **Keep conductors and iron two boundary elements inside the surface** (`src.edge`, `field.edge`). Measured, a loop
  outside a sphere of 50 mm with 800 nodes (9 mm edges): 2e-4 of the field at 0.7 of the radius, 1.8e-3 at 0.9,
  2.4e-2 at 0.97. In 2D, 128 segments on a circle: 1.4e-4, 1.9e-4, 7e-4.
- **A point outside the surface is refused**: the sheet's field there is not the prescribed one.
- **A field with sources inside is refused** (`net_flux` above 1 %): the flux through a closed surface is zero.
- **It is an applied field.** It has no circuit and does not feel the model: a source whose voltage matters stays a
  coil or strands.
- **With a yoke** (0.122.53, D79) the boundary goes round the iron, and the field is the one WITHOUT that iron, which
  answers it: in `Model2D`, `Model3D` and in the strand model (`magnet.dynamics(current, source=field)`). A field map
  that already holds the yoke's answer belongs to a model without the yoke. In the strand model a `source` given as
  a plain function of the time is refused with a yoke.
- 3D: the surface's inductance matrix is dense (800 nodes 0.1 s, 3200 nodes 3 s to build).

**Axisymmetric: `BoundaryFieldAxi`**, for `Model2D(..., metric="axi")`. Ring currents on a curve of the (z, r) half
plane, of constant density per segment, whose flux function psi = r A_theta has the prescribed values.

```python
from rebco_ai.em2d import BoundaryFieldAxi, half_circle_curve, circle_curve
field = BoundaryFieldAxi(half_circle_curve(0.0, 0.05, 64), B=B2, scale=ramp)        # B2: (z, r) -> (Bz, Br); the section of a sphere
field = BoundaryFieldAxi(circle_curve((0.0, 0.03), 0.006, 64), A=A2, scale=ramp)    # A2: (z, r) -> A_theta; the section of a torus
Model2D(sheets, groups, metric="axi", aext=field)
```

- **What the data determine is not what it is in the plane.** Along the curve d(psi)/ds = r B.n, and psi = 0 on the
  axis. So the curve of a region that reaches the axis runs **from the axis to the axis** (the axis closes it and
  carries nothing), and B on it fixes the field with no free constant. The corners on the axis are the two ends of
  the list; a closed polygon with one side on the axis (a rectangle from r = 0) is taken too.
- **A closed curve that does not reach the axis takes A_theta only.** It goes round a hole, and the flux through
  the hole is not in B on the curve (the restriction of an axisymmetric `FieldTable2D` that starts at r > 0). B
  there is refused; so is a point in the hole.
- **A field with sources inside is refused**: psi summed from one end of the curve must come back to zero at the
  other (`net_flux`). (Bz, Br) with the components exchanged fails this too.
- Second order in the segment. Measured, three loops outside a half circle of 50 mm, B at 0.3, 0.7 and 0.9 of the
  radius over the largest field: 7e-4, 9e-4, 1.3e-3 with 32 segments; 1.8e-4, 2.1e-4, 2.8e-4 with 64; 4e-5, 5e-5,
  6e-5 with 128. At 0.97 of the radius: 9e-3, 8e-4, 7e-5: keep the conductors two segments inside, as in the plane.
- **The axis is not a boundary**: on it and next to it the field is as good as elsewhere (64 segments: Bz 1.6e-4 on
  the axis, A_theta 1.6e-4 of its own value at r = 1 nm, Br = 0 on the axis exactly).
- With iron the curve goes round the iron, as above. `field.psi(t, z, r)` is the flux function.
- Not for the strand model, which is Cartesian.

## Iron and permanent magnets in 3D

```python
from rebco_ai.em3d import Model3D
from rebco_ai.em3d.iron import Iron3D, halbach_remanence
from rebco_ai.em3d.volume import annulus_tets, box_tets, delaunay_ball
from rebco_ai.materials.bh import BHCurve

p, tet = box_tets(xe, ye, ze)                       # or any tetrahedral mesh (nodes in metres, (m, 4) indices)
fe = Iron3D(p, tet, BHCurve(B, H, pack=0.985))      # several separate bodies in one mesh are fine

model = Model3D(mesh, law, sources=coils, iron=fe)  # sheets, holes, terminals, source coils
out = model.run(B_of_t, t_end, dt_max=..., report=rep)
out[-1]["iron"]                                     # the iron's state; out[-1]["B_iron"]: its field at the triangles
model.field_at(x, X, B=B, iron_state=out[-1]["iron"])   # field at points in the air, iron included
fe.B_iron(out[-1]["iron"])                          # B per tetrahedron (T)

# without a model: the iron in a given source field H_s (A/m) at fe.cen, the centroids of its boundary triangles
st = fe.solve(Hs)                                   # st.converged, st.it
fe.field_at(st, X)                                  # the iron's reaction B (T) at points in the air

# permanent magnets: a remanence per tetrahedron (zero where the element is iron)
p, tet = annulus_tets(ri, ro, length, n_az=48, n_rad=2, n_z=24)
fe = Iron3D(p, tet, BHCurve.linear(1.0), Br=halbach_remanence(p[tet].mean(axis=1), 1.2, nseg=16), mu_r_magnet=1.05)
st = fe.solve(np.zeros((fe.nt, 3)))
```

- **A large iron: `Iron3D(p, tet, bh, bem="hmat")`** (0.60.0) holds the boundary elements compressed and solves
  iteratively; from about 10 000 boundary triangles it is faster and takes a fraction of the memory (a yoke of
  17 712 triangles: 2.8 GB for 11.6). Options `bem_tol` (1e-6: the two paths agree to about 1e-7), `bem_leaf`,
  `pc_tol`. With `images=` as below. The default, `bem="dense"`, is unchanged; limits in KNOWN_ISSUES 0.60.0.
- **Symmetry: mesh the part of the iron in the model's fundamental domain** and give `Iron3D` the model's own
  images (`Model3D` insists that they are the same list):
  ```python
  from rebco_ai.linalg.hmat_point import combine_images, mirror_images, sector_images
  images = combine_images(sector_images(4), mirror_images("z", signs=[-1.0]))   # a quadrupole, odd in z
  fe = Iron3D(p, tet, bh, images=images)          # an eighth of the yoke
  model = Model3D(mesh, law, images=images, sources=all_the_coils, iron=fe)
  fe.ties                                         # what was tied: per pair of cut faces, nodes and triangles
  ```
  Faces of the mesh in a mirror plane and on the two cuts of a sector must be FLAT and lie exactly in those
  planes; they are recognised and are not surface. The two cut faces of a sector need not have the same mesh
  (they are tied in the mean, the coarser one the master), but they must be the same face turned: an error says
  so if their areas differ. A piece of iron that does not reach the sector's edge needs nothing. Results (field
  operators, `field_at`, the vector potential) are of the whole arrangement; `fe.B_iron` is the sector's.
  (`KNOWN_ISSUES.md`, 0.53.0 and 0.56.0; `docs/dev/SECTOR_SYMMETRY.md`.)
- **What you mesh:** the iron and the magnets only, as tetrahedra. The air is not meshed. gmsh meshes work
  (pass nodes and tetrahedra); `box_tets`, `delaunay_ball` and `annulus_tets` need no mesher.
- **`fe.field_at` and `record["B_iron"]` are the iron's REACTION** (what it adds to the field of the currents
  and the applied field); `model.field_at(..., iron_state=)` is the total.
- **Cost:** the boundary elements are dense. Count the boundary triangles (`fe.nt`): 5000 set up in under a
  second, 10 000 in 6.5 s, and it grows with the cube. In a coupled run every time step takes a few passes
  (sheets, then iron), each a full solve of the sheets.
- **With a volume conductor** (`Model3D(mesh, law, volume=TetMesh(...), iron=fe)`): the iron is magnetised by
  the eddy currents of the solid as well, and its flux enters the solid's equations (the iron's vector
  potential on the tetrahedra). Records carry `Qv`, `Wiron` as before. Each pass of the iron iteration evaluates
  that potential at 8 points of every tetrahedron of the conductor by direct sums, which is what such a run
  costs beyond one with sheets. Not with images (refused).
- **Limits** (KNOWN_ISSUES 0.44.0): no yoke that closes round a net current; field points in the air only;
  holes' edges not closer to the iron than a tetrahedron size. Contacts and electrodes beside iron:
  KNOWN_ISSUES 0.122.51.
