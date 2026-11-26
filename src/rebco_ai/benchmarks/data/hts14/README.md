# Data of the 14 T HTS block-coil benchmark (HTS14)

Published here with the benchmark author's agreement (DECISIONS D13).

| File | Content | Origin |
|---|---|---|
| `bh.txt` | B (T), H (A/m): the yoke's B-H curve, 33 points, 0 to 7.49 T | the benchmark definition: ROXIE's table BHiron2 with the lamination filling factor 0.985 already applied (B = 0.985 B_iron + 0.015 mu0 H) |
| `yoke_h4_16mm.npz` | quarter-yoke mesh, element size 4 mm at the cut-out and 16 mm at the outer radius: nodes `p`, triangles `tri`, interface edges `iface`, held nodes `dir_nodes` | generated with gmsh from the key points in `benchmarks/hts14.py` (`yoke_mesh_gmsh`) |
| `yoke_h2_8mm.npz` | the same at 2 mm and 8 mm | same |

The meshes are stored because the test environments have no mesh generator, and because a reference test
should not depend on a mesh generator's version.
