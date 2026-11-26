# Capabilities

What the code can compute, per version. A feature is listed only once it has a passing reference test;
planned features are marked as such.

| Feature | Status | Since | Reference test |
|---|---|---|---|
| 2D nonlinear iron, Cartesian and axisymmetric: P1 finite elements in the iron coupled to boundary elements on its surface (the air is not meshed), any single-valued B-H curve with a packing factor, mirror symmetry with held nodes, several iron pieces; coupled into `Model2D` (reaction potential in the equations, its linearization in the Jacobian, its field in Kc(B), in the harmonics and in `bz_axis` / `field_at`), also with circuits; energy including the iron (`em2d.iron`, `materials.bh`) | available | 0.12.0 | `tests/unit/test_em2d_iron.py`, `test_kernels_ring.py`, `examples/pancake_in_iron_report.py` |
| Benchmark: 14 T HTS block-coil dipole in a nonlinear yoke (`benchmarks.hts14`): definition, B-H curve, yoke meshes; uniform-current field and stored energy against GetDP, screening-current ramp against GetDP and the research code | available | 0.12.1 | `tests/unit/test_benchmark_hts14.py`, `tests/reference/test_hts14.py` |
| 3D BEM-FEM iron; permanent magnets (2D and 3D) | planned | | |
| Mortar coupling between layers | planned | | |
| Heat conduction in 2D, Cartesian (per unit length) and axisymmetric: lines and triangles with a shared nodal temperature, anisotropic layups, enthalpy form (energy exact for any step), temperature-dependent k in a full Newton, thin insulation layers between non-matching meshes as a law or resolved through their thickness, convective cooling, held nodes, lumped links, adaptive or error-driven steps, energy book, run report (`rebco_ai.thermal`) | available | 0.11.0 | `tests/unit/test_thermal.py`, `examples/pancake_heat_pulse_report.py` |
| Quench in 2D, both metrics: the conductor's temperature stepped with the currents (implicit, fixed point per step) and fed back into Kc(B, T) and the copper's rho(T, B); adiabatic (per element, sheet or group) or with the heat-conduction model; with prescribed currents or a circuit; stop at a hot-spot limit; sheet laws `Stabilised`, `OhmicT`, `KcLinearT`, `KcOfT` (`em2d.quench`) | available | 0.13.0 | `tests/unit/test_em2d_quench.py`, `examples/quench_pancake_report.py` |
| 3D thermal (face-to-face and edge-to-face interfaces), quench in 3D with propagation along the conductor | planned | | |
| 3D T-V-ψ | planned | | FiQuS benchmark |
| T-ψ bulk eddy currents | planned | | |
| Cable generator (stack, Roebel, T², DTM, SCSC, oblong SCSC) | planned | | |
| Critical current: constant, Kim, tables | available | 0.1.0 | `tests/unit/test_materials_ic.py` |
| Fleiter-Ballarino law: the original note's parameters (Fujikura tape, 4.2-77 K, 0.5-17 T); the HTS14 benchmark set (20 K only); a fitter for your own dataset (`fitting.fit_fleiter`) | available | 0.4.0 | `tests/unit/test_materials_ic.py`, `test_materials_fitting.py` |
| Critical current and n from RRI dataset 13708690 (SuperOx), Senatore decomposition, 15-85 K, 0-8 T, with an approach to Tc (88.2 K) | available | 0.1.0 | same |
| Sheet laws: power law (constant or fitted n), power law with parallel copper, ohmic | available | 0.1.0 | same |
| Copper rho(T, RRR, B), k, cv; Hastelloy, G-10, 316 stainless, Kapton; multilayer layups | available | 0.1.0 | `tests/unit/test_materials_thermal.py` |
| Critical current and n from RRI dataset 23536374 (Faraday Factory Japan), 20-85 K, 0-8 T | available | 0.2.0 | `tests/unit/test_materials_fitting.py` |
| Fitting a new Ic(B, θ, T) dataset (loader for RRI workbooks, Senatore fitter, n fit) | available | 0.2.0 | `tests/reference/test_ic_fit_regeneration.py` |
| SST (Shanghai Superconductor) tape | not shipped: no coherent public dataset (DECISIONS D11); 0.3.0-0.3.1 carried a law that was withdrawn | | |
| RRI fits extended to 4.2 K and (up to 40 K) to 19 T with field and temperature ratios borrowed from another tape: `senatore.superox(T, extended=True)`, `senatore.ffj(T, extended=True)`. Tested error 5-11 % rms; read KNOWN_ISSUES 0.5.0 | available | 0.5.0 | `tests/reference/test_ic_constrained_fit.py`, `tests/unit/test_materials_fitting.py` |
| SuperPower | planned (needs a licensed or published source) | | |
| Homogenised cable models | planned | | |
| GPU (CUDA) kernels | planned | | |
| Run reports: one self-contained HTML file per computation (inputs, geometry and material viewers, versions, git state, machine, run statistics, embedded input files and driver, machine-readable record) | available | 0.6.0 | `tests/unit/test_report.py`, `examples/hot_spot_report.py` |
| 2D thin-sheet screening currents, Cartesian: transport current and uniform applied field, parallel groups (insulated or joined tapes), mirror symmetry, field-dependent Kc in the Newton Jacobian or lagged, fixed or error-driven steps, loss and energy books, harmonics, moment (`em2d.Model2D`). Since 0.8.0 3-6x faster than the research code on the PSI stack (Newton-Krylov; `Model2D.linear = "direct"` is the dense cross-check) | available | 0.7.0, 0.8.0 | `tests/unit/test_em2d_model.py`, `test_gmres.py`, `tests/reference/test_psi_stack.py` |
| 2D thin-sheet screening currents, axisymmetric (solenoids, pancakes): the same solver with `metric="axi"`, sheets as conical bands about the axis, totals in V, H and J; uniform axial field or any applied potential (`aext`); mirror about z = 0; field on the axis and at points, flux function, axial moment (`bz_axis`, `field_at`, `psi_at`, `moment_z`) | available | 0.9.0 | `tests/unit/test_em2d_axi.py`, `test_kernels_ring.py` |
| 2D circuits with free currents, both metrics: a network closes the terminals and is solved with the field in one Newton system (`Model2D.run_circuit`, `step_net`; `em2d.circuit`: turn-level ladder of a metal- or no-insulation winding with finite contact resistance, supply or dump resistor with diodes, shorted or resistively closed circuits); lumped turn length and lumped inductance in the Cartesian metric; switching events; energy books of the network | available | 0.10.0 | `tests/unit/test_em2d_circuit.py`, `examples/ni_pancake_discharge_report.py` |
| 2D: H-matrix compression | planned (in the research code, not yet ported) | | |
| 2D log-kernel integrals (`kernels.log2d`), ring-kernel integrals (`kernels.ring`: mutual inductance of rings accurate to 1e-13 at any separation, Galerkin, field, flux function, and since 0.12.0 the double layer of the iron's boundary with its field right at any distance from the axis), error-driven step control (`linalg.stepctl`), flexible GMRES (`linalg.gmres`) | available | 0.7.0, 0.8.0, 0.9.0 | `tests/unit/test_kernels_log2d.py`, `test_kernels_ring.py`, `test_stepctl.py`, `test_gmres.py` |
