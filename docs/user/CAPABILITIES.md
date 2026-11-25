# Capabilities

What the code can compute, per version. A feature is listed only once it has a passing reference test;
planned features are marked as such.

| Feature | Status | Since | Reference test |
|---|---|---|---|
| 2D T-V-ψ, Cartesian | planned | | 5-turn coils, 14 T block coil |
| 2D T-V-ψ, axisymmetric | planned | | |
| 2D/3D BEM-FEM iron and permanent magnets | planned | | |
| Mortar coupling between layers | planned | | |
| 2D/3D thermal, multi-node insulation contacts | planned | | |
| 3D T-V-ψ | planned | | FiQuS benchmark |
| T-ψ bulk eddy currents | planned | | |
| Cable generator (stack, Roebel, T², DTM, SCSC, oblong SCSC) | planned | | |
| Critical current: constant, Kim, Fleiter (with low-field repair), tables | available | 0.1.0 | `tests/unit/test_materials_ic.py` |
| Critical current and n from RRI dataset 13708690 (SuperOx), Senatore decomposition, 15-85 K, 0-8 T, with an approach to Tc (88.2 K) | available | 0.1.0 | same |
| Sheet laws: power law (constant or fitted n), power law with parallel copper, ohmic | available | 0.1.0 | same |
| Copper rho(T, RRR, B), k, cv; Hastelloy, G-10, 316 stainless, Kapton; multilayer layups | available | 0.1.0 | `tests/unit/test_materials_thermal.py` |
| Critical current and n from RRI dataset 23536374 (Faraday Factory Japan), 20-85 K, 0-8 T | available | 0.2.0 | `tests/unit/test_materials_fitting.py` |
| Fitting a new Ic(B, θ, T) dataset (loader for RRI workbooks, Senatore fitter, n fit) | available | 0.2.0 | `tests/reference/test_ic_fit_regeneration.py` |
| Critical current of the SST (Shanghai Superconductor) tape from Babouche et al. 2026: lift factor on Ic(77 K, s.f.), 4.2-55 K, 0-24 T, all angles; no n. Refuses above 55 K (no data) | available | 0.3.1 | `tests/unit/test_materials_sst.py` |
| SuperPower | planned (needs a licensed or published source) | | |
| Homogenised cable models | planned | | |
| GPU (CUDA) kernels | planned | | |
