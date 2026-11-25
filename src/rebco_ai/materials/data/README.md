# Conductor data shipped with rebco_ai

`SHA256SUMS` lists every data file; `tests/unit/test_material_data.py` checks it, so an accidental edit
fails CI. The original files are unmodified copies of the published datasets (CC BY 4.0 requires that
changes be stated: there are none).

## `rri/13708690/` — SuperOx YBCO 2G tape

Wimbush, Stuart; Strickland, Nick; Pantoja, Andres (2021). *Critical current characterisation of SuperOx
YBCO 2G HTS superconducting wire.* Robinson Research Institute, Victoria University of Wellington.
figshare. Dataset. https://doi.org/10.6084/m9.figshare.13708690.v1 — licence **CC BY 4.0**.

Sample SOX021 (manufacturer #477-R), 4 mm tape patterned to a 1 mm × 5 mm bridge, measured January 2021.
Files: `All data.xlsx` and `Description.txt`, downloaded from figshare on 2026-11-24; MD5 matched the
values figshare publishes. The per-condition tables, plots and IV-curve archive are not included.

This is the general-purpose dataset of the old code (`striation/jc_fit.py`, RS1, cable studies).

## `rri/23536374/` — Faraday Factory Japan YBCO 2G tape

Pantoja, Andres; Wimbush, Stuart; Strickland, Nick (2023). *Critical current characterisation of
Faraday Factory Japan YBCO 2G HTS superconducting wire.* Robinson Research Institute, Victoria
University of Wellington. figshare. Dataset. https://doi.org/10.6084/m9.figshare.23536374.v4 — licence
**CC BY 4.0**.

Sample FDY003 (manufacturer #1043-N1), 0.5 mm × 5 mm bridge, measured September–October 2022, 20–85 K,
up to 8 T, n-values included. The HTS14 benchmark's Fleiter fit was made to this dataset at 20 K. Files
as above; MD5 matched figshare.

## `fits/` — our fits to dataset 13708690

Derived from the SuperOx dataset above (CC BY 4.0, attribution as above). Produced by the old code at
commit 6a8a4fa (github.com/bauchmann/rebco_ai, 2026-10-08):

| File | Produced by | Content |
|---|---|---|
| `pert2_fit.json` | `striation/fit_pert2.py`, λ = 0.3 | Senatore maximum-entropy decomposition of Ic/w(B, θ) per temperature (15–85 K): 25 coefficients per T, regularised in T so they can be interpolated; rms and median residual per T |
| `n_fit.json` | `striation/fit_n.py` | n(B, θ, T) tied to Ic: n = 1 + N(T)(Ic/I_ref)^β(T), Tc = 88.2 K |

The c-axis component of this fit is a Lorentzian, not Senatore's Gaussian (`fit_pert.C_KIND = "L"`, the old
code's default; the file does not record it and `SenatoreFit` assumes it). Width ranges are in the file (`GR`).

The weight of the Senatore 10 T anchor in `fit_pert2.py` is not recorded in the file; the script's default
is 0 (pure fit to the dataset). The fits will be regenerated and checked against these files when the
fitter is ported (`docs/dev/MIGRATION_MAP.md`).
