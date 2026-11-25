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

`rebco_ai.materials.fitting` regenerates both files from the shipped dataset: Ic within 7e-6 and the n
coefficients to six digits (2026-11-25; `tests/reference/test_ic_fit_regeneration.py`). That also settles how
they were made: penalty λ = 0.3, six starts with seed 1, c-axis Lorentzian, and no anchor to other data.

## `fits/ffj_23536374_*.json` — our fits to dataset 23536374

Derived from the Faraday Factory Japan dataset above (CC BY 4.0, attribution as above). Produced by
`rebco_ai.materials.fitting` on 2026-11-25 with the same settings; the files record them under `provenance`.
Ic: 15 temperatures, 20–85 K, rms residual in ln Ic 1.2–4.8 % up to 70 K and 8–10 % at 75–85 K.
n: Tc = 88.2 K assumed, rms 14 % in ln n. Use through `senatore.ffj(T)`.

## `babouche2026/ffj3155_fig1.json` — full-width Ic of tape FFJ/SuperOx #3155

R. Babouche, D. Zurmuehle, T. Okada, Y. Tsuchiya, S. Awaji, C. Senatore, *Practical scaling parameters for
critical current anisotropy in commercial REBCO coated conductors for high field applications*, Supercond.
Sci. Technol. 39 085021 (2026), https://doi.org/10.1088/1361-6668/ae940e — licence **CC BY 4.0**.

Not the authors' numbers: the paper gives this data as a figure only (fig. 1, right column). The values were
read off a 600 dpi render of the published PDF on 2026-11-25 by marker colour and position, and agree with the
three values the paper states in words to 1-2 %. Layout: `{T (K): {angle from the tape surface (deg): [[B (T),
Ic (A), marker height (px)], ...]}}`, 4 mm tape, 4.2 / 20 / 40 K, 0-19 T, angles 0, 7.5, 15, 80, 90 degrees.
Markers hidden behind others are missing. Used only through ratios (`fitting.RatioData`), never as a level.

## `fits/*_extended_ic.json`

The RRI fits above, extended by `fitting.constrain_with_ratios` with the table above: a node at 4.2 K, and
8-19 T at the nodes up to 40 K. The `constraint` entry records what was borrowed and all residuals.
`tests/unit/test_materials_fitting.py` regenerates them.

## `babouche2026/sst_yp506_fig1.json`, `sst_yp506_tables.json` — Shanghai Superconductor tape YP-506

Same paper (CC BY 4.0), same reading method, fig. 1 left column: full-width Ic (A) of the 4 mm SST tape at
4.2, 20 and 40 K, 2-19 T, at 0, 7.5, 15, 80 and 90 degrees from the tape surface; 214 points. Each angle is a
separate sample. Checks: 1467 A read against 1444 A stated in the text (4.2 K, 19 T, 0 deg), 214 against 210 A
(40 K, 19 T, 0 deg), 137 against 136 A (20 K, 19 T, 90 deg, table 1); and against the research code's
independent hand digitisation of the same figure (`sc2d/sst.py`, 2026-10-28): mean +0.3 %, rms 0.7 %, largest
difference 2.3 % over all 214 points. Missing, because the markers are hidden behind others: 7.5 degrees at
40 K (all but 2 T), 15 degrees at 40 K below 7 T, 80 degrees at 40 K and 7-8 T, 80 degrees at 4.2 K and 2 T.

`sst_yp506_tables.json`: the numbers the paper prints for this tape: table 1 (tape data), tables 2 and 3
(maximum-entropy-model parameters at two measured and two interpolated field/temperature points), and the
self-field values read off fig. 1.

**This is data, not a critical-current law.** There is no SST law in the package (DECISIONS D11): the paper's
angular measurements (microbridges, 5-55 K, its figs. 3, 5 and 8) are not included, nothing here is below 2 T
except the self-field points, and nothing is above 40 K. Use: `fitting.RatioData.babouche_sst_yp506()`.
