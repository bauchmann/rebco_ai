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

This is the general-purpose dataset of the old code (`striation/jc_fit.py`, magnet and cable studies).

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
commit 6a8a4fa (github.com/bauchmann/rebco_ai_archived, private, 2026-10-08):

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

## `babouche2026/sst_yp506_mem_fig8.json` — the paper's angular model for SST YP-506

Fig. 8 of the same paper: the parameters of its maximum-entropy model (two Lorentzians at 0 degrees, one to
three Gaussians at 90 degrees from the tape surface) fitted by the authors to their microbridge angular scans,
at 5, 10, 20, 40 and 55 K and 1-24 T: 98 (T, B, component) points, two parameters each. The authors state the
model follows their data within +-5 %.

196 values. 168 were read by marker colour on a 600 dpi render (2026-11-25). 28 belong to markers hidden behind
others (mostly the width of the second Lorentzian, where all temperatures lie between 0.7 and 1) and are taken
from the research code's hand digitisation, flagged `hand` in the file. Checks:
- against the values the paper PRINTS in its table 2 (two field/temperature points, 16 values): within 2 % for
  12 of them, +2.6 % and +3.9 % for two, one printed to a single digit (0.005, read 0.0055), and one misprint:
- table 2's first Lorentzian amplitude at 10 T, 55 K is printed as 0.182; the figure gives 0.019. Two
  independent readings agree on that, so the table has a factor-10 misprint;
- against the hand digitisation where both exist (168 values): rms 2.4 % (amplitudes) and 2.2 % (widths),
  largest difference 11 %.

**Why the raw angular scans are not here.** They are plotted in the paper's figs. 3 and 5 as small star markers,
all fields in nearly the same colour, overlapping each other and (fig. 5) lying under the fit lines. A reading
by marker detection found between half and all of the expected points depending on a threshold, which is not
a reading. The model parameters are what the paper itself offers as its result.

**Caution, measured here:** this model (microbridge, normalised with 171 A) lies above the same paper's
full-width data by 11-30 % at 90 degrees and 14-43 % at 80 degrees (mostly 33-43 %) at 20 and 40 K, and scatters
between -27 % and +42 % at 0 degrees. Use `fitting.mem_table_sst_yp506()` and `fitting.mem_curve()`.

## `fits/*_sf_*.json`, `fits/rri_*_self_field.json` — self-field-corrected fits (DECISIONS D26, D27)

Derived from the two RRI datasets above (CC BY 4.0, attribution as above) by `rebco_ai.materials.fitting.correct_self_field`
on 2026-11-28 (`docs/dev/KC_SELF_FIELD.md`). Each measured bridge (SOX021 1 mm, FDY003 0.5 mm) is modelled as a thin
sheet in `em2d` with its own field. Each row's Ic is multiplied by law(applied field) / Ic of the same law in the
bridge, and the Senatore-type law is refitted, 30 times. The raw fits above are unchanged.

| File | Content |
|---|---|
| `rri_<dataset>_self_field.json` | per row of `rri.load(dataset)`: the factor on Ic/w and the bridge's n over the local n, plus the correction's record (`info`). `fitting.load_self_field_correction` |
| `superox_13708690_sf_ic.json`, `ffj_23536374_sf_ic.json` | corrected Senatore-type fits, `"kind": "self_field_corrected"`; `senatore.superox/ffj(T, self_field="corrected")` |
| `superox_13708690_sf_n.json`, `ffj_23536374_sf_n.json` | n fits to the corrected n-values against the corrected Ic |
| `*_pracht.json`, `*_pracht_sf.json` | the closed form of D. Pracht et al. (ASC 2026, 2MOr2B-07, slide 17), re-implemented with our own kernels and fitted by `fitting.fit_pracht` to the raw and the corrected data; `pracht.superox/ffj(T, self_field=...)` |

Round trip of the corrected Senatore fits in their bridge, against the MEASURED Ic (all fitted temperatures):
median 1.05 % and 95th percentile 9.1 % (SuperOx), 0.54 % and 9.8 % (FFJ). The raw fits at the applied field give
1.53 % / 10.6 % and 1.35 % / 11.6 %. The iteration stopped at its cap: the bridge Ic still changed by 6e-4 (FFJ)
and 1.9e-3 (SuperOx) per iteration at the 99.5th percentile. Those are changes in directions the data do not fix
(Kc at zero local field, the sharpness of the ab peak).
