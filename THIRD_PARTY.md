# Third-party code and data

Every file copied or adapted from another project is listed here, with its licence and origin.

## Code

| File in this repo | Origin | Licence |
|---|---|---|
| `src/rebco_ai/benchmarks/pancake3d.py`: `SUPERPOWER`, `jc_superpower` | the SuperPower Jc(T, B, theta) fit that FiQuS Pancake3D uses (material 'HTSSuperPower'): function CFUN_HTS_JcFit_SUPERPOWER_v1 of the STEAM material library (gitlab.cern.ch/steam/steam-material-library), parameters and functional form, transcribed for the research code on 2026-10-27 | no licence on the library. Published here by decision of the repository's owner (DECISIONS D17: "just publish the SuperPower fit parameters together with the FiQuS benchmark, but don't make it available otherwise"): with the benchmark that needs it, not as a conductor law |

## Data

| Path | Origin | Licence |
|---|---|---|
| `src/rebco_ai/materials/data/rri/13708690/` | Wimbush, Strickland, Pantoja (2021), Robinson Research Institute, doi:10.6084/m9.figshare.13708690.v1 | CC BY 4.0, unmodified |
| `src/rebco_ai/materials/data/rri/23536374/` | Pantoja, Wimbush, Strickland (2023), Robinson Research Institute, doi:10.6084/m9.figshare.23536374.v4 | CC BY 4.0, unmodified |
| `src/rebco_ai/materials/data/fits/` | our fits to datasets 13708690 and 23536374 | derived from CC BY 4.0 data; attribution in `data/README.md` |
| `src/rebco_ai/materials/data/babouche2026/ffj3155_fig1.json` | Babouche, Zurmuehle, Okada, Tsuchiya, Awaji, Senatore, Supercond. Sci. Technol. 39 085021 (2026), doi:10.1088/1361-6668/ae940e, fig. 1 (tape FFJ/SuperOx #3155) | CC BY 4.0; values READ OFF the published figure by us (a change that CC BY requires to be stated), 1-2 % |
| `src/rebco_ai/materials/data/babouche2026/sst_yp506_fig1.json`, `sst_yp506_tables.json`, `sst_yp506_mem_fig8.json` | same paper, figs. 1 and 8 (tape SST YP-506) and tables 1-3 | CC BY 4.0; figure values read off by us (1-3 %), table values typed from the paper |
| `src/rebco_ai/materials/data/fits/*_extended_ic.json` | our fits to the RRI datasets, extended with ratios of the table above | derived from CC BY 4.0 data |

Details: `src/rebco_ai/materials/data/README.md`.
