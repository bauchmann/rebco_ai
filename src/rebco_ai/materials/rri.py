"""Loader for the Robinson Research Institute HTS wire database datasets shipped in ``data/rri/``.

The datasets (CC BY 4.0, see ``data/README.md``) are transport measurements of Ic and n on bridges patterned
into commercial tapes, over temperature, field and field angle. ``load()`` returns the rows with a measurable
critical current as a float array with the columns of ``COLUMNS``.

Reading the workbooks needs ``openpyxl`` (``pip install rebco_ai[fit]``); evaluating the shipped fits does not.
"""

import numpy as np

from . import DATA_DIR
from .provenance import Source

# column order of the research code's ``robinson_all.npy``, which this loader reproduces exactly
COLUMNS = ("set_T_K", "set_B_T", "set_angle_deg", "Ic_per_width_A_cm", "n", "T_K", "B_T", "hall_angle_deg")
_XLSX = ("Set temperature (K)", "Set field (T)", "Set angle (°)", "Ic/w (A/cm)", "n", "Temperature (K)", "Field (T)",
         "Hall angle (°)")  # fmt: skip

DATASETS = {
    "13708690": Source(
        "S. Wimbush, N. Strickland, A. Pantoja (2021), 'Critical current characterisation of SuperOx YBCO 2G HTS "
        "superconducting wire', Robinson Research Institute, figshare dataset. CC BY 4.0",
        "15-85 K, 0-8 T, all angles; self field up to 95 K. Sample SOX021, 1 mm x 5 mm bridge",
        url="https://doi.org/10.6084/m9.figshare.13708690.v1",
    ),
    "23536374": Source(
        "A. Pantoja, S. Wimbush, N. Strickland (2023), 'Critical current characterisation of Faraday Factory Japan "
        "YBCO 2G HTS superconducting wire', Robinson Research Institute, figshare dataset. CC BY 4.0",
        "20-85 K, 0-8 T, all angles. Sample FDY003, 0.5 mm x 5 mm bridge",
        url="https://doi.org/10.6084/m9.figshare.23536374.v4",
    ),
}


# The measured samples, from each dataset's Description.txt: the bridge the self-field correction models
# (``materials.bridge.Bridge(width)``). Criterion 0.5 uV over 5 mm = 1e-4 V/m (``sheet.EC``). Thickness not given.
BRIDGES = {
    "13708690": dict(width=1e-3, length=5e-3, sample="SOX021, 4 mm tape laser-patterned to a 1 mm x 5 mm bridge",
                     criterion_V_per_m=1e-4),
    "23536374": dict(width=0.5e-3, length=5e-3, sample="FDY003, 4 mm tape laser-patterned to a 0.5 mm x 5 mm bridge",
                     criterion_V_per_m=1e-4),
}  # fmt: skip


def load(dataset="13708690", path=None):
    """Rows of the dataset with a measured Ic, as an (N, 8) array in the order of ``COLUMNS``.

    The angle is that of the sample normal to the applied field: 0 = field perpendicular to the tape, 90 =
    field in the tape plane. Rows the workbook marks '--' (no critical current measurable: the sample is
    above its irreversibility line there) are dropped.
    """
    try:
        import openpyxl
    except ImportError as e:  # pragma: no cover
        raise ImportError("reading the RRI workbooks needs openpyxl: pip install 'rebco_ai[fit]'") from e
    path = path or DATA_DIR / "rri" / dataset / "All data.xlsx"
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = wb["All data"].iter_rows(values_only=True)
    header = list(next(rows))
    idx = [header.index(c) for c in _XLSX]
    num = lambda v: float(v) if isinstance(v, (int, float)) else np.nan
    A = np.array([[num(r[i]) for i in idx] for r in rows], float)
    wb.close()
    return A[np.all(np.isfinite(A), axis=1)]
