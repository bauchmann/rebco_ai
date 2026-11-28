"""The shipped Ic fits can be regenerated from the shipped datasets with the shipped fitter.

Reference: the coefficient files in src/rebco_ai/materials/data/fits. The SuperOx file was produced by the
research code (commit 6a8a4fa, 2026-10-08); the FFJ file by this package on 2026-11-25. Needs no private data.

Tolerance: 1e-3 on Ic. The fit is a non-linear least squares from random starts; on the machine that produced
the reference it regenerates Ic to 7e-6, and a different BLAS or scipy may stop the optimiser elsewhere on a
flat valley floor. A change of 1e-3 in Ic is thirty times below the fit's own residual.
"""

import json

import numpy as np
import pytest

from rebco_ai.materials import DATA_DIR, fitting, rri, senatore

pytestmark = pytest.mark.reference


@pytest.mark.parametrize("dataset, fit_file", [("13708690", "pert2_fit.json"), ("23536374", "ffj_23536374_ic.json")])
def test_fit_regenerates(dataset, fit_file, tmp_path):
    ref_path = DATA_DIR / "fits" / fit_file
    ref = json.loads(ref_path.read_text())
    fit = fitting.fit_ic(rri.load(dataset), dataset=dataset, self_field="raw")
    assert fit["T"] == ref["T"]
    np.testing.assert_allclose(fit["rms"], ref["rms"], rtol=1e-2)
    new_path = tmp_path / "fit.json"
    fitting.save(fit, new_path)
    B, th = (a.ravel() for a in np.meshgrid([0.0, 0.1, 1.0, 3.0, 8.0], np.linspace(-90, 90, 37)))
    for T in ref["T"]:
        a = senatore.SenatoreFit(T=T, fit_file=new_path).ic(B, th)
        b = senatore.SenatoreFit(T=T, fit_file=ref_path).ic(B, th)
        m = b > 1.0  # A/cm; below that both are at the noise floor
        np.testing.assert_allclose(a[m], b[m], rtol=1e-3, err_msg=f"T = {T} K")
