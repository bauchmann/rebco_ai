"""PSI stack benchmark, case E1 (five insulated tapes, 500 A total), with its run report.

    python examples/psi_stack_report.py            # writes runs/psi_stack_E1.html, about 7 s
"""

import numpy as np

from rebco_ai.benchmarks import psi_stack
from rebco_ai.post.report import RunReport

with RunReport("psi_stack_E1", purpose="PSI 5-tape stack benchmark, insulated tapes, 500 A total: AC loss of the second cycle",
               path="runs/psi_stack_E1.html") as rep:  # fmt: skip
    res = psi_stack.run(circuit="INS", ne=100, report=rep)
    np.savetxt("runs/psi_stack_E1_trace.csv", np.column_stack([res["model"].trace[k] for k in ("t", "Q", "Qtr", "W")]),
               header="t_s, Q_J_per_m, Qtr_J_per_m, W_J_per_m", delimiter=",")  # fmt: skip
    rep.add_data_file("runs/psi_stack_E1_trace.csv", embed=True)
    rep.note("Reference values: GetDP T-A 1.311 mJ/m with a converged gap mesh; the research code 1.2845 mJ/m at this mesh.")
print(f"loss of the second cycle: {res['Q'] * 1e3:.4f} mJ/m, report: {rep.path}")
