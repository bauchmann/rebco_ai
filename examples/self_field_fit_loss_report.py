"""What the self-field correction of the critical-current fit does to an AC loss (DECISIONS D26): two small 2D
cases, each run with the RAW and with the SELF-FIELD-CORRECTED fit of the FFJ database tape, with run reports.

  strip  one 4 mm tape at 77.5 K carrying a sinusoidal transport current, 100 A amplitude (about 0.45 Ic)
  stack  ten insulated 4 mm tapes, 0.2 mm apart, at 20 K in a perpendicular field of 0.2 T amplitude

Both stay at low field, where the correction matters (KC_SELF_FIELD.md). The loss is that of the second cycle.

    python examples/self_field_fit_loss_report.py      # writes runs/self_field_loss_*.html, a few minutes
"""

import numpy as np

from rebco_ai.conductors import sheet
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.materials import senatore
from rebco_ai.post.report import RunReport

W = 4e-3
F = 50.0  # Hz
PERIOD = 1.0 / F


def second_cycle(out):
    q = {round(r["t"] / PERIOD): r["Qtr"] for r in out}
    return q[2] - q[1]


def strip(kind, rep):
    fit = senatore.ffj(77.5, self_field=kind)
    law = sheet.PowerLawFitN(fit)
    rep.add_material(law, role=f"REBCO, {kind} fit", T=(77.5, 77.5))
    m = Model2D([Sheet((-W / 2, 0.0), (W / 2, 0.0), law, group=0, ne=120, grade=0.7)], [dict(circuit=0, weight=1.0)])
    I = lambda t: np.array([100.0 * np.sin(2 * np.pi * F * t)])
    rec = [PERIOD, 2 * PERIOD]
    out = m.run(I, t_end=2 * PERIOD, record=rec, dI_max=2.0, dt_max=PERIOD / 200, report=rep)
    return second_cycle(out)


def stack(kind, rep):
    fit = senatore.ffj(20.0, self_field=kind)
    law = sheet.PowerLawFitN(fit)
    rep.add_material(law, role=f"REBCO, {kind} fit", T=(20.0, 20.0))
    tapes = [Sheet((-W / 2, 2e-4 * k), (W / 2, 2e-4 * k), law, group=k, ne=60, grade=0.7) for k in range(10)]
    m = Model2D(tapes, [dict(circuit=k, weight=1.0) for k in range(10)])
    m.Bext = lambda t: (0.0, 0.2 * np.sin(2 * np.pi * F * t))
    rec = [PERIOD, 2 * PERIOD]
    out = m.run(lambda t: np.zeros(10), t_end=2 * PERIOD, record=rec, dt_max=PERIOD / 200, report=rep)
    return second_cycle(out)


if __name__ == "__main__":
    res = {}
    for case, fn, purpose in [("strip", strip, "single 4 mm FFJ tape, 77.5 K, 100 A transport at 50 Hz"),
                              ("stack", stack, "ten insulated 4 mm FFJ tapes, 20 K, 0.2 T perpendicular at 50 Hz")]:  # fmt: skip
        for kind in ("raw", "corrected"):
            with RunReport(f"self_field_loss_{case}_{kind}", purpose=f"{purpose}: second-cycle loss with the {kind} fit "
                           "(DECISIONS D26)", path=f"runs/self_field_loss_{case}_{kind}.html") as rep:  # fmt: skip
                res[case, kind] = fn(kind, rep)
                rep.add_scalar("loss of the second cycle", res[case, kind], "J/m")
                if kind == "corrected":
                    rep.note(f"Same case with the raw fit: {res[case, 'raw']:.6g} J/m; corrected/raw = "
                             f"{res[case, kind] / res[case, 'raw']:.4f}")  # fmt: skip
        print(f"{case}: raw {res[case, 'raw']:.6g} J/m, corrected {res[case, 'corrected']:.6g} J/m, "
              f"ratio {res[case, 'corrected'] / res[case, 'raw']:.4f}")  # fmt: skip
