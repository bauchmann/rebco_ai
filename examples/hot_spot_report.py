"""Example of a run report: adiabatic hot-spot temperature of a REBCO tape after a quench.

    python examples/hot_spot_report.py            # writes runs/hot_spot_example.html

The tape carries a constant current that has left the superconductor and flows in the copper; no heat leaves.
Then  dh/dt = rho_Cu(T, B) J_Cu^2 * (copper fraction),  with h(T) the enthalpy of the whole layup. This is not a
solver of the package: it is the smallest real computation that uses its material laws, to show what a report
contains and how a driver fills it.
"""

import numpy as np

from rebco_ai.materials import copper, senatore, thermal
from rebco_ai.post.report import RunReport

# ---- inputs, as used
width, t_cu, t_hast = 4e-3, 20e-6, 50e-6  # m: tape width, total copper, Hastelloy
RRR, B, T0, current = 50.0, 12.0, 20.0, 400.0  # -, T, K, A
n_tapes, pitch = 5, 100e-6
t_end, n_steps, T_stop = 0.02, 2000, 400.0

with RunReport("hot_spot_example", purpose="Adiabatic hot-spot temperature of a 4 mm REBCO tape after a quench at 400 A, 12 T, from 20 K",
               path="runs/hot_spot_example.html") as rep:  # fmt: skip
    rep.add_inputs(dict(tape_width_m=width, copper_thickness_m=t_cu, hastelloy_thickness_m=t_hast, RRR=RRR, B_T=B, T_start_K=T0,
                        current_A=current, tapes_in_stack=n_tapes, stack_pitch_m=pitch, t_end_s=t_end, steps=n_steps, T_stop_K=T_stop))  # fmt: skip

    # geometry: the stack the tape sits in (one sheet element chain per tape)
    x = np.linspace(-width / 2, width / 2, 21)
    tapes = np.array([[[x[i], k * pitch], [x[i + 1], k * pitch]] for k in range(n_tapes) for i in range(20)])
    rep.add_geometry_2d({"REBCO tapes": tapes}, title="Tape stack", params=dict(width_m=width, pitch_m=pitch, tapes=n_tapes, elements_per_tape=20))

    # materials
    fit = senatore.superox(T0, extended=True)
    cu, hast = thermal.Copper(RRR), thermal.Hastelloy()
    layup = thermal.Layup([(t_cu, cu), (t_hast, hast)])
    rep.add_material(fit, role="REBCO critical current (not used in the heat balance: shown for the operating point)")
    rep.add_material(cu, role="Copper stabiliser", T=(T0, 400.0))
    rep.add_material(hast, role="Hastelloy substrate", T=(T0, 400.0))
    ic = float(fit.ic(np.array([B]), 90.0)[0]) * width * 100.0
    rep.add_scalar("Ic at 20 K, 12 T perpendicular", round(ic, 1), "A")

    # excitation
    t = np.linspace(0.0, t_end, n_steps + 1)
    rep.add_excitation(t, {"I (A)": np.full_like(t, current), "B (T)": np.full_like(t, B)}, title="Current and applied field")
    rep.add_solver_settings(dict(model="adiabatic, 0D", unknown="enthalpy of the layup per volume", integration="explicit midpoint (RK2)",
                                 dt_s=t_end / n_steps, heat_capacity="all layers", current_path="copper only"))  # fmt: skip

    # computation
    J = current / (width * t_cu)
    f_cu = t_cu / (t_cu + t_hast)
    q = lambda T: f_cu * copper.rho_cu(T, RRR, B) * J**2  # W per m^3 of tape
    h = np.empty_like(t)
    h[0] = layup.h(T0)
    dt = t[1] - t[0]
    last = n_steps
    for i in range(n_steps):
        hm = h[i] + 0.5 * dt * q(layup.T_of_h(h[i]))
        h[i + 1] = h[i] + dt * q(layup.T_of_h(hm))
        rep.count(steps=1, law_evaluations=2)
        if layup.T_of_h(h[i + 1]) >= T_stop:
            last = i + 1
            rep.note(f"Stopped at {T_stop:g} K after {t[last] * 1e3:.2f} ms: the material laws end there.")
            break
    t, h = t[: last + 1], h[: last + 1]
    T = layup.T_of_h(h)
    miits = current**2 * t / 1e6

    # results
    rep.add_result("Hot-spot temperature", t, {"T (K)": T}, xlabel="t (s)", ylabel="T (K)")
    rep.add_result("Temperature against the quench integral", miits, {"T (K)": T}, xlabel="∫ I² dt (MA² s)", ylabel="T (K)")
    t300 = float(np.interp(300.0, T, t)) if T[-1] >= 300 else float("nan")
    rep.add_scalar("time to 300 K", round(t300 * 1e3, 1), "ms")
    rep.add_scalar("temperature at the end", round(float(T[-1]), 1), "K")
    out = np.column_stack([t, T, h])
    np.savetxt("runs/hot_spot_example.csv", out, header="t_s, T_K, h_J_per_m3", delimiter=",")
    rep.add_data_file("runs/hot_spot_example.csv", embed=True)
    ok = layup.in_range(T, "cv") & cu.in_range(T)  # this balance uses cv of all layers and rho of copper
    if not np.all(ok):
        rep.note(f"{int((~ok).sum())} of {len(T)} steps lie outside the range of the laws used (cv {layup.T_range_cv[0]:g}-{layup.T_range_cv[1]:g} K, "
                 f"copper {cu.T_range[0]:g}-{cu.T_range[1]:g} K): held or continued values there.")  # fmt: skip
print("written:", rep.path)
