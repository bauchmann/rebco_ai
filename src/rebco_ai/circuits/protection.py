"""Protection circuits as networks: energy extraction, CLIQ, ESC coils. The text is in the package's ``__init__``."""

import numpy as np

from .network import C, Diode, Network, R, Switch, V, Winding


def energy_extraction(R_dump, t_switch, I0, V_source=0.0, R_circuit=0.0, crowbar=True):
    """The magnet (winding "magnet") on its power converter, which is switched off at ``t_switch`` (s): the current then
    goes through the dump resistor ``R_dump`` (ohm). Before, the converter holds the voltage ``V_source`` (a number or
    callable(t)) across the magnet and the circuit's resistance ``R_circuit``. crowbar: a free-wheel diode across the
    converter, which carries the current once the converter is off."""
    el = [Winding("magnet", "a", "b", I0), R("circuit", "b", "c", max(float(R_circuit), 1e-9)), V("converter", "d", "0", V_source),
          Switch("converter_switch", "a", "d", t_open=t_switch, closed=True), Switch("dump_switch", "c", "0", t_open=t_switch, closed=True),
          R("dump", "c", "0", R_dump)]  # fmt: skip
    if crowbar:
        el.append(Diode("crowbar", "0", "a"))
    return Network(el)


def cliq(C_cliq, U0, t_cliq, I0, R_cliq=0.0, R_crowbar=1e-4):
    """A magnet in two parts (windings "A" from the terminal to the tap, "B" from the tap to ground), short-circuited
    through its crowbar (``R_crowbar``, ohm), and a CLIQ unit across part A: the capacitor ``C_cliq`` (F) charged to
    ``U0`` (V), closed at ``t_cliq`` (s) through ``R_cliq`` (ohm). The currents become I0 + I_C in one part and
    I0 - I_C in the other (E. Ravaioli, thesis, Twente 2015, chapter 3)."""
    return Network([Winding("A", "a", "tap", I0), Winding("B", "tap", "0", I0), R("crowbar", "0", "a", R_crowbar),
                    C("cliq", "a", "c1", C_cliq, U0), R("cliq_leads", "c1", "c2", max(float(R_cliq), 1e-9)), Switch("cliq_switch", "c2", "tap", t_close=t_cliq)])  # fmt: skip


def esc(C_esc, U0, t_fire, I0, n_coils=1, R_esc=1e-3, R_diode=0.5e-3, V_diode=0.7, R_crowbar=0.5e-3, V_crowbar=0.7):
    """An ESC discharge (energy shift with coupling): the magnet (winding "magnet") free-wheels through its crowbar (a
    diode with the threshold ``V_crowbar`` and ``R_crowbar``, ohm), and each of ``n_coils`` normal-conducting coils
    coupled to it (windings "esc1", "esc2", ...) is a circuit of its own: a capacitor ``C_esc`` (F) charged to ``U0``
    (V) is closed onto the coil at ``t_fire`` (s) through ``R_esc``; when the capacitor's voltage reverses, a free-wheel
    diode (``V_diode``, ``R_diode``) takes the coil's current over. The circuits touch only through the field model's
    mutual inductances: the rising current in the coils takes flux, and with it current, out of the magnet, and the
    coils' field change quenches the conductor. Numbers or one value per coil for C_esc, U0 and t_fire."""
    el = [Winding("magnet", "a", "0", I0), Diode("crowbar", "0", "x", V_crowbar), R("crowbar_r", "x", "a", R_crowbar)]
    per = lambda v: np.broadcast_to(np.asarray(v, float), (n_coils,))
    for k, (c, u, t) in enumerate(zip(per(C_esc), per(U0), per(t_fire), strict=True), start=1):
        e, m, s, d = f"e{k}", f"c{k}", f"s{k}", f"d{k}"
        el += [Winding(f"esc{k}", e, "0"), C(f"cap{k}", e, m, float(c), float(u)), R(f"leads{k}", m, s, R_esc), Switch(f"switch{k}", s, "0", t_close=float(t)),
               Diode(f"freewheel{k}", m, d, V_diode), R(f"freewheel_r{k}", d, e, R_diode)]  # fmt: skip
    return Network(el)


# ---------------------------------------------------------------- rows for the sheet models
