"""FiQuS Pancake3D benchmark: a no-insulation REBCO double pancake charged through its terminals, with heat.

The case is that of S. Atalay et al., "An open-source 3D FE quench simulation tool for no-insulation HTS pancake
coils", Supercond. Sci. Technol. 37 (2024) 065005, doi:10.1088/1361-6668/ad3f83 (arXiv:2311.09177), with the
input of its public repository gitlab.cern.ch/steam/analyses/FiQuS_Pancake3D (branch fiqus_2024.12.x,
``modelData_HTS.yaml``; transcribed for the research code on 2026-10-27):

  * two pancakes, 0.5 mm apart, inner radius 5 mm, 40 turns each of a tape 120 um x 4.042 mm; between the wraps
    a contact layer of 10 um at 1.12e-4 ohm m (1.12e-9 ohm m^2), thermally stainless steel;
  * tape by relative thickness: Cu 0.35 (RRR 100), Hastelloy 0.625, Ag 0.0125, HTS 0.0125, plus a copper shunt
    on the tape's edge of relative height 0.0104; n = 30, Ec = 1e-4 V/m, critical current 770 A at the reference
    point (4 K, field floored at 0.01 T, 90 degrees) of the SuperPower fit below;
  * terminals: copper tubes of 1 mm (RRR 100) joined to the facing turn through the same contact layer and held
    at 4 K at their far ends; the inner tube joins the two pancakes;
  * supply: 0 -> 130 A in 50 s, held to 60.03 s, down to zero at 80 s; everything starts at 4 K;
  * a local defect: no critical current from turn 10 to 10 + l of the first pancake.

The model here is the research code's (``striation/pancake3d_run.py``, ``pancake3d_heat.py``): one spiral
sheet per pancake with the pitch of tape plus contact layer; the turn-to-turn contact as the contact of the
sheet with itself; the terminals as electrodes that touch a whole turn through the contact layer ('in' on the
outer turn of the first pancake, 'mid' floating on both inner turns, 'out' grounded on the outer turn of the
second); the normal layers homogenised as FiQuS does and in parallel with the superconductor; heat conduction
on the sheets, 10 um of steel between the wraps, and the three terminals as copper tubes that only conduct heat.
Not modelled by default: FiQuS's transition notch (one azimuthal element at each end of a spiral at ten times
the resistivity: ``build(notch=NOTCH_TURNS)``), the terminal tubes' own resistance (``observables(tubes=True)``,
lumped), the eddy currents in the terminals.

**The SuperPower critical-current fit** (``SUPERPOWER``, ``jc_superpower``) is the one FiQuS uses for this case
(its material 'HTSSuperPower'): the function CFUN_HTS_JcFit_SUPERPOWER_v1 of the STEAM material library. It is
published here, with the benchmark that needs it and for nothing else (decision D17): it is not a conductor law
of ``rebco_ai.materials``, and nothing about its validity is claimed. It goes as B^(p-1) towards zero field and
is capped only by the floor of 0.01 T, so that the conductor's critical current in its real self field is well
below the 770 A the fit is anchored to.

**Reference values** (``FIQUS_RAMP``, ``FIQUS_DEFECT``) are not from the paper, which gives its results as
figures only. They are from FiQuS itself (master, 2026.10.1, in STEAM's CI container on lxplus), run for the
research code on 2026-10-28 with this input on FiQuS's mesh count (60 elements per turn, 8 across the tape)
but with hexahedra and a uniform axial distribution (with the paper's prisms and grading the first solve
returned NaN): job 655, the ramp to 60 s without a defect, and job 654, 0 to 100 s with a defect of 0.4 turn.
In job 654 the defect acts from t = 0 although the input says 60 s (FiQuS takes the start time into its
template and does not honour it), so the like-for-like case is ``build(defect=0.4)`` from the start.
``RESEARCH_60x8`` is the research code on the same mesh count (its lxplus job 659).
"""

import numpy as np

from ..coils.windings import cylinder, spiral_winding
from ..conductors.sheet import Stabilised
from ..em3d import Model3D, join_meshes
from ..materials import thermal as HM
from ..materials.provenance import Documented, Source
from ..quench.sheets3d import Conduction
from ..thermal import Block, Interface, face_face

SOURCE = ("S. Atalay et al., Supercond. Sci. Technol. 37 (2024) 065005, doi:10.1088/1361-6668/ad3f83; input of "
          "gitlab.cern.ch/steam/analyses/FiQuS_Pancake3D, branch fiqus_2024.12.x")  # fmt: skip

GEOMETRY = dict(r_in=5.0e-3, t_tape=120e-6, t_contact=10e-6, height=4.042e-3, turns=40, pancakes=2, gap=0.5e-3,
                t_terminal=1.0e-3, axial_margin=22e-3)  # fmt: skip
RHO_CONTACT = 1.12e-4  # ohm m, of the layer between the wraps and under the terminals
RHO_NOTCH = 1.12e-3  # ohm m: FiQuS's 'transitionNotch', the stretch of a terminal's contact where the spiral leaves the tube
NOTCH_TURNS = 1.0 / 60.0  # its length in turns: FiQuS takes 2 pi / (azimuthal elements per turn), 60 in its input (getTransitionNotchAngle in its DataFiQuSPancake3D.py)
FRACTIONS = dict(Cu=0.35, Hastelloy=0.625, Ag=0.0125, HTS=0.0125)
SHUNT_RELATIVE_HEIGHT = 0.0104
RHO_HASTELLOY = 1.25e-6  # ohm m, as the research code took it
I_MAX, IC_REF, N_VALUE, RRR, T_START = 130.0, 770.0, 30.0, 100.0, 4.0
SUPPLY = ((0.0, 0.0), (50.0, 130.0), (60.03, 130.0), (80.0, 0.0), (90.0, 0.0))
DEFECT_TURN = 10.0

# FiQuS runs (see the module's text): t (s), B_z at the centre (T), terminal voltage (V), magnetic energy (J),
# temperature at turn 10.2 of the first pancake (K), highest temperature (K)
FIQUS_RAMP = dict(t=(10.0, 25.0, 50.0, 60.0), Bz0=(-0.12771, -0.32296, -0.66771, -0.67356), V=(0.84844e-3, 1.8854e-3, 3.6310e-3, 3.4582e-3),
                  W=(0.019639, 0.12412, 0.50836, 0.51382), T_probe=(4.0368, 4.2239, 4.8189, 4.8185), Tmax=(4.0524, 4.3149, 5.1170, 5.1160))  # fmt: skip
FIQUS_DEFECT = dict(t=(10.0, 25.0, 50.0, 60.0, 65.0, 70.0, 75.0, 79.0, 100.0),
                    Bz0=(-0.12674, -0.32047, -0.66254, -0.66845, -0.51353, -0.35215, -0.19052, -0.060951, -0.021879),
                    V=(0.97808e-3, 2.2168e-3, 4.3073e-3, 4.1379e-3, 2.7149e-3, 1.6785e-3, 0.64405e-3, -0.18311e-3, 0.0),
                    W=(0.019327, 0.12218, 0.49999, 0.50532, 0.29645, 0.13968, 0.04345, 0.011082, 0.0082165),
                    T_probe=(4.0507, 4.3055, 5.0922, 5.0978, 4.6938, 4.3243, 4.0959, 4.0045, 4.0),
                    Tmax=(4.0625, 4.3730, 5.3044, 5.3107, 4.8555, 4.3926, 4.1158, 4.0052, 4.0))  # fmt: skip
# the research code with the defect from t = 0 on FiQuS's mesh count: B_z0 at 10 / 60 / 100 s, W and V at 60 s,
# T at turn 10.2 and the highest at 60 s; 211 steps, 43 334 s on 4 threads
RESEARCH_60x8 = dict(Bz0_10=-0.1280, Bz0_60=-0.6723, Bz0_100=-0.0226, W_60=0.5015, V_60=4.022e-3, T_probe_60=5.057, Tmax_60=5.255, steps=211, seconds=43334)

# ---------------------------------------------------------------------------------------- the critical current
SUPERPOWER = dict(g0=0.039445688, g1=0.276598888, g2=0.047699303, g3=0.055878401, Tc0=93.0, p_c=0.400002709, q_c=2.940671164, Bi0_c=140.0,
                  gamma_c=2.999950877, alpha_c=2.99996e12, nu=1.720055527, n0=1.169541488, n1=1.599990183, n2=1.131992777, p_ab=0.825413689,
                  q_ab=5.495925721, Bi0_ab=250.0, a=2.05e-5, gamma_ab=4.998961387, alpha_ab=7.10415e13, thetaOff=-2.179824999)  # fmt: skip
B_FLOOR = 0.01  # T, the floor of the field in the fit


def jc_superpower(T, B, theta_deg, P=SUPERPOWER):
    """Jc (A/m^2 of the superconducting layer) of the fit FiQuS uses for this benchmark: T (K), |B| (T, floored
    at 0.01 T), angle between the field and the tape's normal in degrees (90: field in the plane of the tape; an
    offset of -2.18 degrees is part of the fit). Zero from Tc0 = 93 K on and beyond the irreversibility fields.
    For this benchmark only: see the module's text."""
    T = np.asarray(T, float)
    B = np.maximum(B_FLOOR, np.abs(np.asarray(B, float)))
    tm = np.mod(np.abs(np.asarray(theta_deg, float) - P["thetaOff"]) * np.pi / 180.0, np.pi)
    tm = np.where(tm <= np.pi / 2, tm, np.pi - tm)
    tT = T / P["Tc0"]
    ok_T = (tT < 1) & (tT >= 0)
    tTc = np.clip(tT, 0.0, 1.0)
    tn0, tn1 = 1 - tTc ** P["n0"], 1 - tTc ** P["n1"]
    Bi_ab = P["Bi0_ab"] * (tn1 ** P["n2"] + P["a"] * tn0)
    Bi_c = P["Bi0_c"] * tn0
    with np.errstate(divide="ignore", invalid="ignore"):
        b_ab, b_c = B / Bi_ab, B / Bi_c
        ok_ab, ok_c = (b_ab < 1) & (b_ab >= 0), (b_c < 1) & (b_c >= 0)
        bab, bc = np.clip(b_ab, 0, 1), np.clip(b_c, 0, 1)
        Jab = np.where(ok_ab, P["alpha_ab"] / B * bab ** P["p_ab"] * (1 - bab) ** P["q_ab"] * (tn1 ** P["n2"] + P["a"] * tn0) ** P["gamma_ab"], 0.0)
        Jcc = np.where(ok_c, P["alpha_c"] / B * bc ** P["p_c"] * (1 - bc) ** P["q_c"] * tn0 ** P["gamma_c"], 0.0)
    g = P["g0"] + P["g1"] * np.exp(-P["g2"] * B * np.exp(P["g3"] * T))
    out = np.minimum(Jab, Jcc) + np.maximum(0.0, Jab - Jcc) / (1 + ((np.pi / 2 - tm) / g) ** P["nu"])
    return np.where(ok_T, out, 0.0)


class TapeKc(Documented):
    """Kc(B, theta, T) of the benchmark's tape: (770 A / tape height) times the SuperPower fit relative to its
    value at 4 K, 0.01 T, 90 degrees. ``mask`` (one value per triangle of the region the law is used on, or
    None) scales it: the defect is a stretch with the mask at ``floor``."""

    field_dependent = True
    source = Source("SuperPower Jc(T, B, theta) fit as used by FiQuS Pancake3D (STEAM material library, CFUN_HTS_JcFit_SUPERPOWER_v1); "
                    "published with this benchmark only", "the benchmark: 4 to 6 K, below 1 T")  # fmt: skip

    def __init__(self, floor=1e-6):
        self.kc0 = IC_REF / GEOMETRY["height"]
        self.ref = float(jc_superpower(T_START, 0.0, 90.0))
        self.floor, self.mask = float(floor), None

    def __call__(self, Bt, Bn, T=None):
        T = np.full(np.shape(Bt), T_START) if T is None else T
        th = np.degrees(np.arctan2(np.abs(Bt), np.abs(Bn) + 1e-12))
        k = self.kc0 * jc_superpower(T, np.hypot(Bt, Bn), th) / self.ref
        if self.mask is not None and np.shape(k) == np.shape(self.mask):
            k = k * self.mask
        return np.maximum(k, self.floor * self.kc0)


class Tape(Stabilised):
    """The benchmark's sheet law: power law n = 30 with ``TapeKc`` in parallel with the normal layers, copper
    (with the silver counted as copper, and the edge shunt spread over the height) and Hastelloy."""

    def __init__(self, t_cu, t_hastelloy):
        super().__init__(TapeKc(), N_VALUE, t_cu, RRR, T_START)
        self.t_hastelloy = float(t_hastelloy)

    def aux(self, Bt, Bn, T=None):
        return super().aux(Bt, Bn, T) + self.t_hastelloy / RHO_HASTELLOY


def thicknesses(turns):
    """Width that FiQuS homogenises the tape over (tape plus contact layer less a sliver), and the copper and
    Hastelloy in it: for the currents (Cu + Ag + shunt) and for the heat (the HTS layer counted as copper too)."""
    w = GEOMETRY["t_tape"] + GEOMETRY["t_contact"] * turns / (turns + 1)
    cu = (FRACTIONS["Cu"] + FRACTIONS["Ag"] + SHUNT_RELATIVE_HEIGHT) * w
    return dict(w=w, cu=cu, cu_heat=cu + FRACTIONS["HTS"] * w, hastelloy=FRACTIONS["Hastelloy"] * w)


def supply(t):
    """The supply current (A) at time t (s)."""
    return float(np.interp(t, [a for a, _ in SUPPLY], [b for _, b in SUPPLY]))


# ---------------------------------------------------------------------------------------- the models
def build(n_az=30, n_z=4, turns=40, defect=0.0, defect_turn=None, ohmic=None, notch=0.0, **kw):
    """The current model. n_az elements per turn, n_z across the tape (FiQuS: 60 and 8). defect: length in turns
    of the stretch without critical current, from ``defect_turn`` of the first pancake (turn 10, or the middle
    turn of a shorter coil; 0: none); it acts from
    the start (``info["tape"].kc_model.mask`` is the per-triangle factor, to switch it during a run).
    notch: the length in turns of FiQuS's transition notch at each terminal (``NOTCH_TURNS``; 0: none, the
    default and what the published comparisons used). Over that stretch the terminal's contact layer has
    ``RHO_NOTCH`` instead of ``RHO_CONTACT``; here the layer of each terminal is one resistance (the tube is an
    equipotential), so the notch enters as that resistance raised by 1 / (1 - notch (1 - RHO_CONTACT / RHO_NOTCH)).
    ohmic: a sheet resistance (ohm) for all triangles instead of the tape's law: the check of the geometry
    against uniform currents. Further arguments go to ``Model3D`` (``compress={}`` beyond a few thousand
    triangles).
    Returns the model and a dict: the turn coordinate ``s_tri`` and pancake ``pancake`` of every triangle, the
    probe triangles at turn 10.2, the centre point, the law."""
    G = GEOMETRY
    pitch = G["t_tape"] + G["t_contact"]
    defect_turn = min(DEFECT_TURN, float(turns // 2)) if defect_turn is None else float(defect_turn)
    parts, infos = [], []
    for k in range(G["pancakes"]):
        m, inf = spiral_winding(G["r_in"], pitch, turns, G["height"], n_az, n_z, z0=k * (G["height"] + G["gap"]), ccw=(k % 2 == 0))
        parts.append(m)
        infos.append(inf)
    mesh = join_meshes(parts, regions="part")
    s_tri = np.concatenate([inf["s_tri"] for inf in infos])
    pancake = mesh.region.copy()
    th = thicknesses(turns)
    laws, tape = {}, None
    if ohmic is None:
        for k in range(G["pancakes"]):
            laws[k] = Tape(th["cu"], th["hastelloy"])
        tape = laws[0]
        if defect > 0:
            s0 = s_tri[pancake == 0]
            tape.kc_model.mask = np.where((s0 >= defect_turn) & (s0 <= defect_turn + defect), tape.kc_model.floor, 1.0)
    else:
        from ..conductors.sheet import Ohmic

        laws = {k: Ohmic(float(ohmic)) for k in range(G["pancakes"])}
    rc = RHO_CONTACT * G["t_contact"]
    rt = rc / (1.0 - float(notch) * (1.0 - RHO_CONTACT / RHO_NOTCH))  # under the terminals, with the notch
    outer, inner = s_tri > turns - 1, s_tri < 1
    model = Model3D(mesh, laws,
                    contacts=[dict(regions=(k, k), rho=rc, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True) for k in range(G["pancakes"])],
                    electrodes=[dict(name="in", sheet_triangles=np.nonzero((pancake == 0) & outer)[0], rho=rt),
                                dict(name="mid", sheet_triangles=np.nonzero(inner)[0], rho=rt),
                                dict(name="out", sheet_triangles=np.nonzero((pancake == G["pancakes"] - 1) & outer)[0], rho=rt, ground=True)],
                    **kw)  # fmt: skip
    z_mid = 0.5 * (G["pancakes"] * G["height"] + (G["pancakes"] - 1) * G["gap"])
    probe = np.nonzero((pancake == 0) & (np.abs(s_tri - (defect_turn + 0.2)) < 0.5 / n_az + 1e-9))[0]
    return model, dict(s_tri=s_tri, pancake=pancake, probe=probe, centre=np.array([[0.0, 0.0, z_mid]]), tape=tape, pitch=pitch, turns=turns,
                       n_az=n_az, n_z=n_z, thicknesses=th, infos=infos)  # fmt: skip


def currents(t):
    """For ``Model3D.run(electrode_currents=)``: the supply into 'in', nothing into the floating 'mid'."""
    return np.array([supply(t), 0.0])


def heat(model, info, n_ext=8, T_terminal=T_START, **kw):
    """The heat model and its coupling (``quench.sheets3d.Conduction``): the windings as shells of the homogenised
    tape, 10 um of stainless steel between the wraps, and the three terminals as copper tubes of 1 mm joined to
    the facing turn through the terminal's contact layer and half their own thickness. 'in' and 'out' run 22 mm
    beyond their pancake and are held at ``T_terminal`` at that end only, as FiQuS does; 'mid' is not cooled.
    The terminals take half of the loss of their contact layers. Further arguments go to ``Conduction``."""
    G, turns, pitch, th = GEOMETRY, info["turns"], info["pitch"], info["thicknesses"]
    m = model.mesh
    cu, ss = HM.Copper(RRR, source=dict(k="NIST-RATIONAL")), HM.SS316()  # the copper the benchmark was confirmed with (the sheets' default until 0.122.31)
    tape = HM.Layup([(th["cu_heat"], cu), (th["hastelloy"], HM.Hastelloy())])
    h, gap, tt = G["height"], G["gap"], G["t_terminal"]
    r_out = G["r_in"] + pitch * (turns + 1)
    n_az, n_z = max(24, info["n_az"]), info["n_z"]
    ext = np.concatenate([[0.0], G["axial_margin"] * np.geomspace(0.02, 1.0, n_ext)])  # graded, fine at the coil
    zc = lambda z0: list(np.linspace(z0, z0 + h, n_z + 1))
    top = (G["pancakes"] - 1) * (h + gap)
    tubes = [dict(name="in", r=r_out + 0.5 * tt, z=sorted(set(list(-ext) + zc(0.0))), cool="min", pancakes=[0], outer=True),
             dict(name="out", r=r_out + 0.5 * tt, z=sorted(set(zc(top) + list(top + h + ext))), cool="max", pancakes=[G["pancakes"] - 1], outer=True),
             dict(name="mid", r=G["r_in"] - 0.5 * tt, z=sorted({z_ for k in range(G["pancakes"]) for z_ in zc(k * (h + gap))}), cool=None,
                  pancakes=list(range(G["pancakes"])), outer=False)]  # fmt: skip
    off = Conduction.n_model_nodes(model)
    extra, blocks, fixed = [], [], []
    for tb in tubes:
        p_, t_ = cylinder(tb["r"], tb["z"], n_az)
        tb["tris"], tb["nodes"] = t_ + off, off + np.arange(len(p_))
        blocks.append(Block(tb["tris"], cu, weight=tt, name=f"terminal {tb['name']}"))
        if tb["cool"] is not None:
            zz = p_[:, 2]
            fixed.append(off + np.nonzero(np.isclose(zz, zz.min() if tb["cool"] == "min" else zz.max()))[0])
        extra.append(p_)
        off += len(p_)

    def interfaces(p, node_of):
        out = []
        for tb in tubes:
            touch = []
            for k in tb["pancakes"]:
                sel = (info["pancake"] == k) & ((info["s_tri"] > turns - 1) if tb["outer"] else (info["s_tri"] < 1))
                pr = face_face(p, node_of[m.t[sel]], tb["tris"], gap=0.5 * tt + 1.5 * pitch)
                out.append(Interface(pr, layer=(G["t_contact"], ss), R_extra=lambda T: 0.5 * tt / np.maximum(cu.k(T), 1e-30), name=f"terminal {tb['name']} - pancake {k}"))
                touch.append(np.unique(pr["nb"]))
            tb["touch"] = np.unique(np.concatenate(touch))
        return out

    th_ = Conduction.on_model(model, {k: (tape, th["w"]) for k in range(G["pancakes"])}, T0=T_START,
                              contacts={k: dict(layer=(G["t_contact"], ss), name=f"pancake {k} turn to turn") for k in range(G["pancakes"])},
                              interfaces=interfaces, extra_nodes=np.vstack(extra), extra_blocks=blocks, fixed=np.concatenate(fixed), T_fixed=T_terminal, **kw)  # fmt: skip
    # the tubes' halves of the terminal layers' heat: on the nodes that touch the winding, by their lumped areas
    p = th_.heat.p
    for tb in tubes:
        A = 0.5 * np.linalg.norm(np.cross(p[tb["tris"][:, 1]] - p[tb["tris"][:, 0]], p[tb["tris"][:, 2]] - p[tb["tris"][:, 0]]), axis=1)
        a = np.bincount(tb["tris"].ravel(), weights=np.repeat(A / 3.0, 3), minlength=len(p))[tb["touch"]]
        th_.electrode_nodes[tb["name"]] = (tb["touch"], a / a.sum())
    th_.tubes = tubes
    return th_


def tube_resistance(T=T_START, B=0.0, turns=None):
    """The series resistance (ohm) of the three terminal tubes' own copper, which the model leaves out (its
    terminals are bodies at one potential): the two outer tubes carry the current along their axis over the
    axial margin and half the pancake's height, the inner one from the middle of one pancake to the middle of
    the other. Copper of RRR 100 at temperature T and field B. A lumped estimate: 0.14 micro-ohm at 4 K without
    field, against 26 of the terminals' contact layers."""
    G = GEOMETRY
    turns = G["turns"] if turns is None else turns
    rho = float(HM.Copper(RRR).rho(T, B))
    r_out = G["r_in"] + turns * (G["t_tape"] + G["t_contact"]) + G["t_contact"] + 0.5 * G["t_terminal"]
    r_inn = G["r_in"] - G["t_contact"] - 0.5 * G["t_terminal"]
    outer = rho * (G["axial_margin"] + 0.5 * G["height"]) / (2 * np.pi * r_out * G["t_terminal"])
    inner = rho * (G["height"] + G["gap"]) / (2 * np.pi * r_inn * G["t_terminal"])
    return dict(outer=outer, inner=inner, total=2 * outer + inner)


def observables(model, info, r, tubes=False):
    """What FiQuS reports, from a record of ``Model3D.run``: B_z at the centre (T), the terminal voltage (V),
    the magnetic energy (J), and with heat the temperature at turn 10.2 of the first pancake and the highest.
    tubes=True adds the supply current times ``tube_resistance()`` to the voltage (the tubes' own copper, at
    4 K and without field: a lower bound)."""
    out = dict(t=r["t"], Bz0=float(model.field_at(r["x"], info["centre"])[0, 2]), V=r["electrode_potential"]["in"], W=r["W"])
    if tubes:
        out["V"] += supply(r["t"]) * tube_resistance(turns=info["turns"])["total"]
    if "temperature" in r:
        out.update(T_probe=float(r["temperature"][info["probe"]].mean()), Tmax=float(r["temperature"].max()))
    return out


def loops_bz0(turns=40, current=I_MAX):
    """B_z at the centre (T) of concentric loops at the turns' mean radii, the four terminal turns at half the
    current (it enters and leaves over a whole turn): what the model must give when its sheets are ohmic and
    the current is steady and uniform over the height. Each turn as a strip of the tape's height."""
    G = GEOMETRY
    pitch = G["t_tape"] + G["t_contact"]
    z_mid = 0.5 * (G["pancakes"] * G["height"] + (G["pancakes"] - 1) * G["gap"])
    zq = (np.arange(64) + 0.5) / 64 * G["height"]
    B = 0.0
    for k in range(G["pancakes"]):
        for j in range(turns):
            r = G["r_in"] + pitch * (j + 1.0)  # mean radius of turn j
            w = 0.5 if j in (0, turns - 1) else 1.0
            d = k * (G["height"] + G["gap"]) + zq - z_mid
            B += w * current * np.mean(2e-7 * np.pi * r**2 / (r**2 + d**2) ** 1.5)
    return float(B)
