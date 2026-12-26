"""SCSC cable (spiral copper-plated striated coated-conductor cable), one layer of three tapes on a GFRP core:
geometry, conductor data and the measured magnetisation losses and coupling time constants, and the model
of the cable without bridges and of the three samples with superconducting bridges between the filaments.

Source of everything measured here: N. Amemiya (Kyoto University), "Development of round cables with small
magnetization using striated REBCO coated conductors", 2nd High Temperature Superconductor Accelerator Technology
Workshop (HiTAT-2), CERN, 23-24 October 2025, slides 18 to 23. A public presentation, not a paper (decision D19).
What is a number on a slide and what is a reading of a plot is said with each item:

  * conductor and cable (slide 19, text): SuperPower SCS2030AP, 2 mm wide, 10 filaments, 10 um of copper per
    side; GFRP core of 3 mm; one layer of three tapes; cabling pitch 9.48 mm; samples 120 mm long;
    bridges 1 mm wide every 11, 21 or 31 mm in three of the four samples. 77 K (liquid nitrogen).
  * critical current per tape (slide 22, legends of the plots): 67.2 A without bridges; 66.1, 67.1, 61.3 A with
    bridges every 31, 21, 11 mm. n values of the tapes before cabling between 4 and 23 (slide 18).
  * filament and groove widths (slide 21, legends): 185 um and 16.2 um for the bridged samples. The legend of
    the sample without bridges is covered by a callout on that slide; the research code used 184 um and
    17.23 um for it, which is what 10 filaments in 2 mm allow, and that is kept here unverified.
  * coupling time constants and geometry factors (slide 20, a table): 14 us and 3.4e-5 m^2 without bridges,
    19 us and 3.5e-5 m^2 with bridges at all three intervals; from magnetisation losses at 0.15 mT against
    frequency, fitted to a Debye function.
  * magnetisation loss per cycle and metre of cable against frequency at 5, 10, 20, 50, 100 mT (slide 22, a
    PLOT on logarithmic axes): ``LOSS`` below is a reading of the points of the sample without bridges, made
    for the research code and checked against the slide by eye. Reading uncertainty about 10 %. The four lower
    frequencies are the laboratory's (13.38, 26.62, 65.44, 112.5 Hz in N. Amemiya et al., IEEE Trans. Appl.
    Supercond. 33 (2023) 4701507); the fifth is read as 200 Hz.

Not from the source, assumptions of the model: the radius of the tapes' surface (1.5 mm: the slides give
beta = 1.41, the tape length per pitch length, which with the pitch of 9.48 mm is a diameter of 3.0 mm); the
sheet resistance of the grooves, which stands for the copper bridging two filaments and its interface
resistances and is calibrated on the measured time constant, on a converged mesh (0.105.0); the n value (15).
"""


SOURCE = ("N. Amemiya, 'Development of round cables with small magnetization using striated REBCO coated conductors', "
          "HiTAT-2 workshop, CERN, 23-24 October 2025 (presentation), slides 18-23")  # fmt: skip

TAPE_WIDTH = 2e-3
N_FILAMENTS = 10
N_TAPES = 3
PITCH = 9.48e-3
CORE_DIAMETER = 3e-3
RADIUS = 1.5e-3  # of the tapes' surface: from beta = 1.41 and the pitch
TEMPERATURE = 77.0
EC = 1e-4  # V/m, the criterion of the critical currents
N_VALUE = 15.0
# per sample: bridge interval (None: no bridges) -> critical current per tape (A), filament and groove width (m)
SAMPLES = {
    None: dict(Ic=67.2, wf=184e-6, wg=17.23e-6),
    31e-3: dict(Ic=66.1, wf=185e-6, wg=16.2e-6),
    21e-3: dict(Ic=67.1, wf=185e-6, wg=16.2e-6),
    11e-3: dict(Ic=61.3, wf=185e-6, wg=16.2e-6),
}
# coupling time constant (s) and geometry factor (m^2), slide 20
TAU = {None: 14e-6, 31e-3: 19e-6, 21e-3: 19e-6, 11e-3: 19e-6}
GEOMETRY_FACTOR = {None: 3.4e-5, 31e-3: 3.5e-5, 21e-3: 3.5e-5, 11e-3: 3.5e-5}
# sample without bridges: field amplitude (T) -> [(frequency Hz, loss J/m per cycle)], read from the plot of slide 22
LOSS = {
    100e-3: [(26.62, 3.33e-3), (65.44, 4.1e-3), (112.5, 4.9e-3), (200.0, 6.4e-3)],
    50e-3: [(13.38, 1.08e-3), (26.62, 1.14e-3), (65.44, 1.29e-3), (112.5, 1.49e-3), (200.0, 1.87e-3)],
    20e-3: [(13.38, 2.1e-4), (26.62, 2.23e-4), (65.44, 2.6e-4), (112.5, 3.0e-4), (200.0, 3.9e-4)],
    10e-3: [(13.38, 4.5e-5), (26.62, 4.8e-5), (65.44, 6.0e-5), (112.5, 7.5e-5), (200.0, 1.0e-4)],
    5e-3: [(13.38, 8.1e-6), (26.62, 9.4e-6), (65.44, 1.2e-5), (112.5, 1.6e-5), (200.0, 2.4e-5)],
}
READING_UNCERTAINTY = 0.10
# sheet resistance of the grooves (ohm) that gives the measured 14 us on a CONVERGED mesh: a calibration. The
# small-signal time constant goes as its inverse (to four digits) and falls with the elements per filament: with
# this value 14.63, 14.34, 14.18 us at 4, 8, 16 per filament (48 along a tape per pitch, 13 frequencies), which
# extrapolates to 14.00 us. ``build``'s default mesh (4 per filament) therefore gives 14.6 us, 4.5 % above the
# measurement. Until 0.104.0 the value was 2.585e-3, calibrated on that default mesh (DECISIONS D47,
# ``docs/user/KNOWN_ISSUES.md`` 0.105.0 and 0.35.0).
GROOVE_SHEET_RESISTANCE = 2.475e-3


def measured_loss(B, f):
    """The reading for a field amplitude (T) and frequency (Hz) of ``LOSS``, J/m per cycle."""
    for fq, q in LOSS[B]:
        if abs(fq - f) < 0.01 * f:
            return q
    raise KeyError(f"no reading at {B} T, {f} Hz")


def kc(sample=None):
    """Critical sheet current density of a filament (A/m): the tape's critical current over its 10 filaments."""
    s = SAMPLES[sample]
    return s["Ic"] / (N_FILAMENTS * s["wf"])


BRIDGE_LENGTH = 1e-3  # along the tape ("1 mm wide", slide 19)
# pitches in the model's period, so that a whole number of bridge intervals fits each tape (the tape's length per
# pitch is 13.37 mm): 3 bridges 31.2 mm apart in 7 pitches, 2 at 20.1 mm in 3, 6 at 11.1 mm in 5
PITCHES = {None: 1, 31e-3: 7, 21e-3: 3, 11e-3: 5}


def bridges(sample, npitch=None):
    """Where the bridges of a sample sit: per tape a list of (start along the tape, length) in metres, and the
    interval that the period allows. The slides give the interval only. ASSUMED here, as in the research code:
    equal intervals on every tape, the tapes' patterns shifted against each other by 1.37 / 3 of an interval
    times the tape number (so that the bridges of neighbouring tapes do not line up)."""
    import numpy as np

    npitch = PITCHES[sample] if npitch is None else int(npitch)
    S = npitch * float(np.hypot(PITCH, 2 * np.pi * RADIUS))
    nb = max(1, round(S / sample))
    return [[((j * S / nb + k * S / (3 * nb) * 1.37) % S, BRIDGE_LENGTH) for j in range(nb)] for k in range(N_TAPES)], S / nb


def build(cf=4, ns=48, groove_resistance=GROOVE_SHEET_RESISTANCE, images=3, compress=None, n=N_VALUE, sample=None, npitch=None, **kw):
    """A sample of the cable as a ``Model3D``: filaments with a power law, grooves with an ohmic sheet
    resistance, periodic images. cf: elements across a filament; ns: along a tape per pitch.
    sample: None (no bridges: one pitch) or the bridge interval 31e-3, 21e-3, 11e-3: the period is then
    ``PITCHES[sample]`` pitches (or npitch) with the bridges of ``bridges(sample)``, superconducting stretches
    of the grooves; the sample's own critical current and widths. The grooves' sheet resistance is the one
    calibrated on the sample without bridges unless given.
    Returns the model and the mesh's info (losses per metre are per period / ``info["period"]``; with bridges
    also ``bridge_interval``)."""
    from ..conductors.sheet import Ohmic, PowerLaw
    from ..conductors.tape_cables import helical_tapes
    from ..em3d import Model3D
    from ..linalg.hmat_point import periodic_images
    from ..materials.critical_current import KcConst

    s = SAMPLES[sample]
    br, interval = (None, None) if sample is None else bridges(sample, npitch)
    mesh, info = helical_tapes(R=RADIUS, pitch=PITCH, ntape=N_TAPES, nfil=N_FILAMENTS, wf=s["wf"], wg=s["wg"], cf=cf, cg=1, ns=ns,
                               npitch=1 if sample is None else (PITCHES[sample] if npitch is None else int(npitch)), bridges=br)  # fmt: skip
    info["bridge_interval"] = interval
    laws = {0: PowerLaw(KcConst(kc(sample)), n=n, Ec=EC), 1: Ohmic(groove_resistance)}
    model = Model3D(mesh, laws, images=periodic_images(info["period"], images, axis=2),
                    compress=dict(tol=1e-7) if compress is None else compress, **kw)  # fmt: skip
    return model, info
