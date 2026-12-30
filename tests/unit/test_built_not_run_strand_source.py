"""``Magnet.dynamics(current, source=field)`` of a strand magnet WITHOUT a yoke (built in 0.122.52 and 0.122.53, run
there only with a yoke and line sources, and with one free strand): the field as an ``em2d.BoundaryField2D`` round the
strands and as a ``kernels.tables.FieldTable2D`` over them.

References: the same field given directly as its line currents (``coils.coil.LineSources``); the closed form of the
interfilament moment in a steady ramp; the flux of the lines through the magnet for the current they induce in it.

The magnet: two turns of a Rutherford cable of 2 x 6 strands at x = 30 and 32 mm, their returns the images (the
potential odd about x = 0), in the field of four line currents at 45 and 50 mm that are odd about x = 0 as well."""

import numpy as np
import pytest

from rebco_ai.circuits import Network, R, Winding
from rebco_ai.coils import CrossSection, Magnet, Turn
from rebco_ai.coils.coil import LineSources
from rebco_ai.coils.cross_section import CableEnvelope
from rebco_ai.conductors.rutherford import Conductor
from rebco_ai.em2d import BoundaryField2D, circle_curve
from rebco_ai.em2d.strands import MU0
from rebco_ai.kernels.tables import FieldTable2D
from rebco_ai.materials.lts import NbTi

CABLE = Conductor("cable", CableEnvelope(5.2e-3, 1.5e-3, 1.5e-3), 12, 0.825e-3, 1.95, 6e-6, 1.9, NbTi.published("lhc_outer", 3e9), 0.0, rrr=150.0,
                  twist_pitch=0.05, Rc=50e-6, Ra=10e-6)  # fmt: skip
PTS, CUR = np.array([[0.05, 0.004], [0.045, -0.02], [-0.05, 0.004], [-0.045, -0.02]]), np.array([2e5, -8e4, -2e5, 8e4])
RAMP = lambda t: min(t, 1.0)
UNIT = LineSources(PTS, CUR, np.zeros(4, int), lambda t: np.array([1.0]))  # the lines at the factor 1: what the curve and the table are made of
LINES = LineSources(PTS, CUR, np.zeros(4, int), lambda t: np.array([RAMP(t)]))
B_OF, A_OF = (lambda x, y: UNIT.B(0.0, x, y)), (lambda x, y: UNIT(0.0, x, y))
TIMES, TAU, R_SHORT = np.linspace(0.0, 1.5, 31), 0.02, 1e-3
NEAR = (0.0318, 0.0), 0.008  # a circle round the modelled strands alone: 8 mm, the strands within 3.5 mm of its centre


def magnet(**kw):
    turns = [Turn(CABLE.cable, 0.030 + 2e-3 * k, -2.6e-3, np.pi / 2, 1, 1.0) for k in range(2)]
    return Magnet(CrossSection.symmetric(turns, {1: 2000.0}, {1: (2, 6)}, {1: CABLE}, (-1, 0)), **kw)


def table(nu, nv, given, x0=0.026, **kw):
    u, v = np.linspace(x0, 0.038, nu), np.linspace(-0.006, 0.006, nv)
    U, V = np.meshgrid(u, v, indexing="ij")
    bx, by = B_OF(U.ravel(), V.ravel())
    data = dict(B=np.stack([bx.reshape(U.shape), by.reshape(U.shape)], axis=-1), A=A_OF(U.ravel(), V.ravel()).reshape(U.shape))
    return FieldTable2D(u, v, scale=RAMP, **{k: data[k] for k in given}, **kw)


def circle(n, given, at=NEAR, start=0):
    curve = np.roll(circle_curve(*at, n), -start, axis=0)
    return BoundaryField2D(curve, scale=RAMP, **(dict(B=B_OF) if given == "B" else dict(A=A_OF)))


FIELDS = {
    # the field: (how it is made, tolerances on B, m_if, m_pc, i over all records and on E_if, E_is, E_pc at the end): twice the measured
    "a circle of 64 segments, from B": (lambda: circle(64, "B"), (9e-4, 9e-4, 4e-4, 8e-4, 1.5e-3, 1.5e-3, 4e-4)),
    "a circle of 64 segments, from A": (lambda: circle(64, "A"), (9e-4, 9e-4, 4e-4, 8e-4, 1.5e-3, 1.5e-3, 4e-4)),
    "a table of 0.5 mm, A and B": (lambda: table(25, 25, "AB"), (1.2e-4, 1.2e-4, 6e-5, 3.5e-4, 2e-5, 8e-5, 1e-5)),
    "a table of 0.5 mm, B": (lambda: table(25, 25, "B"), (1.2e-4, 1.2e-4, 6e-5, 4e-4, 2e-5, 1.6e-4, 1e-5)),
    "a table of 0.5 mm, A": (lambda: table(25, 25, "A"), (7e-4, 7e-4, 6e-4, 4e-4, 5.5e-4, 8e-5, 1.5e-4)),
}


@pytest.fixture(scope="module")
def in_the_lines_field():
    sd = magnet().dynamics(lambda t: 0.5 * RAMP(t), source=LINES, tau=TAU, pc=True)
    return sd, sd.run(TIMES)


@pytest.mark.parametrize("name", list(FIELDS))
def test_a_strand_magnet_in_a_field_through_a_curve_or_from_a_table_is_the_magnet_in_the_lines_field(name, in_the_lines_field):
    """The magnet ramped to 1000 A in a second and held, with the interfilament time constant (20 ms), the filaments'
    magnetisation and the interstrand currents of its cables, in the lines' field ramped with it (1.9 to 2.3 T at the
    strands: the losses are 580, 2500 and 12 times those of the magnet alone, so they are the applied field's). The
    field at the strands, the moments and the interstrand currents (largest difference over the 31 records, over
    the largest value) and the three energies after 1.5 s, against the run with the lines as the source:

        the field                    B        m_if     m_pc     i        E_if      E_is      E_pc
        circle, 64 segments (B, A)   4.5e-4   4.5e-4   1.8e-4   4.0e-4   -7.5e-4   -7.4e-4   -2.1e-4
        table, 0.5 mm, A and B       5.7e-5   5.9e-5   2.9e-5   1.7e-4   -7.7e-6   -3.9e-5   -2.1e-6
        table, 0.5 mm, B             5.7e-5   5.9e-5   2.9e-5   2.1e-4   -7.7e-6   -8.1e-5   -2.1e-6
        table, 0.5 mm, A             3.3e-4   3.2e-4   2.9e-4   1.9e-4   +2.7e-4   -3.5e-5   +7.5e-5

    All of it is the error of the field object, none of the strand model: second order in the circle's segments (B
    1.8e-3, 4.5e-4, 1.1e-4, 2.8e-5 with 32 to 256, from B and from A alike to the digits given), and in the table's
    cells, whose values are interpolated linearly (B 3.6e-4, 5.7e-5, 1.9e-5, 1.3e-5 with cells of 1 to 0.125 mm; a
    table of A alone, whose B is a difference of its nodes, 1.6e-3, 3.3e-4, 9.2e-5, 2.3e-5). Asserted: twice the
    measured."""
    ref = in_the_lines_field[1]
    make, tol = FIELDS[name]
    out = magnet().dynamics(lambda t: 0.5 * RAMP(t), source=make(), tau=TAU, pc=True).run(TIMES)
    for key, tl in zip(("B", "m_if", "m_pc", "i"), tol, strict=False):
        size = max(np.abs(r[key]).max() for r in ref)
        assert size > 0.0 and max(np.abs(o[key] - r[key]).max() for o, r in zip(out, ref, strict=True)) < tl * size, key
    for key, tl in zip(("E_if", "E_is", "E_pc"), tol[4:], strict=True):
        assert out[-1][key] == pytest.approx(ref[-1][key], rel=tl), key


def test_the_applied_field_is_what_the_strands_answer(in_the_lines_field):
    """What makes the comparison above a test of the source. Without the source the same run loses 3.1e-3, 3.7e-5 and
    1.7e-2 J/m (interfilament, interstrand, filaments) where it loses 1.81, 0.091 and 0.204 J/m with it. And a closed
    form: the same strands without transport current, filaments' magnetisation and contacts, in the steady ramp, have
    the moment -(2 tau / mu0) area dB/dt of the APPLIED field alone, because the moments no longer change and their
    field on each other is then constant. With the lines as the source to 8e-15 after 50 time constants; through a
    circle of 64 segments 4.3e-4 and of 128 1.1e-4, the circle's own error (asserted 9e-4, 2.2e-4). Half a second
    after the ramp (ten steps of 2.5 time constants each) 1.7e-5 of it is left."""
    sd, ref = in_the_lines_field
    alone = magnet().dynamics(lambda t: 0.5 * RAMP(t), tau=TAU, pc=True).run(TIMES)[-1]
    assert ref[-1]["E_if"] > 500 * alone["E_if"] and ref[-1]["E_is"] > 2000 * alone["E_is"] and ref[-1]["E_pc"] > 10 * alone["E_pc"]
    xy = sd.ops.xy
    for src, tol in ((LINES, 1e-12), (circle(64, "B"), 9e-4), (circle(128, "B"), 2.2e-4)):
        free = magnet().dynamics(lambda t: 0.0, source=src, tau=TAU, Rc=0.0)
        out = free.run(TIMES)
        closed = -2.0 * TAU / MU0 * np.column_stack(B_OF(xy[:, 0], xy[:, 1])) * free.area[:, None]
        assert not free.cables and np.abs(out[20]["m_if"] - closed).max() < tol * np.abs(closed).max()
        assert np.abs(out[-1]["m_if"]).max() < 4e-5 * np.abs(closed).max()


def test_with_images_the_flux_needs_the_fields_potential_not_only_its_flux_density(in_the_lines_field):
    """KNOWN: "with images the applied field must have the images' symmetry itself; it is not checked". How much that
    is worth, measured. The potential of a field object made from B is fixed up to a constant (the curve's first corner
    has A = 0, the table's origin has). The strands' states do not see the constant (the first test), but the flux
    linked with a magnet whose returns are images does: the images are taken to see -A, which holds only if A = 0 on
    the symmetry line. Here the constant is -0.061 T m against a potential of 0.043 T m at the strands:

    - prescribed current: ``linkage`` and the terminal voltage ``U`` of the run through the circle round the strands,
      made from B, are off by exactly (sum of the weights) x the constant, -0.245 against +0.159 V s/m (asserted
      1e-6 of the linkage); made from A they are the lines' to 4.2e-6;
    - the magnet shorted on 1 milliohm (a network): the ramp induces -153.7 A, which is -(flux of the lines through
      the magnet per second) / R to 6.0e-6 (asserted 5e-5; the magnetisation's change adds the rest), and half a
      second after the ramp 1.1e-6 of it is left. From A: 4.3e-6 of it with the circle
      of 128 segments, 4.8e-6 with the table of 0.25 mm. From B with the constant left where it falls: 161 % off
      with that circle, 53 % with a table from x = 0 and its origin at its centre (asserted: more than 30 % off);
    - from B, done right: a curve round the whole cross-section that STARTS on the symmetry line (a circle of 40 mm
      about the axis, first corner at x = 0: 4.2e-5 with 256 segments, 1.8e-4 with 128; the same circle from
      x = R is 161 % off), or a table that reaches the line with ``origin=`` on it (cells of 0.5 mm: 4.7e-6;
      1 mm: 1.1e-4). Asserted at twice the measured."""
    sd, ref = in_the_lines_field
    run = lambda src: magnet().dynamics(lambda t: 0.5 * RAMP(t), source=src, tau=TAU, pc=True).run(TIMES)
    xy = sd.ops.xy
    near_B, near_A = circle(128, "B"), circle(128, "A")
    const = float((near_B(1.0, xy[:, 0], xy[:, 1]) - A_OF(xy[:, 0], xy[:, 1])).mean())
    b, a = run(near_B), run(near_A)
    link = sd.linkage(ref[20])
    assert abs(const) > np.abs(A_OF(xy[:, 0], xy[:, 1])).max() and sd.weights.sum() == pytest.approx(4.0)
    assert sd.linkage(b[20]) - link == pytest.approx(sd.weights.sum() * const, rel=1e-6, abs=1e-6 * abs(link))
    assert b[10]["U"] - ref[10]["U"] == pytest.approx(sd.weights.sum() * const, rel=1e-6, abs=1e-6 * abs(link))
    assert sd.linkage(a[20]) == pytest.approx(link, rel=1e-5) and a[10]["U"] == pytest.approx(ref[10]["U"], rel=1e-5)

    def shorted(src):
        mag = magnet(circuit=Network([Winding("coil", "a", "0"), R("short", "a", "0", R_SHORT)]))
        return np.array([float(np.ravel(r["I"])[0]) for r in mag.dynamics(source=src, tau=TAU, pc=True, length=1.0).run(TIMES)])

    I = shorted(LINES)
    off = lambda src: np.abs(shorted(src) - I).max() / np.abs(I).max()
    assert I[20] == pytest.approx(-(sd.weights @ A_OF(xy[:, 0], xy[:, 1])) / R_SHORT, rel=5e-5) and abs(I[-1]) < 1e-5 * abs(I[20])
    assert off(near_A) < 9e-6 and off(table(49, 49, "A")) < 1e-5 and off(table(49, 49, "AB")) < 1e-5
    whole = (0.0, 0.0), 0.04
    assert off(near_B) > 0.3 and off(circle(128, "B", whole)) > 0.3 and off(table(77, 25, "B", x0=0.0)) > 0.3
    assert off(circle(128, "B", whole, start=32)) < 4e-4 and off(circle(256, "B", whole, start=64)) < 9e-5
    assert off(table(77, 25, "B", x0=0.0, origin=(0.0, 0.0))) < 2e-5 and off(table(39, 13, "B", x0=0.0, origin=(0.0, 0.0))) < 2.2e-4
