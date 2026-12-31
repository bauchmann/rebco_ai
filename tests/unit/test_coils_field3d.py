"""The field on the conductor of windings in three dimensions, its peak and the margins (``coils.field3d``)."""

import warnings

import numpy as np
import pytest

from rebco_ai.coils import CableEnvelope, CylinderCurve, Pancake, Straight, Winding, WindingField, u_turn
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.strand import Strand
from rebco_ai.conductors.strand_cables import Rutherford
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.kernels.segments import segment_AB, segment_B
from rebco_ai.materials import SelfFieldMismatchWarning, lts


class Kim:
    """A made-up tape: Kc falls with the field, more with its normal part, and linearly with the temperature."""

    def __init__(self, kind=None):
        if kind is not None:
            self.kind = kind

    def __call__(self, Bt, Bn, T=None):
        T = 20.0 if T is None else T
        return 4.0e4 * (1.0 - np.asarray(T) / 90.0) / (1.0 + np.hypot(0.3 * np.asarray(Bt), np.asarray(Bn)) / 0.5)

    def info(self):
        return dict(type="Kim")


def _pair(conductor, current, length=200.0, gap=0.01, n_along=40, **part):
    """A go and a return conductor, straight along z and ``gap`` apart in y, the width along x."""
    go = Straight((0.0, 0.0, -0.5 * length), (0.0, 0.0, 0.5 * length), across=(1.0, 0.0, 0.0))
    back = Straight((0.0, gap, 0.5 * length), (0.0, gap, -0.5 * length), across=(1.0, 0.0, 0.0))
    return WindingField([dict(path=go, conductor=conductor, current=current, **part), dict(path=back, conductor=conductor, current=current, **part)], n_along=n_along)


def _lines_2d(xy, I, at, skip=None):
    """(Bx, By) at the points ``at`` of infinite lines along +z at xy with currents I; line skip[k] left out at point k."""
    d = at[:, None, :] - xy[None, :, :]
    r2 = np.sum(d * d, axis=2)
    w = 2e-7 * I[None, :] / np.where(r2 > 0.0, r2, 1.0)
    if skip is not None:
        w[np.arange(len(at)), skip] = 0.0
    return -np.sum(w * d[:, :, 1], axis=1), np.sum(w * d[:, :, 0], axis=1)


def test_the_kernel_that_leaves_out_a_points_own_piece():
    """``segment_B`` is the closed form of ``segment_AB`` (the same numbers off the pieces, 1e-13 of the largest
    asked), and with a piece named for a point it is the field of the others: at the middle of a piece of a
    ring of 60, equal to the field of the 59 others to round-off (1e-12 of it), where the closed form of all 60
    has 0 / 0 for the piece itself."""
    th = np.linspace(0.0, 2.0 * np.pi, 61)
    P = 0.05 * np.column_stack([np.cos(th), np.sin(th), 0.0 * th])
    S0, S1, cur = np.ascontiguousarray(P[:-1]), np.ascontiguousarray(P[1:]), np.full(60, 1000.0)
    X = np.array([[0.0, 0.0, 0.0], [0.01, 0.02, 0.03], [0.2, -0.1, 0.0]])
    none = np.full(len(X), -1, np.int64)
    B = segment_B(S0, S1, cur, X, none)
    np.testing.assert_allclose(B, segment_AB(S0, S1, cur, X, True)[1], atol=1e-13 * np.abs(B).max())
    assert B[0, 2] == pytest.approx(2e-7 * np.pi * 1000.0 / 0.05, rel=2e-3)  # the ring's centre; the polygon is 1.4e-3 low
    mid = np.ascontiguousarray(0.5 * (S0[[7]] + S1[[7]]))
    own = segment_B(S0, S1, cur, mid, np.array([7], np.int64))
    rest = np.delete(np.arange(60), 7)
    others = segment_AB(np.ascontiguousarray(S0[rest]), np.ascontiguousarray(S1[rest]), cur[rest], mid, True)[1]
    np.testing.assert_allclose(own, others, atol=1e-12 * np.abs(others).max())
    assert own[0, 2] > 0.0 and np.all(np.isfinite(own))


def test_a_straight_pair_of_cables_is_the_cross_section_of_lines():
    """A go and a return Rutherford cable of 36 strands, 200 m long and 10 mm apart, 11850 A: in the middle of the
    length the field is that of the 2D lines.

    - Off the conductor (``field``): the 72 lines' 2D field to 1e-7 of it (the ends are 1e4 gaps away).
    - On the conductor, per line, the others at its centre (``self_field="none"``): the 2D sum without the line
      itself, 1e-7 of the largest; the component along the line is zero (1e-12 T).
    - ``"own"`` adds mu0 I / (2 pi a) of one strand's current at the strand's radius to the size, a number adds it
      at that radius.
    - The margins are those of the law at that field: load_line = B / quench_field(B, J, T), dT = tcs(B, J) - T,
      fraction = J / Jc(B, T), with J the cable's current over its superconductor. The part's T replaces the
      strand's. The peak is the largest size and names its place.
    - Lines: 18 x 2 by default, in layers of the thickness; a keystoned cable's lines are further apart at the
      thick edge (+b)."""
    law = lts.NbTi.published("lhc_outer", 3.0e9)
    strand = Strand(law, 0.825e-3, 1.95, T=1.9)
    cable = Rutherford(strand, 36, envelope=CableEnvelope(15.1e-3, 1.362e-3, 1.598e-3))
    wf = _pair(cable, 11850.0)
    assert [p["shape"] for p in wf.parts] == [(40, 36), (40, 36)] and wf.info()["segments"] == 2880
    lay = wf.parts[0]["layout"]
    assert lay["layers"] == 2 and lay["y"][17] == pytest.approx(0.5 * lay["y_edge"][0, -1] + 0.5 * lay["y_edge"][0, -2], rel=1e-12) and abs(lay["y"][17]) > abs(lay["y"][0])
    xy = np.concatenate([np.column_stack([lay["x"], lay["y"]]), np.column_stack([lay["x"], 0.01 - lay["y"]])])  # the return's t x b is -y
    I = np.concatenate([np.full(36, 11850.0 / 36), np.full(36, -11850.0 / 36)])
    X = np.array([[0.02, 0.003, 0.0], [-0.004, 0.005, 0.0]])
    bx, by = _lines_2d(xy, I, X[:, :2])
    B = wf.field(X)
    np.testing.assert_allclose(B[:, :2], np.column_stack([bx, by]), rtol=1e-7, atol=1e-12)
    assert np.abs(B[:, 2]).max() < 1e-12
    with pytest.warns(SelfFieldMismatchWarning):  # the published set does not say how its data were treated
        m = wf.margins("none")
    mid = m["piece"] == 20
    go = mid & (m["part"] == 0)
    np.testing.assert_allclose(m["r"][go][:, :2], xy[:36], atol=1e-15)
    bx, by = _lines_2d(xy, I, xy, skip=np.arange(72))
    ref = np.hypot(bx, by)
    np.testing.assert_allclose(m["Babs"][mid], ref, rtol=1e-7)
    np.testing.assert_allclose(m["Bw"][go], bx[:36], atol=1e-7 * ref.max())
    np.testing.assert_allclose(m["Bn"][go], by[:36], atol=1e-7 * ref.max())
    assert np.abs(m["Ba"]).max() < 1e-12 and np.all(m["layer"][go] == np.repeat([0, 1], 18))
    J = 11850.0 / cable.area_sc
    np.testing.assert_allclose(m["load_line"][mid], ref / law.quench_field(ref, J, 1.9), rtol=1e-6)
    np.testing.assert_allclose(m["dT"][mid], law.tcs(ref, J) - 1.9, atol=1e-6)
    np.testing.assert_allclose(m["fraction"][mid], J / law(ref, 1.9), rtol=1e-6)
    np.testing.assert_allclose(m["margin"], 1.0 - m["load_line"], atol=1e-15)
    pk = m["peak"]
    i = int(np.argmax(m["Babs"]))
    assert pk["B"] == m["Babs"][i] and np.all(pk["r"] == m["r"][i]) and pk["load_line"] == np.nanmax(m["load_line"]) and pk["dT"] == np.nanmin(m["dT"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SelfFieldMismatchWarning)
        own, at = wf.on_conductor("own"), wf.on_conductor(1e-3)
        warm = _pair(cable, 11850.0, T=4.2).margins("none")
        one = wf.margins("none", parts=1)
    np.testing.assert_allclose(own["Babs"] - m["Babs"], 2e-7 * 11850.0 / 36 / 0.4125e-3, rtol=1e-12)
    np.testing.assert_allclose(at["Babs"] - m["Babs"], 2e-7 * 11850.0 / 36 / 1e-3, rtol=1e-12)
    np.testing.assert_allclose(warm["dT"][mid], law.tcs(ref, J) - 4.2, atol=1e-6)
    assert np.all(warm["load_line"][mid] > m["load_line"][mid])
    assert list(one["slices"]) == [1] and len(one["Babs"]) == 1440
    np.testing.assert_allclose(one["Babs"], m["Babs"][m["part"] == 1], rtol=1e-12)


def test_a_tape_with_and_without_its_own_strip_field():
    """Two straight 4 mm tapes, 200 m long and 10 mm apart, 100 A each way, eight lines across the width; a made-up
    Kc that falls with the field and the temperature.

    - ``"own"``: the field along the tape's normal at a line is that of all other lines, the tape's own seven
      included (the 2D sum, 1e-7 of the largest): 12.6 mT at the edge lines.
    - ``"none"``: the same without the tape's own seven, so what is left is the other tape's field (2D sum of its
      eight lines, 1e-7): 0.33 mT at the edge.
    - Per point the load line's fraction s solves s Kc(B / s) = K (1e-9), K = 100 A / 4 mm; ``fraction`` is K / Kc.
    - Per tape it solves s integral Kc(B / s) dw = I (1e-9), and ``Ic_tape`` is the integral at s = 1; the tape's
      fraction lies between the smallest and the largest of its points.
    - dT: without a temperature nan; with T = 20 K, Kc(B, T + dT) = K (1e-6).
    - A law with a constant Kc: load line = fraction = K / Kc at every point.
    - A fit that says it is raw warns with ``"own"`` and not with ``"none"``; a corrected one the other way round.
    - ``WindingField.of(winding, current)`` is the same lines as the parts given one by one.
    - A stack of two tapes 0.2 mm apart shares the current: 16 lines, each 100 A / 16, in layers 0 and 1."""
    kim = Kim()
    tape = Tape(PowerLaw(kim), width=4e-3)
    wf = _pair(tape, 100.0)
    x = wf.parts[0]["layout"]["x"]
    xy = np.concatenate([np.column_stack([x, 0.0 * x]), np.column_stack([x, 0.01 + 0.0 * x])])
    I = np.concatenate([np.full(8, 12.5), np.full(8, -12.5)])
    own, none = wf.margins("own"), wf.margins("none")
    go = (own["piece"] == 20) & (own["part"] == 0)
    bx, by = _lines_2d(xy, I, xy[:8], skip=np.arange(8))
    np.testing.assert_allclose(own["Bn"][go], by, atol=1e-7 * np.abs(by).max())
    np.testing.assert_allclose(own["Bw"][go], bx, atol=1e-7 * np.abs(by).max())
    assert np.abs(own["Bn"][go]).max() == pytest.approx(12.64e-3, abs=0.02e-3)
    bx, by = _lines_2d(xy[8:], I[8:], xy[:8])
    np.testing.assert_allclose(none["Bn"][go], by, atol=1e-7 * np.abs(bx).max())
    np.testing.assert_allclose(none["Bw"][go], bx, atol=1e-7 * np.abs(bx).max())
    assert np.abs(none["Bn"][go]).max() == pytest.approx(0.33e-3, abs=0.01e-3)
    K = 100.0 / 4e-3
    for m in (own, none):
        s, Bt = m["load_line"], np.hypot(m["Bw"], m["Ba"])
        np.testing.assert_allclose(s * kim(Bt / s, m["Bn"] / s), K, rtol=1e-9)
        np.testing.assert_allclose(m["fraction"], K / kim(Bt, m["Bn"]), rtol=1e-12)
        st = m["load_line_tape"][go]
        assert np.all(st == st[0]) and np.sum(st[0] * kim(Bt[go] / st[0], m["Bn"][go] / st[0]) * 0.5e-3) == pytest.approx(100.0, rel=1e-9)
        assert m["Ic_tape"][go][0] == pytest.approx(np.sum(kim(Bt[go], m["Bn"][go]) * 0.5e-3), rel=1e-12)
        assert s[go].min() <= st[0] <= s[go].max() and np.all(np.isnan(m["dT"]))
    assert own["load_line_tape"][go][0] > none["load_line_tape"][go][0]
    cold = _pair(tape, 100.0, T=20.0).margins("own")
    assert np.all(cold["dT"] > 10.0)
    np.testing.assert_allclose(kim(np.hypot(cold["Bw"], cold["Ba"]), cold["Bn"], 20.0 + cold["dT"]), K, rtol=1e-6)
    np.testing.assert_allclose(cold["load_line"], own["load_line"], rtol=1e-12)
    const = PowerLaw(lambda Bt, Bn, T=None: 5.0e4)
    flat = _pair(Tape(const, width=4e-3), 100.0).margins("own")
    np.testing.assert_allclose(flat["load_line"], 0.5, rtol=1e-9)
    np.testing.assert_allclose(flat["fraction"], 0.5, rtol=1e-12)
    np.testing.assert_allclose(flat["load_line_tape"], 0.5, rtol=1e-9)
    for kind, wrong, right in (("raw", "own", "none"), ("self_field_corrected", "none", "own")):
        w = _pair(Tape(PowerLaw(Kim(kind)), width=4e-3), 100.0, n_along=4)
        with pytest.warns(SelfFieldMismatchWarning):
            w.margins(wrong)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            w.margins(right)
    go = Straight((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), across=(1.0, 0.0, 0.0))
    back = Straight((0.0, 0.01, 1.0), (0.0, 0.01, -1.0), across=(1.0, 0.0, 0.0))
    wound = WindingField.of(Winding([go, back], tape, n_along=4, n_across=2), 100.0, n_along=10)
    same = WindingField([(go, tape, 100.0), (back, tape, 100.0)], n_along=10)
    assert [p["name"] for p in wound.parts] == ["path 0", "path 1"] and np.array_equal(wound.S0, same.S0) and np.array_equal(wound.I, same.I)
    two = _pair(Stack(tape, 2, 0.2e-3), 100.0, n_along=4)
    assert two.parts[0]["shape"] == (4, 16) and np.all(two.I[:64] == 6.25) and np.all(two.I[64:] == 6.25)
    f = two.on_conductor("own")
    assert np.all(f["layer"][:16] == np.repeat([0, 1], 8)) and np.ptp(f["r"][:16, 1]) == pytest.approx(0.2e-3, rel=1e-12)


def test_the_peak_field_and_the_margins_of_a_cable_in_a_coil_end_and_the_surface_to_look_at():
    """One Rutherford cable of 36 strands on edge through a Bezier coil end (40 degrees on a 30 mm mandrel, 30 mm
    high), alone, 11850 A, a line per strand, 200 pieces.

    - The peak of the others' field at a strand's centre is 0.623 T (0.60 to 0.65 asked), in the head (z above
      25 mm of the end's 30), on the strand nearest the mandrel's axis side of the bend; the load line's fraction
      there is 0.223 (0.21 to 0.24), the temperature margin 5.77 K (5.6 to 5.9), and the three are at one point.
    - It grows with the number of pieces, by 1 % a doubling (0.617, 0.623, 0.629 T with 100, 200, 400; between 0.3
      and 2 % asked for 100 to 400): the line's own curved neighbours, whose field at the line grows as the
      logarithm of the piece length. KNOWN_ISSUES says what to take.
    - ``surface``: a ribbon per layer, (pieces + 1) x (cells + 1) nodes and two triangles a cell, each with its
      line's value; the nodes are the cable's edges (15.1 mm apart across). ``figure`` is the same as a plotly
      mesh with a value per triangle.
    - Refused: a path without a line (a ``Pancake``), a tape without a width, a cable without an envelope, a
      self-field rule that is none, a part that is not there, an entry that is not per point."""
    law = lts.NbTi.published("lhc_outer", 3.0e9)
    strand = Strand(law, 0.825e-3, 1.95, T=1.9)
    cable = Rutherford(strand, 36, envelope=CableEnvelope(15.1e-3, 1.362e-3, 1.598e-3))
    R = 0.03
    end = CylinderCurve(R, u_turn(R * np.radians(40.0), 0.03), lay="edge")
    peaks = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SelfFieldMismatchWarning)
        for n in (100, 200, 400):
            wf = WindingField([(end, cable, 11850.0)], n_along=n)
            peaks[n] = wf.margins("none")
        wf = WindingField([(end, cable, 11850.0)], n_along=200)
    m, pk = peaks[200], peaks[200]["peak"]
    assert 0.60 < pk["B"] < 0.65 and pk["r"][2] > 0.025 and 0.21 < pk["load_line"] < 0.24 and 5.6 < pk["dT"] < 5.9
    assert np.all(pk["r"] == pk["r_load_line"]) and np.all(pk["r"] == pk["r_dT"]) and pk["part"] == 0
    assert 1.003 < peaks[400]["peak"]["B"] / peaks[100]["peak"]["B"] < 1.04
    X, tri, v = wf.surface(m, "load_line")
    assert X.shape == (2 * 201 * 19, 3) and tri.shape == (2 * 2 * 200 * 18, 3) and v.shape == (len(tri),) and tri.max() == len(X) - 1
    np.testing.assert_allclose(np.sort(v), np.sort(np.tile(m["load_line"], 2)), rtol=1e-15)
    np.testing.assert_allclose(np.linalg.norm(X[18] - X[0]), 15.1e-3, rtol=1e-3)  # across the cable at the start, the thickness' taper aside
    fig = wf.figure(m, "Babs")
    assert len(fig.data) == 1 and fig.data[0].intensitymode == "cell" and len(fig.data[0].intensity) == len(tri)
    tape = Tape(PowerLaw(Kim()))
    for bad in (dict(parts=[(Pancake(0.02, 1e-4, 3), cable, 1.0)]), dict(parts=[(end, tape, 1.0)]), dict(parts=[(end, Rutherford(strand, 36), 1.0)]), dict(parts=[])):
        with pytest.raises((ValueError, NotImplementedError), match="WindingField"):
            WindingField(**bad)
    for call in (lambda: wf.on_conductor("cell"), lambda: wf.on_conductor(-1.0), lambda: wf.margins("none", parts=3), lambda: wf.surface(m, "peak")):
        with pytest.raises(ValueError):
            call()
