"""Cables of flat strands (``em3d.cables``: ``stack_cable``, ``roebel_paths``, ``roebel_cable``, ``ribbon_strands``):
the meshes against the research code's (``data/make_em3d_ribbon_reference.py``), and what transposition is for:
strands joined at the ends of a stack carry circulating currents in a field parallel to their faces, those of a
Roebel cable do not."""

import json
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.em3d import Model3D
from rebco_ai.em3d.cables import (
    crossover_length,
    ribbon_strands,
    roebel_cable,
    roebel_paths,
    stack_cable,
    t2_cable,
    t2_paths,
)
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials.sheet import Ohmic

REF = json.loads((Path(__file__).parent / "data" / "em3d_ribbon_reference.json").read_text())


@pytest.mark.parametrize("name", ["roebel3", "roebel4"])
def test_roebel_mesh_is_the_research_codes(name):
    c = REF[name]
    z, X, Y, L, moves, loop = roebel_paths(N=c["N"], ns_per_move=4)
    mesh, info = ribbon_strands(z, X, Y, 1.9, 2)
    assert L == pytest.approx(c["L"], rel=1e-14) and [list(m) for m in moves] == c["moves"] and [list(s) for s in loop] == c["loop"]
    assert np.abs(mesh.p - np.array(c["p"])).max() < 1e-12 * L and np.array_equal(mesh.t, np.array(c["t"]))
    np.testing.assert_allclose(info["direction"], np.array(c["tdir"]), rtol=0, atol=1e-12)
    assert (mesh.n_sheets, len(mesh.strands), mesh.n_holes) == (c["N"], c["N"], 0) and info["period"] == pytest.approx(L)
    # every strand is back where it started after the transposition length, and has been in every slot
    assert np.allclose(X[:, 0], X[:, -1]) and np.allclose(Y[:, 0], Y[:, -1])
    for k in range(c["N"]):
        if c["N"] % 2:  # odd: one strand moves at a time, and the list has every move
            assert {m[2] for m in moves if m[0] == k} == set(range(len(loop)))
        else:  # even: all strands move at every event; the list has each strand's two crossings
            assert sorted(loop[m[2]][0] for m in moves if m[0] == k) == [0, 1]
    # strands that overlap across the width are never closer than a level apart (minus the rounding of the paths)
    for a in range(c["N"]):
        for b in range(a + 1, c["N"]):
            over = np.abs(X[a] - X[b]) < 1.9
            assert np.all(np.abs(Y[a] - Y[b])[over] > 0.1 * (1 - 1e-9))
    # the strands' own direction is not the cable's axis in a crossover
    assert info["direction"][:, 2].min() < 0.99 and np.allclose(np.linalg.norm(info["direction"], axis=1), 1.0)


def test_stack_mesh_and_crossover_length():
    c = REF["stack"]
    mesh, info = stack_cable(3, 2.0, 0.1, 6.0, nz=4, nu=2)
    assert np.abs(mesh.p - np.array(c["p"])).max() < 1e-13 and np.array_equal(mesh.t, np.array(c["t"]))
    assert mesh.area.sum() == pytest.approx(3 * 2.0 * 6.0) and np.allclose(info["direction"], [0.0, 0.0, 1.0])
    assert list(np.unique(mesh.region)) == [0, 1, 2] and np.array_equal(info["tape_of_tri"], mesh.region)
    # two arcs of radius r that shift the strand by D = w + g: length 2 sqrt(r D - D^2 / 4)
    assert crossover_length(1.9, 0.2, 5.0) == pytest.approx(2 * np.sqrt(5.0 * 2.1 - 2.1**2 / 4))
    with pytest.raises(ValueError, match="odd number"):
        stack_cable(2, 2.0, 0.1, 6.0, nz=5)


def test_transposition_removes_the_circulating_currents():
    """Ohmic strands joined at the cable's ends, no transport current, in a field PARALLEL to their faces (along
    x) ramped at a constant rate, once the transient is over.
    Stack of three: E_z = dB/dt (y - c) with one constant c for all (the common voltage), so the outer tapes
    carry -+ dB/dt d w / R_s and the middle one nothing: met to 1e-6.
    Roebel cable of three: every strand passes through every slot, the flux between any two of them over a
    transposition length is zero, and so are their net currents: 1e-18 A against the stack's 10 mA (zero to
    rounding, because the strands are translates of one another on this mesh; they still carry local currents
    where they cross, which is the loss that is left)."""
    w, d, Rs, Bdot = 2e-3, 1e-4, 1e-4, 5.0
    tau = 4e-7 * np.pi * w / Rs
    field = lambda t: np.array([Bdot * t, 0.0, 0.0])
    mesh, info = stack_cable(3, w, d, 6e-3, nz=4, nu=6, parallel="all")
    m = Model3D(mesh, {k: Ohmic(Rs) for k in range(3)}, images=periodic_images(info["period"], 4, axis=2))
    r = m.run(field, 80 * tau, dt_max=4 * tau, record=[80 * tau], scheme="euler")[-1]
    I_stack = m.strand_currents(r["x"])
    assert I_stack[1] == pytest.approx(0.0, abs=1e-9 * abs(I_stack[0])) and I_stack[0] == pytest.approx(-I_stack[2], rel=1e-9)
    assert abs(I_stack[0]) == pytest.approx(Bdot * d * w / Rs, rel=1e-6)
    mesh, info = roebel_cable(N=3, w=1.9e-3, g=0.2e-3, d=d, r=5e-3, Lv=1e-3, gap=0.5e-3, ns_per_move=4, nu=4, parallel="all")
    m = Model3D(mesh, {k: Ohmic(Rs) for k in range(3)}, images=periodic_images(info["period"], 2, axis=2))
    r = m.run(field, 80 * tau, dt_max=4 * tau, record=[80 * tau], scheme="euler")[-1]
    I_roebel = m.strand_currents(r["x"])
    assert np.abs(I_roebel).max() < 1e-9 * abs(I_stack[0])


@pytest.mark.parametrize("scheme", ["step", "jump"])
def test_t2_cable_is_the_research_codes(scheme):
    """The T^2 transposed-tape cable (``t2_paths``, ``t2_cable``; ported by the owner's decision D22): stations, edges
    and levels of the research code (``striation/t2_mesh.py``, which works in millimetres) and its mesh, node for
    node. Every tape returns to its level after the transposition length, moves one level at a time in the "step"
    scheme, and is cut to half its width in a notch."""
    c = REF["t2_" + scheme]
    z, XL, XR, Y, t2 = t2_paths(N=3, dz_fine=0.25e-3, dz_coarse=3.0e-3, scheme=scheme)
    for got, key in ((z, "z"), (XL, "XL"), (XR, "XR"), (Y, "Y")):
        np.testing.assert_allclose(got, 1e-3 * np.array(c[key]), rtol=0, atol=1e-12)
    assert t2["order"] == c["order"] and t2["period"] == pytest.approx(45.8e-3)
    mesh, info = t2_cable(N=3, nu=2, dz_fine=0.25e-3, dz_coarse=3.0e-3, scheme=scheme)
    assert np.abs(mesh.p - 1e-3 * np.array(c["p"])).max() < 1e-12 and np.array_equal(mesh.t, np.array(c["t"]))
    assert (mesh.n_sheets, len(mesh.strands)) == (3, 3) and info["period"] == pytest.approx(45.8e-3)
    assert np.allclose(Y[:, 0], Y[:, -1]) and (XR - XL).min() == pytest.approx(2e-3) and (XR - XL).max() == pytest.approx(4e-3)
    steps = np.abs(np.diff(t2["level"], axis=1)).max()
    assert steps == (1 if scheme == "step" else 2) and len(t2["stations"]) == (6 if scheme == "step" else 3)
    with pytest.raises(ValueError, match="at least 4 rf"):
        t2_paths(lm=0.5e-3, rf=0.2e-3)
