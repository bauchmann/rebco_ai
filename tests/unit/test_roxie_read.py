"""ROXIE input read into the toolkit's objects (``rebco_ai.io.roxie``, ``rebco_ai.coils.coil``) against ROXIE 26.1 itself, run on the same invented
magnet: two block groups (a dipole's and a sextupole's symmetry), a block imaged and turned, another turned, cool-down, a
shifted aperture, and the strands' self field off and on."""

import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("roxieapi")

from rebco_ai.io.roxie import RoxieNotSupported, read_cadata, read_coil
from rebco_ai.materials import SelfFieldMismatchWarning

DATA = Path(__file__).parent / "data" / "roxie"
REF = np.loadtxt(DATA / "invented_roxie.txt")
B1, BN = -1.507207, {2: -122.39044, 3: 552.41232, 4: -58.23688, 5: 86.09410, 6: -60.99404, 7: 15.46014}  # its .output


@pytest.fixture(scope="module")
def coil():
    return read_coil(DATA / "invented.data", DATA / "invented.cadata", jc_data="raw")


def nearest(m):
    """ROXIE's strands among ours (it counts them in another order); the position agrees to 0.04 um: the insulation's
    share in the contraction of a keystoned cable is taken to first order."""
    d = np.hypot(1e3 * m["x"][None] - REF[:, :1], 1e3 * m["y"][None] - REF[:, 1:2])
    j = d.argmin(axis=1)
    assert d.min(axis=1).max() < 1e-4 and len(set(j)) == len(j)
    return j


def test_margins_per_strand_are_roxies_without_and_with_self_field(coil):
    """|B| to 1e-5 T, the load line to 2e-4 %, the temperature margin to 1e-5 K: what 0.04 um leaves open."""
    for rule, col in (("none", 2), ("cell", 5)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SelfFieldMismatchWarning)
            m = coil.margins(self_field=rule)
        j = nearest(m)
        np.testing.assert_allclose(m["B"][j], REF[:, col], atol=1e-5)
        np.testing.assert_allclose(100 * m["margin"][j], REF[:, col + 1], atol=2e-4)
        np.testing.assert_allclose(m["dT"][j], REF[:, col + 2], atol=1e-5)


def test_harmonics_are_roxies(coil):
    C = coil.harmonics(17e-3).real
    assert C[0] == pytest.approx(B1, abs=2e-6)
    for n, b in BN.items():
        assert 1e4 * C[n - 1] / C[0] == pytest.approx(b, abs=2e-3)


def test_self_field_must_match_the_data(coil):
    def warned(kind, correction, rule):
        for c in coil.conductor.values():
            c.jc.treated(kind, correction)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            coil.margins(self_field=rule)
        return any(issubclass(x.category, SelfFieldMismatchWarning) for x in w)

    try:
        assert not warned("raw", None, "none") and warned("raw", None, "strand")
        assert warned("self_field_corrected", "strand", "none") and not warned("self_field_corrected", "strand", "strand")
        assert warned("self_field_corrected", "strand", "cell") and warned("not stated", None, "none")
    finally:
        for c in coil.conductor.values():
            c.jc.treated("raw")


def test_self_field_at_a_radius(coil):
    """mu0 I / (2 pi a) of one real strand, on top of the others' field."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SelfFieldMismatchWarning)
        m0, m1, m2 = (coil.margins(self_field=r) for r in ("none", "strand", 0.3e-3))
    s = m0["block"] == 1
    np.testing.assert_allclose((m1["B"] - m0["B"])[s], 2e-7 * 8000 / 24 / 0.45e-3, rtol=1e-12)
    np.testing.assert_allclose((m2["B"] - m0["B"])[s], 2e-7 * 8000 / 24 / 0.3e-3, rtol=1e-12)


def test_what_is_not_read_is_named_or_refused(tmp_path):
    text, cad = (DATA / "invented.data").read_text(), DATA / "invented.cadata"

    def read(old, new, where=text):
        assert old in where
        f = tmp_path / "x.data"
        f.write_text(where.replace(old, new, 1))
        return read_coil(f, cad)

    assert read("LIRON=F", "LIRON=T").not_read == ["iron yoke"]
    with pytest.raises(RoxieNotSupported, match="LSOLE"):
        read("LSOLE=F", "LSOLE=T")
    with pytest.raises(RoxieNotSupported, match="design variable"):
        read("DCONT", "PHI0 ")
    with pytest.raises(RoxieNotSupported, match="symmetry 31"):
        read("      1     2     1 1 2 3 /", "      1    31     1 1 2 3 /")
    other = tmp_path / "x.cadata"
    other.write_text(cad.read_text().replace("FITA       1 ", "FITA       9 "))
    with pytest.raises(RoxieNotSupported, match="type 9"):
        read_cadata(other)


def test_electrical_order_of_one_coil_groups(tmp_path):
    """ROXIE's winding rule on an invented dipole coil in two block groups typed "one coil": the groups follow the LAYER
    table's rows, the blocks their numbers, every conductor is followed by its return on the other side of the pole, and
    a negative number of conductors in a block turns its whole group round. The rule was read from ROXIE's source and
    reproduces the connection plot ROXIE itself wrote for an LHC main dipole (24 blocks, 320 conductors; private data)."""
    import warnings

    text = (DATA / "yoke.data").read_text()
    text = text.replace("    3     1     8 ", "    3     1    -8 ").replace("LAYER 1\n      1     2     1 1 2 3 /", "LAYER 2\n      1     2     2 3 /\n      2     2     2 1 2 /")
    assert "-8" in text and "LAYER 2" in text
    (tmp_path / "w.data").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(tmp_path / "w.data", DATA / "invented.cadata", jc_data="raw")
    assert len(coil.turns) == 44 and coil.primary == 22 and coil.winding["reversed"] == [3]
    order, sign = coil.electrical_order()
    assert sorted(order) == list(range(44))
    go, back = order[::2], order[1::2]
    assert list(go) == [*range(21, 13, -1), *range(14)]  # group 1 is block 3, from its last conductor; then blocks 1 and 2
    assert np.all(back - go == 22) and np.all(sign[::2] == 1.0) and np.all(sign[1::2] == -1.0)
    c = np.array([coil.turns[k].corners().mean(axis=0) for k in order])
    assert np.abs(c[1::2, 0] + c[::2, 0]).max() < 1e-12 and np.abs(c[1::2, 1] - c[::2, 1]).max() < 1e-12  # the return: mirrored in x
    # the geometry does not depend on the sign of the number of conductors
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    assert np.allclose(plain.turns[21].corners(), coil.turns[21].corners(), atol=1e-15)


def test_quench_tables_of_the_input(tmp_path):
    """ROXIE's quench tables as the arguments of the quench model: heaters with their covered conductors (ROXIE counts
    from 1), face, steel, sheets and pulse; the heater switched off by a power of 1 W/m^2 is left out; detection, dump,
    series inductance, magnetic length and the conductor where the quench starts; the tuning factors reported as given.
    The numbers are invented, the layout is that of an LHC dipole input."""
    import warnings

    text = (DATA / "yoke.data").read_text()
    tables = {
        "QUENCHG 0\n": "QUENCHG 3\n      1     QUENCH            0            5            1 \n      2     MAGLEN         3.20            0            0 \n      3     MAGMLE         3.00            0            0 \n     no       type           c1           c2           c3 \n",
        "QUENCHEN 0\n": "QUENCHEN 2\n      1    RLSERIE          0.5            0            0            0 \n      2      DUMPR         0.05        0.004            0            0 \n     no       type           c1           c2           c3           c4 \n",
        "QUENCHTM 0\n": "QUENCHTM 1\n      1     HETRQC         0.43            0     5 1 / \n     no       type           c3           c4    c1 c2 \n",
        "QUENCHP 0\n": "QUENCHP 6\n      1     DETECT          0.1         0.01            0            0            0     0 0 / \n"
        "      2    HEATDEF            1          0.3      2.5e-05            1            3     4 3 4 5 6 / \n      3    HEATDEF            2          0.3      2.5e-05            1            3     4 10 11 / \n"
        "      4    HEATPOW       700000       0.0385        0.005            0            0     5 1 / \n      5    HEATPOW            1       0.0385        0.005            0            0     5 2 / \n"
        "      6    HEATINS     0.000195            1       0.0005            1            0     5 1 2 / \n     no       type           c1           c2           c3           c4           c5    c6 c7 \n",
    }
    for a, b in tables.items():
        assert a in text
        text = text.replace(a, b)
    (tmp_path / "q.data").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(tmp_path / "q.data", DATA / "invented.cadata", jc_data="raw")
        plain = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    assert plain.quench_inputs() == {}
    q = coil.quench_inputs()
    assert len(q["heaters"]) == 1 and q["heater_delays"] == {0: 0.005}
    h = q["heaters"][0]
    assert h["turns"] == [2, 3, 4, 5] and h["face"] == "outer" and h["thickness"] == 2.5e-5 and h["insulation"] == 0.000195 and h["bath_insulation"] == 0.0005
    assert h["P0"] == 7e5 and h["tau"] == 0.0385
    assert q["detection"] == dict(threshold=0.1, validation=0.01) and q["dump"] == (0.05, 0.004) and q["series_inductance"] == 0.5
    assert q["length"] == 3.0 and q["start"] == 4 and q["tuning"][0]["type"] == "HETRQC" and q["tuning"][0]["value"] == 0.43


def test_a_conductor_from_a_roxie_file_carries_roxies_material_fits(tmp_path):
    """The package's default copper is not ROXIE's since 0.122.31 (DECISIONS D73), and a ROXIE input is to be
    computed with ROXIE's fits: ``read_cadata`` gives every conductor the sources that its quench material set
    selects in the QUENCH table (``cryo.ROXIE_OPTIONS``), ROXIE's NIST copper where the file has no table or the
    conductor names no set, and the strand models take them unless the caller names others."""
    from rebco_ai.conductors.strand import Strand
    from rebco_ai.materials import copper, cryo

    cad = DATA / "invented.cadata"
    c = read_cadata(cad)["CONA"]
    assert c.sources == cryo.COPPER_ROXIE  # no QUENCH table in the file
    s = Strand.of(c)
    assert s._fit("copper", "rho") is cryo.rho_cu_nist and s._fit("copper", "k") is cryo.k_cu_nist and s._fit("copper", "cv") is cryo.cv_cu_nist
    # the caller's choice wins, also an empty one (the package's defaults)
    assert Strand.of(c, sources={})._fit("copper", "rho") is copper.rho_cu
    assert Strand.of(c, sources={("copper", "rho"): "CUDI"})._fit("copper", "rho") is cryo.rho_cu_cudi
    # a conductor made by hand names nothing and gets the defaults
    from rebco_ai.conductors.rutherford import Conductor

    assert Conductor.__dataclass_fields__["sources"].default is None

    # with a QUENCH table: the set the conductor names; NIST throughout (3 3 3 3), and a mixed row
    text = cad.read_text()
    row = "  1 CONA          1 CABA        STRA      FILA      INSA      NONE               4.2 'INVENTED                      ' \n"
    head = " No Name       Type Cable       Strand    Filament  Insul     Trans            T_o  Comment                         \n"
    assert row in text and head in text
    for options, want in (("1  3  3  3", {("copper", "cv"): "NIST", ("copper", "k"): "NIST", ("copper", "rho"): "NIST", ("nbti", "cv"): "MATPRO"}),
                          ("2  1  2  3", {("copper", "cv"): "MATPRO", ("copper", "k"): "CUDI", ("copper", "rho"): "NIST", ("nbti", "cv"): "CUDI"}),
                          ("3  3  3  2", {("copper", "cv"): "NIST", ("copper", "k"): "NIST", ("copper", "rho"): "CUDI", ("nb3sn", "cv"): "MATPRO"})):  # fmt: skip
        new = text.replace(row, row.replace("NONE               4.2", "NONE      QMAT     4.2")).replace(head, head.replace("Trans            T_o", "Trans  QuenchMat  T_o"))
        new += f"\nQUENCH 1\n  1 QMAT  {options}  1  1  1  0 'INVENTED' \n No Name  SCHeatCapa  CuHeatCapa  CuThermCond  CuElecRes  InsHeatCapa  InsThermCond  FillHeatCapa  He%  Comment\n"
        (tmp_path / "q.cadata").write_text(new)
        got = read_cadata(tmp_path / "q.cadata")["CONA"]
        assert got.sources == want, options
        assert got.strands == c.strands and got.T == c.T and got.cable == c.cable  # the other columns are read as before
    # a conductor that names a set the table does not have: ROXIE's NIST copper
    (tmp_path / "n.cadata").write_text(new.replace("  1 QMAT  ", "  1 OTHER "))
    assert read_cadata(tmp_path / "n.cadata")["CONA"].sources == cryo.COPPER_ROXIE
