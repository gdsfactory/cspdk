"""Single-etch student layouts, MPW 9 mask preparation and TE circuits."""

import math

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
import pytest
import sax
from _schematic_checks import (
    check_all_ports_match_gds,
    check_bend_ports_left_top,
    check_ports_clockwise_from_left,
    check_sax_model_refs,
    check_sax_port_order_matches_sdict,
    schematic_driven_cells,
)

from cspdk.si220_student import LAYER, PATH, PDK, cells, models, tech


@pytest.fixture(autouse=True)
def activate():
    """Use the student layers, even if another PDK was imported first."""
    PDK.activate()


def test_library():
    """All six library components use only protected silicon and have models."""
    expected = {
        "straight",
        "bend_circular",
        "crossing",
        "mmi1x2",
        "mmi2x2",
        "grating_coupler",
    }
    assert set(PDK.models) == expected
    assert set(PDK.cells) == expected | {"die"}
    for name in expected:
        cell = PDK.cells[name]()
        assert set(cell.layers) == {(3, 0)}
        assert {port.name for port in cell.ports} == {
            p for pair in PDK.models[name]() for p in pair
        }
    outline = cells.die()
    assert set(outline.layers) == {(99, 0)}
    assert outline.dbbox() == kdb.DBox(-3000, -1500, 3000, 1500)


def test_symbols():
    """GDS, symbol and SAX terminal orders agree."""
    check_all_ports_match_gds(PDK)
    check_bend_ports_left_top(PDK)
    check_ports_clockwise_from_left(PDK)
    check_sax_model_refs(PDK, has_models=True)
    check_sax_port_order_matches_sdict(PDK)


def test_mask_preparation():
    """Grow layer 3 by 5 µm, subtract it, then merge dark shapes and labels."""
    c = gf.Component()
    c << cells.straight(length=40)
    c.add_polygon([(10, -1), (12, -1), (12, 1), (10, 1)], layer=LAYER.ETCH)
    label = kdb.Box(60000, 0, 61000, 2000)
    c.shapes(LAYER.LBL).insert(label)
    wg = c.get_region(LAYER.WG)
    expected = kdb.Region(kdb.Box(-5000, -5225, 45000, 5225)) - wg
    expected += c.get_region(LAYER.ETCH)
    expected.insert(label)
    assert (tech.etch_region(c) ^ expected).is_empty()
    assert c.get_region(LAYER.ETCH).area() == 4000000
    assert tech.LAYER_STACK.layers["slab"].thickness == pytest.approx(0.10)
    assert tech.LAYER_STACK.layers["core"].thickness == pytest.approx(0.22)


def test_mpw9_template():
    """Compare WG polygons with a locally supplied student design template."""
    path = PATH.repo / "references/october-2026/Design-Template-Student-MPW9.gds"
    if not path.is_file():
        pytest.skip("Student MPW 9 template is distributed separately")
    layout = kdb.Layout()
    layout.read(str(path))
    assert layout.dbu == gf.kcl.dbu == 0.001
    layer = layout.layer(3, 0)
    # Orient the template towards the same input port, then remove placement.
    for suffix, factory, orientation, tolerance_nm in (
        ("waveguide", cells.straight, kdb.Trans.R0, 0),
        ("1x2_MMI", cells.mmi1x2, kdb.Trans.M90, 0),
        ("2x2_MMI", cells.mmi2x2, kdb.Trans.R0, 0),
        ("GC", cells.grating_coupler, kdb.Trans.M90, 0),
        ("crossing", cells.crossing, kdb.Trans.R0, 1),
        ("90deg_bend", cells.bend_circular, kdb.Trans.R270, 3),
    ):
        ref = layout.cell(f"StudentSOI_1550nm_TE_rib_{suffix}")
        expected = kdb.Region(ref.begin_shapes_rec(layer)).transformed(orientation)
        actual = factory().get_region(LAYER.WG)
        expected.move(actual.bbox().p1 - expected.bbox().p1)
        assert (actual - expected.sized(tolerance_nm)).is_empty(), suffix
        assert (expected - actual.sized(tolerance_nm)).is_empty(), suffix


def test_short_rib_width():
    """Table 2 allows 250 nm for at most 20 µm on WG."""
    short = cells.straight(width=0.25, length=20)
    assert short.dysize == pytest.approx(0.25)
    assert all(port.iwidth == 250 for port in short.ports)
    with pytest.raises(ValueError, match="minimum"):
        cells.straight(width=0.25, length=20.001)
    with pytest.raises(ValueError, match="minimum"):
        tech.rib(width=0.25)


def test_protected_grating():
    """Sixty 335 nm trenches come from WG gaps, with no separate grating mask."""
    gc = cells.grating_coupler()
    assert gc.info["wavelength"] == 1.565
    window = kdb.Region(kdb.Box(350000, -1000, 390200, 1000))
    gaps = tech.etch_region(gc) & window
    assert gaps.count() == 60
    assert {p.bbox().width() for p in gaps.each()} == {335}
    assert gc.ports["o2"].icenter == (370100, -23)
    custom = cells.grating_coupler(n_periods=40, period=0.7, length_taper=300)
    assert custom.get_region(LAYER.WG).count() == 41
    assert custom.ports["o2"].dx == pytest.approx(314)


@pytest.mark.parametrize(
    "name,length,offset", [("mmi1x2", 32.7, 1.57), ("mmi2x2", 44.8, 1.015)]
)
def test_mmi_access(name, length, offset):
    """Both MMIs include 20 µm tapers and 10 µm port extensions."""
    factory = getattr(cells, name)
    cell = factory()
    assert cell.dxsize == pytest.approx(length + 60)
    assert cell.dysize == 6
    assert cell.get_region(LAYER.WG, merge=True).count() == 1
    assert sorted(p.dy for p in cell.ports if p.orientation == 0) == pytest.approx(
        [-offset, offset]
    )
    assert factory(length_straight=5).dxsize == pytest.approx(length + 50)


@pytest.mark.parametrize("factory", [cells.mmi1x2, cells.mmi2x2])
def test_mmi_widening_taper_gap(factory):
    """The student gap rule also applies where a taper meets its rib."""
    with pytest.raises(ValueError, match="MMI access gap.*0.2 um minimum"):
        factory(width_taper=0.4, gap_mmi=0.2)
    cell = factory(width_taper=0.4, gap_mmi=0.25)
    upper, lower = [p for p in cell.ports if p.orientation == 0]
    assert upper.iy - lower.iy - upper.iwidth == 200


def test_rib_route():
    """Connect two ribs with only the student waveguide and bend factories."""
    c = gf.Component()
    a = c << cells.straight()
    b = c << cells.straight()
    b.dmove((300, 100))
    tech.route_single(c, a.ports["o2"], b.ports["o1"])
    assert set(c.layers) == {(3, 0)}
    assert c.get_region(LAYER.WG, merge=True).count() == 1
    assert cells.bend_circular().ports["o2"].icenter == (25000, 25000)


@pytest.mark.parametrize(
    "factory,kwargs",
    [
        (cells.bend_circular, {"radius": 20}),
        (cells.straight, {"width": 0.25, "length": 21}),
        (cells.grating_coupler, {"fill_factor": 0.3}),
        (cells.grating_coupler, {"fill_factor": 0.8}),
        (cells.mmi1x2, {"gap_mmi": 0.1}),
    ],
)
def test_invalid_geometry(factory, kwargs):
    """Reject narrow features and gaps before drawing."""
    with pytest.raises(ValueError, match="minimum"):
        factory(**kwargs)


def test_insertion_loss():
    """The fitted MMI path losses include the split exactly once."""
    for name, port, db in [
        ("mmi1x2", "o2", 3.0621),
        ("mmi2x2", "o4", 3.3673),
        ("mmi2x2", "o3", 3.3073),
        ("crossing", "o3", 0.12467),
        ("bend_circular", "o2", 0.030998),
    ]:
        assert -20 * math.log10(abs(PDK.models[name]()["o1", port])) == pytest.approx(
            db
        )
    wl = np.array([1.5475, 1.565, 1.5825])
    settings = cells.grating_coupler().settings.model_dump()
    t = models.grating_coupler(wl=wl, **settings)["o1", "o2"]
    np.testing.assert_allclose(-20 * np.log10(abs(t)), [7, 6, 7])


def test_crossing_leads():
    """Track the extra propagation distance in both directions."""
    crossing = cells.crossing(length_straight=5)
    assert crossing.dxsize == crossing.dysize == pytest.approx(19.24)
    through = models.crossing(length_straight=5)["o2", "o4"]
    expected = models.crossing()["o1", "o3"] * models.straight(length=10)["o1", "o2"]
    np.testing.assert_allclose(through, expected)


@pytest.mark.parametrize(
    "name,settings",
    [
        ("straight", {"width": 0.25, "length": 20}),
        ("bend_circular", {"width": 0.35}),
        ("mmi1x2", {"length_mmi": 34}),
        ("mmi1x2", {"width_mmi": 7}),
        ("mmi2x2", {"gap_mmi": 0.8}),
        ("mmi2x2", {"length_straight": 5}),
        ("mmi1x2", {"length_taper": 22}),
        ("mmi2x2", {"width_taper": 1.4}),
        ("grating_coupler", {"period": 0.68}),
        ("grating_coupler", {"fill_factor": 0.55}),
        ("grating_coupler", {"n_periods": 50}),
        ("grating_coupler", {"length_taper": 300}),
        ("grating_coupler", {"width_grating": 12}),
        ("grating_coupler", {"length_end": 4}),
        ("grating_coupler", {"cross_section": tech.rib(width=0.5)}),
    ],
)
def test_model_geometry_limits(name, settings):
    """Layout edits reach SAX through the symbol without claiming measured loss."""
    cell = PDK.cells[name](**settings)
    symbol = dict(schematic_driven_cells(PDK))[name].get_schematic()
    params = symbol.info["models"][0]["params"]
    kwargs = {param: cell.settings[key] for key, param in params.items()}
    result = PDK.models[name](wl=np.array([1.54, 1.55]), **kwargs)
    assert all(np.isnan(value).all() for value in result.values())

    circuit = gf.Component()
    ref = circuit << cell
    circuit.add_ports(ref.ports)
    simulate, _ = sax.circuit(
        circuit.get_netlist(on_dangling_port="error"),
        models=PDK.models,
        backend="filipsson_gunnar",
    )
    scattering = simulate(wl=1.55)
    assert all(np.isnan(scattering[pair]) for pair in result)
