"""Routing variations around the fixed FCI-InGaAs-300B1 bump footprint."""

import klayout.db as kdb
import pytest

from cspdk import si220, sin300


@pytest.fixture(params=[si220, sin300], ids=["si220", "sin300"])
def platform(request):
    """Activate the target process before resolving layers or cross sections."""
    request.param.PDK.activate()
    return request.param


@pytest.mark.parametrize("name", ["photodiode", "photodiode_integrated"])
@pytest.mark.parametrize(
    "length,width,drawn_width",
    [
        (0, 10, None),
        (400, 2, 2),
        (400, 12, 12),
        (400, 202, 202),
        (400, 32.991, 32.992),
        (400, 12.0026, 12.002),
    ],
)
def test_photodiode_leads(platform, name, length, width, drawn_width):
    """The leads reach separate DC pins without moving the contacts or die."""
    factory = platform.PDK.cells[name]
    default = factory()
    cell = factory(lead_length=length, lead_width=width)
    for layer in default.layers:
        if layer != (41, 0):
            assert (cell.get_region(layer) ^ default.get_region(layer)).is_empty()

    metal = cell.get_region("PAD", merge=True)
    assert metal.count() == 2
    expected = default.get_region("PAD")
    pins = {pin.name: pin for pin in cell.pins}
    assert set(pins) == {"cathode", "anode"}
    for port_name, terminal, y, angle, contact_width in (
        ("e1", "cathode", 325 + length, 90, 202),
        ("e2", "anode", -315 - length, 270, 300),
    ):
        pin = pins[terminal]
        assert pin.pin_type == "DC"
        (port,) = pin.ports
        assert port.name == port_name
        assert port.layer == platform.LAYER.PAD
        assert port.dcenter == (0, y)
        assert port.iwidth == cell.kcl.to_dbu(drawn_width if length else contact_width)
        assert port.orientation == angle
        if length:
            box = kdb.DBox(
                -drawn_width / 2, default.ports[port_name].dy, drawn_width / 2, y
            )
            expected.insert(box.to_itype(cell.kcl.dbu))
    assert (metal ^ expected).is_empty()


def test_photodiode_grating_alignment(platform):
    """Changing the taper moves its narrow end but leaves the teeth centred."""
    factory = platform.cells.photodiode_integrated
    default = factory()
    cell = factory(length_taper=250, input_extension=50)
    port = cell.ports["o1"]
    assert port.center == (587, 0)
    assert port.width == default.ports["o1"].width
    grating = platform.cells.grating_coupler_rectangular()
    layer = grating.ports["o2"].layer
    assert (cell.get_region(layer) ^ default.get_region(layer)).is_empty()
    waveguide = cell.get_region(port.layer, merge=True)
    assert waveguide.count() == 1
    assert waveguide.bbox().right == 587_000
    # The strip starts ~20 um east of the taper length on each platform.
    strip = waveguide & kdb.Region(kdb.Box(270_000, -5000, 587_000, 5000))
    assert strip.area() == 317_000 * port.iwidth


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("lead_length", -1),
        ("lead_width", 1.9999),
        ("lead_width", 202.0001),
        ("length_taper", 0),
        ("length_taper", 530),
        ("input_extension", -1),
    ],
)
def test_photodiode_rejects_invalid_geometry(platform, parameter, value):
    """Reject narrow or overhanging leads and tapers longer than the feed."""
    with pytest.raises(ValueError, match=parameter):
        platform.cells.photodiode_integrated(**{parameter: value})
