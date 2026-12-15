"""Cells reject gaps below their flavour's design-rule minimum (cspdk._checks)."""

from __future__ import annotations

import importlib
import inspect

import gdsfactory as gf
import pytest

from cspdk._checks import check_min

# (flavour, cell, parameter); the minimum is TECH.gap_min, or TECH.grating_gap_min
# for grating_line_width.
CHECKED = [
    ("si220", "coupler", "gap"),
    ("si220", "coupler_rib", "gap"),
    ("si220", "coupler_ring", "gap"),
    ("si220", "ring_single", "gap"),
    ("si220", "ring_double", "gap"),
    ("si220", "ring_double", "gap_top"),
    ("si220", "ring_double", "gap_bot"),
    ("si220", "mmi1x2", "gap_mmi"),
    ("si220", "mmi2x2", "gap_mmi"),
    ("si220", "grating_coupler_elliptical", "grating_line_width"),
    *(
        (flavour, cell, parameter)
        for flavour in ("si340", "si500", "sin200", "sin300")
        for cell, parameter in (
            ("coupler", "gap"),
            ("coupler_straight", "gap"),
            ("mmi1x2", "gap_mmi"),
            ("mmi2x2", "gap_mmi"),
            ("grating_coupler_elliptical", "grating_line_width"),
        )
    ),
]


def _minimum(flavour: str, parameter: str) -> float:
    tech = importlib.import_module(f"cspdk.{flavour}.tech").TECH
    return tech.grating_gap_min if parameter == "grating_line_width" else tech.gap_min


@pytest.mark.parametrize(("flavour", "cell", "parameter"), CHECKED)
def test_below_minimum_is_rejected(flavour: str, cell: str, parameter: str) -> None:
    """A value 1 nm below the minimum raises, naming the rule and its source."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    minimum = _minimum(flavour, parameter)
    with pytest.raises(
        ValueError, match=f"{parameter}=.* below the {minimum} um minimum"
    ):
        gf.get_component(cell, **{parameter: round(minimum - 0.001, 3)})


@pytest.mark.parametrize("flavour", ["sin200", "sin300"])
def test_heater_lead_clearance(flavour: str) -> None:
    """The pads are 20 µm apart, but wide leads can violate the 5 µm gap."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    heater = module.cells.heater
    heater(length=200, width=2, lead_width=193)
    with pytest.raises(ValueError, match="gap between the heater pads"):
        heater(length=200, width=2, lead_width=194)


@pytest.mark.parametrize("flavour", ["si220", "si220_student"])
@pytest.mark.parametrize(
    "cell,kwargs",
    [
        ("mmi1x2", {"length_straight": -1}),
        ("mmi2x2", {"length_taper": 0}),
        ("mmi1x2", {"width_mmi": 2}),
        ("mmi2x2", {"width_taper": 0.2, "gap_mmi": 0.2}),
    ],
)
def test_invalid_mmi_geometry(flavour, cell, kwargs):
    """Both 220 nm platforms use the same body and access geometry."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    with pytest.raises(ValueError, match="MMI|length_straight|width_mmi"):
        gf.get_component(cell, **kwargs)


@pytest.mark.parametrize("flavour", ["si340", "si500", "sin200", "sin300"])
@pytest.mark.parametrize("cell", ["mmi1x2", "mmi2x2"])
def test_mmi_tapers_fit_and_stay_separate(flavour, cell):
    """Each taper meets the body and the access waveguides retain the minimum gap."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    factory = module.PDK.cells[cell]
    gap = module.tech.TECH.gap_min
    with pytest.raises(ValueError, match="width_mmi"):
        factory(width_mmi=0.25)
    with pytest.raises(ValueError, match="length"):
        factory(length_mmi=0)
    with pytest.raises(ValueError, match="access gap"):
        factory(width_taper=1.0, gap_mmi=gap, width=1.002)

    component = factory(width_taper=1.0, gap_mmi=gap, width=1.0, width_mmi=2 + gap)
    core = component.get_region(component.ports["o1"].layer, merge=True)
    assert core.count() == 1
    first, second = component.ports.filter(orientation=0)
    assert abs(first.y - second.y) - first.width == pytest.approx(gap)


def test_minimum_itself_passes() -> None:
    """Equality passes, as in the design-rule tables; None (cell default) is not checked."""
    check_min("gap", 0.2, 0.2, "table")
    check_min("gap", None, 0.2, "table")
    with pytest.raises(
        ValueError, match=r"gap=0\.199 um is below the 0\.2 um minimum \(table\)"
    ):
        check_min("gap", 0.199, 0.2, "table")


@pytest.mark.parametrize(
    "flavour,alias,settings",
    [
        ("si340", "rectangular_sc", {"period": 0.6, "n_periods": 48}),
        ("si340", "rectangular_rc", {"period": 0.6, "n_periods": 48}),
        ("sin200", "rectangular_n780", {"period": 0.67, "n_periods": 28}),
        ("sin200", "elliptical_n780", {"wavelength": 0.79, "grating_line_width": 0.34}),
    ],
)
def test_grating_alias_positional_settings(flavour, alias, settings):
    """The preset must not silently overwrite positional dimensions."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    factory = pdk.cells[f"grating_coupler_{alias}"]
    args = tuple(settings.values())
    assert inspect.signature(factory).bind(*args).arguments == settings
    cell = factory(*args)
    assert cell.cell_index() == factory(**settings).cell_index()
    for key, value in settings.items():
        assert cell.settings[key] == value


@pytest.mark.parametrize("flavour", ["si220", "si340", "si500", "sin200", "sin300"])
def test_elliptical_grating_alignment(flavour):
    """The fibre is centred on the etched array along the optical axis."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    layer = "NITRIDE_ETCH" if flavour.startswith("sin") else "GRA"
    for name, factory in pdk.cells.items():
        if not name.startswith("grating_coupler_elliptical"):
            continue
        cell = factory()
        trenches = cell.get_region(layer)
        axis = gf.kdb.Region(gf.kdb.Box(0, 0, trenches.bbox().right, 1))
        cuts = (trenches & axis).merged()
        assert cuts.count() == 31
        fiber = cell.ports["o2"]
        assert fiber.iy == 0
        edges = sorted((cut.bbox().left, cut.bbox().right) for cut in cuts.each())
        assert edges[15][0] < fiber.ix < edges[15][1], name
        assert abs((fiber.ix - edges[0][0]) - (edges[-1][1] - fiber.ix)) <= 1, name

    grating = pdk.cells["grating_coupler_elliptical"]
    with pytest.raises(ValueError, match="grating_line_width"):
        grating(grating_line_width=grating().info["period"])


@pytest.mark.parametrize("flavour", ["si220", "si340", "si500", "sin200", "sin300"])
def test_elliptical_trench_minimum(flavour):
    """A wide ridge must still leave room for the platform's minimum trench."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    factory = module.cells.grating_coupler_elliptical
    pitch = factory().info["period"]
    minimum = module.tech.TECH.grating_trench_min
    factory(grating_line_width=pitch - minimum)
    with pytest.raises(ValueError, match="trench"):
        factory(grating_line_width=pitch - minimum + 0.001)


@pytest.mark.parametrize(
    "flavour,minimum",
    [
        ("si220", 350),
        ("si340", 350),
        ("si500", 350),
        ("sin200", 200),
        ("sin300", 250),
        ("ge_on_si", 700),
    ],
)
def test_waveguide_limits(flavour, minimum):
    """Check the minimum on the mask and reject the next smaller even width."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    cells = module.cells
    c = cells.straight(length=20, width=minimum / 1000)
    core = c.get_region(c.ports["o1"].layer)
    assert core.bbox().height() == minimum
    assert core.width_check(minimum).is_empty()
    too_narrow = (minimum - 2) / 1000
    for factory in (cells.straight, cells.bend_euler, cells.bend_s):
        with pytest.raises(ValueError, match="width"):
            factory(width=too_narrow)
    with pytest.raises(ValueError, match="width"):
        cells.taper(width2=too_narrow)
    if flavour != "ge_on_si":
        for factory in (cells.mmi1x2, cells.mmi2x2):
            with pytest.raises(ValueError, match="width"):
                factory(width=too_narrow)
            with pytest.raises(ValueError, match="width"):
                factory(width_taper=too_narrow)


@pytest.mark.parametrize("flavour", ["sin200", "sin300"])
def test_nitride_long_straights(flavour):
    """At 20 µm the short-run limit still applies. One nm later it changes."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    straight = module.cells.straight
    straight(length=20, width=0.348)
    with pytest.raises(ValueError, match="width.*20 um"):
        straight(length=20.001, width=0.348)
    guide = straight(length=20.001, width=0.35)
    assert guide.get_region("NITRIDE").bbox().height() == 350


@pytest.mark.parametrize("name", ["coupler", "coupler_straight"])
def test_visible_nitride_long_coupler(name):
    """Check both the core and gap along the parallel section on layer 203."""
    from cspdk import sin200

    sin200.PDK.activate()
    factory = sin200.PDK.cells[name]
    factory(length=20, gap=0.2, cross_section="xs_n520")
    with pytest.raises(ValueError, match="width.*20 um"):
        factory(length=20.001, gap=0.25, cross_section="xs_n520")
    with pytest.raises(ValueError, match="gap.*20 um"):
        factory(length=20.001, gap=0.249)
    cell = factory(length=20.001, gap=0.25)
    core = cell.get_region("NITRIDE", merge=True)
    assert core.count() == 2
    assert core.space_check(250).is_empty()


@pytest.mark.parametrize(
    "flavour", ["si340", "si500", "sin200", "sin300", "ge_on_si", "si_sus"]
)
def test_taper_from_port(flavour):
    """Cache and serialise the connected width, independent of the port position."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    guide = module.cells.straight(width=1.28)
    c = gf.get_component("taper", port=guide.ports["o2"], width2=0.8)
    assert c.settings["port"] is None
    assert c.settings["width1"] == c.ports["o1"].width == 1.28
    assert c.ports["o2"].width == 0.8
    assert module.cells.taper(width1=1.28, width2=0.8).cell_index() == c.cell_index()
    assert module.cells.taper(port=guide.ports["o1"]).ports["o2"].width == 1.28
    for settings in ({"length": 0}, {"width2": 0}, {"width1": -1}):
        with pytest.raises(ValueError, match="positive"):
            module.cells.taper(**settings)
