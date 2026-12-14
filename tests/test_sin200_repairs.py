"""Foundry geometry, layer stack, routing and circuit regressions for SiN200."""

from __future__ import annotations

import subprocess
import sys

import gdsfactory as gf
import jax
import jax.numpy as jnp
import klayout.db as kdb
import numpy as np
import pytest
from _foundry import FOUNDRY, foundry_region
from _schematic_checks import schematic_driven_cells

from cspdk.sin200 import LAYER_STACK, PDK, cells, models, tech

GDS = FOUNDRY / "sin200"

BANDS = [("n780", 780, 0.78), ("n638", 638, 0.638), ("n520", 520, 0.52)]


@pytest.fixture(autouse=True)
def activate_pdk():
    """Use SiN200 for every layout built in this module."""
    PDK.activate()


################
# Foundry geometry
################


@pytest.mark.parametrize(
    ("name", "wavelength"),
    [
        ("grating_coupler_rectangular", 780),
        ("grating_coupler_rectangular_n780", 780),
        ("grating_coupler_rectangular_n638", 638),
        ("grating_coupler_rectangular_n520", 520),
    ],
)
@pytest.mark.parametrize(
    ("layer", "layer_name"), [(203, "NITRIDE"), (204, "NITRIDE_ETCH")]
)
def test_grating_matches_foundry(name, wavelength, layer, layer_name):
    """Slab, taper and trenches are identical to the foundry GDS, in place."""
    reference, dbu = foundry_region(
        GDS / f"SiN200nm_{wavelength}nm_TE_STRIP_Grating_Coupler.gds", layer
    )
    component = getattr(cells, name)()
    assert component.kcl.dbu == dbu
    actual = component.get_region(layer_name).merged()
    assert (actual ^ reference).is_empty()


@pytest.mark.parametrize(
    ("band", "o2_x", "width", "fiber_angle"),
    [
        ("n780", 213.447, 0.5, 22.0),
        ("n638", 210.979, 0.36, 18.0),
        ("n520", 211.186, 0.27, 17.0),
    ],
)
def test_grating_ports(band, o2_x, width, fiber_angle):
    """o1 is the waveguide end at x=0; o2 is the fibre port at the teeth centre."""
    component = getattr(cells, f"grating_coupler_rectangular_{band}")()
    o1, o2 = component.ports["o1"], component.ports["o2"]
    assert o1.center == (0, 0)
    assert o1.orientation == 180
    assert o1.width == pytest.approx(width)
    assert o2.center == pytest.approx((o2_x, 0))
    assert o2.port_type == "vertical_te"
    assert component.info["fiber_angle"] == fiber_angle


@pytest.mark.parametrize("shape", ["rectangular", "elliptical"])
@pytest.mark.parametrize(("band", "_wavelength", "wl"), BANDS)
def test_grating_cross_section_selects_band(shape, band, _wavelength, wl):
    """A cross-section name, factory or object selects the same design as its alias."""
    factory = getattr(cells, f"grating_coupler_{shape}")
    nominal = getattr(cells, f"grating_coupler_{shape}_{band}")()
    name = f"xs_{band}"
    for xs in (name, getattr(tech, name), gf.get_cross_section(name)):
        grating = factory(cross_section=xs)
        assert grating.info["wavelength"] == wl
        assert grating.info["period"] == nominal.info["period"]
        assert grating.ports["o2"].icenter == nominal.ports["o2"].icenter
        for layer in nominal.layers:
            assert (grating.get_region(layer) ^ nominal.get_region(layer)).is_empty()


@pytest.mark.parametrize(
    ("band", "wl", "period"), [("xs_n520", 0.52, 0.417), ("xs_n638", 0.638, 0.504)]
)
def test_modified_grating_cross_section(band, wl, period):
    """The grating keeps its band and arrays keep the custom input width."""
    xs = gf.get_cross_section(band).copy(width=0.4)
    for factory in (
        cells.grating_coupler_rectangular,
        cells.grating_coupler_elliptical,
    ):
        grating = factory(cross_section=xs)
        assert grating.info["wavelength"] == wl
        assert grating.info["period"] == period
        assert grating.ports["o1"].width == xs.width
    for component in (
        cells.grating_coupler_array(cross_section=xs),
        cells.die(cross_section=xs),
    ):
        assert {port.width for port in component.ports.filter(port_type="optical")} == {
            xs.width
        }


def test_n520_loopbacks():
    """Each pair of outer gratings shares one wide, continuous loopback."""
    array = cells.grating_coupler_array(cross_section="xs_n520", with_loopback=True)
    assert array.get_region("NITRIDE", merge=True).count() == 5
    assert len(array.ports) == 4
    assert all(p.width == pytest.approx(0.27) for p in array.ports)

    die = cells.die_n520()
    ports = die.ports.filter(port_type="optical")
    assert len(ports) == 24
    assert all(abs(p.x) == pytest.approx(5322.528) for p in ports)
    core = die.get_region("NITRIDE", merge=True)
    assert core.count() == 26
    # A cut across the die centre intersects only the two long return runs.
    runs = core & kdb.Region(kdb.Box(-6_000_000, -500, 6_000_000, 500))
    assert runs.count() == 2
    assert all(run.bbox().width() == 350 for run in runs.each())


def test_untagged_grating_cross_section():
    """A custom strip without a band must not inherit 780 nm defaults."""
    xs = gf.cross_section.strip(width=0.4, layer="NITRIDE")
    with pytest.raises(ValueError, match="Unknown grating band"):
        cells.grating_coupler_rectangular(cross_section=xs)


def test_grating_custom_dimensions():
    """Each trench snaps independently and the end margin follows the last one."""
    c = cells.grating_coupler_rectangular(
        cross_section="xs_n638",
        period=0.6014,
        fill_factor=0.5,
        n_periods=3,
        length_taper=80,
        width_slab=8,
        width_grating=9,
        length_start=1.2,
        length_end=2.3,
        fiber_angle=0,
    )
    trenches = sorted(
        (p.bbox().left, p.bbox().right) for p in c.get_region("NITRIDE_ETCH").each()
    )
    assert trenches == [(81200, 81501), (81801, 82102), (82403, 82704)]
    assert c.get_region("NITRIDE").bbox() == kdb.Box(0, -4000, 85004, 4000)
    assert c.ports["o2"].center == pytest.approx((81.952, 0))
    assert c.ports["o2"].width == 9
    assert c.info["fiber_angle"] == 0
    assert c.info["wavelength"] == 0.638


def test_grating_checks_drawn_ridge():
    """A nominal 200 nm ridge can become 199 nm when snapped to the grid."""
    cells.grating_coupler_rectangular(period=0.5, fill_factor=0.6)
    with pytest.raises(ValueError, match="gap between teeth"):
        cells.grating_coupler_rectangular(period=0.5006, fill_factor=0.3006 / 0.5006)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_periods": 0},
        {"fill_factor": 0},
        {"fill_factor": 1},
        {"period": -1},
        {"length_end": -1},
        {"length_start": -1},
        {"width_grating": 0},
    ],
)
def test_grating_rejects_invalid_dimensions(kwargs):
    """Invalid dimensions fail before drawing any trenches."""
    with pytest.raises(ValueError):
        cells.grating_coupler_rectangular(**kwargs)


@pytest.mark.parametrize(("name", "kind"), [("mmi1x2", "2x1"), ("mmi2x2", "2x2")])
@pytest.mark.parametrize(("band", "wavelength", "_wl"), BANDS)
def test_mmi_matches_foundry(name, kind, band, wavelength, _wl):
    """Compare the complete nitride polygon, including tapers and port gaps."""
    reference, dbu = foundry_region(
        GDS / f"SiN200nm_{wavelength}nm_TE_STRIP_{kind}_MMI.gds", 203
    )
    component = getattr(cells, f"{name}_{band}")()
    assert component.kcl.dbu == dbu
    actual = component.get_region("NITRIDE").merged()
    for region in (actual, reference):
        region.move(-region.bbox().left, -region.bbox().bottom)
    assert (actual ^ reference).is_empty()


def test_heater_matches_foundry():
    """The heater cell is the foundry Heater.gds with a pad port on each pad."""
    component = cells.heater()
    filament, _ = foundry_region(GDS / "Heater.gds", 39)
    pad_region, _ = foundry_region(GDS / "Heater.gds", 41)
    assert (component.get_region("HEATER").merged() ^ filament).is_empty()
    assert (component.get_region("PAD").merged() ^ pad_region).is_empty()
    pads = list(pad_region.each())
    for port in component.ports:
        assert port.port_type == "electrical"
        point = kdb.DPoint(port.center[0], port.center[1] - 1).to_itype(0.001)
        assert any(p.inside(point) for p in pads)


def test_heater_parameters():
    """The heater is parametric: length moves e2, width scales the filament."""
    component = cells.heater(length=300, width=3.0)
    assert component.ports["e2"].center[0] == pytest.approx(260)
    assert component.ports["e1"].center[1] == pytest.approx(181.5)
    assert _filament_width(component, 300) == pytest.approx(3.0)
    assert _filament_width(cells.heater(), 200) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "kwargs", [{"width": 0.5}, {"lead_width": 0.5}, {"length": 100}, {"length": 184}]
)
def test_heater_rejects_rule_violations(kwargs):
    """Filament and lead widths below 0.6 um and pads closer than 5 um raise."""
    with pytest.raises(ValueError):
        cells.heater(**kwargs)


def _filament_width(component, length):
    """Height of the HEATER layer in a 2 um slice at mid-filament, in um."""
    x = round(length / 2 / 0.001)
    middle = kdb.Region(kdb.Box(x - 1000, -100_000, x + 1000, 100_000))
    return (component.get_region("HEATER") & middle).bbox().height() * 0.001


def test_heater_cross_section_matches_foundry_filament():
    """The heater metal cross-section uses the 2 um foundry filament width."""
    assert gf.get_cross_section("heater_metal_sin200").width == 2.0


@pytest.mark.parametrize(("band", "_wavelength", "_wl"), BANDS)
def test_elliptical_period_matches_foundry(band, _wavelength, _wl):
    """Elliptical gratings use the foundry rectangular pitch."""
    period = getattr(cells, f"grating_coupler_rectangular_{band}")().info["period"]
    component = getattr(cells, f"grating_coupler_elliptical_{band}")()
    assert component.info["period"] == pytest.approx(period)


@pytest.mark.parametrize("band", ["n780", "n638", "n520"])
def test_elliptical_trench_width(band):
    """A custom ridge must leave distinct etched trenches on the layout grid."""
    factory = getattr(cells, f"grating_coupler_elliptical_{band}")
    nominal = factory()
    period = nominal.info["period"]
    custom = factory(grating_line_width=period - 0.2)
    trenches = custom.get_region("NITRIDE_ETCH")
    centre = kdb.Region(kdb.Box(0, 0, trenches.bbox().right, 1))
    cuts = trenches & centre
    assert cuts.count() == 31
    assert {p.bbox().width() for p in cuts.each()} == {custom.kcl.to_dbu(0.2)}
    for width in (period - nominal.kcl.dbu, period, period + 0.1):
        with pytest.raises(ValueError, match="grating_line_width"):
            factory(grating_line_width=width)


def test_die_size():
    """The die floorplan is the 11.47 x 15.45 mm2 user cell."""
    component = cells.die()
    bbox = component.get_region("FLOORPLAN").bbox().to_dtype(component.kcl.dbu)
    assert (bbox.width(), bbox.height()) == (11470, 15450)


@pytest.mark.parametrize("xs", ["xs_n780", "xs_n638", "xs_n520"])
def test_taper_width_follows_cross_section(xs):
    """Without width1, a taper starts at the cross-section width."""
    width = gf.get_cross_section(xs).width
    for component in (
        cells.taper(cross_section=xs, width2=1.0),
        getattr(cells, f"taper_{xs[3:]}")(width2=1.0),
    ):
        assert component.ports["o1"].width == width
        assert component.ports["o2"].width == 1.0
    assert cells.taper(cross_section=xs).ports["o2"].width == width


################
# Layer stack
################


def test_layer_stack_nitride_minus_etch():
    """GDS 204 is a dark-field etch: it removes nitride instead of adding it."""
    assert set(LAYER_STACK.layers) == {"nitride", "heater", "metal"}
    component = cells.grating_coupler_rectangular_n780()
    nitride = LAYER_STACK.layers["nitride"].layer.get_shapes(component).merged()
    expected = component.get_region("NITRIDE") - component.get_region("NITRIDE_ETCH")
    assert (nitride ^ expected).is_empty()
    assert nitride.area() < component.get_region("NITRIDE").area()


def test_layer_stack_heights():
    """Heaters and pads sit on the 2 um cladding over the 200 nm nitride."""
    levels = LAYER_STACK.layers
    assert levels["nitride"].zmin == 0
    assert levels["nitride"].thickness == pytest.approx(0.2)
    assert levels["heater"].zmin == pytest.approx(2.2)
    assert levels["metal"].zmin == levels["heater"].zmin


################
# Routing
################


@pytest.mark.parametrize(
    "cross_section,layer,width",
    [("metal_routing", "PAD", 10.0), ("heater_metal_sin200", "HEATER", 2.0)],
)
def test_electrical_straight(cross_section, layer, width):
    """Metal wires have two electrical ports on the intended layer."""
    component = cells.straight(length=20, cross_section=cross_section)
    assert {p.name for p in component.ports} == {"e1", "e2"}
    for port in component.ports:
        assert port.port_type == "electrical"
        assert port.layer == gf.get_layer(layer)
        assert port.width == width
    assert set(component.layers) == {gf.get_layer_tuple(layer)}


@pytest.mark.parametrize(
    "cross_section,layer", [("metal_routing", "PAD"), ("heater_metal_sin200", "HEATER")]
)
@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize("dy", [0, 100])
def test_electrical_routing(cross_section, layer, bundle, dy):
    """Single and bundled metal routes connect their endpoints, including straight runs."""
    component = gf.Component()
    starts, ends = [], []
    for index in range(2 if bundle else 1):
        start = component << cells.straight(length=20, cross_section=cross_section)
        end = component << cells.straight(length=20, cross_section=cross_section)
        start.dmove((0, 50 * index))
        end.dmove((200, dy + 50 * index))
        starts.append(start.ports["e2"])
        ends.append(end.ports["e1"])
    if bundle:
        routes = PDK.routing_strategies["route_bundle_metal"](
            component,
            starts,
            ends,
            cross_section=cross_section,
            on_collision="error",
            raise_on_error=True,
        )
        assert len(routes) == 2
    else:
        PDK.routing_strategies["route_single_metal"](
            component, starts[0], ends[0], cross_section=cross_section
        )
    assert set(component.layers) == {gf.get_layer_tuple(layer)}
    connected = list(component.get_region(layer).merged().each())
    assert len(connected) == len(starts)

    def point(port):
        return kdb.DPoint(*port.center).to_itype(component.kcl.dbu)

    for start, end in zip(starts, ends, strict=True):
        assert any(
            polygon.inside(point(start)) and polygon.inside(point(end))
            for polygon in connected
        )


@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize(
    "length,width,centre",
    [(20, 0.27, 270), (20.001, 0.27, 350), (100, 0.27, 350), (100, 0.4, 400)],
)
def test_n520_routed_straights(bundle, length, width, centre):
    """Widen only long, narrow runs and preserve the mating widths."""
    c = gf.Component()
    guide = cells.straight_n520(width=width)
    start, end = c << guide, c << guide
    end.dmovex(10 + length)
    p1, p2 = start.ports["o2"], end.ports["o1"]
    settings = {} if width == 0.27 else {"route_width": width}
    if bundle:
        (route,) = PDK.routing_strategies["route_bundle_n520"](
            c, [p1], [p2], **settings
        )
    else:
        route = PDK.routing_strategies["route_single_n520"](c, p1, p2, **settings)
    assert route.instances
    assert set(c.layers) == {(203, 0)}
    core = c.get_region("NITRIDE", merge=True)
    assert core.count() == 1
    middle = (p1.ix + p2.ix) // 2
    for x, expected in ((p1.ix, p1.iwidth), (middle, centre), (p2.ix - 1, p2.iwidth)):
        cut = core & kdb.Region(kdb.Box(x, -1000, x + 1, 1000))
        assert cut.bbox().height() == expected


def test_n520_generic_bundle():
    """The generic router keeps both lanes connected around the bends."""
    c = gf.Component()
    starts, ends = [], []
    for y in (0, 10):
        a, b = c << cells.straight_n520(), c << cells.straight_n520()
        a.dmovey(y)
        b.dmove((310, y + 100))
        starts.append(a.ports["o2"])
        ends.append(b.ports["o1"])
    routes = tech.route_bundle(c, starts, ends, cross_section="xs_n520")
    assert len(routes) == 2
    assert all(route.instances for route in routes)
    assert set(c.layers) == {(203, 0)}
    assert c.get_region("NITRIDE", merge=True).count() == 2


@pytest.mark.parametrize(("band", "_wavelength", "_wl"), BANDS)
def test_route_bundle_sbend_fallback(band, _wavelength, _wl):
    """A small lateral offset is routed with a bend_s above the band radius."""
    component = gf.Component()
    xs = f"xs_{band}"
    start = component << cells.straight(length=10, cross_section=xs)
    end = component << cells.straight(length=10, cross_section=xs)
    end.dmove((500, 5))
    PDK.routing_strategies[f"route_bundle_{band}"](
        component, [start.ports["o2"]], [end.ports["o1"]], on_collision="error"
    )
    sbends = [i for i in component.insts if i.cell.name.startswith("bend_s")]
    assert len(sbends) == 1
    assert sbends[0].cell.info["min_bend_radius"] > gf.get_cross_section(xs).radius


def test_sample_routing_different_widths():
    """Routing between different widths inserts one taper at each end."""
    gf.clear_cache()
    from cspdk.sin200.samples.sample_routing import sample_routing_different_widths

    component = sample_routing_different_widths()
    tapers = [i for i in component.insts if i.cell.name.startswith("taper")]
    assert len(tapers) == 2


################
# Models
################


def test_model_registry():
    """Band aliases are registered and there are no unimplemented stubs."""
    for prefix in (
        "straight",
        "taper",
        "bend_euler",
        "mmi1x2",
        "mmi2x2",
        "coupler",
        "grating_coupler_rectangular",
        "grating_coupler_elliptical",
    ):
        assert PDK.models[prefix] is getattr(models, prefix)
        for band, _, _ in BANDS:
            name = f"{prefix}_{band}"
            assert PDK.models[name] is getattr(models, name)
    with pytest.raises(ValueError, match="xs_unknown"):
        models.straight(cross_section="xs_unknown")


@pytest.mark.parametrize(
    ("band", "wl0", "neff"),
    [
        ("n780", 0.78, 1.6608320087),
        ("n638", 0.638, 1.6949023792),
        ("n520", 0.52, 1.7377759894),
    ],
)
def test_waveguide_phase_and_loss(band, wl0, neff):
    """Straight and taper use the band index and the 5 dB/cm default loss."""
    length = 123.0
    for loss, kwargs in ((5.0, {}), (20.0, {"loss": 20.0})):
        expected = 10 ** (-loss * length * 1e-4 / 20) * np.exp(
            2j * np.pi * neff * length / wl0
        )
        for prefix in ("straight", "taper"):
            alias = getattr(models, f"{prefix}_{band}")(wl=wl0, length=length, **kwargs)
            dispatched = getattr(models, prefix)(
                wl=wl0, length=length, cross_section=f"xs_{band}", **kwargs
            )
            for result in (alias, dispatched):
                np.testing.assert_allclose(result["o1", "o2"], expected, atol=1e-10)


@pytest.mark.parametrize(
    "width, neff, mean",
    [(0.35, 1.78943979, 1.76604831), (0.36, 1.79410072, 1.76890899)],
)
def test_n520_transition(width, neff, mean):
    """The symbol and routed netlist integrate the same taper and wide guide."""
    import sax

    taper = cells.taper_n520(width2=width)
    (binding,) = dict(schematic_driven_cells(PDK))["taper"].get_metadata().models
    params = {param: taper.settings[key] for key, param in binding["params"].items()}
    forward = PDK.models[binding["name"]](wl=0.52, loss=0, **params)
    reverse = models.taper_n520(width1=width, width2=0.27, loss=0)
    expected = np.exp(2j * np.pi * mean * 10 / 0.52)
    for s in (forward, reverse):
        np.testing.assert_allclose(s["o1", "o2"], expected, atol=1e-6)
    chip = gf.Component()
    a = chip << taper
    b = chip << cells.straight(length=100, cross_section=tech.xs_n520(width=width))
    b.connect("o1", a.ports["o2"])
    chip.add_port("o1", port=a.ports["o1"])
    chip.add_port("o2", port=b.ports["o2"])
    circuit, _ = sax.circuit(chip.get_netlist(), models=PDK.models)
    t = circuit(wl=0.52)["o1", "o2"]
    np.testing.assert_allclose(
        t,
        expected * np.exp(2j * np.pi * neff * 100 / 0.52) * 10 ** (-5 * 110e-4 / 20),
        atol=1e-5,
    )


def test_visible_limits():
    """Mask widths and wavelengths independently, including in traced sweeps."""
    s = jax.jit(models.taper_n520)(
        wl=jnp.array([0.499, 0.5, 0.54, 0.541])[:, None],
        width2=jnp.array([0.35, 0.355, 0.36]),
    )
    expected = np.array(
        [[False] * 3, [True, False, True], [True, False, True], [False] * 3]
    )
    np.testing.assert_array_equal(np.isfinite(s["o1", "o2"]), expected)
    assert np.isnan(models.taper_n638(width2=0.27)["o1", "o2"])


@pytest.mark.parametrize("shape", ["rectangular", "elliptical"])
@pytest.mark.parametrize(
    ("band", "wl0", "loss", "bandwidth"),
    [
        ("n780", 0.78, 9.0, 0.064),
        ("n638", 0.638, 8.34, 0.043),
        ("n520", 0.52, 10.4, 0.028),
    ],
)
def test_grating_peak(shape, band, wl0, loss, bandwidth):
    """Grating couplers peak at the band with the foundry loss and 3 dB bandwidth."""
    wl = np.array([wl0 - bandwidth / 2, wl0, wl0 + bandwidth / 2])
    power = (
        np.abs(getattr(models, f"grating_coupler_{shape}_{band}")(wl=wl)["o1", "o2"])
        ** 2
    )
    np.testing.assert_allclose(power, 10 ** (-loss / 10) * np.array([0.5, 1, 0.5]))


@pytest.mark.parametrize(("band", "_wavelength", "wl0"), BANDS)
def test_mzi_simulates_and_interferes(band, _wavelength, wl0):
    """Layout netlists produce finite, passive, wavelength-dependent outputs."""
    import sax

    wl = jnp.linspace(wl0 - 0.01, wl0 + 0.01, 201)
    component = getattr(cells, f"mzi_{band}")(
        delta_length=30 if band == "n520" else 100
    )
    circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
    result = jax.block_until_ready(jax.jit(circuit)(wl=wl))
    assert {p for pair in result for p in pair} == {p.name for p in component.ports}
    cross = np.abs(np.asarray(result["o1", "o3"])) ** 2
    power = cross + np.abs(np.asarray(result["o1", "o2"])) ** 2
    assert np.all((power > 0.5) & (power <= 1.0))
    assert np.ptp(cross) > 0.3


@pytest.mark.parametrize("strategy", ["inout", "optical"])  # codespell:ignore inout
def test_model_ports_in_fresh_process(strategy):
    """Import SiN200 after upstream models have cached either port convention."""
    script = f"""
import numpy as np
import sax
import sax.models as sm
sax.set_port_naming_strategy({strategy!r})
for model in (sm.straight, sm.mmi1x2, sm.mmi2x2, sm.grating_coupler):
    model(wl=np.array([0.638]))
from cspdk.sin200 import PDK
for name, model in PDK.models.items():
    ports = {{p for pair in model(wl=np.array([0.638])) for p in pair}}
    if name == 'wire_corner':
        expected = {{'e1', 'e2'}}
    elif name.startswith(('mmi2x2', 'coupler')):
        expected = {{'o1', 'o2', 'o3', 'o4'}}
    elif name.startswith('mmi1x2'):
        expected = {{'o1', 'o2', 'o3'}}
    else:
        expected = {{'o1', 'o2'}}
    assert ports == expected, (name, ports)
assert sax.get_port_naming_strategy() == {strategy!r}
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


def test_tech_bands_match_models():
    """Model bend radii agree with the cross-section radii."""
    for band, _, _ in BANDS:
        xs = f"xs_{band}"
        assert models.BANDS[xs].radius == getattr(tech.Tech, f"radius_{band}")


@pytest.mark.parametrize(("band", "_wavelength", "wl0"), BANDS)
@pytest.mark.parametrize(
    ("cell", "kwargs"),
    [
        ("bend_euler", {}),
        ("bend_euler", {"angle": 180, "p": 0.3}),
        ("bend_euler", {"radius": 120, "p": 1.0}),
        ("bend_s", {}),
        ("bend_s", {"size": (40.0, 8.0)}),
    ],
)
def test_bend_model_length_matches_cell(band, _wavelength, wl0, cell, kwargs):
    """Bend models use the drawn cell's path length to within 1 nm."""
    xs = f"xs_{band}"
    length = getattr(cells, cell)(cross_section=xs, **kwargs).info["length"]
    model = PDK.models[cell](wl=wl0, cross_section=xs, **kwargs)["o1", "o2"]
    reference = models.straight(wl=wl0, length=length, cross_section=xs)["o1", "o2"]
    # phase per um of length at wl0 is 2 pi neff / wl0
    max_phase = 2 * np.pi * models.BANDS[xs].neff * 1e-3 / wl0
    assert abs(np.angle(model / reference)) <= max_phase


@pytest.mark.parametrize("shape", ["rectangular", "elliptical"])
@pytest.mark.parametrize(("band", "_wavelength", "wl"), BANDS)
def test_grating_template_response(shape, band, _wavelength, wl):
    """A full schematic template reproduces its alias, including under a JIT sweep."""
    name = f"grating_coupler_{shape}"
    alias = f"{name}_{band}"
    (entry,) = dict(schematic_driven_cells(PDK))[name].get_metadata().models
    settings = dict(PDK.cells[alias]().settings)
    assert entry["params"] == {key: key for key in settings}
    model = PDK.models[entry["name"]]
    expected = PDK.models[alias]()["o1", "o2"]
    np.testing.assert_allclose(model(wl=wl, **settings)["o1", "o2"], expected)
    circuit = gf.Component()
    grating = circuit << PDK.cells[alias]()
    circuit.add_ports(grating.ports)
    (instance,) = circuit.get_netlist()["instances"].values()
    np.testing.assert_allclose(
        model(wl=wl, **instance["settings"])["o1", "o2"], expected
    )
    for key in settings.keys() - {"cross_section"}:
        changed = settings | {key: settings[key] * 0.95}
        assert np.isnan(model(wl=wl, **changed)["o1", "o2"]).all(), key
    angle = settings["fiber_angle"]
    values = jax.jit(PDK.models[alias])(fiber_angle=jnp.array([angle, angle + 1]))[
        "o1", "o2"
    ]
    np.testing.assert_allclose(values[0], expected)
    assert np.isnan(values[1])
