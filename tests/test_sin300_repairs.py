"""Foundry geometry and circuit regressions for the SiN300 repair."""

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

from cspdk.sin300 import PDK, cells, models
from cspdk.sin300.cells import photodiodes
from cspdk.sin300.config import PATH

GDS = FOUNDRY / "sin300"


@pytest.fixture(autouse=True)
def activate_pdk():
    """Use SiN300 for every layout built in this module."""
    PDK.activate()


@pytest.mark.parametrize(
    ("name", "wavelength", "kind"),
    [
        ("mmi1x2", 1550, "2x1"),
        ("mmi1x2_nc", 1550, "2x1"),
        ("mmi1x2_no", 1310, "2x1"),
        ("mmi2x2", 1550, "2x2"),
        ("mmi2x2_nc", 1550, "2x2"),
        ("mmi2x2_no", 1310, "2x2"),
    ],
)
def test_mmi_matches_foundry(name, wavelength, kind):
    """Compare the complete nitride polygon, including tapers and port gaps."""
    reference, dbu = foundry_region(
        GDS / f"SiN300nm_{wavelength}nm_TE_STRIP_{kind}_MMI.gds", 203
    )
    component = getattr(cells, name)()
    assert component.kcl.dbu == dbu
    actual = component.get_region("NITRIDE").merged()
    for region in (actual, reference):
        region.move(-region.bbox().left, -region.bbox().bottom)
    assert (actual ^ reference).is_empty()


@pytest.mark.parametrize(
    ("name", "wavelength"),
    [
        ("grating_coupler_rectangular", 1550),
        ("grating_coupler_rectangular_nc", 1550),
        ("grating_coupler_rectangular_no", 1310),
    ],
)
@pytest.mark.parametrize(
    ("layer", "layer_name"), [(203, "NITRIDE"), (204, "NITRIDE_ETCH")]
)
def test_grating_matches_foundry(name, wavelength, layer, layer_name):
    """Slab, taper and trenches are the MPW #14 template grating, in place."""
    reference, dbu = foundry_region(
        GDS / f"SiN300nm_{wavelength}nm_TE_STRIP_Grating_Coupler.gds", layer
    )
    component = getattr(cells, name)()
    assert component.kcl.dbu == dbu
    assert (component.get_region(layer_name).merged() ^ reference).is_empty()


def test_oband_grating_defaults():
    """The generic cell follows the same template as the O-band alias."""
    nominal = cells.grating_coupler_rectangular_no()
    for xs in ("xs_no", gf.get_cross_section("xs_no")):
        grating = cells.grating_coupler_rectangular(cross_section=xs)
        assert grating.info["wavelength"] == 1.31
        assert grating.ports["o2"].icenter == nominal.ports["o2"].icenter
        for layer in nominal.layers:
            assert (grating.get_region(layer) ^ nominal.get_region(layer)).is_empty()

    # Even at the C-band width, an O-band taper needs the O-band teeth.
    xs = gf.get_cross_section("xs_no", width=1.2)
    grating = cells.grating_coupler_rectangular(cross_section=xs)
    assert grating.info["wavelength"] == 1.31
    assert grating.ports["o1"].width == xs.width
    assert (
        grating.get_region("NITRIDE_ETCH") ^ nominal.get_region("NITRIDE_ETCH")
    ).is_empty()
    array = cells.grating_coupler_array(cross_section=xs, n=2)
    assert {port.width for port in array.ports} == {xs.width}

    custom = cells.grating_coupler_rectangular(cross_section="xs_no", period=1.02)
    teeth = sorted(p.bbox().left for p in custom.get_region("NITRIDE_ETCH").each())
    assert teeth[1] - teeth[0] == custom.kcl.to_dbu(1.02)
    assert custom.info["wavelength"] == 1.31


@pytest.mark.parametrize(
    ("name", "wavelength"), [("bend_circular_nc", 1550), ("bend_circular_no", 1310)]
)
def test_circular_bend_matches_foundry(name, wavelength):
    """The circular bends are the MPW #14 template 90 degree bends, in place."""
    reference, _ = foundry_region(
        GDS / f"SiN300nm_{wavelength}nm_TE_STRIP_90_Degree_Bend.gds", 203
    )
    component = getattr(cells, name)()
    assert (component.get_region("NITRIDE").merged() ^ reference).is_empty()
    radius = component.info["radius"]
    assert component.ports["o2"].center == pytest.approx((radius, radius))


@pytest.mark.parametrize(("radius", "angle"), [(10.0, 1.0), (10.0, 0.5), (80.0, -1.0)])
def test_small_circular_bend(radius, angle):
    """Arcs too short for one 14.4 um/deg segment still get two points."""
    component = cells.bend_circular(radius=radius, angle=angle)
    assert component.get_region("NITRIDE").area() > 0
    assert component.info["length"] == pytest.approx(abs(radius * angle) * np.pi / 180)


def test_grating_legacy_positional_order():
    """The first five positional arguments keep their pre-MPW #14 meaning."""
    positional = cells.grating_coupler_rectangular(0.964, 30, 200.0, 1.31, "xs_no")
    keyword = cells.grating_coupler_rectangular(
        period=0.964,
        n_periods=30,
        length_taper=200.0,
        wavelength=1.31,
        cross_section="xs_no",
    )
    assert positional is keyword


def test_grating_rejects_narrow_ridge():
    """The unetched ridge between trenches, period * (1 - fill_factor), is >= 0.25 um."""
    cells.grating_coupler_rectangular(fill_factor=0.8)  # 0.264 um ridge
    with pytest.raises(ValueError):
        cells.grating_coupler_rectangular(fill_factor=0.85)  # 0.198 um ridge


def test_grating_teeth_fit_slab():
    """A fixed-length slab may end flush with the last trench."""
    grating = cells.grating_coupler_rectangular_nc
    c = grating(n_periods=2, length_grating=2.322)
    assert (
        c.get_region("NITRIDE").bbox().right
        == c.get_region("NITRIDE_ETCH").bbox().right
    )
    with pytest.raises(ValueError, match="length_grating"):
        grating(n_periods=2, length_grating=2.321)


@pytest.mark.parametrize(
    "name", ["bend_circular", "bend_circular_nc", "bend_circular_no"]
)
@pytest.mark.parametrize("kwargs", [{}, {"radius": 120.0, "angle": 45.0}])
def test_circular_bend_model_length(name, kwargs):
    """The bend model uses the drawn arc length."""
    component = getattr(cells, name)(**kwargs)
    wl = 1.31 if name.endswith("_no") else 1.55
    model = PDK.models[name](wl=wl, loss=0.03, **kwargs)["o1", "o2"]
    xs = "xs_no" if name.endswith("_no") else "xs_nc"
    reference = models.straight(
        wl=wl, length=component.info["length"], loss=0.03, cross_section=xs
    )
    np.testing.assert_allclose(model, reference["o1", "o2"], rtol=1e-6)


@pytest.mark.parametrize(
    "band,wl0,radius,db90", [("nc", 1.55, 80, 0.023308), ("no", 1.31, 60, 0.013785)]
)
@pytest.mark.parametrize("angle", [90, -45, 180])
def test_circular_bend_cutback(band, wl0, radius, db90, angle):
    """MPW 14 slopes apply once per quarter turn, regardless of direction."""
    name = f"bend_circular_{band}"
    length = getattr(cells, name)(angle=angle).info["length"]
    wl = jnp.array([wl0 - 0.005, wl0, wl0 + 0.005])
    phase = models.straight(wl=wl, length=length, cross_section=f"xs_{band}")[
        "o1", "o2"
    ]
    bend = PDK.models[name]
    result = jax.jit(bend)(wl=wl, angle=angle)["o1", "o2"]
    np.testing.assert_allclose(-10 * np.log10(abs(result) ** 2), db90 * abs(angle) / 90)
    np.testing.assert_allclose(result / abs(result), phase)
    np.testing.assert_allclose(bend(wl=wl, angle=angle, loss=0)["o1", "o2"], phase)
    generic = models.bend_circular(
        wl=wl, radius=radius, angle=angle, cross_section=f"xs_{band}"
    )
    np.testing.assert_allclose(generic["o2", "o1"], result)


def test_heater_matches_foundry():
    """The heater defaults are the MPW #14 template Heater cell, in place."""
    component = cells.heater()
    for layer, name in ((39, "HEATER"), (41, "PAD")):
        reference, _ = foundry_region(GDS / "Heater.gds", layer)
        assert (component.get_region(name).merged() ^ reference).is_empty()
    pads = list(foundry_region(GDS / "Heater.gds", 41)[0].each())
    for port in component.ports:
        point = kdb.DPoint(port.center[0], port.center[1] - 1).to_itype(0.001)
        assert any(p.inside(point) for p in pads)


def test_heater_parameters():
    """Length moves the right pad and width sets the filament itself."""
    component = cells.heater(length=300, width=2.0)
    assert component.ports["e2"].center[0] == pytest.approx(260)
    assert _filament_width(component, 300) == pytest.approx(2.0)
    assert _filament_width(cells.heater(), 200) == pytest.approx(0.9)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0.5},
        {"lead_width": 0.5},
        {"length": 100},  # the two pads would merge, shorting e1 and e2
        {"length": 184},  # 4 um between the pads, below the 5 um GDS 41 gap
    ],
)
def test_heater_rejects_rule_violations(kwargs):
    """Filament and lead widths below 0.6 um and pads closer than 5 um raise."""
    with pytest.raises(ValueError):
        cells.heater(**kwargs)


def test_heater_minimum_pad_gap():
    """Pads exactly 5 um apart are allowed and stay separate."""
    component = cells.heater(length=185)
    assert len(list(component.get_region("PAD").merged().each())) == 2


def _filament_width(component, length):
    """Height of the HEATER layer in a 2 um slice at mid-filament, in um."""
    x = round(length / 2 / 0.001)
    middle = kdb.Region(kdb.Box(x - 1000, -100_000, x + 1000, 100_000))
    return (component.get_region("HEATER") & middle).bbox().height() * 0.001


@pytest.mark.parametrize("name", sorted(PDK.models))
@pytest.mark.parametrize("wl", [1.55, np.linspace(1.28, 1.58, 7)])
def test_registered_models_evaluate(name, wl):
    """Every advertised model supports scalar and swept wavelengths under JIT."""
    result = jax.jit(PDK.models[name])(wl=wl)
    for ports, value in result.items():
        assert isinstance(ports, tuple) and len(ports) == 2
        assert all(p.startswith("e" if name == "wire_corner" else "o") for p in ports)
        assert np.shape(value) == np.shape(wl)
        assert np.isfinite(value).all()


@pytest.mark.parametrize("inputs,outputs", [(1, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("convention", ["input_output", "zero_based", "one_based"])
def test_optical_model_cached_port_names(inputs, outputs, convention):
    """Normalize cached keys while preserving each S-parameter's port assignment."""
    count = inputs + outputs
    if convention == "input_output":
        names = [f"in{i}" for i in range(inputs)] + [
            f"out{i}" for i in reversed(range(outputs))
        ]
    else:
        start = 0 if convention == "zero_based" else 1
        names = [f"o{i}" for i in range(start, start + count)]

    @jax.jit
    def cached_model(wl):
        return {
            (p, q): (i * count + j + 1) * jnp.ones_like(wl)
            for i, p in enumerate(names)
            for j, q in enumerate(names)
        }

    wl = jnp.array([1.54, 1.55])
    cached_model(wl)  # Populate the upstream cache before wrapping it.
    result = jax.jit(models._optical_model(cached_model, inputs, outputs))(wl)
    assert {p for pair in result for p in pair} == {
        f"o{i}" for i in range(1, count + 1)
    }
    for i in range(count):
        for j in range(count):
            np.testing.assert_array_equal(
                result[f"o{i + 1}", f"o{j + 1}"], (i * count + j + 1) * np.ones(2)
            )


@pytest.mark.parametrize("strategy", ["inout", "optical"])  # codespell:ignore inout
def test_model_ports_in_fresh_process(strategy):
    """Import SiN300 after upstream models have cached either port convention."""
    script = f"""
import numpy as np
import sax
import sax.models as sm
sax.set_port_naming_strategy({strategy!r})
for model in (sm.straight, sm.mmi1x2, sm.mmi2x2, sm.grating_coupler):
    model(wl=np.array([1.55]))
from cspdk.sin300 import PDK, cells
for name, model in PDK.models.items():
    ports = {{p for pair in model(wl=np.array([1.55])) for p in pair}}
    if name == 'wire_corner':
        expected = {{'e1', 'e2'}}
    elif name.startswith(('mmi2x2', 'coupler', 'crossing')):
        expected = {{'o1', 'o2', 'o3', 'o4'}}
    elif name.startswith('mmi1x2'):
        expected = {{'o1', 'o2', 'o3'}}
    else:
        expected = {{'o1', 'o2'}}
    assert ports == expected, (name, ports)
PDK.activate()
for band, wl0 in [('nc', 1.55), ('no', 1.31)]:
    component = getattr(cells, f'mzi_{{band}}')(delta_length=100)
    circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
    result = circuit(wl=np.linspace(wl0 - 0.03, wl0 + 0.03, 121))
    assert {{p for pair in result for p in pair}} == {{p.name for p in component.ports}}
    assert all(np.isfinite(value).all() for value in result.values())
    assert np.ptp(np.abs(result['o1', 'o3']) ** 2) > 0.3
assert sax.get_port_naming_strategy() == {strategy!r}
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_model_registry():
    """Keep band aliases discoverable without exposing unimplemented stubs."""
    for prefix in ("straight", "taper", "bend_euler", "mmi1x2", "mmi2x2", "coupler"):
        for band in ("nc", "no"):
            name = f"{prefix}_{band}"
            assert PDK.models[name] is getattr(models, name)
    assert not {"heater", "coupler_straight", "coupler_symmetric"} & PDK.models.keys()


@pytest.mark.parametrize(
    "band,wl0,neff,ng", [("nc", 1.55, 1.5978, 1.9680), ("no", 1.31, 1.6337, 2.0292)]
)
def test_waveguide_phase_and_loss(band, wl0, neff, ng):
    """Check the centre phase, group index from phase slope and propagation loss."""
    length, loss = 123.0, 20.0
    delta = 1e-6
    wl = np.array([wl0 - delta, wl0, wl0 + delta])
    expected = 10 ** (-loss * length * 1e-4 / 20) * np.exp(
        2j * np.pi * neff * length / wl0
    )
    for prefix in ("straight", "taper"):
        result = getattr(models, f"{prefix}_{band}")(wl=wl, length=length, loss=loss)
        low, centre, high = result["o1", "o2"]
        np.testing.assert_allclose(centre, expected, atol=1e-10)
        slope = np.angle(high / low) / (2 * delta)
        assert -slope * wl0**2 / (2 * np.pi * length) == pytest.approx(ng, rel=1e-7)


@pytest.mark.parametrize(
    "band,angle,wl_nm,pair_db",
    [
        ("nc", 19, [1530, 1550, 1570, 1600], [24.5, 21.4, 20.4, 21.4]),
        ("nc", 20, [1530, 1550, 1570, 1600], [24.8, 23.1, 23.6, 28.3]),
        ("no", 7, [1260, 1280, 1310, 1330], [26.9, 23.1, 22.0, 26.1]),
        ("no", 8, [1260, 1280, 1310, 1330], [26.9, 23.4, 23.1, 28.3]),
        ("no", 9, [1260, 1280, 1310, 1330], [19.6, 18.3, 21.9, 29.9]),
        ("no", 10, [1260, 1280, 1310, 1330], [18.0, 17.8, 24.4, 35.1]),
        ("no", 11, [1260, 1280, 1310, 1330], [16.8, 18.7, 28.9, 40.3]),
    ],
)
def test_rectangular_grating_pair(band, angle, wl_nm, pair_db):
    """Compare two cascaded gratings with the MPW 14 link traces on pp. 6 and 12."""
    model = PDK.models[f"grating_coupler_rectangular_{band}"]
    s = jax.jit(model)(wl=jnp.array(wl_nm) / 1000, fiber_angle=float(angle))
    power = abs(s["o2", "o1"] * s["o1", "o2"]) ** 2
    np.testing.assert_allclose(-10 * np.log10(power), pair_db, atol=0.7)


@pytest.mark.parametrize("band,angle", [("nc", 20), ("no", 7)])
def test_rectangular_grating_alignment(band, angle):
    """Both the fibre metadata and the netlist use the band's nominal angle."""
    name = f"grating_coupler_rectangular_{band}"
    component = getattr(cells, name)()
    assert component.info["fiber_angle"] == component.settings["fiber_angle"] == angle
    wl = component.info["wavelength"]
    expected = models.grating_coupler_rectangular(wl, f"xs_{band}", fiber_angle=angle)
    actual = models.grating_coupler_rectangular(wl, f"xs_{band}")
    np.testing.assert_allclose(actual["o1", "o2"], expected["o1", "o2"])
    np.testing.assert_allclose(PDK.models[name]()["o1", "o2"], expected["o1", "o2"])


@pytest.mark.parametrize("band,wl0", [("nc", 1.55), ("no", 1.31)])
def test_grating_peak(band, wl0):
    """The elliptical estimate and explicit rectangular overrides keep SAX units."""
    wl = np.array([wl0 - 0.0175, wl0, wl0 + 0.0175])
    elliptical = PDK.models[f"grating_coupler_elliptical_{band}"](wl=wl)
    rectangular = PDK.models[f"grating_coupler_rectangular_{band}"](
        wl=wl, wl0=wl0, loss=6, bandwidth=0.035
    )
    for s in (
        elliptical,
        rectangular,
        models.grating_coupler_elliptical(wl, cross_section=f"xs_{band}"),
    ):
        np.testing.assert_allclose(
            abs(s["o1", "o2"]) ** 2, 10 ** (-6 / 10) * np.array([0.5, 1, 0.5])
        )


@pytest.mark.parametrize("band,wl0", [("nc", 1.55), ("no", 1.31)])
def test_mzi_simulates_and_interferes(band, wl0):
    """Real layout netlists produce finite, passive, wavelength-dependent outputs."""
    import sax

    wl = jnp.linspace(wl0 - 0.03, wl0 + 0.03, 121)
    component = getattr(cells, f"mzi_{band}")(delta_length=100)
    circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
    result = jax.block_until_ready(circuit(wl=wl))
    assert {p for pair in result for p in pair} == {p.name for p in component.ports}
    cross = np.abs(np.asarray(result["o1", "o3"])) ** 2
    power = cross + np.abs(np.asarray(result["o1", "o2"])) ** 2
    assert np.all((power > 0.5) & (power <= 1.0))
    assert np.ptp(cross) > 0.3


@pytest.mark.parametrize(
    "cross_section,layer,width",
    [("metal_routing", "PAD", 10.0), ("heater_metal_sin300", "HEATER", 4.0)],
)
def test_electrical_straight(cross_section, layer, width):
    """Metal wires have two unique electrical ports and no extra heater strip."""
    component = cells.straight(length=20, cross_section=cross_section)
    assert {p.name for p in component.ports} == {"e1", "e2"}
    assert len(component.ports) == 2
    for port in component.ports:
        assert port.port_type == "electrical"
        assert port.layer == gf.get_layer(layer)
        assert port.width == width
    assert set(component.layers) == {gf.get_layer_tuple(layer)}
    region = component.get_region(layer).merged()
    assert region.count() == 1
    assert region.area() * component.kcl.dbu**2 == pytest.approx(20 * width)


@pytest.mark.parametrize(
    "cross_section,layer", [("metal_routing", "PAD"), ("heater_metal_sin300", "HEATER")]
)
@pytest.mark.parametrize("bundle", [False, True])
def test_electrical_routing(cross_section, layer, bundle):
    """Single and bundled routes connect endpoints on only the intended metal."""
    component = gf.Component()
    starts, ends = [], []
    for index in range(2 if bundle else 1):
        start = component << cells.straight(length=20, cross_section=cross_section)
        end = component << cells.straight(length=20, cross_section=cross_section)
        start.dmove((0, 50 * index))
        end.dmove((200, 100 + 50 * index))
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
    for start, end in zip(starts, ends, strict=True):
        assert any(
            polygon.inside(kdb.DPoint(*start.center).to_itype(component.kcl.dbu))
            and polygon.inside(kdb.DPoint(*end.center).to_itype(component.kcl.dbu))
            for polygon in connected
        )


@pytest.mark.parametrize("xs", ["xs_nc", "xs_no"])
def test_taper_width_follows_cross_section(xs):
    """Without width1, a taper starts at its cross-section's width."""
    PDK.activate()
    width = gf.get_cross_section(xs).width
    component = cells.taper(cross_section=xs, width2=1.0)
    assert component.ports["o1"].width == pytest.approx(width)
    assert component.ports["o2"].width == pytest.approx(1.0)


def test_layer_stack_nitride_minus_etch():
    """GDS 204 is a dark-field etch: it removes nitride instead of adding it."""
    from cspdk.sin300.tech import LAYER_STACK

    PDK.activate()
    assert "nitride_etch" not in LAYER_STACK.layers
    component = cells.grating_coupler_rectangular_nc()
    nitride = LAYER_STACK.layers["nitride"].layer.get_shapes(component).merged()
    expected = component.get_region("NITRIDE") - component.get_region("NITRIDE_ETCH")
    assert (nitride ^ expected).is_empty()
    assert nitride.area() < component.get_region("NITRIDE").area()


################
# Photodiodes (MPW #14 template)
################

TEMPLATE = (
    PATH.module.parent.parent
    / "references"
    / "december-2026"
    / "CORNERSTONE-Silicon-Nitride-MPW-14-GDS-Template.gds"
)
PHOTODIODES = {
    "SiN300_PD_FCI300B1_Plain": "photodiode",
    "SiN300_PD_FCI300B1_Integrated": "photodiode_integrated",
}


def test_photodiode_exports():
    """The public cell names and the PDK resolve to the same factories."""
    for name in PHOTODIODES.values():
        assert PDK.cells[name] is getattr(cells, name) is getattr(photodiodes, name)


def _template_regions(cell_name):
    layout = kdb.Layout()
    layout.read(str(TEMPLATE))
    cell = layout.cell(cell_name)
    regions = {}
    for index in layout.layer_indexes():
        region = kdb.Region(cell.begin_shapes_rec(index)).merged()
        if not region.is_empty():
            info = layout.get_info(index)
            regions[(info.layer, info.datatype)] = region
    return regions


@pytest.mark.parametrize("template_cell,name", sorted(PHOTODIODES.items()))
def test_photodiode_matches_template(template_cell, name):
    """Every layer of the cell is the MPW #14 template cell, in place."""
    component = getattr(cells, name)()
    expected = _template_regions(template_cell)
    assert set(component.layers) == set(expected)
    for (layer, datatype), region in expected.items():
        actual = component.get_region((layer, datatype)).merged()
        assert (actual ^ region).is_empty(), (layer, datatype)


@pytest.mark.parametrize("template_cell,name", sorted(PHOTODIODES.items()))
def test_photodiode_pad_ports(template_cell, name):
    """e1 (cathode, top) and e2 (anode, bottom) span the outer edge of a pad."""
    component = getattr(cells, name)()
    pads = list(_template_regions(template_cell)[(41, 0)].each())
    assert component.ports["e1"].center[1] > component.ports["e2"].center[1]
    for port in component.ports.filter(port_type="electrical"):
        assert port.layer == gf.get_layer("PAD")
        x, y = port.center
        dy = 1 if port.orientation == 90 else -1
        inside = kdb.DPoint(x, y - dy).to_itype(0.001)
        outside = kdb.DPoint(x, y + dy).to_itype(0.001)
        (pad,) = (p for p in pads if p.inside(inside))
        assert not pad.inside(outside)
        assert pad.bbox().width() * 0.001 == pytest.approx(port.width)


def test_photodiode_integrated_waveguide_port():
    """o1 is the xs_nc waveguide end at the east edge of the exclusion zone."""
    component = cells.photodiode_integrated()
    o1 = component.ports["o1"]
    assert o1.center == (537, 0)
    assert o1.orientation == 0
    assert o1.width == pytest.approx(gf.get_cross_section("xs_nc").width)
    nitride = _template_regions("SiN300_PD_FCI300B1_Integrated")[(203, 0)]
    end = nitride.edges().interacting(kdb.Region(kdb.Box(536_999, -1, 537_001, 1)))
    assert [e.length() * 0.001 for e in end] == [pytest.approx(o1.width)]


def test_photodiode_layers_registered():
    """The PD information layers are in the layer map and the layer views."""
    from cspdk.sin300.tech import LAYER, LAYER_VIEWS

    for name, layer in (
        ("PD_AREA", (140, 1)),
        ("PD_ACTIVE", (147, 1)),
        ("PD_EXCLUSION", (150, 1)),
    ):
        assert gf.get_layer_tuple(getattr(LAYER, name)) == layer
        assert name in LAYER_VIEWS.layer_views


def test_lyp_lists_every_layer_view():
    """The KLayout layer properties (loaded by tech.lyt) match layers.yaml."""
    from cspdk.sin300.tech import LAYER_VIEWS

    lyp = (PATH.klayout / "layers.lyp").read_text()
    for name, view in LAYER_VIEWS.layer_views.items():
        layer, datatype = view.layer
        assert f"<source>{layer}/{datatype}@1</source>" in lyp
        label = f"{name} {layer}/{datatype}" if view.layer_in_name else name
        assert f"<name>{label}</name>" in lyp
