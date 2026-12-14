"""Foundry geometry, layer stack, routing and circuit regressions for Ge-on-Si."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import gdsfactory as gf
import jax
import klayout.db as kdb
import numpy as np
import pytest
import sax
from _foundry import FOUNDRY, foundry_region
from _schematic_checks import schematic_driven_cells

from cspdk.ge_on_si import PDK, cells, models, tech

GDS = FOUNDRY / "ge_on_si"

TEMPLATE = (
    pathlib.Path(__file__).parent.parent
    / "references"
    / "CORNERSTONE-GDSII-Template_All-Platforms_Jan_2024-1.gds"
)


@pytest.fixture(autouse=True)
def activate_pdk():
    """Use Ge-on-Si for every layout built in this module."""
    PDK.activate()


def _at_origin(region):
    return region.moved(-region.bbox().left, -region.bbox().bottom)


def test_straight_matches_foundry():
    """The 200 um rib waveguide is identical to the foundry cell."""
    reference, dbu = foundry_region(GDS / "Ge_on_Si_3800nm_TE_RIB_Waveguide.gds", 303)
    component = cells.straight(length=200)
    assert component.kcl.dbu == dbu
    actual = component.get_region("WG").merged()
    assert (_at_origin(actual) ^ _at_origin(reference)).is_empty()


def test_bend_circular_matches_foundry():
    """Both edges follow the tangent polygon in the foundry mask exactly."""
    reference, dbu = foundry_region(
        GDS / "Ge_on_Si_3800nm_TE_RIB_90_Degree_Bend.gds", 303
    )
    component = cells.bend_circular()
    assert component.kcl.dbu == dbu
    # The foundry bend starts heading north at the origin; rotate 180 deg.
    actual = component.get_region("WG").merged().transformed(kdb.Trans.R180)
    xor = _at_origin(actual) ^ _at_origin(reference)
    assert xor.is_empty()
    euler = cells.bend_euler().get_region("WG").merged().transformed(kdb.Trans.R180)
    assert (_at_origin(euler) ^ _at_origin(reference)).area() * dbu**2 > 1000


def test_clockwise_bend():
    """The clockwise mask mirrors the counterclockwise arc at a custom radius."""
    left = cells.bend_circular(radius=425, width=3.6)
    right = cells.bend_circular(radius=425, width=3.6, angle=-90)
    assert right.ports["o2"].center == (425, -425)
    assert right.ports["o2"].width == 3.6
    assert right.info["length"] == pytest.approx(425 * np.pi / 2, abs=0.001)
    mirrored = left.get_region("WG").transformed(kdb.Trans.M0)
    assert (mirrored ^ right.get_region("WG")).is_empty()


@pytest.mark.parametrize("name", ["bend_circular", "bend_euler"])
def test_bend_requires_distinct_ports(name):
    """Reject empty and full turns in the layout and in a traced angle sweep."""
    invalid = [0, 360, -360, 720]
    for angle in invalid:
        with pytest.raises(ValueError, match="angle"):
            PDK.cells[name](angle=angle)
    angles = np.array([-90, 90, *invalid, np.inf, np.nan])
    field = jax.jit(PDK.models[name])(angle=angles)["o1", "o2"]
    assert np.isfinite(field[0])
    np.testing.assert_allclose(field[0], field[1])
    assert np.isnan(field[2:]).all()


def test_die_matches_template():
    """The die outline and bleed strips match the foundry Ge-on-Si template cell."""
    component = cells.die()
    for layer, name in [(99, "FLOORPLAN"), (98, "BLEED")]:
        reference, _ = foundry_region(
            TEMPLATE, layer, "Cell0_Ge_on_Si_Institution_Name"
        )
        assert not reference.is_empty()
        actual = component.get_region(name).merged()
        assert (actual ^ reference).is_empty(), name


def test_bend_s_default_respects_min_radius():
    """The default S-bend stays above the 300 um minimum radius."""
    component = cells.bend_s()
    assert component.info["min_bend_radius"] >= tech.TECH.radius_rib


@pytest.mark.parametrize("router", ["route_single", "route_bundle"])
def test_routes_use_foundry_bend_without_noop_tapers(router):
    """Routing places the circular foundry bend and no 3.2 -> 3.2 um tapers."""
    component = gf.Component()
    starts, ends = [], []
    for index in range(1 if router == "route_single" else 2):
        start = component << cells.straight(length=10)
        end = component << cells.straight(length=10)
        start.dmove((0, 20 * index))
        end.dmove((2500, 1500 + 20 * index))
        starts.append(start.ports["o2"])
        ends.append(end.ports["o1"])
    if router == "route_single":
        PDK.routing_strategies[router](component, starts[0], ends[0])
    else:
        PDK.routing_strategies[router](component, starts, ends)
    names = [inst.cell.name for inst in component.insts]
    assert sum(name.startswith("bend_circular") for name in names) == 2 * len(starts)
    assert not [name for name in names if "taper" in name or "euler" in name]


def test_layer_stack_trenches():
    """The 1.8 um etch only hits 20 um trenches around 303 (plus 304/100)."""
    length = 50.0
    component = cells.straight(length=length)
    levels = tech.LAYER_STACK.layers
    area = {
        name: level.layer.get_shapes(component).area() * component.kcl.dbu**2
        for name, level in levels.items()
    }
    assert area["core"] == pytest.approx(3.2 * length)
    assert area["slab"] == pytest.approx((length + 40) * (3.2 + 40) - 3.2 * length)
    assert area["field"] == 0
    assert levels["core"].thickness == pytest.approx(3.0)
    assert levels["slab"].thickness == pytest.approx(1.2)

    with_etch = gf.Component()
    with_etch << component
    with_etch.add_polygon([(10, -1.6), (20, -1.6), (20, 1.6), (10, 1.6)], layer="WG_DF")
    core = levels["core"].layer.get_shapes(with_etch).area() * component.kcl.dbu**2
    assert core == pytest.approx(3.2 * (length - 10))

    die = cells.die()
    field = levels["field"].layer.get_shapes(die).area() * die.kcl.dbu**2
    assert field == pytest.approx(11470 * 15450)


def test_registered_models():
    """Every advertised cell model is registered."""
    assert set(PDK.models) == {
        "straight",
        "bend_euler",
        "bend_circular",
        "bend_s",
        "taper",
        "edge_coupler",
        "ysplitter",
        "coupler",
    }


@pytest.mark.parametrize(
    "width,overlap", [(10, 0.530734), (10.5, 0.532668), (11, 0.533247)]
)
def test_edge_coupler_through(width, overlap):
    """Two experimental facets enclose a rib with no broken optical connections."""
    c = gf.Component()
    rib = c << cells.straight(length=2000)
    for port in ("o1", "o2"):
        edge = c << cells.edge_coupler(
            taper_length=400, facet_width=width, facet_length=60
        )
        edge.connect("o1", rib.ports[port])
        c.add_port(port, port=edge.ports["o2"])
        assert c.ports[port].width == width
    assert c.xsize == 2920
    assert c.get_region("WG").merged().count() == 1
    circuit, _ = sax.circuit(c.get_netlist(recursive=True), models=PDK.models)
    transmission = circuit(wl=3.8)["o1", "o2"]
    propagation = 10 ** (-models.LOSS_DB_CM * c.xsize * 1e-4 / 10)
    assert float(abs(transmission) ** 2) == pytest.approx(overlap**2 * propagation)


@pytest.mark.parametrize(
    "kwargs", [{"taper_length": 0}, {"facet_width": 11.1}, {"facet_length": 34}]
)
def test_edge_coupler_invalid_dimensions(kwargs):
    """The layout and model both reject a tip outside the supported geometry."""
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        cells.edge_coupler(**kwargs)
    assert np.isnan(models.edge_coupler(**kwargs)["o1", "o2"])


def test_edge_coupler_phase_and_overlap():
    """The interpolated taper and facet indices apply over distinct lengths."""
    taper_length = 400.0
    lengths = np.array([34.0, 35.0, 60.0])
    result = jax.jit(models.edge_coupler)(
        facet_width=10.25, taper_length=taper_length, facet_length=lengths, loss=0
    )
    overlap = (0.530734 + 0.532668) / 2
    taper_index = (3.977038 + 3.977622) / 2
    facet_index = (3.985351 + 3.985740) / 2
    path = taper_length * taper_index + lengths[1:] * facet_index
    expected = np.sqrt(overlap) * np.exp(2j * np.pi * path / 3.8)
    for transmission in result.values():
        assert np.isnan(transmission[0])
        np.testing.assert_allclose(transmission[1:], expected, atol=1e-9)


@pytest.mark.parametrize("name", sorted(PDK.models))
@pytest.mark.parametrize("wl", [3.8, np.linspace(3.7, 3.9, 5)])
def test_registered_models_evaluate(name, wl):
    """Every model supports scalar and swept wavelengths under JIT."""
    result = jax.jit(PDK.models[name])(wl=wl)
    assert all((b, a) in result for a, b in result)
    expected = {p.name for p in PDK.cells[name]().ports}
    assert {p for pair in result for p in pair} == expected
    for value in result.values():
        assert np.shape(value) == np.shape(wl)
        assert np.isfinite(value).all()


@pytest.mark.parametrize("model", [models.coupler, models.ysplitter])
def test_splitter_spectral_limits(model):
    """Reject extrapolation per wavelength without invalidating a whole sweep."""
    wl = np.array([3.67, 3.68, 3.8, 3.92, 3.93])
    for value in jax.jit(model)(wl=wl).values():
        np.testing.assert_array_equal(
            np.isnan(value), [True, False, False, False, True]
        )


@pytest.mark.parametrize("model", [models.coupler, models.ysplitter])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_splitter_table_endpoints(model, dtype):
    """Accept rounded endpoints but reject the adjacent out-of-range values."""
    wl = np.array([3.68, 3.68, 3.92, 3.92], dtype=dtype)
    gap = np.array([0.7, 0.7, 1.0, 1.0], dtype=dtype)
    gap[0] = np.nextafter(gap[0], dtype(0))
    wl[-1] = np.nextafter(wl[-1], dtype(4))
    result = jax.jit(model)(wl=wl, gap=gap)
    expected = model(wl=np.array([3.68, 3.92]), gap=np.array([0.7, 1.0]))
    for pair, value in result.items():
        np.testing.assert_array_equal(np.isnan(value), [True, False, False, True])
        np.testing.assert_allclose(value[1:3], expected[pair])


@pytest.mark.parametrize("name", ["straight", "bend_circular", "bend_euler", "bend_s"])
def test_rib_width_sweep(name):
    """Only the simulated width has a propagation constant, in either direction."""
    model = PDK.models[name]
    wl = np.array([3.75, 3.8, 3.85])
    result = jax.jit(model)(wl=wl, width=np.array([3.1, 3.2, 3.3]))
    default = model(width=None)
    for pair, value in result.items():
        np.testing.assert_array_equal(np.isnan(value), [True, False, True])
        np.testing.assert_allclose(value[1], default[pair])


@pytest.mark.parametrize(
    "cell,kwargs",
    [
        (cells.straight, {"width": 3.6}),
        (cells.bend_circular, {"width": 3.6}),
        (cells.bend_euler, {"width": 3.6}),
        (cells.bend_s, {"width": 3.6}),
        # The S-bend netlist can carry a custom cross-section name and width=None.
        (cells.bend_s, {"cross_section": tech.xs_rib(width=3.6)}),
        (
            cells.bend_circular,
            {"cross_section": {"cross_section": "xs_rib", "settings": {"width": 3.6}}},
        ),
    ],
)
def test_unsupported_rib_netlist(cell, kwargs):
    """SAX must see the layout override even when the model defaults are valid."""
    component = gf.Component()
    ref = component << cell(**kwargs)
    assert ref.ports["o1"].width == 3.6
    symbol = dict(schematic_driven_cells(PDK))[cell.__name__].get_schematic()
    binding = symbol.info["models"][0]
    params = {param: ref.cell.settings[key] for key, param in binding["params"].items()}
    assert np.isnan(PDK.models[binding["name"]](**params)["o1", "o2"])
    component.add_ports(ref.ports)
    circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
    assert np.isnan(circuit(wl=3.8)["o1", "o2"])


def test_straight_phase_and_loss():
    """Straight uses the solved index and the assumed rib loss at 3.8 um."""
    length = 1234.0
    result = models.straight(wl=3.8, length=length)
    expected = 10 ** (-models.LOSS_DB_CM * length * 1e-4 / 20) * np.exp(
        2j * np.pi * models.NEFF * length / 3.8
    )
    np.testing.assert_allclose(result["o1", "o2"], expected, atol=1e-10)
    assert models.LOSS_DB_CM <= 5
    # femwell solve of the foundry rib, see the models module docstring.
    assert models.NEFF == pytest.approx(3.953, abs=1e-3)
    assert models.NG == pytest.approx(4.144, abs=1e-3)


@pytest.mark.parametrize(
    "cell,kwargs",
    [
        ("bend_circular", {}),
        ("bend_circular", {"radius": 400, "angle": 180}),
        ("bend_euler", {}),
        ("bend_euler", {"radius": 350, "p": 0.3}),
        ("bend_s", {}),
        ("bend_s", {"size": (150.0, 10.0)}),
        ("taper", {"length": 25.0}),
    ],
)
def test_model_length_matches_cell(cell, kwargs):
    """Models derive the same centre-line length the cell reports."""
    component = getattr(cells, cell)(**kwargs)
    wl = np.array([3.75, 3.8, 3.85])
    np.testing.assert_allclose(
        PDK.models[cell](wl=wl, **kwargs)["o1", "o2"],
        models.straight(wl=wl, length=component.info["length"])["o1", "o2"],
        atol=5e-3,  # info["length"] is rounded to 1 nm
    )


def test_routed_circuit():
    """A routed straight -> bend -> straight netlist simulates with SAX."""
    component = gf.Component()
    start = component << cells.straight(length=20)
    end = component << cells.straight(length=20)
    end.drotate(90)
    end.dmove((800, 700))
    PDK.routing_strategies["route_single"](
        component, start.ports["o2"], end.ports["o1"]
    )
    component.add_port("o1", port=start.ports["o1"])
    component.add_port("o2", port=end.ports["o2"])
    netlist = component.get_netlist()
    assert any(
        inst["component"] == "bend_circular" for inst in netlist["instances"].values()
    )
    total = sum(inst.cell.info["length"] for inst in component.insts)
    circuit, _ = sax.circuit(netlist, models=PDK.models)
    wl = np.linspace(3.75, 3.85, 11)
    result = jax.jit(circuit)(wl=wl)
    np.testing.assert_allclose(
        result["o1", "o2"],
        models.straight(wl=wl, length=total)["o1", "o2"],
        atol=5e-3,  # info["length"] is rounded to 1 nm
    )


@pytest.mark.parametrize("strategy", ["inout", "optical"])  # codespell:ignore inout
def test_model_ports_in_fresh_process(strategy):
    """Import Ge-on-Si after upstream models have cached either port convention."""
    script = f"""
import numpy as np
import sax
import sax.models as sm
sax.set_port_naming_strategy({strategy!r})
sm.straight(wl=np.array([3.8]))
from cspdk.ge_on_si import PDK
PDK.activate()
for name, model in PDK.models.items():
    ports = {{p for pair in model(wl=np.array([3.8])) for p in pair}}
    expected = {{p.name for p in PDK.cells[name]().ports}}
    assert ports == expected, (name, ports)
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


@pytest.mark.parametrize("radius", [None, 425.0])
@pytest.mark.parametrize("name", ["bend_circular", "bend_euler"])
def test_rib_radius_in_layout_netlist(name, radius):
    """A cell radius takes precedence over a named rib's routing radius."""
    spec = {"cross_section": "xs_rib", "settings": {"radius": 375.0}}
    component = gf.Component()
    lead = component << cells.straight(length=17, cross_section=spec)
    taper = component << cells.taper(length=23, cross_section=spec)
    bend = component << PDK.cells[name](radius=radius, cross_section=spec)
    taper.connect("o1", lead.ports["o2"])
    bend.connect("o1", taper.ports["o2"])
    component.add_port("o1", port=lead.ports["o1"])
    component.add_port("o2", port=bend.ports["o2"])
    drawn = bend.ports["o2"].dy - bend.ports["o1"].dy
    assert drawn == (375 if radius is None else radius)
    netlist = component.get_netlist(on_dangling_port="error")
    simulate, _ = sax.circuit(netlist, models=PDK.models)
    wl = np.array([3.75, 3.8, 3.85])
    actual = jax.jit(simulate)(wl=wl)["o1", "o2"]
    length = sum(ref.cell.info["length"] for ref in component.insts)
    expected = models.straight(wl=wl, length=length)["o1", "o2"]
    # The bend length in the layout metadata is rounded to 1 nm.
    np.testing.assert_allclose(actual, expected, atol=5e-3)


@pytest.mark.parametrize("reverse", [False, True])
def test_taper_phase_in_layout_and_schematic(reverse):
    """Use the mean simulated index in either direction, without facet overlap."""
    length = 410.0
    widths = (10.25, 3.2) if reverse else (3.2, 10.25)
    component = gf.Component()
    ref = component << cells.taper(length=length, width1=widths[0], width2=widths[1])
    component.add_ports(ref.ports)
    assert tuple(p.width for p in ref.ports) == widths
    (binding,) = dict(schematic_driven_cells(PDK))["taper"].get_metadata().models
    params = {param: ref.cell.settings[key] for key, param in binding["params"].items()}
    simulate, _ = sax.circuit(component.get_netlist(), models=PDK.models)
    wl = np.array([3.75, 3.8, 3.85])
    mean = (3.977038 + 3.977622) / 2
    neff = mean - (wl - 3.8) * (models.NG - mean) / 3.8
    amplitude = 10 ** (-models.LOSS_DB_CM * length * 1e-4 / 20)
    expected = amplitude * np.exp(2j * np.pi * neff * length / wl)
    for response in (
        jax.jit(simulate)(wl=wl),
        PDK.models[binding["name"]](wl=wl, **params),
    ):
        for pair in (("o1", "o2"), ("o2", "o1")):
            np.testing.assert_allclose(response[pair], expected, atol=1e-9)


def test_taper_width_limits():
    """Only the uniform rib and simulated linear transitions have phase data."""
    widths = np.array([3.1, 3.2, 3.3, 9.9, 10.0, 10.5, 11.0, 11.1])
    result = jax.jit(models.taper)(width2=widths)
    for transmission in result.values():
        np.testing.assert_array_equal(
            np.isfinite(transmission),
            [False, True, False, False, True, True, True, False],
        )
    # A missing width2 inherits width1, so this would be a uniform wide rib.
    assert np.isnan(models.taper(width1=10.5)["o1", "o2"])


@pytest.mark.parametrize("name", sorted(PDK.models))
def test_passive_loss_sweep(name):
    """Reject negative loss without masking valid lossless or lossy results."""
    result = PDK.models[name](loss=np.array([-1.0, 0.0, 5.0]))
    for transmission in result.values():
        assert np.isnan(transmission[0])
        assert 0 < abs(transmission[2]) < abs(transmission[1]) <= 1 + 1e-12


@pytest.mark.parametrize(
    "name,settings",
    [
        ("straight", {"length": -100}),
        ("taper", {"length": -100}),
        ("bend_euler", {"radius": -400}),
        ("bend_circular", {"radius": 0}),
        ("bend_euler", {"p": 1.1}),
    ],
)
def test_invalid_geometry(name, settings):
    """Reject negative paths, nonpositive radii and out-of-range Euler fractions."""
    assert np.isnan(PDK.models[name](**settings)["o1", "o2"])
