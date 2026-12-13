"""Foundry geometry and circuit regressions for the Si500 repair."""

from __future__ import annotations

import inspect
import runpy
import subprocess
import sys
from itertools import pairwise

import gdsfactory as gf
import jax
import jax.numpy as jnp
import klayout.db as kdb
import matplotlib
import numpy as np
import pytest
import sax
from _foundry import FOUNDRY, foundry_region
from _schematic_checks import schematic_driven_cells

from cspdk.si500 import LAYER_STACK, PDK, cells, models, tech
from cspdk.si500.config import PATH

GDS = FOUNDRY / "si500"


@pytest.fixture(autouse=True)
def activate_pdk():
    """Use Si500 for every layout built in this module."""
    PDK.activate()


def test_missing_foundry_layer():
    """A missing slab mask must never fall back to the first layer (WG)."""
    with pytest.raises(ValueError, match="no layer 5/0"):
        foundry_region(GDS / "SOI500nm_1550nm_TE_RIB_2x2_MMI.gds", 5)


@pytest.mark.parametrize(
    ("name", "kind"),
    [("mmi1x2", "2x1"), ("mmi1x2_rc", "2x1"), ("mmi2x2", "2x2"), ("mmi2x2_rc", "2x2")],
)
def test_mmi_matches_foundry(name, kind):
    """Match the foundry MMI polygon once its 10 um port straights are removed."""
    reference, dbu = foundry_region(GDS / f"SOI500nm_1550nm_TE_RIB_{kind}_MMI.gds", 3)
    reference &= kdb.Region(reference.bbox().enlarged(-int(10 / dbu), 0))
    component = getattr(cells, name)()
    assert component.kcl.dbu == dbu
    actual = component.get_region("WG").merged()
    for region in (actual, reference):
        region.move(-region.bbox().left, -region.bbox().bottom)
    assert (actual ^ reference).is_empty()


@pytest.mark.parametrize(
    "name", ["grating_coupler_rectangular", "grating_coupler_rectangular_rc"]
)
@pytest.mark.parametrize(("layer", "number"), [("WG", 3), ("GRA", 6)])
def test_grating_matches_foundry(name, layer, number):
    """Waveguide outline and all 60 teeth match the foundry grating in place."""
    reference, _ = foundry_region(
        GDS / "SOI500nm_1550nm_TE_RIB_Grating_Coupler.gds", number
    )
    actual = getattr(cells, name)().get_region(layer).merged()
    assert actual.count() == reference.count()
    assert (actual ^ reference).is_empty()


@pytest.mark.parametrize(
    "factory",
    [cells.grating_coupler_elliptical_rc, cells.grating_coupler_elliptical_ro],
)
def test_elliptical_ridge_width(factory) -> None:
    """The specified width is the unetched gap measured along the centre line."""
    c = factory(grating_line_width=0.375)
    assert c.info["period"] == factory().info["period"]
    trenches = c.get_region("GRA")
    centre = kdb.Region(kdb.Box(0, 0, trenches.bbox().right, 1))
    cuts = sorted((p.bbox().left, p.bbox().right) for p in (trenches & centre).each())
    assert len(cuts) == 31
    gap = round(0.375 / c.kcl.dbu)
    for (_, right), (left, _) in pairwise(cuts):
        assert abs(left - right - gap) <= 1


@pytest.mark.parametrize("name", ["bend_circular", "bend_circular_rc"])
def test_bend_matches_foundry(name):
    """The default bend is the foundry R = 25 um circular arc.

    Add the 26 nm end straights of the standalone mask for comparison.
    The routing primitive ends at the tangent points of the nominal arc.
    """
    reference, dbu = foundry_region(
        GDS / "SOI500nm_1550nm_TE_RIB_90_Degree_Bend.gds", 3
    )
    component = getattr(cells, name)()
    assert component.info["radius"] == tech.TECH.radius_rc == 25
    assert component.ports["o2"].center == (25, 25)
    assembly = gf.Component()
    bend = assembly << component
    for port in bend.ports:
        stub = assembly << cells.straight(length=0.026)
        stub.connect("o1", port)
    # The reference turns north to east, with its input face at y=0.
    actual = assembly.get_region("WG").merged().transformed(kdb.Trans.M45)
    actual.move(round(component.ports["o1"].width / 2 / dbu), round(0.026 / dbu))
    xor = actual ^ reference
    assert xor.area() * dbu**2 < 0.07
    assert xor.sized(-2).is_empty()
    assert component.info["length"] == pytest.approx(25 * np.pi / 2, abs=1e-3)


def test_default_bends_are_circular():
    """MZIs and routes use circular bends that never go below the 25 um radius."""
    netlist = cells.mzi_rc(delta_length=50).get_netlist()
    bends = [
        v for v in netlist["instances"].values() if v["component"].startswith("bend")
    ]
    assert bends and all(v["component"] == "bend_circular" for v in bends)
    c = gf.Component()
    a = c << cells.straight_rc()
    b = c << cells.straight_rc()
    b.dmove((200, 100))
    route = tech.route_single(c, a.ports["o2"], b.ports["o1"])
    assert route.length > 0
    names = {inst.cell.name for inst in c.insts}
    assert any(n.startswith("bend_circular") for n in names), names
    assert not any(n.startswith("bend_euler") for n in names), names


@pytest.mark.parametrize("gap", [tech.TECH.gap_min, 0.215, 0.230, 0.231, 0.236, 0.250])
def test_coupler_ro_gap_sweep(gap):
    """Keep the requested gap, bend span and radius across the O-band sweep."""
    coupler = cells.coupler_ro(gap=gap)
    assert coupler.info["min_bend_radius"] >= tech.TECH.radius_ro
    assert coupler.ports["o1"].dx == -15.0
    assert coupler.ports["o4"].dx == 35.0
    wg = coupler.get_region("WG").merged()
    lower, upper = sorted((p.bbox() for p in wg.each()), key=lambda box: box.bottom)
    assert upper.bottom - lower.top == coupler.kcl.to_dbu(gap)


def test_custom_coupler_keeps_standard_bends():
    """A narrow custom rib still uses the standard S-bend at the nominal gap."""
    xs = tech.xs_ro500(width=0.38, radius_min=20)
    actual = cells.coupler(cross_section=xs)
    expected = gf.c.coupler(
        gap=0.236, length=20, dx=15, dy=4, cross_section=xs, bend="bend_s"
    )
    for layer in ("WG", "SLAB"):
        assert (actual.get_region(layer) ^ expected.get_region(layer)).is_empty()


def test_coupler_ro_rejects_invalid_geometry():
    """Neither the lithography limit nor the radius limit can be bypassed."""
    with pytest.raises(ValueError, match="gap="):
        cells.coupler_ro(gap=tech.TECH.gap_min - 0.001)
    with pytest.raises(ValueError, match="min_bend_radius"):
        cells.coupler_ro(gap=tech.TECH.gap_min, dx=10.0)


def test_route_bundle_separation():
    """Bundles keep the 5 um waveguide spacing of the design guidelines."""
    for name in ("route_bundle", "route_bundle_rc", "route_bundle_ro"):
        strategy = PDK.routing_strategies[name]
        func = getattr(strategy, "func", strategy)
        assert inspect.signature(func).parameters["separation"].default == 5.0


def test_die_matches_packaging_template():
    """Gratings, loopbacks, pads and outline match the foundry template."""
    layout = kdb.Layout()
    layout.read(str(GDS / "Cell0_SOI500_Full_1550nm_Packaging_Template.gds"))
    top = layout.top_cell()
    die = cells.die()
    for layer, number, tolerance in (
        ("WG", 3, 30),  # loopback arcs are discretised differently
        ("GRA", 6, 0),
        ("PAD", 41, 0),
        ("FLOORPLAN", 99, 0),
    ):
        reference = kdb.Region(top.begin_shapes_rec(layout.find_layer(number, 0)))
        xor = die.get_region(layer).merged() ^ reference.merged()
        assert xor.sized(-tolerance).is_empty(), layer
    assert len([p for p in die.ports if p.port_type == "optical"]) == 2 * 14
    assert len([p for p in die.ports if p.port_type == "electrical"]) == 2 * 31


def test_layer_stack_grating_split():
    """The 160 nm grating etch leaves 340 nm of silicon under the teeth."""
    levels = LAYER_STACK.layers
    assert levels["core"].thickness == pytest.approx(0.5)
    assert levels["slab"].thickness == pytest.approx(0.2)
    assert levels["grating"].thickness == pytest.approx(0.34)


def test_model_registry():
    """Band aliases are registered; O-band components are dispatcher-only."""
    for prefix in ("straight", "taper", "bend_euler", "bend_circular"):
        for band in ("rc", "ro"):
            assert PDK.models[f"{prefix}_{band}"] is getattr(models, f"{prefix}_{band}")
    for prefix in ("mmi1x2", "mmi2x2", "coupler", "grating_coupler_rectangular"):
        assert f"{prefix}_rc" in PDK.models
        assert f"{prefix}_ro" not in PDK.models
        with pytest.raises(ValueError, match="xs_unknown"):
            getattr(models, prefix)(wl=1.31, cross_section="xs_unknown")


@pytest.mark.parametrize(
    ("name", "port"),
    [
        ("mmi1x2", "o2"),
        ("mmi2x2", "o3"),
        ("coupler", "o3"),
        ("grating_coupler_rectangular", "o2"),
        ("grating_coupler_elliptical", "o2"),
    ],
)
def test_o_band_placeholders(name, port):
    """xs_ro500 components are the C-band placeholders shifted to 1.31 um."""
    model = getattr(models, name)
    o_band = model(wl=1.31, cross_section="xs_ro500")["o1", port]
    # Si500 C-band MMI measurements don't apply to the O-band estimates.
    overrides = {"loss_dB": 0.3} if name.startswith("mmi") else {}
    c_band = model(wl=1.55, cross_section="xs_rc500", **overrides)["o1", port]
    if name.startswith("grating"):
        # the C-band grating peaks at 1.56 um, the O-band placeholder at 1.31 um
        c_band = model(wl=models.GRATING_WL0)["o1", port]
    np.testing.assert_allclose(np.abs(o_band), np.abs(c_band), atol=1e-12)


@pytest.mark.parametrize(
    ("name", "paths"),
    [
        ("mmi1x2", {("o1", "o2"): 2.9723, ("o1", "o3"): 3.424}),
        (
            "mmi2x2",
            {
                ("o1", "o3"): 3.2954,
                ("o1", "o4"): 3.072,
                ("o2", "o3"): 2.8489,
                ("o2", "o4"): 3.383,
            },
        ),
    ],
)
def test_mmi_cutbacks(name, paths):
    """The slopes on pp. 7–8 of the 42nd-call library include the power split."""
    cell = PDK.cells[f"{name}_rc"]()
    (entry,) = dict(schematic_driven_cells(PDK))[name].get_metadata().models
    settings = {param: cell.settings[key] for key, param in entry["params"].items()}
    assert settings == cell.settings.model_dump()
    for model in [PDK.models[entry["name"]], PDK.models[f"{name}_rc"]]:
        result = model(wl=1.55, **settings)
        for pair, loss in paths.items():
            assert -20 * np.log10(abs(result[pair])) == pytest.approx(loss)
            assert result[pair] == result[pair[::-1]]
        for key, value in settings.items():
            if key == "cross_section":
                continue
            changed = model(**{**settings, key: 0.55 if value is None else value + 0.1})
            assert all(np.isnan(t) for t in changed.values()), key


def test_mmi_loss_override():
    """An explicit zero loss overrides the cutback under JIT, including one path."""
    response = jax.jit(models.mmi2x2_rc)(loss_dB=1.0, loss_dB_cross=0.0)
    assert abs(response["o1", "o3"]) ** 2 == pytest.approx(0.5)
    assert abs(response["o1", "o4"]) ** 2 == pytest.approx(0.5 * 10**-0.1)


def test_mzi_ro_simulates():
    """The O-band MZI layout netlist simulates with the placeholder models."""
    wl = jnp.linspace(1.28, 1.34, 121)
    component = cells.mzi_ro(delta_length=100)
    circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
    result = jax.block_until_ready(jax.jit(circuit)(wl=wl))
    assert {p for pair in result for p in pair} == {p.name for p in component.ports}
    cross = np.abs(np.asarray(result["o1", "o3"])) ** 2
    power = cross + np.abs(np.asarray(result["o1", "o2"])) ** 2
    assert np.all(np.isfinite(power))
    assert np.all((power > 0.5) & (power <= 1.0))
    assert np.ptp(cross) > 0.3


@pytest.mark.parametrize(
    ("cross_section", "width"), [("xs_rc500", 0.45), ("xs_ro500", 0.40)]
)
def test_taper_width_follows_cross_section(cross_section, width):
    """The WG layer-transition taper starts at the cross-section width."""
    component = cells.taper(cross_section=cross_section)
    assert component.info["width1"] == pytest.approx(width)
    assert component.ports["o1"].width == pytest.approx(width)


def test_layer_stack_heights():
    """Heater and pads sit on the 2 um top cladding over the 500 nm core."""
    levels = LAYER_STACK.layers
    assert levels["core"].zmin == 0
    assert levels["core"].thickness == pytest.approx(0.5)
    assert levels["heater"].zmin == pytest.approx(2.5)
    assert levels["metal"].zmin == levels["heater"].zmin
    custom = tech.get_layer_stack(zmin_heater=3.0, zmin_metal=3.2).layers
    assert custom["heater"].zmin == 3.0
    assert custom["metal"].zmin == 3.2


@pytest.mark.parametrize("band,wl0,neff", [("rc", 1.55, 2.990), ("ro", 1.31, 3.099)])
def test_waveguide_phase_and_loss(band, wl0, neff):
    """Straights, tapers and bends use the mode-solved index and loss in dB/cm."""
    length, loss = 123.0, 20.0
    expected = 10 ** (-loss * length * 1e-4 / 20) * np.exp(
        2j * np.pi * neff * length / wl0
    )
    for prefix in ("straight", "taper"):
        result = getattr(models, f"{prefix}_{band}")(wl=wl0, length=length, loss=loss)
        np.testing.assert_allclose(result["o1", "o2"], expected, atol=1e-6)
    arc = 25 * np.pi / 2
    bend = models.bend_circular(wl=wl0, cross_section=f"xs_{band}500")
    np.testing.assert_allclose(
        bend["o1", "o2"], np.exp(2j * np.pi * neff * arc / wl0), atol=1e-6
    )


@pytest.mark.parametrize(
    "name", ["bend_circular", "bend_euler", "bend_s", "straight", "taper"]
)
def test_path_lengths_match_layout(name):
    """Waveguide models use the same path length as the drawn cell."""
    length = getattr(cells, name)().info["length"]
    reference = models.straight(wl=1.55, length=length)["o1", "o2"]
    model = getattr(models, name)(wl=1.55)["o1", "o2"]
    assert np.angle(model / reference) == pytest.approx(0, abs=0.05)


def test_grating_peak_and_bandwidth():
    """Foundry grating: 5.5 dB at 1.56 um with a 30 nm 1 dB bandwidth."""
    wl = np.array([1.56 - 0.015, 1.56, 1.56 + 0.015])
    power = np.abs(models.grating_coupler_rectangular(wl=wl)["o1", "o2"]) ** 2
    np.testing.assert_allclose(10 * np.log10(power), [-6.5, -5.5, -6.5], atol=1e-6)


def test_mzi_simulates_and_interferes():
    """Real layout netlists produce finite, passive, wavelength-dependent outputs."""
    wl = jnp.linspace(1.52, 1.58, 121)
    component = cells.mzi_rc(delta_length=100)
    circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
    result = jax.block_until_ready(jax.jit(circuit)(wl=wl))
    assert {p for pair in result for p in pair} == {p.name for p in component.ports}
    cross = np.abs(np.asarray(result["o1", "o3"])) ** 2
    power = cross + np.abs(np.asarray(result["o1", "o2"])) ** 2
    assert np.all((power > 0.5) & (power <= 1.0))
    assert np.ptp(cross) > 0.3
    # free spectral range from the mode-solved group index
    minima = np.flatnonzero((cross[1:-1] < cross[:-2]) & (cross[1:-1] < cross[2:]))
    fsr = np.mean(np.diff(np.asarray(wl)[minima + 1]))
    assert fsr == pytest.approx(1.55**2 / (3.881 * 100), rel=0.05)


def test_model_ports_in_fresh_process():
    """Import Si500 after upstream models have cached the in/out port naming."""
    script = """
import numpy as np
import sax
import sax.models as sm
sax.set_port_naming_strategy('inout')
for model in (sm.straight, sm.mmi1x2, sm.mmi2x2, sm.grating_coupler):
    model(wl=np.array([1.55]))
from cspdk.si500 import PDK, cells
PDK.activate()
component = cells.mzi_rc(delta_length=100)
circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
result = circuit(wl=np.linspace(1.52, 1.58, 121))
assert {p for pair in result for p in pair} == {'o1', 'o2', 'o3'}
assert np.ptp(np.abs(result['o1', 'o3']) ** 2) > 0.3
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


@pytest.mark.parametrize(
    "sample",
    [
        "circuit_simulations_rc500.py",
        "circuit_simulations_rc500_with_routing.py",
        "get_route_rc500.py",
    ],
)
def test_samples_run(sample, monkeypatch):
    """The circuit and routing samples run headless against existing cells."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    monkeypatch.setattr(gf.Component, "show", lambda self, *a, **k: None)
    runpy.run_path(str(PATH.module / "samples" / sample), run_name="__main__")
    plt.close("all")
