"""Foundry geometry and circuit regressions for the Si340 repair."""

from __future__ import annotations

import inspect
import subprocess
import sys

import gdsfactory as gf
import jax
import jax.numpy as jnp
import klayout.db as kdb
import numpy as np
import pytest
import sax
from _foundry import FOUNDRY, foundry_region
from _schematic_checks import schematic_driven_cells

from cspdk.si340 import LAYER_STACK, PDK, cells, models, tech

GDS = FOUNDRY / "si340"


@pytest.fixture(autouse=True)
def activate_pdk():
    """Use Si340 for every layout built in this module."""
    PDK.activate()


@pytest.mark.parametrize(
    ("name", "wavelength", "kind"),
    [
        ("mmi1x2", 1550, "2x1"),
        ("mmi1x2_sc", 1550, "2x1"),
        ("mmi1x2_so", 1310, "2x1"),
        ("mmi2x2", 1550, "2x2"),
        ("mmi2x2_sc", 1550, "2x2"),
        ("mmi2x2_so", 1310, "2x2"),
    ],
)
def test_mmi_matches_foundry(name, wavelength, kind):
    """Match the foundry MMI polygon once its 10 um port straights are removed."""
    reference, dbu = foundry_region(
        GDS / f"SOI340nm_{wavelength}nm_TE_STRIP_{kind}_MMI.gds", 3
    )
    reference &= kdb.Region(reference.bbox().enlarged(-int(10 / dbu), 0))
    component = getattr(cells, name)()
    assert component.kcl.dbu == dbu
    actual = component.get_region("WG").merged()
    for region in (actual, reference):
        region.move(-region.bbox().left, -region.bbox().bottom)
    assert (actual ^ reference).is_empty()


@pytest.mark.parametrize(
    ("name", "wavelength"),
    [
        ("grating_coupler_rectangular", 1550),
        ("grating_coupler_rectangular_sc", 1550),
        ("grating_coupler_rectangular_so", 1310),
    ],
)
@pytest.mark.parametrize(("layer", "number"), [("WG", 3), ("GRA", 6)])
def test_grating_matches_foundry(name, wavelength, layer, number):
    """Waveguide outline and all 60 teeth match the foundry grating in place."""
    reference, _ = foundry_region(
        GDS / f"SOI340nm_{wavelength}nm_TE_STRIP_Grating_Coupler.gds", number
    )
    actual = getattr(cells, name)().get_region(layer).merged()
    assert actual.count() == reference.count()
    assert (actual ^ reference).is_empty()


def test_oband_grating_defaults():
    """The generic cell follows the same template as the O-band alias."""
    nominal = cells.grating_coupler_rectangular_so()
    for xs in ("xs_so340", gf.get_cross_section("xs_so340")):
        grating = cells.grating_coupler_rectangular(cross_section=xs)
        assert grating.info["wavelength"] == 1.31
        assert grating.ports["o2"].icenter == nominal.ports["o2"].icenter
        for layer in nominal.layers:
            assert (grating.get_region(layer) ^ nominal.get_region(layer)).is_empty()

    # Even at the C-band width, an O-band taper needs the O-band teeth.
    xs = gf.get_cross_section("xs_so340", width=0.45)
    grating = cells.grating_coupler_rectangular(cross_section=xs)
    assert grating.info["wavelength"] == 1.31
    assert grating.ports["o1"].width == xs.width
    assert (grating.get_region("GRA") ^ nominal.get_region("GRA")).is_empty()
    array = cells.grating_coupler_array(cross_section=xs, n=2)
    assert {port.width for port in array.ports} == {xs.width}

    custom = cells.grating_coupler_rectangular(cross_section="xs_so340", period=0.51)
    teeth = sorted(p.bbox().left for p in custom.get_region("GRA").each())
    assert teeth[1] - teeth[0] == custom.kcl.to_dbu(0.51)
    assert custom.info["wavelength"] == 1.31


@pytest.mark.parametrize(
    ("name", "filename", "radius", "slab_offset"),
    [
        ("bend_circular_sc", "SOI340nm_1550nm_TE_STRIP_90_Degree_Bend.gds", 10, 0),
        ("bend_circular_so", "SOI340nm_1310nm_TE_STRIP_90_Degree_Bend.gds", 10, 0),
        ("bend_circular_rc", "SOI340nm_1550nm_TE_RIB_90_Degree_Bend.gds", 100, 5),
    ],
)
def test_bend_matches_foundry(name, filename, radius, slab_offset):
    """Default bends are the foundry circular arcs (R = 10 um strip, 100 um rib)."""
    reference, dbu = foundry_region(GDS / filename, 3)
    component = getattr(cells, name)()
    assert component.info["radius"] == radius
    # foundry bends run north from their origin and turn east: mirror about y = x
    offset = int((slab_offset + component.ports["o1"].width / 2) / dbu)
    actual = component.get_region("WG").merged().transformed(kdb.Trans.M45)
    actual.move(offset, 0)
    if not slab_offset:
        # The strip mask samples the two edges with different point counts.
        assert (actual ^ reference).sized(-1).is_empty()
    else:
        assert (actual ^ reference).is_empty()
        slab, _ = foundry_region(GDS / filename, 5)
        actual_slab = component.get_region("SLAB").merged().transformed(kdb.Trans.M45)
        actual_slab.move(offset, 0)
        assert actual_slab.bbox() == slab.bbox()
        assert (slab ^ actual_slab).is_empty()


@pytest.mark.parametrize("angle", [90, 180])
def test_rib_bend_mirrors_both_masks(angle):
    """The clockwise route has the same width, length, slab and tangent faces."""
    left, right = (
        cells.bend_circular_rc(radius=120, angle=a, width=0.9) for a in (angle, -angle)
    )
    assert right.ports["o2"].center == ((120, -120) if angle == 90 else (0, -240))
    assert (
        right.info["length"]
        == left.info["length"]
        == pytest.approx(120 * np.deg2rad(angle), abs=0.001)
    )
    assert all(port.iwidth == 900 for port in right.ports)
    for layer in ("WG", "SLAB"):
        mirrored = left.get_region(layer).transformed(kdb.Trans.M0)
        assert (mirrored ^ right.get_region(layer)).is_empty()


@pytest.mark.parametrize("angle", [90, -90])
def test_rib_bend_leaves_strip_clear(angle):
    """A strip in the open corner of a rib bend must still get a full etch."""
    xs = tech.xs_rc340(width=0.9, bbox_offsets=(6.0,))
    bend = cells.bend_circular(angle=angle, cross_section=xs)
    slab = bend.get_region("SLAB")
    assert slab.bbox().right == bend.kcl.to_dbu(106.45)
    strip = cells.straight_sc(length=40).get_region("WG")
    strip.move(5000, 65000 if angle > 0 else -65000)
    assert (slab & strip.sized(5000)).is_empty()


def test_rib_mzi_protection():
    """The diverging arms leave an open loop with no narrow slab notches."""
    c = cells.mzi_rc()
    slab = c.get_region("SLAB", merge=True)
    assert slab.notch_check(c.kcl.to_dbu(tech.TECH.slab_gap_min)).is_empty()
    assert (slab & kdb.Region(kdb.Box(150000, -50000, 350000, 50000))).is_empty()


def test_rib_radius():
    """Rib waveguides use the 100 um radius of the foundry rib bend."""
    assert tech.TECH.radius_rc == 100
    xs = gf.get_cross_section("xs_rc340")
    assert xs.radius == xs.radius_min == 100


@pytest.mark.parametrize(("layer", "number"), [("WG", 3), ("SLAB", 5)])
def test_rib_to_strip_matches_foundry(layer, number):
    """The transition matches the foundry cell (which is 200.013 um long)."""
    reference, _ = foundry_region(GDS / "SOI340nm_1550nm_TE_RIB_to_STRIP.gds", number)
    component = cells.taper_rib_to_strip()
    xor = component.get_region(layer).merged() ^ reference
    assert xor.sized(-10).is_empty()
    o1, o2 = component.ports["o1"], component.ports["o2"]
    assert (o1.width, o2.width) == (0.8, 0.45)
    assert np.allclose(o2.center, (200, 0))


def test_rib_to_strip_custom_widths():
    """Match the core and slab on the rib side and the selected output strip."""
    rib = tech.xs_rc340(width=0.9, bbox_offsets=(3.0,))
    c = gf.Component()
    transition = c << cells.taper_rib_to_strip(
        cross_section_rib=rib, cross_section_strip="xs_so340"
    )
    assert transition.ports["o1"].iwidth == 900
    assert transition.ports["o2"].iwidth == 400
    assert c.get_region("SLAB").bbox().height() == 6900
    strip = c << cells.straight_so()
    strip.connect("o1", transition.ports["o2"])
    assert c.get_region("WG", merge=True).count() == 1

    custom = cells.taper_rib_to_strip(width_rib=0.7, width_strip=0.42, width_slab=8)
    assert custom.ports["o1"].iwidth == 700
    assert custom.ports["o2"].iwidth == 420
    assert custom.get_region("SLAB").bbox().height() == 8000
    with pytest.raises(ValueError, match="width_slab"):
        cells.taper_rib_to_strip(width_slab=0.75)


@pytest.mark.parametrize("length", [0, -1, np.inf, np.nan])
def test_rib_to_strip_requires_valid_length(length):
    """The two optical faces must be distinct and ordered."""
    with pytest.raises(ValueError, match="length"):
        cells.taper_rib_to_strip(length=length)


def test_rib_to_strip_sample_connects():
    """A strip route reaches a rib waveguide through the transition."""
    from cspdk.si340.samples.sample_routing import sample_routing_rib_to_strip

    gf.clear_cache()
    c = sample_routing_rib_to_strip()
    names = {inst.cell.name for inst in c.insts}
    assert any(n.startswith("taper_rib_to_strip") for n in names), names
    assert {p.name for p in c.ports} == {"o1", "o2"}


def test_default_bends_are_circular():
    """MZIs use the foundry circular bends."""
    for band in ("sc", "so", "rc"):
        netlist = getattr(cells, f"mzi_{band}")(delta_length=50).get_netlist()
        bends = [
            v["component"]
            for v in netlist["instances"].values()
            if v["component"].startswith("bend")
        ]
        assert bends and set(bends) == {"bend_circular"}


def test_route_bundle_separation():
    """Bundles keep the 5 um waveguide spacing of the design guidelines."""
    for name in (
        "route_bundle",
        "route_bundle_sc",
        "route_bundle_so",
        "route_bundle_rc",
    ):
        strategy = PDK.routing_strategies[name]
        func = getattr(strategy, "func", strategy)
        assert inspect.signature(func).parameters["separation"].default == 5.0


def test_layer_stack_heater_on_cladding():
    """Heaters sit on the 1 um top cladding and pads on the heaters."""
    levels = LAYER_STACK.layers
    assert levels["grating"].thickness == pytest.approx(0.2)
    assert levels["heater"].zmin == pytest.approx(0.34 + 1.0)
    assert levels["metal"].zmin == pytest.approx(
        levels["heater"].zmin + levels["heater"].thickness
    )


def test_model_registry():
    """Band aliases are discoverable for every cross-section."""
    for prefix in (
        "straight",
        "taper",
        "bend_euler",
        "bend_circular",
        "mmi1x2",
        "mmi2x2",
        "coupler",
        "grating_coupler_rectangular",
    ):
        for band in ("sc", "so", "rc"):
            name = f"{prefix}_{band}"
            assert PDK.models[name] is getattr(models, name)
    assert "taper_rib_to_strip" in PDK.models


@pytest.mark.parametrize(
    "band,wl0,neff", [("sc", 1.55, 2.661), ("so", 1.31, 2.821), ("rc", 1.55, 3.022)]
)
def test_waveguide_phase_and_loss(band, wl0, neff):
    """Straights, tapers and bends use the mode-solved index and loss in dB/cm."""
    length, loss = 123.0, 20.0
    expected = 10 ** (-loss * length * 1e-4 / 20) * np.exp(
        2j * np.pi * neff * length / wl0
    )
    for prefix in ("straight", "taper"):
        result = getattr(models, f"{prefix}_{band}")(wl=wl0, length=length, loss=loss)
        np.testing.assert_allclose(result["o1", "o2"], expected, atol=1e-6)
    radius = models.WAVEGUIDES[f"xs_{band}340"]["radius"]
    bend = getattr(models, f"bend_circular_{band}")(wl=wl0)
    np.testing.assert_allclose(
        bend["o1", "o2"],
        np.exp(2j * np.pi * neff * radius * np.pi / 2 / wl0),
        atol=1e-6,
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
    """C-band strip grating: 6 dB at 1.56 um with a 35 nm 1 dB bandwidth."""
    wl = np.array([1.56 - 0.0175, 1.56, 1.56 + 0.0175])
    power = np.abs(models.grating_coupler_rectangular(wl=wl)["o1", "o2"]) ** 2
    np.testing.assert_allclose(10 * np.log10(power), [-7, -6, -7], atol=1e-6)


@pytest.mark.parametrize(
    "band,wl0,ng", [("sc", 1.55, 4.281), ("so", 1.31, 4.283), ("rc", 1.55, 3.821)]
)
def test_mzi_simulates_and_interferes(band, wl0, ng):
    """Real layout netlists produce finite, passive, wavelength-dependent outputs."""
    wl = jnp.linspace(wl0 - 0.03, wl0 + 0.03, 241)
    component = getattr(cells, f"mzi_{band}")(delta_length=100)
    circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
    result = jax.block_until_ready(jax.jit(circuit)(wl=wl))
    assert {p for pair in result for p in pair} == {p.name for p in component.ports}
    cross = np.abs(np.asarray(result["o1", "o3"])) ** 2
    power = cross + np.abs(np.asarray(result["o1", "o2"])) ** 2
    assert np.all((power > 0.5) & (power <= 1.0))
    assert np.ptp(cross) > 0.3
    minima = np.flatnonzero((cross[1:-1] < cross[:-2]) & (cross[1:-1] < cross[2:]))
    fsr = np.mean(np.diff(np.asarray(wl)[minima + 1]))
    assert fsr == pytest.approx(wl0**2 / (ng * 100), rel=0.05)


@pytest.mark.parametrize(
    "settings",
    [
        {"width_rib": 0.7},
        {"width_strip": 0.42},
        {"width_slab": 8.0},
        {"cross_section_strip": "xs_so340"},
        {
            "cross_section_rib": {
                "cross_section": "xs_rc340",
                "settings": {"width": 0.9},
            }
        },
    ],
)
def test_rib_to_strip_endpoint_binding(settings):
    """The editor must not apply C-band indices to a different transition."""
    name = "taper_rib_to_strip"
    cell = cells.taper_rib_to_strip(**settings)
    symbol = dict(schematic_driven_cells(PDK))[name].get_schematic()
    params = symbol.info["models"][0]["params"]
    kwargs = {param: cell.settings[key] for key, param in params.items()}
    response = models.taper_rib_to_strip(wl=jnp.array([1.54, 1.56]), **kwargs)
    assert all(np.isnan(value).all() for value in response.values())


def test_rib_to_strip_nominal_profile_sweep():
    """Only the nominal endpoint widths use the mean-index phase."""
    xs = {"cross_section": "xs_rc340", "settings": {"radius": 120.0}}
    model = jax.jit(
        lambda w: models.taper_rib_to_strip(
            length=200.013,
            width_rib=0.8,
            width_strip=0.45,
            width_slab=w,
            cross_section_rib=xs,
        )
    )
    field = model(jnp.array([np.nextafter(10.8, 0), 8.0]))["o1", "o2"]
    expected = np.exp(2j * np.pi * 200.013 * (3.022 + 2.661) / (2 * 1.55))
    np.testing.assert_allclose(field[0], expected)
    assert np.isnan(field[1])


def test_rib_to_strip_circuit():
    """The rib-to-strip sample simulates end to end."""
    from cspdk.si340.samples.sample_routing import sample_routing_rib_to_strip

    gf.clear_cache()
    component = sample_routing_rib_to_strip()
    circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
    result = circuit(wl=jnp.linspace(1.5, 1.6, 11))
    transmission = np.abs(np.asarray(result["o1", "o2"])) ** 2
    assert np.all(np.isfinite(transmission))
    assert np.all((transmission > 0.3) & (transmission <= 0.5))


def test_model_ports_in_fresh_process():
    """Import Si340 after upstream models have cached the in/out port naming."""
    script = """
import numpy as np
import sax
import sax.models as sm
sax.set_port_naming_strategy('inout')
for model in (sm.straight, sm.mmi1x2, sm.mmi2x2, sm.grating_coupler):
    model(wl=np.array([1.55]))
from cspdk.si340 import PDK, cells
PDK.activate()
component = cells.mzi_sc(delta_length=100)
circuit, _ = sax.circuit(component.get_netlist(), models=PDK.models)
result = circuit(wl=np.linspace(1.52, 1.58, 121))
assert {p for pair in result for p in pair} == {'o1', 'o2', 'o3'}
assert np.ptp(np.abs(result['o1', 'o3']) ** 2) > 0.3
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


@pytest.mark.parametrize(
    ("cross_section", "width"),
    [("xs_sc340", 0.45), ("xs_so340", 0.40), ("xs_rc340", 0.8)],
)
def test_taper_width_follows_cross_section(cross_section, width):
    """The WG layer-transition taper starts at the cross-section width."""
    component = cells.taper(cross_section=cross_section)
    assert component.info["width1"] == pytest.approx(width)
    assert component.ports["o1"].width == pytest.approx(width)
    assert cells.taper(width1=1.0, cross_section=cross_section).info[
        "width1"
    ] == pytest.approx(1.0)


def test_o_band_elliptical_trench_angle() -> None:
    """Widening the trench fan extends the slab while keeping the strip taper."""
    nominal = cells.grating_coupler_elliptical_so()
    wider = cells.grating_coupler_elliptical_so(trenches_extra_angle=13)
    assert nominal.settings["trenches_extra_angle"] == 11
    assert (nominal.get_region("WG") ^ wider.get_region("WG")).is_empty()
    teeth = wider.get_region("GRA")
    assert teeth.bbox().height() > nominal.get_region("GRA").bbox().height()
    protection = teeth.sized(round(0.2 / wider.kcl.dbu))
    assert (protection ^ wider.get_region("SLAB")).is_empty()


@pytest.mark.parametrize(
    "name", sorted(n for n in PDK.cells if n.startswith("grating_coupler"))
)
def test_grating_rib_protection(name: str) -> None:
    """The 49th call grows layer 6 by 200 nm and merges it onto layer 5."""
    c = PDK.cells[name]()
    teeth = c.get_region("GRA")
    protection = teeth.sized(round(0.2 / c.kcl.dbu))
    slab = c.get_region("SLAB")
    assert not teeth.is_empty()
    assert (protection - slab).is_empty()
    if name.endswith(("_rc", "_ro")):
        assert slab.bbox().left <= c.ports["o1"].ix
    else:
        assert (slab - protection).is_empty()  # leave the input strip fully etched
