"""Si220 parametric cells against the Cornerstone MPW Run-50 template, and models."""

from __future__ import annotations

import warnings
from functools import partial

import gdsfactory as gf
import jax.numpy as jnp
import kfactory as kf
import numpy as np
import pytest
from _run50 import template

import cspdk.si220 as si220
from cspdk.si220 import cells
from cspdk.si220.models import foundry

# The Run-50 template cells and the parametric calls that reproduce them.
TEMPLATE_CELLS = {
    **{
        f"SOI220_{band}_TE_{kind}_{suffix}": partial(
            factory, cross_section=f"{kind}_{band}"
        )
        for band in ("cband", "oband")
        for kind in ("strip", "rib")
        for factory, suffix in (
            (cells.mmi1x2, "1x2_MMI"),
            (cells.mmi2x2, "2x2_MMI"),
            (cells.crossing, "crossing"),
        )
    },
    **{
        f"SOI220_{band}_TE_strip_90deg_bend": partial(
            cells.bend_circular,
            radius=5,
            npoints=31,
            cross_section=f"strip_{band}",
            allow_min_radius_violation=True,
        )
        for band in ("cband", "oband")
    },
    "SOI220_cband_TE_rib_90deg_bend": partial(
        cells.bend_circular, radius=25, npoints=156, cross_section="rib_cband"
    ),
    "SOI220_cband_TE_strip_MM2SM_taper": partial(
        cells.taper_mm2sm, cross_section="strip_cband"
    ),
    "SOI220_cband_TE_rib_MM2SM_taper": partial(
        cells.taper_mm2sm, cross_section="rib_cband"
    ),
    "SOI220_cband_TE_rib2strip_taper": partial(
        cells.taper_rib_to_strip, cross_section="rib_cband"
    ),
    "Heater": cells.heater,
}
# The template MZIs (interferometer only, see below).
TEMPLATE_MZIS = {
    "SOI220_cband_TE_strip_MZI": {"cross_section": "strip_cband"},
    "SOI220_cband_TE_rib_MZI": {"cross_section": "rib_cband", "length_x": 649.5},
}


@pytest.fixture(autouse=True)
def _activate() -> None:
    si220.PDK.activate()


def _template_regions(cell: str) -> dict[tuple[int, int], kf.kdb.Region]:
    layout = template()
    top = layout.cell(cell)
    regions = {}
    for index in layout.layer_indexes():
        region = kf.kdb.Region(top.begin_shapes_rec(index))
        if not region.is_empty():
            info = layout.get_info(index)
            regions[info.layer, info.datatype] = region.merged()
    return regions


def _regions(component: gf.Component) -> dict[tuple[int, int], kf.kdb.Region]:
    regions = {}
    for index in component.kcl.layer_indexes():
        region = kf.kdb.Region(component.begin_shapes_rec(index))
        if not region.is_empty():
            info = component.kcl.get_info(index)
            regions[info.layer, info.datatype] = region.merged()
    return regions


def _xor(component: gf.Component, cell: str) -> dict[tuple[int, int], int]:
    """Number of XOR polygons per layer between ``component`` and a template cell."""
    ours, theirs = _regions(component), _template_regions(cell)
    empty = kf.kdb.Region()
    return {
        layer: (ours.get(layer, empty) ^ theirs.get(layer, empty)).count()
        for layer in ours.keys() | theirs.keys()
    }


def _same(a: gf.Component, b: gf.Component) -> bool:
    """Whether two components have the same geometry on every layer."""
    ours, theirs = _regions(a), _regions(b)
    return ours.keys() == theirs.keys() and all(
        (ours[layer] ^ theirs[layer]).is_empty() for layer in ours
    )


@pytest.mark.parametrize("name", sorted(TEMPLATE_CELLS))
def test_parametric_cell_matches_template(name: str) -> None:
    """The parametric cell reproduces the template cell ``name``, XOR == 0."""
    xor = _xor(TEMPLATE_CELLS[name](), name)
    assert not any(xor.values()), xor


@pytest.mark.parametrize("band", ["cband", "oband"])
def test_crossing_rib_matches_template(band: str) -> None:
    """``crossing_rib`` reproduces the template rib crossing, XOR == 0."""
    name = f"SOI220_{band}_TE_rib_crossing"
    xor = _xor(cells.crossing_rib(cross_section=f"rib_{band}"), name)
    assert not any(xor.values()), xor


@pytest.mark.parametrize("name", sorted(TEMPLATE_MZIS))
def test_mzi_matches_template_interferometer(name: str) -> None:
    """``mzi_heater_loop`` is the template MZI without its grating couplers and routes.

    The template also holds three grating couplers, routed to the MMIs inside the
    loop of the arms. Outside the box between the MMIs' inner ports the geometry
    matches, up to 1 nm slivers where the template's arcs meet straights, except
    that the slab of a rib straight runs 5 um past its ends (a bbox slab), beside
    the bends, in slivers under 0.4 um wide.
    """
    component = cells.mzi_heater_loop(**TEMPLATE_MZIS[name])
    ours, theirs = _regions(component), _template_regions(name)
    for layer in ((39, 0), (41, 0)):
        assert (ours[layer] ^ theirs[layer]).is_empty(), layer

    x_in = component.ports["o1"].x
    x_out = component.ports["o2"].x
    gc_region = kf.kdb.Region(
        kf.kdb.DBox(x_in, -125, x_out, 75).to_itype(component.kcl.dbu)
    )
    for layer in ours:
        if layer in ((39, 0), (41, 0)):
            continue
        extra = ours[layer] - theirs[layer]
        tolerance = 200 if layer == (5, 0) else 1
        assert extra.sized(-tolerance).is_empty(), layer
        rest = (theirs[layer] - ours[layer]) - gc_region
        assert rest.sized(-1).is_empty(), layer
    # The template's remaining shapes: the grating couplers, inside that box.
    assert theirs[6, 0].inside(gc_region).count() == theirs[6, 0].count()


def test_mzi_arms_and_heater() -> None:
    """Key dimensions of the foundry MZI: 160 um arm difference, heater on top."""
    component = cells.mzi_heater_loop()
    assert component.info["delta_length"] == 160.0
    # The filament is 2 um wide, centred on the upper arm at y = 96.57.
    filament = _regions(component)[39, 0].bbox()
    assert filament.bottom * component.kcl.dbu == pytest.approx(96.57 - 1)
    assert component.ports["e1"].port_type == "electrical"


@pytest.mark.parametrize("band", ["cband", "oband"])
def test_crossing_rib_is_the_rib_crossing(band: str) -> None:
    """crossing_rib is the rib crossing, with the same ports.

    That it does not warn is checked in test_repo_cells_raise_no_deprecation_warning.
    """
    rib = cells.crossing_rib(cross_section=f"rib_{band}")
    crossing = cells.crossing(cross_section=f"rib_{band}")
    assert _same(rib, crossing)
    assert [(p.name, p.center, p.orientation, p.width) for p in rib.ports] == [
        (p.name, p.center, p.orientation, p.width) for p in crossing.ports
    ]
    assert _same(cells.crossing_rib(), cells.crossing(cross_section="rib_cband"))


def test_repo_cells_raise_no_deprecation_warning() -> None:
    """Internal cells do not go through deprecated names."""
    gf.clear_cache()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for name in (
            "crossing",
            "crossing_rib",
            "mzi_lattice",
            "mzi_heater_loop",
            "heater",
        ):
            si220.PDK.cells[name]()


@pytest.mark.parametrize(
    ("cross_section", "span"),
    [
        ("strip_cband", 9.24),
        ("strip_oband", 8.47),
        ("rib_cband", 19.24),
        ("rib_oband", 19.24),
    ],
)
def test_crossing_ports_compatible(cross_section: str, span: float) -> None:
    """Ports keep the old names, order and orientations, at the arm ends.

    The strip crossings keep the old port spacing (the old fixed cells were these
    foundry crossings, placed off the origin); rib ports now sit on the arm ends
    of the 19.24 um rib crossing instead of 4.62 um from its centre.
    """
    component = cells.crossing(cross_section=cross_section)
    width = gf.get_cross_section(cross_section).width
    ports = {p.name: p for p in component.ports}
    assert list(ports) == ["o1", "o2", "o3", "o4"]
    assert [ports[n].orientation for n in ports] == [180, 90, 0, 270]
    assert all(p.width == pytest.approx(width) for p in ports.values())
    assert ports["o3"].x - ports["o1"].x == pytest.approx(span)
    assert ports["o2"].y - ports["o4"].y == pytest.approx(span)
    assert ports["o1"].y == ports["o3"].y == ports["o2"].x == ports["o4"].x == 0


@pytest.mark.parametrize("band", ["cband", "oband"])
@pytest.mark.parametrize("kind", ["strip", "rib"])
def test_crossing_custom_access(band: str, kind: str) -> None:
    """Changing the access width preserves the inner profile and all four faces."""
    xs = gf.get_cross_section(f"{kind}_{band}", width=0.5)
    name = "crossing_rib" if kind == "rib" else "crossing"
    c = si220.PDK.cells[name](cross_section=xs, length_straight=2)
    core = c.get_region("WG", merge=True)
    original = _template_regions(f"SOI220_{band}_TE_{kind}_crossing")[3, 0]
    inner = 3850 if (kind, band) == ("strip", "oband") else 4235
    centre = kf.kdb.Region(kf.kdb.Box(-inner, -inner, inner, inner))
    assert ((core ^ original) & centre).is_empty()

    # Check the entire straight, including the rib's built-in 5 µm.
    end = original.bbox().right + 2000
    start = end - (7000 if kind == "rib" else 2000)
    access = kf.kdb.Region(kf.kdb.Box(start, -250, end, 250))
    east = kf.kdb.Region(kf.kdb.Box(start, -end, end, end))
    assert ((core & east) ^ access).is_empty()
    assert (core ^ core.transformed(kf.kdb.Trans.R90)).is_empty()
    assert all(p.iwidth == 500 for p in c.ports)
    assert c.ports["o3"].ix == end
    if kind == "rib":
        slab = core.sized(5000) & kf.kdb.Region(core.bbox())
        assert (c.get_region("SLAB") ^ slab).is_empty()

    model = si220.PDK.models[name]
    for spec in (xs, c.settings.cross_section):
        response = model(cross_section=spec, wl=jnp.array([1.31, 1.55]))
        assert all(np.isnan(value).all() for value in response.values())


def test_crossing_width_limits() -> None:
    """A custom access must meet the process minimum and fit its arm."""
    with pytest.raises(ValueError, match="width"):
        cells.crossing(cross_section=si220.tech.strip_cband().copy(width=0.3))
    with pytest.raises(ValueError, match="crossing arm gap"):
        cells.crossing_rib(cross_section=si220.tech.rib_oband(width=8.958))


def test_heater_ports() -> None:
    """The heater has an electrical port on top of each pad (the old one had none)."""
    component = cells.heater()
    ports = {p.name: p for p in component.ports}
    assert set(ports) == {"e1", "e2"}
    pads = _regions(component)[41, 0]
    for port in ports.values():
        assert port.port_type == "electrical"
        assert port.orientation == 90
        assert port.width == pytest.approx(100)
        assert port.center[1] == pytest.approx(181)
        point = kf.kdb.DPoint(port.center[0], port.center[1] - 1)
        assert pads.interacting(
            kf.kdb.Region(kf.kdb.DBox(point, point).enlarged(0.01).to_itype(0.001))
        ).count()


def test_heater_mzi_pads() -> None:
    """The heater draws the MZI's larger pads straight on the leads."""
    component = cells.heater(pad_size=(200, 100), pad_pitch=250, pad_taper_length=0)
    assert component.dbbox().left == pytest.approx(-125)
    assert component.dbbox().top == pytest.approx(151)


@pytest.mark.parametrize(
    "settings",
    [
        {"pad_pitch": 100},  # pads touch
        {"pad_pitch": 109.999},  # gap 1 nm below the minimum
        {"length": 50},  # leads merge even though the pads are separate
        {"length": 61.999},  # gap at the wide ends of the leads
        {"length": 29, "width": 10, "lead_width": 4},  # gap at the filament
    ],
)
def test_heater_rejects_insufficient_pad_metal_gap(settings: dict) -> None:
    """The entire contact, including both ends of the lead, needs 10 um clearance."""
    with pytest.raises(ValueError, match=r"gap.*10\.0 um minimum"):
        cells.heater(**settings)


def test_heater_custom_pad_layer() -> None:
    """Other pad layers still require separate contacts, without the GDS 41 gap."""
    component = cells.heater(layer_pad=(201, 0), pad_pitch=105)
    assert component.get_region((201, 0)).merged().count() == 2
    with pytest.raises(ValueError, match="separate"):
        cells.heater(layer_pad=(201, 0), pad_pitch=100)


@pytest.mark.parametrize(
    "settings", [{"lead_length": 0}, {"pad_size": (100, 0)}, {"pad_taper_length": -1}]
)
def test_heater_rejects_degenerate_contacts(settings: dict) -> None:
    """Leads and pads need area, and tapers cannot run backwards."""
    with pytest.raises(ValueError, match="positive|non-negative"):
        cells.heater(**settings)


@pytest.mark.parametrize("length", [271.999, 272, 400])
def test_heater_rejects_disconnected_pads(length: float) -> None:
    """With no pad taper, a single point of contact or a gap leaves an open lead."""
    with pytest.raises(ValueError, match="overlap"):
        cells.heater(length=length, pad_taper_length=0)


@pytest.mark.parametrize(
    ("length", "pitch", "taper"),
    [(62, 110, 30), (240, 110, 0), (400, 120, 30)],
)
def test_heater_contact_geometry(length: float, pitch: float, taper: float) -> None:
    """Check the minimum gap, direct pad contact and a taper spanning an offset."""
    component = cells.heater(length=length, pad_pitch=pitch, pad_taper_length=taper)
    pads = component.get_region("PAD").merged()
    assert pads.count() == 2
    assert pads.space_check(component.kcl.to_dbu(10.0)).is_empty()
    assert pads.overlapping(component.get_region("HEATER")).count() == 2
    for name, sign in (("e1", -1), ("e2", 1)):
        assert component.ports[name].center == pytest.approx(
            ((length + sign * pitch) / 2, 151 + taper)
        )


@pytest.mark.parametrize("name", ["trans_rib10", "trans_rib20", "trans_rib50"])
def test_trans_rib_slab_tip_meets_minimum_feature_size(name: str) -> None:
    """The slab tip is as wide as the core, above the 250 nm minimum (GDS5)."""
    component = si220.PDK.cells[name]()
    slab = _regions(component)[5, 0]
    # As the Cornerstone deck checks it: 45 degree angle limit.
    assert slab.width_check(250, False, kf.kdb.Metrics.Euclidian, 45).is_empty()


@pytest.mark.parametrize("factory", [cells.mmi1x2, cells.mmi2x2])
@pytest.mark.parametrize("cross_section", ["strip_cband", "rib_cband"])
def test_mmi_half_grid_access(factory, cross_section: str) -> None:
    """An odd 701 nm taper pitch must still end in exact 450 nm ports."""
    component = factory(
        length_mmi=38, width_taper=0.351, gap_mmi=0.35, cross_section=cross_section
    )
    wg = component.get_region("WG").merged()
    edges = {edge.bbox() for edge in wg.edges().each()}
    for port in component.ports:
        x, y = port.icenter
        assert port.iwidth == 450
        assert kf.kdb.Box(x, y - 225, x, y + 225) in edges
    if factory is cells.mmi1x2:
        assert component.ports["o1"].iy == 0
    # Snapping the access centres must preserve the taper edges at the body.
    assert kf.kdb.Box(38000, -175, 38000, 175) in edges


@pytest.mark.parametrize("factory", [cells.mmi1x2, cells.mmi2x2])
def test_mmi_widening_taper_gap(factory) -> None:
    """A widening taper reaches its minimum gap at the ports."""
    xs = si220.tech.strip_oband(width=0.452)
    settings = dict(width_taper=0.4, gap_mmi=0.25, cross_section=xs)
    with pytest.raises(ValueError, match="MMI access gap.*0.2 um minimum"):
        factory(**settings)
    component = factory(width=0.45, **settings)
    upper, lower = [p for p in component.ports if p.orientation == 0]
    assert upper.iy - lower.iy - upper.iwidth == 200


def test_mmi_dimensions() -> None:
    """Run-50 MMI lengths and port offsets (the old ones were 31.0/40.0 um long)."""
    assert cells.mmi1x2().ports["o2"].x == pytest.approx(51.8)
    assert cells.mmi1x2().ports["o2"].y == pytest.approx(1.57)
    oband = cells.mmi1x2(cross_section="strip_oband")
    assert oband.ports["o2"].x == pytest.approx(60.1)
    assert oband.ports["o2"].y == pytest.approx(1.525)
    assert cells.mmi2x2().ports["o3"].y == pytest.approx(1.015)
    rib = cells.mmi1x2(cross_section="rib_cband")
    assert rib.ports["o1"].x == pytest.approx(-25)


################
# Models
################


def _db(value) -> float:
    return float(-20 * np.log10(np.abs(np.asarray(value)).ravel()[0]))


@pytest.mark.parametrize(
    ("cross_section", "wl", "loss"),
    [
        ("strip_cband", 1.55, 0.1195),
        ("rib_cband", 1.55, 0.12467),
        ("strip_oband", 1.31, 0.24359),
        ("rib_oband", 1.31, 0.2123),
    ],
)
def test_crossing_models_use_measured_loss(
    cross_section: str, wl: float, loss: float
) -> None:
    """The crossing model of each template crossing has its measured loss.

    No crosstalk; ``crossing_rib`` is the rib crossing's model.
    """
    s = si220.PDK.models["crossing"](wl=jnp.array([wl]), cross_section=cross_section)
    assert _db(s["o1", "o3"]) == pytest.approx(loss, abs=1e-6)
    assert ("o1", "o2") not in s
    if cross_section.startswith("rib"):
        rib = si220.PDK.models["crossing_rib"](
            wl=jnp.array([wl]), cross_section=cross_section
        )
        assert np.allclose(rib["o1", "o3"], s["o1", "o3"])


@pytest.mark.parametrize(
    ("cross_section", "wl", "measured"),
    [
        ("strip_cband", 1.55, 3.3056),
        ("rib_cband", 1.55, 3.0621),
        ("strip_oband", 1.31, 3.2885),
    ],
)
def test_mmi1x2_models_use_measured_loss(
    cross_section: str, wl: float, measured: float
) -> None:
    """At the band centre, each output is the measured per-MMI insertion loss."""
    s = si220.PDK.models["mmi1x2"](wl=jnp.array([wl]), cross_section=cross_section)
    assert _db(s["o1", "o2"]) == pytest.approx(measured, abs=1e-4)


def test_mmi2x2_model_uses_measured_bar_and_cross_loss() -> None:
    """C-band strip 2x2 MMI: bar 3.3673 dB, cross 3.3073 dB (p. 16)."""
    s = si220.PDK.models["mmi2x2"](wl=jnp.array([1.55]), cross_section="strip_cband")
    assert _db(s["o1", "o4"]) == pytest.approx(3.3673, abs=1e-4)
    assert _db(s["o1", "o3"]) == pytest.approx(3.3073, abs=1e-4)


def test_mmi_loss_can_be_overridden() -> None:
    """``loss_dB`` still sets the excess loss explicitly."""
    s = si220.PDK.models["mmi1x2"](wl=jnp.array([1.55]), loss_dB=1.0)
    assert _db(s["o1", "o2"]) == pytest.approx(1.0 + 10 * np.log10(2), abs=1e-4)


@pytest.mark.parametrize(
    ("model", "settings", "wl", "loss"),
    [
        (
            "bend_circular",
            {"radius": 5.0, "cross_section": "strip_cband"},
            1.55,
            0.013603,
        ),
        (
            "bend_circular",
            {"radius": 5.0, "cross_section": "strip_oband"},
            1.31,
            0.010597,
        ),
        (
            "bend_circular",
            {"radius": 25.0, "cross_section": "rib_cband"},
            1.55,
            0.030998,
        ),
        ("taper_mm2sm", {"cross_section": "strip_cband"}, 1.55, 0.11019),
        ("taper_mm2sm", {"cross_section": "rib_cband"}, 1.55, 0.13498),
        ("taper_rib_to_strip", {"cross_section": "rib_cband"}, 1.55, 0.068069),
    ],
)
def test_two_port_models_use_measured_loss(
    model: str, settings: dict, wl: float, loss: float
) -> None:
    """Bends and tapers lose the measured amount (their waveguide is lossless here).

    Each row is the model of a template cell's parametric cell at its settings.
    """
    s = si220.PDK.models[model](wl=jnp.array([wl]), **settings)
    assert _db(s["o1", "o2"]) == pytest.approx(loss, abs=1e-6)


@pytest.mark.parametrize(
    "name,section,table",
    [
        ("taper_rib_to_strip", "rib_cband", foundry.RIB_TO_STRIP_LOSS_DB),
        ("taper_mm2sm", "strip_cband", foundry.MM2SM_LOSS_DB["strip"]),
        ("taper_mm2sm", "rib_cband", foundry.MM2SM_LOSS_DB["rib"]),
    ],
)
def test_taper_loss_follows_measured_lengths(name, section, table) -> None:
    """Interpolate measured loss in dB and reject lengths outside the cutbacks."""
    model = si220.PDK.models[name]
    lengths, losses = np.asarray(table).T
    sweep = jnp.array([lengths[0] - 1, *lengths, lengths[:2].mean(), lengths[-1] + 1])
    through = model(wl=1.55, length=sweep, cross_section=section)["o1", "o2"]
    assert np.isnan(through[0]) and np.isnan(through[-1])
    np.testing.assert_allclose(
        -20 * np.log10(np.abs(through[1:-1])), [*losses, losses[:2].mean()], atol=1e-6
    )


def test_mzi_model_interferes_and_tunes() -> None:
    """The MZI model conserves power at most, has fringes, and the heater shifts them."""
    model = si220.PDK.models["mzi_heater_loop"]
    wl = jnp.linspace(1.54, 1.56, 401)
    s = model(wl=wl)
    total = np.abs(s["o1", "o2"]) ** 2 + np.abs(s["o1", "o3"]) ** 2
    assert np.all(total <= 1)
    lower = np.abs(np.asarray(s["o1", "o2"])) ** 2
    assert lower.max() - lower.min() > 0.5
    tuned = np.abs(np.asarray(model(wl=wl, voltage=0.5)["o1", "o2"])) ** 2
    assert not np.allclose(lower, tuned)


@pytest.mark.parametrize("name", sorted(TEMPLATE_MZIS))
def test_mzi_model_matches_its_netlist(name: str) -> None:
    """The flat MZI model equals a SAX simulation of the cell's netlist."""
    import jax
    import sax

    settings = TEMPLATE_MZIS[name]
    netlist = cells.mzi_heater_loop(**settings).get_netlist()
    circuit, _ = sax.circuit(netlist, models=si220.PDK.models)
    wl = jnp.linspace(1.545, 1.555, 11)
    simulated = jax.block_until_ready(circuit(wl=wl))
    flat = si220.PDK.models["mzi_heater_loop"](wl=wl, **settings)
    for port in ("o2", "o3"):
        assert np.allclose(simulated["o1", port], flat["o1", port], atol=1e-6)
