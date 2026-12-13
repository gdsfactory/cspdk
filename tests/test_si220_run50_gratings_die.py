"""Run-50 grating couplers and dies against the Cornerstone template and rules.

The rectangular gratings face west in cspdk and east in the template, so we
rotate the template cells by 180 degrees before the XOR. The focusing grating
keeps its east-facing input and is compared directly in test_si220_run50_fixed.
"""

from __future__ import annotations

import gdsfactory as gf
import jax
import jax.numpy as jnp
import klayout.db as kdb
import numpy as np
import pytest
from _run50 import template_region
from _schematic_checks import schematic_driven_cells

from cspdk import si220

LAYERS = [(3, 0), (4, 0), (5, 0), (6, 0), (39, 0), (41, 0), (99, 0), (100, 0)]
R180 = kdb.Trans(2, False, 0, 0)


@pytest.fixture(autouse=True)
def activate_pdk() -> None:
    """Activate the si220 PDK."""
    si220.PDK.activate()


def _region(component: gf.Component, layer: tuple[int, int]) -> kdb.Region:
    index = component.kcl.layout.layer(*layer)
    return kdb.Region(component.begin_shapes_rec(index))


# Template grating cells and the cross-section that reproduces each.
GRATINGS = {
    "SOI220_cband_TE_strip_GC": "strip_cband",
    "SOI220_cband_TE_rib_GC": "rib_cband",
    "SOI220_oband_TE_strip_GC": "strip_oband",
    "SOI220_oband_TE_rib_GC": "rib_oband",
}
# Template die outlines and the cells that reproduce them, with their size.
DIES = {
    "Cell0_SOI_Full_Institution": (si220.cells.die, (11470, 4900)),
    "Cell0_SOI_Half_Institution": (si220.cells.die_half, (5500, 4900)),
}


def _assert_grating_matches(component: gf.Component, name: str) -> None:
    for layer in LAYERS:
        ours = _region(component, layer)
        theirs = template_region(name, layer).transformed(R180)
        assert (ours ^ theirs).is_empty(), (name, layer)
    assert component.ports["o1"].center == (0, 0)
    assert component.ports["o1"].orientation == 180


@pytest.mark.parametrize("name", sorted(GRATINGS))
def test_grating_coupler_matches_template(name: str) -> None:
    """The rectangular grating with the cross-section equals the template cell."""
    component = si220.cells.grating_coupler_rectangular(cross_section=GRATINGS[name])
    _assert_grating_matches(component, name)


def test_rib_partial_is_the_cband_rib_grating() -> None:
    """The rib C-band grating has the 0.63 um period of the foundry cell."""
    component = si220.cells.grating_coupler_rectangular_rib()
    assert component.info["period"] == 0.63
    assert component.info["n_periods"] == 60
    _assert_grating_matches(component, "SOI220_cband_TE_rib_GC")


@pytest.mark.parametrize("length_straight", [0.0, 0.01, 0.042])
def test_oband_rib_slab_at_short_input(length_straight: float) -> None:
    """The O-band slab starts flush with o1 even with less than 42 nm of input."""
    component = si220.cells.grating_coupler_rectangular(
        cross_section="rib_oband", length_straight=length_straight
    )
    slab = _region(component, (5, 0))
    assert slab.bbox().left == component.kcl.to_dbu(component.ports["o1"].x)
    assert _width(slab, 250).is_empty()


@pytest.mark.parametrize("start", [-0.001, 355.0])
def test_rib_slab_start_outside_taper(start: float) -> None:
    """An explicit slab start must lie between the input port and the miter."""
    with pytest.raises(ValueError, match="slab_taper_start"):
        si220.cells.grating_coupler_rectangular(
            cross_section="rib_oband", slab_taper_start=start
        )


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"n_periods": 0}, "n_periods"),
        ({"n_periods": 80}, "length_grating"),
        ({"period": 0.701, "cross_section": "rib_cband"}, "length_grating"),
        ({"period": 0}, "period"),
        ({"fill_factor": 1}, "fill_factor"),
        ({"length_grating": 37.826}, "length_grating"),  # last tooth 1 nm past WG
        ({"grating_offset": -0.1}, "grating_offset"),
        ({"grating_overhang": -0.1}, "grating_overhang"),
        ({"length_straight": -0.1}, "length_straight"),
        ({"length_taper": 0}, "length_taper"),
        ({"width_grating": 0}, "width_grating"),
    ],
)
def test_rectangular_grating_rejects_invalid_array(
    settings: dict, message: str
) -> None:
    """Every tooth must lie over the full-width section of silicon."""
    with pytest.raises(ValueError, match=message):
        si220.cells.grating_coupler_rectangular(**settings)


def test_rectangular_grating_fits_longer_array() -> None:
    """The 80th C-band tooth can end exactly at the end of the silicon."""
    component = si220.cells.grating_coupler_rectangular(
        n_periods=80, length_grating=50.427
    )
    teeth = _region(component, (6, 0))
    core = _region(component, (3, 0))
    assert (teeth & core).count() == 80
    assert teeth.bbox().right == core.bbox().right


def test_focusing_grating_custom_profile() -> None:
    """Read three specified widths and two gaps back from a cut down the axis."""
    c = si220.cells.grating_coupler_focusing_apodized(
        radius=30, taper_angle=32, widths=(0.22, 0.26, 0.32), gaps=(0.31, 0.35)
    )
    teeth = _region(c, (6, 0))
    assert teeth.count() == 3
    assert (teeth ^ teeth.transformed(kdb.Trans.M0)).is_empty()
    # The focus is 225 nm / tan(16 degrees) = 785 nm from the input.
    cut = teeth & kdb.Region(kdb.Box(-40_000, -1, 0, 1))
    assert sorted((t.bbox().left, t.bbox().right) for t in cut.each()) == [
        (-30_675, -30_355),
        (-30_005, -29_745),
        (-29_435, -29_215),
    ]
    assert _region(c, (3, 0)).bbox().left == -35_675
    assert c.ports["o1"].center == (0, 0)
    assert c.ports["o1"].orientation == 0
    assert c.ports["o2"].center == pytest.approx(
        (teeth.bbox().to_dtype(c.kcl.dbu).center().x, 0), abs=c.kcl.dbu
    )
    assert c.ports["o2"].orientation == 180


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"widths": (0.3, 0.4), "gaps": ()}, "one gap"),
        ({"widths": (0.19,), "gaps": ()}, "trench width"),
        ({"widths": (0.3, 0.4), "gaps": (0.24,)}, "grating gap"),
        ({"radius": 9}, "radius"),
        ({"taper_angle": 0}, "taper angle"),
        ({"cross_section": "rib_cband"}, "C-band strip"),
        ({"cross_section": "strip_oband"}, "C-band strip"),
    ],
)
def test_focusing_grating_invalid_geometry(settings: dict, message: str) -> None:
    """Only the C-band strip template is available."""
    with pytest.raises(ValueError, match=message):
        si220.cells.grating_coupler_focusing_apodized(**settings)


@pytest.mark.parametrize("name", sorted(DIES))
def test_die_outlines_match_template(name: str) -> None:
    """The full and half design-area outlines equal the template ones."""
    factory, size = DIES[name]
    component = factory()
    for layer in LAYERS:
        ours = _region(component, layer)
        theirs = template_region(name, layer)
        assert (ours ^ theirs).is_empty(), layer
    assert (component.xsize, component.ysize) == size


def test_die_defaults_to_the_full_design_area() -> None:
    """``die`` is the full design area, ``die_half`` the half one."""
    assert si220.cells.die().dbbox().width() == 11470
    assert si220.cells.die().dbbox().height() == 4900
    assert si220.cells.die_half().dbbox().width() == 5500


def test_packaging_template_matches() -> None:
    """``die_with_pads`` is the template's packaging cell.

    Gratings, pads and outline match exactly; the loopback arcs to within 1 nm.

    The template's loopback arcs are discretised differently (370 and 374 segments
    on the two edges of a 180 degree arc), so their XOR is a sub-nanometre sliver.
    """
    name = "Cell0_SOI220_cband_TE_Full_Packaging_Template"
    component = si220.cells.die_with_pads()
    for layer in LAYERS:
        xor = _region(component, layer) ^ template_region(name, layer)
        if layer == (3, 0):
            assert xor.sized(-1).is_empty()
            assert xor.area() * 1e-6 < 0.5
        else:
            assert xor.is_empty(), layer


def test_packaging_template_ports() -> None:
    """14 open gratings per side at x = +-4923 um and 31 pads per side."""
    component = si220.cells.die_with_pads()
    optical = sorted(
        (p.center for p in component.ports.filter(port_type="optical")),
        key=lambda c: (c[0], c[1]),
    )
    ys = [-1625 + 250 * i for i in range(14)]
    assert optical == [(-4923, y) for y in ys] + [(4923, y) for y in ys]
    electrical = list(component.ports.filter(port_type="electrical"))
    assert len(electrical) == 62
    xs = sorted({p.center[0] for p in electrical})
    assert xs == [-4615 + 300 * i for i in range(31)]


######################
# Cornerstone rules (Table 6 and the v3.1 pre-DRC deck), in pure klayout.db
######################

# klayout's default metrics is euclidean, like the deck's.


def _width(region: kdb.Region, d: int) -> kdb.EdgePairs:
    return region.width_check(d - 1, ignore_angle=45)


def _space(region: kdb.Region, d: int) -> kdb.EdgePairs:
    return region.space_check(d - 1, ignore_angle=45)


def drc(component: gf.Component) -> dict[str, int]:
    """Count violations of the deck rules on the layers cspdk si220 draws."""
    wg = _region(component, (3, 0)).merged()
    slab = _region(component, (5, 0)).merged()
    gra = _region(component, (6, 0)).merged()
    pad = _region(component, (41, 0)).merged()
    label = _region(component, (100, 0)).merged()
    # Gaps in GDS 6 narrower than 350 nm may be at most 20 um long.
    narrow = gra.space_check(350).polygons()
    long_narrow = narrow.with_area(int(0.25 * 20.001 * 1e6), None, False) & (
        narrow.with_perimeter(int(2 * (0.35 + 20.001) * 1e3), None, False)
    )
    overlap = gra.not_outside(wg) & gra.inside(wg.sized(200))
    counts = {
        "GDS6 width < 200 nm": _width(gra, 200).count(),
        "GDS6 gap < 250 nm": _space(gra, 250).count(),
        "GDS6 gap < 350 nm longer than 20 um": long_narrow.count(),
        "GDS6 overlaps GDS3 by < 200 nm": overlap.count(),
        "GDS3 width < 350 nm": _width(wg, 350).count(),
        "GDS3 gap < 200 nm": _space(wg, 200).count(),
        "GDS5 width < 250 nm": _width(slab, 250).count(),
        "GDS5 gap < 250 nm": _space(slab, 250).count(),
        "GDS41 width < 2 um": _width(pad, 2000).count(),
        "GDS41 gap < 10 um": _space(pad, 10000).count(),
        "GDS100 width < 250 nm": _width(label, 250).count(),
        "GDS100 gap < 250 nm": _space(label, 250).count(),
    }
    return {rule: n for rule, n in counts.items() if n}


@pytest.mark.parametrize(
    "name",
    [
        "grating_coupler_rectangular",
        "grating_coupler_rectangular_rib",
        "grating_coupler_elliptical",
        "text_rectangular",
        "text_rectangular_multi_layer",
        "die",
        "die_half",
        "die_with_pads",
    ],
)
def test_cell_passes_cornerstone_rules(name: str) -> None:
    """The default cell passes the deck rules on the layers it draws."""
    assert drc(si220.PDK.get_component(name)) == {}


@pytest.mark.parametrize("cross_section", sorted(set(GRATINGS.values())))
def test_rectangular_grating_passes_rules_in_every_band(cross_section: str) -> None:
    """The rectangular grating of every template cell passes the deck rules."""
    component = si220.cells.grating_coupler_rectangular(cross_section=cross_section)
    assert drc(component) == {}


@pytest.mark.parametrize("cross_section", ["strip_oband", "rib_oband", "rib_cband"])
def test_elliptical_grating_passes_rules_in_every_band(cross_section: str) -> None:
    """The ridge width keeps the elliptical grating within the deck rules."""
    component = si220.cells.grating_coupler_elliptical(cross_section=cross_section)
    assert drc(component) == {}


def test_rules_catch_the_old_geometry() -> None:
    """The checks see the violations the deck reported before the Run-50 update."""
    flush_teeth = si220.cells.grating_coupler_rectangular(grating_overhang=0)
    assert "GDS6 overlaps GDS3 by < 200 nm" in drc(flush_teeth)
    narrow_ridges = si220.cells.grating_coupler_elliptical(grating_line_width=0.315)
    assert "GDS6 gap < 350 nm longer than 20 um" in drc(narrow_ridges)
    pad_text = si220.cells.text_rectangular(layer="PAD")
    assert "GDS41 gap < 10 um" in drc(pad_text)


######################
# Models
######################


@pytest.mark.parametrize(
    ("name", "wl0", "loss", "one_db_width"),
    [
        ("SOI220_cband_TE_strip_GC", 1.565, 6.0, 0.035),
        ("SOI220_cband_TE_rib_GC", 1.565, 6.0, 0.035),
        ("SOI220_oband_TE_strip_GC", 1.315, 5.5, 0.030),
        ("SOI220_oband_TE_rib_GC", 1.315, 5.5, 0.030),
    ],
)
def test_grating_models_match_template_data(
    name: str, wl0: float, loss: float, one_db_width: float
) -> None:
    """Measured Run-50 data of template grating ``name``: centre loss, 1 dB width.

    The model is the rectangular grating's, with the template cell's cross-section.
    """
    model = si220.PDK.models["grating_coupler_rectangular"]
    cross_section = GRATINGS[name]
    peak = model(wl=wl0, cross_section=cross_section)["o1", "o2"]
    assert -20 * np.log10(abs(peak)) == pytest.approx(loss)
    edge = model(wl=wl0 + one_db_width / 2, cross_section=cross_section)["o1", "o2"]
    assert -20 * np.log10(abs(edge)) == pytest.approx(loss + 1, abs=1e-6)


@pytest.mark.parametrize(
    ("shape", "change"),
    [
        ("rectangular", {"period": 0.625}),
        ("rectangular", {"n_periods": 58}),
        ("rectangular", {"fill_factor": 0.48}),
        ("rectangular", {"length_taper": 375}),
        ("rectangular", {"width_grating": 11}),
        ("rectangular", {"length_grating": 44}),
        ("rectangular", {"grating_offset": 0.5}),
        ("rectangular", {"grating_overhang": 0.6}),
        ("rectangular", {"length_straight": 10}),
        ("rectangular", {"slab_taper_start": 4}),
        ("elliptical", {"wavelength": 1.50}),
        ("elliptical", {"grating_line_width": 0.36}),
    ],
)
def test_grating_schematic_rejects_unmeasured_geometry(shape, change):
    """A layout edit cannot silently reuse the nominal spectrum."""
    pdk = si220.PDK
    name = f"grating_coupler_{shape}"
    (entry,) = dict(schematic_driven_cells(pdk))[name].get_metadata().models
    settings = pdk.cells[name](cross_section="rib_cband", **change).settings
    params = {param: settings[key] for key, param in entry["params"].items()}
    result = pdk.models[entry["name"]](wl=jnp.array([1.55, 1.565]), **params)
    for value in result.values():
        assert np.isnan(value).all()


@pytest.mark.parametrize(
    "shape", ["rectangular", "rectangular_strip", "rectangular_rib", "elliptical"]
)
@pytest.mark.parametrize(
    "profile,change",
    [("strip_cband", {"width": 0.7}), ("rib_oband", {"bbox_offsets": (3.0,)})],
)
def test_grating_model_requires_template_cross_section(shape, profile, change):
    """Changing the input core or slab invalidates the measured fit."""
    model = si220.PDK.models[f"grating_coupler_{shape}"]
    nominal = gf.get_cross_section(profile)
    assert np.isfinite(model(cross_section=nominal)["o1", "o2"]).all()
    spec = {"cross_section": profile, "settings": change}
    custom = gf.get_cross_section(spec)
    for xs in (spec, custom, custom.name):
        response = model(wl=jnp.array([1.31, 1.55]), cross_section=xs)
        assert all(np.isnan(value).all() for value in response.values())


@pytest.mark.parametrize("kind", ["strip", "rib"])
@pytest.mark.parametrize("band,period,count", [("cband", 0.63, 60), ("oband", 0.5, 80)])
def test_grating_period_sweep(kind, band, period, count):
    """An explicit template matches the band default, including under JIT."""
    xs = f"{kind}_{band}"
    models = si220.PDK.models
    model = models["grating_coupler_rectangular"]
    wl = 1.565 if band == "cband" else 1.315

    def sweep(p):
        return model(wl=wl, cross_section=xs, period=p, n_periods=count)["o1", "o2"]

    nominal = model(wl=wl, cross_section=xs)["o1", "o2"]
    values = jax.jit(sweep)(jnp.array([period, period - 0.001]))
    np.testing.assert_allclose(values[0], nominal)
    assert np.isnan(values[1])
    alias = models[f"grating_coupler_rectangular_{kind}"]
    assert np.isnan(alias(cross_section=xs, n_periods=count - 1)["o1", "o2"]).all()
