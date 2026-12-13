"""Compare optical masks directly with the fixed CORNERSTONE library cells."""

from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import pytest
from _foundry import FOUNDRY, foundry_region

from cspdk import si340, si500, sin200, sin300

REF = Path(__file__).resolve().parents[1] / "references"
SOI = REF / "CORNERSTONE-GDSII-Template_All-Platforms_Jan_2024-1.gds"
NITRIDE = REF / "december-2026"
MPW4 = NITRIDE / "CORNERSTONE-Silicon-Nitride-Visible-MPW-4-GDS-Template.gds"
MPW14 = NITRIDE / "CORNERSTONE-Silicon-Nitride-MPW-14-GDS-Template.gds"


@pytest.mark.parametrize(
    ("platform", "band", "template", "prefix"),
    [
        (sin200, "n520", MPW4, "SiN200_520nm"),
        (sin200, "n638", MPW4, "SiN200_638nm"),
        (sin200, "n780", MPW4, "SiN200_780nm"),
        (sin300, "no", MPW14, "SiN300_1310nm"),
        (sin300, "nc", MPW14, "SiN300_1550nm"),
    ],
)
@pytest.mark.parametrize(
    ("factory", "suffix"),
    [
        ("straight", "waveguide"),
        ("grating_coupler_rectangular", "GC"),
        ("mmi1x2", "1x2_MMI"),
        ("mmi2x2", "2x2_MMI"),
    ],
)
def test_nitride_template(platform, band, template, prefix, factory, suffix):
    """MPW 4 and 14 put the MMI body at x=0 and the grating to the left."""
    platform.PDK.activate()
    name = f"{prefix}_TE_strip_{suffix}"
    # The 270 nm guide is only allowed for runs up to 20 um in MPW 4.
    length = 20 if band == "n520" else 100
    settings = {"length": length} if factory == "straight" else {}
    component = getattr(platform.cells, f"{factory}_{band}")(**settings)
    layers = {(203, 0), (204, 0)} if suffix == "GC" else {(203, 0)}
    assert set(component.layers) == layers
    for layer in layers:
        reference, dbu = foundry_region(template, layer[0], name)
        assert dbu == component.kcl.dbu
        if suffix == "GC":
            reference = reference.transformed(kdb.Trans.M90)
        elif factory == "straight" and band == "n520":
            reference &= kdb.Region(kdb.Box(0, -1000, 20000, 1000))
        assert (component.get_region(layer) ^ reference).is_empty(), (name, layer)


def test_sin300_legacy_grating():
    """Exercise the original 22-period design alongside the MPW 14 defaults."""
    sin300.PDK.activate()
    path = FOUNDRY / "sin300" / "SiN300nm_1550nm_TE_STRIP_Grating_Coupler_v1p2.gds"
    c = sin300.cells.grating_coupler_rectangular_nc(
        n_periods=22,
        length_taper=300,
        width_grating=15,
        length_grating=50,
        grating_offset=11.62,
    )
    assert set(c.layers) == {(203, 0), (204, 0)}
    for layer in c.layers:
        reference, dbu = foundry_region(path, layer[0])
        assert dbu == c.kcl.dbu
        assert (c.get_region(layer) ^ reference).is_empty()


SOI_BANDS = [
    (si340, "sc", "SOI340nm_1550nm_TE_STRIP"),
    (si340, "so", "SOI340nm_1310nm_TE_STRIP"),
    (si500, "rc", "SOI500nm_1550nm_TE_RIB"),
]
# The 2024 rib templates use 450/400 nm access guides. The current Si340
# rib has an 800 nm core and only a C-band preset.
SOI_2024 = [
    *SOI_BANDS,
    (si340, "sc", "SOI340nm_1550nm_TE_RIB"),
    (si340, "so", "SOI340nm_1310nm_TE_RIB"),
]


@pytest.mark.parametrize(("platform", "band", "prefix"), SOI_2024)
def test_soi_grating_template(platform, band, prefix):
    """Align both optical masks to the waveguide port, keeping the tooth offset."""
    platform.PDK.activate()
    name = f"{prefix}_Grating_Coupler"
    factory = getattr(platform.cells, f"grating_coupler_rectangular_{band}")
    if platform is si340 and prefix.endswith("RIB"):
        width = 0.45 if band == "sc" else 0.40
        component = factory(cross_section=si340.tech.xs_rc340(width=width))
    else:
        component = factory()
    core, dbu = foundry_region(SOI, 3, name)
    assert dbu == pytest.approx(component.kcl.dbu)
    teeth, _ = foundry_region(SOI, 6, name)
    origin = core.bbox()
    align = kdb.Trans(2, False, origin.right, origin.center().y)
    for layer, mask in [("WG", core), ("GRA", teeth)]:
        assert (component.get_region(layer) ^ mask.transformed(align)).is_empty(), layer


@pytest.mark.parametrize(("platform", "band", "prefix"), SOI_2024)
@pytest.mark.parametrize(("factory", "kind"), [("mmi1x2", "2x1"), ("mmi2x2", "2x2")])
def test_soi_mmi_with_port_straights(platform, band, prefix, factory, kind):
    """Rebuild the entire foundry core, including 10 um at every MMI port."""
    platform.PDK.activate()
    c = gf.Component()
    mmi_factory = getattr(platform.cells, f"{factory}_{band}")
    straight = getattr(platform.cells, f"straight_{band}")
    name = f"{prefix}_{kind}_MMI"
    reference, dbu = foundry_region(SOI, 3, name)
    slab = None
    assert dbu == pytest.approx(c.kcl.dbu)
    if platform is si340 and prefix.endswith("RIB"):
        xs = si340.tech.xs_rc340(width=0.45 if band == "sc" else 0.40)
        length, gap = {
            ("sc", "2x1"): (36.0, 1.55),
            ("sc", "2x2"): (49.0, 0.53),
            ("so", "2x1"): (43.7, 1.51),
            ("so", "2x2"): (58.3, 0.50),
        }[band, kind]
        mmi = c << mmi_factory(cross_section=xs, length_mmi=length, gap_mmi=gap)
        stub = straight(length=10, cross_section=xs)
        slab, _ = foundry_region(SOI, 5, name)
        if band == "sc" and kind == "2x1":
            reference = reference.transformed(kdb.Trans.M90)
            slab = slab.transformed(kdb.Trans.M90)
    else:
        mmi = c << mmi_factory()
        stub = straight(length=10)
    for port in mmi.ports:
        (c << stub).connect("o1", port)
    actual = c.get_region("WG")
    dx = reference.bbox().left - actual.bbox().left
    actual.move(dx, 0)
    assert (actual ^ reference).is_empty()
    if slab is not None:
        # Use the same alignment as the core. Taper offsets round at the grid.
        actual_slab = c.get_region("SLAB").moved(dx, 0)
        assert (actual_slab ^ slab).sized(-1).is_empty()


@pytest.mark.parametrize(
    ("platform", "band", "prefix"),
    [*SOI_BANDS, (si340, "rc", "SOI340nm_1550nm_TE_RIB")],
)
def test_soi_waveguide(platform, band, prefix):
    """Compare the waveguides with the platform-specific 100 um fixtures."""
    platform.PDK.activate()
    path = FOUNDRY / platform.__name__.split(".")[-1] / f"{prefix}_Waveguide.gds"
    c = getattr(platform.cells, f"straight_{band}")(length=100)
    reference, dbu = foundry_region(path, 3)
    assert dbu == c.kcl.dbu
    assert (c.get_region("WG") ^ reference).is_empty()
    if platform is si340 and band == "rc":
        slab, _ = foundry_region(path, 5)
        assert (c.get_region("SLAB") ^ slab).is_empty()


def test_si340_transition_at_drawn_length():
    """The fixed GDS extends 13 nm beyond the nominal 200 um transition."""
    si340.PDK.activate()
    path = FOUNDRY / "si340" / "SOI340nm_1550nm_TE_RIB_to_STRIP.gds"
    c = si340.cells.taper_rib_to_strip(length=200.013)
    assert set(c.layers) == {(3, 0), (5, 0)}
    for layer in c.layers:
        reference, dbu = foundry_region(path, layer[0])
        assert dbu == c.kcl.dbu
        assert (c.get_region(layer) ^ reference).is_empty()
