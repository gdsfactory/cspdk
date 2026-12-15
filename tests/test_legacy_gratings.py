"""Check the January 2024 gratings against the original all-platform library."""

from pathlib import Path

import klayout.db as kdb
import pytest
from _foundry import foundry_region

from cspdk import si340, si500
from cspdk.si340 import legacy

_TEMPLATE = (
    Path(__file__).parents[1]
    / "references"
    / "CORNERSTONE-GDSII-Template_All-Platforms_Jan_2024-1.gds"
)


@pytest.mark.parametrize(
    ("platform", "name", "prefix", "layers"),
    [
        (si340, "grating_coupler_tm_rc", "SOI340nm_1550nm_TM_RIB", (3, 5, 6)),
        (si340, "grating_coupler_tm_ro", "SOI340nm_1310nm_TM_RIB", (3, 5, 6)),
        (si500, "grating_coupler_tm_rc", "SOI500nm_1550nm_TM_RIB", (3, 5, 6)),
        (
            si340,
            "grating_coupler_apodised_sc",
            "SOI340nm_1550nm_TE_STRIP_Apodised",
            (3, 60, 61),
        ),
        (
            si340,
            "grating_coupler_apodised_rc",
            "SOI340nm_1550nm_TE_RIB_Apodised",
            (3, 5, 60, 61),
        ),
    ],
)
def test_january_grating(platform, name, prefix, layers):
    """Match every layer after one rotation about the input waveguide."""
    platform.PDK.activate()
    if "Apodised" in prefix:
        assert name not in platform.PDK.cells
        with pytest.warns(UserWarning, match="Reference only"):
            c = getattr(legacy, name)()
        polarization = "te"
    else:
        c = platform.PDK.cells[name]()
        polarization = "tm"
    assert "models" not in c.info
    assert "fiber_angle" not in c.info
    assert c.info["polarization"] == polarization
    assert c.ports["o2"].port_type == f"vertical_{polarization}"
    assert set(c.layers) == {(layer, 0) for layer in layers}
    cell = prefix + "_Grating_Coupler"
    core, dbu = foundry_region(_TEMPLATE, 3, cell)
    assert dbu == pytest.approx(c.kcl.dbu)
    anchor = core.bbox()
    transform = kdb.Trans(2, False, anchor.right, anchor.center().y)
    for layer in layers:
        ref, _ = foundry_region(_TEMPLATE, layer, cell)
        delta = c.get_region((layer, 0)) ^ ref.transformed(transform)
        assert delta.is_empty(), (layer, str(delta)[:400])


def test_legacy_parameters():
    """Changing the uniform tail preserves all eleven chirped trenches."""
    si340.PDK.activate()
    with pytest.warns(UserWarning, match="Reference only"):
        c = legacy.grating_coupler_apodised_sc(n_uniform=4, period=0.65, trench=0.25)
    assert c.get_region((60, 0)).count() == 15
    with pytest.raises(ValueError, match="length_grating"):
        si340.cells.grating_coupler_tm_rc(n_periods=100)


@pytest.mark.parametrize(
    "factory", [si340.cells.grating_coupler_tm_rc, si340.cells.grating_coupler_tm_ro]
)
def test_tm_parameters(factory):
    """Retain the grating design rules for TM parameter sweeps."""
    si340.PDK.activate()
    c = factory(width=0.5, n_periods=12, grating_offset=3)
    assert c.ports["o1"].width == 0.5
    teeth = c.get_region("GRA")
    assert teeth.count() == 12
    assert teeth.bbox().left == c.kcl.to_dbu(353.0)
    with pytest.raises(ValueError, match="tooth width"):
        factory(fill_factor=0.1)


@pytest.mark.parametrize(
    "factory", [si340.cells.grating_coupler_tm_rc, legacy.grating_coupler_apodised_rc]
)
def test_nonfinite_grating_dimensions(factory):
    """Reject invalid pitches before grid snapping can create invalid polygons."""
    si340.PDK.activate()
    with pytest.raises(ValueError, match="finite"):
        factory(period=float("nan"))
