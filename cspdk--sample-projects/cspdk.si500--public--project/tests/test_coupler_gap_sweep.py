"""Check the physical fibre-to-fibre paths on the Si500 test die."""

import csv

import klayout.db as kdb
import pytest
from cspdk.si500 import LAYER, PDK

from mycspdk.samples.coupler_gap_sweep import (
    coupler_gap_sweep,
    cross_fraction,
    write_measurements,
)


def test_cross_fraction():
    """Recover a synthetic 80/20 split with unequal launch and collection gains."""
    w1, w2, e1, e2 = 0.5, 0.3, 0.1, 0.4
    split = cross_fraction(w1 * 0.8 * e1, w1 * 0.2 * e2, w2 * 0.8 * e2, w2 * 0.2 * e1)
    assert split == pytest.approx(0.2)
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive"):
            cross_fraction(1, 1, 1, invalid)


@pytest.mark.parametrize(
    "settings",
    [{}, {"gaps": (0.200, 0.250)}, {"cross_section": "xs_ro500", "gaps": (0.236,)}],
)
def test_fibre_connections(settings):
    """Every waveguide connects the intended pair of gratings on the drawn mask."""
    PDK.activate()
    chip = coupler_gap_sweep(**settings)
    assert (chip.dxsize, chip.dysize) == pytest.approx((11470, 4900))
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    assert len(chip.ports.filter(port_type="vertical_te")) == 32
    wg = chip.get_region(LAYER.WG).merged()
    assert (chip.get_region(LAYER.LBL) & wg).is_empty()
    assert wg.space_check(chip.kcl.to_dbu(0.2)).is_empty()
    paths = [
        sorted(p.name for p in chip.ports if polygon.inside(kdb.Point(*p.icenter)))
        for polygon in wg.each()
    ]
    expected = [[f"E{i}", f"W{i}"] for i in range(14)]
    expected += [[f"{side}_loop_north", f"{side}_loop_south"] for side in "EW"]
    assert sorted(paths) == sorted(expected)


def test_sweep_draws_requested_gaps():
    """A vertical cut through the coupling regions reads the gaps in row order."""
    PDK.activate()
    gaps = (0.200, 0.230, 0.250)
    chip = coupler_gap_sweep(gaps=gaps)
    wg = chip.get_region(LAYER.WG)
    cut = wg & kdb.Region(kdb.Box(-1, wg.bbox().bottom, 1, wg.bbox().top))
    rows = sorted((p.bbox() for p in cut.each()), key=lambda box: box.bottom)
    assert len(rows) == 14
    for i, gap in enumerate(gaps):
        lower, upper = rows[2 * i + 1 : 2 * i + 3]
        assert upper.bottom - lower.top == chip.kcl.to_dbu(gap)


@pytest.mark.parametrize("gaps", [(), (0.25,) * 7])
def test_sweep_capacity(gaps):
    PDK.activate()
    with pytest.raises(ValueError, match="one to six"):
        coupler_gap_sweep(gaps=gaps)


@pytest.mark.parametrize(
    "settings, expected_gaps",
    [
        ({}, (236, 250, 275, 300, 350, 400)),
        ({"gaps": (0.2755, 0.236, 0.2755), "length": 17.5}, (276, 236, 276)),
        ({"gaps": (0.236,), "cross_section": "xs_ro500"}, (236,)),
    ],
)
def test_measurement_paths(settings, expected_gaps, tmp_path):
    """Both launches use the drawn gap, including repeated and rounded values."""
    PDK.activate()
    chip = coupler_gap_sweep(**settings)
    path = tmp_path / "coupler_paths.csv"
    write_measurements(chip, path)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_input = {r["input"]: r for r in rows}
    assert len(by_input) == len(rows) == 16
    expected_xs = settings.get("cross_section", "xs_rc500")
    assert {r["cross_section"] for r in rows} == {expected_xs}
    assert set(by_input) | {r["through"] for r in rows} == {p.name for p in chip.ports}

    for side in ("W", "E"):
        loop = by_input[f"{side}_loop_south"]
        assert loop["kind"] == "loopback"
        assert loop["through"] == f"{side}_loop_north"

    for i in range(14):
        row = by_input[f"W{i}"]
        assert row["through"] == f"E{i}"
        if 1 <= i <= 2 * len(expected_gaps):
            assert row["kind"] == "coupler"
            assert row["cross"] == f"E{i + 1 if i % 2 else i - 1}"
            assert int(row["gap_nm"]) == expected_gaps[(i - 1) // 2]
            assert float(row["length_um"]) == settings.get("length", 20.0)
        else:
            assert row["kind"] == "reference"
    for row in rows:
        if row["kind"] != "coupler":
            assert row["gap_nm"] == row["length_um"] == row["cross"] == ""
