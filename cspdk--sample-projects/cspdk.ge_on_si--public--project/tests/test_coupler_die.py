"""Test the Ge-on-Si directional coupler measurement map and facet order."""

import csv

import klayout.db as kdb
import pytest
from cspdk.ge_on_si import LAYER, PDK

from mycspdk.samples import coupler_die


@pytest.mark.skipif(
    not coupler_die.AVAILABLE, reason="Needs the Ge-on-Si coupler model"
)
def test_coupler_die(tmp_path):
    """Check all optical paths and the two readouts for a lower west launch."""
    PDK.activate()
    chip = coupler_die.coupler_die()
    rib = chip.get_region(LAYER.WG, merge=True)
    assert rib.count() == 34
    assert len(chip.ports) == 68
    assert (rib - chip.get_region(LAYER.FLOORPLAN)).is_empty()
    assert (rib.sized(20_000) & chip.get_region(LAYER.LBL)).is_empty()
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    assert rib.space_check(700).is_empty()

    # Physical ribs must never cross. Light transfers across the coupling gap.
    for row in range(17):
        for side, offset in (("lower", -125), ("upper", 125)):
            west = chip.ports[f"west_{row}_{side}"]
            east = chip.ports[f"east_{row}_{side}"]
            y = (row - 8) * 500 + offset
            assert west.dcenter == (-5735, y)
            assert east.dcenter == (5735, y)
            assert west.width == east.width == 10.5
            start = kdb.Point(-5_720_000, west.iy)
            finish = kdb.Point(5_720_000, east.iy)
            assert any(p.inside(start) and p.inside(finish) for p in rib.each())

    path = tmp_path / "coupler.csv"
    coupler_die.write_measurements(chip, path)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 17
    assert float(rows[0]["simulated_total_over_ref"]) == 1
    for row, (gap, length) in zip(rows[1:], coupler_die.SWEEP, strict=True):
        assert int(row["gap_nm"]) == round(gap * 1000)
        assert int(row["length_um"]) == length
        assert float(row["cross_y_um"]) - float(row["through_y_um"]) == 250
        assert row["input_y_um"] == row["through_y_um"]
        s = PDK.models["coupler"](length=length, gap=gap, loss=0)
        cross = float(abs(s["o1", "o3"]) ** 2)
        total = cross + float(abs(s["o1", "o4"]) ** 2)
        assert float(row["simulated_total_over_ref"]) == pytest.approx(total, abs=1e-5)
        assert float(row["simulated_cross_fraction"]) == pytest.approx(
            cross / total, abs=1e-5
        )
