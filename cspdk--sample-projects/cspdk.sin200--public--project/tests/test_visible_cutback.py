"""Check cutback lengths, routing and the loss estimate."""

import klayout.db as kdb
import pytest
from cspdk.sin200 import LAYER, PDK

from mycspdk.samples.visible_cutback import propagation_loss_db_cm, visible_cutback


@pytest.mark.parametrize("arms", [(1, 3, 5, 7, 9), (0.2, 10.5)])
def test_cutback_paths(arms):
    """Each pair shares a waveguide and changing one arm length changes both legs."""
    PDK.activate()
    chip = visible_cutback(arm_lengths_mm=arms)
    assert (chip.dxsize, chip.dysize) == pytest.approx((11470, 15450))
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    assert len(chip.get_netlist(on_dangling_port="error")["ports"]) == 6 * len(arms)
    paths = chip.get_region(LAYER.NITRIDE).merged()
    assert (chip.get_region(LAYER.LBL) & paths).is_empty()
    assert paths.count() == 3 * len(arms)
    bends = [ref.cell.info for ref in chip.insts if "min_bend_radius" in ref.cell.info]
    assert len(bends) == 6 * len(arms)
    # The 780 nm guide has the largest minimum radius of the three bands.
    assert min(b["min_bend_radius"] for b in bends) >= 60
    assert [row["extra_length_um"] for row in chip.info["paths"]] == [
        2000 * (arm - arms[0]) for arm in arms
    ] * 3
    for wl, width in ((520, 0.36), (638, 0.36), (780, 0.5)):
        for i, arm in enumerate(arms):
            start = chip.ports[f"n{wl}_{i}_in"]
            end = chip.ports[f"n{wl}_{i}_out"]
            assert end.dy - start.dy == pytest.approx(250)
            path = next(p for p in paths.each() if p.inside(kdb.Point(*start.icenter)))
            assert path.inside(kdb.Point(*end.icenter))
            # The outer edge of the U-turn is half a waveguide beyond its centre.
            turn_x = chip.dxmin + 500 + 1000 * arm
            assert path.bbox().right == chip.kcl.to_dbu(turn_x + width / 2)


def test_loss_fit():
    """Common insertion loss cancels and 2 mm extra per arm adds 1.2 dB at 3 dB/cm."""
    assert propagation_loss_db_cm((1, 3, 5), (18, 19.2, 20.4)) == pytest.approx(3)


@pytest.mark.parametrize("arms", [(1,), (1, 1), (0.1, 1), (1, 11)])
def test_invalid_lengths(arms):
    PDK.activate()
    with pytest.raises(ValueError, match="lengths"):
        visible_cutback(arm_lengths_mm=arms)
