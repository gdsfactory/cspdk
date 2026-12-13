"""Mask connectivity, MPW #7 dicing strips and simulated reference ratios."""

import klayout.db as kdb
import pytest
from cspdk.ge_on_si import LAYER, PDK

from mycspdk.samples.ysplitter_die import (
    AVAILABLE,
    UNAVAILABLE,
    normalized_powers,
    ysplitter_die,
)

pytestmark = pytest.mark.skipif(not AVAILABLE, reason=UNAVAILABLE)


def test_ysplitter_die():
    """The 13 disconnected rows reach both dicing strips with no open ports."""
    PDK.activate()
    chip = ysplitter_die()
    chip.get_netlist(recursive=True, on_dangling_port="error")
    wg = chip.get_region(LAYER.WG, merge=True)
    assert wg.count() == 13
    assert (wg - chip.get_region(LAYER.FLOORPLAN)).is_empty()
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    labels = chip.get_region(LAYER.LBL, merge=True)
    to_dbu = chip.kcl.to_dbu
    assert (wg.sized(to_dbu(20.0)) & labels).is_empty()
    for mask in (wg, labels):
        assert mask.width_check(to_dbu(0.7), ignore_angle=45).is_empty()
        assert mask.space_check(to_dbu(0.7), ignore_angle=45).is_empty()

    # Probe each waveguide inside the bleed and check its full-width tip.
    probes = {}
    tips = kdb.Region()
    for port in chip.ports:
        sign = -1 if port.name.startswith("west") else 1
        assert port.dx == sign * 5735
        assert port.width == 10.5
        x, y = port.icenter
        probes[port.name] = kdb.Point(x - sign * to_dbu(10.0), y)
        tips.insert(
            kdb.Box(x, y - to_dbu(5.25), x - sign * to_dbu(35.0), y + to_dbu(5.25))
        )
    assert ((wg & chip.get_region(LAYER.BLEED)) ^ tips).is_empty()
    paths = [{name for name, pt in probes.items() if p.inside(pt)} for p in wg.each()]
    assert {"west_0", "east_0"} in paths
    assert chip.ports["west_0"].dy == -2992
    assert chip.ports["east_0"].dy == -2875
    for row in range(1, 13):
        assert {f"west_{row}", f"east_{row}_lower", f"east_{row}_upper"} in paths
        assert chip.ports[f"west_{row}"].dy == (row - 6) * 500
        for side, offset in (("lower", -125), ("upper", 125)):
            port = chip.ports[f"east_{row}_{side}"]
            assert port.dy == (row - 6) * 500 + offset


def test_ysplitter_reference():
    """The reference cancels common facet, bend and propagation terms."""
    powers = normalized_powers()
    assert len(powers) == 12
    for upper, lower in powers.values():
        assert upper == pytest.approx(lower)
        assert 0 < upper + lower <= 1
    # Row 6 has the nominal 40 um taper and 0.8 um gap.
    assert sum(powers[6]) == pytest.approx(0.976980)
