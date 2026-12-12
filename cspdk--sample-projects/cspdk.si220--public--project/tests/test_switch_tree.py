"""Check mask continuity and the operator's fibre and probe numbering."""

import klayout.db as kdb
import pytest
from cspdk.si220 import LAYER, PDK

from mycspdk.__main__ import switch_path
from mycspdk.samples.switch_tree import switch_tree


@pytest.mark.parametrize(("stages", "pitch"), [(1, 100), (3, 250), (4, 127), (5, 127)])
def test_switch_tree(stages, pitch):
    """Each interferometer forms one loop and has two independent metal leads."""
    PDK.activate()
    chip = switch_tree(stages=stages, output_pitch=pitch)
    chip.get_netlist(recursive=True, on_dangling_port="error")
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    count = 2**stages
    fibres = chip.ports.filter(port_type="vertical_te")
    assert len(fibres) == count + 1
    assert chip.ports["in"].dx == min(p.dx for p in fibres)
    outputs = [chip.ports[f"out_{i}"] for i in range(1, count + 1)]
    assert len({p.dx for p in outputs}) == 1
    assert [p.dy for p in outputs] == [
        (i - (count - 1) / 2) * pitch for i in range(count)
    ]
    waveguides = chip.get_region(LAYER.WG, merge=True)
    assert waveguides.count() == 1
    assert next(waveguides.each()).holes() == count - 1

    metal = chip.get_region(LAYER.PAD, merge=True)
    heaters = chip.get_region(LAYER.HEATER, merge=True)
    pads = chip.ports.filter(port_type="pad")
    assert metal.count() == len(pads) == 2 * (count - 1)
    assert heaters.count() == count - 1
    assert (chip.get_region(LAYER.LBL) & metal).is_empty()
    for i in range(1, count):
        left, right = chip.ports[f"S{i}_L"], chip.ports[f"S{i}_R"]
        assert right.dx - left.dx == pytest.approx(200)
        assert left.dy == right.dy
        ends = []
        for pad in (left, right):
            (lead,) = (poly for poly in metal.each() if poly.inside(pad.icenter))
            contact = heaters.interacting(kdb.Region(lead))
            assert contact.count() == 1
            ends.append(contact.bbox())
        assert ends[0] == ends[1]


def test_operator_map():
    """Fibre 11 has zero-based binary address 1010."""
    assert switch_path(11, 4) == ["S1 north", "S3 south", "S6 north", "S13 south"]
    with pytest.raises(ValueError, match="outside"):
        switch_path(17, 4)
