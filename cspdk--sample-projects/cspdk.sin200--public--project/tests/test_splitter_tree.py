"""Check the 520 nm splitter paths and exported fibre positions."""

import csv

import klayout.db as kdb
import pytest
from cspdk.sin200 import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.splitter_tree import splitter_tree


@pytest.mark.parametrize("stages,pitch", [(1, 100), (3, 127), (5, 250)])
def test_splitter_tree(stages, pitch):
    """All fibres share one acyclic core with no open internal ports."""
    PDK.activate()
    chip = splitter_tree(stages, pitch)
    count = 2**stages
    assert len(chip.get_netlist(on_dangling_port="error")["ports"]) == count + 1
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    core = chip.get_region(LAYER.NITRIDE, merge=True)
    (tree,) = core.each()
    assert tree.holes() == 0
    assert (core & chip.get_region(LAYER.LBL)).is_empty()
    outputs = [chip.ports[f"out_{i}"] for i in range(1, count + 1)]
    assert len({p.dx for p in outputs}) == 1
    assert chip.ports["in"].dx < outputs[0].dx
    assert [p.dy for p in outputs] == [
        (i - (count - 1) / 2) * pitch for i in range(count)
    ]
    bends = [ref for ref in chip.insts if ref.cell.function_name == "bend_s"]
    assert len(bends) == 2 * (count - 1)
    assert all(ref.ports["o1"].iwidth == 360 for ref in bends)
    assert min(ref.cell.info["min_bend_radius"] for ref in bends) >= 30


@pytest.mark.parametrize("stages,pitch", [(0, 127), (6, 127), (3, 80)])
def test_invalid_tree(stages, pitch):
    PDK.activate()
    with pytest.raises(ValueError, match="stages|pitch"):
        splitter_tree(stages, pitch)


def test_splitter_map(tmp_path):
    """Each exported coordinate marks the centre of a distinct etched array."""
    main(tmp_path)
    layout = kdb.Layout()
    layout.read(str(tmp_path / "splitter_tree.gds"))
    layer = layout.find_layer(*tuple(LAYER.NITRIDE_ETCH))
    trenches = kdb.Region(layout.top_cell().begin_shapes_rec(layer))
    with (tmp_path / "splitter_tree.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["port"] for row in rows] == ["in", *(f"out_{i}" for i in range(1, 9))]
    # Bridge the 208 nm gaps within each grating to recover its centre.
    arrays = trenches.sized(round(0.2 / layout.dbu)).merged()
    centres = sorted((p.bbox().center().x, p.bbox().center().y) for p in arrays.each())
    for row, (x, y) in zip(rows, centres, strict=True):
        assert row["type"] == "vertical_te"
        assert float(row["x_um"]) == pytest.approx(x * layout.dbu, abs=layout.dbu)
        assert float(row["y_um"]) == pytest.approx(y * layout.dbu, abs=layout.dbu)
