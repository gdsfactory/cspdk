"""Check the two independent controls in the suspended silicon loss experiment."""

import csv
from pathlib import Path

import klayout.db as kdb
import pytest
from cspdk.si_sus import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.loss_die import loss_die, loss_path, write_loss_die


@pytest.mark.parametrize("institution", ["", "A B", "A.B", "X/Y"])
def test_invalid_institution(tmp_path, institution):
    """Reject unsafe top-cell names before creating the file."""
    with pytest.raises(ValueError, match="institution"):
        write_loss_die(tmp_path / "die.gds", institution)


@pytest.mark.parametrize("length", [3000, 5000, 7000, 9000])
@pytest.mark.parametrize("turns", [1, 3, 5])
def test_loss_path(length: int, turns: int) -> None:
    """Check the placed optical length and bend count independently of the labels."""
    PDK.activate()
    path = loss_path(length=length, turns=turns)
    input_gc, output_gc = path.ports["in"], path.ports["out"]
    assert input_gc.dx == output_gc.dx
    assert output_gc.dy - input_gc.dy == pytest.approx(762)

    parts = [i.cell.info for i in path.insts]
    bends = sum(p.get("route_info_n_bend_90", 0) for p in parts)
    distance = sum(p.get("length", 0) for p in parts)
    assert bends == path.info["bend_count"] == 2 * turns
    assert distance == pytest.approx(path.info["path_length"])
    assert distance == pytest.approx(length, abs=0.003)


def test_loss_die() -> None:
    """Every path has two exposed ports and stays separate from its neighbours."""
    PDK.activate()
    die = loss_die()
    die.get_netlist(recursive=True, on_dangling_port="error")
    assert (die.dxsize, die.dysize) == pytest.approx((11470, 4900))
    assert len(die.ports.filter(port_type="vertical_te")) == 24
    assert die.get_region(LAYER.WG_MARK, merge=True).count() == 12
    assert die.get_region(LAYER.routing_error_marker).is_empty()


def test_mask_export(tmp_path: Path) -> None:
    """The mask omits core markers and the measurement map covers every path."""
    main(tmp_path)
    layout = kdb.Layout()
    layout.read(str(tmp_path / "loss_die.gds"))
    assert layout.top_cell().name == "Cell0_Example"
    assert {(layer.layer, layer.datatype) for layer in layout.layer_infos()} == {
        tuple(LAYER.WG),
        tuple(LAYER.LBL),
        tuple(LAYER.FLOORPLAN),
    }
    die = loss_die()
    assert not die.get_region(LAYER.WG_MARK).is_empty()
    with (tmp_path / "loss_die.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert {r["device"] for r in rows} == {
        f"L{length}_B{bends}" for length in (3, 5, 7, 9) for bends in (2, 6, 10)
    }
    for row in rows:
        name = row["device"]
        assert float(row["length_um"]) == pytest.approx(
            die.insts[name].cell.info["path_length"], abs=0.0005
        )
        assert int(row["bends_90"]) == die.insts[name].cell.info["bend_count"]
        for end in ("in", "out"):
            xy = float(row[f"{end}_x_um"]), float(row[f"{end}_y_um"])
            assert xy == pytest.approx(die.ports[f"{name}_{end}"].dcenter)
