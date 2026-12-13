"""Check the Si220 half die and its fibre and probe map."""

import csv

import klayout.db as kdb
import pytest
from cspdk.si220 import LAYER, PDK
from cspdk.si220.submission import check_submission

from mycspdk.__main__ import main
from mycspdk.samples.switch_test_die import switch_test_die


def test_switch_test_die():
    """All circuits retain separate optical paths and independent probe pairs."""
    PDK.activate()
    chip = switch_test_die()
    chip.get_netlist(recursive=True, on_dangling_port="error")
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    for layer in (LAYER.WG, LAYER.GRA, LAYER.HEATER, LAYER.PAD):
        assert (chip.get_region(layer) & chip.get_region(LAYER.LBL)).is_empty()

    # Eight independent links, one phased array, four MZIs and one switch tree.
    waveguides = chip.get_region(LAYER.WG, merge=True)
    assert sorted(p.holes() for p in waveguides.each()) == [0] * 9 + [1] * 4 + [15]
    heaters = chip.get_region(LAYER.HEATER, merge=True)
    leads = chip.get_region(LAYER.PAD, merge=True)
    assert heaters.count() == 23
    assert leads.count() == 46
    for heater in heaters.each():
        assert leads.interacting(kdb.Region(heater)).count() == 2

    fibres = chip.ports.filter(port_type="vertical_te")
    assert len(fibres) == 54
    south = sorted((p for p in fibres if p.name.startswith("H")), key=lambda p: p.dx)
    assert len({p.dy for p in south}) == 1
    for i, length in enumerate((100, 200, 300, 400)):
        row = south[4 * i : 4 * i + 4]
        assert [p.name for p in row] == [f"H{length}_o{n}" for n in (2, 1, 4, 3)]
        assert [p.dx - south[0].dx for p in row] == [
            127 * (8 * i + j) for j in range(4)
        ]
    for prefix, count in (("SW", 16), ("ARRAY", 4)):
        bank = [chip.ports[f"{prefix}_out_{i}"] for i in range(1, count + 1)]
        assert len({p.dx for p in bank}) == 1
        assert [p.dy - bank[0].dy for p in bank] == [127 * i for i in range(count)]


def test_switch_test_die_export(tmp_path):
    """The --all export passes the local Run 50 checks and maps every terminal."""
    main(tmp_path, all_examples=True)
    chip = switch_test_die()
    path = tmp_path / "switch_test_die.gds"
    assert not check_submission(path)
    with path.with_suffix(".csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(chip.ports) == 100
    assert {row["port"] for row in rows} == {p.name for p in chip.ports}
    for row in rows:
        port = chip.ports[row["port"]]
        assert row["type"] == port.port_type
        assert (float(row["x_um"]), float(row["y_um"])) == pytest.approx(port.dcenter)
