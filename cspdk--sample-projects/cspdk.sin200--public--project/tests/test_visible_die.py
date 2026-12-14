"""Check the mask and both measurement maps of the SiN200 characterisation die."""

import csv
from collections import Counter

import klayout.db as kdb
import pytest
from cspdk.sin200 import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.visible_die import visible_die


def test_die_geometry():
    """Each labelled site is one independent path or tree with no crossings."""
    PDK.activate()
    die = visible_die()
    assert (die.dxsize, die.dysize) == (11470, 15450)
    assert len(die.get_netlist(on_dangling_port="error")["ports"]) == 459
    core = die.get_region(LAYER.NITRIDE, merge=True)
    assert core.count() == 64
    assert all(tree.holes() == 0 for tree in core.each())
    labels = die.get_region(LAYER.LBL)
    teeth = die.get_region(LAYER.NITRIDE_ETCH)
    assert ((core | teeth) & labels).is_empty()
    assert die.get_region(LAYER.routing_error_marker).is_empty()


def test_die_maps(tmp_path):
    """Every mapped coordinate matches an etched grating and a single site."""
    main(tmp_path, visible_die=True)
    with (tmp_path / "visible_die.csv").open(encoding="utf-8") as stream:
        ports = {row["port"]: row for row in csv.DictReader(stream)}
    with (tmp_path / "visible_die_sites.csv").open(encoding="utf-8") as stream:
        sites = list(csv.DictReader(stream))
    assert Counter(s["kind"] for s in sites) == {
        "cutback": 15,
        "splitter": 7,
        "array": 42,
    }
    layout = kdb.Layout()
    layout.read(str(tmp_path / "visible_die.gds"))
    etch = layout.find_layer(*tuple(LAYER.NITRIDE_ETCH))
    trenches = kdb.Region(layout.top_cell().begin_shapes_rec(etch))
    centres = sorted(
        (p.bbox().center().x, p.bbox().center().y)
        for p in trenches.sized(round(0.2 / layout.dbu)).merged().each()
    )
    coords = sorted((float(p["x_um"]), float(p["y_um"])) for p in ports.values())
    assert len(coords) == 459
    for (x, y), (px, py) in zip(centres, coords, strict=True):
        assert px == pytest.approx(x * layout.dbu, abs=layout.dbu)
        assert py == pytest.approx(y * layout.dbu, abs=layout.dbu)

    for site in sites:
        prefix = site["site"] + "_"
        assert site["input_port"] == prefix + "in"
        ports.pop(site["input_port"])
        outputs = [p for p in ports if p.startswith(prefix)]
        assert len(outputs) == int(site["output_count"])
        for p in outputs:
            ports.pop(p)
    assert not ports
    for nm in (520, 638, 780):
        group = [s for s in sites if int(s["wavelength_nm"]) == nm]
        assert [
            float(s["extra_length_um"]) for s in group if s["kind"] == "cutback"
        ] == [0, 4000, 8000, 12000, 16000]
        if nm != 520:
            assert {
                (int(s["pitch_um"]), int(s["phase_step_deg"]))
                for s in group
                if s["kind"] == "array"
            } == {
                (pitch, deg) for pitch in (10, 15, 20) for deg in range(-135, 136, 45)
            }
