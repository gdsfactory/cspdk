"""Check the public cell inventory and KLayout marker attribution without a service."""

import json
from importlib import import_module
from itertools import combinations
from pathlib import Path

import klayout.db as kdb
import klayout.rdb as rdb
import pytest
import yaml

import cspdk
from scripts.drc_cells import PROCESSES, build, check, expected_controls

ROOT = Path(cspdk.__file__).parents[1]


def test_drc_matrix() -> None:
    """Every supported flavour needs an explicit process and its own CI job."""
    flavours = {p.parent.name for p in (ROOT / "cspdk").glob("*/tech.py")}
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/default_cells.yml").read_text()
    )
    triggers = workflow["on"]
    assert triggers["pull_request"]["paths"] == triggers["push"]["paths"]
    matrix = workflow["jobs"]["cells"]["strategy"]["matrix"]["flavour"]
    assert set(matrix) == flavours == PROCESSES.keys()


@pytest.mark.parametrize("flavour", PROCESSES)
def test_default_layout(tmp_path: Path, flavour: str) -> None:
    """Check the exported geometry, cell coverage, and separation in µm."""
    build(flavour, tmp_path)
    manifest = json.loads((tmp_path / "cells.json").read_text())
    boxes = {name: kdb.DBox(*coords) for name, coords in manifest["boxes"].items()}
    probes = {name for name, _ in expected_controls(flavour)}
    assert probes <= boxes.keys()
    pdk = import_module(f"cspdk.{flavour}").PDK
    assert boxes.keys() - probes == pdk.cells.keys() - set(manifest["excluded"])
    assert "straight" in boxes
    assert manifest["process"] == PROCESSES[flavour]
    for a, b in combinations(boxes.values(), 2):
        assert not a.enlarged(200).overlaps(b)

    layout = kdb.Layout()
    layout.read(str(tmp_path / "cells.gds"))
    top = layout.top_cell()
    assert top.name == f"check_{flavour}"
    for name, box in boxes.items():
        assert any(
            not top.begin_shapes_rec_overlapping(
                layer, box.to_itype(layout.dbu)
            ).at_end()
            for layer in layout.layer_indexes()
        ), name

    # Check the exported probes on the process layer, independently of the
    # remote service. Empty geometry or an incorrect layer must fail locally.
    def probe(name: str, layer) -> kdb.Region:
        index = layout.find_layer(*layer)
        assert index is not None
        region = kdb.Region(top.shapes(index))
        return region & kdb.Region(boxes[name].to_itype(layout.dbu))

    layers = pdk.layers
    core = layers.NITRIDE if flavour in {"sin200", "sin300"} else layers.WG
    width = probe("check_width", core)
    gap = probe("check_gap", core)
    limit = round(0.05 / layout.dbu)
    assert width.width_check(limit).is_empty()
    assert not width.width_check(limit + 1).is_empty()
    assert gap.space_check(limit).is_empty()
    assert not gap.space_check(limit + 1).is_empty()
    if "check_grating" in probes:
        grating = probe("check_grating", layers.GRA)
        assert not grating.is_empty()
        assert (grating - probe("check_grating", core)).is_empty()


@pytest.mark.parametrize(
    "unexpected", ["duplicate", "straight", "escaped", "path", "text"]
)
def test_report(tmp_path: Path, unexpected: str) -> None:
    """Check missing controls, escaped markers, and the one-marker exception limit."""
    names = ["check_width", "check_gap", "check_grating", "laser_full", "straight"]
    boxes = {name: [300 * i, 0, 300 * i + 10, 10] for i, name in enumerate(names)}
    manifest = {"flavour": "si220", "process": "si220_passive", "boxes": boxes}
    (tmp_path / "cells.json").write_text(json.dumps(manifest))
    report = rdb.ReportDatabase("DRC")
    top = report.create_cell("check_si220")
    width = report.create_category("Width_WG")
    gap = report.create_category("Space_WG")
    overlap = report.create_category("GRATING_WG_OVERLAP")

    def add(rule, name: str) -> None:
        report.create_item(top, rule).add_value(kdb.DPolygon(kdb.DBox(*boxes[name])))

    def passed() -> bool:
        report.save(str(tmp_path / "cells.lyrdb"))
        return check(tmp_path)

    add(width, "check_width")
    add(gap, "check_gap")
    assert not passed()
    add(overlap, "check_grating")
    assert passed()
    laser = report.create_item(top, width)
    tip = kdb.DBox(*boxes["laser_full"]).center()
    other = kdb.DBox(*boxes["straight"]).center()
    laser.add_value(
        kdb.DEdgePair(
            kdb.DEdge(tip.x, tip.y, tip.x + 1, tip.y),
            kdb.DEdge(tip.x + 1, tip.y + 0.22, tip.x, tip.y + 0.22),
        )
    )
    assert passed()
    if unexpected == "escaped":
        laser.add_value(kdb.DPolygon(kdb.DBox(-100, 0, -90, 10)))
    elif unexpected == "path":
        laser.add_value(kdb.DPath([tip, other], 1))
    elif unexpected == "text":
        laser.add_value(kdb.DText("marker", other.x, other.y))
    else:
        add(width, "laser_full" if unexpected == "duplicate" else "straight")
    assert not passed()
