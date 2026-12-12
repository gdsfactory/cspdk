"""Check the diagnostics students see when opening each KLayout report."""

import elvis
import klayout.db as kdb
import klayout.rdb as rdb
import pytest

from cspdk.si220 import LAYER, PDK
from training.lvs_examples import (
    electrical_short,
    hierarchical_short,
    optical_short,
    reference,
    reversed_ports,
    via_short,
)
from training.lvs_examples.__main__ import CASES, run_case


@pytest.fixture(autouse=True)
def activate_pdk():
    """Use Si220 layers for all exercises."""
    PDK.activate()


@pytest.mark.parametrize("name", CASES)
def test_lesson(tmp_path, name):
    """The runner checks exact categories. Also read the saved report back."""
    run_case(name, tmp_path)
    directory = tmp_path / name
    versions = {"initial": len(CASES[name])}
    if CASES[name]:
        versions["repair"] = 0
    for version, count in versions.items():
        stem = directory / f"{name}_{version}"
        layout = kdb.Layout()
        layout.read(str(stem.with_suffix(".gds")))
        report = rdb.ReportDatabase("")
        report.load(str(stem.with_suffix(".lyrdb")))
        assert report.top_cell_name == layout.top_cell().name
        assert report.num_items() == count


@pytest.mark.parametrize(
    ("lesson", "layer"),
    [(optical_short, LAYER.PAD), (via_short, LAYER.GRAPHENE_PAD1)],
)
def test_pad_check_alone_misses_overlap(tmp_path, lesson, layer):
    """The two routes or pads still have independent named endpoints."""
    chip, expected = lesson.example()
    path = str(chip.write_gds(tmp_path / "overlap.gds"))
    assert elvis.lvs(path, expected, short_layers=[tuple(layer)])["ok"]
    report = elvis.lvs(path, expected, **lesson.OPTIONS)
    assert report["short_errors"]


@pytest.mark.parametrize(
    ("first", "second", "layer"),
    [
        (reference, reversed_ports, LAYER.WG),
        (electrical_short, hierarchical_short, LAYER.PAD),
    ],
)
def test_identical_masks_different_diagnostics(first, second, layer):
    """Port names and hierarchy can change the report without moving a polygon."""
    a, expected = first.example()
    b, other = second.example()
    assert expected == other
    assert not a.get_region(layer).is_empty()
    assert (a.get_region(layer) ^ b.get_region(layer)).is_empty()
