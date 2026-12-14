"""Trace all filter-bank fibres and heater connections through the mask."""

import csv

import klayout.db as kdb
import pytest
from cspdk.si500 import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.filter_bank import filter_bank


def test_filter_bank_mask():
    """Passive guides stay separated, and each heated MZI reaches just two pads."""
    PDK.activate()
    chip = filter_bank()
    chip.get_netlist(recursive=True, on_dangling_port="error")
    assert (chip.dxsize, chip.dysize) == pytest.approx((11470, 4900))
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    guides = chip.get_region(LAYER.WG, merge=True)
    heaters = chip.get_region(LAYER.HEATER, merge=True)
    metal = chip.get_region(LAYER.PAD, merge=True)
    assert heaters.count() == 4
    assert metal.count() == 62
    labels = chip.get_region(LAYER.LBL)
    assert (labels & (guides | heaters | metal)).is_empty()

    def ports_inside(polygon):
        return frozenset(
            p.name for p in chip.ports if polygon.inside(kdb.Point(*p.icenter))
        )

    # Each lattice has two evanescently coupled but physically separate guides.
    paths = {ports_inside(poly): poly for poly in guides.each()}
    assert len(paths) == guides.count() == 12
    for row in (0, 1, 2, 3, 4, 13):
        assert paths[frozenset((f"W{row}", f"E{row}"))].holes() == 0
    for side in "WE":
        assert frozenset((f"{side}_loop_north", f"{side}_loop_south")) in paths
    for row, pad in ((5, 4), (7, 11), (9, 18), (11, 25)):
        ends = frozenset(f"{side}{i}" for side in "WE" for i in (row, row + 1))
        assert paths[ends].holes() == 1
        heater = heaters.interacting(kdb.Region(paths[ends]))
        assert heater.count() == 1
        leads = metal.interacting(heater)
        assert leads.count() == 2
        assert {ports_inside(p) for p in leads.each()} == {
            frozenset([f"N{pad}"]),
            frozenset([f"N{pad + 1}"]),
        }
        assert (heater - leads).bbox().width() == chip.kcl.to_dbu(280)


def test_filter_bank_measurement_map(tmp_path):
    """Keep the two default exports and map both launches for all six filters."""
    main(tmp_path, filter_bank=True)
    for name in ("coupler_gap_sweep", "thermal_mzi_die", "filter_bank"):
        assert (tmp_path / f"{name}.gds").stat().st_size
    with (tmp_path / "filter_bank.csv").open(newline="") as stream:
        ports = {row["port"]: row for row in csv.DictReader(stream)}
    with (tmp_path / "filter_bank_paths.csv").open(newline="") as stream:
        paths = {row["input"]: row for row in csv.DictReader(stream)}
    assert len(ports) == 40 and len(paths) == 16
    assert {
        name
        for row in paths.values()
        for key in ("input", "through", "cross", "pad_left", "pad_right")
        if (name := row[key])
    } == set(ports)
    for i, (name, delay, pad) in enumerate(
        (
            ("L1", 64.8, None),
            ("L2", 129.6, None),
            ("H1", 32.4, 4),
            ("H2", 64.8, 11),
            ("H3", 129.6, 18),
            ("H4", 259.2, 25),
        )
    ):
        lower = 1 + 2 * i
        for launch, other in ((lower, lower + 1), (lower + 1, lower)):
            path = paths[f"W{launch}"]
            assert path["device"] == name
            assert path["through"] == f"E{launch}"
            assert path["cross"] == f"E{other}"
            assert float(path["stage_delay_um"]) == pytest.approx(delay)
            assert float(path["estimated_fsr_nm"]) == pytest.approx(
                1550**2 / (1000 * delay * 3.881), abs=0.001
            )
            if pad is None:
                assert path["pad_left"] == path["pad_right"] == ""
            else:
                assert (
                    path["pad_left"] == f"N{pad}" and path["pad_right"] == f"N{pad + 1}"
                )
                assert (
                    ports[path["pad_left"]]["type"]
                    == ports[path["pad_right"]]["type"]
                    == "pad"
                )
