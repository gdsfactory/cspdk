"""Check the complete hybrid die and its measurement plan."""

import csv

import klayout.db as kdb
import numpy as np
import pytest
from cspdk.si340 import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.hybrid_die import hybrid_die, reference_bank


def test_hybrid_die_geometry():
    PDK.activate()
    die = hybrid_die()
    die.get_netlist(recursive=True, on_dangling_port="error")
    assert len(die.insts) == 60
    assert len(die.ports.filter(port_type="vertical_te")) == 360
    assert (die.dxsize, die.dysize) == pytest.approx((11470, 4900))
    assert die.get_region(LAYER.routing_error_marker).is_empty()
    assert die.get_region(LAYER.PAD).is_empty()
    assert die.get_region(LAYER.LBL).count() > 0
    for site in die.insts:
        assert site.dxmin > -5000 and site.dxmax < 5000
        assert site.dymin > -2000 and site.dymax < 1800
        assert len({p.dy for p in site.ports}) == 1
        np.testing.assert_allclose(np.diff(sorted(p.dx for p in site.ports)), 127)

    # Each hybrid is one connected region enclosing one loop. Each bank
    # contributes three isolated paths. No route may overlap another.
    wg = die.get_region(LAYER.WG, merge=False)
    assert wg.merged(2).is_empty()
    assert wg.merged().count() == 48 + 12 * 3
    assert wg.merged().holes().count() == 48
    bank = reference_bank()
    guides = bank.get_region(LAYER.WG, merge=True)
    for i in (1, 2, 3):
        ends = [kdb.Point(*bank.ports[f"f{j}"].icenter) for j in (i, 7 - i)]
        assert any(all(path.inside(p) for p in ends) for path in guides.each())


def test_die_labels_are_separate():
    """Confine each label, title and corner mark to its own clear rectangle."""
    PDK.activate()
    die = hybrid_die()
    labels = die.get_region(LAYER.LBL)
    zones = kdb.Region()

    def zone(x, y, half_width, half_height):
        box = kdb.DBox(x - half_width, y - half_height, x + half_width, y + half_height)
        area = kdb.Region(box.to_itype(die.kcl.dbu))
        assert not (area & labels).is_empty()
        zones.insert(area)

    for site in die.insts:
        zone(site.dx, site.ports[0].dy - 85, 425, 25)
        if site.name.startswith("A"):
            zone(site.dx, 1860, 200, 30)
    for x in (-5200, 5200):
        for y in (-2110, 2070):
            zone(x, y, 65, 65)
    zone(0, 2100, 900, 50)
    assert zones.merged().count() == 75
    assert (labels - zones).is_empty()
    assert (zones & die.get_region(LAYER.WG)).is_empty()


def test_hybrid_die_export(tmp_path):
    main(tmp_path, hybrid_die=True)
    assert (tmp_path / "hybrid_die.gds").is_file()
    assert (tmp_path / "thermal_mzi_die.gds").is_file()
    die = hybrid_die()
    with (tmp_path / "hybrid_die.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r["port"] for r in rows}) == 360
    for row in rows:
        port = die.ports[row["port"]]
        assert port.dcenter == pytest.approx((float(row["x_um"]), float(row["y_um"])))
        if row["kind"] != "ref":
            core = die.insts[row["site"]].cell.insts["hybrid"].cell
            lengths = [
                i.cell.info["length"]
                for i in core.insts
                if i.cell.function_name == "straight"
            ]
            assert max(lengths) - min(lengths) == pytest.approx(
                2 * float(row["offset_nm"]) / 1000
            )

    with (tmp_path / "hybrid_dispersion.csv").open(newline="") as stream:
        scan = list(csv.DictReader(stream))
    assert len(scan) == 48 * 51
    phase = {(r["site"], int(r["wavelength_nm"])): float(r["phase_deg"]) for r in scan}
    assert phase["A02", 1550] == 0
    assert phase["A06", 1550] == pytest.approx(90.23, abs=0.01)
    assert phase["F06", 1550] == pytest.approx(90, abs=1)
    assert phase["A03", 1550] < phase["A06", 1550] < phase["A09", 1550]
    assert abs(phase["F06", 1560] - 90) > 50
    assert abs(phase["A06", 1560] - 90) < 2
