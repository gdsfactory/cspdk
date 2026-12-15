"""Check Student MPW 9 layout, routing and four measurement exercises."""

import csv

import klayout.db as kdb
import numpy as np
import pytest
from cspdk.si220_student import LAYER, PDK, tech

from mycspdk.__main__ import main
from mycspdk.samples.lab_die import lab_die


def test_lab_layout():
    PDK.activate()
    die = lab_die()
    die.get_netlist(recursive=True, on_dangling_port="error")
    assert len(die.insts) == 12
    assert len(die.ports.filter(port_type="vertical_te")) == 27
    assert die.dbbox() == kdb.DBox(-3000, -1500, 3000, 1500)
    assert set(die.layers) == {(3, 0), (99, 0), (100, 0)}
    wg = die.get_region(LAYER.WG, merge=False)
    assert wg.merged(2).is_empty()
    # Exclude the isolated grating teeth. Each MZI and ring encloses one hole.
    paths = [p for p in wg.merged().each() if p.bbox().width() > die.kcl.to_dbu(100)]
    assert len(paths) == 12
    assert sum(p.holes() for p in paths) == 6
    labels = die.get_region(LAYER.LBL, merge=True)
    assert (wg.sized(die.kcl.to_dbu(tech.TRENCH)) & labels).is_empty()
    for name in ("A2", "A3"):
        straights = [
            i.cell.info["length"]
            for i in die.insts[name].cell.insts
            if i.cell.function_name == "straight"
        ]
        assert min(straights) > 70
        assert straights[-2:] == straights[-4:-2]
    for name in ("D1", "D2", "D3"):
        bends = [
            i
            for i in die.insts[name].cell.insts
            if i.cell.function_name == "bend_circular"
        ]
        assert len(bends) == 12


def test_lab_export(tmp_path):
    main(tmp_path, lab_die=True)
    assert (tmp_path / "transmission.csv").is_file()
    layout = kdb.Layout()
    layout.read(str(tmp_path / "lab_die.gds"))
    assert layout.dbu == 0.001
    # Student MPW 9 widths and gaps on the exported grid in nm.
    metric = kdb.Metrics.Euclidian  # codespell:ignore
    for layer, width, gap in ((LAYER.WG, 250, 200), (LAYER.LBL, 250, 250)):
        shapes = kdb.Region(
            layout.top_cell().begin_shapes_rec(layout.find_layer(*tuple(layer)))
        ).merged()
        assert shapes.width_check(width, False, metric, 70).is_empty()
        assert shapes.space_check(gap, False, metric, 70).is_empty()

    with (tmp_path / "lab_die.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    die = lab_die()
    assert len(rows) == 27
    for row in rows:
        port = die.ports[row["port"]]
        assert port.dcenter == pytest.approx((float(row["x_um"]), float(row["y_um"])))
    lengths = [
        float(row["straight_um"])
        for row in rows
        if row["port"].startswith("D") and row["port"].endswith("_in")
    ]
    assert lengths == pytest.approx([1105.4, 2605.4, 4105.4])

    scan = np.genfromtxt(tmp_path / "lab_spectra.csv", delimiter=",", names=True)
    np.testing.assert_allclose(scan["A2_upper_share"], 0.5)
    np.testing.assert_allclose(scan["A3_upper_share"], 0.50345, atol=1e-5)
    np.testing.assert_allclose(scan["loss_db_cm"], 3.0)
    assert np.ptp(scan["B1_relative"]) < 1e-6
    for name, spacing in (
        ("B2", 12.4),
        ("B3", 6.2),
        ("C1", 1.21),
        ("C2", 0.95),
        ("C3", 0.78),
    ):
        power = scan[name + "_relative"]
        dips = (power[1:-1] < power[:-2]) & (power[1:-1] < power[2:])
        wavelengths = scan["wavelength_nm"][1:-1][dips]
        assert np.diff(wavelengths).mean() == pytest.approx(spacing, rel=0.02)
