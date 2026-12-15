"""Optical and mask checks for the matched-path absorption experiment."""

import csv

import klayout.db as kdb
import numpy as np
import pytest
from cspdk.si_sus import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.absorption_sensor import (
    absorption_sensor,
    recover_absorption,
    sensor_spectrum,
)


def test_sensor_geometry():
    PDK.activate()
    device = absorption_sensor()
    device.get_netlist(recursive=True, on_dangling_port="error")
    fibres = sorted(device.ports, key=lambda p: p.dy)
    assert [p.name for p in fibres] == ["long_in", "long_out", "short_in", "short_out"]
    assert [p.dy for p in fibres] == [0, 381, 508, 889]
    assert len({p.dx for p in fibres}) == 1
    assert all(p.port_type == "vertical_te" and p.orientation == 180 for p in fibres)
    assert device.get_region(LAYER.WG_MARK, merge=True).count() == 2
    assert device.get_region(LAYER.routing_error_marker).is_empty()
    for name in ("long_path", "short_path"):
        parts = [ref.cell.info for ref in device.insts[name].cell.insts]
        assert [p["radius"] for p in parts if "radius" in p] == [40.75] * 6
    with pytest.raises(ValueError, match="long_lane"):
        absorption_sensor(long_lane=500.0001, short_lane=500)


def test_sensor_export(tmp_path):
    main(tmp_path, sensor=True)
    assert (tmp_path / "loss_die.gds").is_file()
    layout = kdb.Layout()
    layout.read(str(tmp_path / "absorption_sensor.gds"))
    assert layout.find_layer(*tuple(LAYER.WG_MARK)) is not None
    mask = kdb.Layout()
    mask.read(str(tmp_path / "absorption_sensor_mask.gds"))
    assert [(layer.layer, layer.datatype) for layer in mask.layer_infos()] == [
        tuple(LAYER.WG)
    ]
    slots = kdb.Region(
        mask.top_cell().begin_shapes_rec(mask.find_layer(*tuple(LAYER.WG)))
    )
    assert slots.count() == slots.merged().count() > 0
    # Same 30° angle filter as the PDK's suspended-silicon regression.
    metric = kdb.Metrics.Euclidian  # codespell:ignore
    assert slots.space_check(180, False, metric, 30).is_empty()
    assert slots.width_check(270, False, metric, 30).is_empty()

    with (tmp_path / "absorption_sensor.csv").open(newline="") as stream:
        long, short = csv.DictReader(stream)
    assert float(long["length_um"]) - float(short["length_um"]) == pytest.approx(10_000)
    for row in (long, short):
        assert int(row["bends_90"]) == 6
        for end in ("in", "out"):
            port = absorption_sensor().ports[f"{row['device']}_{end}"]
            assert port.dcenter == pytest.approx(
                (float(row[end + "_x_um"]), float(row[end + "_y_um"]))
            )

    assert (tmp_path / "sensor_spectrum.png").is_file()
    sweep = np.genfromtxt(tmp_path / "sensor_spectrum.csv", delimiter=",", names=True)
    np.testing.assert_allclose(
        sweep["recovered_db_cm"], sweep["assumed_db_cm"], atol=1e-6
    )
    peak = sweep["recovered_db_cm"].argmax()
    assert sweep["wavelength_nm"][peak] == 3810
    assert sweep["recovered_db_cm"][peak] == pytest.approx(2)
    # The extra 1 cm adds 5 dB in the blank and 7 dB at the sample peak.
    for state, expected in (("blank", 5), ("sample", 7)):
        ratio = sweep[state + "_long"][peak] / sweep[state + "_short"][peak]
        assert -10 * np.log10(ratio) == pytest.approx(expected)


def test_normalisation_for_another_length():
    PDK.activate()
    sweep = sensor_spectrum(absorption_sensor(long_lane=1500), peak_db_cm=3)
    # Remain insensitive to a fixed channel mismatch and common sample drift.
    recovered = recover_absorption(
        blank_long=sweep["blank_long"] * 0.8,
        blank_short=sweep["blank_short"],
        sample_long=sweep["sample_long"] * 0.8 * 0.9,
        sample_short=sweep["sample_short"] * 0.9,
        delta_length_um=4000,
    )
    np.testing.assert_allclose(recovered, sweep["assumed_db_cm"], atol=1e-6)
    np.testing.assert_allclose(sweep["recovered_db_cm"], recovered, atol=1e-6)
    with pytest.raises(ValueError, match="positive"):
        recover_absorption([1], [0], [1], [1], 4000)
