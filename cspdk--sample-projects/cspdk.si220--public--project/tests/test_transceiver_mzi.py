"""Validate the Si220 transceiver interfaces and the two DC simulations."""

import numpy as np
from cspdk.si220 import LAYER, PDK
from cspdk.si220.active_models import ThermalPhaseShifter

from mycspdk.samples.transceiver_mzi import simulate_transceiver_mzi, transceiver_mzi


def test_transceiver_mzi_interfaces():
    PDK.activate()
    chip = transceiver_mzi()
    chip.get_netlist(recursive=True, on_dangling_port="error")
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    fibres = sorted(chip.ports.filter(port_type="vertical_te"), key=lambda p: p.dx)
    assert [p.name for p in fibres] == ["o2", "o1", "o4", "o3"]
    assert {p.name for p in chip.ports.filter(port_type="pad")} == {"e1", "e2"}


def test_transceiver_mzi_transfer():
    """A π shift reverses the brighter output and 2π restores both powers."""
    PDK.activate()
    heater = ThermalPhaseShifter(length=320)
    vpi = np.sqrt(heater.ohms_per_um * heater.length / heater.eta_pi_per_W)
    power = simulate_transceiver_mzi(
        vpi * np.sqrt([0, 0.5, 1, 2]), dL=20, length_heater=heater.length
    )
    for port in ("o3", "o4"):
        np.testing.assert_allclose(
            power["sax"][port], power["circulax"][port], atol=1e-6
        )
    a, b = power["circulax"]["o3"], power["circulax"]["o4"]
    assert np.ptp(a) > 0.1
    assert np.all((0 < a + b) & (a + b <= 1))
    np.testing.assert_allclose(a + b, a[0] + b[0], atol=1e-6)
    # The model has unequal bar and cross losses, so the swap is imperfect.
    assert (a[0] - b[0]) * (a[2] - b[2]) < 0
    np.testing.assert_allclose([a[3], b[3]], [a[0], b[0]], atol=1e-6)


def test_first_run(tmp_path):
    """Export just the requested MZI and locate all six terminals from its CSV."""
    import csv

    import klayout.db as kdb

    from mycspdk.__main__ import main

    main(tmp_path, length_heater=320)
    assert {p.name for p in tmp_path.iterdir()} == {
        "transceiver_mzi.csv",
        "transceiver_mzi.gds",
    }
    layout = kdb.Layout()
    layout.read(str(tmp_path / "transceiver_mzi.gds"))
    chip = transceiver_mzi(length_heater=320)
    assert layout.top_cell().dbbox() == chip.dbbox()
    with (tmp_path / "transceiver_mzi.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["port"] for row in rows] == ["o2", "o1", "o4", "o3", "e1", "e2"]
    for row in rows:
        port = chip.ports[row["port"]]
        assert row["type"] == port.port_type
        np.testing.assert_allclose(
            [float(row["x_um"]), float(row["y_um"])], port.center, atol=0.0005
        )
