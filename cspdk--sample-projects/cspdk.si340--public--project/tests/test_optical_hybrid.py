"""Layout and coherent transfer of the passive Si340 optical hybrid."""

import csv

import numpy as np
import pytest
from cspdk.si340 import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.optical_hybrid import optical_hybrid, phase_sweep


@pytest.mark.parametrize("pitch", [80, 127, 250])
def test_fibre_row_and_routing(pitch):
    PDK.activate()
    device = optical_hybrid(grating_pitch=pitch)
    device.get_netlist(recursive=True, on_dangling_port="error")
    assert device.get_region(LAYER.routing_error_marker).is_empty()
    # The splitters and mixers form one closed loop. A crossing between
    # the output leads would add another hole and overlapping silicon.
    wg = device.get_region(LAYER.WG, merge=False)
    assert wg.merged().count() == wg.merged().holes().count() == 1
    assert wg.merged(2).is_empty()

    fibres = sorted(device.ports, key=lambda p: p.dx)
    assert [p.name for p in fibres] == [
        "i_minus",
        "signal",
        "q_minus",
        "q_plus",
        "lo",
        "i_plus",
    ]
    assert all(p.port_type == "vertical_te" and p.orientation == 270 for p in fibres)
    assert len({p.dy for p in fibres}) == 1
    np.testing.assert_allclose(np.diff([p.dx for p in fibres]), pitch)


def test_coherent_sweep_export(tmp_path):
    main(tmp_path, hybrid=True)
    assert (tmp_path / "thermal_mzi_die.gds").is_file()
    assert (tmp_path / "optical_hybrid.gds").is_file()
    with (tmp_path / "optical_hybrid.csv").open(newline="") as stream:
        ports = {row["port"] for row in csv.DictReader(stream)}
    assert ports == {p.name for p in optical_hybrid().ports}
    assert (tmp_path / "hybrid_phase.png").stat().st_size > 0

    sweep = np.genfromtxt(tmp_path / "hybrid_phase.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(sweep["phase_deg"], np.arange(361))
    phi = np.deg2rad(sweep["phase_deg"])
    delay = 2 * np.pi * 2.661 * 0.146 / 1.55
    for axis, expected in (("i", np.sin(phi + delay)), ("q", np.sin(phi))):
        plus, minus = sweep[axis + "_plus_uW"], sweep[axis + "_minus_uW"]
        total = plus + minus
        assert np.all((plus >= 0) & (minus >= 0))
        np.testing.assert_allclose(total, 47.28, atol=0.01)
        np.testing.assert_allclose(sweep[axis + "_uW"], plus - minus, atol=1e-6)
        np.testing.assert_allclose((plus - minus) / total, expected, atol=1e-4)


def test_without_mixer_offset_quadrature_disappears():
    """The phase shift must come from the two unequal routed lengths."""
    PDK.activate()
    sweep = phase_sweep(optical_hybrid(offset=0))
    np.testing.assert_allclose(sweep["i_uW"], sweep["q_uW"], atol=1e-5)
