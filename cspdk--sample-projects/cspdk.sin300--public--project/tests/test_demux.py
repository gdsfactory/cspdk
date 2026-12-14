"""Check the routed demultiplexer, simulated channels and measurement files."""

import csv

import klayout.db as kdb
import numpy as np
import pytest
from cspdk.sin300 import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.demux import HAS_MMI_MODEL, demux, demux_spectrum


@pytest.mark.parametrize("pitch", [127, 250])
def test_fibre_array(pitch: float) -> None:
    """Check array alignment and the three independent optical loops."""
    PDK.activate()
    device = demux(grating_pitch=pitch)
    device.get_netlist(recursive=True, on_dangling_port="error")
    fibres = sorted(device.ports, key=lambda p: p.dy)
    assert [p.name for p in fibres] == ["out1", "out2", "out3", "out4", "in"]
    assert {p.port_type for p in fibres} == {"vertical_te"}
    assert len({(p.dx, p.orientation) for p in fibres}) == 1
    assert np.allclose(np.diff([p.dy for p in fibres]), pitch)
    # An unintended crossing or an open arm changes the loop count.
    (core,) = device.get_region(LAYER.NITRIDE, merge=True).each()
    assert core.holes() == 3


def test_mzi_clearance() -> None:
    """Reject a pitch that overlaps the two second-stage MZIs."""
    PDK.activate()
    with pytest.raises(ValueError, match="grating_pitch"):
        demux(grating_pitch=70)


@pytest.mark.skipif(
    not HAS_MMI_MODEL,
    reason="The demultiplexer requires the updated O-band MMI and grating models.",
)
def test_phase_from_layout() -> None:
    """Half a guided wavelength extra on the upper MZI swaps its channels."""
    PDK.activate()
    shifted = demux(upper_delta_length=53.024 + 0.400)
    transmission = demux_spectrum(shifted, np.array([1308, 1316]))
    assert transmission["out3"][0] > transmission["out4"][0] + 25
    assert transmission["out4"][1] > transmission["out3"][1] + 25


def test_demux_export(tmp_path) -> None:
    """Verify the exported fibre map and channel isolation at each target."""
    if not HAS_MMI_MODEL:
        with pytest.raises(RuntimeError, match="CSPDK checkout"):
            main(tmp_path, demux=True)
        return
    main(tmp_path, demux=True)
    layout = kdb.Layout()
    layout.read(str(tmp_path / "demux.gds"))
    assert layout.top_cell().name == demux().name
    with (tmp_path / "demux.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5
    for row in rows:
        port = demux().ports[row["port"]]
        assert float(row["x_um"]) == pytest.approx(port.dx)
        assert float(row["y_um"]) == pytest.approx(port.dy)

    assert (tmp_path / "demux.png").stat().st_size > 0
    traces = np.genfromtxt(tmp_path / "demux_spectra.csv", delimiter=",", names=True)
    wl = traces["wavelength_nm"]
    assert (wl[0], wl[-1]) == (1302, 1318)
    levels = np.stack([traces[f"out{i}_dB"] for i in (2, 4, 1, 3)])
    assert np.isfinite(levels).all()
    centres = np.array([1304, 1308, 1312, 1316])
    np.testing.assert_allclose(wl[levels.argmax(axis=1)], centres, atol=0.1)
    at_centres = levels[:, np.searchsorted(wl, centres)].T
    selected = np.diag(at_centres)
    assert np.all((-25 < selected) & (selected < -22))
    runner_up = np.sort(at_centres, axis=1)[:, -2]
    assert np.all(selected - runner_up > 30)
