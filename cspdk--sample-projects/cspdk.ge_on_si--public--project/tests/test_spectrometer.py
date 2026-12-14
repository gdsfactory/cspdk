"""Physical delay sampling and reconstruction of a synthetic mid-IR spectrum."""

import csv

import gdsfactory as gf
import numpy as np
import pytest
from cspdk.ge_on_si import LAYER, PDK

from mycspdk.samples import edge_mzi, spectrometer


def test_spectrometer_discovery(tmp_path):
    """The older PDK lacks the required junction and facet models."""
    assert ("spectrometer" in gf.get_cells(spectrometer)) == edge_mzi.AVAILABLE
    if not edge_mzi.AVAILABLE:
        with pytest.raises(RuntimeError, match="splitter and facet"):
            spectrometer.write_spectrometer(tmp_path)


def test_degenerate_calibration():
    """Repeated measurements of the balanced row cannot discriminate wavelengths."""
    with pytest.raises(ValueError, match="independent"):
        spectrometer.reconstruct(np.ones((18, 400)), np.ones(18))


@pytest.mark.skipif(not edge_mzi.AVAILABLE, reason="Requires the Ge-on-Si Y model")
def test_delay_array():
    """Every row reaches both facets and encloses one loop within the die."""
    PDK.activate()
    chip = spectrometer.spectrometer()
    wg = chip.get_region(LAYER.WG, merge=True)
    assert (wg - chip.get_region(LAYER.FLOORPLAN)).is_empty()
    assert (wg.sized(chip.kcl.to_dbu(20)) & chip.get_region(LAYER.LBL)).is_empty()
    assert wg.space_check(chip.kcl.to_dbu(0.7), ignore_angle=45).is_empty()
    assert len(chip.ports) == 36
    paths = sorted(wg.each(), key=lambda polygon: polygon.bbox().bottom)
    assert len(paths) == 18
    for row, core in enumerate(paths):
        west, east = chip.ports[f"west_{row}"], chip.ports[f"east_{row}"]
        y = -7440 + row * 840
        assert west.dcenter == (-5735, y)
        assert east.dcenter == (5735, y)
        assert core.holes() == 1
        assert core.bbox().left == west.ix and core.bbox().right == east.ix
        mzi = chip.insts[f"row_{row}"].cell
        assert mzi.info["delay_um"] == pytest.approx(8.4 * row, abs=0.003)
        for ref in mzi.insts:
            if ref.cell.function_name == "bend_s":
                assert ref.cell.info["min_bend_radius"] >= 300


@pytest.mark.skipif(not edge_mzi.AVAILABLE, reason="Requires the Ge-on-Si Y model")
def test_spectrometer_export(tmp_path):
    """Recover the two broad bands from the independently exported power samples."""
    PDK.activate()
    spectrometer.write_spectrometer(tmp_path)
    assert (tmp_path / "spectrometer.gds").stat().st_size
    assert (tmp_path / "spectrometer.png").stat().st_size
    with (tmp_path / "spectrometer_ports.csv").open(newline="") as stream:
        ports = list(csv.DictReader(stream))
    assert len(ports) == 18
    assert ports[-1]["input"] == "west_17" and ports[-1]["output"] == "east_17"
    assert float(ports[-1]["delay_um"]) == pytest.approx(142.8)

    def table(name):
        return np.loadtxt(
            tmp_path / f"spectrometer_{name}.csv", skiprows=1, delimiter=","
        ).T

    calibration = table("calibration")
    wl, response = calibration[0], calibration[1:]
    np.testing.assert_allclose(wl, spectrometer.WAVELENGTH_NM)
    assert response.shape == (18, 400)
    assert np.all((response >= 0) & (response <= 1))
    assert np.ptp(response[0]) < 0.01 * response[0].max()
    # The longest delay gives a ~24.4 nm fringe spacing near 3.8 µm.
    last = response[-1]
    peaks = wl[1:-1][(last[1:-1] > last[:-2]) & (last[1:-1] > last[2:])]
    assert len(peaks) == 8
    assert np.mean(np.diff(peaks)) == pytest.approx(24.4, abs=0.5)

    _, ideal, noisy = table("readout")
    assert not np.array_equal(ideal, noisy)
    _, _, truth, estimate = table("reconstruction")
    np.testing.assert_allclose(
        spectrometer.reconstruct(response, noisy), estimate, atol=1e-8
    )
    assert np.all(estimate >= 0)
    assert np.linalg.norm(estimate - truth) < 0.15 * np.linalg.norm(truth)
    assert set(estimate.argsort()[-2:]) == {4, 11}
