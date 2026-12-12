"""Run the standalone sample with the installed CSPDK."""

import csv

import gdsfactory as gf
import numpy as np
import pytest
from cspdk.ge_on_si import PDK

from mycspdk.__main__ import main
from mycspdk.samples import coupler_die, ysplitter_die


def test_first_run(tmp_path, capsys):
    """Check exports, cut-back result and cell discovery on both versions."""
    main(tmp_path)
    output = capsys.readouterr().out
    assert "5.00 dB/cm" in output
    for name in ("waveguide_loop", "edge_coupler_die"):
        assert (tmp_path / f"{name}.gds").stat().st_size > 0

    has_coupler = "coupler" in PDK.cells and "coupler" in PDK.models
    assert ("coupler_die" in gf.get_cells(coupler_die)) == has_coupler
    assert ("Skipping the coupler sweep" in output) != has_coupler
    for name in ("coupler_die.gds", "coupler.csv", "coupler_spectra.csv"):
        assert (tmp_path / name).is_file() == has_coupler
    if has_coupler:
        _check_spectra(tmp_path)

    facets = tmp_path / "edge_coupler.csv"
    assert facets.exists() == ("edge_coupler" in PDK.models)
    if facets.exists():
        data = np.genfromtxt(facets, delimiter=",", names=True)
        np.testing.assert_array_equal(data["west_y_um"], (np.arange(10) - 4.5) * 250)
        np.testing.assert_array_equal(data["east_y_um"], data["west_y_um"])
        np.testing.assert_array_equal(data["taper_um"], [0] + [250, 500, 1000] * 3)
        # The same chip length cancels propagation loss. Both ends couple.
        expected = np.repeat([0.530734, 0.532668, 0.533247], 3) / 0.325049
        np.testing.assert_allclose(
            data["simulated_power_over_ref"], np.r_[1, expected**2], rtol=1e-5
        )

    cells = gf.get_cells(ysplitter_die)
    path = tmp_path / "ysplitter.csv"
    layout = tmp_path / "ysplitter_die.gds"
    if "ysplitter" not in PDK.cells:
        assert "ysplitter_die" not in cells
        assert "Skipping the splitter die" in output
        assert not path.exists() and not layout.exists()
        with pytest.raises(RuntimeError, match="CSPDK"):
            ysplitter_die.normalized_powers()
        return

    assert "ysplitter_die" in cells
    assert layout.stat().st_size > 0
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 25
    assert rows[0]["output"] == "east_0"
    assert float(rows[0]["simulated_power_over_ref"]) == 1
    nominal = [row for row in rows if row["row"] == "6"]
    assert [row["output"] for row in nominal] == ["east_6_upper", "east_6_lower"]
    assert [float(row["east_y_um"]) for row in nominal] == [125, -125]
    for row in nominal:
        assert row["gap_nm"] == "800"
        assert row["flare_um"] == "40"
        assert float(row["simulated_power_over_ref"]) == pytest.approx(
            0.48849, abs=1e-6
        )


def _check_spectra(output):
    """At 3800 nm the device sweep should match the whole die's SAX netlist."""
    die = np.genfromtxt(output / "coupler.csv", names=True, delimiter=",")
    sweep = np.genfromtxt(output / "coupler_spectra.csv", names=True, delimiter=",")
    spectra = sweep.reshape(len(coupler_die.SWEEP), -1)
    np.testing.assert_array_equal(spectra["row"][:, 0], die["row"][1:])
    np.testing.assert_array_equal(spectra["wavelength_nm"][0], np.arange(3700, 3901, 2))
    for field in ("simulated_cross_fraction", "simulated_total_over_ref"):
        values = spectra[field]
        assert np.all((values > 0) & (values <= 1))
        np.testing.assert_allclose(values[:, 50], die[field][1:], atol=1e-5)
    assert np.ptp(spectra["simulated_cross_fraction"][14]) > 0.01
