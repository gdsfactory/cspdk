"""Check the exported measurement map against the SiN300 heater GDS."""

import csv

import klayout.db as kdb
import numpy as np
import pytest
from cspdk.sin300 import LAYER

from mycspdk.__main__ import main


def test_first_run(tmp_path):
    main(tmp_path)
    layout = kdb.Layout()
    layout.read(str(tmp_path / "heater_die.gds"))
    with (tmp_path / "heater_die.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fibres = [r for r in rows if r["type"] == "vertical_te"]
    pads = [r for r in rows if r["type"] == "pad"]
    assert len(fibres) == 54
    assert len(pads) == 24
    pair = [r for r in pads if r["port"].startswith("C200_W2000_")]
    assert [p["port"] for p in pair] == ["C200_W2000_e1", "C200_W2000_e2"]
    assert float(pair[1]["x_um"]) - float(pair[0]["x_um"]) == 120

    # A full 100 µm probe square must fit on the pad at each reported centre.
    layer = layout.find_layer(*tuple(LAYER.PAD))
    metal = kdb.Region(layout.top_cell().begin_shapes_rec(layer))
    for pad in pads:
        x, y = float(pad["x_um"]), float(pad["y_um"])
        square = kdb.DBox(x - 50, y - 50, x + 50, y + 50)
        assert (kdb.Region(square.to_itype(layout.dbu)) - metal).is_empty()


def test_passive_spectra(tmp_path):
    """Fringe spacing checks the drawn imbalance and the band of each reference."""
    main(tmp_path, spectra=True)
    with (tmp_path / "passive_spectra.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for label, centre, spacing in (("C200_W0", 1550, 12.2), ("O200_W0", 1310, 8.5)):
        device = [row for row in rows if row["device"] == label]
        wl = np.array([float(row["wavelength_nm"]) for row in device])
        share = np.array([float(row["o3_fraction"]) for row in device])
        assert (wl[0], wl[-1]) == (centre - 25, centre + 25)
        assert np.all((0 <= share) & (share <= 1))
        assert np.ptp(share) > 0.99
        peaks = wl[1:-1][(share[1:-1] > share[:-2]) & (share[1:-1] >= share[2:])]
        assert np.mean(np.diff(peaks)) == pytest.approx(spacing, abs=0.25)
