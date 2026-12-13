"""Check the exported measurement map against the Si340 thermal MZI GDS."""

import csv

import klayout.db as kdb
from cspdk.si340 import LAYER

from mycspdk.__main__ import main


def test_first_run(tmp_path):
    main(tmp_path)
    layout = kdb.Layout()
    layout.read(str(tmp_path / "thermal_mzi_die.gds"))
    with (tmp_path / "thermal_mzi_die.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    fibres = [r for r in rows if r["type"] == "vertical_te"]
    pads = [r for r in rows if r["type"] == "pad"]
    assert len(fibres) == 36
    assert len(pads) == 18
    pair = [r for r in pads if r["port"].startswith("H200_D50_")]
    assert [p["port"] for p in pair] == ["H200_D50_e1", "H200_D50_e2"]
    assert float(pair[1]["x_um"]) - float(pair[0]["x_um"]) == 500

    # A full 100 µm probe square must fit on the pad at each reported centre.
    layer = layout.find_layer(*tuple(LAYER.PAD))
    metal = kdb.Region(layout.top_cell().begin_shapes_rec(layer))
    for pad in pads:
        x, y = float(pad["x_um"]), float(pad["y_um"])
        square = kdb.DBox(x - 50, y - 50, x + 50, y + 50)
        assert (kdb.Region(square.to_itype(layout.dbu)) - metal).is_empty()


def test_passive_spectra(tmp_path):
    """Doubling the path imbalance halves the fringe spacing."""
    import numpy as np

    main(tmp_path, spectra=True)
    with (tmp_path / "passive_spectra.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["device"] for row in rows} == {"H0_D0", "H0_D50", "H0_D100"}
    for delay in (0, 50, 100):
        curve = [r for r in rows if r["device"] == f"H0_D{delay}"]
        wl = np.array([float(r["wavelength_nm"]) for r in curve])
        share = np.array([float(r["o3_fraction"]) for r in curve])
        np.testing.assert_allclose(wl, np.linspace(1525, 1575, 501))
        assert np.all((0 <= share) & (share <= 1))
        if delay == 0:
            np.testing.assert_allclose(share, 0.5, atol=1e-5)
        else:
            peaks = wl[1:-1][(share[1:-1] > share[:-2]) & (share[1:-1] > share[2:])]
            assert len(peaks) >= 4
            np.testing.assert_allclose(np.diff(peaks), 11.2 * 50 / delay, rtol=0.05)
