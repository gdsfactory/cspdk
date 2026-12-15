"""Check the measurement coordinates exported alongside each GDS."""

import csv

from mycspdk.__main__ import main


def test_first_run(tmp_path):
    """Probe only the six wired pads. Both dies expose the same fibre array."""
    main(tmp_path)
    fibres = []
    for name in ("coupler_gap_sweep", "thermal_mzi_die"):
        assert (tmp_path / f"{name}.gds").stat().st_size
        with (tmp_path / f"{name}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            for axis in ("x_um", "y_um"):
                assert row[axis] == f"{float(row[axis]):.3f}"
        fibres.append([r for r in rows if r["type"] == "vertical_te"])
        assert len(fibres[-1]) == 32
        pads = [r for r in rows if r["type"] == "pad"]
        if name == "thermal_mzi_die":
            assert [r["port"] for r in pads] == ["N7", "N8", "N15", "N16", "N23", "N24"]
            for pad in pads:
                index = int(pad["port"][1:])
                assert float(pad["x_um"]) == -4615 + index * 300
                assert float(pad["y_um"]) == 2300
        else:
            assert not pads
    assert fibres[0] == fibres[1]
    with (tmp_path / "coupler_paths.csv").open(newline="") as stream:
        paths = list(csv.DictReader(stream))
    names = {row["port"] for row in fibres[0]}
    assert len(paths) == 16
    assert all(
        row[key] in names
        for row in paths
        for key in ("input", "through", "cross")
        if row[key]
    )
