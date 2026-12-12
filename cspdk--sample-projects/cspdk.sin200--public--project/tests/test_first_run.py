"""Check the exported measurement map against the SiN200 visible cutback GDS."""

import csv

import klayout.db as kdb
from cspdk.sin200 import LAYER

from mycspdk.__main__ import main


def test_first_run(tmp_path):
    main(tmp_path)
    layout = kdb.Layout()
    layout.read(str(tmp_path / "visible_cutback.gds"))
    with (tmp_path / "visible_cutback.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert [r["port"] for r in rows] == [
        f"n{wl}_{i}_{end}"
        for wl in (520, 638, 780)
        for i in range(5)
        for end in ("in", "out")
    ]
    layer = layout.find_layer(*tuple(LAYER.NITRIDE))
    guides = kdb.Region(layout.top_cell().begin_shapes_rec(layer)).merged()
    for start, end in zip(rows[::2], rows[1::2], strict=True):
        assert start["type"] == end["type"] == "vertical_te"
        assert float(end["y_um"]) - float(start["y_um"]) == 250
        points = [
            kdb.DPoint(float(r["x_um"]), float(r["y_um"])).to_itype(layout.dbu)
            for r in (start, end)
        ]
        assert any(all(path.inside(p) for p in points) for path in guides.each())
