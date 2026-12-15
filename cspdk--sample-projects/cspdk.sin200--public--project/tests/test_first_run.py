"""Check the exported measurement map against the SiN200 visible cutback GDS."""

import csv

import klayout.db as kdb
import pytest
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
    assert list(rows[0]) == ["port", "type", "x_um", "y_um"]
    with (tmp_path / "visible_cutback_paths.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        paths = list(csv.DictReader(stream))
    assert [r["port"] for r in rows] == [
        f"n{wl}_{i}_{end}"
        for wl in (520, 638, 780)
        for i in range(5)
        for end in ("in", "out")
    ]
    layer = layout.find_layer(*tuple(LAYER.NITRIDE))
    guides = kdb.Region(layout.top_cell().begin_shapes_rec(layer)).merged()
    for start, end, path in zip(rows[::2], rows[1::2], paths, strict=True):
        assert (path["input_port"], path["output_port"]) == (start["port"], end["port"])
        band, index, _ = start["port"].split("_")
        wl = int(band[1:])
        assert int(path["wavelength_nm"]) == wl
        assert int(path["fiber_angle_deg"]) == {520: 17, 638: 18, 780: 22}[wl]
        assert int(path["arm_mm"]) == 1 + 2 * int(index)
        assert float(path["extra_length_um"]) == 4000 * int(index)
        assert start["type"] == end["type"] == "vertical_te"
        assert float(end["y_um"]) - float(start["y_um"]) == 250
        points = [
            kdb.DPoint(float(r["x_um"]), float(r["y_um"])).to_itype(layout.dbu)
            for r in (start, end)
        ]
        guide = next(p for p in guides.each() if p.inside(points[0]))
        assert guide.inside(points[1])

        # Clip off both gratings and any 520 nm tapers. The remaining mask
        # has constant width, so its area measures both legs and Euler bends.
        taper = 10 if wl == 520 else 0
        clip = layout.top_cell().bbox()
        clip.left += round((500 + taper) / layout.dbu)
        route = kdb.Region(guide) & kdb.Region(clip)
        width = int(path["width_nm"])
        assert width == (500 if wl == 780 else 360)
        assert route.width_check(350, ignore_angle=45).is_empty()
        length = route.area() * layout.dbu**2 / (width / 1000)
        # Snapping curved edges to the 1 nm GDS grid shifts the area slightly.
        assert float(path["route_length_um"]) == pytest.approx(length, abs=0.01)
        assert float(path["path_length_um"]) == pytest.approx(
            length + 2 * taper, abs=0.01
        )
