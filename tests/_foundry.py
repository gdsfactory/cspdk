"""Reference geometry for comparing PDK cells against foundry layouts."""

from pathlib import Path

import klayout.db as kdb

FOUNDRY = Path(__file__).parent / "fixtures" / "foundry"


def foundry_region(
    path: Path, layer: int, cell: str | None = None
) -> tuple[kdb.Region, float]:
    """Read merged polygons on layer/0 and the layout's database unit."""
    layout = kdb.Layout()
    layout.read(str(path))
    top = layout.cell(cell) if cell else layout.top_cell()
    region = kdb.Region(top.begin_shapes_rec(layout.find_layer(layer, 0))).merged()
    return region, layout.dbu
