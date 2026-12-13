"""Export the SiN200 cutback die, 520 nm splitter tree and measurement maps."""

import argparse
import csv
from pathlib import Path

import gdsfactory as gf
from cspdk.sin200 import PDK

from mycspdk.samples.splitter_tree import splitter_tree
from mycspdk.samples.visible_cutback import visible_cutback


def _export(chip: gf.Component, filename: Path) -> None:
    """Write the GDS and its fibre map in the same coordinate system."""
    layout = chip.write_gds(filename)
    path = layout.with_suffix(".csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("port", "type", "x_um", "y_um"))
        for port in chip.ports:
            writer.writerow(
                (port.name, port.port_type, f"{port.dx:.3f}", f"{port.dy:.3f}")
            )
    print(f"{layout}, {path} ({len(chip.ports)} ports)")


def main(output: Path = Path("build")) -> None:
    """Write both layouts, fibre coordinates and cutback measurement paths."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    chip = visible_cutback()
    _export(chip, output / "visible_cutback.gds")
    paths = chip.info["paths"]
    path_map = output / "visible_cutback_paths.csv"
    with path_map.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=paths[0].keys())
        writer.writeheader()
        writer.writerows(paths)
    print(f"{path_map} ({len(paths)} paths)")
    _export(splitter_tree(), output / "splitter_tree.gds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    main(parser.parse_args().output)
