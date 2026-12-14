"""Export SiN200 test structures or the complete visible characterisation die."""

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


def _write_map(path: Path, rows: list[dict]) -> None:
    """Export the measurement metadata recorded while placing the components."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path} ({len(rows)} rows)")


def main(
    output: Path = Path("build"), *, array: int | None = None, visible_die: bool = False
) -> None:
    """Write the selected layouts, coordinates and measurement files."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    if visible_die:
        from mycspdk.samples.visible_die import visible_die as build_die

        chip = build_die()
        _export(chip, output / "visible_die.gds")
        _write_map(output / "visible_die_sites.csv", chip.info["sites"])
        return
    if array is not None:
        from mycspdk.samples.phased_array import phased_array, write_array_response

        device = phased_array(wavelength_nm=array)
        _export(device, output / "phased_array.gds")
        write_array_response(device, output)
        print(f"Array fields, array factor and plot in {output}")
        return

    chip = visible_cutback()
    _export(chip, output / "visible_cutback.gds")
    _write_map(output / "visible_cutback_paths.csv", chip.info["paths"])
    _export(splitter_tree(), output / "splitter_tree.gds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--visible-die",
        action="store_true",
        help="Export the 64-site characterisation die with port and site maps.",
    )
    mode.add_argument(
        "--array",
        type=int,
        choices=(638, 780),
        nargs="?",
        const=638,
        help="Export the phased array at 638 nm (default) or 780 nm.",
    )
    args = parser.parse_args()
    main(args.output, array=args.array, visible_die=args.visible_die)
