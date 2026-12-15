"""Export Si500 layouts and their fibre and probe coordinates."""

import argparse
import csv
from pathlib import Path

from cspdk.si500 import PDK

from mycspdk.samples.coupler_gap_sweep import coupler_gap_sweep, write_measurements
from mycspdk.samples.thermal_mzi_die import thermal_mzi_die


def main(
    output: Path = Path("build"), *, lattice: bool = False, filter_bank: bool = False
) -> None:
    """Write GDS and port maps in µm relative to each layout origin."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    factories = [coupler_gap_sweep, thermal_mzi_die]
    if lattice:
        from mycspdk.samples.lattice_filter import lattice_filter, write_spectra

        factories.append(lattice_filter)
    if filter_bank:
        from mycspdk.samples import filter_bank as bank

        factories.append(bank.filter_bank)
    for factory in factories:
        chip = factory()
        layout = chip.write_gds(output / f"{factory.__name__}.gds")
        path = layout.with_suffix(".csv")
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("port", "type", "x_um", "y_um"))
            for port in sorted(chip.ports, key=lambda p: (p.dy, p.dx)):
                writer.writerow(
                    (port.name, port.port_type, f"{port.dx:.3f}", f"{port.dy:.3f}")
                )
        print(f"{layout} and {path} ({len(chip.ports)} ports)")
        if factory is coupler_gap_sweep:
            paths = output / "coupler_paths.csv"
            write_measurements(chip, paths)
            print(paths)
        elif filter_bank and factory is bank.filter_bank:
            paths = output / "filter_bank_paths.csv"
            bank.write_filter_paths(chip, paths)
            print(paths)
    if lattice:
        write_spectra(output)
        print(output / "lattice_spectra.csv", output / "lattice_spectra.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    parser.add_argument(
        "--lattice",
        action="store_true",
        help="Also export the two-stage lattice filter and its simulated spectra.",
    )
    parser.add_argument(
        "--filter-bank",
        action="store_true",
        help="Also export four heated MZIs, two passive lattices and their measurement map.",
    )
    args = parser.parse_args()
    main(args.output, lattice=args.lattice, filter_bank=args.filter_bank)
