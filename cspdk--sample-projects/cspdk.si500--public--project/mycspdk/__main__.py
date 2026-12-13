"""Export both Si500 dies and their fibre and probe coordinates."""

import argparse
import csv
from pathlib import Path

from cspdk.si500 import PDK

from mycspdk.samples.coupler_gap_sweep import coupler_gap_sweep, write_measurements
from mycspdk.samples.thermal_mzi_die import thermal_mzi_die


def main(output: Path = Path("build")) -> None:
    """Write the layout and a port map in µm relative to the die centre."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    for factory in (coupler_gap_sweep, thermal_mzi_die):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    main(parser.parse_args().output)
